from collections import deque
from dataclasses import dataclass, fields
from math import atan2, degrees, exp, hypot, isfinite, log
from pathlib import Path
from statistics import median
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from .face_calibration import corrected_yaw, projected_eye_motion

Point = tuple[float, float]
REASONS = {
    "side_hold": "Sustained head turn",
    "side_repeat": "Repeated head turns",
    "lean_left": "Sustained lean left",
    "lean_right": "Sustained lean right",
    "reach_left": "Sustained arm reach left",
    "reach_right": "Sustained arm reach right",
    "reach_up": "Sustained arm reach up",
    "reach_down": "Sustained arm reach down",
    "eyes_left": "Sustained look left",
    "eyes_right": "Sustained look right",
    "eyes_repeat_left": "Repeated looks left",
    "eyes_repeat_right": "Repeated looks right",
}
POSE_PROFILE = "detailed"
VERTICAL_HEAD_DEG = 18.0
VERTICAL_IRIS_SHIFT = .065
EYE_HEAD_YAW_LIMIT = 12.0
RETIRED_THRESHOLDS = {"wrist_hold_s", "extra_dip_deg"}


@dataclass(frozen=True, slots=True)
class Thresholds:
    turn_enter_deg: float = 23.0
    turn_release_deg: float = 13.0
    turn_hold_s: float = 2.0
    reach_hold_s: float = 1.0
    gaze_hold_s: float = 1.20
    gaze_enter: float = .042
    min_excursion_s: float = 0.50
    return_s: float = 0.35
    repeat_window_s: float = 20.0
    repeat_count: int = 3
    cooldown_s: float = 7.0
    max_gap_s: float = 0.75
    pre_s: float = 2.0
    post_s: float = 3.0
    lean_enter_widths: float = 1.0
    lean_hold_s: float = .50

    @classmethod
    def load(cls, path: Path | None):
        if path is None:
            return cls()
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Thresholds must be a JSON object.")
        valid = {f.name for f in fields(cls)}
        for key, value in data.items():
            if (key not in valid and key not in RETIRED_THRESHOLDS
                    or type(value) not in (int, float) or not isfinite(value) or value <= 0):
                raise ValueError(f"Invalid threshold {key!r}.")
        limits = cls(**{key: value for key, value in data.items() if key in valid})
        if type(limits.repeat_count) is not int or limits.repeat_count < 2:
            raise ValueError("repeat_count must be an integer of at least 2.")
        if not 0 < limits.turn_release_deg < limits.turn_enter_deg < 90:
            raise ValueError("Turn release, entry and 90 degrees must be strictly increasing.")
        if limits.repeat_window_s > 60 or limits.pre_s + limits.post_s > 20:
            raise ValueError("Keep the repeat window at most 60 s and total replay context at most 20 s.")
        if not .04 <= limits.gaze_enter <= .22:
            raise ValueError("gaze_enter must be between .04 and .22 of an eye width.")
        if max(limits.turn_hold_s, limits.lean_hold_s, limits.reach_hold_s, limits.gaze_hold_s,
               limits.min_excursion_s) >= limits.repeat_window_s:
            raise ValueError("Hold and excursion times must be shorter than the repeat window.")
        return limits


@dataclass(frozen=True, slots=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def center(self):
        return self.x + self.w / 2, self.y + self.h / 2

    @property
    def scale(self):
        return max(1.0, (self.w + self.h) / 2)

    def padded(self, factor, width, height):
        x, y = self.center
        return clipped_box(x - self.w * factor / 2, y - self.h * factor / 2,
                           self.w * factor, self.h * factor, width, height)

    def values(self):
        return [self.x, self.y, self.w, self.h]


@dataclass(frozen=True, slots=True)
class Face:
    box: Box
    nose: Point
    score: float
    tracked: bool = False


@dataclass(slots=True)
class Seat:
    id: int
    anchor: Box
    forward: np.ndarray | None = None
    noise_yaw: float = 0.0
    noise_pitch: float = 0.0
    forward_eyes: tuple[float, float] | None = None
    forward_eye_heights: tuple[float, float] = (0.0, 0.0)
    noise_eyes: float = 0.0
    forward_fallback: np.ndarray | None = None
    fallback_noise_yaw: float = 0.0
    forward_eye_apertures: tuple[float, float] | None = None

    def public(self):
        return {"id": self.id, "anchor": self.anchor.values(), "gaze": self.forward_eyes is not None,
                "forward": self.forward is not None or self.forward_fallback is not None,
                "noise_yaw": self.noise_yaw if self.forward is not None else self.fallback_noise_yaw,
                "noise_pitch": self.noise_pitch, "noise_eyes": self.noise_eyes}


@dataclass(frozen=True, slots=True)
class Arm:
    shoulder: Point
    elbow: Point
    end: Point


@dataclass(frozen=True, slots=True)
class Gaze:
    ratios: tuple[float, float]
    irises: tuple[Point, Point]
    heights: tuple[float, float]
    eye_width: float = 40.0
    apertures: tuple[float, float] | None = None


@dataclass(slots=True)
class Observation:
    seat: int
    face: Face | None
    head: np.ndarray | None
    arms: dict[str, Arm]
    gaze: Gaze | None = None
    head_source: str = "mesh"
    fallback_head: np.ndarray | None = None
    blink: bool = False
    arms_measured: bool = True


def distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def clipped_box(x, y, w, h, width, height):
    x0, y0 = max(0, min(width - 1, round(x))), max(0, min(height - 1, round(y)))
    x1, y1 = max(x0 + 1, min(width, round(x + w))), max(y0 + 1, min(height, round(y + h)))
    return Box(x0, y0, x1 - x0, y1 - y0)


def iou(a, b):
    w = max(0, min(a.x + a.w, b.x + b.w) - max(a.x, b.x))
    h = max(0, min(a.y + a.h, b.y + b.h) - max(a.y, b.y))
    overlap = w * h
    return overlap / (a.w * a.h + b.w * b.h - overlap)


def deduplicate(faces):
    kept = []
    for f in sorted(faces, key=lambda f: -f.score):
        if any(iou(f.box, other.box) >= .34 or (
            distance(f.nose, other.nose) < .23 * min(f.box.scale, other.box.scale)
            and .56 < f.box.scale / other.box.scale < 1.8
        ) for other in kept):
            continue
        kept.append(f)
    return kept


def assign(anchors, faces, previous=None, radius=1.0, ambiguity=.16, *, search_radii=None):
    """Match disjoint faces to enrollment or motion windows, allowing an unmatched window."""
    if not anchors or not faces:
        return {}
    previous = previous or {}
    missing = 1.11 if search_radii is None else max(search_radii) + .25
    n, m = len(anchors), len(faces)
    costs = np.full((n, m), 10.0)
    for i, seat in enumerate(anchors):
        prior = previous.get(i, seat)
        limit = radius if search_radii is None else search_radii[i]
        for j, f in enumerate(faces):
            ratio = f.box.scale / seat.scale
            offset = distance(seat.center, f.box.center) / seat.scale
            if offset <= limit and .48 < ratio < 1.85:
                motion = distance(prior.center, f.box.center) / seat.scale
                costs[i, j] = .73 * offset + .27 * min(motion, limit) + .30 * abs(log(ratio))
    for j in range(m):
        possible = sorted(v for v in costs[:, j] if v < missing)
        if len(possible) >= 2 and possible[1] - possible[0] < ambiguity:
            costs[:, j] = 10
    for i in range(n):
        candidates = sorted(np.flatnonzero(costs[i] < missing), key=lambda j: costs[i, j])
        if len(candidates) > 1:
            a, b = candidates[:2]
            if costs[i, b] - costs[i, a] < ambiguity and iou(faces[a].box, faces[b].box) < .25:
                costs[i] = 10
    padded = np.concatenate((costs, np.full((n, n), missing)), axis=1)
    rows, cols = linear_sum_assignment(padded)
    return {int(i): int(j) for i, j in zip(rows, cols) if j < m and costs[i, j] < missing}


def enroll(scans):
    groups = []
    for scan in scans:
        faces = deduplicate(scan)
        assigned = assign([g[0].box for g in groups], faces, radius=.70, ambiguity=.10)
        for g, d in assigned.items():
            groups[g].append(faces[d])
        used = set(assigned.values())
        groups.extend([f] for i, f in enumerate(faces) if i not in used)
    stable = [
        Box(*(median(getattr(f.box, attr) for f in g) for attr in ("x", "y", "w", "h")))
        for g in groups if len(g) >= 2
    ]
    rows = []
    for b in sorted(stable, key=lambda b: b.center[1]):
        group = next((r for r in rows if abs(b.center[1] - median(a.center[1] for a in r))
                      <= .55 * min(b.h, median(a.h for a in r))), None)
        if group is None:
            rows.append([b])
        else:
            group.append(b)
    ordered = [b for row in rows for b in sorted(row, key=lambda b: b.center[0])]
    return [Seat(i + 1, b) for i, b in enumerate(ordered)]


def angles(neutral, current):
    x, y, z = (neutral.T @ current)[:, 2]
    return degrees(atan2(x, z)), degrees(atan2(-y, hypot(x, z)))


def spread(values):
    center = median(values)
    return 1.4826 * median(abs(v - center) for v in values)


def fit_forward(samples):
    if len(samples) < 5:
        return None
    u, _, vh = np.linalg.svd(np.median(np.stack(samples), axis=0))
    neutral = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    yaw, pitch = zip(*(angles(neutral, r) for r in samples))
    dy, dp = spread(yaw), spread(pitch)
    return (neutral, dy, dp) if max(dy, dp) <= 5 else None


def fit_gaze(samples):
    if len(samples) < 5:
        return None
    left, right = zip(*(sample.ratios for sample in samples))
    jitter = max(spread(left), spread(right))
    center = median(left), median(right)
    if jitter > .035 or not all(.30 <= v <= .70 for v in center):
        return None
    heights = tuple(median(values) for values in zip(*(sample.heights for sample in samples)))
    return center, jitter, heights


# The camera faces students and displays an unmirrored image.
# Image-right is the student's left. Each threshold is in enrolled face widths.
REACH_AXES = {
    "left": (0, 1, 1.75),
    "right": (0, -1, 1.75),
    "up": (1, -1, .30),
    "down": (1, 1, 2.80),
}


class Reach:
    def __init__(self, limits):
        self.episode = Episode(limits)
        self.neutral = []
        self.envelope = None

    def measure(self, arm, face, scale):
        center = face.box.center
        endpoint = [(p - c) / scale for p, c in zip(arm.end, center)]
        limb = [(p - c) / scale for p, c in zip(arm.end, arm.shoulder)]
        length = distance(arm.shoulder, arm.elbow) + distance(arm.elbow, arm.end)
        straight = distance(arm.shoulder, arm.end) / max(length, 1)
        candidates = {}
        extends = False
        for name, (axis, sign, floor) in REACH_AXES.items():
            offset = sign * endpoint[axis]
            projection = sign * limb[axis]
            limit = floor + .15
            if self.envelope is not None:
                limit = max(floor, self.envelope[name] + (.65 if axis == 0 else .62))
            if straight >= .77 and projection >= (.85 if axis == 0 else .95):
                extends |= offset >= floor - .12
                release = .16 if name == self.episode.mode else 0
                if offset >= limit - release:
                    # Use the direction of the arm itself to resolve diagonal reaches.
                    candidates[name] = projection / max(length / scale, .1) + .08 * (offset - limit)
        if self.envelope is None and not extends and length >= .85 * scale:
            self.neutral.append(endpoint)
            if len(self.neutral) == 12:
                self.envelope = {
                    name: float(np.quantile([sign * v[axis] for v in self.neutral], .80))
                    for name, (axis, sign, _) in REACH_AXES.items()
                }
                self.neutral.clear()
        if not candidates:
            return "neutral", None
        direction = max(candidates, key=candidates.get)
        previous = self.episode.mode
        if previous in candidates and candidates[previous] >= candidates[direction] - .07:
            direction = previous
        axis, sign, _ = REACH_AXES[direction]
        return direction, sign * endpoint[axis]


@dataclass(frozen=True, slots=True)
class Flag:
    seat: int
    rule: str
    onset: float
    trigger: float
    detail: str
    arm_side: str | None = None


class Episode:
    """Count excursions only after a measured return to the normal range."""

    def __init__(self, limits):
        self.limits = limits
        self.completed = deque()
        self.last = self.neutral_at = self.mode = None
        self.onset = self.hold_start = None
        self.armed = self.held = self.began_neutral = self.qualified = False
        self.run_count = 0
        self.paused_at = None
        self.paused_duration = 0.0

    def interrupt(self):
        self.mode = self.neutral_at = self.hold_start = self.paused_at = None
        self.armed = False

    def feed(self, t, state, hold_time=None):
        cfg = self.limits
        while self.completed and t - self.completed[0] > cfg.repeat_window_s:
            self.completed.popleft()
        previous = self.last
        if previous is not None and not 0 < t - previous <= cfg.max_gap_s:
            self.interrupt()
        self.last = t
        if state == "blink":
            # A short confirmed blink can pause an active eye cue. It contributes no time.
            if self.mode is not None and self.hold_start is not None:
                if self.paused_at is None:
                    self.paused_at = previous
                if t - self.paused_at <= .29:
                    return None, None
            self.interrupt()
            return None, None
        if self.paused_at is not None:
            if state == self.mode and t - self.paused_at <= .29:
                self.paused_duration += t - self.paused_at
                self.paused_at = None
            else:
                self.interrupt()
        if state is None:
            self.interrupt()
            return None, None
        if state == "margin":
            self.neutral_at = self.hold_start = None
            self.run_count = 0
            return None, None
        if state == "neutral":
            self.hold_start = None
            if self.neutral_at is None:
                self.neutral_at = t
            if t - self.neutral_at + 1e-6 < cfg.return_s:
                return None, None
            self.armed = True
            repeat = None
            if self.mode and self.began_neutral and self.qualified:
                self.completed.append(self.onset)
                if len(self.completed) >= cfg.repeat_count:
                    repeat = self.completed[0]
                    self.completed.clear()
            self.mode = None
            return None, repeat
        if self.mode != state:
            self.began_neutral = self.armed and self.mode is None
            self.armed = False
            self.mode, self.onset = state, t
            self.hold_start = None
            self.held = self.qualified = False
        self.neutral_at = None
        if self.hold_start is None:
            self.hold_start, self.run_count = t, 0
            self.paused_duration = 0.0
        self.run_count += 1
        elapsed = t - self.hold_start - self.paused_duration + 1e-6
        self.qualified |= self.run_count >= 3 and elapsed >= cfg.min_excursion_s
        if hold_time is not None and not self.held and self.run_count >= 4 and elapsed >= hold_time:
            self.held = True
            return self.hold_start, None
        return None, None


class Rules:
    def __init__(self, seat, limits):
        self.seat, self.limits = seat, limits
        self.turn = Episode(limits)
        self.lean = Episode(limits)
        self.reaches = {side: Reach(limits) for side in ("left", "right")}
        self.looks = {side: Episode(limits) for side in ("left", "right")}
        self.last_alert = {}
        self.head_value = self.head_time = self.head_source = None

    def update(self, t, obs):
        seat, cfg = self.seat, self.limits
        flags = []

        def emit(code, onset, detail, arm_side=None):
            if onset is not None and t - self.last_alert.get(code, float("-inf")) >= cfg.cooldown_s:
                self.last_alert[code] = t
                flags.append(Flag(seat.id, code, onset, t, detail, arm_side))

        raw_head = head = None
        use_mesh = obs.head_source == "mesh"
        forward = seat.forward if use_mesh else seat.forward_fallback
        head_ready = seat.forward is not None or seat.forward_fallback is not None
        if obs.face is not None and obs.head is not None and forward is not None:
            raw_head = angles(forward, obs.head)
            head = (corrected_yaw(raw_head[0]), raw_head[1]) if use_mesh else raw_head
            if (self.head_value is not None and self.head_source == obs.head_source
                    and 0 < t - self.head_time <= cfg.max_gap_s):
                alpha = 1 - exp(-(t - self.head_time) / .12)
                head = tuple(a + alpha * (b - a) for a, b in zip(self.head_value, head))
        self.head_value, self.head_time, self.head_source = head, t, obs.head_source
        state = "Head unavailable" if head_ready else "Capture forward gaze"
        turn = None
        if head is not None:
            yaw, pitch = head
            if max(abs(pitch), abs(raw_head[1])) >= VERTICAL_HEAD_DEG:
                state = "Vertical head tilt"
            else:
                noise = seat.noise_yaw if use_mesh else seat.fallback_noise_yaw
                if use_mesh:
                    noise = corrected_yaw(noise)
                threshold = max(cfg.turn_enter_deg, 4 * noise)
                sign = "right" if yaw >= 0 else "left"
                release = cfg.turn_release_deg if self.turn.mode == sign else threshold
                turn = sign if abs(yaw) >= release else "neutral"
                state = "Head turned" if turn != "neutral" else "Near forward pose"
        hold, repeat = self.turn.feed(t, turn, cfg.turn_hold_s)
        if hold is not None:
            emit("side_hold", hold, f"Head held sideways for {t - hold:.2f} s. Latest yaw magnitude {abs(yaw):.1f}°.")
        if repeat is not None:
            emit("side_repeat", repeat, f"{cfg.repeat_count} separate turns and returns in {t - repeat:.2f} s.")
        lean = None
        if obs.face is not None:
            shift = (obs.face.box.center[0] - seat.anchor.center[0]) / max(1.0, seat.anchor.w)
            side = "left" if shift >= 0 else "right"
            entry = cfg.lean_enter_widths * (.8 if self.lean.mode == side else 1.0)
            lean = side if abs(shift) >= entry else "neutral"
        hold, _ = self.lean.feed(t, lean, cfg.lean_hold_s)
        if hold is not None:
            emit("lean_" + lean, hold,
                 f"Face stayed {lean} of the seated reference for {t - hold:.2f} s. "
                 f"Latest displacement {abs(shift):.2f} enrolled face widths.")
        arms = {}
        for side, reach in self.reaches.items():
            if not obs.arms_measured and obs.face is not None:
                arms[side] = "Awaiting arm sample"
                continue
            arm = obs.arms.get(side)
            direction, offset = None, None
            if arm is not None and obs.face is not None:
                direction, offset = reach.measure(arm, obs.face, max(1, seat.anchor.w))
            hold, _ = reach.episode.feed(t, direction, cfg.reach_hold_s)
            if hold is not None:
                emit("reach_" + direction, hold,
                     f"{side.title()} arm extended {direction} for {t - hold:.2f} s. "
                     f"Arm endpoint {offset:.1f} face widths {direction} of face center.", side)
            arms[side] = ("Unavailable" if direction is None else "In view" if direction == "neutral"
                          else "Reaching " + direction)
        gaze, usable = self.gaze_state(t, obs.gaze, raw_head, emit, blink=obs.blink, mesh_pose=use_mesh)
        return flags, {"head": state, "angles": head, "lean": lean if lean in ("left", "right") else None,
                       "arm_status": arms, "eyes": gaze, "eyes_usable": usable}

    def gaze_state(self, t, gaze, head, emit, *, blink=False, mesh_pose=True):
        seat, cfg = self.seat, self.limits
        state = "Capture forward gaze" if seat.forward_eyes is None else "Eyes unavailable"
        usable = False
        direction = "neutral"
        deltas = None
        can_pause = False
        refined = False
        vertical = 0.0
        if seat.forward_eyes is not None and head is not None:
            if abs(head[0]) > EYE_HEAD_YAW_LIMIT or abs(head[1]) >= VERTICAL_HEAD_DEG:
                state = "Head out of gaze range"
            elif blink:
                state = "Blink"
                can_pause = True
            elif gaze is not None:
                offsets = tuple(a - b for a, b in zip(gaze.ratios, seat.forward_eyes))
                heights = tuple(a - b for a, b in zip(gaze.heights, seat.forward_eye_heights))
                if gaze.apertures is not None and seat.forward_eye_apertures is not None:
                    refined = True
                    apertures = tuple(a - b for a, b in zip(gaze.apertures, seat.forward_eye_apertures))
                    offsets, vertical = projected_eye_motion(offsets, heights, apertures, head, mesh_pose)
                rise = abs(sum(heights) / 2)
                horizontal = abs(sum(offsets) / 2)
                vertical_shift = heights[0] * heights[1] > 0 and (
                    rise >= VERTICAL_IRIS_SHIFT or (rise > .045 and rise > .82 * horizontal)
                )
                if abs(vertical) >= 9.0 or vertical_shift:
                    state = "Vertical eye movement"
                elif abs(offsets[0] - offsets[1]) <= .15:
                    usable, deltas = True, offsets
                    state = "Near forward gaze"
        threshold = max(cfg.gaze_enter, 3 * seat.noise_eyes)
        if deltas is not None:
            threshold = max(threshold, .70 / max(10.0, gaze.eye_width))
            threshold += (.002 if refined and mesh_pose else .008) * max(0, abs(head[0]) - 6)
        release = max(.033, .64 * threshold)
        agreement = .60 if refined else .72
        for side, episode in self.looks.items():
            sign = 1 if side == "left" else -1
            reading = "blink" if can_pause else None
            if deltas is not None:
                signed = tuple(sign * v for v in deltas)
                enter = min(release, threshold) if episode.mode == side else threshold
                if min(signed) >= agreement * enter and sum(signed) >= 2 * enter:
                    reading = direction = side
                elif max(abs(v) for v in deltas) < release:
                    reading = "neutral"
                elif max(signed) > -release:
                    reading = "margin"
            hold, repeat = episode.feed(t, reading, cfg.gaze_hold_s)
            if hold is not None:
                emit("eyes_" + side, hold,
                     f"Both irises shifted {side} with the head near forward over a {t - hold:.2f} s observation window.")
            if repeat is not None:
                emit("eyes_repeat_" + side, repeat,
                     f"{cfg.repeat_count} looks {side} with returns toward forward gaze in {t - repeat:.2f} s.")
        if direction != "neutral":
            state = "Looking " + direction
        elif deltas is not None and max(abs(v) for v in deltas) >= release:
            state = "Direction uncertain"
        return state, usable

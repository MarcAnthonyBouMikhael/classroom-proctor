"""Follow verified faces with local motion, independently of their enrolled positions."""
from dataclasses import dataclass

import cv2
import numpy as np

from .core import Box, Face, distance, iou


@dataclass(slots=True)
class FaceTrack:
    face: Face
    points: np.ndarray
    confirmed_at: float


@dataclass(slots=True)
class FaceMotion:
    box: Box
    when: float
    vx: float
    vy: float

    @classmethod
    def update(cls, box, when, previous):
        if previous is None or not 0 < when - previous.when <= .40:
            return cls(box, when, 0.0, 0.0)
        dt = when - previous.when
        x, y = box.center
        old_x, old_y = previous.box.center
        return cls(box, when, .70 * (x - old_x) / dt + .30 * previous.vx,
                   .70 * (y - old_y) / dt + .30 * previous.vy)

    def window(self, when):
        age = when - self.when
        if age > .65:
            return self.box, .72
        # With missing observations the old velocity quickly becomes unreliable.
        horizon = min(age, .16) * max(0.0, 1 - max(0.0, age - .13) / .32)
        dx, dy = self.vx * horizon, self.vy * horizon
        drift = np.hypot(dx, dy) / self.box.scale
        cap = min(1.0, .46 / max(.01, drift))
        # Allow a fast reversal to fall behind the forecast.
        radius = .95 + .70 * age + min(.20, drift)
        return Box(self.box.x + dx * cap, self.box.y + dy * cap, self.box.w, self.box.h), radius


class SeatTracker:
    detection_interval = .36
    maximum_track_age = .55
    maximum_frame_gap = .28
    recovery_window = .55
    local_interval = .10

    def __init__(self):
        self.reset()

    def reset(self):
        self.gray = None
        self.time = None
        self.tracks = {}
        self.verified = {}
        self.motion = {}
        self.local_at = {}
        self.detected_at = float("-inf")

    def recent(self, sid, when):
        entry = self.verified.get(sid)
        return entry[1] if entry and 0 <= when - entry[0] <= self.recovery_window else None

    def search_local(self, sid, when):
        if when - self.local_at.get(sid, float("-inf")) < self.local_interval:
            return False
        self.local_at[sid] = when
        return True

    def windows(self, seats, when, followed):
        windows = []
        for seat in seats:
            track = followed.get(seat.id)
            if track is not None:
                windows.append((track.face.box, .67))
            elif seat.id in self.motion:
                windows.append(self.motion[seat.id].window(when))
            else:
                windows.append((seat.anchor, 1.0))
        return windows

    @staticmethod
    def prepare(image, max_side=960):
        height, width = image.shape[:2]
        factor = min(1.0, max_side / max(height, width))
        if factor < 1:
            image = cv2.resize(image, (round(width * factor), round(height * factor)),
                               interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return gray, np.array([gray.shape[1] / width, gray.shape[0] / height])

    def predict(self, gray, scale, when, seats):
        if (self.gray is None or self.gray.shape != gray.shape or self.time is None
                or when <= self.time):
            self.reset()
            return {}
        if when - self.time > self.maximum_frame_gap:
            self.tracks.clear()
            self.detected_at = float("-inf")
            return {}
        seats_by_id = {s.id: s for s in seats}
        eligible = [
            (sid, track) for sid, track in self.tracks.items()
            if sid in seats_by_id and when - track.confirmed_at <= self.maximum_track_age
        ]
        if not eligible:
            return {}

        before = np.concatenate([t.points for _, t in eligible]).astype(np.float32).reshape(-1, 1, 2)
        convergence = cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS
        settings = dict(winSize=(15, 15), maxLevel=2, criteria=(convergence, 20, .025))
        after, ok, err = cv2.calcOpticalFlowPyrLK(self.gray, gray, before, None, **settings)
        if after is None or ok is None or err is None:
            return {}
        back, ok_back, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, after, None, **settings)
        if back is None or ok_back is None:
            return {}
        fb_error = np.linalg.norm((before - back)[:, 0], axis=1)
        good = ok.ravel().astype(bool) & ok_back.ravel().astype(bool) & (fb_error < 1.25) & (err.ravel() < 27)

        predictions = {}
        start = 0
        for sid, track in eligible:
            stop = start + len(track.points)
            keep = good[start:stop]
            old, new = before[start:stop, 0][keep], after[start:stop, 0][keep]
            start = stop
            if len(new) < max(6, .48 * len(track.points)):
                continue
            candidate = self.advance(track, old, new, scale, gray.shape)
            if candidate is not None:
                predictions[sid] = candidate

        # Flow already carries its original ID. Withhold converging predictions.
        competing = {sid: entry.face.box for sid, entry in predictions.items()}
        for sid in seats_by_id.keys() - predictions.keys():
            motion = self.motion.get(sid)
            if motion is not None and when - motion.when <= .22:
                competing[sid] = motion.box
        return {sid: track for sid, track in predictions.items()
                if all(other == sid or iou(track.face.box, box) < .26
                       for other, box in competing.items())}

    @staticmethod
    def advance(track, old, new, scale, shape):
        box = track.face.box
        matrix, inliers = cv2.estimateAffinePartial2D(old, new, method=cv2.RANSAC,
                                                    ransacReprojThreshold=1.6, maxIters=35,
                                                    refineIters=3)
        if matrix is None or inliers is None:
            return None
        keep = inliers.ravel().astype(bool)
        selected = new[keep]
        if len(selected) < max(6, .73 * len(new)):
            return None
        stretch = np.hypot(matrix[0, 0], matrix[1, 0])
        if not .86 <= stretch <= 1.16 or abs(matrix[1, 0]) > .30:
            return None
        if (np.ptp(selected[:, 0]) < .20 * box.w * scale[0]
                or np.ptp(selected[:, 1]) < .20 * box.h * scale[1]):
            return None

        def move(point):
            return tuple((matrix[:, :2] @ (np.asarray(point) * scale) + matrix[:, 2]) / scale)

        x, y = move(box.center)
        if distance((x, y), box.center) > .63 * box.scale:
            return None
        width, height = box.w * stretch, box.h * stretch
        new_box = Box(float(x - width / 2), float(y - height / 2), float(width), float(height))
        nose = move(track.face.nose)
        if not (1 <= nose[0] * scale[0] < shape[1] - 1 and 1 <= nose[1] * scale[1] < shape[0] - 1):
            return None
        face = Face(new_box, (float(nose[0]), float(nose[1])), track.face.score, tracked=True)
        return FaceTrack(face, selected, track.confirmed_at)

    @staticmethod
    def seed(gray, scale, face):
        b = face.box
        upper = np.array([b.x + .14 * b.w, b.y + .16 * b.h]) * scale
        lower = np.array([b.x + .86 * b.w, b.y + .85 * b.h]) * scale
        x1, y1 = np.maximum(0, upper.astype(int))
        x2, y2 = np.minimum(gray.shape[::-1], lower.astype(int))
        if x2 - x1 < 9 or y2 - y1 < 9:
            return None
        points = cv2.goodFeaturesToTrack(gray[y1:y2, x1:x2], maxCorners=26, qualityLevel=.018,
                                         minDistance=max(2, round(b.w * scale[0] / 16)), blockSize=3)
        if points is None or len(points) < 6:
            return None
        return points.reshape(-1, 2) + np.array([x1, y1], dtype=np.float32)

    def finish(self, gray, scale, when, confirmed, followed):
        tracks = {sid: track for sid, track in followed.items() if sid not in confirmed}
        for sid, face in confirmed.items():
            self.verified[sid] = when, face
            points = self.seed(gray, scale, face)
            if points is not None:
                tracks[sid] = FaceTrack(face, points, when)
        self.gray, self.time, self.tracks = gray, when, tracks
        matched = {**{sid: entry.face for sid, entry in followed.items()}, **confirmed}
        for sid, face in matched.items():
            self.motion[sid] = FaceMotion.update(face.box, when, self.motion.get(sid))
        return matched

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from importlib.metadata import version
from math import cos, floor, isfinite, radians, sin
from pathlib import Path

import cv2
import numpy as np
import openvino as ov

from .core import Arm, Box, Face, Gaze, Observation, assign, clipped_box, deduplicate, distance, iou, angles
from .tracking import SeatTracker

# This release was verified for local inference with the bundled task models.
if version("mediapipe") != "0.10.21":
    raise RuntimeError("Launch with the project's pinned dependencies to use the verified landmark runtime.")

import mediapipe as mp

tasks = mp.tasks.vision


def rotation_from_angles(yaw, pitch, roll):
    # Intel uses axes toward the camera, to the right, and up.
    y, p, r = map(radians, (yaw, pitch, roll))
    yaw_axis = np.array([[cos(y), -sin(y), 0], [sin(y), cos(y), 0], [0, 0, 1]])
    pitch_axis = np.array([[cos(p), 0, sin(p)], [0, 1, 0], [-sin(p), 0, cos(p)]])
    roll_axis = np.array([[1, 0, 0], [0, cos(r), sin(r)], [0, -sin(r), cos(r)]])
    camera = yaw_axis @ pitch_axis @ roll_axis
    return camera[np.ix_([1, 2, 0], [1, 2, 0])]


def tile_starts(size, tile):
    if size <= tile:
        return [0]
    last = size - tile
    starts = list(range(0, last, int(tile * .7)))
    if len(starts) > 1 and last - starts[-1] < tile * .2:
        return starts[:-1] + [last]
    return starts + [last]


def keypoint(point, region):
    return region.x + float(point.x) * region.w, region.y + float(point.y) * region.h


def quality(point):
    if not 0 <= point.x <= 1 or not 0 <= point.y <= 1:
        return 0.0
    return min(point.visibility or 0.0, point.presence or 0.0)


def eye_geometry(a, b, upper, lower, iris):
    """Return the eye-axis coordinates, aperture, and pupil validity in eye widths."""
    a, b = sorted((a, b))
    width = distance(a, b)
    if width < 10:
        return None
    dx, dy = (b[0] - a[0]) / width, (b[1] - a[1]) / width

    def vertical(p, q):
        return -(p[0] - q[0]) * dy + (p[1] - q[1]) * dx

    opening = vertical(lower, upper)
    ratio = ((iris[0] - a[0]) * dx + (iris[1] - a[1]) * dy) / width
    in_lids = -.12 * width <= vertical(iris, upper) <= opening + .12 * width
    return ratio, vertical(iris, a) / width, opening / width, in_lids, width


def iris_position(a, b, upper, lower, iris):
    result = eye_geometry(a, b, upper, lower, iris)
    return usable_iris(result)


def usable_iris(result):
    if result is None:
        return None
    ratio, height, opening, in_lids, _ = result
    if .11 <= opening <= .50 and .12 <= ratio <= .88 and in_lids:
        return ratio, height
    return None


def mesh_orientation(matrix):
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    u, values, vh = np.linalg.svd(matrix)
    rotation = u @ vh
    if values[-1] < .001 or values[0] > 1.2 * values[-1] or np.linalg.det(rotation) < 0:
        return None
    yaw, pitch = angles(np.eye(3), rotation)
    return rotation if abs(yaw) < 87 and abs(pitch) < 72 else None


# Eye corners, three samples on each eyelid, and the iris center and rim.
EYE_INDICES = (
    ((33, 133), (159, 160, 158), (145, 144, 153), (468, 469, 470, 471, 472)),
    ((362, 263), (386, 385, 387), (374, 380, 373), (473, 474, 475, 476, 477)),
)
# Widely spaced points on the MediaPipe forehead, cheek and jaw outline.
FACE_OUTLINE = (10, 21, 54, 127, 234, 172, 136, 152, 365, 397, 454, 356, 284, 251)


@dataclass(frozen=True, slots=True)
class FaceMeasurement:
    head: np.ndarray | None = None
    gaze: Gaze | None = None
    blink: bool = False
    located: Face | None = None


ARM_JOINTS = {"left": (11, 13, 15), "right": (12, 14, 16)}


@dataclass(slots=True)
class PoseEstimate:
    arms: dict[str, Arm]
    confidence: float
    normalized_nose_error: float

    def rank(self):
        return len(self.arms), self.confidence - .35 * self.normalized_nose_error


class Models:
    def __init__(self, directory: Path):
        cv2.setNumThreads(2)
        self.tracker = SeatTracker()
        self.recovered_readings = {}
        self.pose_retry = {}
        self.pose_idle = {}
        self.arm_history = {}
        self.arm_due = None
        self.detector = cv2.FaceDetectorYN.create(
            "onnx", (directory / "yunet.onnx").read_bytes(), b"", (640, 640), .76, .30, 4000
        )
        core = ov.Core()
        path = directory / "head-pose-estimation-adas-0001.xml"
        graph = core.read_model(path.read_bytes(), path.with_suffix(".bin").read_bytes())
        self.head = core.compile_model(graph, "CPU", {
            "INFERENCE_NUM_THREADS": 2, "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32",
        })
        self.head_request = self.head.create_infer_request()
        self.head_outputs = [self.head.output(name) for name in ("fc_y", "fc_p", "fc_r")]
        self.pose = self.mesh = None
        self.eye_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="eye-landmarks")
        try:
            def asset(name):
                return mp.tasks.BaseOptions(model_asset_buffer=(directory / name).read_bytes())
            self.pose = tasks.PoseLandmarker.create_from_options(tasks.PoseLandmarkerOptions(
                base_options=asset("pose_landmarker_full.task"), num_poses=2,
                min_pose_detection_confidence=.43, min_pose_presence_confidence=.52,
            ))
            self.mesh = tasks.FaceLandmarker.create_from_options(tasks.FaceLandmarkerOptions(
                base_options=asset("face_landmarker.task"), num_faces=1,
                min_face_detection_confidence=.52, min_face_presence_confidence=.58,
                output_facial_transformation_matrixes=True,
            ))
        except Exception:
            self.close()
            raise

    def close(self):
        self.eye_worker.shutdown(wait=True)
        for model in (self.pose, self.mesh):
            if model is not None:
                model.close()

    @staticmethod
    def crop(image, region):
        x, y, w, h = map(int, region.values())
        return image[y:y + h, x:x + w]

    @classmethod
    def task_image(cls, image, region, max_side=640):
        src = cls.crop(image, region)
        scale = min(2.2, max_side / max(src.shape[:2]))
        if abs(scale - 1) > .05:
            size = (max(1, round(src.shape[1] * scale)), max(1, round(src.shape[0] * scale)))
            src = cv2.resize(src, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(src, cv2.COLOR_BGR2RGB))

    def detect(self, image, region, max_side, *, score=.76, upscale=1.0):
        src = self.crop(image, region)
        h, w = src.shape[:2]
        ratio = min(upscale, max_side / max(h, w))
        dw, dh = max(1, round(w * ratio)), max(1, round(h * ratio))
        if (dw, dh) != (w, h):
            src = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_LINEAR)
        wp, hp = max(32, dw + (-dw) % 32), max(32, dh + (-dh) % 32)
        if (wp, hp) != (dw, dh):
            src = cv2.copyMakeBorder(src, 0, hp - dh, 0, wp - dw, cv2.BORDER_CONSTANT)
        self.detector.setInputSize((wp, hp))
        self.detector.setScoreThreshold(score)
        _, rows = self.detector.detect(src)
        if rows is None:
            return []
        sx, sy = w / dw, h / dh
        faces = []
        for row in rows:
            x, y, fw, fh = map(float, row[:4])
            nx, ny = map(float, row[8:10])
            if min(fw * sx, fh * sy) >= 19 and 0 <= nx <= dw and 0 <= ny <= dh:
                box = Box(region.x + x * sx, region.y + y * sy, fw * sx, fh * sy)
                faces.append(Face(box, (region.x + nx * sx, region.y + ny * sy), float(row[-1])))
        return faces

    def scan(self, image):
        h, w = image.shape[:2]
        faces = self.detect(image, Box(0, 0, w, h), 960)
        if max(h, w) > 960:
            tw, th = min(w, 720), min(h, 640)
            for y in tile_starts(h, th):
                for x in tile_starts(w, tw):
                    faces.extend(self.detect(image, Box(x, y, tw, th), 736))
        return deduplicate(faces)

    def reset_tracking(self):
        self.tracker.reset()
        self.recovered_readings.clear()
        self.pose_retry.clear()
        self.pose_idle.clear()
        self.arm_history.clear()
        self.arm_due = None

    def local_faces(self, image, window, radius, guide):
        height, width = image.shape[:2]
        reach = radius * window.scale
        pad = reach + .18 * window.scale
        region = clipped_box(window.x - pad, window.y - pad, window.w + 2 * pad,
                             window.h + 2 * pad, width, height)
        candidates = self.detect(image, region, 432, score=.57 if guide is not None else .76,
                                 upscale=min(2.2, max(1, 57 / window.scale)))
        return [f for f in candidates if distance(f.box.center, window.center) <= reach
                and (f.score >= .76 or (guide is not None
                     and .58 <= f.box.scale / window.scale <= 1.52))]

    def track(self, image, seats, source_time=None):
        self.recovered_readings.clear()
        if not seats:
            return {}
        anchors = [seat.anchor for seat in seats]
        follow = {}
        guides = {}
        if source_time is not None:
            overview_scale = min(1.0, 960 / max(image.shape[:2]))
            preserve_detail = any(box.w * overview_scale < 37 for box in anchors)
            gray, scale = self.tracker.prepare(image, 1280 if preserve_detail else 960)
            follow = self.tracker.predict(gray, scale, source_time, seats)

        full_scan = (source_time is None
                     or source_time - self.tracker.detected_at >= self.tracker.detection_interval)
        if not full_scan and len(follow) == len(seats):
            return self.tracker.finish(gray, scale, source_time, {}, follow)
        windows, radii = anchors, (1.0,) * len(seats)
        if source_time is not None:
            windows, radii = zip(*self.tracker.windows(seats, source_time, follow), strict=True)
            guides = {s.id: follow[s.id].face if s.id in follow else self.tracker.recent(s.id, source_time)
                      for s in seats}

        def associate(faces):
            return assign(windows, faces, search_radii=radii)

        candidates = []
        if full_scan:
            height, width = image.shape[:2]
            candidates = self.detect(image, Box(0, 0, width, height), 832)
            if source_time is not None:
                self.tracker.detected_at = source_time
        overview = associate(candidates)
        strong, weak = list(candidates), []
        reserved = [entry.face.box for entry in follow.values()] if not full_scan else []
        for i, seat in enumerate(seats):
            if i in overview or (not full_scan and seat.id in follow):
                continue
            if source_time is not None and not self.tracker.search_local(seat.id, source_time):
                continue
            for face in self.local_faces(image, windows[i], radii[i], guides.get(seat.id)):
                if any(iou(face.box, box) >= .22 for box in reserved):
                    continue
                (strong if face.score >= .76 else weak).append(face)
        strong = deduplicate(strong)
        confirmed = {seats[i].id: strong[j] for i, j in associate(strong).items()
                     if full_scan or seats[i].id not in follow}
        if source_time is not None:
            if any(guides.values()) and len(confirmed) < len(seats):
                confirmed.update(self.recover_faces(image, seats, guides, strong, weak, confirmed,
                                                    follow, associate, full_scan))
            # A separate face detection can belong to a neighbour crossing the track.
            follow = {
                sid: track for sid, track in follow.items() if sid not in confirmed
                and all(iou(track.face.box, f.box) < .22 for f in (*strong, *confirmed.values()))
            }
            return self.tracker.finish(gray, scale, source_time, confirmed, follow)
        return confirmed

    def recover_faces(self, image, seats, guides, strong, weak, confirmed, follow, associate, full_scan):
        candidates = deduplicate(strong + weak)
        weak_matches = associate(candidates)
        recovered = {}
        for i, seat in enumerate(seats):
            sid = seat.id
            guide = guides.get(sid)
            if guide is None or sid in confirmed or (not full_scan and sid in follow):
                continue
            j = weak_matches.get(i)
            if j is not None and candidates[j].score < .76:
                guide = candidates[j]
            if any(iou(guide.box, candidate.box) >= .22 for candidate in strong):
                continue
            reading = self.measure_face(image, guide, eyes=True, recover=True)
            if reading.located is not None:
                recovered[sid] = reading
        proposals = [reading.located for reading in recovered.values()]
        assignment = associate(proposals)
        followers = {sid: track.face for sid, track in follow.items()}
        accepted = {}
        for i, j in assignment.items():
            sid, face = seats[i].id, proposals[j]
            if sid not in recovered or recovered[sid].located is not face:
                continue
            other_faces = [*strong, *(f for key, f in followers.items() if key != sid)]
            if any(iou(face.box, other.box) >= .22 for other in other_faces):
                continue
            if any(index != j and iou(face.box, other.box) >= .22 for index, other in enumerate(proposals)):
                continue
            accepted[sid] = face
            self.recovered_readings[sid] = recovered[sid]
        return accepted

    def estimate_head(self, image, face):
        """Intel fallback with a square crop and reflection-consistent angles."""
        b = face.box
        if min(b.w, b.h) < 32:
            return None
        h, w = image.shape[:2]
        cx, cy = b.center
        side = 1.12 * max(b.w, b.h)
        region = clipped_box(cx - side / 2, cy - side / 2, side, side, w, h)
        if min(region.w, region.h) < .84 * side:
            region = b.padded(1.18, w, h)
        if region.w < .88 * b.w or region.h < .88 * b.h:
            return None
        data = cv2.resize(self.crop(image, region), (60, 60), interpolation=cv2.INTER_AREA)
        predictions = []
        for crop in (data, data[:, ::-1]):
            tensor = np.ascontiguousarray(crop.transpose(2, 0, 1)[None], dtype=np.float32)
            out = self.head_request.infer({0: tensor})
            predictions.append(np.array([float(out[p].item()) for p in self.head_outputs]))
        a, flipped = predictions
        yaw, pitch, roll = (a + flipped * [-1, 1, -1]) / 2
        if not np.isfinite([yaw, pitch, roll]).all() or abs(yaw) > 91 or abs(pitch) > 72 or abs(roll) > 65:
            return None
        return rotation_from_angles(yaw, pitch, roll)

    def observe(self, image, seats, *, arms=True, eyes=True, source_time=None,
                reference=False, calibrated_only=False):
        matched = self.track(image, seats, source_time)
        face_tasks = {
            seat.id: self.eye_worker.submit(self.measure_face, image, matched[seat.id],
                                            eyes and (not calibrated_only or seat.forward_eyes is not None))
            for seat in seats if seat.id in matched and seat.id not in self.recovered_readings
            and (not calibrated_only or seat.forward is not None or seat.forward_eyes is not None
                 or seat.forward_fallback is not None and matched[seat.id].tracked)
        }
        fallback = {}
        if reference:
            fallback = {sid: self.estimate_head(image, face) for sid, face in matched.items()}
        measured = arms and self.sample_arms(source_time, len(seats))
        limbs = self.measure_arms(image, seats, matched, source_time) if measured else {}
        observations = []
        for seat in seats:
            sid = seat.id
            face = matched.get(sid)
            reading = self.recovered_readings.get(sid)
            if reading is None:
                reading = face_tasks[sid].result() if sid in face_tasks else FaceMeasurement()
            head, estimator = reading.head, "mesh"
            if head is None or calibrated_only and seat.forward is None:
                verified_face = face is not None and (not face.tracked or head is not None)
                head, estimator = None, "intel"
                if verified_face and (not calibrated_only or seat.forward_fallback is not None):
                    head = fallback[sid] if reference else self.estimate_head(image, face)
            use_eyes = eyes and (not calibrated_only or seat.forward_eyes is not None)
            observations.append(Observation(sid, face, head, limbs.get(sid, {}),
                                            reading.gaze if use_eyes else None, estimator,
                                            fallback.get(sid), reading.blink and use_eyes, measured))
        reject_shared(observations)
        if measured and source_time is not None:
            self.smooth_arms(observations, source_time)
        return observations

    def sample_arms(self, when, seat_count):
        if when is None or seat_count <= 2:
            return True
        if self.arm_due is None:
            self.arm_due = when
        if when < self.arm_due - .002:
            return False
        period = 1 / 6
        self.arm_due += max(1, floor((when - self.arm_due + .002) / period) + 1) * period
        return True

    def measure_face(self, image, face, eyes, *, recover=False):
        h, w = image.shape[:2]
        if min(face.box.w, face.box.h) < 32:
            return FaceMeasurement()
        region = face.box.padded(1.82 if recover else 1.55, w, h)
        result = self.mesh.detect(self.task_image(image, region, 320))
        if len(result.face_landmarks) != 1 or len(result.face_landmarks[0]) < 478:
            return FaceMeasurement()
        landmarks = result.face_landmarks[0]
        nose = keypoint(landmarks[1], region)
        offset = distance(nose, face.nose) / face.box.scale
        if not isfinite(offset) or offset > .37:
            return FaceMeasurement()

        head = None
        if result.facial_transformation_matrixes:
            matrix = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
            head = mesh_orientation(matrix)
        located = None
        if recover and head is not None and offset <= .34:
            outline = np.array([keypoint(landmarks[i], region) for i in FACE_OUTLINE])
            if np.isfinite(outline).all():
                bounds = outline.min(axis=0)
                width, height = outline.max(axis=0) - bounds
                center = bounds + (width / 2, height / 2)
                width, height = width * 1.15, height * 1.16
                box = Box(center[0] - width / 2, center[1] - height / 2, width, height)
                if (.56 <= width / face.box.w <= 1.46 and .68 <= height / face.box.h <= 1.46
                        and iou(box, face.box) >= .43
                        and 0 <= nose[0] < w and 0 <= nose[1] < h):
                    located = Face(box, nose, face.score)
        if not eyes or offset > .28 or min(face.box.w, face.box.h) < 38:
            return FaceMeasurement(head, located=located)

        geometry, irises = [], []
        for corners, upper, lower, iris in EYE_INDICES:
            points = np.array([keypoint(landmarks[i], region) for i in (*corners, *upper, *lower, *iris)])
            if (not np.isfinite(points).all()
                    or np.any(points < 0) or np.any(points >= (w, h))):
                return FaceMeasurement(head, located=located)
            # The central lid and iris landmarks still carry most of the weight.
            top = .60 * points[2] + .20 * (points[3] + points[4])
            bottom = .60 * points[5] + .20 * (points[6] + points[7])
            center = .60 * points[8] + .40 * points[9:].mean(axis=0)
            geometry.append(eye_geometry(tuple(points[0]), tuple(points[1]), top, bottom, center))
            irises.append(tuple(map(float, center)))
        positions = [usable_iris(sample) for sample in geometry]
        if all(pos is not None for pos in positions):
            ratios, heights = zip(*positions)
            return FaceMeasurement(head, Gaze(ratios, tuple(irises), heights,
                                              min(sample[4] for sample in geometry),
                                              tuple(sample[2] for sample in geometry)), located=located)
        blink = all(sample is not None and 0 <= sample[2] < .10 for sample in geometry)
        return FaceMeasurement(head, blink=blink, located=located)

    @staticmethod
    def pose_region(image, seat, face, wide):
        h, w = image.shape[:2]
        cx, cy = face.box.center
        scale = seat.anchor.scale
        half_width, above, below = (5.15, 2.30, 5.20) if wide else (2.18, 1.00, 4.70)
        return clipped_box(cx - half_width * scale, cy - above * scale,
                           2 * half_width * scale, (above + below) * scale, w, h)

    def pose_candidates(self, image, region, matched, anchors):
        poses = self.pose.detect(self.task_image(image, region)).pose_landmarks
        estimates = {}
        for pose in poses:
            if quality(pose[0]) < .50:
                continue
            nose = keypoint(pose[0], region)
            contenders = sorted(
                (distance(nose, face.nose) / anchors[sid].scale, sid)
                for sid, face in matched.items()
            )
            offset, sid = contenders[0]
            if offset >= .48 or len(contenders) > 1 and contenders[1][0] < offset + .12:
                continue

            face, scale = matched[sid], anchors[sid].scale
            found, scores = {}, []
            for side, (si, ei, wi) in ARM_JOINTS.items():
                q_shoulder, q_elbow, q_end = (quality(pose[i]) for i in (si, ei, wi))
                if q_shoulder < .56 or q_elbow < .57 or q_end < .65:
                    continue
                shoulder, elbow, end = (keypoint(pose[i], region) for i in (si, ei, wi))
                upper = distance(shoulder, elbow) / scale
                lower = distance(elbow, end) / scale
                if (distance(shoulder, face.nose) > 2.25 * scale
                        or not .24 <= upper <= 3.0 or not .22 <= lower <= 3.0
                        or min(upper, lower) < .13 * max(upper, lower)):
                    continue
                edge = min(end[0] - region.x, end[1] - region.y,
                           region.x + region.w - end[0], region.y + region.h - end[1])
                if edge < .055 * scale:
                    continue
                found[side] = Arm(shoulder, elbow, end)
                scores.append(min(q_shoulder, q_elbow, q_end))
            estimate = PoseEstimate(found, min(scores, default=0.0), offset)
            estimates.setdefault(sid, []).append(estimate)
        # Two plausible bodies with the same face are ambiguous in this crop.
        return {sid: choices[0] for sid, choices in estimates.items() if len(choices) == 1}

    def measure_arms(self, image, seats, matched, source_time=None):
        if not matched:
            return {}
        anchors = {s.id: s.anchor for s in seats if s.id in matched}
        failed = {}
        active = []
        for seat in seats:
            if seat.id not in matched:
                continue
            earlier = self.pose_idle.get(seat.id)
            if (source_time is not None and earlier and 0 < source_time - earlier[0] < .36
                    and distance(earlier[1], matched[seat.id].box.center) < .23 * seat.anchor.scale):
                failed[seat.id] = earlier
            else:
                active.append(seat)
        ordered = sorted(active, key=lambda s: -s.anchor.scale)
        best = {}

        def measure(region):
            estimates = self.pose_candidates(image, region, matched, anchors)
            for sid, estimate in estimates.items():
                if sid not in best or estimate.rank() > best[sid].rank():
                    best[sid] = estimate

        for seat in ordered:
            candidate = best.get(seat.id)
            if candidate and len(candidate.arms) == 2 and candidate.confidence >= .75:
                continue
            wide = self.pose_region(image, seat, matched[seat.id], wide=True)
            measure(wide)

        for seat in ordered:
            sid = seat.id
            candidate = best.get(sid)
            if candidate and candidate.arms and (len(candidate.arms) == 2 or candidate.confidence >= .68):
                self.pose_retry.pop(sid, None)
                continue
            retry = self.pose_retry.get(sid)
            # Only weak/absent primary results use the second crop. Limit repeated misses.
            if source_time is not None and retry is not None and source_time - retry < .33:
                continue
            before = candidate.rank() if candidate else (0, 0.0)
            narrow = self.pose_region(image, seat, matched[sid], wide=False)
            measure(narrow)
            candidate = best.get(sid)
            if source_time is not None:
                if not candidate or not candidate.arms:
                    failed[sid] = (source_time, matched[sid].box.center)
                elif candidate.rank()[0] <= before[0]:
                    self.pose_retry[sid] = source_time
                else:
                    self.pose_retry.pop(sid, None)

        results = {sid: pose.arms for sid, pose in best.items() if pose.arms}
        self.pose_idle = {sid: value for sid, value in failed.items() if sid not in results}
        return results

    def smooth_arms(self, observations, when):
        current = {}
        for obs in observations:
            for side, arm in obs.arms.items():
                key = obs.seat, side
                past = self.arm_history.get(key)
                if past is not None:
                    old_time, old = past
                    points = (arm.shoulder, arm.elbow, arm.end)
                    prior = (old.shoulder, old.elbow, old.end)
                    if 0 < when - old_time <= .29 and max(map(distance, points, prior)) < .48 * obs.face.box.scale:
                        alpha = .72
                        arm = Arm(*(tuple(alpha * a + (1 - alpha) * b for a, b in zip(p, q))
                                    for p, q in zip(points, prior)))
                        obs.arms[side] = arm
                current[key] = (when, arm)
        self.arm_history = current


def reject_shared(observations):
    arms = [(o, side, arm) for o in observations if o.face for side, arm in o.arms.items()]
    conflicts = set()
    for i, (a, sa, aa) in enumerate(arms):
        for b, sb, ab in arms[i + 1:]:
            scale = min(a.face.box.scale, b.face.box.scale)
            if (a.seat != b.seat and distance(aa.end, ab.end) < .31 * scale
                    and distance(aa.elbow, ab.elbow) < .43 * scale):
                conflicts.update(((a.seat, sa), (b.seat, sb)))
    for o, side, _ in arms:
        if (o.seat, side) in conflicts:
            o.arms.pop(side, None)

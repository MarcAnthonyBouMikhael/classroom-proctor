from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import asdict
from statistics import median
from threading import Event, RLock, Thread
from time import monotonic

import numpy as np

from . import __version__
from .core import (
    POSE_PROFILE, Rules, angles, clipped_box, distance, enroll, fit_forward, fit_gaze,
)
from .media import BrowserCamera, Camera, Recorder, Recording, encode_clip, frame_jpeg
from .vision import Models


class Workflow:
    def __init__(self, store, models, limits):
        self.store, self.model_dir, self.limits = store, models, limits
        self.lock = RLock()
        self.job = None
        self.cancel = Event()
        self.activity = ""
        self.message = "Open a camera or recording."
        self.source = None
        self.camera = self.recording = self.engine = self.recorder = None
        self.preview = None
        self.preview_id = 0
        self.generation = 0
        self.preview_time = float("-inf")
        self.size = (1280, 720)
        self.t = self.duration = 0.0
        self.roster, self.observations = [], []
        self.stats = {}
        self.session = None
        self.writers = ThreadPoolExecutor(max_workers=2, thread_name_prefix="mp4")

    def snapshot(self):
        with self.lock:
            label = self.recording.name if self.recording else self.camera.label if self.camera else ""
            return {"activity": self.activity, "message": self.message, "source": self.source, "label": label,
                    "profile": POSE_PROFILE, "size": self.size, "t": self.t, "duration": self.duration,
                    "rotation": self.recording.rotation if self.recording else 0,
                    "preview": self.preview_id if self.preview is not None else None,
                    "roster": [s.public() for s in self.roster], "observations": self.observations,
                    "stats": self.stats, "session": self.session}

    def say(self, message):
        with self.lock:
            self.message = message

    def must_be_idle(self):
        if self.activity:
            raise ValueError("Wait for the current operation or stop monitoring.")

    def begin(self, name, f):
        with self.lock:
            self.must_be_idle()
            self.activity, self.cancel = name, Event()

            def run():
                try:
                    f()
                except Exception as exc:
                    self.say(str(exc) or type(exc).__name__)
                finally:
                    with self.lock:
                        self.activity = ""
            self.job = Thread(target=run, name=name, daemon=True)
            self.job.start()

    def clear_source(self):
        with self.lock:
            self.generation += 1
            camera, recording = self.camera, self.recording
            self.camera = self.recording = self.source = self.preview = None
            self.roster, self.observations, self.stats = [], [], {}
            self.preview_time, self.t, self.duration = float("-inf"), 0, 0
        if camera:
            camera.close()
        if recording:
            recording.path.unlink(missing_ok=True)

    def push_preview(self, frame, generation=None):
        data = frame_jpeg(frame, 1440, 82)
        if data is not None:
            with self.lock:
                if generation is not None and self.generation != generation:
                    return
                self.preview, self.preview_id = data, self.preview_id + 1
                self.t = frame.time
                self.size = frame.image.shape[1], frame.image.shape[0]

    def camera_receiver(self, generation):
        def receive(frame):
            with self.lock:
                if generation != self.generation:
                    return
                recorder = self.recorder
                draw = self.activity not in ("monitoring", "stopping") and frame.time - self.preview_time >= .095
                first = self.preview is None
                if draw:
                    self.preview_time = frame.time
            if recorder:
                recorder.add(frame)
            if draw:
                self.push_preview(frame, generation)
            if first:
                with self.lock:
                    if generation == self.generation and self.source == "camera":
                        self.message = "Ask seated students to face forward, then scan faces."
        return receive

    def open_browser_camera(self, label):
        with self.lock:
            self.must_be_idle()
            self.activity = "opening"
        try:
            self.clear_source()
            with self.lock:
                camera = BrowserCamera(label, self.camera_receiver(self.generation))
                self.source, self.camera = "camera", camera
                self.message = f"Waiting for video from {label}…"
                return camera.key
        finally:
            with self.lock:
                self.activity = ""

    def browser_camera(self, key):
        with self.lock:
            camera = self.camera
            return camera if isinstance(camera, BrowserCamera) and camera.key == key else None

    def open_camera(self, index):
        def work():
            self.clear_source()
            with self.lock:
                generation = self.generation
            self.say(f"Opening camera {index}…")
            receive = self.camera_receiver(generation)

            camera = Camera(index, receive)
            try:
                if camera.after(-1, 8) is None:
                    raise ValueError("No frames arrived from the camera.")
            except Exception:
                camera.close()
                with self.lock:
                    self.generation += 1
                    self.preview = None
                raise
            with self.lock:
                self.source, self.camera = "camera", camera
                self.message = "Ask seated students to face forward, then scan faces."
        self.begin("opening", work)

    def open_recording(self, path, name):
        def work():
            try:
                rec = Recording(path, name)
                first = rec.preview(0)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            self.clear_source()
            self.push_preview(first)
            with self.lock:
                self.source, self.recording = "recording", rec
                self.duration = rec.duration
                self.message = "Seek to a moment with seated faces visible, then scan faces."
        self.begin("opening", work)

    def close_source(self):
        def work():
            self.clear_source()
            self.say("Source closed. Saved sessions are available in Flag review.")
        self.begin("closing", work)

    def seek(self, seconds):
        with self.lock:
            rec = self.recording
            if rec is None:
                raise ValueError("Open a recording first.")
            self.begin("seeking", lambda: self.push_preview(rec.preview(seconds)))

    def rotate_recording(self, clockwise):
        with self.lock:
            recording, at = self.recording, self.t
            if recording is None:
                raise ValueError("Open a recording first.")
            self.must_be_idle()
            if clockwise == recording.rotation:
                return

            def work():
                frame = recording.preview(at, rotation=clockwise)
                with self.lock:
                    recording.rotation = clockwise
                    self.roster, self.observations, self.stats = [], [], {}
                    self.push_preview(frame)
                    self.message = "Recording orientation updated. Scan faces to enroll seats."

            self.begin("orienting", work)

    def models(self):
        if self.engine is None:
            self.say("Loading the local face, head, arm and iris models.")
            self.engine = Models(self.model_dir)
        self.engine.reset_tracking()
        return self.engine

    def reference_frames(self, count, rate):
        if self.recording:
            with closing(self.recording.frames(self.t, rate)) as frames:
                for i, f in enumerate(frames):
                    if self.cancel.is_set() or i >= count:
                        break
                    yield f
            return
        seq, last, deadline = -1, float("-inf"), monotonic() + 15
        observed = 0
        while observed < count and not self.cancel.is_set() and monotonic() < deadline:
            f = self.camera.after(seq, .6)
            if f is None:
                continue
            seq = f.seq
            if f.time - last + .01 >= 1 / rate:
                last = f.time
                observed += 1
                yield f

    def calibrate(self, stage):
        with self.lock:
            if self.source not in ("camera", "recording"):
                raise ValueError("Open a source first.")
            if stage != "scan" and not self.roster:
                raise ValueError("Scan faces first.")
            self.begin(stage, lambda: self._calibrate(stage))

    def _calibrate(self, stage):
        model, scans = self.models(), []
        samples = {s.id: [] for s in self.roster}
        total = 3 if stage == "scan" else 7
        action = "Scanning faces" if stage == "scan" else "Keep head and eyes facing forward"
        for i, frame in enumerate(self.reference_frames(total, 4 if stage == "scan" else 6)):
            self.say(f"{action} · {i + 1}/{total}")
            if stage == "scan":
                scans.append(model.scan(frame.image))
            else:
                for o in model.observe(frame.image, self.roster, arms=False, reference=True):
                    if o.head is not None or o.fallback_head is not None:
                        samples[o.seat].append(o)
        if self.cancel.is_set():
            return
        with self.lock:
            self.observations, self.stats = [], {}
            if stage == "scan":
                if len(scans) < 2:
                    raise ValueError("Seek earlier or reopen the camera so the scan can use multiple frames.")
                self.roster = enroll(scans)
                self.message = (f"{len(self.roster)} seats numbered. Capture forward gaze for eyes and head, or start arm monitoring now."
                                if self.roster else "No stable faces found. Improve the camera view and rescan.")
                return
            updated = gaze_ready = 0
            for s in self.roster:
                readings = samples[s.id]
                primary = fit_forward([o.head for o in readings if o.head_source == "mesh" and o.head is not None])
                alternate = fit_forward([o.fallback_head for o in readings if o.fallback_head is not None])
                if primary or alternate:
                    s.forward = primary[0] if primary else None
                    s.forward_fallback = alternate[0] if alternate else None
                    s.noise_yaw, s.noise_pitch = (primary or alternate)[1:]
                    s.fallback_noise_yaw = alternate[1] if alternate else 0.0
                    s.forward_eyes, s.noise_eyes, s.forward_eye_heights = None, 0.0, (0.0, 0.0)
                    s.forward_eye_apertures = None
                    eye_samples = []
                    for o in readings:
                        if o.gaze is None:
                            continue
                        pose = o.head if primary and o.head_source == "mesh" else o.fallback_head
                        neutral = s.forward if primary and o.head_source == "mesh" else s.forward_fallback
                        if (pose is not None and neutral is not None
                                and max(map(abs, angles(neutral, pose))) <= 10
                                and max(map(abs, angles(np.eye(3), pose))) <= 27):
                            eye_samples.append(o.gaze)
                    eye_reference = fit_gaze(eye_samples)
                    if eye_reference:
                        s.forward_eyes, s.noise_eyes, s.forward_eye_heights = eye_reference
                        apertures = [g.apertures for g in eye_samples if g.apertures is not None]
                        if len(apertures) >= 5:
                            s.forward_eye_apertures = tuple(map(median, zip(*apertures)))
                    updated += 1
                gaze_ready += s.forward_eyes is not None
            self.message = (f"Captured forward head pose for {updated}/{len(self.roster)} seats. "
                            f"Gaze ready for {gaze_ready}/{len(self.roster)} seats. Start monitoring when ready.")

    def exclude(self, sid):
        with self.lock:
            self.must_be_idle()
            if all(s.id != sid for s in self.roster):
                raise ValueError("Unknown seat.")
            self.roster = [s for s in self.roster if s.id != sid]
            self.observations = [o for o in self.observations if o["id"] != sid]
            self.message = f"S{sid} excluded for this scan."

    def start(self):
        with self.lock:
            if self.source not in ("camera", "recording"):
                raise ValueError("Open a camera or recording first.")
            if not self.roster:
                raise ValueError("Scan faces before starting.")
            self.begin("monitoring", self.monitor)

    def stop(self):
        with self.lock:
            if self.activity in ("scan", "forward", "monitoring"):
                self.cancel.set()
                self.activity = "stopping"
                self.message = "Stopping. Clips already in progress will be saved."

    def save_clip(self, clip):
        def write():
            try:
                start, end = encode_clip(self.store.clip_path(clip.id), clip)
                partial = (start > clip.flag.onset - self.limits.pre_s + .25
                           or end < clip.flag.trigger + self.limits.post_s - .30)
                self.store.replay(clip.id, start, end, partial)
            except Exception as exc:
                self.store.replay(clip.id, error=str(exc) or "Replay encoding failed.")
        self.writers.submit(write)

    def monitor(self):
        model = self.models()
        if self.cancel.is_set():
            return
        start = self.t
        if self.camera:
            current = self.camera.after(-1, 2)
            if current is None:
                raise ValueError("No current camera frame.")
            start = current.time
        label = self.recording.name if self.recording else self.camera.label
        run = Session(self, self.source, label, start)
        self.recorder = run.recorder
        try:
            next_due = start
            if self.recording:
                with closing(self.recording.frames(start)) as frames:
                    for f in frames:
                        if self.cancel.is_set():
                            break
                        run.recorder.add(f)
                        if f.time >= next_due - .002:
                            next_due = start + (int((f.time - start + .002) * 8) + 1) / 8
                            run.infer(f, model)
            else:
                seq = -1
                while not self.cancel.is_set():
                    f = self.camera.after(seq, .6)
                    if f is None or self.cancel.is_set():
                        continue
                    seq = f.seq
                    if f.time >= next_due - .002:
                        next_due = start + (int((f.time - start + .002) * 8) + 1) / 8
                        run.infer(f, model)
        except Exception:
            run.finish("interrupted")
            raise
        else:
            run.finish("stopped" if self.cancel.is_set() else "complete")
        finally:
            self.recorder = None

    def shutdown(self):
        self.cancel.set()
        if self.job:
            self.job.join(timeout=18)
        self.clear_source()
        if self.engine and (self.job is None or not self.job.is_alive()):
            self.engine.close()
        self.writers.shutdown(wait=True)


class Session:
    def __init__(self, app, kind, label, start):
        self.app, self.start, self.last = app, start, start
        self.wall = monotonic()
        self.count, self.max_gap = 0, 0
        self.ms, self.age = deque(maxlen=3000), deque(maxlen=3000)
        self.rules = {s.id: Rules(s, app.limits) for s in app.roster}
        self.coverage = {s.id: dict(samples=0, face=0, face_tracked=0, head=0, eyes_visible=0, eyes_usable=0, arm_samples=0,
                                    left_arm=0, right_arm=0) for s in app.roster}
        self.trails, self.recents, self.arm_preview = {}, {}, {}
        self.recorder = Recorder(app.limits, app.save_clip)
        config = {"version": __version__, "profile": POSE_PROFILE, "source_wh": app.size,
                  "thresholds": asdict(app.limits), "seats": [s.public() for s in app.roster],
                  "model": "Motion-linked YuNet and MediaPipe face tracking, calibrated head and iris signals, MediaPipe Pose Full"}
        if app.recording:
            config["recording_rotation_clockwise"] = app.recording.rotation
        self.sid = app.store.add_session(kind, label, start, config)
        with app.lock:
            app.session = self.sid
            app.observations, app.stats = [], {}
            app.message = "Monitoring arms for all numbered seats. Flags show the seat, cue, trigger time and replay."

    def infer(self, frame, model):
        started = monotonic()
        observations = model.observe(frame.image, self.app.roster, source_time=frame.time, calibrated_only=True)
        self.update(frame, observations, 1000 * (monotonic() - started))

    def update(self, frame, observations, latency):
        app, t = self.app, frame.time
        if frame.image.shape[:2][::-1] != app.size:
            raise ValueError("The source resolution changed. Reopen it and rescan.")
        gap = t - self.last if self.count else 0
        self.max_gap = max(self.max_gap, gap)
        self.last = t
        self.count += 1
        if latency is not None:
            self.ms.append(latency)
        if frame.wall is not None:
            self.age.append(1000 * (monotonic() - frame.wall))
        view = []
        for seat, o in zip(app.roster, observations, strict=True):
            flags, values = self.rules[o.seat].update(t, o)
            counts = self.coverage[o.seat]
            counts["samples"] += 1
            counts["face"] += o.face is not None
            counts["face_tracked"] += bool(o.face and o.face.tracked)
            counts["head"] += values["angles"] is not None
            counts["eyes_visible"] += o.gaze is not None
            counts["eyes_usable"] += values["eyes_usable"]
            arms = {}
            cached = self.arm_preview.get(o.seat)
            if o.arms_measured or o.face is None:
                counts["arm_samples"] += o.arms_measured
                for side in ("left", "right"):
                    arm = o.arms.get(side)
                    key = o.seat, side
                    if arm is None:
                        self.trails.pop(key, None)
                        continue
                    counts[side + "_arm"] += 1
                    trail = self.trails.setdefault(key, deque())
                    if gap > app.limits.max_gap_s:
                        trail.clear()
                    while trail and t - trail[0][0] > 1.15:
                        trail.popleft()
                    moving = any(distance(p, arm.end) > .16 * seat.anchor.scale for _, p in trail)
                    trail.append((t, arm.end))
                    arms[side] = {**asdict(arm), "moving": moving, "trail": [p for _, p in trail]}
                self.arm_preview[o.seat] = (t, arms, values["arm_status"])
            elif cached and t - cached[0] <= .27:
                _, arms, values["arm_status"] = cached
            if flags:
                self.recents[o.seat] = t
            view.append({"id": o.seat, "face": o.face.box.values() if o.face else None, "arms": arms,
                         "irises": o.gaze.irises if o.gaze else (),
                         "flagged": t - self.recents.get(o.seat, float("-inf")) <= 2,
                         **values, "counts": counts.copy()})
            for flag in flags:
                region, closeup = replay_regions(o, seat, flag, app.size)
                self.recorder.open(app.store.add_flag(self.sid, flag), flag, region, app.size, closeup)
        app.push_preview(frame)
        with app.lock:
            app.observations, app.stats = view, self.summary()

    def summary(self):
        runtime = max(0, self.last - self.start)

        def pct(values, q):
            return round(float(np.percentile(values, q)), 1) if values else None

        return {"samples": self.count, "source_s": round(runtime, 3),
                "source_hz": round((self.count - 1) / runtime, 2) if runtime and self.count > 1 else 0,
                "p50_ms": pct(self.ms, 50), "p95_ms": pct(self.ms, 95),
                "capture_to_analysis_p95_ms": pct(self.age, 95), "max_gap_s": round(self.max_gap, 3),
                "seats": {k: v.copy() for k, v in self.coverage.items()},
                "wall_s": round(monotonic() - self.wall, 3)}

    def finish(self, status):
        self.recorder.close()
        summary = self.summary()
        self.app.store.finish(self.sid, self.last, summary, status)
        with self.app.lock:
            self.app.stats = summary
            self.app.message = "Session complete. Open a flag to review its replay."


def replay_regions(obs, seat, flag, size):
    face = obs.face.box if obs.face else seat.anchor
    scale = seat.anchor.scale
    arm = obs.arms.get(flag.arm_side)
    if arm is not None:
        xs, ys = zip(*[arm.shoulder, arm.elbow, arm.end,
                       (face.x, face.y), (face.x + face.w, face.y + face.h)])
        pad = .48 * scale
        region = clipped_box(min(xs) - pad, min(ys) - pad,
                             max(xs) - min(xs) + 2 * pad, max(ys) - min(ys) + 2 * pad, *size)
        return region, None
    if flag.rule.startswith("eyes_"):
        region = face.padded(1.44, *size)
        return region, region
    if flag.rule.startswith("lean_"):
        anchor = seat.anchor
        pad = .38 * scale
        x = min(face.x, anchor.x) - pad
        y = min(face.y, anchor.y) - pad
        right = max(face.x + face.w, anchor.x + anchor.w) + pad
        bottom = max(face.y + face.h, anchor.y + anchor.h) + pad
        return clipped_box(x, y, right - x, bottom - y, *size), None
    x, y = face.center
    region = clipped_box(x - 1.25 * scale, y - .85 * scale, 2.5 * scale, 2.6 * scale, *size)
    return region, None

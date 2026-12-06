from collections import deque
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction
from math import floor
from pathlib import Path
from struct import unpack_from
from threading import Condition, Event, Lock, Thread
from time import monotonic
import sys
from uuid import uuid4

import av
import cv2
import numpy as np

from .core import Box, Flag, REASONS


@dataclass(frozen=True, slots=True)
class Frame:
    seq: int
    time: float
    image: np.ndarray
    wall: float | None = None
    encoded_jpeg: bytes | None = None


def jpeg(image, width_limit, quality):
    h, w = image.shape[:2]
    if w > width_limit:
        image = cv2.resize(image, (width_limit, round(h * width_limit / w)), interpolation=cv2.INTER_AREA)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return data.tobytes() if ok else None


def frame_jpeg(frame, width_limit, quality):
    if frame.encoded_jpeg is not None and frame.image.shape[1] <= width_limit:
        return frame.encoded_jpeg
    return jpeg(frame.image, width_limit, quality)


class Camera:
    def __init__(self, index, callback):
        self.index, self.callback = index, callback
        self.label = f"Camera {index}"
        self.latest = self.error = None
        self.condition, self.stopped = Condition(), Event()
        self.thread = Thread(target=self.capture, name="camera-capture", daemon=True)
        self.thread.start()

    def capture(self):
        cap = None
        try:
            # Camera positions are scoped to a backend. Reusing an index in a
            # second backend can silently open a different physical device.
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            cap = cv2.VideoCapture(self.index, backend)
            if not cap.isOpened():
                raise RuntimeError(f"Camera {self.index} could not open. Check access or try another camera index.")
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            for option, value in ((cv2.CAP_PROP_FRAME_WIDTH, 1920), (cv2.CAP_PROP_FRAME_HEIGHT, 1080),
                                  (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                cap.set(option, value)
            origin, seq, failures = monotonic(), 0, 0
            while not self.stopped.is_set():
                ok, image = cap.read()
                if not ok:
                    failures += 1
                    if failures == 15:
                        raise RuntimeError("The camera stopped supplying frames.")
                    self.stopped.wait(.06)
                    continue
                failures = 0
                wall = monotonic()
                frame = Frame(seq, wall - origin, image, wall)
                seq += 1
                self.callback(frame)
                with self.condition:
                    self.latest = frame
                    self.condition.notify_all()
        except Exception as exc:
            self.error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            with self.condition:
                self.condition.notify_all()

    def after(self, seq, timeout=1.5):
        with self.condition:
            self.condition.wait_for(lambda: self.error or self.stopped.is_set() or
                                    (self.latest is not None and self.latest.seq > seq), timeout)
            if self.error:
                raise RuntimeError(self.error)
            return self.latest if self.latest is not None and self.latest.seq > seq else None

    def close(self):
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)


class BrowserCamera:
    """Provide the latest frame from one browser-selected video input."""

    def __init__(self, label, callback):
        self.label, self.callback = label, callback
        self.key = uuid4().hex
        self.origin = monotonic()
        self.condition = Condition()
        self.closed = False
        self.latest = None

    def receive(self, image, encoded_jpeg=None):
        with self.condition:
            if self.closed:
                return False
            wall = monotonic()
            seq = 0 if self.latest is None else self.latest.seq + 1
            frame = Frame(seq, wall - self.origin, image, wall, encoded_jpeg)
            self.callback(frame)
            self.latest = frame
            self.condition.notify_all()
            return True

    def after(self, seq, timeout=1.5):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or (self.latest and self.latest.seq > seq), timeout)
            if self.closed:
                return None
            last = self.latest.wall if self.latest else self.origin
            if monotonic() - last > 8:
                raise RuntimeError(f"No frames from {self.label}. Reopen the camera in this browser tab.")
            return self.latest if self.latest and self.latest.seq > seq else None

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()


# PyAV reports display rotation in counterclockwise degrees.
DISPLAY_ROTATIONS = {
    90: cv2.ROTATE_90_COUNTERCLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_CLOCKWISE,
}


def recording_image(decoded, clockwise=0, stream_rotation=0):
    image = decoded.to_ndarray(format="bgr24")
    data = decoded.side_data.get("DISPLAYMATRIX")
    display = decoded.rotation if data is not None else decoded.rotation or stream_rotation
    if display % 90 != 0:
        display = 0
    elif data is not None:
        # A reflected matrix has the same first axis as its rotation.
        # Reflect the source's second axis before applying that rotation.
        raw = bytes(data)
        if len(raw) >= 20:
            a, b, _, c, d = unpack_from("=5i", raw)
            if a * d < b * c:
                image = cv2.flip(image, 0)
    operation = DISPLAY_ROTATIONS.get((display - clockwise) % 360)
    return cv2.rotate(image, operation) if operation is not None else image


class Recording:
    def __init__(self, path: Path, name):
        self.path, self.name = path, name
        self.rotation = 0
        with av.open(str(path), options={"protocol_whitelist": "file"}) as container:
            if not container.streams.video:
                raise ValueError("The file contains no video stream.")
            stream = container.streams.video[0]
            base = float((stream.start_time or 0) * stream.time_base)
            if stream.duration is not None:
                self.duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                self.duration = container.duration / av.time_base - max(base, 0)
            else:
                raise ValueError("Choose a seekable MP4 or WebM with a known duration.")
            if self.duration <= 0:
                raise ValueError("The recording is empty.")

    def frames(self, start, rate=0, *, rotation=None):
        clockwise = self.rotation if rotation is None else rotation
        with av.open(str(self.path), options={"protocol_whitelist": "file"}) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 2
            stream.thread_type = "AUTO"
            try:
                stream_rotation = int(float(stream.metadata.get("rotate", "0")))
            except (ValueError, OverflowError):
                stream_rotation = 0
            base = float((stream.start_time or 0) * stream.time_base)
            if start > .05:
                container.seek(int((start + base) / float(stream.time_base)), stream=stream, backward=True)
            last, due = float("-inf"), start
            for i, decoded in enumerate(container.decode(stream)):
                if decoded.time is None:
                    continue
                t = max(0., float(decoded.time) - base)
                if t < due - .002 or t <= last:
                    continue
                yield Frame(i, t, recording_image(decoded, clockwise, stream_rotation))
                last = t
                if rate:
                    step = 1 / rate
                    due += max(1, floor((t - due) / step) + 1) * step

    def preview(self, t, *, rotation=None):
        t = min(max(0, t), max(0, self.duration - .045))
        with closing(self.frames(t, rotation=rotation)) as frames:
            f = next(frames, None)
        if f is None:
            with closing(self.frames(max(0, t - 1), rotation=rotation)) as frames:
                for f in frames:
                    pass
        if f is None:
            raise ValueError("No decodable frame at the requested time.")
        return f


@dataclass(slots=True)
class Clip:
    id: str
    flag: Flag
    target: Box
    size: tuple[int, int]
    frames: list[tuple[float, bytes]]
    closeup: Box | None = None


class Recorder:
    def __init__(self, limits, submit):
        self.limits, self.submit = limits, submit
        self.ring, self.pending = deque(), []
        self.bytes_used = 0
        self.due = self.last = None
        self.lock, self.closed = Lock(), False

    def add(self, f):
        with self.lock:
            if self.closed or (self.due is not None and f.time < self.due - .002):
                return
            if self.due is None:
                self.due = f.time
            self.due += max(1, floor((f.time - self.due) * 15) + 1) / 15
        data = frame_jpeg(f, 1600, 84)
        if not data:
            return
        item = f.time, data
        with self.lock:
            if self.closed or (self.last is not None and f.time <= self.last):
                return
            self.last = f.time
            self.ring.append(item)
            self.bytes_used += len(data)
            horizon = self.limits.repeat_window_s + self.limits.pre_s + 1.2
            while len(self.ring) > 1 and (f.time - self.ring[0][0] > horizon or self.bytes_used > 96 * 1024 * 1024):
                self.bytes_used -= len(self.ring.popleft()[1])
            finished, active = [], []
            for clip in self.pending:
                end = clip.flag.trigger + self.limits.post_s
                if f.time <= end + .001:
                    clip.frames.append(item)
                (finished if f.time >= end else active).append(clip)
            self.pending = active
        for clip in finished:
            self.submit(clip)

    def open(self, event_id, flag, box, size, closeup=None):
        start = flag.onset - self.limits.pre_s
        end = flag.trigger + self.limits.post_s
        with self.lock:
            frames = [f for f in self.ring if start - .002 <= f[0] <= end + .002]
            clip = Clip(event_id, flag, box, size, frames, closeup)
            if not self.closed and (self.last is None or self.last < end):
                self.pending.append(clip)
                return
        self.submit(clip)

    def close(self):
        with self.lock:
            self.closed = True
            pending, self.pending = self.pending, []
            self.ring.clear()
            self.bytes_used = 0
        for clip in pending:
            self.submit(clip)


def paint_closeup(image, box, source_size, seat):
    h, w = image.shape[:2]
    if min(h, w) < 180:
        return
    sx, sy = w / source_size[0], h / source_size[1]
    x, y, bw, bh = box.values()
    x0, y0, x1, y1 = round(x * sx), round(y * sy), round((x + bw) * sx), round((y + bh) * sy)
    src = image[y0:y1, x0:x1]
    if min(src.shape[:2]) < 4:
        return
    factor = min(.25 * w / src.shape[1], .30 * h / src.shape[0], 3.75)
    iw, ih = max(1, round(src.shape[1] * factor)), max(1, round(src.shape[0] * factor))
    magnified = cv2.resize(src, (iw, ih), interpolation=cv2.INTER_LINEAR)
    ix = w - iw - 10 if box.center[0] < source_size[0] / 2 else 10
    iy = 28
    image[iy:iy + ih, ix:ix + iw] = magnified
    cv2.rectangle(image, (ix - 1, iy - 1), (ix + iw, iy + ih), (71, 207, 255), 1)
    label = f"S{seat} detail"
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .48, 1)[0][0]
    label_x = min(ix, w - text_width - 8)
    cv2.rectangle(image, (label_x - 1, 5), (min(w - 1, label_x + text_width + 8), iy - 1), (23, 31, 35), -1)
    cv2.putText(image, label, (label_x + 3, 21), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (241, 245, 246), 1, cv2.LINE_AA)


def paint_replay(image, clip, t):
    h, w = image.shape[:2]
    x, y, bw, bh = clip.target.values()
    sx, sy = w / clip.size[0], h / clip.size[1]
    x0, y0 = max(0, round(x * sx)), max(24, round(y * sy))
    x1, y1 = min(w - 1, round((x + bw) * sx)), min(h - 1, round((y + bh) * sy))
    if clip.closeup is not None:
        paint_closeup(image, clip.closeup, clip.size, clip.flag.seat)
    amber = (71, 207, 255)
    span = max(6, round(min(x1 - x0, y1 - y0) * .16))
    if x1 > x0 and y1 > y0:
        for a, b, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(image, (a, b), (a + dx * span, b), amber, 2, cv2.LINE_AA)
            cv2.line(image, (a, b), (a, b + dy * span), amber, 2, cv2.LINE_AA)
        cv2.putText(image, f"S{clip.flag.seat}", (x0 + 4, y0 + 19), cv2.FONT_HERSHEY_SIMPLEX, .55, amber, 2, cv2.LINE_AA)
    band = max(24, round(w / 40))
    cv2.rectangle(image, (0, h - band), (w, h), (23, 31, 35), -1)
    stamp = f"S{clip.flag.seat}   {t:.2f}s   {REASONS[clip.flag.rule]}"
    cv2.putText(image, stamp, (8, h - max(7, band // 4)), cv2.FONT_HERSHEY_SIMPLEX,
                max(.40, min(.75, w / 1450)), (241, 245, 246), 1 + (w > 1100), cv2.LINE_AA)


def encode_clip(path, clip):
    if not clip.frames:
        raise ValueError("No replay footage was available for this event.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part.mp4")
    origin = clip.frames[0][0]
    try:
        with av.open(str(temporary), "w", format="mp4", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=15)
            stream.pix_fmt = "yuv420p"
            stream.time_base = stream.codec_context.time_base = Fraction(1, 90000)
            stream.codec_context.thread_count = 2
            stream.options = {"preset": "veryfast", "crf": "22", "tune": "zerolatency"}
            size = None
            for t, data in clip.frames:
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("A replay frame could not be decoded.")
                if size is None:
                    h, w = image.shape[:2]
                    size = w - w % 2, h - h % 2
                    stream.width, stream.height = size
                if image.shape[:2][::-1] != size:
                    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
                paint_replay(image, clip, t)
                frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                frame.pts = round((t - origin) * 90000)
                frame.time_base = stream.codec_context.time_base
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode(None):
                output.mux(packet)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return origin, clip.frames[-1][0]

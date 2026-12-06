from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from urllib.parse import unquote
from uuid import uuid4

import anyio
import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .storage import export_csv


class CameraInput(BaseModel):
    index: int = Field(default=0, ge=0, le=32)


class BrowserCameraInput(BaseModel):
    label: str = Field(min_length=1, max_length=180)


class TimeInput(BaseModel):
    t: float = Field(ge=0, allow_inf_nan=False)


class RotationInput(BaseModel):
    degrees: Literal[0, 90, 180, 270]


class ReviewInput(BaseModel):
    decision: str
    note: str = Field(default="", max_length=1000)


def create_app(workflow, static):
    uploads = TemporaryDirectory(prefix="classroom-source-")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        await anyio.to_thread.run_sync(workflow.shutdown)
        uploads.cleanup()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.middleware("http")
    async def local_access(request, call):
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and (
            request.headers.get("sec-fetch-site") == "cross-site"
            or (origin and origin != f"http://{request.headers.get('host')}")
        ):
            return JSONResponse({"detail": "Open the monitor at its localhost address."}, status_code=403)
        result = await call(request)
        result.headers["Cache-Control"] = "no-store"
        result.headers["X-Content-Type-Options"] = "nosniff"
        result.headers["X-Frame-Options"] = "DENY"
        result.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self'; media-src 'self'; "
            "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
        )
        return result

    @app.exception_handler(ValueError)
    async def bad_input(_request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.get("/")
    def home():
        return FileResponse(static / "index.html")

    app.mount("/assets", StaticFiles(directory=static), name="assets")

    @app.get("/api/state")
    def state():
        return workflow.snapshot()

    @app.get("/api/view")
    def live_view():
        async def frames():
            previous = None
            while True:
                with workflow.lock:
                    data, idx = workflow.preview, workflow.preview_id
                if data and idx != previous:
                    previous = idx
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n"
                await anyio.sleep(.045)
        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.post("/api/camera")
    def camera(data: CameraInput):
        workflow.open_camera(data.index)
        return {"ok": True}

    @app.post("/api/camera/browser")
    def browser_camera(data: BrowserCameraInput):
        label = data.label.strip()
        if not label:
            raise ValueError("Choose a named camera.")
        return {"key": workflow.open_browser_camera(label)}

    @app.post("/api/camera/browser/{key}/frame")
    async def camera_frame(request: Request, key: str):
        camera = workflow.browser_camera(key)
        if camera is None:
            raise HTTPException(410, "Select and open the camera again.")
        if request.headers.get("content-type") != "image/jpeg":
            raise HTTPException(415, "Expected a JPEG frame.")
        payload = bytearray()
        async for chunk in request.stream():
            if len(payload) + len(chunk) > 2_000_000:
                raise HTTPException(413, "The camera frame is too large.")
            payload.extend(chunk)
        if not payload.startswith(b"\xff\xd8"):
            raise HTTPException(400, "The camera frame is invalid.")

        def accept():
            try:
                image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
            except cv2.error:
                image = None
            if image is None or max(image.shape[:2]) > 1920 or image.shape[0] * image.shape[1] > 1920 * 1080:
                raise HTTPException(400, "The camera frame is invalid.")
            if not camera.receive(image, bytes(payload)):
                raise HTTPException(410, "Select and open the camera again.")

        await anyio.to_thread.run_sync(accept)
        return Response(status_code=204)

    @app.post("/api/recording")
    async def recording(request: Request):
        with workflow.lock:
            workflow.must_be_idle()
        name = unquote(request.headers.get("x-source-name", "Recording"))[:180]
        path = Path(uploads.name) / uuid4().hex
        try:
            async with await anyio.open_file(path, "wb") as f:
                async for chunk in request.stream():
                    await f.write(chunk)
            if not path.stat().st_size:
                raise ValueError("Choose a nonempty video.")
            workflow.open_recording(path, name)
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return {"ok": True}

    @app.post("/api/recording/rotation")
    def recording_rotation(data: RotationInput):
        workflow.rotate_recording(data.degrees)
        return {"ok": True}

    @app.post("/api/seek")
    def seek(data: TimeInput):
        workflow.seek(data.t)
        return {"ok": True}

    @app.post("/api/reference/{stage}")
    def reference(stage: str):
        if stage not in ("scan", "forward"):
            raise ValueError("Unknown calibration step.")
        workflow.calibrate(stage)
        return {"ok": True}

    @app.post("/api/exclude/{seat}")
    def exclude(seat: int):
        workflow.exclude(seat)
        return {"ok": True}

    @app.post("/api/control/{operation}")
    def control(operation: str):
        fn = {"start": workflow.start, "stop": workflow.stop, "close": workflow.close_source}.get(operation)
        if fn is None:
            raise ValueError("Unknown operation.")
        fn()
        return {"ok": True}

    @app.get("/api/sessions")
    def sessions():
        return workflow.store.sessions()

    def find_session(sid):
        report = workflow.store.report(sid)
        if report is None:
            raise HTTPException(404, "Session not found.")
        return report

    @app.get("/api/sessions/{sid}")
    def report(sid: str):
        return find_session(sid)

    @app.get("/api/sessions/{sid}/flags.csv")
    def csv_file(sid: str):
        return Response(export_csv(find_session(sid)["events"]), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="flags-{sid}.csv"'})

    @app.get("/api/replays/{eid}.mp4")
    def video(eid: str, download: bool = False):
        event = workflow.store.event(eid)
        path = workflow.store.clip_path(event["id"]) if event else None
        if not event or event["clip_state"] != "ready" or not path.is_file():
            raise HTTPException(404, "Replay unavailable.")
        name = f'replay-S{event["seat"]}-{event["rule"]}-{event["trigger"]:.2f}s.mp4'
        return FileResponse(path, media_type="video/mp4", filename=name if download else None)

    @app.patch("/api/flags/{eid}")
    def review(eid: str, data: ReviewInput):
        if not workflow.store.review(eid, data.decision, data.note):
            raise HTTPException(404, "Flag not found.")
        return workflow.store.event(eid)

    return app

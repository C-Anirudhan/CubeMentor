import asyncio
import json
import contextlib
from contextlib import asynccontextmanager
from io import BytesIO
import ipaddress
import logging
from pathlib import Path
import secrets
import time
from typing import Literal
from urllib.parse import urlparse
from uuid import UUID

from av import VideoFrame
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from aiortc.mediastreams import MediaStreamError
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import qrcode
import uvicorn

from .cube import PERMS
from .cv_engine import draw_sticker_dots, hardware
from .local_tls import LOCAL, certificates, lan_ip
from .session import Session

ROOT = Path(__file__).resolve().parent
PORT = 8443
LOG = logging.getLogger(__name__)
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
RTC = RTCConfiguration(iceServers=[])


class Studio:
    def __init__(self):
        self.session = Session()
        self.ip = lan_ip()
        self.key = secrets.token_urlsafe(32)
        self.mobile_url = f"https://{self.ip}:{PORT}/mobile#{self.key}"
        qr = BytesIO()
        qrcode.make(self.mobile_url).save(qr, format="PNG")
        self.qr = qr.getvalue()
        self.hardware = hardware()
        self.peers = {}
        self.source = None
        self.feedback = {}
        self.latest = None
        self.changed = asyncio.Event()
        self.received = 0
        self.fps = 0
        self.camera_job = None

    def connected(self):
        return self.source is not None and self.latest is not None and time.perf_counter() - self.received < 2

    def clear_source(self, pc):
        if self.source is pc:
            self.session.overlay = None
            self.session.revision += 1
            self.source, self.latest, self.fps = None, None, 0
            self.changed.set()
            self.session.fail_capture("The phone disconnected during capture.")

    async def consume(self, track, pc):
        count, epoch = 0, time.perf_counter()
        sent = None
        try:
            while self.source is pc:
                frame = await track.recv()
                if self.source is not pc:
                    break
                now = time.perf_counter()
                self.latest, self.received = frame, now
                self.changed.set()
                self.changed = asyncio.Event()
                self.session.on_frame(frame, now)
                overlay = self.session.overlay if self.session.phase == "ready" else None
                if overlay is not sent:
                    sent = overlay
                    message = json.dumps(overlay or {"dots": [], "locked": False})
                    for channel in self.feedback.values():
                        if channel.readyState == "open" and not channel.bufferedAmount:
                            channel.send(message)
                count += 1
                if now - epoch >= 1:
                    self.fps = round(count/(now - epoch))
                    count, epoch = 0, now
        except MediaStreamError:
            pass
        finally:
            self.clear_source(pc)

    async def close(self, peer_id):
        self.feedback.pop(peer_id, None)
        pc = self.peers.pop(peer_id, None)
        if pc:
            self.clear_source(pc)
            await pc.close()


class Preview(VideoStreamTrack):
    def __init__(self, studio):
        super().__init__()
        self.studio = studio

    async def recv(self):
        await self.studio.changed.wait()
        frame = self.studio.latest
        if frame is None:
            raise MediaStreamError
        # The encoder owns its own AVFrame (it may change frame flags).
        size = {"width": max(2, frame.width//4*2), "height": max(2, frame.height//4*2)}
        session = self.studio.session
        overlay = session.overlay if session.phase == "ready" else None
        if overlay and overlay["dots"] and time.perf_counter() - overlay["stamp"] < .5:
            pixels = frame.reformat(format="bgr24", **size).to_ndarray()
            draw_sticker_dots(pixels, overlay)
            preview = VideoFrame.from_ndarray(pixels, format="bgr24")
            preview.pts, preview.time_base = frame.pts, frame.time_base
            return preview
        return frame.reformat(format="yuv420p", **size)


@asynccontextmanager
async def lifespan(app):
    studio = Studio()
    app.state.studio = studio
    async def housekeeping():
        while True:
            await asyncio.sleep(.1)
            studio.session.tick()
    ticker = asyncio.create_task(housekeeping())
    try:
        yield
    finally:
        ticker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await ticker
        studio.session.revision += 1
        await asyncio.gather(*(studio.close(i) for i in list(studio.peers)))
        if studio.session.job:
            await studio.session.job
        studio.session.purge()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def desktop_only(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/") and path != "/api/mobile/offer":
        origin = request.headers.get("origin")
        if (not request.client or not ipaddress.ip_address(request.client.host).is_loopback
                or request.url.hostname not in LOOPBACK or (origin and urlparse(origin).hostname not in LOOPBACK)):
            return Response("Open the studio on the laptop.", status_code=403)
    response = await call_next(request)
    if path.startswith("/api/") or path == "/mobile":
        response.headers["Cache-Control"] = "no-store"
        response.headers["Referrer-Policy"] = "no-referrer"
    return response


class Scramble(BaseModel):
    scramble: str = Field(min_length=1, max_length=200)


class Command(BaseModel):
    id: UUID
    action: Literal["inspect", "start", "stop", "cancel"]
    at: float = Field(allow_inf_nan=False)
    duration: int = Field(default=0, ge=0, le=86_400_000)


class Offer(BaseModel):
    sdp: str = Field(min_length=1, max_length=100_000)
    type: Literal["offer"]


@app.get("/mobile")
async def mobile():
    return FileResponse(ROOT / "mobile_cam.html")


@app.get("/cube.svg")
async def logo_svg():
    return FileResponse(ROOT.parent / "public" / "cube.svg")


@app.get("/api/qr")
async def pairing(request: Request):
    return Response(request.app.state.studio.qr, media_type="image/png")


@app.get("/api/ca")
async def ca():
    return FileResponse(LOCAL / "camera-ca.crt", filename="camera-ca.crt")


@app.get("/api/state")
async def status(request: Request):
    studio = request.app.state.studio
    return {**studio.session.status(), "connected": studio.connected(), "fps": studio.fps,
            "hardware": studio.hardware, "ip": studio.ip}


@app.post("/api/scramble")
async def scramble(data: Scramble, request: Request):
    s = request.app.state.studio.session
    if s.phase not in ("ready", "done"):
        raise HTTPException(409, "Finish the active solve first.")
    moves = data.scramble.split()
    if not moves or any(m not in PERMS for m in moves):
        raise HTTPException(422, "Expected a 3×3 outer-face scramble.")
    s.load(moves)
    return s.status()


class GridScale(BaseModel):
    scale: float = Field(ge=.85, le=1.15)


@app.post("/api/grid-scale")
async def set_grid_scale(data: GridScale, request: Request):
    session = request.app.state.studio.session
    if session.phase != "ready":
        raise HTTPException(409, "Adjust the grid before inspection.")
    if session.grid_scale != data.scale:
        session.grid_scale = data.scale
        session.tracker.pending = None
        session.tracker.count = 0
    return {"gridScale": session.grid_scale}


@app.post("/api/calibrate")
async def calibrate(request: Request):
    studio = request.app.state.studio
    if studio.session.phase != "ready" or not studio.connected():
        raise HTTPException(409, "Pair the phone and open a fresh scramble to calibrate.")
    studio.session.calibrate()
    return {"seconds": 5}


@app.post("/api/timer")
async def timer(data: Command, request: Request):
    studio = request.app.state.studio
    s = studio.session
    solve_id = str(data.id)
    now = time.perf_counter()
    # Browser sends an instant mapped onto the server monotonic clock at last poll.
    instant = min(now, max(now - .5, data.at/1000))
    if data.action == "inspect":
        if s.id == solve_id:
            return s.status()
        if s.phase != "ready" or not s.scramble or s.calibration:
            raise HTTPException(409, "A new scramble must be ready before inspection.")
        s.inspect(solve_id, instant + 15, studio.connected())
    elif solve_id != s.id:
        raise HTTPException(409, "This timer belongs to a different solve.")
    elif data.action == "start" and s.phase == "inspection":
        s.begin(instant)
    elif data.action == "stop" and s.phase in ("inspection", "solving"):
        s.stop(data.duration)
    elif data.action == "cancel" and s.phase in ("inspection", "solving"):
        s.load(s.scramble)
    return s.status()


@app.post("/api/{role}/offer")
async def offer(role: Literal["mobile", "preview"], data: Offer, request: Request):
    studio = request.app.state.studio
    if role == "mobile":
        if not secrets.compare_digest(request.headers.get("authorization", ""), "Bearer " + studio.key):
            raise HTTPException(403, "Scan the current pairing code.")
        if studio.source is not None:
            raise HTTPException(409, "A phone is already paired.")
    elif not studio.connected():
        raise HTTPException(409, "Pair a phone first.")
    peer_id = secrets.token_urlsafe(20)
    pc = RTCPeerConnection(configuration=RTC)
    studio.peers[peer_id] = pc
    if role == "mobile":
        studio.source = pc
    else:
        pc.addTrack(Preview(studio))

    @pc.on("datachannel")
    def feedback(channel):
        if channel.label == "stickers":
            studio.feedback[peer_id] = channel

    @pc.on("track")
    def on_track(track):
        if role == "mobile" and track.kind == "video":
            studio.camera_job = asyncio.create_task(studio.consume(track, pc))

    @pc.on("connectionstatechange")
    async def on_state():
        if pc.connectionState in ("closed", "failed"):
            await studio.close(peer_id)

    async def expire_pending():
        await asyncio.sleep(18)
        if pc.connectionState not in ("connected", "closed"):
            await studio.close(peer_id)

    try:
        await pc.setRemoteDescription(RTCSessionDescription(sdp=data.sdp, type=data.type))
        await pc.setLocalDescription(await pc.createAnswer())
        asyncio.create_task(expire_pending())
        return {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type, "peerId": peer_id}
    except Exception as exc:
        await studio.close(peer_id)
        raise HTTPException(400, "WebRTC negotiation failed.") from exc


@app.delete("/api/preview/{peer_id}")
async def close_preview(peer_id: str, request: Request):
    studio = request.app.state.studio
    if studio.peers.get(peer_id) is not studio.source:
        await studio.close(peer_id)
    return {"closed": True}


if (ROOT.parent / "dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT.parent / "dist", html=True), name="studio")


if __name__ == "__main__":
    cert, key = certificates(lan_ip())
    uvicorn.run(app, host="0.0.0.0", port=PORT, ssl_certfile=cert, ssl_keyfile=key,
                proxy_headers=False, access_log=False)

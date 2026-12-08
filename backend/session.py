"""One physical cube, one active recording. Mutations run on the asyncio loop."""
import asyncio
from collections import deque
import logging
import time

from .cube import SOLVED, inverse, shortest_recovery, turn
from .cv_engine import BASE, Calibration, Tracker, classify_cpu, detect, reconstruct

LOG = logging.getLogger(__name__)
MAX_BYTES = 3 * 1024**3
MAX_SECONDS = 600


class Session:
    def __init__(self):
        self.phase = "ready"
        self.scramble = []
        self.id = None
        self.tracker = Tracker(SOLVED)
        self.progress = 0
        self.prefix = [SOLVED]
        self.observed = []
        self.deviation = []
        self.recovery = []
        self.revision = 0
        self.calibration = None
        self.calibration_until = 0
        self.calibration_note = ""
        self.grid_scale = 1.0
        self.palette = BASE.copy()
        self.calibrated = False
        self.frames = deque()
        self.recent = deque(maxlen=32)
        self.size = 0
        self.start = 0
        self.problem = ""
        self.result = None
        self.percent = 0
        self.job = None
        self.guide_job = None
        self.recovery_job = None
        self.last_guide = 0
        self.overlay = None

    def load(self, moves):
        self.revision += 1
        self.phase, self.id = "ready", None
        self.scramble, self.observed = moves, []
        self.progress = 0
        self.prefix = [SOLVED]
        for m in moves:
            self.prefix.append(turn(self.prefix[-1], m))
        self.tracker = Tracker(SOLVED)
        self.deviation, self.recovery = [], []
        self.problem, self.result = "", None
        self.purge()

    def purge(self):
        self.frames.clear()
        self.recent.clear()
        self.size = 0

    def fail_capture(self, reason):
        if self.phase in ("inspection", "solving"):
            self.problem = reason
            self.purge()

    def inspect(self, solve_id, deadline, connected):
        self.revision += 1
        self.id, self.phase, self.start = solve_id, "inspection", deadline
        self.problem = "" if connected else "No camera was paired for this solve."
        self.result = None
        self.purge()

    def begin(self, start):
        self.start, self.phase = start, "solving"
        # Preserve the final inspection pose as time-zero evidence for a fast first turn.
        preceding = [frame for stamp, frame in self.recent if start-.35 <= stamp < start]
        if preceding:
            self.append(start, preceding[-1])
        for stamp, frame in self.recent:
            if stamp >= start:
                self.append(stamp, frame)
        self.recent.clear()

    def append(self, stamp, frame):
        if self.problem:
            return
        size = sum(p.buffer_size for p in frame.planes)
        if self.size + size > MAX_BYTES:
            self.fail_capture("The 3 GiB recording limit was reached. The time is still available.")
            return
        self.size += size
        self.frames.append((max(0, round((stamp - self.start)*1000)), frame))

    def tick(self):
        now = time.perf_counter()
        if self.calibration and now >= self.calibration_until:
            try:
                self.palette = self.calibration.finish()
                self.calibrated = True
                self.calibration_note = "Six colors calibrated"
            except ValueError as exc:
                self.calibration_note = str(exc)
            self.calibration = None
            self.revision += 1
        if self.phase == "inspection" and now >= self.start:
            self.begin(self.start)
        if self.phase == "solving" and now - self.start > MAX_SECONDS:
            self.fail_capture("Recording expired after ten minutes.")
            self.phase = "done"
            self.result = {"verified": False, "moves": [], "reason": self.problem}

    def on_frame(self, frame, stamp):
        self.tick()
        if self.phase == "solving":
            self.append(stamp, frame)
        elif self.phase == "inspection":
            if not self.problem:
                self.recent.append((stamp, frame))
        elif self.phase == "ready" and stamp - self.last_guide >= 1/30 and (
                self.guide_job is None or self.guide_job.done()):
            self.last_guide = stamp
            self.guide_job = asyncio.create_task(self.guide(frame, stamp, self.revision, self.calibration))

    async def guide(self, frame, stamp, revision, calibration):
        try:
            scale = self.grid_scale
            samples, overlay = await asyncio.to_thread(detect, frame, self.palette, scale)
            if self.phase != "ready" or revision != self.revision or scale != self.grid_scale:
                return
            overlay["stamp"] = stamp
            self.overlay = overlay
            if calibration:
                overlay["status"] = "Calibrating cube colors"
                calibration.observe(samples)
                return
            move = self.tracker.observe(classify_cpu(samples, self.palette), round(stamp*1000))
            overlay["status"] = self.tracker.hint
            overlay["lastMove"] = " ".join(move["turns"]) if move else (self.observed[-1] if self.observed else "")
            if not move:
                return
            self.revision += 1
            self.observed.extend(move["turns"])
            state = self.tracker.state
            # Compare states so R R and R2 reach the same waypoint.
            if self.progress < len(self.scramble) and state == self.prefix[self.progress + 1]:
                self.progress += 1
                self.deviation, self.recovery = [], []
            elif state == self.prefix[self.progress]:
                self.deviation, self.recovery = [], []
            else:
                self.deviation.extend(move["turns"])
                next_move = self.scramble[self.progress] if self.progress < len(self.scramble) else ""
                if len(self.deviation) == 1 and next_move.endswith("2") and next_move[0] == self.deviation[0][0]:
                    self.recovery = []
                    return
                version = self.revision
                target = self.prefix[self.progress]
                known = [inverse(m) for m in reversed(self.deviation)]
                self.recovery = None
                self.recovery_job = asyncio.create_task(self.recover(state, target, known, version))
        except Exception:
            LOG.exception("Scramble observation failed")
            self.tracker.hint = "Camera frame could not be read."

    async def recover(self, state, target, known, version):
        path = await asyncio.to_thread(shortest_recovery, state, target, known, lambda: self.revision != version)
        if self.revision == version:
            self.recovery = path

    def calibrate(self):
        self.revision += 1
        self.calibration = Calibration()
        self.calibration_until = time.perf_counter() + 5
        self.calibration_note = ""

    def stop(self, duration):
        self.phase = "processing"
        self.percent = 0
        self.recent.clear()
        frames, self.frames = self.frames, deque()
        self.size = 0
        self.job = asyncio.create_task(self.finish(frames, duration))

    async def finish(self, frames, duration):
        try:
            if self.problem or not frames:
                raise ValueError(self.problem or "No solve frames were received.")
            loop = asyncio.get_running_loop()
            def progress(percent):
                loop.call_soon_threadsafe(setattr, self, "percent", percent)
            moves = await asyncio.to_thread(reconstruct, frames, self.scramble, self.palette.copy(), duration, progress, self.grid_scale)
            self.result = {"verified": True, "moves": moves, "reason": ""}
        except ValueError as exc:
            self.result = {"verified": False, "moves": [], "reason": str(exc)}
        except Exception:
            LOG.exception("Reconstruction failed")
            self.result = {"verified": False, "moves": [], "reason": "Vision engine error. See the local backend log."}
        finally:
            frames.clear()
            self.phase = "done"

    def status(self):
        return {"phase": self.phase, "id": self.id, "scramble": " ".join(self.scramble),
                "orientation": self.tracker.orientation, "observed": " ".join(self.observed), "completed": self.progress, "recovery": self.recovery,
                "hint": self.tracker.hint, "percent": self.percent, "result": self.result,
                "gridScale": self.grid_scale, "calibrated": self.calibrated, "calibrationNote": self.calibration_note,
                "calibrationRemaining": max(0, self.calibration_until - time.perf_counter()) if self.calibration else 0,
                "bufferMiB": round(self.size / 1024**2), "problem": self.problem,
                "clock": time.perf_counter()*1000, "start": self.start*1000}

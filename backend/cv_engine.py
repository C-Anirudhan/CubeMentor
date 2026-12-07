"""Three-face sticker observations and evidence-gated outer-turn tracking."""
from collections import deque
from pathlib import Path
import os

import numpy as np
import torch

# The Windows OpenCV wheel also loads CUDA/cuDNN DLLs distributed with torch.
_DLL_DIRS = []
if os.name == "nt":
    for folder in (Path(torch.__file__).parent / "lib",
                   Path(os.environ.get("CUDA_PATH", "")) / "bin",
                   Path(os.environ.get("CUDA_PATH", "")) / "bin" / "x64"):
        if folder.is_dir():
            _DLL_DIRS.append(os.add_dll_directory(str(folder)))
import cv2

from .cube import SOLVED, PERMS, VIEWS, apply

# Unit-space silhouette, clockwise from the back upper corner.
OUTLINE = np.float32([(0, -.42), (.36, -.24), (.36, .21), (0, .42), (-.36, .21), (-.36, -.24)])
BASE = np.float32([(0, 12, 225), (0, 210, 220), (61, 190, 175),
                   (30, 210, 235), (12, 215, 245), (111, 195, 205)])
QUADS = ((0, 1, 6, 5), (5, 6, 3, 4), (6, 1, 2, 3))
GRID = np.float32([[(col + .5)/3, (row + .5)/3] for row in range(3) for col in range(3)])
UNIT = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
OFFSETS = np.array([(x, y) for y in range(-3, 4) for x in range(-3, 4)])
CUDA_CV = cv2.cuda.getCudaEnabledDeviceCount() > 0 and hasattr(cv2.cuda, "cvtColor")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Normalize a slice plus its center rotation to two opposite outer turns.
TRANSITIONS = [(m,) for m in PERMS] + [
    (a + suffix, b + other) for a, b in (("R", "L"), ("U", "D"), ("B", "F"))
    for suffix, other in (("", "'"), ("'", ""), ("2", "2"))
]


def hardware():
    return {"device": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU",
            "torchCuda": DEVICE == "cuda", "opencvCuda": CUDA_CV}


def face_centers(hsv):
    h, w = hsv.shape[:2]
    size = min(h, w)
    center = np.float32([w/2, h/2])
    nominal = OUTLINE*size + center
    # Recover small translations, perspective and scale from the sticker silhouette.
    small = cv2.resize(hsv, (max(1, w//4), max(1, h//4)), interpolation=cv2.INTER_NEAREST)
    hue, sat, val = cv2.split(small)
    mask = ((val > 70) & ((sat < 58) | ((sat > 82) & ((hue < 132) | (hue > 167))))).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    corners = nominal
    best = .125*size
    for contour in contours:
        if cv2.contourArea(contour)*16 < .15*size*size:
            continue
        hull = cv2.convexHull(contour)
        poly = cv2.approxPolyDP(hull, .031*cv2.arcLength(hull, True), True).reshape(-1, 2)
        if len(poly) != 6:
            continue
        points = poly.astype("float32")*4
        if cv2.contourArea(points, oriented=True) < 0:
            points = points[::-1]
        for i in range(6):
            candidate = np.roll(points, i, axis=0)
            error = np.linalg.norm(candidate - nominal, axis=1).max()
            if error < best:
                # Polygon simplification can put a vertex part-way along an edge.
                # Refit its long straight edges and intersect adjacent support lines.
                perimeter = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(a-b))))
                                            for a, b in zip(hull[:, 0]*4, np.roll(hull[:, 0]*4, -1, axis=0))])
                lines = []
                for a, b in zip(candidate, np.roll(candidate, -1, axis=0)):
                    delta = b-a
                    t = ((perimeter-a) @ delta) / (delta @ delta)
                    residual = np.linalg.norm(perimeter-a-t[:, None]*delta, axis=1)
                    edge = perimeter[(t > .22) & (t < .78) & (residual < .075*size)]
                    if len(edge) < 6:
                        break
                    vx, vy, x, y = cv2.fitLine(edge.astype("float32"), cv2.DIST_HUBER, 0, .01, .01).ravel()
                    lines.append([-vy, vx, vy*x-vx*y])
                if len(lines) == 6:
                    vertices = np.cross(np.roll(lines, 1, axis=0), lines)
                    if (np.abs(vertices[:, 2]) > .05).all():
                        refined = (vertices[:, :2]/vertices[:, 2:]).astype("float32")
                        if np.linalg.norm(refined-candidate, axis=1).max() < size*.12:
                            candidate = refined
                best, corners = error, candidate
    # Parallel edges in 3D meet at their vanishing points in the image.
    hp = np.column_stack([corners, np.ones(6)])
    edges = np.cross(hp, np.roll(hp, -1, axis=0))
    through = np.cross(hp[[5, 3, 1]], np.cross(edges[:3], edges[3:]))
    through /= np.maximum(1e-8, np.linalg.norm(through[:, :2], axis=1, keepdims=True))
    junction = np.linalg.lstsq(through[:, :2], -through[:, 2], rcond=None)[0].astype("float32")
    corners = np.vstack([corners, junction])
    grids = [cv2.perspectiveTransform(GRID[None], cv2.getPerspectiveTransform(UNIT, corners[list(q)]))[0]
             for q in QUADS]
    return np.concatenate(grids)


def patches(frame, accelerated=False):
    bgr = frame.to_ndarray(format="bgr24")
    if accelerated and CUDA_CV:
        upload = cv2.cuda_GpuMat()
        upload.upload(bgr)
        hsv = cv2.cuda.cvtColor(upload, cv2.COLOR_BGR2HSV).download()
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    points = face_centers(hsv)
    xy = np.rint(points[:, None] + OFFSETS*min(hsv.shape[:2])/480).astype(int)
    return hsv[xy[:, :, 1].clip(0, hsv.shape[0]-1), xy[:, :, 0].clip(0, hsv.shape[1]-1)]


def distances(h, s, v, base, minimum, absolute):
    dh = absolute(h[..., None] - base[:, 0])
    dh = minimum(dh, 180 - dh)
    score = (dh/9)**2 + ((s[..., None] - base[:, 1])/88)**2 + ((v[..., None] - base[:, 2])/135)**2
    score[..., 0] = (s/60)**2 + ((v - base[0, 2])/120)**2
    return score


def classify_cpu(samples, base):
    h, s, v = np.moveaxis(samples.astype("float32"), -1, 0)
    score = distances(h, s, v, base, np.minimum, np.abs)
    good = (v > 44) & ~((h >= 132) & (h <= 166) & (s > 60)) & (score.min(-1) < 4.2)
    labels = np.where(good, score.argmin(-1), 6)
    votes = (labels[..., None] == np.arange(6)).sum(-2)
    return np.where(votes.max(-1) >= samples.shape[-2]*.72, votes.argmax(-1), -1)


@torch.inference_mode()
def classify_batch(samples, base):
    data = torch.as_tensor(np.stack(samples), device=DEVICE, dtype=torch.float32)
    palette = torch.as_tensor(base, device=DEVICE)
    h, s, v = data.unbind(-1)
    score = distances(h, s, v, palette, torch.minimum, torch.abs)
    cost, labels = score.min(-1)
    good = (v > 44) & ~((h >= 132) & (h <= 166) & (s > 60)) & (cost < 4.2)
    votes = ((labels[..., None] == torch.arange(6, device=DEVICE)) & good[..., None]).sum(-2)
    count, color = votes.max(-1)
    return color.masked_fill(count < data.shape[-2]*.72, -1).cpu().numpy()


class Calibration:
    def __init__(self):
        self.samples = [[] for _ in BASE]

    def observe(self, samples):
        labels = classify_cpu(samples, BASE)
        for group, label in zip(samples, labels):
            if label >= 0:
                # Circular red straddles both ends of the OpenCV hue scale.
                values = group.astype("float32")
                if label == 1:
                    values[:, 0] = (values[:, 0] + 90) % 180 - 90
                self.samples[label].append(np.median(values, axis=0))

    def finish(self):
        if any(len(group) < 4 for group in self.samples):
            raise ValueError("All six colors must be visible during calibration. Rotate the cube through the guide.")
        palette = np.stack([np.median(group, axis=0) for group in self.samples]).astype("float32")
        palette[:, 0] %= 180
        return palette


class Tracker:
    def __init__(self, initial):
        self.state = initial
        self.candidates = None
        self.pending = None
        self.count = 0
        self.first_ms = 0
        self.last_match = None
        self.started = False
        self.terminal_hits = 0
        self.hint = "Align three cube faces with the camera guide."

    def observe(self, labels, ms):
        view = VIEWS.get(tuple(labels[[4, 13, 22]]))
        visible = labels >= 0
        self.terminal_hits = self.terminal_hits if self.state == SOLVED else 0
        if view is None or visible.sum() < 21 or min(visible.reshape(3, 9).sum(1)) < 6:
            self.pending, self.count = None, 0
            self.terminal_hits = 0
            self.hint = "Keep three faces and their centers in view."
            return None
        if self.candidates is None:
            states = [self.state] + [apply(alg, self.state) for alg in TRANSITIONS]
            self.candidates = np.array([np.frombuffer(s, np.uint8) for s in states])
        obs = self.candidates[:, np.array(view)[visible]]
        errors = (obs != labels[visible]).sum(1)
        win = int(errors.argmin())
        # A turn needs at least two discriminating stickers relative to every alternative.
        if errors[win] > 1 or (win and np.partition(errors, 1)[1] - errors[win] < 2):
            self.pending, self.count = None, 0
            self.terminal_hits = 0
            self.hint = "Waiting for a clear turn."
            return None
        if not win:
            self.started = True
            self.last_match = ms
            self.pending, self.count = None, 0
            self.terminal_hits = self.terminal_hits + 1 if self.state == SOLVED and errors[0] == 0 and visible.all() else 0
            self.hint = "Tracking cube"
            return None
        if not self.started:
            self.hint = "Show the starting state in the guide."
            return None
        move = TRANSITIONS[win - 1]
        if self.pending != move:
            self.pending, self.count, self.first_ms = move, 1, ms
            self.full_observation = bool(visible.all() and errors[win] == 0)
            return None
        self.state = apply(move, self.state)
        self.pending, self.candidates = None, None
        self.terminal_hits = 2 if self.state == SOLVED and self.full_observation and visible.all() and errors[win] == 0 else 0
        self.last_match = ms
        self.hint = "Tracking cube"
        return {"turns": move, "ms": self.first_ms}


def reconstruct(frames: deque, scramble, base, duration, progress):
    """Consume and release AV frames batch by batch, including all failure paths."""
    total = len(frames)
    tracker = Tracker(apply(scramble))
    moves = []
    last_evidence = 0
    try:
        while frames:
            samples, times = [], []
            for _ in range(min(16, len(frames))):
                ms, frame = frames.popleft()
                if ms > duration:
                    continue
                samples.append(patches(frame, accelerated=True))
                times.append(ms)
                del frame
            if samples:
                for ms, labels in zip(times, classify_batch(samples, base)):
                    if ms - last_evidence > 650:
                        raise ValueError("Tracking was interrupted. Keep the cube inside the three-face guide.")
                    move = tracker.observe(labels, ms)
                    if tracker.last_match is not None:
                        last_evidence = tracker.last_match
                    if move:
                        for i, token in enumerate(move["turns"]):
                            moves.append({"move": token, "ms": move["ms"], "stm": int(i == 0)})
            progress(round(100*(total - len(frames))/max(total, 1)))
        if not moves or tracker.state != SOLVED or tracker.terminal_hits < 2 or duration - last_evidence > 650:
            raise ValueError("Solved state could not be verified. Hold the finished cube in the guide before stopping.")
        if apply([m["move"] for m in moves], apply(scramble)) != SOLVED:
            raise ValueError("Move replay did not reach the solved state.")
        return moves
    finally:
        frames.clear()

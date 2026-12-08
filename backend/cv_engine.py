"""Three-face sticker observations and evidence-gated outer-turn tracking."""
from collections import deque
from pathlib import Path
import os
from functools import lru_cache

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

BASE = np.float32([(0, 12, 225), (0, 210, 220), (61, 190, 175),
                   (30, 210, 235), (12, 215, 245), (111, 195, 205)])
GRID = np.float32([[x, y] for y in (.18, .50, .82) for x in (.18, .50, .82)])
UNIT = np.float32([(0, 0), (1, 0), (1, 1), (0, 1)])
OFFSETS = np.array([(x, y) for y in range(-2, 3) for x in range(-2, 3)])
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



def refine_junction(gray, center, endpoints):
    """Fit the vertical seam and its two upper branches inside the cube crop."""
    h, w = gray.shape
    if min(h, w) < 12:
        return center
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    xs = np.arange(int(np.ceil(.40*w)), int(.60*w)+1)
    strip = gx[int(.58*h):int(.92*h), xs]
    # Clip strong isolated gradients so a long seam beats a short glare edge.
    strength = np.minimum(strip, 160).mean(axis=0)
    cx, cy = center
    if strength.max() >= 16:
        peak = xs[strength.argmax()]
        local = (np.abs(xs - peak) <= max(4, .025*w)) & (strength >= .6 * strength.max())
        cx = np.average(xs[local], weights=strength[local])

    ys = np.arange(int(.32*h), int(.61*h)+1)
    fractions = np.linspace(.03, .65, 32)
    # Require horizontal gradient support along both sloping top/side borders.
    scores = []
    for end_x, end_y in endpoints[[0, 2]]:
        x = np.rint(cx + fractions*(end_x-cx)).astype(int).clip(0, w-1)
        y = np.rint(ys[:, None] + fractions*(end_y-ys[:, None])).astype(int).clip(0, h-1)
        scores.append(np.minimum(gy[y, x], 160).mean(axis=1))
    support = np.minimum(*scores)
    if support.max() >= 20:
        peak = ys[support.argmax()]
        local = (np.abs(ys - peak) <= max(5, .025*h)) & (support >= .7 * support.max())
        cy = np.average(ys[local], weights=support[local])
    return np.float32([cx, cy])


def sticker_bounds(hsv, box, palette):
    """Measure the connected sticker cluster inside the detector crop."""
    x1, y1, x2, y2 = box
    crop = hsv[y1:y2, x1:x2]
    h, s, v = cv2.split(crop)
    mask = np.zeros(h.shape, np.uint8)
    for index, (hue, sat, val) in enumerate(palette):
        if index == 0:
            match = (s <= sat + 45) & (v >= max(55, val - 100))
        else:
            dh = np.abs(h.astype(np.float32) - hue)
            match = (np.minimum(dh, 180 - dh) <= 12) & (s >= max(65, sat - 90)) & (v >= max(45, val - 120))
        mask[match] = 255
    skin = (h >= 2) & (h <= 24) & (s > 36) & (s < 140)
    purple = (h >= 132) & (h <= 166) & (s > 60)
    mask[skin | purple] = 0
    # Bridge sticker seams for component selection, then measure only original pixels.
    radius = max(1, round(min(mask.shape) * .016))
    joined = cv2.dilate(mask, np.ones((2*radius+1, 2*radius+1), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(joined)
    if count < 2:
        return box
    cluster = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    mask[components != cluster] = 0
    x, y, width, height = cv2.boundingRect(mask)
    if width < .55 * (x2-x1) or height < .55 * (y2-y1) or cv2.countNonZero(mask) < .15 * mask.size:
        return box
    return [x1+x, y1+y, x1+x+width, y1+y+height]


def box_faces(bgr, box):
    x1, y1, x2, y2 = box
    size = np.float32([x2 - x1, y2 - y1])
    vertices = np.float32([
        [.50, .01], [.99, .24], [1., .76], [.48, 1.],
        [0., .76], [.01, .24], [.48, .46],
    ]) * size
    gray = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    vertices[6] = refine_junction(gray, vertices[6], vertices[[1, 3, 5]])
    vertices[3, 0] = vertices[6, 0]
    vertices += [x1, y1]
    return vertices[[[0, 1, 6, 5], [5, 6, 3, 4], [6, 1, 2, 3]]]


@torch.inference_mode()
def detect(frame, base, grid_scale=1.):
    bgr = frame.to_ndarray(format="bgr24")
    h,w = bgr.shape[:2]
    scale = min(1., 640/max(h,w))
    if scale<1:
        bgr = cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    if CUDA_CV:
        gpu = cv2.cuda_GpuMat()
        gpu.upload(bgr)
        hsv = cv2.cuda.cvtColor(gpu,cv2.COLOR_BGR2HSV).download()
    else:
        hsv = cv2.cvtColor(bgr,cv2.COLOR_BGR2HSV)
    box, confidence = cube_box(bgr)
    if box is not None:
        box = sticker_bounds(hsv, box, base)
    planes = box_faces(bgr, box) if box is not None else []
    return sample_faces(hsv, planes, base, box, confidence, grid_scale)


def sample_grid(hsv, quad, grid_scale=1., x_offset=0.):
    transform = cv2.getPerspectiveTransform(UNIT, quad)
    grid = .5 + (GRID - .5) * grid_scale
    grid[:, 0] += x_offset
    centers = cv2.perspectiveTransform(grid[None], transform)[0]
    xy = centers[:, None, :] + OFFSETS
    xs, ys = xy.round().astype(int).transpose(2, 0, 1)
    height, width = hsv.shape[:2]
    inside = (xs >= 0) & (xs < width) & (ys >= 0) & (ys < height)
    readings = hsv[ys.clip(0, height-1), xs.clip(0, width-1)] * inside[..., None]
    return readings, centers / [width, height]


def face_support(readings, labels, base):
    if labels[4] < 0:
        return 0.
    center_lab = sticker_lab(patch_medians(readings[4:5]))[0]
    nearest = np.sort(np.linalg.norm(sticker_lab(base) - center_lab, axis=1))
    margin = max(0., 1 - nearest[0] / max(nearest[1], 1e-6))
    return float(margin * np.mean(labels >= 0))


def sample_faces(hsv, planes, base, box, model_conf, grid_scale):
    samples = np.zeros((27,len(OFFSETS),3),np.uint8)
    grids = []
    height, width = hsv.shape[:2]
    slots = list(enumerate(planes))
    # Face-local horizontal translations for U, F, R after slider scaling.
    x_offsets = (0., -.04, .06)
    for i, quad in slots:
        samples[i*9:i*9+9], grid = sample_grid(hsv, quad, grid_scale, x_offsets[i])
        grids.append((i, grid))
    labels = classify_cpu(samples,base)
    dots = [point for i,grid in grids for point in grid.round(4).tolist()]
    centers = tuple(labels[[4,13,22]])
    locked = any(all(a==b for a,b in zip(centers,pose) if a>=0) for pose in VIEWS)
    face_info=[]
    dot_colors = []
    for (_, quad), (i, grid) in zip(slots, grids):
        dot_colors.extend(labels[i*9:i*9+9].tolist())
        face = {"name": "UFR"[i], "at": grid[4].tolist(), "support": 0.,
                "polygon": (quad / [width, height]).round(4).tolist()}
        face_info.append(face)
        face["support"] = face_support(samples[i*9:i*9+9], labels[i*9:i*9+9], base)
    height,width=hsv.shape[:2]
    bounds=(np.array(box)/[width,height,width,height]).clip(0,1).tolist() if box is not None else None
    return samples, {"dots":dots,"dotColors":dot_colors,"box":bounds,"faces":face_info,"modelConfidence":model_conf,
                     "locked":bool(any(c >= 0 for c in centers) and locked)}


# OpenCV uses BGR. Gray marks an unreadable patch while retaining its location.
MARKER_BGR = [(250, 250, 250), (50, 55, 240), (85, 195, 35), (22, 205, 250),
              (38, 142, 255), (245, 115, 45)]


def draw_sticker_dots(image, overlay):
    height, width = image.shape[:2]
    radius = max(3, round(width / 145))
    for (x, y), color in zip(overlay["dots"], overlay["dotColors"]):
        center = (round(x * width), round(y * height))
        fill = MARKER_BGR[color] if 0 <= color < 6 else (125, 125, 125)
        cv2.circle(image, center, radius + 1, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, fill, -1, cv2.LINE_AA)


@lru_cache(maxsize=1)
def load_pose_model(path, modified):
    from ultralytics import YOLO
    model=YOLO(str(path))
    if model.task!='pose' or model.names!={0:'cube',1:'face'}:
        raise ValueError('Expected a CubeMentor cube/face YOLO pose checkpoint.')
    return model


def cube_box(bgr):
    directory = Path(__file__).resolve().parents[1] / ".local" / "models"
    path = directory / "best.pt"
    if not path.exists():
        path = directory / "bootstrap.pt"
    if not path.exists():
        return None, None
    model = load_pose_model(path, path.stat().st_mtime_ns)
    result = model.predict(bgr, classes=[0], imgsz=320, device=DEVICE,
                           verbose=False, conf=.25, max_det=1)[0]
    if not len(result.boxes):
        return None, None
    x1, y1, x2, y2 = result.boxes.xyxy[0].cpu().tolist()
    height, width = bgr.shape[:2]
    bounds = [max(0, int(x1)), max(0, int(y1)),
              min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))]
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None, None
    return bounds, float(result.boxes.conf[0])


def patches(frame, accelerated=True, base=BASE, grid_scale=1.):
    return detect(frame, base, grid_scale)[0]


def distances(h, s, v, base, minimum, absolute):
    dh = absolute(h[..., None] - base[:, 0])
    dh = minimum(dh, 180 - dh)
    score = (dh/9)**2 + ((s[..., None] - base[:, 1])/88)**2 + (.25 * (v[..., None] - base[:, 2])/135)**2
    score[..., 0] = (s/60)**2 + (.25 * (v - base[0, 2])/120)**2
    return score


def patch_medians(samples):
    # Median in BGR avoids the discontinuity between HSV reds at 179 and 0.
    shape = samples.shape
    pixels = np.ascontiguousarray(samples, dtype=np.uint8).reshape(-1, 1, 3)
    bgr = cv2.cvtColor(pixels, cv2.COLOR_HSV2BGR).reshape(shape)
    median = np.median(bgr, axis=-2).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(median, cv2.COLOR_BGR2HSV).reshape(shape[:-2] + (3,))


def sticker_lab(hsv):
    # Compare chromaticity at a common exposure. Keep measured lightness
    # as a weak cue, since raw a* and b* also contract in shadow.
    normalized = hsv.copy()
    normalized[..., 2] = 210
    lab = as_lab(normalized)
    lab[..., 0] = .25 * as_lab(hsv)[..., 0]
    return lab


def classify_patches(samples, base, device):
    median = patch_medians(samples)
    h, s, v = torch.as_tensor(median, dtype=torch.float32, device=device).unbind(-1)
    palette = torch.as_tensor(base, dtype=torch.float32, device=device)
    hsv_cost = distances(h, s, v, palette, torch.minimum, torch.abs)
    lab = torch.as_tensor(sticker_lab(median), device=device)
    delta = lab[..., None, :] - torch.as_tensor(sticker_lab(base), device=device)
    lab_cost = delta.square().sum(-1)
    score = lab_cost / 34**2 + hsv_cost / 6
    cost, label = score.min(-1)
    skin = (h >= 2) & (h <= 24) & (s > 36) & (s < 140)
    purple = (h >= 132) & (h <= 166) & (s > 60)
    unknown = skin | purple | (v <= 24) | (cost > 2.4)
    return label.masked_fill(unknown, -1).cpu().numpy()


def classify_cpu(samples, base):
    return classify_patches(samples, base, "cpu")


@torch.inference_mode()
def classify_batch(samples, base):
    return classify_patches(np.stack(samples), base, DEVICE)


def as_lab(hsv):
    pixels=np.ascontiguousarray(hsv,dtype=np.uint8).reshape(-1,1,3)
    bgr=cv2.cvtColor(pixels,cv2.COLOR_HSV2BGR).astype(np.float32)/255
    return cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB).reshape(hsv.shape)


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
            raise ValueError("All six colors must be visible during calibration. Rotate the cube to show each color.")
        palette = np.stack([np.median(group, axis=0) for group in self.samples]).astype("float32")
        palette[:, 0] %= 180
        return palette


def orientation_algs():
    """Shortest whole-cube rotation for each visible (up, front, right) triple."""
    home = (0, 2, 1)
    rotations = {home: ""}
    queue = deque([home])
    while queue:
        pose = queue.popleft()
        for axis in "xyz":
            up, front, right = pose
            for suffix in ("", "2", "'"):
                # URFDLB indices place opposite centers three positions apart.
                if axis == "x":
                    up, front = front, (up + 3) % 6
                elif axis == "y":
                    front, right = right, (front + 3) % 6
                else:
                    up, right = (right + 3) % 6, up
                target = (up, front, right)
                if target not in rotations:
                    rotations[target] = (rotations[pose] + " " + axis + suffix).strip()
                    queue.append(target)
    return rotations


ORIENTATIONS = orientation_algs()


class Tracker:
    def __init__(self, initial):
        self.orientation = ""
        self.state = initial
        self.candidates = None
        self.pending = None
        self.count = 0
        self.first_ms = 0
        self.last_match = None
        self.started = False
        self.terminal_hits = 0
        self.hint = "Looking for cube faces."

    def observe(self, labels, ms):
        centers = labels[[4, 13, 22]]
        self.orientation = ORIENTATIONS.get(tuple(centers), self.orientation)
        poses = [indices for pose,indices in VIEWS.items()
                 if all(color < 0 or color == face for color,face in zip(centers,pose))]
        visible = labels >= 0
        visible[[4, 13, 22]] = False
        classified = int((labels >= 0).sum())
        prefix = f"{classified}/27 stickers \u00b7 "
        self.terminal_hits = self.terminal_hits if self.state == SOLVED else 0
        if not poses or not (centers >= 0).any() or classified < 20:
            self.pending, self.count = None, 0
            self.terminal_hits = 0
            if not poses:
                reason = "Face centers disagree on orientation"
            elif not (centers >= 0).any():
                reason = "No readable face center"
            else:
                reason = "Need at least 20 known stickers"
            self.hint = prefix + reason
            return None
        if self.candidates is None:
            states = [self.state] + [apply(alg, self.state) for alg in TRANSITIONS]
            self.candidates = np.array([np.frombuffer(s, np.uint8) for s in states])
        # A lone center fixes the face but leaves four possible rotations.
        # Compare row/column changes in every compatible orientation. Tied
        # moves stay pending until additional stickers distinguish them.
        obs = self.candidates[:,np.asarray(poses)[:,visible]]
        mismatches = obs != labels[visible]
        pose_errors = mismatches.sum(-1)
        errors = pose_errors.min(1)
        win = int(errors.argmin())
        matched = classified - int(errors[win])
        if matched < 20:
            best_pose = int(pose_errors[win].argmin())
            per_face = np.zeros(27, dtype=bool)
            per_face[visible] = mismatches[win, best_pose]
            counts = per_face.reshape(3, 9).sum(axis=1)
            detail = ", ".join(f"{face} {n}" for face, n in zip("UFR", counts) if n)
            self.hint = prefix + f"Rejected: {matched} matches" + (f"; mismatches {detail}" if detail else "")
        elif win and errors[0] - errors[win] < 2:
            self.hint = prefix + "Turn improves fewer than two stickers"
        elif win and np.partition(errors, 1)[1] == errors[win]:
            self.hint = prefix + "Ambiguous turn"
        else:
            self.hint = ""
        if self.hint:
            self.pending, self.count = None, 0
            self.terminal_hits = 0
            return None
        if not win:
            self.started = True
            self.last_match = ms
            self.pending, self.count = None, 0
            self.terminal_hits = self.terminal_hits + 1 if self.state == SOLVED and errors[0] == 0 else 0
            self.hint = prefix + ("Matched SOLVED" if self.state == SOLVED else "Matched current state")
            return None
        if not self.started:
            self.hint = prefix + "Show the starting cube state."
            return None
        move = TRANSITIONS[win - 1]
        if self.pending != move:
            self.pending, self.count, self.first_ms = move, 1, ms
            self.full_observation = True
        else:
            self.count += 1
        self.full_observation &= bool(errors[win] == 0)
        if self.count < 2:
            self.hint = prefix + f"Confirming {' '.join(move)} ({self.count}/2), {matched} matches"
            return None
        self.state = apply(move, self.state)
        self.pending, self.candidates, self.count = None, None, 0
        self.terminal_hits = 2 if self.state == SOLVED and self.full_observation and errors[win] == 0 else 0
        self.last_match = ms
        self.hint = prefix + f"Detected {' '.join(move)} (2/2), {matched} matches"
        return {"turns": move, "ms": self.first_ms}


def reconstruct(frames: deque, scramble, base, duration, progress, grid_scale=1.):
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
                samples.append(patches(frame, base=base, grid_scale=grid_scale))
                times.append(ms)
                del frame
            if samples:
                for ms, labels in zip(times, classify_batch(samples, base)):
                    if ms - last_evidence > 650:
                        raise ValueError("Tracking was interrupted. Too few visible stickers to distinguish the intervening turns.")
                    move = tracker.observe(labels, ms)
                    if tracker.last_match is not None:
                        last_evidence = tracker.last_match
                    if move:
                        for i, token in enumerate(move["turns"]):
                            moves.append({"move": token, "ms": move["ms"], "stm": int(i == 0)})
            progress(round(100*(total - len(frames))/max(total, 1)))
        if not moves or tracker.state != SOLVED or tracker.terminal_hits < 2 or duration - last_evidence > 650:
            raise ValueError("Solved state could not be verified. Hold the finished cube in view before stopping.")
        if apply([m["move"] for m in moves], apply(scramble)) != SOLVED:
            raise ValueError("Move replay did not reach the solved state.")
        return moves
    finally:
        frames.clear()

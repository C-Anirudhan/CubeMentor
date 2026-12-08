"""Three-face sticker observations and evidence-gated outer-turn tracking."""
from collections import deque
from dataclasses import dataclass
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

# Hybrid vision tuning:
# - best.pt controls the whole-cube pose / three visible face polygons.
# - yoro.pt only detects sticker colors inside those polygons.
# Slightly enlarge the projected 3x3 sampling grid so it reaches farther toward
# the physical sticker centers. 1.0 is the old size.
POSE_GRID_SCALE = 1.12
POSE_BOX_PAD = 0.025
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
    """Legacy box preview for callers without detected sticker planes."""
    x, y, right, bottom = box
    vertices = np.float32([[.5,0], [1,.24], [1,.76], [.48,1], [0,.76], [0,.24], [.48,.46]])
    vertices *= [right-x, bottom-y]
    gray = cv2.cvtColor(bgr[y:bottom, x:right], cv2.COLOR_BGR2GRAY)
    vertices[6] = refine_junction(gray, vertices[6], vertices[[1,3,5]])
    vertices += [x,y]
    return vertices[[[0,1,6,5], [5,6,3,4], [6,1,2,3]]]


def sticker_quads(hsv, base):
    h, s, v = np.moveaxis(hsv.astype(np.float32), -1, 0)
    cost = distances(h, s, v, base, np.minimum, np.abs)
    labels = cost.argmin(axis=-1)
    valid = (cost.min(axis=-1) < 4) & (v > 35)
    valid &= ~((h >= 132) & (h <= 166) & (s > 60))
    valid &= ~((h >= 2) & (h <= 24) & (s > 36) & (s < 140))
    edges = cv2.Canny(hsv[..., 2], 28, 75)
    quads = []
    for color in range(6):
        region = (valid & (labels == color)).astype(np.uint8)
        for mask in (region, region * (edges == 0)):
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if not 12 < area < mask.size*.14:
                    continue
                hull = cv2.convexHull(contour)
                quad = cv2.approxPolyDP(hull, .05*cv2.arcLength(hull, True), True).reshape(-1, 2)
                if len(quad) != 4 or area < .80*cv2.contourArea(hull):
                    continue
                center = quad.mean(axis=0)
                if not any(np.linalg.norm(center-old.mean(0)) < .18*np.sqrt(area) for old in quads):
                    quads.append(quad)
    return np.asarray(sorted(quads, key=cv2.contourArea, reverse=True)[:96], dtype=np.float32)


def lattice_faces(quads):
    """Fit a projective lattice to six or more distinct sticker centers."""
    if len(quads) < 6:
        return []
    points = quads.mean(axis=1)
    a,b,c,d = quads.transpose(1,0,2)
    basis = np.stack([(b+c-a-d)*.5, (c+d-a-b)*.5], axis=-1)
    areas = np.abs(np.linalg.det(basis))
    basis[areas < 2] = np.eye(2)
    local = np.einsum("nij,nkj->nki", np.linalg.inv(basis), points[None]-points[:,None])
    offsets = np.array([(x,y) for y in range(-2,3) for x in range(-2,3)])
    delta = local[:,None] / 1.12 - offsets[None,:,None]
    distance = np.square(delta).sum(-1)
    ratio = areas[None] / np.maximum(areas[:,None], 1)
    distance = np.where(((ratio>.38) & (ratio<2.6))[:,None], distance, 100)
    ids = distance.argmin(-1).reshape(-1,5,5)
    errors = distance.min(-1).reshape(-1,5,5)
    windows = np.lib.stride_tricks.sliding_window_view(errors,(3,3),axis=(1,2))
    votes = (windows < .4**2).sum(axis=(-1,-2))
    rank = votes - np.minimum(windows,.4**2).mean(axis=(-1,-2))
    grid = np.float32([[(x+.5)/3,(y+.5)/3] for y in range(3) for x in range(3)])
    faces, supports = [], []
    for n in np.argsort(-rank.ravel()):
        k,y,x = np.unravel_index(n, votes.shape)
        if votes[k,y,x] < 6 or len(faces) >= 9:
            break
        keep = windows[k,y,x].ravel() < .4**2
        matched = ids[k,y:y+3,x:x+3].ravel()[keep]
        support = set(matched)
        if len(support)<6 or any(len(support & prev)>=4 for prev in supports):
            continue
        H, inliers = cv2.findHomography(grid[keep], points[matched], cv2.RANSAC,
                                        max(1.5, .16*np.sqrt(areas[k])))
        if H is None or inliers.sum()<6:
            continue
        face = cv2.perspectiveTransform(UNIT[None], H)[0]
        if cv2.isContourConvex(face) and cv2.contourArea(face, oriented=True)>0:
            supports.append(support)
            faces.append(face)
    return faces


def silhouette_faces(quads):
    """Infer a projective junction from opposite contour edges when stickers merge."""
    if len(quads) < 6:
        return []
    hull = cv2.convexHull(quads.reshape(-1,2))
    perimeter = cv2.arcLength(hull, True)
    for tolerance in (.012, .020, .032):
        corners = cv2.approxPolyDP(hull, tolerance*perimeter, True).reshape(-1,2)
        if len(corners) == 6:
            break
    else:
        return []
    origin = corners.mean(0)
    scale = np.ptp(corners, axis=0).max()
    pts = np.column_stack(((corners-origin)/scale, np.ones(6)))
    centers = quads.mean(1)
    best, planes = np.inf, []
    for parity in (0,1):
        v = np.roll(pts,parity,axis=0)
        edges = np.cross(v,np.roll(v,-1,axis=0))
        lines = [np.cross(v[i], np.cross(edges[(i+1)%6],edges[(i+4)%6])) for i in (1,3,5)]
        lines = np.array(lines)
        lines /= np.maximum(np.linalg.norm(lines[:,:2],axis=1,keepdims=True),1e-9)
        joint = np.linalg.lstsq(lines[:,:2],-lines[:,2],rcond=None)[0]*scale+origin
        if cv2.pointPolygonTest(hull,tuple(joint),False) <= 0:
            continue
        verts = np.roll(corners,parity,axis=0)
        faces = [np.float32([verts[(i-1)%6],verts[i],verts[(i+1)%6],joint]) for i in (0,2,4)]
        distances_to_grid = []
        for face in faces:
            transform = cv2.getPerspectiveTransform(UNIT,face)
            grid = cv2.perspectiveTransform(GRID[None],transform)[0]
            distances_to_grid.append(np.linalg.norm(centers[:,None]-grid,axis=-1).min(1))
        error = np.median(np.min(distances_to_grid,axis=0))
        if error < best:
            best, planes = error, faces
    return planes


def align_faces(faces):
    """Orient grids by shared edges, preserving the cube's handedness."""
    if faces is None or len(faces) == 0:
        return []
    rotated = np.concatenate([np.roll(faces,i,axis=1) for i in range(4)])
    ids = np.tile(np.arange(len(faces)),4)
    heights = rotated.mean(axis=1)[:,1]
    best, triple = .38, None
    best_pair, pair = .25, None
    for i, top in enumerate(rotated):
        def seam(edge, candidates):
            return np.linalg.norm(candidates-edge, axis=2).max(axis=1)/max(1,np.linalg.norm(edge[0]-edge[1]))
        front = seam(top[[3,2]], rotated[:,[0,1]])
        right = seam(top[[2,1]], rotated[:,[0,1]])
        for f in np.flatnonzero((ids!=ids[i]) & (heights>=heights[i]) & (front<.38)):
            if front[f] < best_pair:
                best_pair, pair = front[f], [(0,top),(1,rotated[f])]
            for r in np.flatnonzero((ids!=ids[i]) & (ids!=ids[f]) & (heights>=heights[i]) & (right<best)):
                error = max(front[f],right[r],np.linalg.norm(rotated[f,2]-rotated[r,3]) /
                            max(1,np.linalg.norm(rotated[f,1]-rotated[f,2])))
                if error < best:
                    best, triple = error, [top.copy(), rotated[f].copy(), rotated[r].copy()]
    if triple is None:
        return pair or [(0,faces[0])]
    u,f,r = triple
    u[2] = f[1] = r[0] = (u[2]+f[1]+r[0])/3
    u[3] = f[0] = (u[3]+f[0])/2
    u[1] = r[1] = (u[1]+r[1])/2
    f[2] = r[3] = (f[2]+r[3])/2
    return list(enumerate(triple))



@lru_cache(maxsize=1)
def load_pose_model(path, modified):
    """Load the user's original Rubik's-cube pose checkpoint (best.pt)."""
    from ultralytics import YOLO
    model = YOLO(str(path))
    names = {int(k): str(v).strip().lower() for k, v in model.names.items()}
    expected = {0: "cube", 1: "face"}
    if model.task != "pose" or names != expected:
        raise ValueError(
            f"{path.name} is not the original cube pose checkpoint. "
            f"Expected task='pose', names={expected}; got task={model.task!r}, names={names}"
        )
    return model


def _pose_path():
    """Locate the original custom pose detector without confusing it with YORO."""
    directory = Path(__file__).resolve().parents[1] / ".local" / "models"
    candidates = (
        directory / "best.pt",
        directory / "bootstrap.pt",
        directory / "cube-pose.pt",
    )
    errors = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            load_pose_model(path, path.stat().st_mtime_ns)
            return path
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(
            "No compatible cube pose checkpoint found. Put your original pose best.pt at "
            f"{directory / 'best.pt'}. Incompatible checkpoints: " + " | ".join(errors)
        )
    return None


@torch.inference_mode()
def pose_cube_box(bgr):
    """Detect the complete cube using the original best.pt pose model."""
    path = _pose_path()
    if path is None:
        return None, None

    model = load_pose_model(path, path.stat().st_mtime_ns)
    result = model.predict(
        bgr,
        imgsz=640,
        device=0 if DEVICE == "cuda" else "cpu",
        classes=[0],
        verbose=False,
        conf=.25,
        iou=.50,
        max_det=1,
    )[0]

    if result.boxes is None or len(result.boxes) == 0:
        return None, None

    height, width = bgr.shape[:2]
    x1, y1, x2, y2 = result.boxes.xyxy[0].detach().cpu().tolist()

    # A tiny expansion prevents the 3D face grid from looking too small when
    # the detector box hugs the plastic body tightly.
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = POSE_BOX_PAD * bw, POSE_BOX_PAD * bh
    x1 -= pad_x
    y1 -= pad_y
    x2 += pad_x
    y2 += pad_y

    bounds = [
        max(0, int(x1)),
        max(0, int(y1)),
        min(width, int(np.ceil(x2))),
        min(height, int(np.ceil(y2))),
    ]
    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None, None

    return bounds, float(result.boxes.conf[0].detach().cpu())


def pose_face_slots(bgr, box):
    """Generate the stable U/F/R camera-space planes from the pose cube box."""
    if box is None:
        return []
    faces = box_faces(bgr, box)
    return [(0, faces[0]), (1, faces[1]), (2, faces[2])]


YORO_COLOR_TO_INDEX = {
    "white": 0,
    "red": 1,
    "green": 2,
    "yellow": 3,
    "orange": 4,
    "blue": 5,
}


def _class_name(name):
    """Normalize Ultralytics class labels such as `Cube face` / `cube_face`."""
    return str(name).strip().lower().replace("_", " ").replace("-", " ")


@lru_cache(maxsize=1)
def load_yoro_model(path, modified):
    """Load and validate the YORO YOLOv8-nano OBB checkpoint."""
    from ultralytics import YOLO
    model = YOLO(str(path))
    names = {_class_name(v) for v in model.names.values()}
    required = set(YORO_COLOR_TO_INDEX) | {"cube face"}
    if model.task != "obb" or not required.issubset(names):
        raise ValueError(
            f"{path.name} is not a YORO OBB checkpoint. "
            f"Expected classes {sorted(required)}, got task={model.task!r}, names={sorted(names)}"
        )
    return model


def _yoro_path():
    """Find YORO weights without accidentally selecting the old pose checkpoint."""
    directory = Path(__file__).resolve().parents[1] / ".local" / "models"
    candidates = (directory / "yoro.pt", directory / "rubik-yolo.pt")
    errors = []
    for path in candidates:
        if not path.exists():
            continue
        try:
            load_yoro_model(path, path.stat().st_mtime_ns)
            return path
        except ValueError as exc:
            errors.append(str(exc))
    if errors:
        raise ValueError(
            "No compatible YORO checkpoint found. Put YORO best.pt at "
            f"{directory / 'yoro.pt'}. Incompatible checkpoints: " + " | ".join(errors)
        )
    return None


def _bounds_from_quads(quads, shape):
    if not len(quads):
        return None
    height, width = shape[:2]
    points = np.asarray(quads, dtype=np.float32).reshape(-1, 2)
    x1, y1 = np.floor(points.min(axis=0)).astype(int)
    x2, y2 = np.ceil(points.max(axis=0)).astype(int)
    bounds = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
    return bounds if bounds[2] > bounds[0] and bounds[3] > bounds[1] else None


@torch.inference_mode()
def yoro_observations(bgr):
    """Run YORO for sticker/color detections only.

    Important: YORO's `cube face` class is a visible-face hint, not a whole-cube
    detector. Whole-cube bounds are therefore built from sticker detections.
    """
    path = _yoro_path()
    if path is None:
        return None, None, [], []

    model = load_yoro_model(path, path.stat().st_mtime_ns)
    result = model.predict(
        bgr,
        imgsz=960,
        device=0 if DEVICE == "cuda" else "cpu",
        verbose=False,
        conf=.20,
        iou=.45,
        max_det=120,
    )[0]
    if result.obb is None or len(result.obb) == 0:
        return None, None, [], []

    quads = result.obb.xyxyxyxy.detach().cpu().numpy().astype(np.float32)
    classes = result.obb.cls.detach().cpu().numpy().astype(int)
    confs = result.obb.conf.detach().cpu().numpy().astype(np.float32)

    face_quads, face_confs, stickers = [], [], []
    for quad, class_id, conf in zip(quads, classes, confs):
        name = _class_name(result.names[int(class_id)])
        area = max(1.0, abs(float(cv2.contourArea(quad))))

        if name == "cube face":
            face_quads.append(quad)
            face_confs.append(float(conf))
            continue

        if name not in YORO_COLOR_TO_INDEX:
            continue

        center = quad.mean(axis=0)
        stickers.append({
            "quad": quad,
            "center": center,
            "color": YORO_COLOR_TO_INDEX[name],
            "confidence": float(conf),
            "area": area,
        })

    # Reject only extreme size outliers. Do NOT crop to a face box here:
    # side/top stickers can lie far outside any one `cube face` prediction.
    if stickers:
        areas = np.asarray([s["area"] for s in stickers], dtype=np.float32)
        med = float(np.median(areas))
        if med > 0:
            stickers = [
                s for s in stickers
                if .18 * med <= s["area"] <= 5.0 * med
            ]

    # Whole visible cube extent comes from ALL sticker detections.
    if stickers:
        box_source = [s["quad"] for s in stickers]
    elif face_quads:
        box_source = face_quads
    else:
        box_source = []

    box = _bounds_from_quads(box_source, bgr.shape)

    # Prefer cube-face confidence when available, otherwise sticker confidence.
    confidence = max(
        face_confs,
        default=max((s["confidence"] for s in stickers), default=0.0),
    )

    return box, confidence, face_quads, stickers


def yoro_sticker_quads(stickers, box=None):
    """Return every accepted YORO sticker OBB.

    `box` is intentionally ignored: the visible-cube extent is derived from the
    stickers themselves, so filtering by a single face ROI would delete side/top
    faces.
    """
    if not stickers:
        return np.empty((0, 4, 2), dtype=np.float32)
    return np.asarray([s["quad"] for s in stickers], dtype=np.float32)


def fuse_yoro_probabilities(fallback, grids, stickers, width, height):
    """Make YORO color detections primary while retaining HSV/Lab for missed tiles."""
    probabilities = np.asarray(fallback, dtype=np.float32).copy()
    if not stickers:
        return StickerLabels(probabilities)

    # Each detected sticker is assigned to at most one projected 3x3 cell.
    candidates = []
    for face_index, grid in grids:
        absolute = grid * np.float32([width, height])
        for cell, point in enumerate(absolute):
            global_index = face_index * 9 + cell
            best = None
            for n, sticker in enumerate(stickers):
                distance = float(np.linalg.norm(point - sticker["center"]))
                radius = max(4.0, .75 * np.sqrt(sticker["area"]))
                inside = cv2.pointPolygonTest(sticker["quad"], tuple(map(float, point)), False) >= 0
                if inside or distance <= radius:
                    rank = distance / radius - (.35 if inside else 0)
                    if best is None or rank < best[0]:
                        best = (rank, n)
            if best is not None:
                candidates.append((best[0], global_index, best[1]))

    used_cells, used_stickers = set(), set()
    for _, index, sticker_id in sorted(candidates):
        if index in used_cells or sticker_id in used_stickers:
            continue
        used_cells.add(index)
        used_stickers.add(sticker_id)
        sticker = stickers[sticker_id]
        conf = float(np.clip(sticker["confidence"], .45, .98))
        target = sticker["color"]
        yoro_p = np.full(6, (1.0 - conf) / 5.0, dtype=np.float32)
        yoro_p[target] = conf
        # Detection class is primary; HSV/Lab only contributes a small stabilizer.
        probabilities[index] = .85 * yoro_p + .15 * probabilities[index]
        probabilities[index] /= probabilities[index].sum()

    return StickerLabels(probabilities)




def _candidate_face_from_seed(stickers, seed_index):
    """Fit one 3x3 projective face using a sticker as the local lattice seed.

    Returns (face_quad, support_indices, score). The support is expressed in
    indices into the input `stickers` list.
    """
    if len(stickers) < 6:
        return None, set(), -np.inf

    quads = np.asarray([s["quad"] for s in stickers], dtype=np.float32)
    points = np.asarray([s["center"] for s in stickers], dtype=np.float32)
    confs = np.asarray([s["confidence"] for s in stickers], dtype=np.float32)

    seed = quads[seed_index]
    a, b, c, d = seed
    basis = np.stack([(b + c - a - d) * .5, (c + d - a - b) * .5], axis=-1)
    if abs(np.linalg.det(basis)) < 2:
        return None, set(), -np.inf

    # Express all detected sticker centers in the local coordinate system
    # implied by the seed OBB. This gives us candidate integer lattice offsets.
    local = np.einsum(
        "ij,kj->ki",
        np.linalg.inv(basis),
        points - points[seed_index],
    )

    offsets = np.asarray([(x, y) for y in range(-2, 3) for x in range(-2, 3)], dtype=np.float32)
    delta = local[:, None, :] / 1.12 - offsets[None, :, :]
    dist2 = np.square(delta).sum(axis=-1)

    nearest_offset = dist2.argmin(axis=1)
    nearest_error = dist2.min(axis=1)

    # Populate a 5x5 lattice around the seed, keeping the highest-confidence
    # detection for each lattice cell.
    cell_best = {}
    for i, (offset_id, err) in enumerate(zip(nearest_offset, nearest_error)):
        if err > .48 ** 2:
            continue
        ox, oy = offsets[offset_id].astype(int)
        key = (int(ox), int(oy))
        rank = float(err) - .12 * float(confs[i])
        if key not in cell_best or rank < cell_best[key][0]:
            cell_best[key] = (rank, i, float(err))

    if len(cell_best) < 6:
        return None, set(), -np.inf

    # Examine each 3x3 subwindow of the 5x5 local lattice.
    best = None
    canonical = np.float32([[(x + .5) / 3, (y + .5) / 3]
                            for y in range(3) for x in range(3)])

    for y0 in range(-2, 1):
        for x0 in range(-2, 1):
            src = []
            dst = []
            ids = []
            errors = []
            weights = []

            for gy in range(3):
                for gx in range(3):
                    key = (x0 + gx, y0 + gy)
                    if key not in cell_best:
                        continue
                    _, idx, err = cell_best[key]
                    src.append(((gx + .5) / 3, (gy + .5) / 3))
                    dst.append(points[idx])
                    ids.append(idx)
                    errors.append(err)
                    weights.append(confs[idx])

            if len(ids) < 6:
                continue

            src = np.asarray(src, dtype=np.float32)
            dst = np.asarray(dst, dtype=np.float32)

            sticker_area = np.median([
                stickers[i]["area"] for i in ids
            ])
            threshold = max(2.0, .18 * np.sqrt(float(sticker_area)))

            H, inliers = cv2.findHomography(src, dst, cv2.RANSAC, threshold)
            if H is None or inliers is None:
                continue

            inliers = inliers.ravel().astype(bool)
            if int(inliers.sum()) < 6:
                continue

            face = cv2.perspectiveTransform(UNIT[None], H)[0]
            if not cv2.isContourConvex(face):
                continue
            area = abs(float(cv2.contourArea(face)))
            if area < 25:
                continue

            # Reject extremely elongated projective quads that usually come from
            # mixing stickers from different visible faces.
            edges = np.roll(face, -1, axis=0) - face
            lengths = np.linalg.norm(edges, axis=1)
            if lengths.min() < 4 or lengths.max() / max(lengths.min(), 1e-6) > 4.5:
                continue

            support = {ids[i] for i, ok in enumerate(inliers) if ok}
            mean_err = float(np.mean(np.asarray(errors)[inliers]))
            mean_conf = float(np.mean(np.asarray(weights)[inliers]))
            score = 3.0 * len(support) + 2.0 * mean_conf - 4.0 * mean_err

            # Prefer candidates that explain the seed itself.
            if seed_index in support:
                score += .75

            if best is None or score > best[0]:
                best = (score, face.astype(np.float32), support)

    if best is None:
        return None, set(), -np.inf
    return best[1], best[2], best[0]


def _candidate_faces(stickers, limit=18):
    """Generate a ranked list of distinct face candidates from the current sticker set."""
    if len(stickers) < 6:
        return []

    candidates = []
    seen = []

    for seed in range(len(stickers)):
        face, support, score = _candidate_face_from_seed(stickers, seed)
        if face is None or len(support) < 6:
            continue

        support_key = tuple(sorted(support))
        center = np.asarray(face, dtype=np.float32).mean(axis=0)

        duplicate = False
        for prev_support, prev_center in seen:
            overlap = len(set(support_key) & set(prev_support))
            if overlap >= min(len(support_key), len(prev_support)) - 1:
                if np.linalg.norm(center - prev_center) < 14:
                    duplicate = True
                    break
        if duplicate:
            continue

        # Higher score is better. Favor larger support sets slightly.
        quality = float(score) + .35 * len(support)
        candidates.append({
            "face": np.asarray(face, dtype=np.float32),
            "support": set(support),
            "score": quality,
            "center": center,
        })
        seen.append((support_key, center))

    candidates.sort(key=lambda c: c["score"], reverse=True)
    return candidates[:limit]


def _faces_share_too_much(a, b):
    """Whether two face candidates overlap too heavily to coexist."""
    overlap = len(a["support"] & b["support"])
    if overlap >= 3:
        return True
    if overlap == 2:
        # Allow only tiny overlap; projected centers must still be clearly separate.
        return np.linalg.norm(a["center"] - b["center"]) < 20
    return False


def _combination_score(combo):
    """Score a 1/2/3-face combination jointly instead of greedily."""
    unique = set().union(*(c["support"] for c in combo))
    overlap = sum(len(a["support"] & b["support"]) for i, a in enumerate(combo) for b in combo[i+1:])

    total_score = sum(c["score"] for c in combo)
    total_faces = len(combo)
    center_spread = 0.0
    if len(combo) >= 2:
        centers = np.asarray([c["center"] for c in combo], dtype=np.float32)
        d = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
        center_spread = float(d[np.triu_indices(len(combo), 1)].mean())

    # Prefer more distinct covered stickers and more faces, but strongly penalize overlap.
    return (
        5.0 * len(unique)
        + 3.0 * total_faces
        + total_score
        + 0.03 * center_spread
        - 8.0 * overlap
    )


def yoro_face_planes(stickers, box=None):
    """Extract up to three visible faces from the full sticker set.

    Instead of greedily removing the best face and hoping the rest survive,
    generate many face candidates first, then choose the best non-overlapping
    combination of up to three faces.
    """
    filtered = [
        sticker for sticker in stickers
        if sticker["confidence"] >= .20
    ]

    if len(filtered) < 6:
        return []

    candidates = _candidate_faces(filtered)
    if not candidates:
        return []

    best_combo = ()
    best_score = -np.inf

    # Evaluate 1-face, 2-face, and 3-face combinations.
    n = len(candidates)
    for i in range(n):
        combo1 = (candidates[i],)
        score1 = _combination_score(combo1)
        if score1 > best_score:
            best_combo, best_score = combo1, score1

        for j in range(i + 1, n):
            a, b = candidates[i], candidates[j]
            if _faces_share_too_much(a, b):
                continue
            combo2 = (a, b)
            score2 = _combination_score(combo2)
            if score2 > best_score:
                best_combo, best_score = combo2, score2

            for k in range(j + 1, n):
                c = candidates[k]
                if _faces_share_too_much(a, c) or _faces_share_too_much(b, c):
                    continue
                combo3 = (a, b, c)
                score3 = _combination_score(combo3)
                if score3 > best_score:
                    best_combo, best_score = combo3, score3

    return [item["face"] for item in best_combo]


def _order_faces_geometrically(faces):
    """Assign camera-space U/F/R slots from detected projective planes."""
    if not faces:
        return []

    faces = [np.asarray(f, dtype=np.float32) for f in faces]
    centers = np.asarray([f.mean(axis=0) for f in faces], dtype=np.float32)

    if len(faces) == 1:
        # Keep a single face visible without pretending the model found all 3.
        return [(1, faces[0])]

    # Topmost center is camera-space U.
    top_idx = int(np.argmin(centers[:, 1]))
    others = [i for i in range(len(faces)) if i != top_idx]

    if len(others) == 1:
        # Decide whether the remaining face is front or right by x position.
        idx = others[0]
        slot = 1 if centers[idx, 0] <= centers[top_idx, 0] else 2
        return [(0, faces[top_idx]), (slot, faces[idx])]

    # For three faces, lower-left is front and lower-right is right.
    others = sorted(others, key=lambda i: centers[i, 0])
    front_idx = others[0]
    right_idx = others[-1]

    return [
        (0, faces[top_idx]),
        (1, faces[front_idx]),
        (2, faces[right_idx]),
    ]


@torch.inference_mode()
def detect(frame, base, grid_scale=1.):
    bgr = frame.to_ndarray(format="bgr24")
    h, w = bgr.shape[:2]

    # Keep enough source resolution for YORO sticker detection while preserving
    # the same coordinate space for both models.
    scale = min(1.0, 960 / max(h, w))
    if scale < 1:
        bgr = cv2.resize(
            bgr, None, fx=scale, fy=scale,
            interpolation=cv2.INTER_AREA
        )

    if CUDA_CV:
        gpu = cv2.cuda_GpuMat()
        gpu.upload(bgr)
        hsv = cv2.cuda.cvtColor(gpu, cv2.COLOR_BGR2HSV).download()
    else:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Geometry comes ONLY from the original custom pose model.
    pose_box, pose_confidence = pose_cube_box(bgr)
    slots = pose_face_slots(bgr, pose_box)

    # YORO is now sticker/color-only. Its face predictions are ignored.
    _, yoro_confidence, _, stickers = yoro_observations(bgr)

    # Slightly expand the 3x3 sampling grid inside each best.pt-derived face.
    effective_grid_scale = float(grid_scale) * POSE_GRID_SCALE

    confidence = (
        pose_confidence
        if pose_confidence is not None
        else yoro_confidence
    )

    return sample_faces(
        hsv,
        slots,
        base,
        pose_box,
        confidence,
        effective_grid_scale,
        yoro_stickers=stickers,
    )


def sample_grid(hsv, quad, grid_scale=1., x_offset=0.):
    transform = cv2.getPerspectiveTransform(UNIT, np.asarray(quad, dtype=np.float32))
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


_PROB_HISTORY = deque(maxlen=3)
_LAST_SLOT_IDS = None


def sample_faces(hsv, slots, base, box, model_conf, grid_scale, yoro_stickers=None):
    global _LAST_SLOT_IDS
    samples = np.zeros((27, len(OFFSETS), 3), np.uint8)
    grids = []
    height, width = hsv.shape[:2]

    slot_ids = tuple(i for i, _ in slots)
    if slot_ids != _LAST_SLOT_IDS:
        _PROB_HISTORY.clear()
        _LAST_SLOT_IDS = slot_ids
    for i, quad in slots:
        samples[i*9:i*9+9], grid = sample_grid(hsv, quad, grid_scale)
        grids.append((i, grid))

    fallback = classify_cpu(samples, base)
    labels = fuse_yoro_probabilities(
        fallback.probabilities, grids, yoro_stickers or [], width, height
    )

    current_p = np.asarray(labels.probabilities, dtype=np.float32)
    if len(slots) >= 2:
        _PROB_HISTORY.append(current_p)
        if len(_PROB_HISTORY) >= 2:
            labels = StickerLabels(np.mean(np.stack(_PROB_HISTORY), axis=0))
    else:
        _PROB_HISTORY.clear()
    dots = [point for i, grid in grids for point in grid.round(4).tolist()]
    centers = tuple(labels[[4, 13, 22]])
    locked = any(all(a == b for a, b in zip(centers, pose) if a >= 0) for pose in VIEWS)
    face_info = []
    dot_colors = []
    for (_, quad), (i, grid) in zip(slots, grids):
        dot_colors.extend(labels[i*9:i*9+9].tolist())
        face = {"name": "UFR"[i], "at": grid[4].tolist(), "support": 0.,
                "polygon": (np.asarray(quad) / [width, height]).round(4).tolist()}
        face_info.append(face)
        # Support is primarily the fraction of confident fused labels. Keep the
        # old color-margin term as a fallback signal for missed YORO stickers.
        fused = labels[i*9:i*9+9]
        face["support"] = max(
            float(np.mean(fused >= 0)),
            face_support(samples[i*9:i*9+9], fused, base)
        )
    bounds = (np.array(box) / [width, height, width, height]).clip(0, 1).tolist() if box is not None else None
    return samples, {
        "probabilities": labels.probabilities.tolist(),
        "dots": dots, "dotColors": dot_colors, "box": bounds, "faces": face_info,
        "modelConfidence": model_conf,
        "rawStickerCount": len(yoro_stickers or []),
        "visibleFaceCount": len(slots),
        "geometrySource": "best.pt" if len(slots) else "none",
        "stickerSource": "yoro.pt",
        "gridScale": float(grid_scale),
        "locked": bool(any(c >= 0 for c in centers) and locked)
    }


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


def cube_box(bgr):
    """Compatibility wrapper: complete cube bounds come from original best.pt."""
    return pose_cube_box(bgr)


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
    cost = score.min(-1).values
    skin = (h >= 2) & (h <= 24) & (s > 36) & (s < 140)
    purple = (h >= 132) & (h <= 166) & (s > 60)
    unknown = skin | purple | (v <= 24) | (cost > 2.4)
    # Mixed pixels (motion, fingers, boundaries) reduce confidence continuously.
    chroma = samples[..., 0].astype(np.float32)
    hue_error = np.abs(chroma - median[..., 0, None])
    unstable = (np.minimum(hue_error, 180-hue_error) > 12) & (samples[...,1] > 60)
    unstable |= np.abs(samples[...,2].astype(np.float32)-median[...,2,None]) > 60
    consistency = np.clip(1 - 1.4*unstable.mean(axis=-1), 0, 1)
    weight = torch.as_tensor(consistency, dtype=torch.float32, device=device)
    weight *= torch.exp(-.25*cost).masked_fill(unknown, 0)
    probabilities = torch.softmax(-4*score, dim=-1)
    return (weight[...,None]*probabilities + (1-weight[...,None])/6).cpu().numpy()


class StickerLabels(np.ndarray):
    """Keep calibrated labels compatible with existing callers and carry their likelihoods."""
    def __new__(cls, probabilities):
        labels = np.where(probabilities.max(-1) >= .45, probabilities.argmax(-1), -1)
        instance = labels.view(cls)
        instance.probabilities = probabilities
        return instance


def classify_cpu(samples, base):
    return StickerLabels(classify_patches(samples, base, "cpu"))


@torch.inference_mode()
def classify_batch(samples, base):
    return StickerLabels(classify_patches(np.stack(samples), base, DEVICE))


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


class Observation:
    def __init__(self, probabilities):
        self.p = np.asarray(probabilities, dtype=np.float32)
        self.logs = np.log(np.clip(self.p, .002, 1))
        self.labels = np.where(self.p.max(1) >= .45, self.p.argmax(1), -1)
        self.known = int((self.labels >= 0).sum())
        self.centers = tuple(self.labels[[4,13,22]])
        self.views = [view for pose,view in VIEWS.items()
                      if all(c < 0 or c == f for c,f in zip(self.centers,pose))]
        self.usable = bool(self.views and max(self.centers)>=0 and self.known>=12)

    def scores(self, states):
        # Marginal color evidence, maximizing over compatible camera orientations.
        scores = np.full(len(states), -np.inf)
        matches = np.zeros(len(states), dtype=int)
        for view in self.views:
            expected = states[:,view]
            likelihood = self.logs[np.arange(27),expected].sum(axis=1)
            better = likelihood > scores
            matches[better] = (expected[better] == self.labels).sum(axis=1)
            scores = np.maximum(scores,likelihood)
        return scores, matches


@dataclass(slots=True)
class MovePath:
    previous: "MovePath | None"
    turns: tuple
    ms: int
    depth: int


@dataclass(slots=True)
class Hypothesis:
    state: bytes
    score: float
    path: MovePath | None


def transitions(algorithms):
    identity = bytes(range(54))
    return np.array([list(apply(alg,identity)) for alg in algorithms])


EDGES = [()] + TRANSITIONS
EDGE_PERMS = transitions(EDGES)
# For a short missing interval, score every distinct two-turn successor before
# pruning. Opposite commuting turns have the same endpoint; retain one order.
DOUBLE_EDGES = []
_seen = {bytes(p.astype(np.uint8)) for p in EDGE_PERMS}
for _a in PERMS:
    for _b in PERMS:
        if _a[0] == _b[0]:
            continue
        _perm = apply((_a,_b), bytes(range(54)))
        if _perm not in _seen:
            DOUBLE_EDGES.append((_a,_b))
            _seen.add(_perm)
BRIDGE_EDGES = EDGES + DOUBLE_EDGES
BRIDGE_PERMS = transitions(BRIDGE_EDGES)


def advance(beam, obs, ms, width, *, bridge=False, live=False, endpoint=None):
    edges, perms = (BRIDGE_EDGES, BRIDGE_PERMS) if bridge else (EDGES, EDGE_PERMS)
    states = np.frombuffer(b"".join(h.state for h in beam),np.uint8).reshape(-1,54)
    successors = states[:,perms].reshape(-1,54)
    emissions, _ = obs.scores(successors)
    scores = emissions.reshape(len(beam),-1) + np.array([h.score for h in beam])[:,None]
    # Penalize unsupported turns; a hold has zero transition cost.
    lengths = np.array([len(alg) for alg in edges])
    scores -= np.where(lengths == 0, 0, 3.0 + (lengths-1)*1.5)
    if live:
        depths = np.array([h.path.depth if h.path else 0 for h in beam])
        scores[depths[:,None] + lengths > 2] = -np.inf
    if endpoint is not None:
        scores.ravel()[np.any(successors != np.frombuffer(endpoint,np.uint8),axis=1)] = -np.inf

    output, seen = [], set()
    for index in np.argsort(-scores.ravel(),kind="stable"):
        parent, step = divmod(int(index), len(edges))
        value = scores[parent,step]
        if not np.isfinite(value):
            break
        state = successors[index].tobytes()
        if state in seen:
            continue
        seen.add(state)
        path = beam[parent].path
        if step:
            path = MovePath(path, edges[step], ms, (path.depth if path else 0)+len(edges[step]))
        output.append(Hypothesis(state,float(value),path))
        if len(output) == width:
            break
    if output:
        best = output[0].score
        for h in output:
            h.score -= best
    return output


def path_events(path):
    events = []
    while path:
        events.append(path)
        path = path.previous
    return events[::-1]


class Tracker:
    def __init__(self, initial):
        self.state = initial
        self.beam = [Hypothesis(initial,0,None)]
        self.orientation = ""
        self.started = False
        self.pending = None
        self.count = 0
        self.last_match = None
        self.hint = "Looking for cube faces."
        self.gap = False
        self.first_ms = 0

    def _event(self, turns, ms):
        """Return one authoritative move event after self.state has been updated."""
        return {
            "turns": tuple(turns),
            "ms": int(ms),
            # Expose the committed 54-sticker state as JSON-safe integers too.
            # Existing callers that only use turns/ms remain compatible.
            "state": list(self.state),
        }

    def _startup_successor(self, obs, current_matches):
        """Find a strong single-turn successor when the initial lock was missed."""
        candidates = []
        states = []

        for move in PERMS:
            state = apply((move,), self.state)
            candidates.append(move)
            states.append(state)

        if not states:
            return None, None, 0

        packed = np.frombuffer(b"".join(states), np.uint8).reshape(-1, 54)
        _, matches = obs.scores(packed)
        best = int(np.argmax(matches))
        matched = int(matches[best])

        # Require the successor to explain at least two more visible stickers
        # than the current state, using the same 20/27 confidence gate as normal tracking.
        if matched < 20 or matched - int(current_matches) < 2:
            return None, None, matched

        return candidates[best], states[best], matched

    def observe(self, labels, ms):
        probabilities = getattr(labels, "probabilities", None)
        if probabilities is None:
            values = np.asarray(labels)
            if values.shape == (27,6):
                probabilities = values
            else:
                # Also accept hard observations from legacy callers.
                probabilities = np.full((27,6),.002)
                probabilities[np.arange(27), values.clip(0,5)] = .99
                probabilities[values < 0] = 1/6

        obs = Observation(probabilities)
        self.orientation = ORIENTATIONS.get(obs.centers, self.orientation)
        prefix = f"{obs.known}/27 stickers \u00b7 "

        if not obs.usable or obs.known < 20:
            self.pending, self.count, self.gap = None,0,True
            self.hint = prefix + "Need compatible centers and 20 known stickers"
            return None

        current = int(obs.scores(np.frombuffer(self.state,np.uint8)[None])[1][0])

        # Startup behavior:
        # 1. If the camera sees the expected initial state, lock normally.
        # 2. If the user already performed the first scramble move, test every
        #    legal single-turn successor and recover that move instead of waiting
        #    forever for the old state to reappear.
        if not self.started:
            if current >= 20:
                self.started = True
                self.last_match = ms
                self.pending, self.count = None, 0
                self.beam = [Hypothesis(self.state,0,None)]
                self.hint = prefix + "Matched starting state"
                return None

            move, successor, matched = self._startup_successor(obs, current)
            if move is None:
                self.pending, self.count = None, 0
                self.hint = prefix + f"Looking for starting state or first move ({matched} best matches)"
                return None

            if self.pending != successor:
                self.pending = successor
                self.count = 0
                self.first_ms = ms

            self.count += 1
            if self.count < 2:
                self.hint = prefix + f"Confirming first move {move}"
                return None

            # Commit before emitting. This keeps tracker.state, scramble progress,
            # and the virtual cube synchronized to the exact same transition.
            self.state = successor
            self.started = True
            self.last_match = ms
            self.pending, self.count = None, 0
            self.gap = False
            self.beam = [Hypothesis(self.state,0,None)]
            self.hint = prefix + f"Detected first move {move}, {matched} matches"
            return self._event((move,), self.first_ms)

        new = advance(self.beam,obs,ms,16,bridge=self.gap,live=True)
        if not new:
            self.pending, self.count, self.gap = None, 0, True
            self.hint = prefix + "No valid transition candidate"
            return None

        winner = new[0]
        matched = int(obs.scores(np.frombuffer(winner.state,np.uint8)[None])[1][0])

        # A fast pair can occur between two individually clear frames. Try
        # the wider transition set before treating the observation as noise.
        if matched < 20 and not self.gap:
            bridged = advance(self.beam,obs,ms,16,bridge=True,live=True)
            if bridged:
                new = bridged
                winner = new[0]
                matched = int(obs.scores(np.frombuffer(winner.state,np.uint8)[None])[1][0])

        self.gap = False
        self.beam = new

        if matched < 20 or winner.state == self.state or matched-current < 2:
            self.count, self.pending = 0,None
            if matched < 20:
                self.hint = prefix + f"Rejected: {matched} matches"
                self.gap = True
            elif winner.state == self.state:
                self.last_match = ms
                self.hint = prefix + ("Matched SOLVED" if self.state == SOLVED else "Matched current state")
            else:
                self.hint = prefix + "Turn improves fewer than two stickers"
            return None

        if self.pending != winner.state:
            self.count, self.pending, self.first_ms = 0,winner.state,ms

        self.count += 1
        if self.count < 2 or (len(new)>1 and -new[1].score < 2):
            self.hint = prefix + "Confirming turn"
            return None

        moves = tuple(m for event in path_events(winner.path) for m in event.turns)

        if len(moves) == 2 and moves not in TRANSITIONS:
            # Expose one scramble waypoint at a time while keeping the internal
            # beam ready to confirm the second move.
            first, second = moves
            self.state = apply((first,), self.state)
            tail = MovePath(None,(second,),ms,1)
            self.beam = [
                Hypothesis(winner.state,0,tail),
                Hypothesis(self.state,-2,None)
            ]
            self.pending, self.count = winner.state,1
            self.last_match = ms
            self.hint = prefix + f"Detected {first}; confirming {second}"
            return self._event((first,), self.first_ms)

        # Normal committed transition. Update state FIRST, then return the event,
        # so any session/frontend consumer sees the new cube state immediately.
        self.state = winner.state
        self.last_match = ms
        self.count, self.pending = 0,None
        self.beam = [Hypothesis(self.state,0,None)]
        self.hint = prefix + f"Detected {' '.join(moves)}, {matched} matches"
        return self._event(moves, self.first_ms)


def reconstruct(frames: deque, scramble, base, duration, progress, grid_scale=1.):
    """Forward Viterbi beam with a known initial state and a hard final-state constraint."""
    total = len(frames)
    observations = []
    try:
        while frames:
            probs, stamps = [], []
            for _ in range(min(16, len(frames))):
                ms, frame = frames.popleft()
                if ms <= duration:
                    # Use YORO for reconstruction too. The old implementation
                    # extracted HSV patches here and classified them later.
                    _, overlay = detect(frame, base, grid_scale)
                    probs.append(np.asarray(overlay["probabilities"], dtype=np.float32))
                    stamps.append(ms)
                del frame
            if probs:
                observations.extend(zip(stamps, probs))
            progress(round(80*(total-len(frames))/max(1,total)))
    finally:
        frames.clear()

    usable = [(i,ms,o) for i,(ms,p) in enumerate(observations)
              if (o := Observation(p)).usable]
    if not usable or duration-usable[-1][1]>650:
        raise ValueError("No readable final cube state.")
    final = usable[-1][2]
    solved_matches = final.scores(np.frombuffer(SOLVED,np.uint8)[None])[1][0]
    if solved_matches < 20 or solved_matches < final.known-1:
        raise ValueError("The final observation does not support SOLVED.")
    beam = [Hypothesis(apply(scramble),0,None)]
    previous = -1
    for n,(i,ms,obs) in enumerate(usable):
        endpoint = SOLVED if n == len(usable)-1 else None
        beam = advance(beam,obs,ms,64,bridge=i>previous+1,endpoint=endpoint)
        if not beam:
            raise ValueError("No observed path from the scramble to SOLVED.")
        previous = i
        progress(80+round(20*(n+1)/len(usable)))
    moves = []
    for event in path_events(beam[0].path):
        for i,token in enumerate(event.turns):
            moves.append({"move":token,"ms":event.ms,"stm":int(i==0 or event.turns not in TRANSITIONS)})
    if not moves or apply([m["move"] for m in moves],apply(scramble)) != SOLVED:
        raise ValueError("Move replay did not reach the solved state.")
    return moves

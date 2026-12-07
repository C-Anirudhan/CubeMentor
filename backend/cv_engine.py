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



def sticker_quads(hsv, base):
    """Segment calibrated colors across the frame, retaining compact convex stickers."""
    data = torch.as_tensor(hsv, device=DEVICE).float()
    h, s, v = data.unbind(-1)
    cost, label = distances(h, s, v, torch.as_tensor(base, device=DEVICE), torch.minimum, torch.abs).min(-1)
    purple = (h >= 132) & (h <= 166) & (s > 60)
    skin = (h >= 2) & (h <= 24) & (s > 36) & (s < 140)
    valid = (cost < 3.4) & (v > 48) & ~purple & ~skin
    regions = torch.where(valid, label + 1, 0).byte().cpu().numpy()
    mask = regions.copy()
    # Recover seams between neighboring stickers of the same color.
    edges = cv2.Canny(hsv[:, :, 2], 28, 75)
    mask[edges != 0] = 0
    quads, uniform = [], []
    for color in range(1, 7):
        # A solved face may have very little seam contrast after WebRTC encoding.
        # Recover its outer plane from the connected same-color region.
        merged = cv2.morphologyEx((regions==color).astype('uint8'),cv2.MORPH_CLOSE,
                                  np.ones((5,5),np.uint8))
        blobs,_ = cv2.findContours(merged,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for blob in blobs:
            area = cv2.contourArea(blob)
            if area<160 or area>mask.size*.8:
                continue
            hull = cv2.convexHull(blob)
            q = cv2.approxPolyDP(hull,.033*cv2.arcLength(hull,True),True).reshape(-1,2)
            if len(q)==4 and area>.86*cv2.contourArea(hull):
                uniform.append(q if cv2.contourArea(q,oriented=True)>0 else q[::-1])
        contours, _ = cv2.findContours((mask == color).astype('uint8'), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 18 or area > mask.size*.14:
                continue
            hull = cv2.convexHull(contour)
            if area < .81*cv2.contourArea(hull):
                continue
            q = cv2.approxPolyDP(hull, .047*cv2.arcLength(hull, True), True).reshape(-1, 2)
            if len(q) == 4 and cv2.contourArea(q) >= .76*area:
                quads.append(q if cv2.contourArea(q, oriented=True)>0 else q[::-1])
    return (np.asarray(sorted(quads,key=cv2.contourArea,reverse=True)[:128],dtype=np.float32),
            sorted(uniform,key=cv2.contourArea,reverse=True)[:12])


def lattice_faces(quads):
    """Vote on 3×3 lattices in sticker-local coordinates; refit support with a homography."""
    if len(quads) < 6:
        return []
    q = torch.as_tensor(quads, device=DEVICE)
    centers = q.mean(1)
    u = (q[:,1]+q[:,2]-q[:,0]-q[:,3])*.5
    v = (q[:,2]+q[:,3]-q[:,0]-q[:,1])*.5
    basis = torch.stack([u,v], dim=-1)
    # Pairwise displacement clustering in each observed sticker's affine frame.
    safe = torch.linalg.det(basis).abs()>4
    basis = torch.where(safe[:,None,None],basis,torch.eye(2,device=DEVICE))
    relative = torch.linalg.solve(basis,(centers[None]-centers[:,None]).transpose(1,2)).transpose(1,2)
    offsets = torch.as_tensor(np.array([(x,y) for y in range(-2,3) for x in range(-2,3)]),
                              dtype=torch.float32,device=DEVICE)
    distance = torch.cdist(offsets.expand(len(q),-1,-1),relative/1.12)
    sizes = torch.linalg.det(basis).abs()
    ratio = sizes[None,:]/sizes[:,None]
    distance.masked_fill_((ratio.lt(.38)|ratio.gt(2.6))[:,None,:], 100.)
    error, nearest = distance.min(-1)
    e, ids = error.cpu().numpy().reshape(-1,5,5), nearest.cpu().numpy().reshape(-1,5,5)
    windows = np.lib.stride_tricks.sliding_window_view(e,(3,3),axis=(1,2))
    votes = (windows<.40).sum(axis=(-1,-2))
    order = np.argsort(-(votes-np.minimum(windows,.40).mean(axis=(-1,-2))).ravel())
    faces, used = [], []
    points = quads.mean(1)
    for index in order:
        k,y,x = np.unravel_index(index,votes.shape)
        if votes[k,y,x]<6 or len(faces)>=12:
            break
        keep = windows[k,y,x].ravel()<.40
        matched = ids[k,y:y+3,x:x+3].ravel()[keep]
        support = set(matched)
        if len(support)<6 or any(len(support & old)>=4 for old in used):
            continue
        transform, inliers = cv2.findHomography(GRID[keep],points[matched],cv2.RANSAC,
                                                 max(1.6,np.sqrt(cv2.contourArea(quads[k]))*.18))
        if transform is None or inliers.sum()<6:
            continue
        face = cv2.perspectiveTransform(UNIT[None],transform)[0]
        if not cv2.isContourConvex(face) or cv2.contourArea(face,oriented=True)<=0:
            continue
        faces.append(face)
        used.append(support)
    return faces


def adjacent_pair(faces):
    """Orient two visible planes around their common edge, in front/right slots."""
    best, pair = .22, None
    for i,a in enumerate(faces):
        for b in faces[i+1:]:
            for j in range(4):
                aa = np.roll(a,1-j,axis=0)
                cc = np.roll(b,-np.linalg.norm(b-aa[1],axis=1).argmin(),axis=0)
                span = max(1,np.linalg.norm(aa[1]-aa[2]))
                error = np.linalg.norm(aa[[1,2]]-cc[[0,3]],axis=1).max()/span
                if error<best:
                    pair,best = [aa,cc],error
    return pair


def ordered_faces(faces):
    """Find three quads sharing a physical corner and two endpoints on each seam."""
    if len(faces)<3:
        return None
    all_faces = np.stack(faces)
    rotated = np.concatenate([np.roll(all_faces,i,axis=1) for i in range(4)])
    ids = np.tile(np.arange(len(faces)),4)
    height = all_faces.mean(axis=1)[:,1]
    best, result = .31, None
    # Look up both shared edges before testing the third seam. Clutter usually
    # contributes isolated planes, which have no neighboring edge candidates.
    for index,top in enumerate(rotated):
        top_id = ids[index]
        eligible = (ids!=top_id) & (height[ids]>=height[top_id])
        def seam_errors(face_edge, candidates):
            length = max(1,np.linalg.norm(face_edge[1]-face_edge[0]))
            return np.linalg.norm(candidates-face_edge,axis=2).max(axis=1)/length
        front_err = seam_errors(top[[3,2]],rotated[:,[0,1]])
        right_err = seam_errors(top[[2,1]],rotated[:,[0,1]])
        for f in np.flatnonzero(eligible & (front_err<best)):
            for r in np.flatnonzero(eligible & (right_err<best) & (ids!=ids[f])):
                front,right = rotated[f],rotated[r]
                vertical = np.linalg.norm(front[2]-right[3])/max(1,np.linalg.norm(front[1]-front[2]))
                error = max(front_err[f],right_err[r],vertical)
                if error < best:
                    best,result = error,[top,front,right]
    return result


@torch.inference_mode()
def detect(frame, base):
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
    box,faces,model_conf = learned_faces(bgr)
    # Refine corner positions against visible stickers within the learned box.
    # A pose head still supplies face geometry when fingers break sticker contours.
    if box is not None:
        x,y,x2,y2 = box
        region = hsv[y:y2,x:x2]
    else:
        x,y = 0,0
        region = hsv
    stickers,uniform = sticker_quads(region,base)
    fitted = lattice_faces(stickers)
    shift = np.float32([x,y])
    fitted = [q+shift for q in fitted]
    sticker_faces = fitted.copy()
    uniform = [q+shift for q in uniform]
    for quad in faces:
        if not any(np.linalg.norm(q.mean(0)-quad.mean(0))<.4*np.sqrt(cv2.contourArea(quad)) for q in fitted):
            fitted.append(quad)
    faces=fitted
    ordered = ordered_faces(faces)
    if ordered is None and uniform:
        # Uniform planes require agreement at all three seams. An isolated blob
        # (for example a red book cover) is insufficient evidence for a cube.
        ordered = ordered_faces(faces+[q.astype('float32') for q in uniform])
    partial = [] if ordered else adjacent_pair(faces) or sorted(faces,key=cv2.contourArea,reverse=True)[:1]
    planes = ordered or partial
    samples, overlay = sample_faces(hsv, planes, base, box, model_conf)
    if model_conf is not None and not overlay["locked"] and sticker_faces:
        refined = (ordered_faces(sticker_faces) or adjacent_pair(sticker_faces)
                   or [max(sticker_faces, key=cv2.contourArea)])
        return sample_faces(hsv, refined, base, box, model_conf)
    return samples, overlay


def sample_faces(hsv, planes, base, box, model_conf):
    samples = np.zeros((27,49,3),np.uint8)
    grids = []
    offset = 1 if len(planes)==2 else 0
    for i,quad in enumerate(planes,start=offset):
        H = cv2.getPerspectiveTransform(UNIT,quad)
        # Warp each patch footprint as well as its center, so it scales and tilts with its face.
        uv = (GRID[:,None,:]+OFFSETS[None]*.012).astype('float32')
        xy = cv2.perspectiveTransform(uv,H)
        xs,ys = xy.round().astype(int).transpose(2,0,1)
        height,width = hsv.shape[:2]
        inside = (xs>=0)&(xs<width)&(ys>=0)&(ys<height)
        samples[i*9:i*9+9] = hsv[ys.clip(0,height-1),xs.clip(0,width-1)]*inside[...,None]
        grids.append((i,xy[:,24]/[width,height]))
    labels = classify_cpu(samples,base)
    dots = [point for i,grid in grids for point in grid[labels[i*9:i*9+9]>=0].round(4).tolist()]
    centers = tuple(labels[[4,13,22]])
    locked = any(all(a==b for a,b in zip(centers,pose) if a>=0) for pose in VIEWS)
    face_info=[]
    for i,grid in grids:
        if centers[i]>=0:
            # Confidence combines visible sticker coverage and separation of the
            # center color from its nearest alternative in calibrated Lab space.
            center_lab=np.median(as_lab(samples[i*9+4]),axis=0)
            nearest=np.sort(np.linalg.norm((as_lab(base)-center_lab)*[.5,1,1],axis=1))
            margin=max(0.,1-nearest[0]/max(nearest[1],1e-6))
            face_info.append({"name":"URFDLB"[centers[i]],"at":grid[4].tolist(),
                              "support":float(margin*np.mean(labels[i*9:i*9+9]>=0))})
    height,width=hsv.shape[:2]
    if box is None and planes:
        points=np.concatenate(planes)
        box=[*points.min(0),*points.max(0)]
    bounds=(np.array(box)/[width,height,width,height]).clip(0,1).tolist() if box is not None else None
    return samples, {"dots":dots,"box":bounds,"faces":face_info,"modelConfidence":model_conf,
                     "locked":bool(face_info and locked)}


@lru_cache(maxsize=1)
def load_pose_model(path, modified):
    from ultralytics import YOLO
    model=YOLO(str(path))
    if model.task!='pose' or model.names!={0:'cube',1:'face'}:
        raise ValueError('Expected a CubeMentor cube/face YOLO pose checkpoint.')
    return model


def learned_faces(bgr):
    directory=Path(__file__).resolve().parents[1]/'.local'/'models'
    path=directory/'best.pt'
    if not path.exists(): path=directory/'bootstrap.pt'
    if not path.exists(): return None,[],None
    model=load_pose_model(path,path.stat().st_mtime_ns)
    result=model.predict(bgr,imgsz=320,device=DEVICE,verbose=False,conf=.20,max_det=12)[0]
    boxes=result.boxes.data.cpu().numpy()
    cubes=boxes[boxes[:,-1]==0]
    if not len(cubes): return None,[],None
    x,y,x2,y2,conf,_=cubes[0]
    pad=.12*max(x2-x,y2-y)
    h,w=bgr.shape[:2]
    bounds=[max(0,int(x-pad)),max(0,int(y-pad)),min(w,int(x2+pad)+1),min(h,int(y2+pad)+1)]
    faces=[]
    for row,points in zip(boxes,result.keypoints.xy.cpu().numpy()):
        if row[-1]!=1 or not (bounds[0]<=points[:,0].mean()<bounds[2] and bounds[1]<=points[:,1].mean()<bounds[3]):
            continue
        if (points==0).all(axis=1).any(): continue
        hull=cv2.convexHull(points).reshape(-1,2)
        if len(hull)==4 and cv2.contourArea(hull)>80: faces.append(hull)
    return bounds,faces,float(conf)


def patches(frame, accelerated=True, base=BASE):
    return detect(frame,base)[0]


def distances(h, s, v, base, minimum, absolute):
    dh = absolute(h[..., None] - base[:, 0])
    dh = minimum(dh, 180 - dh)
    score = (dh/9)**2 + ((s[..., None] - base[:, 1])/88)**2 + ((v[..., None] - base[:, 2])/135)**2
    score[..., 0] = (s/60)**2 + ((v - base[0, 2])/120)**2
    return score


def classify_cpu(samples, base):
    h, s, v = np.moveaxis(samples.astype("float32"), -1, 0)
    lab=as_lab(samples)
    score=np.square((lab[...,None,:]-as_lab(base))*[.5,1,1]).sum(-1)
    good = (v > 44) & ~((h >= 132) & (h <= 166) & (s > 60)) & (score.min(-1) < 34**2)
    labels = np.where(good, score.argmin(-1), 6)
    votes = (labels[..., None] == np.arange(6)).sum(-2)
    return np.where(votes.max(-1) >= samples.shape[-2]*.72, votes.argmax(-1), -1)


@torch.inference_mode()
def classify_batch(samples, base):
    data = torch.as_tensor(np.stack(samples), device=DEVICE, dtype=torch.float32)
    h, s, v = data.unbind(-1)
    lab=torch.as_tensor(as_lab(np.stack(samples)),device=DEVICE)
    palette=torch.as_tensor(as_lab(base),device=DEVICE)
    score=((lab[...,None,:]-palette)*lab.new_tensor([.5,1,1])).square().sum(-1)
    cost, labels = score.min(-1)
    good = (v > 44) & ~((h >= 132) & (h <= 166) & (s > 60)) & (cost < 34**2)
    votes = ((labels[..., None] == torch.arange(6, device=DEVICE)) & good[..., None]).sum(-2)
    count, color = votes.max(-1)
    return color.masked_fill(count < data.shape[-2]*.72, -1).cpu().numpy()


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
        self.hint = "Looking for cube faces."

    def observe(self, labels, ms):
        centers = labels[[4, 13, 22]]
        poses = [indices for pose,indices in VIEWS.items()
                 if all(color < 0 or color == face for color,face in zip(centers,pose))]
        visible = labels >= 0
        self.terminal_hits = self.terminal_hits if self.state == SOLVED else 0
        if not poses or not (centers>=0).any() or visible.sum()<5:
            self.pending, self.count = None, 0
            self.terminal_hits = 0
            self.hint = "Searching for a visible face center."
            return None
        if self.candidates is None:
            states = [self.state] + [apply(alg, self.state) for alg in TRANSITIONS]
            self.candidates = np.array([np.frombuffer(s, np.uint8) for s in states])
        # A lone center fixes the face but leaves four possible rotations.
        # Compare row/column changes in every compatible orientation. Tied
        # moves stay pending until additional stickers distinguish them.
        obs = self.candidates[:,np.asarray(poses)[:,visible]]
        errors = (obs != labels[visible]).sum(-1).min(1)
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
            self.terminal_hits = self.terminal_hits + 1 if self.state == SOLVED and errors[0] == 0 else 0
            self.hint = "Tracking cube"
            return None
        if not self.started:
            self.hint = "Show the starting cube state."
            return None
        move = TRANSITIONS[win - 1]
        if self.pending != move:
            self.pending, self.count, self.first_ms = move, 1, ms
            self.full_observation = bool(errors[win] == 0)
            return None
        self.state = apply(move, self.state)
        self.pending, self.candidates = None, None
        self.terminal_hits = 2 if self.state == SOLVED and self.full_observation and errors[win] == 0 else 0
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
                samples.append(patches(frame, base=base))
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

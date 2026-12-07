"""Train a cube-box and four-corner face model. Run from the project root."""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
from backend.cv_engine import cv2

MODELS = Path(__file__).resolve().parents[1] / ".local" / "models"
COLORS = np.float32([[235,235,235],[28,35,218],[42,163,28],[28,215,242],[18,126,253],[204,71,36]])
SIZE = 320
UNIT = np.float32([[0,0],[1,0],[1,1],[0,1]])


def ordered(points):
    center = points.mean(0)
    delta = points-center
    points = points[np.argsort(np.arctan2(delta[:,1], delta[:,0]))]
    return np.roll(points,-points[:,1].argmin(),axis=0)


def synthetic(rng):
    image = np.full((SIZE,SIZE,3),rng.integers(0,195,3),np.uint8)
    for _ in range(15):
        a,b = rng.integers(0,SIZE,(2,2))
        cv2.rectangle(image,a,b,rng.integers(0,255,3).tolist(),-1)
    rotation,_ = cv2.Rodrigues(rng.normal(size=3)*2)
    faces = []
    scale = rng.uniform(22,64)
    center = rng.uniform(scale*1.8,SIZE-scale*1.8,2)
    for axis in range(3):
        for sign in (-1,1):
            normal = rotation[:,axis]*sign
            if normal[2]>-.12:
                continue
            xyz = np.zeros((4,3))
            xyz[:,axis]=sign
            xyz[:,(axis+1)%3]=UNIT[:,0]*2-1
            xyz[:,(axis+2)%3]=UNIT[:,1]*2-1
            camera = xyz@rotation.T
            quad = ordered((center+scale*camera[:,:2]/(1+camera[:,2:]/8)).astype('float32'))
            faces.append(quad)
            cv2.fillConvexPoly(image,quad.astype(int),(76,28,82))
            H=cv2.getPerspectiveTransform(UNIT,quad)
            solid=rng.random()<.45
            for i in range(9):
                cell=(UNIT*.94+[i%3+.03,i//3+.03])/3
                poly=cv2.perspectiveTransform(cell.astype('float32')[None],H)[0]
                color=COLORS[axis*2+int(sign>0) if solid else rng.integers(6)]*rng.uniform(.74,1.05)
                cv2.fillConvexPoly(image,poly.round().astype(int),color.clip(0,255).tolist())
    return image,faces


def photo_faces(path):
    """Collect four corner clicks per visible face, with annotations cached beside the photo."""
    import json
    import tkinter as tk
    from PIL import Image, ImageTk, ImageOps
    rgb=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    rgb.thumbnail((850,700))
    sidecar=path.with_suffix(path.suffix+'.faces.json')
    if sidecar.exists():
        faces=np.asarray(json.loads(sidecar.read_text()),np.float32)*rgb.size
    else:
        root=tk.Tk()
        root.title(f"{path.name} — click four corners of each visible face; Enter saves, Backspace undoes")
        canvas=tk.Canvas(root,width=rgb.width,height=rgb.height)
        canvas.pack()
        picture=ImageTk.PhotoImage(rgb)
        canvas.create_image(0,0,image=picture,anchor='nw')
        clicks=[]
        def click(event):
            if len(clicks)<12:
                clicks.append((event.x,event.y))
                canvas.create_text(event.x,event.y,text=str(len(clicks)),fill='lime',tags='p'+str(len(clicks)))
        def undo(event):
            if clicks:
                canvas.delete('p'+str(len(clicks))); clicks.pop()
        accepted=[]
        def save(event):
            if len(clicks) in (4,8,12):
                accepted.extend(clicks); root.destroy()
        canvas.bind('<Button-1>',click)
        root.bind('<BackSpace>',undo);root.bind('<Return>',save);root.mainloop()
        if not accepted:
            raise SystemExit('Annotation cancelled.')
        faces=np.asarray(accepted,np.float32).reshape(-1,4,2)
        sidecar.write_text(json.dumps((faces/rgb.size).tolist()))
    if faces.ndim!=3 or faces.shape[1:]!=(4,2) or not 1<=len(faces)<=3:
        raise ValueError(f'Invalid face annotations: {sidecar}')
    return cv2.cvtColor(np.array(rgb),cv2.COLOR_RGB2BGR),faces


def write_sample(folder,split,i,image,faces,rng):
    height,width=image.shape[:2]
    pts=np.concatenate(faces)
    center=(pts.min(0)+pts.max(0))/2
    matrix=cv2.getRotationMatrix2D(tuple(center.astype(float)),rng.uniform(-180,180),1)
    rotated=cv2.transform(pts[None],matrix)[0]
    matrix*=rng.uniform(.28,.85)*SIZE/max(np.ptp(rotated,axis=0))
    moved=cv2.transform(pts[None],matrix)[0]
    matrix[:,2]+=rng.uniform(-moved.min(0),SIZE-moved.max(0))
    out=cv2.warpAffine(image,matrix,(SIZE,SIZE),borderValue=image[0,0].tolist())
    faces=[ordered(cv2.transform(f.astype('float32')[None],matrix)[0]) for f in faces]
    pts=np.concatenate(faces)
    if rng.random()<.55:
        anchor=rng.uniform(pts.min(0),pts.max(0)).astype(int)
        cv2.ellipse(out,tuple(anchor),(int(rng.uniform(.09,.32)*np.ptp(pts,axis=0).max()),rng.integers(4,12)),
                    rng.uniform(0,180),0,360,[83,125,179],-1)
    if rng.random()<.4:
        kernel=np.zeros((5,5),np.float32);kernel[2]=.2
        out=cv2.filter2D(out,-1,kernel if rng.random()<.5 else kernel.T)
    rows=[]
    for cls,p in [(0,pts)]+[(1,f) for f in faces]:
        lo,hi=p.min(0)/SIZE,p.max(0)/SIZE
        keypoints=np.zeros((4,3))
        if cls:
            keypoints[:,:2]=p/SIZE;keypoints[:,2]=2
        rows.append(' '.join(map(str,[cls,*((hi+lo)/2),*(hi-lo),*keypoints.flatten()])))
    if not cv2.imwrite(str(folder/'images'/split/f'{i}.jpg'),out):
        raise OSError('Could not write training image')
    (folder/'labels'/split/f'{i}.txt').write_text('\n'.join(rows))


def main():
    from ultralytics import YOLO
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--photos',type=Path,help='Folder of ten calibration JPG/PNG photos')
    parser.add_argument('--bootstrap',action='store_true',help='Train on generated cubes only')
    parser.add_argument('--minutes',type=float,default=1.55,help='Training-loop budget in minutes')
    parser.add_argument('--weights',default='yolov8n-pose.pt')
    args=parser.parse_args()
    if not torch.cuda.is_available(): parser.error('CUDA PyTorch is required')
    if bool(args.photos)==args.bootstrap or args.minutes<=0: parser.error('Choose --photos DIR or --bootstrap and a positive budget')
    photos=[]
    if args.photos:
        files=sorted(p for p in args.photos.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
        if len(files)!=10: parser.error('Supply exactly ten cube photos')
        photos=[photo_faces(p) for p in files]
    MODELS.mkdir(exist_ok=True,parents=True)
    rng=np.random.default_rng(3050)
    with tempfile.TemporaryDirectory(dir=MODELS) as tmp:
        folder=Path(tmp)
        for split,count in [('train',96),('val',20)]:
            for kind in ['images','labels']: (folder/kind/split).mkdir(parents=True)
            pool=photos[:8] if split=='train' else photos[8:]
            for i in range(count):
                image,faces=pool[i%len(pool)] if pool and i%3!=0 else synthetic(rng)
                write_sample(folder,split,i,image,faces,rng)
        config=folder/'cube.yaml'
        config.write_text('path: '+folder.as_posix()+'\ntrain: images/train\nval: images/val\nnames: [cube, face]\nkpt_shape: [4, 3]\n')
        model=YOLO(args.weights)
        model.train(data=str(config),device=0,imgsz=SIZE,batch=8,epochs=100,time=args.minutes/60,
                    workers=0,amp=False,plots=False,mosaic=0,fliplr=0,project=str(folder),name='run',
                    pretrained=True,optimizer='AdamW',lr0=.001,verbose=False)
        weights=Path(model.trainer.best)
        target=MODELS/('bootstrap.pt' if args.bootstrap else 'best.pt')
        staged=folder/'validated.pt'
        shutil.copyfile(weights,staged)
        YOLO(staged)
        os.replace(staged,target)
        print(f'Saved {target}')


if __name__=='__main__':
    main()

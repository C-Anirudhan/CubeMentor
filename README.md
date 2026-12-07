# CubeMentor

```text
CubeMentor/
├── backend/
│   ├── __init__.py
│   ├── cube.py
│   ├── cv_engine.py
│   ├── local_tls.py
│   ├── main.py
│   ├── mobile_cam.html
│   ├── requirements.txt
│   ├── session.py
│   └── tests/test_vision.py
├── public/
│   └── cube.svg
├── src/
│   ├── components/
│   │   ├── Archive.tsx
│   │   ├── CameraHUD.tsx
│   │   ├── CubeView.tsx
│   │   ├── ReconstructionViewer.tsx
│   │   ├── ScrambleDisplay.tsx
│   │   └── TimerStage.tsx
│   ├── utils/
│   │   ├── cfopAnalyzer.ts
│   │   └── db.ts
│   ├── App.tsx
│   ├── main.tsx
│   ├── style.css
│   ├── types.ts
│   └── useStudioTimer.ts
├── .gitignore
├── index.html
├── package.json
├── package-lock.json
├── postcss.config.cjs
├── tailwind.config.cjs
├── tsconfig.json
├── vite.config.ts
└── README.md
```

The local installation also creates `.venv/`, `node_modules/`, `dist/`, and `.local/`. The last directory holds the laptop's TLS credentials. Browser solve history lives in IndexedDB under the origin where you use the studio. Use the same desktop address each time.

## Install on the RTX 3050 laptop

Use a recent NVIDIA driver, the Windows x64 CUDA Toolkit 13.0, Python 3.11 and Node.js 22.3 or newer with npm. These commands target PowerShell in the project root. The pinned Windows OpenCV wheel includes CUDA image processing. PyTorch's Windows wheel provides additional runtime DLLs which the engine registers before importing OpenCV. [PyTorch CUDA builds](https://pytorch.org/get-started/previous-versions/) · [OpenCV wheel build and prerequisites](https://github.com/cudawarped/opencv-python-cuda-wheels/releases/tag/4.13.0.20250811)

```powershell
uv venv --python 3.11 --seed .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
npm.cmd ci
npm.cmd run build
```

With a registered Python 3.11 installation, `py -3.11 -m venv .venv` also creates the environment. The CUDA PyTorch wheel is about 1.9 GB. Once installed, pairing, scrambles, fonts, playback and reconstruction work entirely on the local network.

## Launch

From the project root, run `.\.venv\Scripts\python.exe -m backend.train_cube_yolo --bootstrap` to train a starter YOLOv8-nano pose model. The first run downloads the pretrained pose weights. To fine-tune on your cube, put ten JPG or PNG photos in a folder and run `.\.venv\Scripts\python.exe -m backend.train_cube_yolo --photos "PATH_TO_PHOTOS"`. Click the four corners of each visible face and press Enter per photo. The trainer caches these annotations beside the photos, holds out two photos for validation, and saves the resulting checkpoint in `.local/models/best.pt`. The detector automatically prefers this checkpoint over `bootstrap.pt`. The default training-loop budget is 93 seconds. Setup, annotation and validation add wall-clock time.

Run the backend in one terminal.

```powershell
.\.venv\Scripts\python.exe -m backend.main
```

Start the frontend in a second terminal.

```powershell
npm.cmd run dev
```

Open [the desktop studio](http://127.0.0.1:5173). To serve the built bundle on the same desktop origin, use `npm.cmd run preview` in place of the dev server. FastAPI also serves the built dashboard at [the HTTPS desktop address](https://localhost:8443) when `dist/` exists at startup. That address has its own browser archive.

## Pair and calibrate

1. Connect the laptop and phone to the same Wi-Fi network. If Windows prompts, allow the backend Python process through the firewall for your private network. WebRTC needs local UDP connectivity as well as HTTPS on TCP port 8443.
2. Open **Camera link → Pairing setup** on the laptop. Transfer the public `.local/camera-ca.crt` to the phone and install it as a trusted CA. On iOS, install the profile and enable full trust for it under Certificate Trust Settings. Keep the private `.key` files on the laptop. Camera capture on a LAN address requires a secure browser context. [Browser camera requirements](https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getUserMedia)
3. Scan the studio QR code, allow camera access and tap **Connect rear camera**. The phone requests 1280 × 720 at 60 FPS with a 30 FPS fallback. The studio measures the delivered frame rate. **Show live video** opens a separate receive-only preview. Hiding it closes the preview peer and leaves the phone feed running.
4. Put the phone on a stand. Hold the cube anywhere in view. Amber dots show sticker candidates. Green dots indicate adjacent faces with compatible centers. Dots expire when observations stop. The default color scheme uses white up, green front and red right for scramble notation. Tracking uses the three visible centers to recognize a change of grip.
5. Open **Calibrate cube colors** and start the five-second scan. Rotate the solved cube far enough to show all six colors to the camera. Calibration reports missing colors and retains the last successful palette. The palette lasts for the backend session.

If a VPN or virtual adapter supplies the wrong address, set `$env:CUBE_LAN_IP = '192.168.1.25'` to the laptop's Wi-Fi IPv4 address before starting the backend. The server issues a leaf certificate for the selected IP at each launch and reuses the local CA. Scan the current QR after restarting.

## Time and review a solve

- Start each scramble from a solved cube. The scramble comes from `randomScrambleForEvent("333")`. Gray tokens mark confirmed waypoints. Rose tokens show the shortest outer-face recovery to the last confirmed waypoint. A pair of quarter turns can satisfy a half-turn token. [cubing.js scramble and player APIs](https://js.cubing.net/cubing/)
- Press **Space** to inspect. The display changes color at 8 and 12 seconds elapsed, with optional tones controlled in the header. Press **Space** again to start early, or let the 15.000-second deadline start the timer. **Escape** cancels inspection. The timer uses a monotonic clock and renders independently of camera updates.
- Keep the initial scramble and the finished cube briefly visible. Press **Space** to stop. You can time a solve without a phone. An incomplete recording or verification failure preserves the time and the reason in the archive.
- Select a verified solve for its 3D player. Seek by elapsed time, step by move, change playback speed, or click a move chip. Search the archive by date, time, scramble or moves. Deletion removes the record from this browser.
- Session metrics cover the local calendar day. Ao5 and Ao12 use the latest five or twelve solves and discard one fastest and one slowest time.

## Reconstruction and measurement

The detector segments calibrated colors across the whole image, suppresses purple and likely skin pixels, and extracts convex sticker candidates. PyTorch clusters neighboring candidates in the local coordinate frame of each sticker. RANSAC fits a perspective transform to each supported 3×3 lattice. Shared edges establish face orientation and each homography maps sticker patches into camera coordinates. Two adjacent centers can identify a regrip. Move confirmation requires repeated observations. The mobile and desktop previews receive normalized sticker dots through a WebRTC data channel during scramble tracking and calibration. Circular HSV distances, calibrated color prototypes, a purple exclusion range and sample voting handle stickerless faces. Scramble tracking scores legal successors of the current state against visible stickers. Recovery uses a reverse BFS table and a cancellable iterative-deepening search. Single-turn errors have an immediate inverse. Deeper searches run separately from camera ingestion, and their running time grows with the deviation.

During the solve, the backend retains decoded AV frames and timestamps in a bounded RAM deque. It performs no sticker classification or reconstruction in the solve loop. WebRTC decoding and an enabled desktop preview still consume resources. The capture limit is 3 GiB, approximately 39 seconds at 1280 × 720, 60 FPS, YUV420 before alignment overhead. Hitting the limit releases the recording and preserves the stopwatch. Abandoned recordings expire after ten minutes.

After stop, OpenCV CUDA performs color conversion and PyTorch CUDA classifies batches of sticker samples. Reconstruction consumes frames from the deque. Successful, ambiguous and failed jobs all release their frames. The live camera keeps its current preview frame while connected. The application writes no video or image recordings to disk.

Verification requires evidence of the starting scramble, observable legal transitions, a clear final three-face observation, and an independent replay to the full solved state. One viewpoint cannot uniquely distinguish every sequence hidden by hands, fast turns, motion blur or prolonged occlusion. A verified replay certifies a legal reconstruction consistent with the observations. End-to-end physical accuracy depends on lighting, visible sticker size, phone exposure and delivered FPS.

Move timestamps are relative to the solve start and reflect frame arrival at the laptop. Camera latency and Wi-Fi jitter affect split precision. Regrips are normalized to cube centers. A wide move appears as its opposite outer turn in that reference frame. A middle-slice turn is stored as two simultaneous opposite outer turns with one combined STM and two HTM. TPS uses HTM per second.

CFOP analysis tries all six cross colors, identifies permanently completed cross edges and corner–edge pairs, then finds last-layer orientation and permutation. It chooses the earliest stable sequence of milestones, retaining skipped stages at zero moves. These state-derived splits can differ from the solver's intended method. The final nonempty stage includes the time to stop the timer. Only structured timing, scramble, timestamped moves, verification status and analytics enter IndexedDB.

## Verify the installation

```powershell
.\.venv\Scripts\python.exe -c "from backend.cv_engine import hardware; print(hardware())"
.\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
.\.venv\Scripts\python.exe -m pip check
npm.cmd run build
```

On the target laptop, both `torchCuda` and `opencvCuda` should be true. The tests render synthetic BGR cube frames in memory and exercise all 24 orientations, purple rejection, calibration, shortest recovery, slice metrics, solve verification, capture limits, and buffer cleanup.

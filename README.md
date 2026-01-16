# Intelligent Exam Proctoring (Streamlit + FaceNet + YOLO)

Overview

- Streamlit app for proctoring exams using computer vision.
- Authenticates the candidate with FaceNet (facenet-pytorch) embeddings.
- Monitors live for:
  - Looking away (head pose heuristics).
  - Multiple faces in frame.
  - Cell phone or book presence (YOLOv8).

Features

- Enroll once, authenticate each session, then monitor.
- Auto-redirect to Monitor when authentication succeeds.
- Live annotated video with color-coded status chips and metrics.
- Examination UI side-by-side with live monitoring in the Monitor tab.
- Results tab shows exam score and monitoring summary with total time (seconds) spent looking away, with multiple faces, and with phone/book detected.
- Prevents enrolling the same face under a different name.


## Screenshots

- `screenshots/enroll.png`
- `screenshots/authenticate.png`
- `screenshots/monitor.png`
- `screenshots/result.png` 

Enrollment screen
![Enrollment](screenshots/enroll.png)

Authentication screen
![Authentication](screenshots/authenticate.png)

Monitor (live view + metrics)
![Monitor](screenshots/monitor.png)

Monitor status badges (example)
![Result](screenshots/result.png)

Prerequisites

- Python 3.10+ recommended.
- macOS/Linux/Windows supported; GPU is used automatically if available.

Recommended: use a virtual environment for dependency installment

macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -U pip setuptools wheel
pip install -r requirements.txt
```

Windows (PowerShell)

```powershell
py -3 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -U pip setuptools wheel
pip install -r requirements.txt
```

Run the app

```bash
streamlit run app.py
```

The app will open in your browser (http://localhost:8501).

Workflow

1. Enroll

   - Enter your full name.
   - Click “Capture and Enroll” to collect samples and build a FaceNet embedding.
   - The app stores `data/face_embedding.npy` and `data/profile.json`.

2. Authenticate

   - Start the camera and look straight.
   - On success, the app auto-redirects to Monitor and starts monitoring.

3. Monitor
   - The app flags:
     - Away (looking away based on facial keypoint heuristics).
     - Multiple faces (>1 detected).
     - Phone or book detected (YOLOv8).
   - Metrics update live; after submitting the exam you are redirected to the Results tab (no JSON persistence).

## How it works (implementation notes)

- Face mapping/authentication:
  - `proctor/face_auth.py` uses MTCNN to detect and align the largest face per frame.
  - It embeds each face with FaceNet (InceptionResnetV1), averages multiple samples into a single “face map” embedding, and saves it to `data/face_embedding.npy` with metadata in `data/profile.json`.
  - During authentication, `verify_frame` re-embeds the current frame and uses cosine similarity against the stored embedding with the profile threshold (default 0.8) to mark the user verified.
- Computer vision usage:
  - OpenCV (`cv2.VideoCapture`) streams frames to the UI in `app.py`.
  - MTCNN provides face detection + landmarks for head-pose heuristics.
  - YOLOv8n (`ultralytics`) detects prohibited objects (phone/book) in `proctor/monitor.py`.
- Face monitoring:
  - `ProctorMonitor.process_frame` tracks per-frame face counts, head pose (via `compute_head_pose_flags` in `proctor/utils.py`), and YOLO detections.
  - Rolling timers smooth detection (`RollingFlag`) before incrementing counters, and the monitor accumulates event counts + durations for the Results tab.
  - Annotated frames, badges, and metrics are rendered live in the Monitor tab.

Project structure (key files)

- `app.py` — Streamlit UI (enroll, authenticate, monitor).
- `proctor/`
  - `face_auth.py` — FaceNet enrollment/verification.
  - `monitor.py` — Per-frame monitoring and annotations.
  - `utils.py` — Helpers.
  - `ssl_bootstrap.py` — Uses certifi CA bundle for HTTPS downloads.
- `data/`
  - `profile.json` — enrolled user's name and threshold.
  - `face_embedding.npy` — saved FaceNet embedding for the enrolled user.
  - `models/inception_resnet_v1_vggface2.pth` — optional local FaceNet weights (to avoid downloads).

Model files and gitignored artifacts

- .gitignore entries:
  - `yolov8n.pt` — YOLOv8 model file. If you pre-download, place it at the repository root (same level as app.py). The app also auto-downloads/caches it; main.py loads from the root filename.
  - `face_embedding.npy` — generic ignore for a root-level file named face_embedding.npy. The app writes the embedding to `data/face_embedding.npy`. Do not place face_embedding.npy at the repo root; it belongs under data/.
- Optional FaceNet weights:
  - `data/models/inception_resnet_v1_vggface2.pth` — place here to avoid SSL/network downloads. The app will load it if present.

Notes

- CPU-only is fine; GPU is used automatically if available.
- YOLO runs at ~0.6s intervals by default; adjust `yolo_interval` in `proctor/monitor.py` for speed/accuracy trade-offs.
- Head pose heuristics (away detection) are in `proctor/utils.py`: `compute_head_pose_flags`; tune thresholds as needed.

Troubleshooting

- NumPy ABI error
  - If you see errors about modules compiled against NumPy 1.x, install NumPy < 2:
    - `pip install "numpy<2"`
- SSL certificate error during model download
  - `pip install certifi`
  - The app imports `proctor.ssl_bootstrap` to use certifi’s CA bundle.
  - macOS: run system certs installer once: `open -a "Install Certificates.command"` (in your Python framework folder).
- Camera not found
  - Change the VideoCapture index in app.py (`get_camera`) from 0 to 1 or 2.

Data and logs

- Enrolled profile:
  - `data/profile.json` ({"name": "...", "threshold": 0.8})
  - `data/face_embedding.npy`
- Monitoring sessions:
  - Presented in-app on the Results tab (seconds per condition and counts). No file persistence by default.

Security/behavior

- The app prevents enrolling the same face under a different name (embedding similarity check).
- If authentication fails, retry or re-enroll the profile.

Uninstall/reset

- Deactivate venv: `deactivate`
- Remove the venv folder to clean up: `rm -rf venv` (macOS/Linux), `rmdir /s /q venv` (Windows)
- Clear profile: use “Clear Existing Profile” in Enroll tab, or delete `data/profile.json` and `data/face_embedding.npy`.

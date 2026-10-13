# Football Vision — Pipeline Execution Guide (Run.md)

This document provides step-by-step instructions for running the Football Vision pipeline across all environments: **Production Distributed Setup (VPS + RunPod GPU)** and **Standalone / Local Direct Execution**.

---

## 1. Prerequisites & Required Weights

Ensure the required deep learning weights are placed in the `models/` directory:

| Model File | Purpose | Source / Notes |
|---|---|---|
| `models/yolo26l.pt` (or `yolov8m.pt`) | Player detection | Ultralytics YOLO checkpoint |
| `models/ball_best.pt` | Football detection | Custom fine-tuned ball detector |
| `models/yolo26l-pose.pt` | *(Optional)* Player 17-keypoint pose estimation | Used when head localization needs keypoints |
| `models/reid/prtreid-soccernet-baseline.pth.tar` | *(Optional)* Player body appearance ReID | Zenodo 10653453 (PRTreID) |
| `buffalo_l` / `adaface_ir101_webface12m.ckpt` | *(Optional)* Face recognition | InsightFace / AdaFace weights |

---

## 2. Environment Configuration (`.env`)

Create or update your `.env` (or `.env.runpod` on RunPod) with your infrastructure credentials:

```bash
# Redis task queue (points to your VPS IP)
REDIS_URL=redis://<VPS_IP>:6379/0
RQ_QUEUE=football

# TimescaleDB / PostgreSQL database
DB_DSN=postgresql+psycopg2://piccolo:piccolo_pass@<VPS_IP>:5432/football_vision
DB_URL=postgresql+psycopg2://piccolo:piccolo_pass@<VPS_IP>:5432/football_vision

# AWS S3 Storage
S3_BUCKET=football-vision-2026
S3_PREFIX=football-vision-2026
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=<YOUR_AWS_ACCESS_KEY>
AWS_SECRET_ACCESS_KEY=<YOUR_AWS_SECRET_KEY>

# Working directories
WORK_ROOT=/tmp/football_work
LOG_ROOT=/tmp/football_work/logs
APP_ROOT=/workspace/football_vision

# Video & Analytics Settings
FPS=25.0
TARGET_FPS=10.0
```

---

## 3. Mode 1: Production Distributed Pipeline (VPS + RunPod GPU)

This is the automated production workflow. The VPS hosts the web UI, database, and Redis queue, while the RunPod GPU worker pulls tasks, processes video frames, ingests analytics, and pushes outputs back to S3.

```
┌─────────────────┐       ┌─────────────────┐       ┌────────────────────────┐
│  Upload Video   │ ────► │ FastAPI (:8000) │ ────► │ Redis Job Queue (:6379)│
│  or S3 input.mp4│       └─────────────────┘       └───────────┬────────────┘
└─────────────────┘                                             │
                                                                ▼
┌─────────────────┐       ┌─────────────────┐       ┌────────────────────────┐
│ TimescaleDB/S3  │ ◄──── │   jobs.py       │ ◄──── │  RunPod RQ Worker      │
│ Ingest & Upload │       │ Full Pipeline   │       │  (worker.py)           │
└─────────────────┘       └─────────────────┘       └────────────────────────┘
```

### Step 3.1: Start VPS Services (Docker)
Run on your VPS host (`/opt/football_vision`):

```bash
# Spin up TimescaleDB, Redis, API, Adminer, and Metabase
docker compose up -d

# Verify all containers are running
docker compose ps
```

**Service Endpoints:**
- **FastAPI Dashboard**: `http://<VPS_IP>:8000/dashboard`
- **Mobile Player Enrollment**: `http://<VPS_IP>:8000/enroll/`
- **Metabase Analytics**: `http://<VPS_IP>:3000`
- **Adminer DB Browser**: `http://<VPS_IP>:8080`
- **TimescaleDB**: `<VPS_IP>:5432`

---

### Step 3.2: Launch the RunPod GPU Worker
Run on your RunPod GPU machine:

```bash
cd /workspace/football_vision

# 1. Activate Python virtual environment
source .venv/bin/activate

# 2. Export environment variables
set -a && source .env && set +a
export PYTHONPATH="$(pwd)"

# 3. Verify dependencies, CUDA, and model ops
python scripts/preflight_check.py --require-cuda

# 4. Start the background RQ worker daemon
rq worker football --url "$REDIS_URL"
```

---

### Step 3.3: Submit a Match for Processing

#### Option A: Via Web Dashboard (Recommended)
1. Open `http://<VPS_IP>:8000/dashboard` in your browser.
2. Under **2) Upload Match Video**, enter your Match ID (e.g. `match_001`) and select your `.mp4` video. Click **Upload to VPS + S3**.
3. Under **3) Start Processing**, enter `match_001`, check **"Include face pipeline"**, and click **Enqueue Match Job**.

#### Option B: Via Direct S3 Upload + Python CLI
1. Upload the video directly to S3:
   ```bash
   aws s3 cp match_clip.mp4 s3://football-vision-2026/football-vision-2026/videos/match_001/input.mp4
   ```
2. Enqueue the job using Python:
   ```python
   from redis import Redis
   from rq import Queue
   from src.jobs import run_pipeline_job

   redis_conn = Redis.from_url("redis://<VPS_IP>:6379/0")
   q = Queue("football", connection=redis_conn)
   job = q.enqueue(run_pipeline_job, "match_001", do_face=True)
   print(f"Queued Job ID: {job.id}")
   ```

---

### Step 3.4: Monitor Progress & Verify Results
Follow live execution logs on the RunPod worker:

```bash
tail -f /tmp/football_work/logs/match_001/pipeline.log
```

When the job completes successfully:
- Every pipeline step prints `EXIT CODE: 0`.
- All generated outputs are synchronized to `s3://<S3_BUCKET>/<S3_PREFIX>/outputs/match_001/`.
- Tracking records are stored in TimescaleDB (`player_positions`, `ball_positions`, `track_identity`).

---

## 4. Mode 2: Standalone Local / Direct Execution

Use this mode to test and run components individually or all together on a local machine or GPU terminal without requiring Redis, Docker, RunPod, or TimescaleDB.

### 4.0. One-Click Complete Local Pipeline Run (Fully Standalone)
To run the complete pipeline on any local video (e.g., `test_video.mp4`) end-to-end on CPU or local GPU with automatic fallback and save all artefacts and rendered overlay video directly to `./output/test_run/`:

```bash
python run_local_pipeline.py
```

This self-contained script executes:
1. **Stages 1–9**: 9-stage Bidirectional BoostTrack++ tracker (YOLOv8/YOLO26, NMS, Forward/Backward tracking, Hungarian merge, AFLink stitching, gap backfill, GSI smoothing, final parquet).
2. **Ball Detection & Tracking**: Frame-by-frame ball localization + temporal trajectory smoothing.
3. **Format Standardisation**: Generates `players.parquet` matching production database schema.
4. **Broadcast HUD Overlay Video**: Renders `tracking_overlay.mp4` with bounding boxes, active track IDs, and emergence/disappearance events.

All outputs are saved to `output/test_run/`.

---

### 4.1. Run the Advanced 9-Stage Player Tracker
Executes the bidirectional BoostTrack++ pipeline with camera motion compensation, stitching, and smoothing:

```bash
# Run all 9 stages in sequence
python -m src.exp_det_track.run \
    --exp-id exp_match001 \
    --video data/raw/match_001/input.mp4 \
    --model models/yolo26l.pt
```

**Outputs generated in `data/experiments/exp_match001/`:**
1. `stage_1_detections.parquet` (Full-res YOLO detections)
2. `stage_2_nms_detections.parquet` (Second-pass NMS kept boxes)
3. `stage_3_tracks_forward.parquet` + `stage_4_tracks_backward.parquet` (Bidirectional BoostTrack++)
4. `stage_5_tracks_merged.parquet` (Hungarian IoU merge)
5. `stage_6_tracks_stitched.parquet` (AFLink spatio-temporal stitching)
6. `stage_7_tracks_backfilled.parquet` (Interpolation & Kalman gap fill)
7. `stage_8_tracks_smoothed.parquet` (Gaussian smoothing interpolation)
8. `stage_9_final.parquet` (Final production tracking output with track confidence)

---

### 4.2. Run Ball Detection & Trajectory Smoothing
Runs the custom YOLO ball detector and applies physics-based trajectory reconstruction:

```bash
# Set environment overrides
export VIDEO_PATH="data/raw/match_001/input.mp4"
export BALL_MODEL_PATH="models/ball_best.pt"

# 1. Detect the ball frame-by-frame (outputs ball_detections.jsonl)
python src/ball.py

# 2. Filter area, reject teleportation jumps, and interpolate trajectory
# Outputs ball_track.parquet
python src/ball_track.py
```

---

### 4.3. Run Player Face Re-Identification (ReID)
Matches player tracks against enrolled gallery faces:

```bash
# 1. Export enrolled player face embeddings from PostgreSQL to local Parquet
python src/export_player_faces_db.py

# 2. Extract, quality-gate, and embed faces from video tracks
python -m src.face_extraction.extract

# 3. Match track embeddings against player gallery using temporal conflict resolution
python src/merge_render/match_tracks_to_players.py

# 4. Merge assignments with track metadata (outputs merged_identity_<match_id>.parquet)
python src/merge_render/merge_players_identity.py
```

---

### 4.4. Ingest Analytics into TimescaleDB
Downsamples high-FPS tracking data to 10 FPS and bulk-inserts into TimescaleDB hypertables:

```bash
export MATCH_ID="match_001"
export VIDEO_PATH="data/raw/match_001/input.mp4"
export PLAYERS_PARQUET="data/processed/players.parquet"
export BALL_PARQUET="data/processed/ball_track.parquet"

python src/db_ingest.py
```

---

### 4.5. Render Video Overlays & Demos
Generate visual videos to inspect and verify tracking quality:

```bash
# 1. Render broadcast HUD overlay with track IDs and emerge/gone events
python -m src.exp_det_track.render_overlay \
    --exp-id exp_match001 \
    --video data/raw/match_001/input.mp4 \
    --out data/processed/overlay_tracking_demo.mp4

# 2. Render identified player names above player bounding boxes
python src/render_identity_demo.py

# 3. Render ball trail trajectory overlay
python src/render_ball_track.py
```

---

## 5. Quick Command Reference

| Action | Command | Primary Output |
|---|---|---|
| **Preflight Check** | `python scripts/preflight_check.py --require-cuda` | Pass/Fail report |
| **Start Worker Daemon** | `rq worker football --url "$REDIS_URL"` | Worker process |
| **9-Stage Player Tracker** | `python -m src.exp_det_track.run --exp-id <id> --video <video> --model <model>` | `stage_9_final.parquet` |
| **Ball Detection** | `python src/ball.py` | `ball_detections.jsonl` |
| **Ball Smoothing** | `python src/ball_track.py` | `ball_track.parquet` |
| **Face Extraction** | `python -m src.face_extraction.extract` | `track_face_embeddings_<match>.parquet` |
| **Face Matching** | `python src/merge_render/match_tracks_to_players.py` | `identity_<match>.parquet` |
| **Database Ingestion** | `python src/db_ingest.py` | TimescaleDB rows |
| **Render Visual HUD** | `python -m src.exp_det_track.render_overlay --exp-id <id> --video <video> --out <out>` | `overlay.mp4` |

---

## 6. Troubleshooting & Diagnostics

- **VRAM Out of Memory (OOM) during Stage 1**:
  - The detector auto-calculates batch sizes based on available memory. Set `VRAM_CAP_GB=32` or lower, or manually specify `DETECT_BATCH_SIZE=2`.
- **OpenCV Backward Seek Stalling in Stage 4**:
  - Ensure the Mini-RAM cache is active (`BWD_CACHE_SIZE=150`). It loads frames in batches to avoid $O(N^2)$ backward frame-seeking overhead.
- **Missing Redis / DB Connection**:
  - Check whether the VPS security group / firewall allows inbound traffic on port `6379` (Redis) and `5432` (PostgreSQL).
- **Parquet / NumPy Version Conflicts**:
  - NumPy must remain pinned to `<2` (e.g. `numpy==1.26.4`) when running PyTorch 2.2.0, as PyTorch 2.2 was compiled against NumPy 1.x. Run `python scripts/preflight_check.py` to confirm compatibility.

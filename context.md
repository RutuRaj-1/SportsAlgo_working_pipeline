# Football Vision — Complete End-to-End Codebase Context

## 1. Executive Summary & Project Purpose

**Football Vision** is a computer vision and time-series analytics system engineered for broadcast football (soccer) video footage. Broadcast football footage is difficult to track because players wear identical kits, move dynamically, sprint, tackle, undergo heavy occlusions, and move in and out of camera view while the broadcast camera pans and zooms.

The system addresses these challenges through:
1. **Player Tracking**: Multi-object tracking (MOT) using YOLO detectors and an advanced bidirectional 9-stage tracker (BoostTrack++ with Soft-BIoU, ROCM velocity decay, and ORB Camera Motion Compensation).
2. **Ball Tracking**: Custom YOLO ball detector coupled with ballistic physics heuristics, area gating, and trajectory interpolation.
3. **Player Identity & Re-Identification (ReID)**: Mobile-friendly player face enrollment, high-resolution face and body embedding extraction (InsightFace / ArcFace / AdaFace / CLIP / BPBReID), and temporal-conflict-aware matching to map anonymized track IDs (`track_42`) to verified human players (`Lionel Messi`).
4. **Time-Series Spatio-Temporal Database**: TimescaleDB (PostgreSQL 16 hypertable) optimized for sub-millisecond queries, heatmaps, speed estimation, and Metabase analytics.
5. **Distributed Cloud Architecture**: A decoupled setup where lightweight web dashboards and job queues live on a central VPS, while heavy GPU inference workloads execute asynchronously on GPU workers (RunPod) backed by AWS S3.

---


## 2. High-Level Architecture & Infrastructure

```
┌────────────────────────────────────────────────────────────────────────┐
│                              CLIENT TIER                               │
│     Mobile Web Enrollment (/enroll)    │     Admin Dashboard (:8000)   │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
                                    ▼
┌────────────────────────────────────────────────────────────────────────┐
│                           VPS BACKEND TIER                             │
│   FastAPI Server (server.py)           Redis Job Queue (RQ :6379)      │
│   TimescaleDB (:5432)                  Adminer (:8080) / Metabase (:3000│
└──────────────┬────────────────────────────────────────────┬────────────┘
               │ Enqueue / Pull Job                         │ Ingest Data
               ▼                                            ▼
┌──────────────────────────────────────┐     ┌───────────────────────────┐
│           GPU WORKER (RUNPOD)        │     │          AWS S3           │
│  RQ Worker (worker.py)               │     │  - Input: input.mp4       │
│  Jobs Orchestrator (jobs.py)         │◄───►│  - Output: *.parquet      │
│  9-Stage Tracker (exp_det_track)     │     │  - Logs: pipeline.log     │
│  Ball Tracking & Face ReID           │     │  - Photos: /enroll/*.jpg  │
└──────────────────────────────────────┘     └───────────────────────────┘
```

### System Host Roles

| Component | Host / Environment | Primary Responsibility | Key Ports |
|---|---|---|---|
| **FastAPI API** (`server.py`) | VPS (Docker) | Web dashboard, match video uploads, player enrollment endpoint, job dispatching. | `:8000` |
| **Redis** | VPS (Docker) | Message broker and task queue for Python RQ (Redis Queue). | `:6379` |
| **TimescaleDB** | VPS (Docker) | PostgreSQL 16 + TimescaleDB extension for hypertable storage of ball and player spatial trajectories. | `:5432` |
| **Adminer** | VPS (Docker) | Web-based database management interface. | `:8080` |
| **Metabase** | VPS (Docker) | Interactive business intelligence dashboards, tactical heatmaps, and physical reports. | `:3000` |
| **RQ Worker** (`worker.py`) | RunPod GPU / Cloud Worker | Asynchronous GPU processing worker polling Redis for jobs. | N/A |
| **AWS S3** | Amazon Cloud | Blob storage for heavy match videos (`input.mp4`), Parquet outputs, and enrollment photos. | HTTPS |

---

## 3. Directory Layout & File Catalog

```
football_vision/
├── docker/                             # Containerization definitions
│   ├── Dockerfile.api                  # FastAPI backend container
│   ├── Dockerfile.gpu                  # GPU runner environment
│   └── Dockerfile.worker               # RQ worker container
├── docker-compose.yaml                 # VPS services stack orchestration
├── requirements.txt                    # Pod GPU dependencies
├── sql/                                # Database definitions
│   ├── schema.sql                      # Core tables & Timescale hypertables
│   └── face_schema.sql                 # Player face embeddings schema
├── web/                                # Frontend UI
│   └── enroll.html                     # Mobile-first player selfie capture interface
├── src/                                # Primary Application Source Code
│   ├── config.py                       # Global environment & parameter registry
│   ├── server.py                       # FastAPI application & dashboard router
│   ├── jobs.py                         # Production job orchestration (RunPod entrypoint)
│   ├── worker.py                       # RQ worker loop daemon
│   ├── db_ingest.py                    # Bulk Parquet-to-PostgreSQL/Timescale ingestor
│   ├── enroll_api.py                   # Player enrollment REST API
│   ├── export_player_faces_db.py       # Syncs SQL face embeddings to local Parquet
│   │
│   ├── detection/                      # YOLO & Detector Adapters
│   │   ├── detect.py                   # Frame-by-frame batched detection
│   │   └── detector_adapter.py         # Standardized interface for Ultralytics YOLO & Pose
│   │
│   ├── tracking/                       # Baseline Tracker
│   │   └── track.py                    # Ultralytics ByteTrack wrapper with Keypoints output
│   ├── export.py                       # Converts flat JSONL track files to Parquet
│   │
│   ├── ball.py                         # Custom YOLO ball detection
│   ├── ball_track.py                   # Ball trajectory interpolation & physics filtering
│   │
│   ├── core/                           # Shared Utilities & Neural Wrappers
│   │   ├── face_embedder.py            # InsightFace (ArcFace) & AdaFace wrapper
│   │   ├── frame_reader.py             # High-speed threaded OpenCV video reader
│   │   └── timing.py                   # High-precision stage stopwatch
│   │
│   ├── face_enrollment/                # Offline Enrollment Processing
│   │   └── prepare_enrollment_embeddings.py # Generates embeddings for enrolled images
│   │
│   ├── face_extraction/                # Video Track Face Processing
│   │   └── extract.py                  # Extracts, quality-gates, and embeds faces from tracks
│   │
│   ├── merge_render/                   # Identity Matching & Video Overlays
│   │   ├── match_tracks_to_players.py  # Pairwise cosine matching & negative graph veto
│   │   └── merge_players_identity.py   # Joins identity assignments with track metadata
│   │
│   ├── render_ball_track.py            # Overlays ball trajectory onto video
│   ├── render_player_track.py          # Overlays tracked player bounding boxes onto video
│   ├── render_identity_demo.py         # Overlays identified player names on video
│   │
│   └── exp_det_track/                  # State-of-the-Art 9-Stage Bidirectional Tracker
│       ├── run.py                      # Master pipeline runner & checkpoint coordinator
│       ├── utils.py                    # GPU VRAM auto-batching, schema validators, logging
│       ├── stage_1_detect.py           # Stage 1: Full-res YOLO detection
│       ├── stage_2_nms.py              # Stage 2: Second-pass Torchvision NMS
│       ├── stage_2b_embed.py           # Stage 2b: Precompute detection ReID embeddings
│       ├── stage_3_track_forward.py    # Stage 3: Forward BoostTrack++ pass
│       ├── stage_4_track_backward.py   # Stage 4: Backward BoostTrack++ pass (RAM cache)
│       ├── stage_3_4_chunk_orchestrator.py # Multi-process chunk parallelization
│       ├── stage_3_4_chunk_runner.py   # Process runner for chunked tracking
│       ├── stage_5_merge_tracks.py     # Stage 5: Forward/Backward Hungarian IoU merge
│       ├── stage_5b_embed.py           # Stage 5b: Tracklet-sampled ReID embedding
│       ├── stage_5c_split.py           # Stage 5c: Tracklet-purity splitting
│       ├── stage_6_aflink.py           # Stage 6: AFLink spatio-temporal stitching
│       ├── stage_7_backfill.py         # Stage 7: Gap filling (Interp / Kalman / Optflow)
│       ├── stage_8_smooth.py           # Stage 8: GSI Gaussian trajectory smoothing
│       ├── stage_9_emit.py             # Stage 9: Track confidence weighting & final Parquet
│       ├── render_overlay.py           # Broadcast-grade visualization HUD renderer
│       ├── tracker/                    # Core Tracking Math
│       │   ├── boosttrack.py           # BoostTrack++ state machine & cascade matching
│       │   ├── kalman_filter.py        # Constant-velocity 8D Kalman filter
│       │   ├── matching.py             # Soft-BIoU, HMIoU, and cost matrices
│       │   ├── gmc.py                  # ORB Camera Motion Compensation (affine warp)
│       │   └── neg_graph.py            # Co-presence mutual exclusion graph
│       └── postprocess/                # Post-processing Algorithms
│           ├── aflink.py               # Geometric AFLink link scoring & chaining
│           ├── backfill_interp.py      # Bounding box linear interpolation
│           ├── backfill_kalman.py      # Bidirectional Kalman extrapolation
│           ├── backfill_optflow.py     # Farneback dense optical flow tracking
│           ├── crop_gate.py            # Blur, truncation, and aspect ratio filters
│           ├── gsi.py                  # Gaussian Smoothing Interpolation
│           ├── multicut.py             # Graph multicut partitioning
│           ├── reid_appearance.py      # Part-based appearance aggregation
│           └── tracklet_split.py       # Purity-seam splitting algorithms
```

---

## 4. End-to-End Pipeline Walkthrough

A match lifecycle transitions through five distinct phases:

```
[1. Upload & Enqueue] ──► [2. Player Tracking] ──► [3. Ball Tracking] ──► [4. Player ReID] ──► [5. DB Ingest & S3 Sync]
```

### Phase 1: Video Ingestion & Task Queueing
1. The operator uploads `video.mp4` via the web dashboard at `http://<VPS_IP>:8000/dashboard` or pushes it directly to AWS S3 at:
   ```
   s3://<S3_BUCKET>/<S3_PREFIX>/videos/<match_id>/input.mp4
   ```
2. The user submits a job request. `server.py` pushes a task payload `{"match_id": match_id, "do_face": True}` into the Redis `football` queue.
3. The RunPod worker running `worker.py` pops the task and invokes `jobs.py::run_pipeline_job(match_id, do_face=True)`.
4. `jobs.py` checks if `input.mp4` is present in `/tmp/football_work/matches/<match_id>/`. If missing, it downloads it directly from S3 using Boto3.

---

### Phase 2: The Player Tracking Engine

The codebase features two tracking approaches:
- **Production Baseline** (`src/track.py`): Runs Ultralytics YOLO with ByteTrack, saving `player_tracks.jsonl`.
- **Advanced 9-Stage Bidirectional Tracker** (`src/exp_det_track/`): The primary computer vision engine designed specifically to eliminate track ID switches and fragmentations in broadcast sports.

#### Detailed Breakdown of the 9-Stage Tracker (`exp_det_track/run.py`):

```
Video Frame
     │
     ▼
[Stage 1: YOLO Detection] ──► stage_1_detections.parquet
     │
     ▼
[Stage 2: Second-Pass NMS] ──► stage_2_nms_detections.parquet
     │
     ├─────────────────────────────────┬────────────────────────────────┐
     ▼                                 ▼                                ▼
[Stage 2b: ReID Precompute]   [Stage 3: Forward Tracker]   [Stage 4: Backward Tracker]
(Optional appearance embeddings) (BoostTrack++ Kalman + GMC)  (BoostTrack++ with Mini-RAM cache)
     │                                 │                                │
     │                                 └────────────────┬───────────────┘
     │                                                  ▼
     │                                     [Stage 5: Hungarian Merge] ──► stage_5_tracks_merged.parquet
     │                                                  │
     │                                                  ├───────────────────────────────┐
     │                                                  ▼                               ▼
     │                                     [Stage 5b: Sampled Embed]       [Stage 5c: Purity Split]
     │                                                  │                               │
     │                                                  └───────────────┬───────────────┘
     │                                                                  ▼
     └─────────────────────────────────────────────────────► [Stage 6: AFLink Stitching] ──► stage_6_tracks_stitched.parquet
                                                                        │
                                                                        ▼
                                                             [Stage 7: Backfill] ──► stage_7_tracks_backfilled.parquet
                                                                        │
                                                                        ▼
                                                             [Stage 8: Trajectory Smooth] ──► stage_8_tracks_smoothed.parquet
                                                                        │
                                                                        ▼
                                                             [Stage 9: Final Emit] ──► stage_9_final.parquet
```

1. **Stage 1 — Detection (`stage_1_detect.py`)**:
   - Executes `yolo26l.pt` (or `yolo26l-pose.pt` for 17-keypoint extraction) at high resolution (`1920x1080`).
   - Automatically computes dynamic batch sizes (`estimate_batch_size`) against GPU VRAM constraints (`VRAM_CAP_GB=40`, safety margin `8GB`).
   - Emits raw detections: `{frame_id, det_idx, x1, y1, x2, y2, conf}` to `stage_1_detections.parquet`.

2. **Stage 2 — Second-Pass NMS (`stage_2_nms.py`)**:
   - Performs a secondary Non-Maximum Suppression step using `torchvision.ops.nms` (`IoU=0.5`, `Conf=0.35`).
   - Decoupled from GPU YOLO inference so thresholds can be modified and re-run without re-detecting the entire video.
   - Preserves all rows and marks surviving boxes with `nms_kept=True`.

3. **Stage 2b — ReID Embedding Precompute (`stage_2b_embed.py`, Optional)**:
   - When enabled, crops bounding boxes from full-resolution frames and runs part-based appearance inference (PRTreID / BPBReID HRNet-W32).
   - Generates 256-D or 512-D part-visibility vectors. Model memory is purged from VRAM before tracking begins.

4. **Stages 3 & 4 — Chunk-Parallel Bidirectional Tracking (`stage_3_track_forward.py`, `stage_4_track_backward.py`)**:
   - **BoostTrack++ Tracker**: Incorporates an 8D Kalman filter `[cx, cy, aspect_ratio, height, velocities]`.
   - **Soft-BIoU**: Expands bounding box boundaries during tackles to maintain continuity during player collisions.
   - **ROCM (Reciprocal Optical/Covariance Motion)**: Decays velocities exponentially (`* 0.85^(missed_frames)`) during occlusion.
   - **ORB-GMC**: Estimates camera panning affine matrices via FAST/ORB keypoints on downscaled frames (`ORB_GMC_DOWNSCALE=4.0`) to neutralize camera motion.
   - **Bidirectional Optimization**: Stage 3 processes forward in time ($0 \rightarrow N$); Stage 4 processes backward in time ($N \rightarrow 0$).
   - **Mini-RAM Cache**: Stage 4 implements a 150-frame RAM cache to prevent OpenCV's $O(N^2)$ backward seek performance degradation.
   - **Chunk Parallelism** (`stage_3_4_chunk_orchestrator.py`): Videos can be sliced into $K$ overlapping chunks processed across concurrent processes with isolated ID namespaces (`10,000+`, `20,000+`).

5. **Stage 5 — Forward/Backward Merge (`stage_5_merge_tracks.py`)**:
   - Computes intersection-over-union matrices across shared frames between forward and backward passes.
   - Uses the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) to unify matching tracks under a single canonical `track_id`. Unmatched backward tracks are preserved with orphan IDs.

6. **Stage 5b & 5c — Sampled ReID & Tracklet Splitting (Optional)**:
   - **Stage 5b**: Gathers quality-filtered crops from merged tracklets and computes appearance embeddings.
   - **Stage 5c**: Inspects tracklets for appearance discontinuities and cuts contaminated tracks at their deepest seam to restore purity.

7. **Stage 6 — AFLink Stitching (`stage_6_aflink.py`)**:
   - Connects fragmented tracklets (e.g., when a player is occluded behind a referee).
   - Evaluates temporal and spatial distance metrics (`max_gap_frames=60`, `max_dist_px=100`) combined with appearance cosine similarity vetoes.

8. **Stage 7 — Trajectory Backfill (`stage_7_backfill.py`)**:
   - Fills tracking gaps across missed frames.
   - **Interpolation**: Linear interpolation for short gaps ($< 5$ frames).
   - **Kalman Extrapolation**: Propagates motion dynamics for medium gaps.
   - **Dense Optical Flow**: Optional Farneback motion estimation.
   - Synthetically generated records are tagged with `is_synthetic=True`.

9. **Stage 8 — Trajectory Smoothing (`stage_8_smooth.py`)**:
   - Smooths coordinate jitter using **GSI (Gaussian Smoothing Interpolation)** with kernel half-width $\tau=10$.
   - Preserves row counts and metadata flags verbatim.

10. **Stage 9 — Final Emit (`stage_9_emit.py`)**:
    - Validates data boundaries and checks schema invariants.
    - Computes `track_confidence` by taking the detection-confidence-weighted mean of real (non-synthetic) frames.
    - Emits the production artifact: `stage_9_final.parquet`.

---

### Phase 3: The Ball Tracking Pipeline

The ball pipeline runs asynchronously alongside the player tracking stages:

```
Video Frame
     │
     ▼
[ball.py] (Ultralytics YOLO on ball_best.pt)
     │
     ▼
ball_detections.jsonl
     │
     ▼
[ball_track.py] (Area Gating + Velocity & Jump Filtering + Gap Interpolation)
     │
     ▼
ball_track.parquet
```

1. **Detection (`src/ball.py`)**:
   - Uses a custom-trained football detector (`models/ball_best.pt`).
   - Selects the highest-confidence bounding box per frame (`conf >= 0.15`).
   - Serializes detections to `ball_detections.jsonl`.
2. **Trajectory Reconstruction (`src/ball_track.py`)**:
   - **BBox Area Filter**: Drops noise artifacts (`BALL_MIN_AREA=10`, `BALL_MAX_AREA=2500`).
   - **Physics Jump Check**: Discards teleporting false positives (`BALL_MAX_JUMP_PX=150`).
   - **Linear & Velocity Interpolation**: Interpolates trajectory during occlusions up to `BALL_MAX_GAP_FRAMES=30`.
   - Exports the smoothed trajectory to `ball_track.parquet`.

---

### Phase 4: Player Enrollment & Identity ReID

```
[Mobile Selfie Capture] ──► [FastAPI /enroll] ──► TimescaleDB (player_faces: 512D ArcFace)
                                                                │
                                                                ▼
[Track Video Crops] ──► [InsightFace / AdaFace] ──► Cosine Sim & Negative Graph ──► identity_<match>.parquet
```

1. **Player Enrollment (`web/enroll.html` & `src/enroll_api.py`)**:
   - Players scan a QR code on their phone to access the enrollment UI.
   - Enters Name, Phone Number, and Team, and captures selfie photos.
   - Photos upload to `/enroll/upload` $\rightarrow$ stored in S3 and recorded in the `player_images` table.
   - `InsightFaceEmbedder` crops the face, validates sharpness via Laplacian blur variance ($>40.0$), extracts a 512-D ArcFace vector, and saves it in `player_faces`.

2. **Track Face Extraction (`src/face_extraction/extract.py`)**:
   - Inspects player tracks from `players.parquet`.
   - Samples high-quality candidate frames per track, focusing on upper-body regions.
   - Filters out profile angles, heavy blur, and micro-faces (`det_score >= 0.55`, `min_face_size >= 50px`).
   - Normalizes faces with 5-point landmark affine warps and extracts 512-D vectors saved to `track_face_embeddings_<match_id>.parquet`.

3. **Identity Resolution (`src/merge_render/match_tracks_to_players.py`)**:
   - Queries `player_faces` from the database via `export_player_faces_db.py`.
   - Computes pairwise cosine similarity between track embeddings and enrolled gallery embeddings.
   - **Negative Graph Conflict Resolution**: Tracks that overlap in the same video frame cannot belong to the same human player. A greedy conflict resolver assigns players by best score and prevents co-present duplicates.
   - Generates `identity_<match_id>.parquet` mapping `track_id -> player_id`.

---

### Phase 5: TimescaleDB Ingestion & S3 Synchronization

1. **Database Ingestion (`src/db_ingest.py`)**:
   - Connects to PostgreSQL/TimescaleDB using SQLAlchemy.
   - Upserts match metadata into `matches`.
   - Clears prior run analytics for the current `match_id` to prevent duplicate rows.
   - **Downsampling**: Broadcast footage is typically 25–50 FPS. Trajectories are downsampled to `TARGET_FPS=10.0` to balance smooth visualization with database efficiency.
   - Writes batch-chunked records (`5,000` rows per chunk) into:
     - `player_positions` (Hypertable indexed on `[match_id, t_ms]` and `[match_id, player_id, t_ms]`)
     - `ball_positions` (Hypertable indexed on `[match_id, t_ms]`)
     - `track_identity` (Relational table linking `track_id` to `player_id`)
2. **S3 Artifact Upload (`src/jobs.py`)**:
   - Scans `/tmp/football_work/outputs/<match_id>/` and uploads all Parquets, JSONL files, and `pipeline.log` to:
     ```
     s3://<S3_BUCKET>/<S3_PREFIX>/outputs/<match_id>/
     s3://<S3_BUCKET>/<S3_PREFIX>/logs/<match_id>/
     ```

---

## 5. Database Schema & Data Models

### Relational Tables
```sql
-- Core Match Registry
CREATE TABLE matches (
  match_id   TEXT PRIMARY KEY,
  video_path TEXT,
  fps        DOUBLE PRECISION,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Registered Human Players
CREATE TABLE players (
  player_id  BIGINT PRIMARY KEY,
  name       TEXT,
  jersey     TEXT,
  phone      TEXT UNIQUE,
  team       TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Enrolled Face Vectors
CREATE TABLE player_faces (
  face_id    BIGSERIAL PRIMARY KEY,
  player_id  BIGINT REFERENCES players(player_id) ON DELETE CASCADE,
  embedding  DOUBLE PRECISION[],        -- 512-dimensional ArcFace vector
  det_score  DOUBLE PRECISION,
  blur_score DOUBLE PRECISION,
  source     TEXT,
  image_path TEXT,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Automated Track Assignment
CREATE TABLE track_identity (
  match_id   TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  track_id   BIGINT,
  player_id  BIGINT REFERENCES players(player_id),
  id_method  TEXT,
  score      DOUBLE PRECISION,
  PRIMARY KEY (match_id, track_id)
);
```

### TimescaleDB Hypertables (Spatio-Temporal Time-Series)
```sql
-- Ball Trajectory (Time-series dimension: t_ms in milliseconds)
CREATE TABLE ball_positions (
  match_id TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  t_ms     BIGINT,
  frame_id BIGINT,
  x        DOUBLE PRECISION,
  y        DOUBLE PRECISION,
  conf     DOUBLE PRECISION,
  status   TEXT
);
SELECT create_hypertable('ball_positions', 't_ms', if_not_exists => TRUE);

-- Player Trajectories (Time-series dimension: t_ms in milliseconds)
CREATE TABLE player_positions (
  match_id  TEXT REFERENCES matches(match_id) ON DELETE CASCADE,
  t_ms      BIGINT,
  frame_id  BIGINT,
  player_id BIGINT REFERENCES players(player_id),
  track_id  BIGINT,
  x         DOUBLE PRECISION,
  y         DOUBLE PRECISION,
  w         DOUBLE PRECISION,
  h         DOUBLE PRECISION,
  conf      DOUBLE PRECISION
);
SELECT create_hypertable('player_positions', 't_ms', if_not_exists => TRUE);
```

---

## 6. Key Configuration Parameters (`src/config.py`)

Configuration is driven by environment variables (`os.getenv`), with fallback defaults defined in `src/config.py`.

| Parameter | Default Value | Purpose & Impact |
|---|---|---|
| `MATCH_ID` | `match_004` | Unique match identifier for all output artifacts. |
| `VIDEO_PATH` | `/tmp/.../input.mp4` | Path to the active match video file. |
| `PLAYER_MODEL_PATH` | `models/yolo26l.pt` | Weights for player bounding box detection. |
| `BALL_MODEL_PATH` | `models/ball_best.pt` | Weights for football detection. |
| `DETECT_BATCH_SIZE` | `4` | Batch size for YOLO inference (auto-scaled by VRAM). |
| `IMG_SIZE` | `1920` | Native input resolution for YOLO inference. |
| `TRACKER_MAX_AGE` | `60` | Number of frames a lost track is retained before being dropped. |
| `TRACKER_MIN_HITS` | `3` | Consecutive hits needed before a track is considered confirmed. |
| `TRACKER_N_CHUNKS` | `1` | Number of parallel chunks to split the video into ($>1$ enables chunking). |
| `ORB_GMC_ENABLED` | `True` | Enables ORB Camera Motion Compensation during tracking. |
| `ORB_GMC_DOWNSCALE` | `4.0` | Frame downscale factor used for faster affine warp estimation. |
| `MERGE_IOU_THRESH` | `0.25` | Minimum IoU for Stage 5 forward/backward track merging. |
| `AFLINK_ENABLED` | `True` | Enables Stage 6 AFLink tracklet stitching. |
| `AFLINK_MAX_GAP_FRAMES` | `60` | Maximum frame gap allowed across stitched tracklets. |
| `BACKFILL_INTERP_ENABLED` | `True` | Enables linear bounding box interpolation in Stage 7. |
| `BACKFILL_KALMAN_ENABLED` | `True` | Enables Kalman extrapolation in Stage 7. |
| `SMOOTHING_METHOD` | `gsi` | Trajectory smoother used in Stage 8 (`gsi` = Gaussian Smoothing). |
| `GSI_TAU` | `10` | Gaussian smoothing half-width parameter ($\text{kernel} = 2\tau + 1 = 21$). |
| `TARGET_FPS` | `10.0` | Target frame rate for downsampling before database ingestion. |
| `DB_DSN` / `DB_URL` | PostgreSQL URI | TimescaleDB connection string. |
| `REDIS_URL` | Redis URI | Redis task broker connection string. |
| `S3_BUCKET` / `S3_PREFIX` | S3 URI configs | AWS S3 storage destination. |

---

## 7. How to Run & Operate the System

### 1. Launching Core Services on the VPS
```bash
# Navigate to the repository root
cd /opt/football_vision

# Spin up TimescaleDB, Redis, API, Adminer, and Metabase
docker compose up -d

# Verify all containers are running
docker compose ps
```

### 2. Launching the RunPod GPU Worker
```bash
# Connect to your RunPod instance via SSH
cd /workspace/football_vision
source .venv/bin/activate

# Export the RunPod environment variables
set -a && source .env.runpod && set +a
export PYTHONPATH="$(pwd)"

# Start the RQ worker listening on the football queue
rq worker football --url "$REDIS_URL"
```

### 3. Enqueueing a Match Run
You can enqueue a match using either the web UI or the CLI:

- **Web Dashboard**: Navigate to `http://<VPS_IP>:8000/dashboard`, enter the `match_id`, toggle `Include face pipeline`, and submit.
- **Python CLI**:
  ```python
  from redis import Redis
  from rq import Queue
  from src.jobs import run_pipeline_job

  conn = Redis.from_url("redis://<VPS_IP>:6379/0")
  q = Queue("football", connection=conn)
  job = q.enqueue(run_pipeline_job, "match_001", do_face=True)
  print(f"Queued job: {job.id}")
  ```

### 4. Running the Standalone 9-Stage Tracker CLI
To run the 9-stage tracking pipeline directly on a GPU without going through the queue:
```bash
python -m src.exp_det_track.run \
    --exp-id exp_match001 \
    --video data/raw/match_001/input.mp4 \
    --model models/yolo26l.pt
```

### 5. Rendering Debug & Visual Overlays
```bash
# Render a broadcast-style visual overlay of tracked players
python -m src.exp_det_track.render_overlay \
    --exp-id exp_match001 \
    --video data/raw/match_001/input.mp4 \
    --out data/processed/overlay_match001.mp4

# Render identified player names on top of tracks
python src/render_identity_demo.py
```

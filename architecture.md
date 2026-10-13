# Football Vision — Architecture

## Overview

Football Vision is a multi-stage computer vision pipeline for processing broadcast football footage. It detects and tracks players and the ball across every frame, stores structured position data in a time-series database, and supports player identity matching through face enrollment.

The pipeline runs on GPU hardware (Runpod) with job orchestration and database services living on a separate VPS.

---

## System Architecture

```mermaid
flowchart LR
    subgraph CLIENT["Client"]
        A["Dashboard<br/>VPS :8000"]
    end
    subgraph VPS["VPS"]
        B["FastAPI / RQ<br/>Job Queue"]
        C["Redis :6379"]
        D["TimescaleDB :5432"]
        E["Metabase :3000"]
    end
    subgraph GPU["Runpod GPU"]
        F["RQ Worker<br/>Python process"]
        G["9-Stage Tracker<br/>exp_det_track"]
    end
    subgraph S3["S3"]
        H["videos/match_id/input.mp4"]
        I["outputs/match_id/parquets"]
        J["logs/match_id/pipeline.log"]
    end

    A -->|enqueue job| B
    B --> C
    F -->|poll queue| C
    F -->|download video| H
    F --> G
    G -->|write parquets| I
    G -->|ingest rows| D
    F -->|upload outputs| I
    F -->|upload log| J
    D --> E
```

**Component roles:**

| Component | Host | Role |
|-----------|------|------|
| FastAPI (`server.py`) | VPS | HTTP dashboard, job submission, enrollment API |
| Redis | VPS | RQ job queue backend |
| TimescaleDB | VPS | Postgres + time-series extension; stores tracking + ball data |
| Metabase | VPS | Analytics dashboards over TimescaleDB |
| RQ Worker | Runpod | Polls Redis, runs the full GPU pipeline per job |
| S3 | AWS | Durable input video storage and output artifact storage |

---

## Job Lifecycle

1. A video is uploaded to S3 at `{bucket}/{prefix}/videos/{match_id}/input.mp4`
2. A job is queued (via dashboard or API) with a `match_id` and optional flags
3. The Runpod RQ worker picks up the job from Redis
4. `jobs.py → run_pipeline_job(match_id)` executes the full pipeline
5. All stage outputs are written to `/tmp/football_work/outputs/{match_id}/`
6. `db_ingest.py` writes parquet data into TimescaleDB
7. Outputs and logs are uploaded back to S3

---

## The 9-Stage Tracker (`src/exp_det_track/`)

The core of the system is a staged, checkpoint-based tracking pipeline. Each stage reads a Parquet file written by the previous stage, does one well-defined job, and writes its own output Parquet. Stages are idempotent — if the checkpoint file already exists, the stage is skipped automatically.

```mermaid
flowchart TD
    V["input.mp4"] --> S1
    S1["Stage 1<br/>YOLO Detection"] --> S2
    S2["Stage 2<br/>Second-pass NMS"] --> S3
    S2 --> S4
    S3["Stage 3<br/>Forward Tracker<br/>BoostTrack++"] --> S5
    S4["Stage 4<br/>Backward Tracker<br/>BoostTrack++"] --> S5
    S5["Stage 5<br/>Fwd/Bwd Merge<br/>Hungarian + IoU"] --> S6
    S6["Stage 6<br/>AFLink Stitching"] --> S7
    S7["Stage 7<br/>Backfill<br/>interp / Kalman / optflow"] --> S8
    S8["Stage 8<br/>Smoothing<br/>GSI / RTS"] --> S9
    S9["Stage 9<br/>Final Emit<br/>track_confidence"]
```

### Stage 1 — YOLO Detection → Parquet

Runs `yolo26l.pt` (a large YOLO model tuned for full-resolution broadcast frames) on every frame of the video. Batch size is auto-calculated from available VRAM. Writes one row per raw detection: `{frame_id, det_idx, x1, y1, x2, y2, conf}`. No track IDs are assigned at this stage.

**Output:** `stage_1_detections.parquet`

---

### Stage 2 — Second-Pass NMS

Runs a second round of Non-Maximum Suppression using `torchvision.ops.nms()` independently of YOLO's built-in NMS. This decouples threshold tuning from GPU inference — you can re-tune and re-run NMS without re-detecting. Adds an `nms_kept` boolean column so the full pre-NMS detection set is preserved for traceability.

**Output:** `stage_2_nms_detections.parquet`

---

### Stages 3 & 4 — Chunk-Parallel Tracker (Forward + Backward)

Feeds the NMS-kept detections frame-by-frame into **BoostTrack++**, a Kalman-filter-based tracker enhanced with **Soft-BIoU** (Bounding box Intersection over Union with inflation) and **ROCM** (velocity exponential decay) for robust matching during tackles and non-linear motion.

**Chunk-Parallel Architecture:** To process massive 78k+ frame clips without OOM errors and maximize GPU/CPU utilization, the tracking stages split the video into independent overlapping chunks (e.g., `TRACKER_N_CHUNKS=8`). 
- **Stage 3 (Forward Pass):** Iterates frames sequentially per chunk.
- **Stage 4 (Backward Pass):** Iterates frames in reverse per chunk. Employs a fixed **Mini-RAM Cache** (`BWD_CACHE_SIZE=150`) to completely eliminate OpenCV's severe $O(N^2)$ backward-seek overhead, achieving up to a 14x speedup.
For `N=8` chunks, 16 isolated OS processes spawn concurrently. Each chunk assigns track IDs from a mathematically isolated namespace (e.g., Chunk 1: 10,001–11,000) to prevent collisions. Boundary fragmentation is resolved downstream by Stage 5 and 6.

**Camera motion compensation (ORB-GMC):** Football cameras pan frequently. Without correction, camera motion looks like player motion and causes the Kalman filter to predict incorrectly. ORB-GMC estimates the inter-frame affine warp from ORB feature matches on an aggressively downscaled frame (`ORB_GMC_DOWNSCALE=2.0` to `4.0`) and applies it to Kalman-predicted positions before matching.

**Outputs:** `stage_3_tracks_forward.parquet` and `stage_4_tracks_backward.parquet` (assembled from all chunks)

---

### Stage 5 — Forward/Backward Merge

Merges the forward and backward track sets into a single unified track space. Uses a Hungarian algorithm on IoU overlap to match forward tracks to backward tracks. Where a forward and backward track describe the same player, they are merged under one canonical `track_id`. The `box_source` column records whether a given row came from the forward pass, backward pass, or was the result of a merge.

**Output:** `stage_5_tracks_merged.parquet`

---

### Stage 6 — AFLink Stitching

Tracks can be fragmented — a player walks behind a referee, loses detection for a few frames, and re-appears as a new track ID. AFLink bridges these gaps using an appearance-based linkage model. It looks at tracklets that ended and tracklets that started within a configurable time window, and stitches them together under one track ID when the appearance cost is low enough.

**Output:** `stage_6_tracks_stitched.parquet`

---

### Stage 7 — Backfill

Fills in gaps in track coverage — frames where a track has no box because the player was briefly missed by detection. Three sub-methods are available (each independently togglable):

| Method | When used | How it works |
|--------|-----------|-------------|
| **Interpolation** | Short gaps (< max_gap_frames) | Linear interpolation between last and next known box |
| **Kalman extrapolation** | Slightly longer gaps | Extends Kalman filter predictions into the gap |
| **YOLO redetect** | Opt-in, GPU-intensive | Re-runs detector on gap frames and associates to nearby tracks |
| **Optical flow** | Opt-in, slow | Uses dense optical flow to estimate motion through the gap |

All synthetic rows are marked with `is_synthetic=True` so downstream consumers can filter them if needed.

**Output:** `stage_7_tracks_backfilled.parquet`

---

### Stage 8 — Trajectory Smoothing

Raw tracker outputs are jittery — the bounding box jiggles even for a stationary player because YOLO's box position varies slightly each frame. Stage 8 smooths trajectories per track using one of:

- **GSI (Gaussian Smoothing Interpolation)** — default; a Gaussian kernel with half-width `tau` applied per-coordinate per-track
- **RTS (Rauch-Tung-Striebel smoother)** — Kalman-based backward smoother
- **Spline** — cubic spline interpolation

Row count is identical to Stage 7 (smoothing preserves all rows).

**Output:** `stage_8_tracks_smoothed.parquet`

---

### Stage 9 — Final Emit

Computes a `track_confidence` score for each track based on: track length, fraction of real (non-synthetic) frames, and detection confidence distribution. This score lets the database and any consumer weight tracks by reliability. The final Parquet is the canonical output of the tracker.

**Output:** `stage_9_final.parquet`

---

## Ball Pipeline

Runs in parallel to the player tracker (separate job steps in `jobs.py`):

1. `ball.py` — runs a custom-trained YOLO model (`ball_best.pt`) on every frame, writes `ball_detections.jsonl`
2. `ball_track.py` — smooths and interpolates the ball trajectory (the ball is frequently occluded), writes `ball_track.parquet`

---

## Database Schema

All data lands in **TimescaleDB** (Postgres + time-series hypertable extension). Main tables:

| Table | Contents |
|-------|----------|
| `matches` | One row per match: `match_id`, `video_path`, `fps` |
| `player_positions` | Per-frame tracking data (downsampled to ~10 FPS): `match_id`, `frame_id`, `track_id`, `x1/y1/x2/y2`, `conf`, `is_synthetic` |
| `ball_positions` | Per-frame ball position: `match_id`, `frame_id`, `x`, `y`, `conf` |
| `players` | Enrolled player info: `player_id`, `name`, `team` |
| `player_images` | Raw enrollment images per player |
| `player_faces` | 512-d ArcFace embeddings per enrollment image |
| `track_identity` | Auto face-matching results: which `track_id` maps to which `player_id` |
| `track_identity_manual` | Manual overrides (human corrections) |
| `track_identity_final` | View combining both; manual takes priority over auto |

---

## S3 Layout

```
{bucket}/{prefix}/
├── videos/{match_id}/input.mp4          # input — uploaded before job
├── outputs/{match_id}/
│   ├── player_tracks.jsonl              # legacy flat output (ball pipeline)
│   ├── players.parquet
│   ├── frames.parquet
│   ├── ball_detections.jsonl
│   ├── ball_track.parquet
│   └── stage_9_final.parquet           # new tracker output
├── logs/{match_id}/pipeline.log        # stdout of every pipeline step
└── enroll/player_{id}/*.jpg            # player enrollment images
```

---

## Configuration

All configuration is environment-variable driven via `src/config.py`. Key variables:

| Variable | What it controls |
|----------|-----------------|
| `PLAYER_MODEL_PATH` | Path to YOLO weights for player detection |
| `BALL_MODEL_PATH` | Path to ball detector weights |
| `PIPELINE_EXP_ID` | Experiment ID (determines checkpoint directory) |
| `CONCURRENT_TRACKER_PASSES` | Run tracking passes concurrently |
| `TRACKER_N_CHUNKS` | Number of chunks to split the video into for parallel tracking |
| `ORB_GMC_ENABLED` / `ORB_GMC_DOWNSCALE` | Enable camera motion compensation and set resolution downscale factor |
| `TRACKER_MAX_AGE` | Frames before a lost track is deleted (e.g., 60) |
| `TRACKER_MIN_HITS` | Frames a track must be seen before it is confirmed |
| `MERGE_IOU_THRESH` | IoU threshold for Stage 5 forward/backward track merging |
| `AFLINK_MAX_GAP_FRAMES` | Maximum track gap window for Stage 6 AFLink stitching |
| `NMS_IOU_THRESH` / `NMS_CONF_THRESH` | Stage 2 NMS thresholds |
| `SMOOTHING_METHOD` / `GSI_TAU` | Stage 8 smoothing algorithm and kernel width |
| `BACKFILL_*_ENABLED` | Toggle individual backfill sub-methods in Stage 7 |
| `VRAM_CAP_GB` / `VRAM_SAFETY_MARGIN_GB` | GPU VRAM budget constraints for auto-batch sizing |

---

## Running a Match (End to End)

```bash
# 1. Upload video to S3
aws s3 cp match.mp4 s3://{bucket}/{prefix}/videos/{match_id}/input.mp4

# 2. Start the RQ worker on Runpod
cd /workspace/football_vision
source .venv/bin/activate
set -a && source .env.runpod && set +a
export PYTHONPATH="$(pwd)"
rq worker football --url "$REDIS_URL"

# 3. Queue the job (from dashboard or CLI)
#    Dashboard: http://{vps-host}:8000/dashboard
#    CLI (on VPS): python -c "from rq import Queue; from redis import Redis; ..."

# 4. Watch the log
tail -f /tmp/football_work/logs/{match_id}/pipeline.log
```

Each pipeline step prints `EXIT CODE: 0` on success. Any non-zero exit code stops the pipeline and the error is logged.

---

## Player Identity (ReID)

> **Note:** This pipeline lives on the `bodyreid` branch and is an opt-in step. It runs after the 9-stage tracker and requires enrolled players in the database.

The identity layer answers the question: *which real player is track ID 42?* It does this by combining two independent appearance signals — face and body — and resolving them through a multi-stage matching pipeline.

### Overview

```mermaid
flowchart TD
    T["stage_9_final.parquet<br/>Track IDs"] --> BE
    T --> FE
    BE["Body Embedding<br/>CLIP ViT-B/16<br/>512D per track"] --> M
    FE["Face Embedding<br/>InsightFace / AdaFace<br/>per track"] --> M
    G["Player Gallery<br/>face embeddings in DB"] --> M
    M["Identity Merge<br/>merge_tracks.py"]
    M --> R["track_id to player_id"]
```

---

### Body Embedding — `extract_clip_body_embeddings.py`

Produces one **512D CLIP appearance embedding per track** to represent what a player looks like (kit colour, build, etc.) independent of whether their face is visible.

**How it works:**

1. For each track, candidate frames are sampled uniformly across the track's duration — preferring frames where the player is temporally spread out to capture appearance variation.
2. Each candidate frame is filtered by **IoU isolation**: if any neighbouring detection overlaps the player's bbox by more than 10% IoU, the frame is rejected. This prevents other players contaminating the crop.
3. Surviving crops are padded ~3% and size-filtered (tiny, partial, or unusually-shaped bboxes are dropped).
4. Each crop goes through: `resize 224×224 → BGR→RGB → CLIP normalisation → CLIP ViT-B/16 → 512D embedding`.
5. Per-track embeddings are averaged into a single prototype vector.

**Output:** `clip_body_embeddings_{match_id}.parquet` — one row per track.

---

### Face Embedding — `extract_track_face_embeddings_fast.py`

Produces face embeddings for each track, running on the same video in a single pass.

Most of the complexity here is **quality control** — the model only sees clean, aligned faces.

**How it works:**

1. **Candidate selection:** frames are ranked by player size and motion stability; the best frames are selected as strict candidates, with a looser fallback set kept in reserve.
2. **Head localisation:** if player keypoints are available, they are used to crop just the head region instead of the full body bbox — this improves face detection accuracy on broadcast frames where players are small.
3. **Quality gates:** InsightFace runs face detection on each head crop. A face is rejected if it fails any of: low detector confidence, face too small, excessive blur, extreme head pose (yaw/pitch), or if the detected "face" fills most of the crop (false positive).
4. **Alignment:** passing faces are aligned using facial landmarks. If alignment fails, a centre-crop fallback is used.
5. **Embedding:** aligned faces pass through InsightFace or AdaFace (optionally with flip-TTA) to produce embeddings.
6. **Loose recovery:** tracks that produced zero embeddings from the strict path are retried using the loose candidate set.

**Output:** `track_face_embeddings_{match_id}.parquet` — multiple embeddings per track (one per successful face crop), with quality metadata and a `strict`/`loose` source flag.

---

### Identity Merge — `merge_tracks.py`

Takes the body embeddings, face embeddings, and the enrolled player gallery, and resolves `track_id → player_id`.

**Assignment priority (highest to lowest confidence):**

```
1. Face Vote          — face embedding matched against player gallery
2. Body Expansion     — face-less tracks assigned by CLIP similarity to anchors
3. Hungarian Fallback — global optimisation over remaining unassigned tracks
4. Unassigned         — track could not be linked to any enrolled player
```

**Step by step:**

1. **Track pruning:** very short tracks, ghost/static tracks, and malformed bboxes are removed before any matching.

2. **Face voting:** each face embedding for a track is compared against the player gallery. Strict embeddings cast a full vote; loose embeddings cast a half vote. A player assignment is made only if the vote total is strong and consistent — this is the highest-confidence signal in the system.

3. **Negative graph:** hard constraints are built to prevent impossible assignments. Two tracks cannot be the same player if they overlap in time, or if they voted strongly for different players.

4. **Body expansion:** face-voted tracks become identity anchors. For each anchored player, a CLIP prototype is computed from all their assigned tracks. Unassigned tracks are compared against every anchor's prototype; if the cosine similarity is high enough and no temporal constraint is violated, the track is assigned to that player. This propagates identity to tracks where the player's face was never visible.

5. **Hungarian matching:** remaining unresolved tracks go through a global assignment step using a cost matrix of `50% face evidence + 50% CLIP body similarity`. Hungarian matching finds the globally optimal assignment while respecting all negative-graph constraints.

6. **Validation:** coverage, temporal conflict rate, body prototype consistency, and assignment source breakdown are computed and logged to detect bad merges.

**Output:** `merged_identity_{match_id}.parquet` — `track_id`, `player_id`, `assignment_source`.

---

### Identity in the Database

| Table | Contents |
|-------|----------|
| `player_faces` | 512-d ArcFace embeddings from enrolled player photos (gallery) |
| `track_identity` | Auto-assigned `track_id → player_id` with source label |
| `track_identity_manual` | Human corrections |
| `track_identity_final` | View: manual overrides take priority over auto assignments |

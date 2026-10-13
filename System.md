# Football Vision — Complete System Architecture & Technical Stack Specification

## 1. Executive Summary & Problem Domain

**Football Vision** is an enterprise-grade computer vision, multi-object tracking (MOT), player re-identification (ReID), and spatio-temporal time-series analytics system engineered for broadcast football (soccer) video footage.

### The Domain Challenges
Broadcast football footage presents unique computer vision challenges:
1. **Visual Homogeneity**: All 10 outfield players on each team wear identical kits, socks, and shorts, causing traditional color-histogram and naive ReID models to collapse.
2. **Dynamic Non-Linear Motion & Occlusions**: Sprinting, sliding tackles, rapid directional cuts, and multi-player cluster scrums cause severe bounding-box overlap and trajectory crossing.
3. **Broadcast Camera Kinematics**: Broadcasters use panning, zooming, and panoramic cameras (such as the Pixellot Air NXT dual-sensor panoramic system with digital pan-crop). Camera panning causes Kalman filters to confuse background motion with player velocity.
4. **Resolution & Scale Discrepancies**: Players in far-field broadcast cameras span only 60–120 pixels in height and 25–60 pixels in width; facial features often occupy fewer than 15–20 pixels, requiring specialized part-based body ReID rather than pure facial recognition.
5. **High-Throughput Analytics Requirements**: Millions of spatial coordinates per match must be queried with sub-millisecond latency for heatmaps, tactical speed estimations, and analytics dashboards.

### The System Solution
Football Vision resolves these challenges through a decoupled cloud architecture:
- **Bidirectional 9-Stage Tracker (`exp_det_track`)**: BoostTrack++ Kalman tracking enhanced with Soft-BIoU, ROCM velocity exponential decay, ORB Camera Motion Compensation (ORB-GMC), Observation-Centric Re-Update (ORU), tracklet purity splitting, AFLink stitching, and Constrained Multicut graph partitioning.
- **Dedicated Ball Tracking Engine**: Ultralytics YOLO ball detection filtered by area gating, jump velocity physics bounds, and ballistic trajectory interpolation.
- **Two-Tier Identity Layer**: Face enrollment via mobile QR/web with InsightFace/ArcFace + AdaFace, augmented by part-based body appearance models (PRTreID / BPBReID Swin-B 6-part) with temporal co-presence negative graph conflict resolution.
- **TimescaleDB Spatio-Temporal Storage**: PostgreSQL 16 hypertable with millisecond-dimension indexing (`t_ms`) partitioned for instant dashboard rendering.
- **Distributed Asynchronous Execution**: FastAPI web endpoints and Redis Queue (RQ) running on a VPS host, offloading heavy GPU pipelines to RunPod instances backed by Amazon S3 storage.

---

## 2. Technical Stack Matrix

| Layer / Subsystem | Technology / Library | Version / Pin | Purpose & Implementation Details |
|---|---|---|---|
| **Programming Language** | Python | `3.10` (Worker) / `3.11` (Host) | Core runtime across all services, scripts, and algorithms |
| **Deep Learning Framework** | PyTorch / Torchvision | `2.2.0` (CUDA 12.1.1) | Base GPU inference runtime (pre-installed in RunPod base image) |
| **Object Detection** | Ultralytics YOLO | `8.4.69` | Player detection (`yolo26l.pt` / `yolov8m.pt`), pose keypoints (`yolo26l-pose.pt`), and custom ball detector (`ball_best.pt`) |
| **Object Tracking Math** | BoostTrack++ / FilterPy / SciPy | `scipy==1.13.1` | 8D constant-velocity Kalman filter, Soft-BIoU, Hungarian bipartite matching (`linear_sum_assignment`) |
| **Camera Motion Compensation** | OpenCV Headless | `4.10.0.84` | FAST feature detection, ORB descriptors, Hamming BFMatcher, `estimateAffinePartial2D` RANSAC warp |
| **Part-Based Body ReID** | PRTreID / BPBReID | `v1.3.1` / Swin-B | 6-part sports-trained appearance model (Swin-B backbone, 512D per part), visibility-weighted cosine similarity |
| **Face ReID & Embeddings** | InsightFace / AdaFace | Buffalo_L / IR-101 | 512D ArcFace embeddings, MTCNN/RetinaFace detection, 5-point landmark affine normalization |
| **Relational & Time-Series DB**| TimescaleDB (PostgreSQL) | `Postgres 16` | Hypertables indexed on `[match_id, t_ms]` for sub-millisecond trajectories |
| **Database ORM / Ingestion** | SQLAlchemy / Psycopg2 | `2.x` / `2.9.9` | Connection pooling (`pool_pre_ping`), parameterized bulk chunked inserts (5,000 rows/chunk) |
| **Message Broker & Queue** | Redis / Python RQ | `Redis 7` / `RQ` | Job queue backend for asynchronous match processing and worker status tracking |
| **Backend REST API** | FastAPI / Uvicorn | `0.110+` | Web dashboard, video upload handler, mobile enrollment API (`/enroll`), job trigger |
| **Data Serialization** | Apache Arrow / Parquet / Pandas | `pyarrow==17.0.0`, `pandas==2.2.2` | Idempotent stage checkpoints, columnar storage, efficient zero-copy IO |
| **Numerical Math & Arrays** | NumPy | `1.26.4` (RunPod) / `2.x` | Strict NumPy 1.x pin on RunPod to guarantee C-API compatibility with PyTorch 2.2.0 |
| **Cloud Storage** | AWS S3 / Boto3 | Latest AWS SDK | Durable blob storage for match videos (`input.mp4`), parquets, logs, and enrollment photos |
| **Containerization** | Docker & Docker Compose | Compose v2 | Multi-container stack (API, Redis, TimescaleDB, Adminer, Metabase) |
| **Business Intelligence** | Metabase | Latest container | Tactical heatmaps, speed over time, physical metrics, player dashboards |
| **Frontend UI** | Vanilla HTML5 / Modern CSS / JS | Native ES6 | Mobile selfie enrollment page (`enroll.html`) with camera stream and photo review |

---

## 3. End-to-End System Architecture

```mermaid
flowchart TB
    subgraph CLIENT["Client Tier"]
        C1["Mobile Web Enrollment<br/>(/enroll/web)"]
        C2["Admin Dashboard<br/>(:8000/dashboard)"]
        C3["BI Analytics<br/>Metabase (:3000)"]
    end

    subgraph VPS["VPS Backend Services (Docker Compose)"]
        API["FastAPI Server<br/>(:8000)<br/>server.py & enroll_api.py"]
        REDIS["Redis Broker<br/>(:6379)<br/>Queue: 'football'"]
        DB["TimescaleDB (PG16)<br/>(:5432)<br/>Hypertables & Relations"]
        ADM["Adminer DB Browser<br/>(:8080)"]
        META["Metabase Engine<br/>(:3000)"]
    end

    subgraph CLOUD["Cloud Blob Tier"]
        S3["AWS S3 Bucket<br/>- videos/{match_id}/input.mp4<br/>- outputs/{match_id}/*.parquet<br/>- logs/{match_id}/pipeline.log<br/>- enroll/{player_id}/*.jpg"]
    end

    subgraph GPU["RunPod GPU Worker Tier"]
        W["RQ Worker Daemon<br/>worker.py"]
        JOBS["Pipeline Orchestrator<br/>jobs.py"]
        TRACKER["9-Stage BoostTrack++ Engine<br/>src/exp_det_track/run.py"]
        BALL["Ball Tracking Engine<br/>ball.py & ball_track.py"]
        REID["Player Identity Engine<br/>extract.py & match_tracks_to_players.py"]
        INGEST["Timescale Ingestor<br/>db_ingest.py"]
    end

    C1 -->|Upload selfie + profile| API
    C2 -->|Enqueue match processing| API
    API -->|Push task payload| REDIS
    API -->|Write player metadata| DB
    API -->|Upload photos & videos| S3

    W -->|Poll 'football' queue| REDIS
    W -->|Execute task| JOBS
    JOBS -->|Fetch input.mp4| S3
    JOBS --> TRACKER
    JOBS --> BALL
    JOBS --> REID
    TRACKER --> INGEST
    BALL --> INGEST
    REID --> INGEST
    INGEST -->|Bulk chunked insert| DB
    JOBS -->|Push parquets & logs| S3

    DB --> ADM
    DB --> META
    META --> C3
```

### Component Roles & Host Network Topology
- **FastAPI (`src/server.py`, `src/enroll_api.py`) [VPS :8000]**: Exposes REST endpoints, serves static web assets, provides the operational dashboard, handles video file uploads, and acts as the entrypoint for mobile player enrollment.
- **Redis (`redis:7-alpine`) [VPS :6379]**: Acts as an in-memory task broker for Python RQ with an 8-hour task timeout.
- **TimescaleDB (`timescale/timescaledb:latest-pg16`) [VPS :5432]**: Relational store for player rosters and match catalogs; partitioned hypertable store for spatio-temporal tracking coordinates.
- **Metabase & Adminer [VPS :3000 / :8080]**: Web portals for interactive business intelligence, SQL debugging, and match trajectory analysis.
- **RQ Worker (`src/worker.py`, `src/jobs.py`) [RunPod GPU]**: Autonomous worker polling Redis via public VPS IP/hostname, executing compute-intensive deep learning pipelines on NVIDIA RTX 6000 Ada / A100 GPUs.
- **AWS S3 Storage**: Decouples storage from transient GPU workers, persisting all large video files, Parquet checkpoints, and log outputs.

---

## 4. The 9+4 Stage Tracking Pipeline (`src/exp_det_track/`)

The primary computer vision engine is an offline, checkpoint-based, bidirectional tracking pipeline. Every stage reads one or more Parquet files, executes a transformation, and writes an output Parquet file. Stages are idempotent: if the stage's target Parquet exists, the stage is skipped unless `--force` or `PIPELINE_FORCE_RERUN=1` is specified.

```mermaid
flowchart TD
    VID["input.mp4 (1080p, 25-50 FPS)"] --> S1
    S1["Stage 1: YOLO Detection<br/>yolo26l.pt / yolov8m.pt<br/>(Dynamic VRAM batching)"] --> P1["stage_1_detections.parquet"]
    P1 --> S2["Stage 2: Second-Pass NMS<br/>torchvision.ops.nms<br/>(IoU=0.5, Conf=0.35)"]
    S2 --> P2["stage_2_nms_detections.parquet"]
    
    P2 -->|Optional| S2B["Stage 2b: ReID Producer<br/>BPBReID Swin-B 6-part (512D)<br/>Crop Gating & Aspect Preserve"]
    S2 --> S3["Stage 3: Forward BoostTrack++<br/>Kalman + Soft-BIoU + ROCM<br/>ORB-GMC Pan Compensation<br/>H4 ORU + §9.4 Birth Gate"]
    S2 --> S4["Stage 4: Backward BoostTrack++<br/>Reverse Iteration<br/>150-frame Mini-RAM Cache"]
    
    S3 --> P3["stage_3_tracks_forward.parquet"]
    S4 --> P4["stage_4_tracks_backward.parquet"]
    
    P3 & P4 --> S5["Stage 5: Forward/Backward Merge<br/>Hungarian on IoU Overlap<br/>Stage-5 Per-Det Dedup<br/>Stage-5 Appearance Veto"]
    S5 --> P5["stage_5_tracks_merged.parquet"]
    
    P5 -->|Optional| S5B["Stage 5b: Sampled Embed<br/>K crops per tracklet"]
    P5 -->|Optional| S5C["Stage 5c: Purity Split<br/>Deepest Seam Appearance Cut<br/>300001+ ID Namespace"]
    
    P5 --> S6["Stage 6: AFLink & Multicut<br/>Spatio-Temporal Linkage<br/>§4b Appearance Floor Veto<br/>G1 Appearance-Led Proposer<br/>WS-Merge Constrained Multicut"]
    S6 --> P6["stage_6_tracks_stitched.parquet"]
    
    P6 --> S7["Stage 7: Trajectory Backfill<br/>Linear BBox Interp<br/>Kalman Bidirectional Fill<br/>Dense Optical Flow (Optional)"]
    S7 --> P7["stage_7_tracks_backfilled.parquet"]
    
    P7 --> S8["Stage 8: Trajectory Smoothing<br/>Gaussian Smoothing (GSI, tau=10)<br/>Defensive (track_id, frame_id) Dedup"]
    S8 --> P8["stage_8_tracks_smoothed.parquet"]
    
    P8 --> S9["Stage 9: Final Emit & Validation<br/>track_confidence Computation<br/>Schema Invariant Validation"]
    S9 --> P9["stage_9_final.parquet"]
```

### Detailed Method Breakdown by Stage

#### Stage 1: Full-Resolution YOLO Detection (`stage_1_detect.py`)
- **Model**: `models/yolo26l.pt` (Ultralytics YOLO, 53 MB weights) or `yolo26l-pose.pt` for 17 COCO keypoints.
- **Resolution**: Native broadcast resolution `IMG_SIZE=1920` (1080p).
- **Dynamic VRAM Batching**: `estimate_batch_size()` dynamically computes batch size based on available CUDA VRAM (`VRAM_CAP_GB=40`, safety margin `8GB`), eliminating out-of-memory crashes on multi-GPU nodes.
- **Output Schema**: `stage_1_detections.parquet` containing `frame_id (i64)`, `det_idx (i64)`, `x1, y1, x2, y2 (f32)`, and `conf (f32)`.

#### Stage 2: Second-Pass NMS (`stage_2_nms.py`)
- **Mechanism**: Runs independent `torchvision.ops.nms` with `NMS_IOU_THRESH=0.5` and `NMS_CONF_THRESH=0.35`.
- **Architectural Value**: Decouples NMS hyperparameter tuning from heavy YOLO GPU inference.
- **Audit Traceability**: All pre-NMS rows are preserved; surviving detections are flagged with `nms_kept=True`.

#### Stage 2b: Part-Based ReID Producer (`stage_2b_embed.py` - Optional/Gated)
- **Model Backbone**: `bpbreid_swin6_from_test2` (timm Swin-B transformer backbone, 6 body parts, 512 dimensions per part = 3,072D composite vector).
- **Crop Quality Gate (`crop_gate.py`)**: Filters crops before embedding:
  - Laplacian blur variance threshold: `REID_CROP_GATE_BLUR_VAR_MIN=50.0`.
  - Truncation / boundary clamp: `REID_CROP_GATE_TRUNC_FRAC_MAX=0.2`.
  - Multi-person bounding-box containment: `REID_CROP_GATE_CONTAINMENT_THRESH=0.5`.
  - Adaptive turf background exclusion via measured HSV turf profiles (`REID_TURF_PROFILE_PATH`).
- **Aspect Preservation**: Option to preserve native bbox aspect ratio with neutral ImageNet-mean center-padding instead of anisotropic stretching.
- **VRAM Hygiene**: Flushes ReID model and executes `torch.cuda.empty_cache()` before tracking starts.

#### Stages 3 & 4: Chunk-Parallel Bidirectional BoostTrack++ (`stage_3_track_forward.py`, `stage_4_track_backward.py`)
- **BoostTrack++ State Machine**: 8D constant-velocity Kalman filter tracking state vector:
  $$\mathbf{x} = [c_x, c_y, a, h, v_{cx}, v_{cy}, v_a, v_h]^T$$
  where $c_x, c_y$ is the bounding box center, $a = w/h$ is aspect ratio, and $h$ is height.
- **Soft-BIoU (Buffered IoU)**: Expands the candidate bounding box boundaries during player collisions by buffer factor `_BIOU_FRAC=0.25` ($\text{buffer} = 0.25 \times h$) and similarity metric `_BIOU_SIM=0.08` to prevent track loss during tackles and scrums.
- **ROCM (Reciprocal Optical/Covariance Motion)**: Exponentially decays Kalman velocities during missed detections:
  $$v_{cx}, v_{cy} \leftarrow v_{cx}, v_{cy} \times 0.85^{(\text{time\_since\_update})}$$
- **ORB Global Motion Compensation (ORB-GMC)**: Corrects for broadcast camera pans:
  - Downscales frame by $4\times$ (`ORB_GMC_DOWNSCALE=4.0`, processing at $480\times270$ for $3\times$ speedup).
  - Detects FAST keypoints + 300 ORB descriptors.
  - Matches with BFMatcher Hamming distance and computes affine warp matrix via RANSAC `estimateAffinePartial2D`.
  - Warps predicted Kalman box centers before Hungarian bipartite matching.
- **H4 Observation-Centric Re-Update (ORU)**: When a track is re-associated after coasting $G \ge 2$ frames, ORU retroactively re-estimates velocity across the two observed endpoints instead of relying on coasted predictions.
- **§9.4 Birth Gate**: Prevents sliver/ghost tracks from spawning near image borders or from low-confidence noise detections.
- **150-Frame Mini-RAM Cache (Stage 4)**: Backward tracking reads frames in reverse ($N \to 0$). Standard OpenCV backward seeks incur $O(N^2)$ decoding penalties; the 150-frame RAM cache delivers a $14\times$ speedup on backward passes.
- **Chunk Parallelism (`stage_3_4_chunk_orchestrator.py`)**: Slices massive matches into $K$ overlapping chunks processed by concurrent OS worker processes with partitioned track ID namespaces (e.g., Chunk 1: `10001+`, Chunk 2: `20001+`).

#### Stage 5: Forward/Backward Track Merge (`stage_5_merge_tracks.py`)
- **Hungarian IoU Overlap**: Merges forward and backward trajectories on overlapping temporal windows using `scipy.optimize.linear_sum_assignment` (`MERGE_IOU_THRESH=0.25`, `MERGE_MIN_OVERLAP_RATIO=0.3`).
- **Orphan Management**: Unmatched backward tracks are preserved as new tracks under the `200001+` namespace.
- **Stage-5 Per-Detection Deduplication (`STAGE5_DEDUP_ENABLED=True`)**: Resolves multi-track competition so that each `(frame_id, src_det_idx)` maps to at most one output track.
- **Stage-5 Appearance Veto (`STAGE5_APP_VETO_ENABLED`)**: Uses Swin-6 part cosine similarity to veto wrong merges proposed by pure geometry during player crossings.

#### Stages 5b & 5c: Sampled Embeddings & Purity Splitter
- **Stage 5b (`stage_5b_embed.py`)**: Computes appearance embeddings only on $K=10$ quality-selected crops per merged tracklet, reducing ReID forward passes by $10\times$ to $50\times$.
- **Stage 5c (`stage_5c_split.py`)**: Post-hoc tracklet splitter. Identifies impure tracklets (where two players swapped mid-stream) by finding the deepest temporal appearance cosine seam ($< 0.80$) and splitting the track into a pure segment under the `300001+` namespace.

#### Stage 6: AFLink Tracklet Stitching & Constrained Multicut (`stage_6_aflink.py`, `multicut.py`)
- **Geometric AFLink**: Reconnects fragmented tracklets using spatio-temporal distance metrics:
  $$\text{score} = \frac{(1 - \frac{d}{d_{\max}}) + (1 - \frac{\Delta t}{\Delta t_{\max}}) + (1 - \frac{|A_1 - A_2|}{\max(A_1, A_2)})}{3}$$
  with $d_{\max} = 100\text{ px}$, $\Delta t_{\max} = 60\text{ frames}$, and threshold $\ge 0.5$.
- **§4b Appearance Floor Veto**: Rejects geometric merges if visibility-weighted part cosine similarity falls below `REID_APP_SIM_FLOOR=0.9098` (with unmasked cosine fallback `REID_APP_UNMASKED_FLOOR=0.95`).
- **G1 Arm-4b Appearance-Led Proposer**: Allows appearance to actively propose long-range tracklet stitches up to $\Delta t=60$ frames, gated by a stabilized distance ceiling ($873.5\text{ px}$).
- **WS-Merge Constrained Multicut (`multicut.py`)**: Solves a Greedy Additive Edge Contraction (GAEC) graph partition:
  - Attractive edges: Swin-6 cosine similarity $\ge 0.95$.
  - Repulsive edges (Cannot-Link): Negative-graph temporal co-presence (tracks co-existing $>3$ frames in the same frame can never merge).

#### Stage 7: Trajectory Backfill (`stage_7_backfill.py`)
- **Linear Interpolation**: Fills short detection dropouts ($\le 5$ frames).
- **Bidirectional Kalman Extrapolation**: Propagates forward and backward Kalman predictions for gaps up to 60 frames.
- **Farneback Dense Optical Flow**: Optional motion-field tracking across complex non-linear maneuvers.
- **Synthetic Flagging**: Every synthesized bounding box is stamped with `is_synthetic=True` and `box_source ∈ {"interp", "kalman", "optflow"}`.

#### Stage 8: Trajectory Smoothing (`stage_8_smooth.py`)
- **Gaussian Smoothing Interpolation (GSI)**: Eliminates detection jitter using a 1D Gaussian kernel:
  $$K(t) = \exp\left(-\frac{t^2}{2\tau^2}\right)$$
  with half-width $\tau = 10$ ($\text{kernel window} = 2\tau + 1 = 21\text{ frames}$).
- **Coordinate Transformation**: Independently smooths $x_1, y_1, x_2, y_2$ per track while preserving row counts and metadata flags byte-for-byte.
- **Defensive Deduplication**: Audits and deduplicates any duplicate `(track_id, frame_id)` instances prior to dense interpolation.

#### Stage 9: Final Emission & Verification (`stage_9_emit.py`)
- **Track Confidence Calculation**: Computes a confidence score per track:
  $$\text{track\_confidence} = \frac{1}{\sum_{i \in \text{real}} 1} \sum_{i \in \text{real}} \text{conf}_i \times \frac{N_{\text{real}}}{N_{\text{total}}}$$
- **Schema Validation**: Validates bounding box boundary invariants ($x_1 < x_2$, $y_1 < y_2$, non-negative dimensions), verifies that no NaNs exist, and writes the canonical artifact: `stage_9_final.parquet`.

---

## 5. Ball Detection & Tracking Engine (`src/ball.py`, `src/ball_track.py`)

The football tracking pipeline runs in parallel with player tracking:

```mermaid
flowchart LR
    V["input.mp4"] --> B1["ball.py<br/>YOLO ball_best.pt<br/>(conf >= 0.05)"]
    B1 --> J1["ball_detections.jsonl"]
    J1 --> B2["ball_track.py<br/>- Area BBox Gating<br/>- Max Jump Velocity Gate<br/>- Linear & Velocity Interpolation"]
    B2 --> P1["ball_track.parquet"]
```

### 1. Detection (`src/ball.py`)
- **Model**: Custom-trained Ultralytics YOLO football model (`models/ball_best.pt`).
- **Filtering**: Picks the highest-confidence bounding box candidate per frame with confidence threshold `BALL_CONF=0.05` (intentionally permissive to capture blurred, fast-moving balls).
- **Serialization**: Writes raw detections to `ball_detections.jsonl`.

### 2. Trajectory Reconstruction & Smoothing (`src/ball_track.py`)
- **Bounding Box Area Filter**: Filters out false positives (e.g. boots, socks, stadium lights) using pixel area constraints:
  $$\text{BALL\_MIN\_AREA} = 5\text{ px} \le \text{Area} \le \text{BALL\_MAX\_AREA} = 800\text{ px}$$
- **Physics Jump Velocity Gate**: Drops teleporting false positives caused by background crowd artifacts:
  $$\Delta \text{distance} = \sqrt{(c_{x, t} - c_{x, t-1})^2 + (c_{y, t} - c_{y, t-1})^2} \le \text{BALL\_MAX\_JUMP\_PX} = 220\text{ px}$$
- **Ballistic Gap Interpolation**: Interpolates lost ball coordinates across occlusion gaps up to `BALL_MAX_GAP_FRAMES=25` frames using velocity vectors before track reacquisition.
- **Export**: Emits the final smoothed trajectory to `ball_track.parquet`.

---

## 6. Player Enrollment & Identity Re-Identification (ReID)

The identity subsystem associates anonymous track IDs (`track_42`) with real-world enrolled football players (`Lionel Messi`).

```mermaid
flowchart TD
    subgraph ENROLL["1. Player Enrollment"]
        MOB["Mobile Phone Camera<br/>web/enroll.html"] -->|Capture Selfies| E_API["FastAPI /enroll/upload<br/>enroll_api.py"]
        E_API -->|Save Image| S3_IMG["S3: enroll/player_NNN/*.jpg"]
        E_API -->|Insert Record| PG_P["TimescaleDB: players & player_images"]
        E_API -->|Trigger Job| EMB_JOB["run_enrollment_embeddings_job()<br/>jobs.py"]
        EMB_JOB -->|InsightFace ArcFace 512D| PG_F["TimescaleDB: player_faces<br/>(Embedding Gallery)"]
    end

    subgraph MATCH["2. Video Track Identification"]
        TRACKS["players.parquet / stage_9_final.parquet"] --> EXT["Face Extraction & Quality Gate<br/>src/face_extraction/extract.py"]
        EXT -->|InsightFace / AdaFace| T_EMB["track_face_embeddings_{match}.parquet"]
        PG_F -->|export_player_faces_db.py| G_PARQ["players_db.parquet"]
        T_EMB & G_PARQ --> MATCHER["Cosine Matching & Conflict Resolution<br/>match_tracks_to_players.py"]
        MATCHER --> NEG["Negative Graph Conflict Resolver<br/>(No co-present duplicates)"]
        NEG --> ID_PARQ["identity_{match}.parquet"]
        ID_PARQ --> MERGE["merge_players_identity.py"]
        MERGE --> OUT_ID["merged_identity_{match}.parquet"]
    end
```

### 1. Mobile Enrollment Flow (`web/enroll.html`, `src/enroll_api.py`)
- Players scan a match QR code leading to `http://<HOST>:8000/enroll/web`.
- Input fields: Full Name, Phone Number, Team Name, and live selfie capture.
- Images are posted to `/enroll/upload`, saved to local disk and AWS S3, and registered in `player_images`.
- `InsightFaceEmbedder` verifies image sharpness via Laplacian blur variance ($>40.0$), extracts 512D ArcFace embeddings, and records them in the `player_faces` gallery table.

### 2. Video Track Face Extraction (`src/face_extraction/extract.py`)
- For each track, candidate frames are sampled uniformly across its temporal lifespan.
- **Head Localization**: When keypoints are present, head bounding boxes are isolated from COCO keypoints 0–4 (nose, eyes, ears).
- **Quality Gating**:
  - Minimum detection confidence $\ge 0.55$.
  - Minimum face size $\ge 30\text{ px}$.
  - Blur score $\ge 50.0$.
  - Head pose orientation bounds: $|\text{yaw}| \le 35^\circ$, $|\text{pitch}| \le 30^\circ$.
  - Area ratio limit: $\text{Face Area} / \text{Crop Area} \le 0.65$.
- **Normalization**: Faces are normalized to $112\times112$ using 5-point landmark affine transformation (`norm_crop`).
- **Feature Extraction**: Aligned faces are processed through InsightFace or AdaFace (`IR-101` backbone), yielding unit-normalized 512D vectors stored in `track_face_embeddings_<match_id>.parquet`.

### 3. Pairwise Cosine Matching & Negative Graph Resolution (`match_tracks_to_players.py`)
- Computes pairwise cosine similarity between track face embeddings and all enrolled gallery embeddings:
  $$\text{sim}(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|_2 \|\mathbf{v}\|_2}$$
- Threshold gate: matches must exceed `IDENTITY_SIM_THRESH=0.6`.
- **Negative Graph Conflict Resolution**: Two tracks overlapping in the same frame cannot belong to the same human player. A greedy bipartite conflict resolver assigns players to tracks by highest score while enforcing mutual-exclusion constraints across all co-present tracks.
- Output: `identity_<match_id>.parquet` mapping `track_id` $\to$ `player_id`.

---

## 7. Database Architecture & Schema Specification

All analytical data is stored in **TimescaleDB** (PostgreSQL 16 with TimescaleDB time-series extensions). Time is modeled using integer milliseconds (`t_ms`) relative to the match kickoff.

```mermaid
erDiagram
    matches ||--o{ player_positions : "has many"
    matches ||--o{ ball_positions : "has many"
    matches ||--o{ track_identity : "has many"
    players ||--o{ player_images : "has many"
    players ||--o{ player_faces : "has many"
    players ||--o{ track_identity : "identified as"
    players ||--o{ player_positions : "linked to"

    matches {
        text match_id PK
        text video_path
        double_precision fps
        timestamptz created_at
    }

    players {
        bigint player_id PK
        text name
        text jersey
        text phone UK
        text team
        timestamptz created_at
    }

    player_images {
        bigserial id PK
        bigint player_id FK
        text image_path
        text s3_uri
        timestamptz created_at
    }

    player_faces {
        bigserial face_id PK
        bigint player_id FK
        double_precision_array embedding "512D ArcFace"
        double_precision det_score
        double_precision blur_score
        text source
        text image_path
        timestamptz created_at
    }

    track_identity {
        text match_id PK, FK
        bigint track_id PK
        bigint player_id FK
        text id_method
        double_precision score
    }

    ball_positions {
        text match_id FK
        bigint t_ms "Timescale Dimension"
        bigint frame_id
        double_precision x
        double_precision y
        double_precision conf
        text status
    }

    player_positions {
        text match_id FK
        bigint t_ms "Timescale Dimension"
        bigint frame_id
        bigint player_id FK
        bigint track_id
        double_precision x
        double_precision y
        double_precision w
        double_precision h
        double_precision conf
    }
```

### Table Definitions

#### Relational Tables
1. `matches`: Core match metadata, frame rates, and video source paths.
2. `players`: Registered player registry (name, jersey number, phone, team).
3. `player_images`: S3 references and disk paths of uploaded enrollment selfies.
4. `player_faces`: 512D ArcFace facial embeddings with detection and blur quality metrics.
5. `track_identity`: Automated mapping of `track_id` to `player_id` with match confidence scores.
6. `track_identity_manual`: Manual human overrides from scout or analyst corrections.
7. `track_identity_final`: SQL view combining automated and manual identity assignments (manual overrides take precedence).

#### TimescaleDB Hypertables (Spatio-Temporal Time-Series)
1. `ball_positions`: Per-frame and interpolated ball centroids $(x, y)$ partitioned on `t_ms`.
   - Index: `ball_positions_match_t_idx` on `(match_id, t_ms)`.
2. `player_positions`: Downsampled bounding-box trajectories $(x, y, w, h)$ partitioned on `t_ms`.
   - Indices:
     - `player_positions_match_player_t_idx` on `(match_id, player_id, t_ms)`.
     - `player_positions_match_track_t_idx` on `(match_id, track_id, t_ms)`.

### Database Ingestion Engine (`src/db_ingest.py`)
- **Downsampling**: Broadcast footage at 25–50 FPS is downsampled to `TARGET_FPS=10.0` ($\Delta t = 100\text{ ms}$ step) via `DOWNSAMPLE_EVERY_N_FRAMES = round(FPS / TARGET_FPS)` to optimize storage without losing tactical fidelity.
- **Bulk Chunked Ingestion**: Inserts tracking points in chunked batches of 5,000 rows (`BALL_INSERT_CHUNKSIZE`, `PLAYER_INSERT_CHUNKSIZE`), preventing memory bloat and database connection timeouts.
- **Idempotency**: Clears previous rows for the specific `match_id` before inserting new tracking data to avoid duplicate entries during re-runs.

---

## 8. Data Artifacts & Storage Contracts

### Columnar Schema Specifications (Parquet Files)

| File Name | Producer Stage | Key Schema Columns & Types | Description |
|---|---|---|---|
| `stage_1_detections.parquet` | Stage 1 Detect | `frame_id (i64)`, `det_idx (i64)`, `x1, y1, x2, y2 (f32)`, `conf (f32)` | Raw bounding boxes from full-res YOLO |
| `stage_2_nms_detections.parquet` | Stage 2 NMS | Above + `nms_kept (bool)` | Second-pass Torchvision NMS audit trail |
| `stage_2b_embeddings.parquet` | Stage 2b Embed | `frame_id (i64)`, `det_idx (i64)`, `embedding (list<f16>[512/3072])`, `part_visibility (list<f16>)`, `embed_valid (bool)` | Precomputed part-based body ReID vectors |
| `stage_3_tracks_forward.parquet` | Stage 3 Fwd | `frame_id (i64)`, `track_id (i64)`, `x1, y1, x2, y2 (f32)`, `conf (f32)`, `src_det_idx (i64)` | Forward BoostTrack++ trajectories |
| `stage_4_tracks_backward.parquet` | Stage 4 Bwd | Same as Stage 3 (track IDs in `10001+` or chunk range) | Backward BoostTrack++ trajectories |
| `stage_5_tracks_merged.parquet` | Stage 5 Merge | Above + `box_source (str: "original")` | Hungarian-merged canonical track space |
| `stage_5c_tracks_split.parquet` | Stage 5c Split | Same as Stage 5 (later segments given `300001+` IDs) | Tracklets split at appearance seams |
| `stage_6_tracks_stitched.parquet` | Stage 6 AFLink | Same as Stage 5 (stitched tracklet relabeling) | Spatio-temporally stitched trajectories |
| `stage_7_tracks_backfilled.parquet`| Stage 7 Backfill| Above + `is_synthetic (bool)`, `box_source ("interp"/"kalman")` | Gap-filled trajectories |
| `stage_8_tracks_smoothed.parquet` | Stage 8 Smooth | Same schema as Stage 7 (smoothed coordinates) | GSI Gaussian smoothed trajectories |
| `stage_9_final.parquet` | Stage 9 Emit | Above + `track_confidence (f32)` | Production player tracking artifact |
| `ball_detections.jsonl` | Ball Detection | `frame_id (int)`, `x1, y1, x2, y2 (float)`, `conf (float)` | Raw single-ball YOLO detections |
| `ball_track.parquet` | Ball Tracking | `frame_id (i64)`, `x, y (f64)`, `conf (f64)`, `status (str)` | Smoothed, interpolated ball path |
| `track_face_embeddings_{id}.parquet`| Face Extraction| `track_id (i64)`, `frame_id (i64)`, `embedding (list<f32>[512])`, `det_score (f32)`, `blur (f32)` | Extracted normalized face vectors |
| `identity_{match_id}.parquet` | Match Tracks | `track_id (i64)`, `player_id (i64)`, `score (f64)`, `id_method (str)` | Automated track-to-player mapping |

### S3 Cloud Hierarchy

```
s3://<S3_BUCKET>/<S3_PREFIX>/
├── videos/
│   └── <match_id>/
│       └── input.mp4                      # Raw broadcast match video
├── outputs/
│   └── <match_id>/
│       ├── stage_9_final.parquet          # Production player tracks
│       ├── ball_track.parquet             # Production ball track
│       ├── identity_<match_id>.parquet    # Identity mapping
│       ├── players.parquet                # Baseline player tracks
│       └── frames.parquet                 # Video frame index
├── logs/
│   └── <match_id>/
│       └── pipeline.log                   # Full stdout/stderr execution log
└── enroll/
    └── player_<player_id:06d>/
        ├── photo_1.jpg                    # High-res player enrollment photos
        └── photo_2.jpg
```

---

## 9. Configuration Registry (`src/config.py`)

All system parameters are defined centrally in `src/config.py` and can be overridden via environment variables:

| Environment Variable | Default Value | Category | Architectural Purpose |
|---|---|---|---|
| `MATCH_ID` | `match_004` | Orchestration | Unique match identifier for all pipelines and databases |
| `VIDEO_PATH` | `/tmp/.../input.mp4` | IO / Path | Local path to active input video file |
| `PLAYER_MODEL_PATH` | `models/yolo26l.pt` | Detection | YOLO weights for player detection |
| `BALL_MODEL_PATH` | `models/ball_best.pt` | Detection | Custom YOLO weights for football detection |
| `IMG_SIZE` | `1920` | Detection | YOLO input resolution (matches 1080p native height) |
| `VRAM_CAP_GB` | `40.0` | Compute | GPU VRAM ceiling for dynamic batch size estimation |
| `VRAM_SAFETY_MARGIN_GB`| `8.0` | Compute | Buffer reserved for PyTorch context before batch sizing |
| `NMS_IOU_THRESH` | `0.5` | Detection NMS | Stage 2 second-pass NMS IoU threshold |
| `NMS_CONF_THRESH` | `0.35` | Detection NMS | Stage 2 confidence threshold |
| `TRACKER_MAX_AGE` | `20` | BoostTrack++ | Maximum coasting frames before an unobserved track is terminated |
| `TRACKER_MIN_HITS` | `3` | BoostTrack++ | Consecutive hits required to confirm a track |
| `TRACKER_IOU_THRESH` | `0.3` | BoostTrack++ | IoU gating threshold for tracker association |
| `TRACKER_ORU_ENABLED` | `True` | BoostTrack++ | Enables Observation-Centric Re-Update on track re-acquisition |
| `ORB_GMC_ENABLED` | `True` | Camera Motion | Enables ORB camera motion compensation |
| `ORB_GMC_DOWNSCALE` | `4.0` | Camera Motion | Frame downscale factor for fast affine warp computation |
| `TRACKER_N_CHUNKS` | `1` | Concurrency | Number of parallel chunks to split video into ($>1$ enables chunking) |
| `MERGE_IOU_THRESH` | `0.25` | Merge (S5) | Minimum IoU overlap for forward/backward track merging |
| `STAGE5_DEDUP_ENABLED` | `True` | Merge (S5) | Enforces 1-to-1 mapping between detections and output tracks |
| `STAGE5_SPLIT_ENABLED` | `False` | Purity Split | Enables Stage 5c deepest-seam appearance splitting |
| `STAGE5_SPLIT_THRESHOLD`| `0.80` | Purity Split | Appearance seam cosine threshold for tracklet splitting |
| `AFLINK_ENABLED` | `True` | Stitching (S6) | Enables Stage 6 AFLink tracklet stitching |
| `AFLINK_MAX_GAP_FRAMES` | `60` | Stitching (S6) | Maximum frame gap window for tracklet association |
| `AFLINK_MAX_DIST_PX` | `100.0` | Stitching (S6) | Maximum centroid pixel distance for geometric linkage |
| `REID_APP_CONSUMER_ENABLED`| `True` | ReID / S6 | Enables appearance floor veto during AFLink stitching |
| `REID_APP_SIM_FLOOR` | `0.9098` | ReID / S6 | Youden-J derived Swin-6 visibility-weighted cosine similarity floor |
| `STAGE6_MULTICUT_ENABLED`| `True` | Multicut (S6) | Enables WS-merge GAEC constrained multicut graph partitioning |
| `MULTICUT_FLOOR` | `0.95` | Multicut (S6) | Attractive-edge appearance cosine floor for multicut merging |
| `BACKFILL_INTERP_ENABLED`| `True` | Backfill (S7) | Enables linear bounding-box interpolation |
| `BACKFILL_KALMAN_ENABLED`| `True` | Backfill (S7) | Enables bidirectional Kalman extrapolation |
| `SMOOTHING_METHOD` | `gsi` | Smoothing (S8) | Trajectory smoother algorithm (`gsi` = Gaussian Smoothing) |
| `GSI_TAU` | `10` | Smoothing (S8) | Gaussian half-width parameter ($\text{window} = 2\tau + 1 = 21\text{ frames}$) |
| `TARGET_FPS` | `10.0` | Ingestion | Frame rate downsample target for TimescaleDB storage |
| `BALL_MIN_AREA` | `5` | Ball Filter | Minimum bounding-box pixel area for football candidates |
| `BALL_MAX_AREA` | `800` | Ball Filter | Maximum bounding-box pixel area for football candidates |
| `BALL_MAX_JUMP_PX` | `220` | Ball Filter | Maximum pixel displacement per frame (physics jump filter) |
| `DB_DSN` / `DB_URL` | PostgreSQL URI | Database | TimescaleDB SQLAlchemy connection string |
| `REDIS_URL` | Redis URI | Broker | Connection string for Redis job queue |
| `S3_BUCKET` / `S3_PREFIX`| AWS S3 URI | Storage | Target bucket and key prefix for cloud storage |

---

## 10. Operations & Execution Guide

### 1. Launching Core Services on VPS (Docker Compose)
```bash
# Navigate to repository root on VPS
cd /opt/football_vision

# Spin up TimescaleDB, Redis, FastAPI, Adminer, and Metabase
docker compose up -d

# Verify all container services are healthy
docker compose ps
# Expected: football_api (8000), football_redis (6379), football_timescaledb (5432),
#           football_adminer (8080), football_metabase (3000)
```

### 2. Launching GPU Worker on RunPod
```bash
# SSH into RunPod instance
cd /workspace/football_vision
source .venv/bin/activate

# Export RunPod environment variables
set -a && source .env.runpod && set +a
export PYTHONPATH="$(pwd)"

# Start RQ worker listening on the 'football' task queue
rq worker football --url "$REDIS_URL"
```

### 3. Queueing Match Jobs
- **Via Web Dashboard**: Navigate to `http://<VPS_HOST>:8000/dashboard`, input `match_id`, select optional flags (e.g., `Include face pipeline`), and submit.
- **Via Python API**:
  ```python
  from redis import Redis
  from rq import Queue
  from src.jobs import run_pipeline_job

  redis_conn = Redis.from_url("redis://<VPS_IP>:6379/0")
  job_queue = Queue("football", connection=redis_conn)
  job = job_queue.enqueue(run_pipeline_job, "match_004", do_face=True)
  print(f"Enqueued Job ID: {job.id}")
  ```

### 4. Running Standalone 9-Stage Tracker CLI (Direct GPU Execution)
```bash
python -m src.exp_det_track.run \
    --exp-id exp_match004 \
    --video data/raw/match_004/input.mp4 \
    --model models/yolo26l.pt
```

### 5. Running the Self-Contained Local Pipeline (CPU / Single GPU)
To validate the end-to-end pipeline locally on `test_video.mp4` without Redis, Docker, or TimescaleDB:
```bash
python run_local_pipeline.py
# Outputs saved to ./output/test_run/ (including tracking_overlay.mp4)
```

### 6. Rendering Visual Overlays & Broadcast Demonstrations
```bash
# Broadcast HUD overlay with track boxes and trajectory tails
python -m src.exp_det_track.render_overlay \
    --exp-id exp_match004 \
    --video data/raw/match_004/input.mp4 \
    --out output/overlay_match004.mp4

# Render identified player names on top of tracks
python src/render_identity_demo.py
```

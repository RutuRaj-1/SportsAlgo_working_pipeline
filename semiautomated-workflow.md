# SportsAlgo — Complete Semi-Automated Football Video Analysis Workflow

**Branch:** `semiautomated-workflow`  
**Core Product Principle:** *AI proposes. Evidence supports. Humans verify. The system records.*  

---

## 1. Title and Document Purpose

This document is the primary technical reference and operational manual for the **SportsAlgo Semi-Automated Football Video Analysis System** as implemented on the `semiautomated-workflow` branch.

## 2. Executive Overview

SportsAlgo transforms raw local football match footage into tracklets, appearance embeddings, ranked roster-player candidate proposals, audited human identity decisions, and verified player/team visibility analytics without requiring PostgreSQL, SQLite, Redis, or cloud object storage for its modern operator workflow.

```
Operator Setup ──▶ Input Intelligence ──▶ 9-Stage CV Pipeline ──▶ Identity Proposals ──▶ Human Review ──▶ Player Analytics
 (Match/Video/       (Video Probe,          (YOLO + NMS + Swin6      (Crops + Body-Only     (Confirm/Reject/   (Unique-Frame
  Refs/Roster)        Ref QA & Readiness)    + Deep-EIoU + GSI)       Cosine Similarity)      Assign/Audit)      Set Union)
```

Key architectural guarantees:

- **Zero Active Database Dependency:** Modern `/api/*` workflows persist state exclusively through `LocalStorageService` (`src/storage/local_store.py`) using atomic JSON manifests, append-only JSONL logs, Parquet checkpoints, NPZ feature archives, and JPEG previews under `SPORTSALGO_DATA_ROOT` (`data/sportsalgo_local/`).
- **Pre-Flight Quality Gating:** `POST /api/matches/{match_id}/process` blocks execution unless a non-stale Input Analysis snapshot (`src/preprocessing/`) verifies that the match video is readable and decodable.
- **Bounded 8 GB GPU Discipline:** `PipelineRunner` (`max_workers=1`) executes one GPU job at a time inside an isolated child process with explicit checkpoint provenance and hardware-aware batching (`local_8gb_cuda` for 8 GB GPUs such as NVIDIA RTX 4060 Laptop GPU).
- **No Unverified Auto-Identification:** Tracklets carry anonymous numeric IDs from CV tracking. `MatchCalibrator` remains in `NOT_CALIBRATED` state and global reconciliation remains in `SHADOW_MODE`; roster identities are never confirmed automatically without explicit human review.
- **No Metric Fabrication:** Progress percentages are not guessed mid-run (`progress_pct=null` until completion), pitch-time metrics distinguish `Observed Player Duration` from `First-to-Last Span`, and unsupported metrics (`IDF1`, `HOTA`, `IDSW`, distance, speed, substitutions) are explicitly flagged in both backend JSON and frontend UI.

---

## 3. What SportsAlgo Does (End-to-End Scope)

SportsAlgo supports two complementary modes around one shared modular tracking core:

1. **Interactive Web Application (`/api` + React SPA):**
   - Create and organize matches with independent context descriptors (`competition_format`, `player_identification_conditions`, `jersey_number_visibility`).
   - Upload reference photography across 8 structured kit, team, bib, and player categories.
   - Manage match-scoped Team A / Team B rosters with automatic same-team duplicate jersey number conflict warnings.
   - Stream chunked video uploads (`MP4`, `MOV`, `AVI`, `MKV`, `WEBM`) directly to disk without buffering whole videos in RAM.
   - Run Input Intelligence (`InputAnalyzer`) to decode-verify sampled video frames, inspect reference integrity and duplicates via SHA-256, validate operator notes, and assign a deterministic `ReadinessState`.
   - Configure and run `deep_eiou_swin6` (default) or `yolo_boosttrack` on the local GPU in an isolated per-job output workspace.
   - Extract representative `early`/`middle`/`late` JPEG tracklet crops, index suitable body-shot player references with Swin6, rank top-k identity candidates, record immutable human review decisions, and compute deduplicated player/team coverage analytics.
2. **Research & CLI Tooling (`src/exp_det_track/`):**
   - Run standalone stage-by-stage experiments via `python -m src.exp_det_track.run` (`--stages`, `--force`, `--enable-optflow`) and inspect rendered bounding-box diagnostic MP4 overlays via standalone CLI `python -m src.exp_det_track.render_overlay`.

---

## 4. System Architecture

The system follows a clean four-tier local architecture with strict separation between HTTP request handling, synchronous/asynchronous storage & preprocessing, bounded GPU subprocess execution, and post-tracking identity/analytics computation.

```mermaid
flowchart TD
    UI["React 19 SPA (frontend/ - Vite :5173 or :4173)"] -->|"/api/* proxy"| API["FastAPI Server (src/server.py + src/api_router.py :8000 --workers 1)"]
    API -->|"Versioned JSON & Binary I/O"| Store["LocalStorageService (src/storage/local_store.py)"]
    API -->|"Pre-flight Snapshot"| Pre["Input Intelligence (src/preprocessing/input_runner.py)"]
    API -->|"Validated Dispatch (max_workers=1)"| Runner["PipelineRunner (src/pipeline/cv_runner.py)"]
    API -->|"Identity & Analytics"| Identity["Identity & Analytics Layer (src/identity/)"]

    Pre -->|"cv2 + Laplacian/RGB QA"| Store
    Runner -->|"Isolated Child Process (worker_entry.py)"| CV["9-Stage CV Engine (src/exp_det_track/run.py)"]
    CV -->|"Stage 1-9 Parquet + Stage 2b Swin6 Embeddings"| Store
    CV -->|"Post-Run Evaluation"| Eval["Parquet Evaluator (src/pipeline/evaluator.py)"]
    Identity -->|"Reads stage_9_final.parquet & stage_2b_embeddings.parquet"| Store
    Identity -->|"Writes Crops, Candidate Proposals, Reviews & Analytics"| Store
```

### Runtime Technology Stack

| Layer | Technologies | Notes |
|---|---|---|
| **Frontend** | React `19.3.1`, TypeScript `~7.0.2`, Vite `8.3.6`, Tailwind CSS `4.3.5`, React Router `7.18.7`, TanStack Query `5.108.4`, Zustand `5.1.0`, `oxlint` `1.90.0` | Dark-slate studio UI; polls job/system endpoints cleanly |
| **Backend API** | Python `3.11.9`, FastAPI, Uvicorn (`--workers 1`), Pydantic v2 | Single-process thread lock (`RLock`) compatibility |
| **CV & ML Runtime** | PyTorch (CUDA), Ultralytics YOLO (`yolo26m.pt`, `yolo11m.pt`, `yolov8m.pt`, `yolov8n.pt`), `timm` / `prtreid` (Swin-B BPBReID & HRNet-W32), `scipy`, `opencv-python`, `pandas`, `pyarrow` | Hardware-tested on NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB` VRAM) |
| **Storage Format** | Local filesystem directories, atomic JSON (`os.fsync` + `os.replace`), JSONL audit/event logs, Apache Parquet, NumPy `.npz`, JPEG previews | Confinement via `safe_resolve()` and `RLock` |

---

## 5. Frontend Architecture

The frontend lives in `frontend/` and uses React Router (`frontend/src/App.tsx`), Zustand match state (`useMatchStore`), TanStack Query caching, and an HTTP API client (`frontend/src/services/api.ts`) communicating with `/api/*` via the Vite dev/preview proxy (`frontend/vite.config.ts`).

### Navigation & Route Structure

Global Navigation and Match-Scoped Navigation live in `frontend/src/components/layout/Sidebar.tsx`. Shortcut routes (`/reference-library`, `/input-analysis`, `/processing`, `/analysis`, `/roster`, `/review`) bind to the currently active match in Zustand when visited without `:matchId`.

| Route | Page Component | Primary Operator Responsibility |
|---|---|---|
| `/` | `DashboardPage` | Overview telemetry: active matches count, system GPU/dependency health, recent matches, and recent processing activity |
| `/matches` | `MatchesListPage` | Filterable match catalog by search text, `competition_format`, `player_identification_conditions`, and status |
| `/matches/new` | `MatchCreatePage` | Guided 3-step match creation separating Match Identity, Competition Format, and Identification Conditions (`jersey_number_visibility`, roster/reference toggles) |
| `/matches/:matchId` | `MatchDetailPage` | Match hub showing readiness state, active video metadata, reference counts, job history, roster status, and safe match deletion |
| `/matches/:matchId/reference-library` | `ReferenceLibraryPage` | Drag-and-drop image upload (`JPG`/`PNG`/`WEBP`, `<=20 MB`), category/team filtering, player/jersey tagging, and preview inspection |
| `/matches/:matchId/input-analysis` | `InputAnalysisPage` | Trigger Input Intelligence (`sync=true/false`), edit optional operator notes, inspect readiness badge, sampled video frames, contact sheet, reference QA, and staleness warnings |
| `/matches/:matchId/processing` | `VideoProcessingPage` | Stream video upload (`<=4096 MB`), verify readiness gate, choose pipeline & verified checkpoints, edit Level 2 parameters, browse Level 3 read-only parameters, launch GPU run, and watch live job events & metrics |
| `/matches/:matchId/roster` | `RosterPage` | Manage Team A / Team B metadata, add/edit/archive roster players, link player photographs, and view duplicate jersey number conflict banners |
| `/matches/:matchId/review` | `HumanReviewPage` | Generate crops & candidates, inspect `early`/`middle`/`late` tracklet crops vs suitable references, confirm/reject/assign/defer/mark unknown, inspect overlap warnings, and view audit log |
| `/matches/:matchId/analysis` | `AnalysisWorkspacePage` | View Stage 1–9 tracking diagnostics alongside verified `Observed Player Duration`, `First-to-Last Span`, team frame coverage, visibility timeline, and unsupported-metric disclosures |
| `/pipelines` | `PipelinesRegistryPage` | Inspect dynamic readiness of `deep_eiou_swin6`, `yolo_boosttrack`, and unready `face_arcface_pipeline`, plus local detector/Swin6 weights and VRAM telemetry |

---

## 6. Backend Architecture

### Application Entry (`src/server.py`) & API Router (`src/api_router.py`)

`src/server.py` initializes the FastAPI application, enables CORS, attaches `modern_api_router` at `/api`, optionally mounts legacy `/enroll` only if `boto3` is available (failing soft when absent), serves optional static `frontend/dist` at `/app` *(see Section 22 for Vite root-path caveat)*, and invokes `get_pipeline_runner().recover_queued_jobs(get_local_store())` on startup.

Core backend modules outside `api_router.py`:

| Package | Modules | Responsibility |
|---|---|---|
| `src/storage/` | `__init__.py`, `schemas.py`, `local_store.py` | Atomic JSON/JSONL persistence, match/job/review/video/reference lifecycles, `.trash/` archival, security checks |
| `src/preprocessing/` | `input_schemas.py`, `asset_integrity.py`, `video_inspector.py`, `reference_inspector.py`, `knowledge_validator.py`, `readiness_assessor.py`, `input_analyzer.py`, `input_runner.py` | Video probing & frame sampling, image integrity & sharpness QA, metadata consistency rules, `ReadinessState` snapshots |
| `src/pipeline/` | `model_registry.py`, `profile_resolver.py`, `job_config.py`, `cv_runner.py`, `worker_entry.py`, `evaluator.py` | Checkpoint enumeration & SHA-256 verification, condition-to-config translation, bounded GPU job execution (`max_workers=1`), Parquet evaluation |
| `src/identity/` | `roster_manager.py`, `tracklet_layer.py`, `tracklet_crops.py`, `reference_index.py`, `candidate_ranker.py`, `human_review.py`, `player_analytics.py`, `workflow.py` | Team/player rosters, tracklet embeddings, crop extraction, Swin6 reference indexing, candidate ranking, review audit trail, set-union analytics |
| `src/exp_det_track/` | `run.py`, `stage_1`..`stage_9`, `tracker/`, `postprocess/`, `contracts/` | Core computer vision tracking, Deep-EIoU, BoostTrack++, Swin6 Re-ID, AFLink, multicut, backfill, GSI smoothing, and research modules |

---

## 7. Local Filesystem Architecture

All operational state resides under `SPORTSALGO_DATA_ROOT` (defaults to `<REPO_ROOT>/data/sportsalgo_local/`). Every JSON write uses temporary file creation (`tempfile.mkstemp`), UTF-8 validation/serialization, `os.fsync()`, and atomic `os.replace()`. Deletions archive directories cleanly into `.trash/` rather than immediately wiping history.

```text
data/sportsalgo_local/
├── store_manifest.json                     # Root store format ID, schema version, timestamps
├── .trash/                                 # Recoverable archived matches or deleted assets
├── migration_reports/                      # Optional archival / legacy migration diagnostic logs
└── matches/
    └── <match_id>/                         # e.g. match_a2cb3684
        ├── match.json                      # MatchManifest (teams, formats, conditions, counts)
        ├── input/
        │   ├── video/
        │   │   ├── original_video.mp4      # Active uploaded match video (chunk-streamed, SHA-256)
        │   │   ├── upload_<ts>_<hex>.mp4   # Non-overwriting subsequent uploads if replaced
        │   │   └── video_metadata.json     # VideoMetadata (fps, dimensions, frame_count, sha256, history)
        │   └── supplementary/              # Reserved supplementary inputs
        ├── references/
        │   ├── reference_manifest.json     # ReferenceManifest indexing all reference assets
        │   ├── team_a/                     # Team group images assigned to Team A
        │   ├── team_b/                     # Team group images assigned to Team B
        │   ├── kits/                       # Jersey front/back, shorts, training bibs
        │   ├── players/                    # Individual player photos & face close-ups
        │   └── other/                      # Unclassified reference uploads
        ├── knowledge/
        │   ├── operator_knowledge.json     # Operator notes and optional match knowledge entries
        │   └── roster.json                 # TeamRecord + PlayerRecord + JerseyConflict manifest
        ├── preprocessing/
        │   ├── latest_summary.json         # Pointer to latest Input Analysis ID
        │   └── runs/
        │       └── <analysis_id>/          # Versioned snapshot (e.g. prep_xxxxxxxx)
        │           ├── input_analysis.json # InputAnalysisManifest (ReadinessAssessment, staleness)
        │           ├── context_analysis.json
        │           ├── reference_analysis.json
        │           ├── video_analysis.json
        │           ├── consistency_report.json
        │           ├── contact_sheet.jpg   # 320px-cell grid of sampled match frames
        │           ├── sampled_frames/     # Individual JPEG sampled frame previews
        │           └── reference_previews/ # Standardized reference thumbnail previews
        ├── jobs/
        │   └── <job_id>/                   # e.g. job_8848270c
        │       ├── job.json                # JobManifest (status, timestamps, config, artifacts, error)
        │       └── events.jsonl            # Append-only real-time stage & queue event log
        ├── outputs/
        │   └── <job_id>/                   # Strictly isolated CV execution & identity workspace
        │       ├── effective_config.json   # EffectiveJobConfig + ConfigEntry provenance list
        │       ├── job_stdout.log          # Captured subprocess stdout/stderr
        │       ├── tracking_metrics.json   # Post-run Parquet metrics (detection, reid, tracking summary)
        │       ├── pipeline_manifest.json  # Verified SHA-256 hashes & byte sizes of emitted artifacts
        │       ├── stage_1_detections.parquet
        │       ├── stage_2_nms_detections.parquet
        │       ├── stage_2b_embeddings.parquet
        │       ├── stage_3_tracks_forward.parquet
        │       ├── stage_4_tracks_backward.parquet
        │       ├── stage_5_tracks_merged.parquet
        │       ├── stage_6_tracks_stitched.parquet
        │       ├── stage_7_tracks_backfilled.parquet
        │       ├── stage_8_tracks_smoothed.parquet
        │       ├── stage_9_final.parquet
        │       └── identity/
        │           ├── identity_manifest.json          # Checksums, staleness baseline, safety report
        │           ├── tracklets_index.json            # Per-tracklet spans, heights, gaps, embedding QA
        │           ├── tracklet_embeddings.npz         # Aggregated Swin6 appearance & part-vis vectors
        │           ├── crops/                          # Extracted track_<id>_early/middle/late.jpg
        │           ├── reference_index/
        │           │   ├── manifest.json               # Suitable vs excluded ref audit & model provenance
        │           │   └── reference_embeddings.npz    # Extracted body-only player ref Swin6 features
        │           ├── player_candidates/
        │           │   ├── candidates_summary.json     # Uncalibrated top-k candidate rankings & ambiguity
        │           │   └── track_<id>.json             # Per-tracklet proposal payload
        │           ├── review_results/
        │           │   └── decisions.json              # Latest decision state per tracklet ID
        │           └── analytics/
        │               └── player_analytics.json       # Deduplicated per-player & team coverage metrics
        └── reviews/
            ├── reviews.json                # Stored HumanReviewRecord snapshots
            └── audit_history.jsonl         # Append-only immutable chronological review audit events
```

---

## 8. Match Creation and Operator Workflow

SportsAlgo intentionally separates **Competition Format** from **Player Identification Conditions** during match creation (`POST /api/matches` / `MatchCreateRequest`) because visual appearance assumptions depend on what players are wearing, not whether the match is formal or casual:

| Field | Allowed / Typical Values | Effect on System |
|---|---|---|
| `name`, `team_a`, `team_b` | Required strings (`name >= 2 chars`) | Defines match labels and valid team target names (`team_a`, `team_b`, `"Both / Match Wide"`) |
| `competition_format` | `"Casual"`, `"Friendly"`, `"Training"`, `"League"`, `"Tournament"` | Descriptive context only; **never** overrides CV `JERSEY_MODE` safety rules |
| `player_identification_conditions` | `"Standard Jerseys"`, `"Training Bibs"`, `"Mixed Equipment"`, `"No Standard Kit"`, `"Unknown"` | Controls recommended references in Input Intelligence **and** resolves `IdentificationProfile` flags (`JERSEY_MODE`, Stage 6 appearance usage) |
| `jersey_number_visibility` | `"Visible"`, `"Partially Visible"`, `"Not Visible"`, or `null` | Context flag recorded in match & pre-processing snapshots *(jersey OCR itself is not yet implemented)* |
| `roster_available`, `has_reference_images` | Boolean flags | Operator expectation metadata surfaced in Input Intelligence |

### Optional Reference Image Library (`8` Categories)

Uploads via `POST /api/matches/{match_id}/reference-images` accept `.jpg`, `.jpeg`, `.png`, `.webp` up to `SPORTSALGO_MAX_IMAGE_MB` (`20 MB` default) and organize into folder buckets (`KIT_AND_TEAM_BUCKETS`):

- **Team/Kit Context (`team` / `kits`):** `"Team group photographs"`, `"Training bib references"`, `"Jersey front photographs"`, `"Jersey back photographs"`, `"Shorts and kit photographs"`
- **Player Identity (`players`):** `"Individual player photographs"`, `"Face close-ups"`
- **Other (`other`):** `"Other match references"`

*(Note: Team group, kit, bib, and face close-up images are preserved for Input Intelligence and human visual reference, but are **excluded** from automated Swin6 full-body candidate matching in `reference_index.py`.)*

---

## 9. Input Intelligence and Pre-Processing Analysis

Before GPU execution, `InputRunner` (`src/preprocessing/`) inspects every match input and produces a versioned, immutable snapshot under `preprocessing/runs/<analysis_id>/`.

### Inspection Modules

1. **Asset Integrity & Checksums (`asset_integrity.py`):** Verifies the active video path exists inside `safe_resolve()` and hashes all reference photos via SHA-256 to group byte-identical duplicates (`DuplicateGroup`) without deleting originals.
2. **Video Inspection (`video_inspector.py`):** Probes OpenCV container codec (`FOURCC`), FPS, frame count, and resolution. Samples `max_sampled_frames` (default `8`, range `1–24`) via `evenly_distributed_endpoints` (`np.linspace`), verifies frame decoding, measures Laplacian variance sharpness and mean brightness, emits `sampled_frames/*.jpg` (`max_preview_width=480`, `jpeg_quality=85`), and builds a 4-column `contact_sheet.jpg` (`320x180` cells).
3. **Reference Image Inspection (`reference_inspector.py`):** Validates magic bytes (`JPEG`, `PNG`, `WEBP`) against file extensions, decodes dimensions/aspect ratios, computes brightness/contrast/Laplacian sharpness flags, and records whole-image average RGB (`image_level_rgb_mean`) with an explicit provenance disclaimer that it is **not** isolated kit color segmentation.
4. **Consistency & Knowledge Validation (`readiness_assessor.py`, `knowledge_validator.py`):** Checks for team name mismatches (`INVALID_TEAM_REFERENCE`), unassigned reference teams, and same-team jersey number collisions in reference tags without auto-correcting operator metadata.

### Deterministic `ReadinessState` Machine

| State | Rule Trigger | `POST /process` Gate Behavior |
|---|---|---|
| `BLOCKED` | Video missing, unreadable, or 0 sampled frames decoded (`RULE_VIDEO_BLOCKED`) | **Hard HTTP 400 block**; CV job cannot start |
| `NEEDS_OPERATOR_REVIEW` | Video valid, but corrupt/missing references or metadata contradictions exist (`RULE_ASSET_OR_METADATA_CONTRADICTION`) | **HTTP 400** unless operator sends `acknowledge_warnings: true` |
| `INSUFFICIENT_INFORMATION` | Video valid; 0 optional refs/notes for condition (`RULE_VIDEO_ONLY_NO_REFERENCES`, `RULE_REFERENCE_CONTEXT_SPARSE`, `RULE_UNKNOWN_CONDITION_VIDEO_ONLY`) | Allowed to run (tracking-only / minimal context warning) |
| `PARTIALLY_READY` | Video valid; partial team/bib/kit coverage (`RULE_PARTIAL_TEAM_REFERENCES`, `RULE_MIXED_EQUIPMENT_PARTIAL`, `RULE_UNKNOWN_CONDITION_PARTIAL`) | Allowed to run cleanly |
| `READY` | Video valid and full condition-specific expectations satisfied (`RULE_COMPLETE_TEAM_REFERENCES`, `RULE_MIXED_EQUIPMENT_COMPLETE`, `RULE_NO_STANDARD_KIT_VIDEO_READY`) | Ready for immediate dispatch |

### Automatic Staleness Detection

`LocalStorageService` marks the latest Input Analysis snapshot `is_stale = true` whenever match inputs change afterward (e.g., new video upload, reference upload/deletion, knowledge or identification-condition change). Stale snapshots cause `POST /api/matches/{match_id}/process` to reject with **HTTP `409 Conflict`** until Input Analysis is re-run.

---

## 10. Processing Configuration (3-Level Parameter Architecture)

SportsAlgo organizes CV settings cleanly across three layers, resolved deterministically per job by `build_effective_job_config()` (`src/pipeline/job_config.py`) into `EffectiveJobConfig` with per-key provenance (`default`, `operator_override`, `identification_profile`, `hardware_profile`). Unknown keys in `PipelineParametersInput` fail fast with Pydantic `extra="forbid"`.

### Level 1 — Operator Context (`MatchManifest` + `IdentificationProfile`)

`resolve_identification_profile()` (`src/pipeline/profile_resolver.py`) translates `player_identification_conditions` (for `deep_eiou_swin6`) into safe Stage 2b / Stage 6 flags:

| Identification Condition | `JERSEY_MODE` | `REID_EMBED_ENABLED` | `REID_APP_CONSUMER_ENABLED` (Veto) | `AFLINK_APP_LEAD_ENABLED` | `STAGE6_MULTICUT_ENABLED` | Rationale |
|---|---|---|---|---|---|---|
| `"Standard Jerseys"` | `True` | Recommended (diagnostic) | `False` | `False` | `False` | Teammates share identical kits; appearance cannot merge players across teammates |
| `"Training Bibs"` | `False` | Recommended | `True` (when Swin6 verified) | `False` | `False` | Enables mismatch veto only; avoids aggressive merging |
| `"Mixed Equipment"` | `True` | Recommended | `False` | `False` | `False` | Conservative motion-only fallback across mixed kits/bibs |
| `"No Standard Kit"` | `False` | Recommended | `True` (when Swin6 verified) | `True` (when Swin6 verified) | `True` (when Swin6 verified) | Varied casual clothing allows full Swin6 V1 veto + G1 lead + GAEC multicut |
| `"Unknown"` | `True` | `False` | `False` | `False` | `False` | Safe geometric-only fallback |

*(Selecting `pipeline_id="yolo_boosttrack"` forces `tracker_backend="boosttrack"` with `JERSEY_MODE=True` and disables Swin6 appearance extraction & association.)*

### Level 2 — Per-Job UI / API Overrides (`ProcessMatchRequest.parameters`)

These parameters are validated by `PipelineParametersInput` (`src/pipeline/job_config.py`), editable in `VideoProcessingPage.tsx` (`parameterRegistry.ts`), and injected directly into the isolated job subprocess environment:

| API Key (`ProcessMatchRequest`) | Subprocess Env Var | Stage | Verified UI Range / Default | Effective API Constraint |
|---|---|---|---|---|
| `detector_model_path` | `PLAYER_MODEL_PATH` | Stage 1 | Verified local `.pt` (`yolo26m.pt` preferred) | Must resolve inside `<REPO_ROOT>` and exist non-empty |
| `reid_backend` | `REID_BACKEND` | Stage 2b | `bpbreid_swin6_candidate`, etc. | Validated against `REID_BACKEND_WEIGHT` on disk |
| `conf_threshold` / `player_conf` | `NMS_CONF_THRESH` / `PLAYER_CONF` | Stage 1 & 2 | Default `0.35`, step `0.05` | `[0.05, 0.95]` |
| `nms_iou` | `NMS_IOU_THRESH` | Stage 2 | Default `0.50`, `[0.1, 0.9]` | `[0.10, 0.95]` |
| `img_size` | `IMG_SIZE` | Stage 1 | Default `1920` (`640`/`1280`/`1920`) | `[320, 2560]`, multiple of `32` |
| `tracker_iou` | `TRACKER_IOU_THRESH` | Stages 3–4 | Default `0.30`, `(0.05, 0.80]` | `[0.05, 0.95]` |
| `max_age` | `TRACKER_MAX_AGE` | Stages 3–4 | Default `20`, `[1, 120]` | `[1, 240]` frames |
| `min_hits` | `TRACKER_MIN_HITS` | Stages 3–4 | Default `3` | `[1, 20]` frames |
| `deep_eiou_track_thresh` | `DEEP_EIOU_TRACK_THRESH` | Stages 3–4 | Default `0.60` | `[0.10, 0.95]` |
| `deep_eiou_low_thresh` | `DEEP_EIOU_LOW_THRESH` | Stages 3–4 | Default `0.10` | `[0.05, 0.90]` |
| `deep_eiou_tentative_max_misses` | `DEEP_EIOU_TENTATIVE_MAX_MISSES` | Stages 3–4 | Default `0` | `[0, 5]` |
| `min_crop_height` | `REID_MIN_BBOX_H` | Stage 2b | Default `96` px | `[32, 256]` px |
| `detect_batch_size` / `reid_batch_size` | `DETECT_BATCH_SIZE` / `REID_BATCH_SIZE` | Stage 1 / 2b | `4` / `16` on `8 GB` hardware profile | `[1, 32]` / `[1, 128]` |
| `stage5_dedup_enabled` | `STAGE5_DEDUP_ENABLED` | Stage 5 | Default `true` | `boolean` |
| `aflink_enabled` / `aflink_gap` | `AFLINK_ENABLED` / `AFLINK_MAX_GAP_FRAMES` | Stage 6 | `true` / `60` frames `[5, 240]` | `bool` / `[5, 240]` |
| `aflink_max_dist_px` / `aflink_score_thresh` | `AFLINK_MAX_DIST_PX` / `AFLINK_SCORE_THRESH` | Stage 6 | `100` px / `0.50` | `[20, 1000]` / `[0.05, 0.95]` |
| `backfill_max_gap_frames` | `BACKFILL_MAX_GAP_FRAMES` | Stage 7 | Default `60` frames | `[0, 240]` |
| `gsi_tau` / `smoothing_method` | `GSI_TAU` / `SMOOTHING_METHOD` | Stage 8 | Default `10` / `'gsi'` only | `[1, 60]` / Literal `'gsi'` |

### Level 3 — Hardware Profile, Env-Only Research Flags & Hardcoded Constants

`detect_hardware_profile()` inspects CUDA VRAM via `torch.cuda.get_device_properties(0)`:

- **`local_8gb_cuda` (`<= 9.0 GB` VRAM, verified on RTX 4060 Laptop `8.0 GB`):** Sets `vram_cap_gb=7.5`, `vram_safety_margin_gb=0.75`, `detect_batch_size=4`, `reid_batch_size=16`, `reid_use_fp16=True`, `concurrent_tracker_passes=False` (serial Stage 3 then Stage 4).
- **`high_vram_cuda` (`> 9.0 GB`):** Sets `detect_batch_size=4`, `reid_batch_size=32`, `concurrent_tracker_passes=True`.
- **Advanced `src/config.py` research toggles (not exposed in Level 2 API form):** `REID_EMBED_MODE` (`all` forced in web jobs, vs `sampled` CLI), `REID_CROP_GATE_ENABLED=false`, `STAGE5_SPLIT_ENABLED=false`, `BACKFILL_OPTFLOW_ENABLED=false`, `SWIN6_RELINK_ENABLED=false`, `SWIN6_QUALITY_GATED_ENABLED=false`, `DEEP_EIOU_SCALES=(1.0, 1.1, 1.2, 1.3)`.

---

## 11. Complete CV Pipeline (Stages 1–9 + 2b)

The modular computer vision pipeline (`src/exp_det_track/run.py`) executes strictly in sequence (with Stages 3 and 4 optionally concurrent on >9 GB VRAM or serial on 8 GB VRAM), passing typed Parquet checkpoints between stages inside `outputs/<job_id>/`.

```mermaid
flowchart TD
    V["Match Video (active_video_relative_path)"] --> S1["Stage 1: Batched YOLO Player Detection (stage_1_detect.py)"]
    S1 -->|"stage_1_detections.parquet"| S2["Stage 2: Second-Pass GPU NMS (stage_2_nms.py)"]
    S2 -->|"stage_2_nms_detections.parquet"| S2B["Stage 2b: Swin6 BPBReID 6-Part Embedding (stage_2b_embed.py)"]
    S2 -->|"NMS-kept boxes"| S3["Stage 3: Forward Tracking Deep-EIoU/BoostTrack++"]
    S2 -->|"NMS-kept boxes"| S4["Stage 4: Backward Tracking Deep-EIoU/BoostTrack++"]
    S2B -->|"stage_2b_embeddings.parquet (freed VRAM)"| S6
    S3 -->|"stage_3_tracks_forward.parquet"| S5["Stage 5: Bi-Directional Hungarian Track Merge + Dedup"]
    S4 -->|"stage_4_tracks_backward.parquet"| S5
    S5 -->|"stage_5_tracks_merged.parquet"| S6["Stage 6: AFLink Geometric Stitching + Gated Re-ID/Multicut"]
    S6 -->|"stage_6_tracks_stitched.parquet"| S7["Stage 7: Backfilling (Linear Interp + Kalman)"]
    S7 -->|"stage_7_tracks_backfilled.parquet"| S8["Stage 8: Gaussian-Smoothed Interpolation (GSI)"]
    S8 -->|"stage_8_tracks_smoothed.parquet"| S9["Stage 9: 5-Gate Validation & Track Confidence Emit"]
    S9 -->|"stage_9_final.parquet"| EVAL["Evaluator (tracking_metrics.json + pipeline_manifest.json)"]
```

| Stage | Module | Primary Function & Mechanics | Key Output Artifact |
|---|---|---|---|
| **1** | `stage_1_detect.py` | Prefetched batched Ultralytics YOLO inference (`IMG_SIZE=1920`, `PLAYER_CONF=0.35`, `PLAYER_IOU=0.5`) preserving `(frame_id, det_idx)` keys | `stage_1_detections.parquet` |
| **2** | `stage_2_nms.py` | Confidence gate (`NMS_CONF_THRESH`) followed by per-frame `torchvision.ops.nms()` at `NMS_IOU_THRESH=0.50`, setting `nms_kept` | `stage_2_nms_detections.parquet` |
| **2b** | `stage_2b_embed.py` | Crops NMS-kept boxes (`height >= REID_MIN_BBOX_H=96`), runs Swin-B BPBReID (3072-d + 6-part visibility), **frees GPU model before Stage 3** | `stage_2b_embeddings.parquet` |
| **3** | `stage_3_track_forward.py` | Forward online tracking across frames `0..N-1` using `DeepEIoUTracker` (default) or `BoostTrack++` | `stage_3_tracks_forward.parquet` |
| **4** | `stage_4_track_backward.py` | Identical tracker run on reversed frame order `N-1..0` to recover entries missed or occluded forward | `stage_4_tracks_backward.parquet` |
| **5** | `stage_5_merge_tracks.py` | Hungarian assignment (`linear_sum_assignment`) over temporal overlap IoU (`MERGE_IOU_THRESH=0.25`, `MERGE_MIN_OVERLAP_RATIO=0.30`); unmatched backward tracks enter `ORPHAN_ID_START=200_001` | `stage_5_tracks_merged.parquet` |
| *(5b/5c)* | `stage_5b_embed.py` / `stage_5c_split.py` | *(CLI/env optional only; inactive in default web job)* Sampled tracklet embedding or seam-purity splitting | `stage_5b_embeddings.parquet` / `stage_5c_tracks_split.parquet` |
| **6** | `stage_6_aflink.py` | Offline cross-gap stitching (`AFLINK_MAX_GAP_FRAMES=60`, `AFLINK_MAX_DIST_PX=100`, `AFLINK_SCORE_THRESH=0.50`); conditionally gated by `JERSEY_MODE` & Swin6 appearance vetoes/leads/multicut | `stage_6_tracks_stitched.parquet` |
| **7** | `stage_7_backfill.py` | Gap filling (`<= BACKFILL_MAX_GAP_FRAMES=60`) via Linear Interpolation (`interp`) then Kalman (`kalman`) *(OptFlow off by default)*, tagging synthetic boxes (`is_synthetic=True`, `box_source`) | `stage_7_tracks_backfilled.parquet` |
| **8** | `stage_8_smooth.py` | StrongSORT-style GSI (`run_gsi`): densifies grid per track, linearly fills coordinates, convolves with Gaussian kernel (`2*GSI_TAU + 1`, default `tau=10`), trims to Stage 7 rows preserving `conf` and `is_synthetic` | `stage_8_tracks_smoothed.parquet` |
| **9** | `stage_9_emit.py` | Computes `track_confidence` using **only** `~is_synthetic` original detections (`fallback` to all rows if 100% synthetic orphan track) and runs final schema integrity checks | `stage_9_final.parquet` |

---

## 12. Deep-EIoU Tracking Architecture

The default online tracker (`TRACKER_BACKEND=deep_eiou`, implemented in `src/exp_det_track/tracker/deep_eiou.py`, adapted from Huang et al., *WACV Workshops 2024*) replaces linear Kalman constant-velocity motion prediction in Stages 3 and 4:

1. **No Kalman Motion Overshoot:** Linear constant-velocity models drift badly during rapid football sprints, sudden direction changes, and broadcast camera pans. Deep-EIoU removes Kalman prediction during online frame-to-frame matching.
2. **Iterative Scale-Up ExpansionIoU (ISU-EIoU):** Computes vectorized ExpansionIoU around box centroids sequentially across `DEEP_EIOU_SCALES = (1.0, 1.1, 1.2, 1.3)` so fast-moving players match nearby boxes without collapsing bounding separation globally.
3. **Two-Stage Confidence Matching:**
   - High-confidence detections (`conf >= deep_eiou_track_thresh`, default `0.60`) associate first against active and lost tracklets.
   - Low-confidence detections (`deep_eiou_low_thresh <= conf < track_thresh`, `0.10 <= conf < 0.60`) recover occluded or motion-blurred active tracklets without spawning spurious new track IDs.
4. **Mode A Separation:** Web/pipeline runs use **Mode A** (pure ExpansionIoU geometry inside Stages 3/4, avoiding Stage 3/4 GPU Re-ID contention) while keeping **Swin6 BPBReID** strictly separated in Stage 2b and downstream Stage 6 / `src/identity/`.
5. **ORB-GMC Intentionally Bypassed on Deep-EIoU:** Global Motion Compensation (`ORB_GMC_ENABLED`) runs on the `boosttrack` motion baseline, **not** on `deep_eiou`, because ISU-EIoU's scale expansion is designed to absorb camera motion without warping box histories via brittle sparse ORB homographies.

---

## 13. Swin6 Appearance Extraction & Representation

Appearance extraction (`src/exp_det_track/stage_2b_embed.py` and `src/exp_det_track/postprocess/reid_appearance.py`) uses **Swin-B BPBReID** (`prtreid` / `timm`, 6 body parts, 512-dim per part = **3072-dim vector + 6-element visibility mask** per valid detection):

- **Load-Once, Free-Before-Tracking VRAM Safety:** Stage 2b loads the Swin-B + HRNet backbone once in FP16 (`REID_USE_FP16=True`, batch `16` on 8 GB GPUs), processes eligible crops, writes `stage_2b_embeddings.parquet`, and frees CUDA memory completely before Stage 3 begins. On the verified `match_a2cb3684` live run (`150` frames, `yolo26m.pt` + `swin6_from_test2_220294995.pth.tar`), total peak VRAM stayed at **`1330.11 MB` (`~1.30 GB`)** on an `8.0 GB` RTX 4060 Laptop GPU.
- **Crop Height Floor (`REID_MIN_BBOX_H=96` px):** Far-field players shorter than `96 px` yield blurry embeddings and are marked skipped (`LOW` / non-valid embedding) rather than polluting downstream track prototypes.
- **Similarity Scoring (`masked_cosine_with_unmasked_fallback`):** Compares two 3072-d 6-part descriptors part-by-part only across mutually visible body parts, falling back cleanly when part visibility masks are incomplete (`REID_APP_UNMASKED_FLOOR=0.95`, masked floor `0.9098`).
- **Stage 2b vs. Reference Extraction (`src/identity/reference_index.py`):** The identity layer reuses the exact same Swin6 model family and `384x128` crop normalization (`REID_INPUT_H=384`, `REID_INPUT_W=128`) so tracklet centroids and reference photos lie in the same feature space (requiring matching `reid_sha256` provenance).

---

## 14. Player Re-Identification & Identity Lifecycle

After CV tracking finishes, **Phase 6 (`src/identity/workflow.py`)** generates evidence without mutating anonymous tracking Parquets or automatically confirming identities:

```mermaid
flowchart LR
    S9["stage_9_final.parquet & stage_2b_embeddings.parquet"] --> TL["Tracklet Representation (tracklets_index.json + .npz)"]
    S9 --> TC["Representative Crops (early / middle / late .jpg)"]
    Refs["Player Reference Photos (body shots only)"] --> RI["Reference Swin6 Index (reference_embeddings.npz)"]
    Roster["Team & Player Roster (roster.json)"] --> CR["Candidate Ranker (candidate_ranker.py)"]
    TL --> CR
    RI --> CR
    CR -->|"Uncalibrated Top-K Proposals + Ambiguity Flag (AMBIGUITY_MARGIN=0.04)"| HR["Human Review Queue (confirm / reject / assign / mark_unknown / defer / reassign)"]
    HR -->|"decisions.json + audit_history.jsonl"| PA["Set-Union Player Analytics (player_analytics.json)"]
```

### Key Safeguards in the Identity Lifecycle

1. **Roster & Duplicate Jersey Warning (`roster_manager.py`):** Teams and players are match-scoped in `knowledge/roster.json`. Two active teammates sharing a `jersey_number` do **not** crash or silently overwrite; they surface structured `JerseyConflict` warnings.
2. **Temporally Spaced Evidence Crops (`tracklet_crops.py`):** Extracts up to `3` (`max_crops_per_track`, configurable `1–5`) **genuine (`~is_synthetic`)** crops per tracklet labeled `early`, `middle`, and `late`, preferring detections `>= 96 px` tall (`REID_MIN_BBOX_H`).
3. **Reference Suitability Gate (`reference_index.py`):**
   - **Included:** `"Individual player photographs"` linked to an active roster player.
   - **Explicitly Excluded:** `"Face close-ups"`, `"Team group photographs"`, `"Jersey front photographs"`, `"Jersey back photographs"`, `"Shorts and kit photographs"`, `"Training bib references"`, `"Other match references"`, and unlinked photos — because Swin6 is a **full-body** person Re-ID model, not a face recognizer or kit color matcher.
4. **Calibration & Reconciliation Safety (`candidate_ranker.py`):** Every `candidates_summary.json` explicitly embeds `inspect_calibrator_safety()`:
   - `match_calibrator_fitted`: `False` (`MatchCalibrator` starts unfitted)
   - `calibrator_decision_state`: `"NOT_CALIBRATED"`
   - `global_reconciliation_mode`: `"SHADOW_MODE"`
   - `auto_confirm_enabled`: `False`
   - Top-k similarity gaps `< 0.04` (`AMBIGUITY_MARGIN`) are flagged `ambiguous = True`.
5. **Staleness Tracking (`workflow.py`):** `identity_manifest.json` stores SHA-256 hashes for active match video, `stage_9_final.parquet`, all reference images, and `roster.updated_at`. Any edit triggers staleness detection prompting fresh candidate generation.

---

## 15. Human Review and Verification Workflow

Analysts review evidence in `HumanReviewPage.tsx` (`POST /api/matches/{match_id}/reviews`, `src/identity/human_review.py`).

### Review States & Supported Operator Actions

| Operator Action | Resulting `IdentityDecisionState` | Behavior & Audit Effect |
|---|---|---|
| `confirm` | `CONFIRMED` | Confirms the proposed `candidate_id` / `assigned_player_id` for this tracklet |
| `reject` | `REJECTED` | Rejects the top/selected candidate without deleting tracklet or crops |
| `manual_assign` | `MANUALLY_ASSIGNED` | Links any active roster `assigned_player_id` directly (even with 0 reference photos) |
| `reassign` | `MANUALLY_ASSIGNED` | Changes a previously assigned tracklet to another active roster player cleanly |
| `mark_unknown` *(alias: `unresolved`)* | `UNKNOWN` | Marks obscured/non-roster/ambiguous tracklet as intentionally unresolved |
| `defer` | `DEFERRED` | Leaves decision open for later review |

### Multi-Tracklet Association & Temporal Overlap Protection

Football broadcast cuts and occlusions inevitably break one player across multiple tracklets (e.g., `trk_4` in frames `1–48`, `trk_19` in frames `55–149`). Assigning multiple tracklets to the same `player_id` is **supported**, with one built-in physics guard:

- If a newly assigned tracklet's observed frame range overlaps temporally with an **already confirmed/assigned tracklet** for the same `player_id` (`_frames_overlap(...) > 0`), the backend raises **HTTP `409 Conflict`** *(StorageConflictError / overlap guard)* describing the conflicting tracklets unless the operator explicitly confirms with `acknowledge_overlap: true`.
- Every decision appends an immutable record to `reviews/audit_history.jsonl` and updates `outputs/<job_id>/identity/review_results/decisions.json`. Original Parquet artifacts remain untouched.

---

## 16. Player and Match Analytics

Player analytics (`src/identity/player_analytics.py`, `GET /api/matches/{match_id}/player-analytics`) compute metrics strictly from verified human assignments plus `stage_9_final.parquet` and verified video FPS (`VideoMetadata.fps`):

### Verified Metrics Computed

- **Frame-Union Deduplication (Zero Double Counting):** When multiple tracklets map to one player, `player_analytics.py` takes the **mathematical set union** of `frame_id` values across all associated tracklets before coalescing contiguous observed intervals (`observed_intervals`), missed gap intervals (`gap_intervals`), and `observed_frames`.
- **Two Strictly Separated Duration Metrics:**
  - **`Observed Player Duration`** (`unique_frames / verified_fps`): Seconds in which the player was actually observed by tracking.
  - **`First-to-Last Span`** (`(last_frame - first_frame + 1) / verified_fps`): Elapsed clock window between first and last sightings (includes off-camera/occluded gaps).
- **`team_coverage`:** Per-team verified player count, union of unique frames containing at least one verified player from that team, `observed_duration_s`, and `frame_coverage_pct`.
- **`visibility_timeline`:** Fixed frame bins (`timeline_bin_frames=30` default) tracking active tracklet counts and verified player IDs across the observed frame span.
- **`per_tracklet` & Pipeline Health:** Frame spans, detection count, synthetic frame count, valid Swin6 embedding percentage, and review completion percentage.

### Explicit Unsupported Metrics (`metric_integrity`)

Every analytics payload returns `time_on_pitch_supported: false`, `ground_truth_accuracy_available: false`, and an `unsupported_metrics` list confirming SportsAlgo **does not compute**:
- `estimated_total_time_on_pitch`
- `substitution_entry_exit_inference`
- `distance_covered_meters`
- `sprint_speed_mps`
- `calibrated_identity_accuracy_idf1_hota`

---

## 17. Actual API Reference

All modern REST endpoints are mounted under `/api` via `src/api_router.py`. Unless noted, JSON payloads are returned directly and errors map `StorageNotFoundError -> 404`, `StorageValidationError -> 400`, `StorageSecurityError -> 403`, and `StorageConflictError -> 409`.

### System, Health & Pipeline Discovery

| Method | Path | Request / Query | Response Summary |
|---|---|---|---|
| `GET` | `/api/health` | — | Local storage readiness (`StoreManifest`), active store root, dependency flags (`sqlite_dependency: false`) |
| `GET` | `/api/system/capabilities` | — | CUDA GPU details, `HardwareProfile`, verified detector & Swin6 Re-ID weights on disk, Python package checks |
| `GET` | `/api/dashboard/stats` | — | Match totals, reference asset count, completed/active job counts, recent match summaries |
| `GET` | `/api/pipelines` | — | Dynamic registry (`deep_eiou_swin6`, `yolo_boosttrack`, unavailable `face_arcface_pipeline`), runtime readiness & defaults |
| `GET` | `/api/reference-categories` | — | List of the `8` supported `KIT_AND_TEAM_BUCKETS` categories |

### Matches, References, Operator Knowledge & Video Upload

| Method | Path | Request / Query | Response Summary |
|---|---|---|---|
| `GET` | `/api/matches` | Optional `?search=`, `?competition_format=`, `?player_identification_conditions=`, `?status=` | List of enriched match objects sorted cleanly |
| `POST` | `/api/matches` | `MatchCreateRequest` (`name`, `team_a`, `team_b`, `competition_format`, `player_identification_conditions`, etc.) | Created `MatchManifest` with `match_id` (`match_<8hex>`) |
| `GET` | `/api/matches/{match_id}` | — | Single enriched match manifest + video/ref/job/review counts |
| `DELETE` | `/api/matches/{match_id}` | — | Soft-archives match workspace to `.trash/` |
| `GET` | `/api/matches/{match_id}/reference-images` | — | All match reference records with `/api/reference-images/{id}/file` URLs |
| `POST` | `/api/matches/{match_id}/reference-images` | Multipart `file` (`<=20 MB`), `category`, optional `team`, `player_name`, `jersey_number`, `description`, `tags` | Saved asset ID, category, SHA-256; marks latest Input Analysis stale |
| `DELETE` | `/api/reference-images/{image_id}` & `/api/matches/{match_id}/reference-images/{image_id}` | Optional `match_id` | Moves asset record/file cleanly to `.trash/`, marks Input Analysis stale |
| `GET` | `/api/reference-images/{image_id}/file` | — | Streams reference image file (`FileResponse`) |
| `GET` | `/api/teams/{team_name}/reference-images` | — | Filters stored references across matches by team label |
| `GET` | `/api/matches/{match_id}/knowledge` | — | Returns `OperatorKnowledge` (`operator_notes`, `roster`) |
| `PUT` | `/api/matches/{match_id}/knowledge` | `OperatorKnowledgeUpdateRequest` (`operator_notes`, `roster`) | Saves knowledge JSON atomically, marks Input Analysis stale |
| `POST` | `/api/matches/{match_id}/video` *(alias `/upload-video`)* | Multipart `video` (`<=4096 MB`, `.mp4/.mov/.avi/.mkv/.webm`) | Chunk-streamed SHA-256 save + OpenCV metadata probe, marks Input Analysis stale |
| `GET` | `/api/matches/{match_id}/video-metadata` | — | Returns active `VideoMetadata` (`fps`, `width`, `height`, `frame_count`, `duration_s`, `sha256`) |

### Input Intelligence & Pre-Processing

| Method | Path | Request / Query | Response Summary |
|---|---|---|---|
| `POST` | `/api/matches/{match_id}/input-analysis` | Optional JSON `InputAnalysisRequest` (`max_sampled_frames`, `max_preview_width`, `sync`) | Executes or queues Input Analysis run; returns snapshot (`sync=true`) or job descriptor |
| `GET` | `/api/matches/{match_id}/input-analysis` | — | Latest `InputAnalysisManifest` bundle, historical runs list, and `input_analysis` jobs |
| `GET` | `/api/matches/{match_id}/input-analysis/{analysis_id}` | — | Full manifest & sub-reports for one preprocessing snapshot |
| `GET` | `/api/matches/{match_id}/input-analysis/{analysis_id}/asset/{asset_path}` | Image preview path (`.jpg`/`.png`/`.webp` only) | Streams `contact_sheet.jpg`, `sampled_frames/*`, or `reference_previews/*` (`403` on non-images) |

### CV Processing, Jobs & Tracking Outputs

| Method | Path | Request / Query | Response Summary |
|---|---|---|---|
| `POST` | `/api/matches/{match_id}/process` | `ProcessMatchRequest` (`pipeline_id`, `parameters`, `acknowledge_warnings`) | Enforces non-stale Readiness Gate, validates `EffectiveJobConfig`, queues bounded GPU job (`200`/queued) or `400`/`409` |
| `GET` | `/api/matches/{match_id}/jobs` | — | List of jobs (`input_analysis` & CV runs) for this match |
| `GET` | `/api/jobs/{job_id}` | — | Job status (`queued`/`running`/`completed`/`failed`/`cancelled`), config snapshot, `progress_pct` |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/events` | — | Chronological event lines from `events.jsonl` |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/manifest` | — | Returns `pipeline_manifest.json`, `tracking_metrics.json`, `effective_config.json` |
| `GET` | `/api/matches/{match_id}/outputs` | — | Summaries & artifact counts across all CV jobs for this match |
| `GET` | `/api/matches/{match_id}/analysis` | — | Headline detection, tracklet, embedding quality, and review counts from latest completed CV job |
| `GET` | `/api/matches/{match_id}/tracklets` | `?job_id=`, `?team=`, `?review_status=`, `?limit=50`, `?offset=0` | Paginated enriched tracklets with spans, crops, candidates, and current review state |
| `GET` | `/api/matches/{match_id}/tracklets/{track_id}` | `?job_id=` | Single enriched tracklet detail |

### Roster, Identity Candidates, Human Review & Player Analytics

| Method | Path | Request / Query | Response Summary |
|---|---|---|---|
| `GET` | `/api/matches/{match_id}/roster` | — | Full `RosterManifest` (`teams`, `players`, `jersey_conflicts`) |
| `GET` | `/api/matches/{match_id}/teams` | — | Teams list for the match |
| `POST` | `/api/matches/{match_id}/teams` | `TeamCreateRequest` | Creates team in `knowledge/roster.json` |
| `PUT` | `/api/matches/{match_id}/teams/{team_id}` | `TeamUpdateRequest` | Updates team name/side/kit/linked reference IDs |
| `GET` | `/api/matches/{match_id}/players` | — | Players list + `jersey_conflicts` |
| `POST` | `/api/matches/{match_id}/players` | `PlayerCreateRequest` | Adds roster player and recomputes duplicate jersey conflicts |
| `PUT` | `/api/matches/{match_id}/players/{player_id}` | `PlayerUpdateRequest` | Edits player metadata/status/references |
| `POST` | `/api/matches/{match_id}/players/{player_id}/references` | `PlayerReferenceAssocRequest` (`asset_id`) | Links existing reference image ID to roster player |
| `DELETE` | `/api/matches/{match_id}/players/{player_id}` | — | Marks roster player archived (`status="archived"`) cleanly |
| `POST` | `/api/matches/{match_id}/identity/generate` | Optional `IdentityGenerateRequest` (`job_id`, `extract_crops`, `max_crops_per_track`, `min_appearance_similarity`) | Builds tracklet representations, extracts crops, indexes suitable refs, ranks candidates, writes `identity_manifest.json` |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/identity` | — | Overview including `identity_manifest`, staleness check, `reference_index`, `candidates_summary`, review stats, and tracklets |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/identity/crop/{crop_rel_path}` | Image path under `identity/` | Streams extracted tracklet crop JPEG safely (`FileResponse`) |
| `GET` | `/api/matches/{match_id}/reviews` | — | Stored review snapshots from `reviews/reviews.json` |
| `POST` | `/api/matches/{match_id}/reviews` | `HumanReviewRequest` (`track_id`, `action`, `job_id`, `candidate_id`, `assigned_player_id`, `acknowledge_overlap`, etc.) | Records review decision + appends `audit_history.jsonl`; rejects unacknowledged overlaps (`409`) |
| `GET` | `/api/matches/{match_id}/reviews/history` | Optional `?job_id=`, `?track_id=` | Chronological audit log from `reviews/audit_history.jsonl` |
| `GET` | `/api/matches/{match_id}/players/associations` | `?job_id=` | Verified tracklets grouped by `player_id` |
| `GET` | `/api/matches/{match_id}/player-analytics` | `?job_id=` | Frame-deduplicated `Observed Player Duration`, `First-to-Last Span`, team coverage, timeline, and `metric_integrity` |
| `GET` | `/api/matches/{match_id}/verified-references` | — | Summarizes confirmed player/tracklet links |
| `GET` | `/api/media/{file_path}` | Relative media path | Serves allowed media files safely inside storage/output confines |

*(Legacy routes preserved in `src/server.py` outside `/api` include `/`, `/health`, `/dashboard`, `/upload_video`, `/run`, `/status`, `/app`, and conditional `/enroll`; these are not used by the modern React application.)*

---

## 18. How to Run SportsAlgo

### Prerequisites Verified in This Repository

- **OS:** Windows PowerShell 5.1+ (verified on Windows 11)
- **Python Virtual Environment:** `.venv_sportsalgo/` (`Python 3.11.9` with CUDA PyTorch, `ultralytics`, `timm`, `prtreid`, `cv2`, `fastapi`, `uvicorn`, `pandas`, `pyarrow`, `scipy`)
- **Node.js Runtime:** `Node v22.19.0`, `npm 11.11.0`
- **Local Model Weights:** At least one verified `.pt` YOLO detector (`Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt`, `yolo11m.pt`, `yolov8m.pt`, or `yolov8n.pt`) and `models/reid/swin6_from_test2_220294995.pth.tar` + HRNet weights inside `<REPO_ROOT>/models/reid/`.

### Step 1: Start the FastAPI Backend (Terminal 1, from `<REPO_ROOT>`)

Always pass **`--workers 1`** so `LocalStorageService` `RLock` coordination and the single-GPU `PipelineRunner` remain single-process thread-safe:

```powershell
.\.venv_sportsalgo\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --workers 1
```

Verify health: open `http://127.0.0.1:8000/api/health` or `http://127.0.0.1:8000/api/system/capabilities`.

### Step 2: Start the React Frontend (Terminal 2, from `<REPO_ROOT>/frontend`)

**Option A — Vite Development Server (Recommended for interactive work, port `5173`):**

```powershell
cd frontend
npm install   # first time only
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **`http://127.0.0.1:5173/`**. `frontend/vite.config.ts` automatically proxies `/api` requests to `http://localhost:8000`.

**Option B — Production Bundle Preview (port `4173`):**

```powershell
cd frontend
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```

Open **`http://127.0.0.1:4173/`**.

> [!IMPORTANT]
> Do **not** rely on FastAPI's `/app` static mount for full SPA navigation: `frontend/vite.config.ts` builds with `base: "/"` (root-relative asset links `/assets/...`), which fail under `/app` unless accessed through Vite `:5173` or `:4173`.

### Optional CLI Usage (Research Pipeline & Overlay Rendering)

From `<REPO_ROOT>`:

```powershell
# Standalone CV CLI run
.\.venv_sportsalgo\Scripts\python.exe -m src.exp_det_track.run --exp-id exp_custom --video path\to\clip.mp4 --stages 1,2,3,4,5,6,7,8,9 --force

# Standalone diagnostic overlay video render (not yet wired into /api UI)
.\.venv_sportsalgo\Scripts\python.exe -m src.exp_det_track.render_overlay --exp-id exp_custom --video path\to\clip.mp4 --out path\to\overlay.mp4
```

---

## 19. Efficient Operating Procedure (Best Practices)

1. **Select Accurate Identification Conditions Up Front:** Choose `"Standard Jerseys"` whenever teammates wear uniforms (keeping `JERSEY_MODE=True` safety active), and `"No Standard Kit"` only for varied-clothing casual games where cross-gap Swin6 linking helps.
2. **Batch Reference & Roster Setup Before Input Analysis:** Every reference image upload or match update marks Input Analysis **stale** (`409` on `/process`). Upload all references and edit `Operator Notes` **before** running Input Analysis once cleanly.
3. **Upload Only Clear Full-Body Photos as Individual Player References:** `"Face close-ups"` and `"Team group photographs"` are intentionally skipped by Swin6 `reference_index.py`; upload clean standing/action body shots tagged to the exact `player_id` or `player_name`.
4. **Use Verified Local Weights on 8 GB GPUs:** Avoid leaving the non-existent default `models/yolo26l.pt` path unverified; select `Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt` and `bpbreid_swin6_candidate` (`swin6_from_test2_220294995.pth.tar`), which stays well under the 8 GB ceiling (`~1.30 GB` peak observed on 150 frames).
5. **Wait for Queued GPU Jobs Instead of Re-Submitting:** `PipelineRunner` processes 1 GPU job at a time. Check `GET /api/matches/{match_id}/jobs/{job_id}/events` (or the live UI log) rather than starting duplicate jobs or restarting Uvicorn mid-run.
6. **Resolve Tracklet Continuity During Review:** When one player spans multiple fragments (e.g., before and after occlusion), assign all non-overlapping tracklets to the same `player_id`. Let `player_analytics.py` deduplicate overlapping frames automatically via set-union.

---

## 20. Testing and Validation

All tests are executed offline/locally via `.venv_sportsalgo` (`pytest` and `unittest`) plus Vite production build and `oxlint`.

### Verification Coverage Matrix

| Suite / Check | Scope Verified | Last Observed Execution Status |
|---|---|---|
| `tests/test_local_storage.py` (`8` tests) | Match CRUD, chunked video streaming, ref upload/delete, path traversal blocking, atomic JSON writes, `.trash/` archival | **Passed** *(part of `34/34` modern run, `69.308s`)* |
| `tests/test_input_intelligence.py` (`12` tests) | Video frame sampling/contact sheet, corrupt ref detection, SHA-256 duplicates, all `ReadinessState` rules, staleness marking | **Passed** *(part of `34/34` modern run)* |
| `tests/test_api_integration.py` (`1` integration flow) | FastAPI `/api/*` contract, `InputAnalysis` gate (`400`/`409`), match/ref/knowledge/process lifecycle | **Passed** *(part of `34/34` modern run)* |
| `tests/test_pipeline_integration.py` (`6` tests) | `EffectiveJobConfig` provenance, checkpoint resolver, `PipelineRunner` single-GPU queue, mock execution, `evaluator.py` | **Passed** *(part of `34/34` modern run)* |
| `tests/test_identity_workflow.py` (`5` tests) | Roster conflicts, crop extraction, body-only ref gating, `NOT_CALIBRATED`/`SHADOW_MODE` check, review overlap guard, set-union analytics | **Passed** *(part of `34/34` modern run)* |
| `tests/test_security_and_reliability.py` (`2` tests) | Path traversal/symlink containment, queue recovery across simulated crash, concurrency safety | **Passed** *(part of `34/34` modern run)* |
| `19` Core CV & Research `pytest` Suites (`test_deep_eiou.py`, `test_identity_memory.py`, `test_ocsort_relink.py`, `test_reid_contracts.py`, `test_quality_gated_reid.py`, `test_candidate_generator.py`, `test_match_calibrator.py`, `test_identity_reconciliation.py`, `test_multi_cue_fusion.py`, `test_branch3_regression.py`, `test_model_qualification.py`, `test_reid_appearance_quality.py`, `test_cannot_link_adjudication.py`, `test_render_overlay_paths.py`, `test_annotation_*`, `test_ground_truth_dataset.py`) | Deep-EIoU ExpansionIoU, Stage contracts, Swin6 masking/unmasked fallback, memory/calibration/reconciliation unit math, overlay paths, annotation tooling | **Passed** (`132 passed in 3.67s` Batch 1 + `99 passed in 8.93s` Batch 2 = `231` tests) |
| Live GPU E2E Match Run (`match_a2cb3684` / `job_8848270c`) | `150` frames (`1920x1080`, `25.0 fps`), `yolo26m.pt` + `bpbreid_swin6_candidate`, Stages 1–9 + Identity + Analytics + Server Restart Persistence | **Completed** (`31.53s` stage sum, `1330.11 MB` peak VRAM, `9` final tracklets, `27` crops, `2` ref features) |
| Frontend Build & Lint (`npm run build` / `npm run lint`) | `tsc -b && vite build` + `oxlint` across `24` TS/TSX files | **Passed** (`527ms` build, `0` errors, `13` warnings) |
| Responsive Browser UI Walkthrough (Chrome DevTools / Playwright) | Live interactive multi-viewport browser clickthrough | **Not Run / Blocked** (`DevToolsActivePort` missing; `playwright` not installed) |

---

## 21. Security, Reliability, and Persistence Guarantees

- **Strict Path Confinement (`LocalStorageService.safe_resolve`, `model_registry.safe_resolve_repo_path`):** Rejects `..` traversal, Windows drive letters, null bytes, and symlinks resolving outside `SPORTSALGO_DATA_ROOT` or `<REPO_ROOT>` with `StorageSecurityError` (`HTTP 403`).
- **Identifier Sanitization (`_SAFE_ID_RE`):** Validates `match_id`, `job_id`, `analysis_id`, and `image_id` against `^[a-zA-Z0-9][a-zA-Z0-9_-]{1,80}$`.
- **Upload Validation & Bounded Buffering:**
  - Videos (`<= 4096 MB` via `SPORTSALGO_MAX_VIDEO_MB`) stream in `1 MB` chunks straight to temporary disk files with magic-header verification (`MP4`/`MOV`/`AVI`/`MKV`/`WEBM`) before atomic rename; existing videos are preserved cleanly under `upload_<timestamp>_<hex>.ext`.
  - Images (`<= 20 MB` via `SPORTSALGO_MAX_IMAGE_MB`) validate extension + MIME + magic bytes (`JPEG`, `PNG`, `WEBP`).
- **Crash-Safe Atomic Writes & Recovery:** JSON manifests are round-trip validated via Pydantic, written to `mkstemp` temp files, flushed with `os.fsync()`, and swapped with `os.replace()`. On backend restart, `recover_queued_jobs()` marks orphaned in-flight/interrupted jobs cleanly without clobbering active in-process threads.
- **Deployment Scope Boundary:** SportsAlgo is designed strictly for **single-operator, single-node local execution (`--workers 1`)**. Multi-worker Uvicorn scaling, authentication/RBAC, multi-tenant isolation, and HTTPS termination are not implemented; expose only on `127.0.0.1` (localhost) unless placed behind an authenticated reverse proxy.

---

## 22. Troubleshooting Guide

| Symptom / Error | Root Cause | Resolution |
|---|---|---|
| Blank page or broken JS/CSS at `http://127.0.0.1:8000/app` | `frontend/vite.config.ts` builds root-relative `/` asset links (`dist/index.html`) | Access the UI via Vite `:5173` (`npm run dev`) or `:4173` (`npm run preview`) rather than `/app` |
| `409 Conflict: Latest Input Analysis is STALE` on `/process` | Video, reference images, roster/knowledge, or conditions changed after last Input Analysis | Re-run **Input Analysis** on `/matches/:id/input-analysis` before starting CV processing |
| `400 Bad Request: Input Analysis status is NEEDS_OPERATOR_REVIEW` | Corrupt/missing reference or team/jersey warning detected alongside valid video | Inspect findings on Input Analysis page; fix assets or check **Acknowledge Warnings** when launching CV |
| `400 Bad Request: Match inputs are BLOCKED` | No uploaded video, or uploaded video failed OpenCV decode check | Re-upload a valid `.mp4`/`.mov`/`.mkv`/`.avi`/`.webm` match video and re-run Input Analysis |
| `FileNotFoundError: models/yolo26l.pt missing` | `src/config.py` defaults to `yolo26l.pt` which may not be downloaded locally | Select an existing verified `.pt` checkpoint (e.g., `Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt`) in `VideoProcessingPage` |
| CUDA Out-of-Memory (`OOM`) on 8 GB GPU | Concurrent custom CLI overrides (`DETECT_BATCH_SIZE > 4`, `REID_BATCH_SIZE > 16`, or `CONCURRENT_TRACKER_PASSES=1`) | Use the API `deep_eiou_swin6` job runner (auto-applies `local_8gb_cuda` safety profile) and close other GPU apps |
| File locking errors / corrupted JSON under high concurrency | Backend started with `--workers > 1` | Stop all server processes and restart strictly with `uvicorn src.server:app --workers 1` |
| Tracklets have `0` valid Swin6 embeddings (`embedding_quality=LOW`) | Players in distant wide-angle shot are shorter than `REID_MIN_BBOX_H=96` px | Lower `min_crop_height` cautiously (e.g. `64 px`) in Level 2 settings, accepting noisier appearance features |
| Player reference image shows `"Excluded from Swin6 matching"` | Image was uploaded as `Face close-ups`, `Team group`, or `Jersey/Kit`, or not linked to an active roster player | Upload a full-body shot under `"Individual player photographs"` and link it to the roster player |
| `409 Conflict` when confirming tracklet for a player | Another already-confirmed tracklet for the same player overlaps in observed frame numbers | Verify whether it is a duplicate box vs true split; pass overlap acknowledgment if intentional |
| Frontend displays `"Backend unreachable"` / network errors | FastAPI server on `:8000` is not running or bound to wrong port | Start Uvicorn on `127.0.0.1:8000` and ensure Vite proxy targets `http://localhost:8000` |

---

## 23. Known Limitations & Honest System Boundaries

### 1. Implemented and Verified End-to-End

- Local-first atomic filesystem storage (`LocalStorageService`) with zero database dependency.
- Match creation, chunked video streaming, 8-category reference library, roster & duplicate-jersey detection.
- Deterministic Input Intelligence (`ReadinessState`, sampling/contact sheet, SHA-256 duplicates, staleness gating).
- Single-GPU bounded 9-stage CV pipeline (`YOLO26m` + `NMS` + `Swin6` + bidirectional `Deep-EIoU` / `BoostTrack++` + `AFLink` + `Backfill` + `GSI` + `Parquet evaluation`).
- Tracklet representation, `early`/`middle`/`late` crop extraction, body-only player reference indexing, uncalibrated candidate ranking, immutable human review & multi-tracklet association, and frame-union `Player Analytics`.

### 2. Partial / Conservative by Design

- **Uncalibrated Candidate Similarity:** `MatchCalibrator` (`src/exp_det_track/match_calibrator.py`) defaults to `NOT_CALIBRATED`; scores reflect raw cosine similarity rather than calibrated match probabilities.
- **Reconciliation Mode:** `identity_reconciliation.py` remains in `SHADOW_MODE`; automatic cross-track identity merging and auto-confirmation never run autonomously.
- **ORB-GMC on Deep-EIoU:** Disabled/unused on `deep_eiou`; active only in `yolo_boosttrack`.
- **Single-User Local Security:** No login, JWT/RBAC, multi-user concurrency locking, or HTTPS.
- **Browser UI E2E Automation:** Static TypeScript build and `oxlint` passed cleanly, while headless browser clickthrough tests were blocked locally (`DevToolsActivePort` / no Playwright).

### 3. Not Implemented / Research-Only Boundaries

- **No Ground-Truth Tracking/Identity Accuracy Metrics:** No annotated benchmark ground truth ships with the repository; `IDF1`, `HOTA`, `AssA`, `MOTA`, and `IDSW` are not measured on real matches.
- **No In-App Annotated MP4 Overlay Export:** `/api/*` exposes JSON metrics, Parquet checkpoints, and tracklet/frame image crops; annotated overlay MP4 rendering exists only via standalone CLI `src/exp_det_track/render_overlay.py`.
- **No Jersey-Number OCR & No Face Recognition:** `jersey_number_visibility` and `Face close-ups` serve human reviewers only; Stage 2b / `reference_index.py` runs body-only Swin6 embeddings (`face_arcface_pipeline` in registry is `Unavailable`).
- **No Spatial Pitch Analytics:** Without homography calibration and match event logs, total pitch time, substitutions, distance covered (`m`), sprint speed (`m/s`), and heatmaps are unsupported.

---

## 24. Future Roadmap

1. **In-App Annotated Video Overlay Job:** Connect `render_overlay.py` cleanly as an optional post-review export job so operators can preview confirmed player names overlaid on video inside the UI.
2. **Ground-Truth Benchmark & Match Calibration:** Curate annotated evaluation clips to compute `HOTA`/`IDF1`/`IDSW` and safely calibrate `MatchCalibrator` & `identity_reconciliation` before leaving `SHADOW_MODE`.
3. **Jersey Number OCR & Multi-Cue Fusion:** Integrate jersey number recognition where `jersey_number_visibility == "Visible"` to strengthen proposals in `Standard Jerseys` matches (`JERSEY_MODE=True`).
4. **Pitch Homography & Physical Metrics:** Add pitch keypoint calibration to enable true world-coordinate distance, speed, and zone occupancy analytics.
5. **Production Multi-User Packaging:** Add reverse-proxy TLS, operator authentication, and cross-process storage locking if transitioning beyond local single-node operation.

---

## 25. Glossary of Technical Terms

- **AFLink (Appearance-Free Link):** Cross-gap global tracklet stitcher in Stage 6 linking fragments up to `AFLINK_MAX_GAP_FRAMES` using spatiotemporal trajectory cues (optionally constrained/led by Swin6 when `JERSEY_MODE=False`).
- **Backfill (`Stage 7`):** Filling missing intermediate bounding boxes within a stitched tracklet using linear interpolation and Kalman prediction (`is_synthetic=True`, `box_source` tagged).
- **Body-Only Reference:** A full-body individual player photograph suitable for Swin6 Re-ID indexing (excluding cropped faces, team group shots, and standalone kit images).
- **Deep-EIoU:** Iterative Scale-Up ExpansionIoU online sports tracker replacing Kalman prediction during Stages 3 and 4 frame matching.
- **First-to-Last Span:** Wall-clock window between a player's earliest and latest observed frame (`(last - first + 1) / fps`), including unobserved gaps.
- **GAEC Multicut:** Graph clustering formulation used selectively in Stage 6 offline association (`STAGE6_MULTICUT_ENABLED`) when attire distinguishes individuals (`No Standard Kit`).
- **GSI (Gaussian-Smoothed Interpolation):** StrongSORT post-processing smoother (`Stage 8`) densifying coordinates per track, convolving with a `2*tau+1` Gaussian kernel, and restoring original frame rows without altering confidence or synthetic flags.
- **`JERSEY_MODE`:** Conservative safety boolean (`True` for `Standard Jerseys`, `Mixed Equipment`, `Unknown`) disabling automatic appearance merging across teammates wearing identical shirts.
- **Masked Cosine Similarity:** Body-part similarity averaging cosine scores exclusively over body parts mutually visible in both compared Swin6 descriptors.
- **Observed Player Duration:** Verified frame-union duration (`unique_observed_frames / verified_fps`) measuring exact observed visibility without double counting overlapping tracklets.
- **Orphan Track (`ORPHAN_ID_START=200_001`):** Backward tracker trajectory from Stage 4 with no matching forward track in Stage 5 merge, preserved cleanly under IDs `>= 200001`.
- **ReadinessState:** Deterministic pre-flight gate (`READY`, `PARTIALLY_READY`, `INSUFFICIENT_INFORMATION`, `NEEDS_OPERATOR_REVIEW`, `BLOCKED`) computed by Input Intelligence.
- **`SHADOW_MODE`:** Non-mutating execution mode of `identity_reconciliation` guaranteeing automatic global merges never alter production tracklets or player confirmations.
- **Swin6 (`bpbreid_swin6_*`):** 6-part Swin-B Body-Part-Based Re-ID backbone emitting 3072-dim appearance vectors + 6 part-visibility scores.
- **Tracklet (`trk_<id>`):** Continuous or gap-stitched spatiotemporal bounding-box sequence emitted by tracking before human identity confirmation.

---

## 26. Final End-to-End Quick-Start Checklist

- [ ] **1. Activate environment & start backend cleanly:** Run `.\.venv_sportsalgo\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --workers 1` from `<REPO_ROOT>`.
- [ ] **2. Start frontend UI:** Run `npm run dev -- --host 127.0.0.1 --port 5173` inside `frontend/` and open `http://127.0.0.1:5173/`.
- [ ] **3. Create match (`/matches/new`):** Set `Team A`, `Team B`, `competition_format`, and accurate `player_identification_conditions`.
- [ ] **4. Add references & roster *(optional)*:** Upload team/kit/player photos (`/reference-library`), create Team A / Team B players, check jersey conflict banners, and link full-body player photos (`/roster`).
- [ ] **5. Upload video & run Input Intelligence (`/processing` -> `/input-analysis`):** Stream match video (`<= 4096 MB`), enter optional operator notes, click **Run Input Analysis**, and confirm `video_ready=true` (not `BLOCKED` or stale).
- [ ] **6. Launch CV Pipeline (`/processing`):** Verify detector (`yolo26m.pt`) and `bpbreid_swin6_candidate`, acknowledge `NEEDS_OPERATOR_REVIEW` warnings if present, click **Run CV Pipeline**, and wait for `completed`.
- [ ] **7. Generate Identity Evidence & Verify (`/review`):** Click **Extract Crops & Candidates**, compare `early`/`middle`/`late` crops against suitable references, and record `Confirm` / `Reject` / `Manual Assign` / `Mark Unknown` decisions cleanly.
- [ ] **8. Inspect Analytics (`/analysis`):** Review verified `Observed Player Duration`, `First-to-Last Span`, team coverage, timeline bins, and Stage 1–9 metrics alongside `metric_integrity` boundaries.

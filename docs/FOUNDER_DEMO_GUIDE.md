# SportsAlgo — Local System Architecture & Founder Demonstration Guide

**Branch:** `semiautomated-workflow`  
**Core Product Principle:** *AI proposes. Evidence supports. Humans verify. The system records.*

---

## 1. Verified Local Architecture

SportsAlgo operates as a **local-first, zero-database, single-node** football video analytics and human-assisted player identity platform:

- **Frontend (`frontend/`):** React 19 + TypeScript + Vite SPA serving Overview Dashboard, Match Catalogue, Match Creation, Match Detail Hub, Reference Library, Input Intelligence, Video & Processing Config, Team Roster, Analysis Workspace, Human Identity Review, and Pipeline Registry.
- **FastAPI Backend (`src/server.py`, `src/api_router.py`):** Exposes `/api/*` REST routes for matches, file uploads, preprocessing analysis, CV job submission/polling/events/manifests, team/player rosters, crop & reference inspection, human review lifecycle actions, and player analytics.
- **Local Persistence (`src/storage/`):** `LocalStorageService` persists versioned JSON manifests, append-only JSONL event/audit logs, video uploads, reference photos, and Parquet/NPZ artifacts under `SPORTSALGO_DATA_ROOT` (defaults to `data/sportsalgo_local/`) using atomic writes, identifier validation, and path traversal confinement.
- **Match Input Intelligence (`src/preprocessing/`):** Inspects video readability/FPS/frames, samples frames + contact sheet, validates reference image magic bytes/sharpness/duplicates, validates operator notes/knowledge, computes `ReadinessState`, and detects stale snapshots before GPU dispatch.
- **CV Execution Engine (`src/pipeline/` & `src/exp_det_track/`):** Bounded single-GPU subprocess runner (`PipelineRunner`, `max_workers=1`) executing the 9-stage modular pipeline (`YOLO` detection -> `NMS` -> `Swin6 BPBReID` embeddings -> Forward & Backward `Deep-EIoU` -> Track Merge -> `AFLink` stitching -> Backfill -> `GSI` smoothing -> Final Emit) inside isolated `outputs/<JOB_ID>/` directories with real-time event streaming and Parquet evaluation.
- **Identity & Analytics (`src/identity/`):** Builds match-scoped team/player rosters (`RosterManager`), tracklet summaries & aggregated Swin6 features (`tracklet_layer.py`), temporally spaced crops (`tracklet_crops.py`), Swin6 player reference features (`reference_index.py`), uncalibrated candidate ranking (`candidate_ranker.py`), non-destructive human review audit history (`human_review.py`), and set-union player analytics (`player_analytics.py`).

---

## 2. Environment Requirements

- **OS:** Windows (verified on Windows 11 with PowerShell)
- **Python Environment:** `.venv_sportsalgo` (`Python 3.11.9`) containing PyTorch (CUDA), `ultralytics`, `timm`, `prtreid`, `scipy`, `opencv-python`, `pandas`, `pyarrow`, `fastapi`, `uvicorn`
- **Node.js / npm:** `Node v22.19.0`, `npm 11.11.0`
- **GPU Verified Local Target:** NVIDIA GeForce RTX 4060 Laptop GPU (`8.0 GB` VRAM, CUDA available; 8 GB hardware profile auto-configures `VRAM_CAP_GB=7.5`, `VRAM_SAFETY_MARGIN_GB=0.75`, `DETECT_BATCH_SIZE=4`, `REID_BATCH_SIZE=16`, `REID_USE_FP16=True`, `CONCURRENT_TRACKER_PASSES=False`)
- **Required Verified Checkpoints on Disk:**
  - Detector (one verified local default): `Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt` (also discovered: `yolo11m.pt`, `yolov8m.pt`, `yolov8n.pt`)
  - Swin6 Re-ID: `models/reid/swin6_from_test2_220294995.pth.tar` (`bpbreid_swin6_candidate`) + HRNet pretrained weights in `models/reid/`

---

## 3. Startup Commands

Always launch the backend with a **single Uvicorn worker** (`--workers 1`) so `LocalStorageService` RLock coordination and the bounded single-GPU `PipelineRunner` queue remain thread-safe.

### Backend (FastAPI API Server on Port 8000)
```powershell
.\.venv_sportsalgo\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --workers 1
```

### Frontend Development Server (Recommended UI Entry on Port 5173)
```powershell
cd frontend
npm install   # first time only
npm run dev -- --host 127.0.0.1 --port 5173
```
Open: `http://127.0.0.1:5173/` (Vite proxies `/api` requests automatically to `http://127.0.0.1:8000`).

### Frontend Built Production Bundle Preview (Port 4173)
```powershell
cd frontend
npm run build
npm run preview -- --host 127.0.0.1 --port 4173
```
Open: `http://127.0.0.1:4173/` (`vite.config.ts` proxies `/api` on preview as well).

*(Note: FastAPI also mounts static files at `/app` when `frontend/dist/` exists, but React Router uses root paths; use Vite `:5173` or `:4173` for SPA navigation.)*

---

## 4. Recommended Founder Demonstration Workflow

A reproducible demonstration workspace (`match_a2cb3684`, *"Founder Demo — Daylight Match (150f)"*) is persisted under `data/sportsalgo_local/`. To demonstrate live or on a new match:

1. **Create Match (`/matches/new`):** Enter match name, date, Team A / Team B, Competition Format (`League`, `Casual`, etc.), and Identification Conditions (`Standard Jerseys`, `Training Bibs`, `Mixed Equipment`, `No Standard Kit`, `Unknown`).
2. **Upload References (`/matches/:id/reference-library`) *(optional)*:** Upload team kits, training bibs, or individual player photos (`PNG`/`JPG`/`WEBP`).
3. **Register Roster (`/matches/:id/roster`) *(optional)*:** Create/review players under Team A and Team B, enter optional jersey numbers (duplicate numbers flag conflict warnings automatically), and link player photos.
4. **Upload Match Video & Run Input Analysis (`/matches/:id/processing` & `/matches/:id/input-analysis`):** Upload MP4/MOV video, trigger **Input Analysis**, inspect sampled frames, contact sheet, and readiness badge (`READY`, `PARTIALLY_READY`, `NEEDS_OPERATOR_REVIEW`, `BLOCKED`).
5. **Run CV Pipeline (`/matches/:id/processing`):** Select `deep_eiou_swin6` (with `yolo26m.pt` + `bpbreid_swin6_candidate`), confirm readiness warnings if any, click **Run CV Pipeline**, and monitor real stage events and live logs until `Completed`.
6. **Generate Identity Evidence & Review (`/matches/:id/review`):** Click **Extract Crops & Candidates**, inspect extracted `early` / `middle` / `late` tracklet crops side-by-side against player references and uncalibrated similarity evidence, then **Confirm**, **Reject**, **Assign Roster Player**, **Mark Unknown**, or **Defer**. Multi-tracklet continuation per player is supported; temporal overlaps are flagged/guarded cleanly.
7. **Inspect Player Analytics (`/matches/:id/analysis`):** View verified `Observed Player Duration` (frame-union deduplicated) separately from `First-to-Last Span`, team coverage, visibility timeline, and Stage 1–9 tracking metrics.

---

## 5. Known Limitations & Safety Boundaries

- **No Ground-Truth Accuracy Metrics:** No annotated ground-truth dataset ships in this repository; `IDF1`, `HOTA`, `AssA`, `IDSW`, and calibrated identity accuracy are not computed.
- **Uncalibrated Candidate Similarity:** `MatchCalibrator` remains unfitted (`NOT_CALIBRATED`) and global tracklet reconciliation remains in `SHADOW_MODE`. Candidate confirmation never happens automatically.
- **Same-Kit Conditions:** Under `Standard Jerseys`, teammates wear matching shirts; `JERSEY_MODE=True` disables automatic appearance-based track linking, and Swin6 proposals require operator verification.
- **Unsuitable Reference Types:** Face close-ups and team/kit photos are excluded from Swin6 player body embeddings (`body-only` model); jersey-number OCR is not implemented.
- **Analytics Scope:** `Observed Player Duration` counts only unique frames where tracking detected the player (`unique_frames / verified_fps`); total pitch time, substitutions, distance covered, and speed are unsupported without pitch homography and match event logs.
- **Deployment Scope:** Intended for single-operator local use (`--workers 1`). Enterprise authentication / multi-user RBAC is not implemented.

---

## 6. Troubleshooting

| Issue | Cause & Fix |
|---|---|
| `No module named 'prtreid'` in CV worker | Ensure Uvicorn runs via `.\.venv_sportsalgo\Scripts\python.exe` (`_resolve_worker_python()` also auto-selects `.venv_sportsalgo` if present). |
| `models/yolo26l.pt` missing notice | `src/config.py` defaults to `yolo26l.pt`, which is absent locally; the UI/API explicitly selects verified `yolo26m.pt` without failing unless an explicit missing path is requested. |
| `HTTP 400 / 409` on `POST /process` | Input Analysis was not run yet (`400`), inputs changed after analysis (`STALE` `409`), video is unreadable (`BLOCKED` `400`), or warnings need `"Acknowledge Input Warnings"` checked (`400`). |
| `409 Conflict` when assigning identity | A tracklet already has a confirmed/manual assignment (use **Reassign Identity**) or overlaps frames with another tracklet assigned to the same player (verify & check **Acknowledge temporal overlap**). |
| VRAM exhaustion on 8 GB GPU | Never run two GPU jobs simultaneously (`PipelineRunner` enforces `max_workers=1`) and keep `--workers 1` on Uvicorn. |

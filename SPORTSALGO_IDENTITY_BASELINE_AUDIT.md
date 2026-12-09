# SportsAlgo — Baseline Audit, Track Count Reconciliation & Identity Workflow Diagnostics (Prompt 01)

**Audit Type:** Strictly Read-Only Baseline Technical Audit  
**Repository:** `football_vision_worktree`  
**Branch / HEAD:** `semiautomated-workflow` (`a5fa78f952ae280dfebdf9d55088dca4b418741c`)  
**Evidence Policy:** All claims cite exact source files, functions/classes/endpoints, config snapshots, logs, or directly computed in-memory Parquet statistics (`VERIFIED`, `PARTIALLY_VERIFIED`, `UNVERIFIED`, `NOT_IMPLEMENTED`). No source files, manifests, Parquets, NPZs, crops, or reviews were altered.

---

## 1. Executive Summary

This audit establishes the exact baseline behavior of the SportsAlgo Semi-Automated Football Video Analysis System prior to implementing multi-layer player memory, track lineage, or long-gap re-identification improvements.

Five primary root causes explain all reported anomalies:

1. **Frontend (`513`) vs. Earlier Report (`237`) Discrepancy (`VERIFIED`):** Both runs processed the exact same `9,049`-frame `Video_Jersey_Night.mp4` (`sha256: 2a2ae97bd0101aca1d578323c840847233316a48f6bd89e4afca595eb9e270cb`), but they are **two separate runs ~25 days apart with different detectors and opposite Stage 6 settings**:
   - **Observation A (`match_5a8abb57` / `job_6fb903d0`, `2026-12-06`):** Ran `yolo26m.pt` (`85,857` raw detections) under `player_identification_conditions="Standard Jerseys"`, which forced `JERSEY_MODE=True` and disabled Stage 6 appearance linking and GAEC Multicut (`1,084 -> 513` via geometric AFLink only).
   - **Observation B (`DeepEIoU_Jersey_Bibs_Run_20261111_193000` / `Video_Jersey_Night`, `2026-11-11`, commit `08e486f`):** Ran `yolov8m.pt` (`85,244` raw detections) with **`JERSEY_MODE=False`, `AFLINK_APP_LEAD_ENABLED=True`, and `STAGE6_MULTICUT_ENABLED=True`**, collapsing `1,096` merged tracks -> `734` (geometric AFLink) -> `237` (GAEC Multicut contracted `497` edges on uniform-jersey players, merging up to `52` tracklets into a single ID such as `track_id=8`).
2. **Frontend Empty Review/Tracklet Table (`513` Count vs. "No tracklets available", `VERIFIED`):** `AnalysisWorkspacePage.tsx` reads `513` from `GET /api/matches/{match_id}/analysis` (which reads `tracking_metrics.json` / `stage_9_final.parquet`), while its table reads `GET /api/matches/{match_id}/tracklets`. Because `POST /api/matches/{match_id}/identity/generate` has not been executed for `job_6fb903d0`, `outputs/job_6fb903d0/identity/tracklets_index.json` does not exist; `list_enriched_tracklets_for_job()` returns `{"initialized": False, "tracklets": [], "total": 0}`, and `AnalysisWorkspacePage.tsx` renders `"No tracklets available matching current filters."` instead of checking `initialized`. Even after initialization, `GET /api/matches/{match_id}/tracklets` defaults to `limit=50` (truncating `513 -> 50`) and `AnalysisWorkspacePage.tsx` filters on `human_review_status` (`pending`/`confirm`) rather than `lifecycle_state`.
3. **Stage 5 & Stage 6 Track Lineage & Silent Multicut Collisions (`VERIFIED`):** Neither Stage 5 nor Stage 6 writes persistent `source -> target` lineage or reversible merge provenance by default (`LEVER_LOG_ENABLED=False`). In Observation B, GAEC Multicut (`NEG_GRAPH_MIN_OVERLAP=3`) merged tracklets sharing `1..3` overlapping frames, introducing `101` duplicate `(track_id, frame_id)` rows in `stage_6_tracks_stitched.parquet` that persisted through Stage 7 (`90,801` rows) before Stage 8 (`gsi.py`) collapsed them back to `90,700` (`-101` genuine observations).
4. **Swin6 Visibility Head & Long-Gap Re-ID (`VERIFIED`):** In **100% of valid Swin6 detections** in both runs (`81,691/81,691` in Obs A; `80,666/80,666` in Obs B), `part_visibility` is `[0., 0., 0., 0., 0., 0.]`, forcing masked cosine comparison to abstain (`NaN`) unless unweighted `unmasked_fallback` runs. Under `Standard Jerseys`, `JERSEY_MODE=True` blocks online/Stage-6 appearance linking, bounding tracking continuity to `max_age=20` frames (`0.67s`) and geometric AFLink `max_gap=60` frames (`2.0s`) — `15s–30s` (`450–900` frames) re-identification is unsupported.
5. **Pre-Knowledge, Memory & Ground Truth (`VERIFIED`):** Research-branch `IdentityMemoryBank` (`src/exp_det_track/postprocess/identity_memory.py`) is **never imported or called** by the production pipeline (`run.py`, `src/pipeline/`, or `src/identity/`). No ground-truth identity labels exist (`REID_ACCURACY = NOT_MEASURED`).

---

## 2. Repository and Git Baseline

Observed via `git status --short --branch` and `git log -5 --oneline --decorate` before any inspection:

- **Active Branch:** `semiautomated-workflow` tracking `origin/semiautomated-workflow`
- **HEAD Commit:** `a5fa78f` (*"Improve Semi-automated Workflow"*)
- **Preceding Checkpoint:** `a5c9178` (*"feat: checkpoint SportsAlgo semi-automated workflow"*)
- **Remote `main` Baseline:** `8a1ff8f` (*"Merge pull request #3 from RutuRaj-1/frontend"*)
- **Pre-existing Working Tree Modification (preserved untouched):** `M README.md`
- **Ignored Local Match State (`data/sportsalgo_local/`):** Contains active match `match_5a8abb57` (*"Night Jersey Video Analysis Trial"*) plus archived `.trash/match_a2cb3684_*`.
- **Files Modified by This Audit:** Only this report (`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`) was added (verified non-existent via `Test-Path` prior to creation). Zero source files, configs, manifests, Parquets, NPZs, or reviews were edited.

---

## 3. Actual Frontend-to-Backend Architecture

| Stage / Flow | Frontend Trigger (`frontend/src/`) | API Endpoint (`src/api_router.py`) | Backend Implementation | Storage Artifact | Status |
|---|---|---|---|---|---|
| **Match Creation** | `MatchCreatePage.tsx` -> `createMatch()` | `POST /api/matches` | `LocalStorageService.create_match()` | `matches/<id>/match.json` | `VERIFIED` |
| **References Upload** | `ReferenceLibraryPage.tsx` -> `uploadReferenceImage()` | `POST /api/matches/{id}/reference-images` | `LocalStorageService.save_reference_image()` | `references/{team_a,kits,players,...}/` + `manifest.json` | `VERIFIED` |
| **Roster Management** | `RosterPage.tsx` | `POST /api/matches/{id}/teams`, `/players` | `RosterManager` (`src/identity/roster_manager.py`) | `roster/roster.json`, `teams/*.json`, `players/*.json` | `VERIFIED` |
| **Video Upload** | `VideoProcessingPage.tsx` | `POST /api/matches/{id}/video` | `LocalStorageService.save_video_upload()` | `input/video/original_video.mp4` + `video_metadata.json` | `VERIFIED` |
| **Input Intelligence** | `InputAnalysisPage.tsx` | `POST /api/matches/{id}/input-analysis` | `InputRunner` -> `InputAnalyzer` (`src/preprocessing/`) | `preprocessing/runs/<ana_id>/input_analysis.json` | `VERIFIED` |
| **CV Job Dispatch** | `VideoProcessingPage.tsx` -> `startMatchProcessing()` | `POST /api/matches/{id}/process` | `build_effective_job_config()` -> `PipelineRunner.submit_cv_job()` (`max_workers=1`) | `jobs/<job_id>/job.json`, `events.jsonl` | `VERIFIED` |
| **CV Subprocess** | Background worker | *(subprocess)* | `worker_entry.py` -> `run_pipeline()` (`src/exp_det_track/run.py`) -> `evaluate_tracking_outputs()` | `outputs/<job_id>/stage_*.parquet`, `effective_config.json`, `tracking_metrics.json`, `pipeline_manifest.json` | `VERIFIED` |
| **Analysis Summary** | `AnalysisWorkspacePage.tsx` -> `fetchAnalysisSummary()` | `GET /api/matches/{id}/analysis` | `get_match_analysis()` reads `tracking_metrics.json` / `stage_9_final.parquet` | JSON summary (`513` tracklets) | `VERIFIED` |
| **Identity Generation** | `HumanReviewPage.tsx` -> `generateMatchIdentity()` | `POST /api/matches/{id}/identity/generate` | `run_identity_generation()` (`src/identity/workflow.py`) | `outputs/<job_id>/identity/*` | `VERIFIED` |
| **Tracklets Table** | `AnalysisWorkspacePage.tsx` & `HumanReviewPage.tsx` -> `fetchTracklets()` | `GET /api/matches/{id}/tracklets` | `list_match_tracklets()` -> `list_enriched_tracklets_for_job()` | Reads `identity/tracklets_index.json` (`initialized: false` if missing) | `VERIFIED` |
| **Human Review** | `HumanReviewPage.tsx` -> `submitIdentityReview()` | `POST /api/matches/{id}/reviews` | `submit_identity_decision()` (`src/identity/human_review.py`) | `identity/review_results/decisions.json` + `reviews/audit_history.jsonl` | `VERIFIED` |
| **Player Analytics** | `AnalysisWorkspacePage.tsx` -> `fetchPlayerAnalytics()` | `GET /api/matches/{id}/player-analytics` | `compute_player_analytics()` (`src/identity/player_analytics.py`) | `identity/analytics/player_analytics.json` | `VERIFIED` |

---

## 4. Existing Nine-Stage Pipeline and Artifact Map

Verified across `src/exp_det_track/run.py` and actual Parquet column schemas inside `outputs/job_6fb903d0/` (`Obs A`) and `Video_Jersey_Night/pipeline/` (`Obs B`):

| Stage | Module | Exact Parquet Output | Verified Parquet Columns | Key Behavior Verified in Source |
|---|---|---|---|---|
| **1** | `stage_1_detect.py` | `stage_1_detections.parquet` | `['frame_id', 'det_idx', 'x1', 'y1', 'x2', 'y2', 'conf']` | Prefetched batched Ultralytics YOLO (`classes=[0]`, `IMG_SIZE=1920`) |
| **2** | `stage_2_nms.py` | `stage_2_nms_detections.parquet` | `['frame_id', 'det_idx', 'x1', 'y1', 'x2', 'y2', 'conf', 'nms_kept']` | `torchvision.ops.nms()` per frame (`NMS_IOU_THRESH=0.50`) |
| **2b** | `stage_2b_embed.py` | `stage_2b_embeddings.parquet` | `['frame_id', 'det_idx', 'embedding', 'part_visibility', 'embed_valid', 'embed_skip_reason']` | Swin-B BPBReID (`3072`-d `float16`, `REID_MIN_BBOX_H=96`), frees VRAM before Stage 3 |
| **3** | `stage_3_track_forward.py` | `stage_3_tracks_forward.parquet` | `['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'src_det_idx']` | Forward `DeepEIoUTracker` (IDs `1..`), ORB-GMC inactive |
| **4** | `stage_4_track_backward.py` | `stage_4_tracks_backward.parquet` | `['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'src_det_idx']` | Reversed frames `N-1..0`, `TRACK_ID_OFFSET=100001` |
| **5** | `stage_5_merge_tracks.py` | `stage_5_tracks_merged.parquet` | `['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'box_source', 'src_det_idx']` | Hungarian IoU merge + `ORPHAN_ID_START=200001` + S1 `_dedup_assignments` |
| **6** | `stage_6_aflink.py` | `stage_6_tracks_stitched.parquet` | `['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'box_source', 'src_det_idx']` | Geometric AFLink + condition-gated Swin6 veto/lead/GAEC Multicut |
| **7** | `stage_7_backfill.py` | `stage_7_tracks_backfilled.parquet` | Stage 6 cols + `is_synthetic` *(verified via Parquet read)* | Interp + Kalman gap filling (`<= BACKFILL_MAX_GAP_FRAMES=60`) |
| **8** | `stage_8_smooth.py` | `stage_8_tracks_smoothed.parquet` | Stage 7 cols | StrongSORT GSI (`tau=10`) preserving `conf` & `is_synthetic` |
| **9** | `stage_9_emit.py` | `stage_9_final.parquet` | `['frame_id', 'track_id', 'x1', 'y1', 'x2', 'y2', 'conf', 'box_source', 'is_synthetic', 'track_confidence', 'src_det_idx']` | Original-row-weighted `track_confidence` + 5 integrity gates |

*(Optional CLI stages `stage_5b_embed.py` and `stage_5c_split.py` were skipped in both runs; `STAGE5_SPLIT_ENABLED=False`, `REID_EMBED_MODE="all"`.)*

---

## 5. Frontend and Backend Result Reconciliation (Phase B)

Both reported results originate from **identical input video bytes** (`Video_Jersey_Night.mp4`, `9,049` frames, `30.0 fps`, `1920x1080`, `301.63s`, `336,310,980` bytes), executed as **two separate runs under different commits, detectors, and Stage 6 flags**:

| Field | Frontend Observation A (`match_5a8abb57` / `job_6fb903d0`) | Backend Observation B (`Video_Jersey_Night`) | Verified Explanation (`VERIFIED`) |
|---|---|---|---|
| **Run Location** | `data/sportsalgo_local/matches/match_5a8abb57/outputs/job_6fb903d0` | `Video Testing (Jersey and Bibs)/Outputs/DeepEIoU_Jersey_Bibs_Run_20261111_193000/Video_Jersey_Night` | Separate UI-launched job (`Dec 6`) vs. batch experiment (`Nov 11`) |
| **Timestamp** | `2026-12-06T13:59:37+00:00` | `2026-11-11 22:33:47` (`Video_Jersey_Night_RESULTS.md`: `20:33:42`) | 25 days apart on different code baselines |
| **Video Checksum (SHA-256)** | `2a2ae97bd0101aca1d578323c840847233316a48f6bd89e4afca595eb9e270cb` | `2a2ae97bd0101aca1d578323c840847233316a48f6bd89e4afca595eb9e270cb` | Exact byte-identical input video (`9,049` frames @ `30.0 fps`) |
| **Job ID / Seq ID** | `job_6fb903d0` (`match_5a8abb57`) | `DeepEIoU_Jersey_Bibs_Run_20261111_193000` (`video_jersey_night`) | Two distinct executions |
| **Git Commit** | `a5c9178` / `semiautomated-workflow` *(local runtime commit inferred from manifest timestamp vs git log; commit SHA not stored inside `job.json`)* | `08e486ffdffa946f874f9344c2bd9b30cde05844` (`exp/05-deep-eiou-reliable-reid`) | Recorded explicitly in `master_manifest.json` for Obs B; absent in Obs A schema |
| **Detector Checkpoint** | `Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt` (`sha256: 401cea9a...745d0b7`) | `yolov8m.pt` (`sha256: 5d4a90cd...6efe4fe5`) | **Cause 1 of raw detection divergence (`85,857` vs `85,244`)** and upstream track divergence (`805/802` vs `822/818`) |
| **Swin6 Checkpoint** | `models/reid/swin6_from_test2_220294995.pth.tar` (`sha256: ed8820fe...33902b0`) | `models/reid/swin6_from_test2_220294995.pth.tar` (`sha256: ed8820fe...33902b0`) | Identical Swin6 weights; crop counts differ due to different detector boxes (`81,691` vs `80,666` valid `>=96px`) |
| **Effective Config** | `effective_config.json`: `JERSEY_MODE=True`, `REID_APP_CONSUMER_ENABLED=False`, `AFLINK_APP_LEAD_ENABLED=False`, `STAGE6_MULTICUT_ENABLED=False`, `aflink_gap=60` | `resolved_config.json` **misstates** `stage_5_merge.iou=0.5`, `aflink.max_gap=30`; `pipeline_execution.log` proves runtime used `merge_iou=0.25`, `max_gap=60`, **`JERSEY_MODE=False`, `REID_APP_CONSUMER=True`, `AFLINK_APP_LEAD=True`, `STAGE6_MULTICUT=True`** | **Primary cause of `513` vs `237`:** `profile_resolver.py` enforced `JERSEY_MODE=True` in Dec 6; Nov 11 ran with `JERSEY_MODE=False` + GAEC Multicut (`497` contracted merges) |
| **Stage 3 unique IDs** | `805` | `822` | Forward Deep-EIoU (`yolo26m` vs `yolov8m`) |
| **Stage 4 unique IDs** | `802` | `818` | Backward Deep-EIoU (`yolo26m` vs `yolov8m`) |
| **Stage 5 unique IDs** | `1,084` | `1,096` | Fwd/bwd merge + S1 dedup |
| **Stage 6 unique IDs** | `513` | `237` *(1096 -> 734 geom AFLink -> 734 app-lead -> 237 Multicut)* | Obs A geometric-only (`-52.68%`); Obs B Multicut collapsed `497` uniform-jersey track clusters |
| **Stage 9 unique IDs** | `513` | `237` | Unchanged from Stage 6 |
| **Final track rows** | `91,302` | `90,700` *(90,801 in Stage 7 minus 101 duplicate rows collapsed in Stage 8)* | Obs B Stage 6 `dup_tf=101` caused by `NEG_GRAPH_MIN_OVERLAP=3` Multicut overlap |
| **Genuine rows** | `82,803` | `81,595` *(81,696 in Stage 5/6/7 minus 101 Stage-8 deduped rows)* | Same reason as above |
| **Synthetic rows** | `8,499` (`9.31%`, all `kalman`) | `9,105` | Stage 7 backfilled gaps `<= 60` frames across stitched tracks |

> [!WARNING]
> **Documentation Mismatch in Observation B (`VERIFIED`):** `Video_Jersey_Night/configuration/resolved_config.json` and `Video_Jersey_Night_RESULTS.md` state `MERGE_IOU_THRESH = 0.50` and `Stage 6 AFLink max_gap = 30`, whereas `Video_Jersey_Night/logs/pipeline_execution.log` lines 503 and 1359–10189 prove the run actually executed with `merge_iou_thresh=0.25`, `max_gap=60`, `JERSEY_MODE=False`, `AFLINK_APP_LEAD_ENABLED=True`, and `STAGE6_MULTICUT_ENABLED=True`.

---

## 6. Unique Track ID Count Analysis (Phase C)

All counts computed in memory directly from the Parquet artifacts on disk (`fps = 30.0`, frame range `[0, 9048]`):

### Observation A (`match_5a8abb57` / `job_6fb903d0`)

| Stage | Rows | Unique Frames | Min..Max Frame | Dets / Unique Track IDs | Genuine / Synthetic | Length (min / med / mean / p90 / max fr) | Duration (med / mean / max s) | `<5fr` / `<10fr` | Trks w/ Gaps (`Gap Events` / `Gap Frames`) | Tracks w/ Valid Swin6 Emb |
|---|---:|---:|---|---:|---:|---|---|---:|---|---:|
| **Stage 1** | 85,857 | 9,049 | `0..9048` | `85,857` dets / `N/A` | `85,857 / 0` | — | — | — | — | — |
| **Stage 2** | 85,857 | 9,049 | `0..9048` | `85,857` kept / `N/A` | `85,857 / 0` | — | — | — | — | — |
| **Stage 2b** | 85,857 | 9,049 | `0..9048` | `81,691` valid / `4,166` skipped | — | — | — | — | — | — |
| **Stage 3 (Fwd)** | 79,971 | 9,045 | `2..9048` | `805` tracks | `79,971 / 0` | `1 / 18.0 / 99.34 / 293.6 / 1781` | `0.60 / 3.31 / 59.37` | `232 / 325` | `276` (`554` / `3,628`) | `767 / 805` (`38` starved) |
| **Stage 4 (Bwd)** | 80,331 | 9,045 | `0..9046` | `802` tracks | `80,331 / 0` | `1 / 20.0 / 100.16 / 317.5 / 1163` | `0.67 / 3.34 / 38.77` | `218 / 302` | `282` (`540` / `3,580`) | `767 / 802` (`35` starved) |
| **Stage 5 (Merge)** | 82,803 | 9,049 | `0..9048` | `1,084` (`805` fwd + `279` orphan) | `82,803 / 0` | `1 / 9.0 / 76.39 / 235.8 / 1787` | `0.30 / 2.55 / 59.57` | `408 / 550` | `373` (`964` / `11,288`) | `1,023 / 1,084` (`61` starved) |
| **Stage 6 (Stitch)** | 82,803 | 9,049 | `0..9048` | `513` (`476` fwd + `37` orphan) | `82,803 / 0` | `1 / 57.0 / 161.41 / 460.8 / 1832` | `1.90 / 5.38 / 61.07` | `51 / 107` | `355` (`1,181` / `13,133`) | `496 / 513` (`17` starved) |
| **Stage 7 (Backfill)** | 91,302 | 9,049 | `0..9048` | `513` tracks | `82,803 / 8,499` | `1 / 66.0 / 177.98 / 496.6 / 1978` | `2.20 / 5.93 / 65.93` | `37 / 72` | `22` (`29` / `4,634`) | *(same 496/513 genuine)* |
| **Stage 8 (GSI)** | 91,302 | 9,049 | `0..9048` | `513` tracks | `82,803 / 8,499` | `1 / 66.0 / 177.98 / 496.6 / 1978` | `2.20 / 5.93 / 65.93` | `37 / 72` | `22` (`29` / `4,634`) | *(same 496/513 genuine)* |
| **Stage 9 (Final)** | 91,302 | 9,049 | `0..9048` | `513` tracks | `82,803 / 8,499` | `1 / 66.0 / 177.98 / 496.6 / 1978` | `2.20 / 5.93 / 65.93` | `37 / 72` | `22` (`29` / `4,634`) | `496 / 513` (`17` starved) |

### Observation B (`Video_Jersey_Night` / `DeepEIoU_Jersey_Bibs_Run_20261111_193000`)

| Stage | Rows | Unique Frames | Min..Max Frame | Dets / Unique Track IDs | Genuine / Synthetic | Length (min / med / mean / p90 / max fr) | Duration (med / mean / max s) | `<5fr` / `<10fr` | Trks w/ Gaps (`Gap Events` / `Gap Frames`) | Tracks w/ Valid Swin6 Emb |
|---|---:|---:|---|---:|---:|---|---|---:|---|---:|
| **Stage 1** | 85,244 | 9,049 | `0..9048` | `85,244` dets / `N/A` | `85,244 / 0` | — | — | — | — | — |
| **Stage 2** | 85,244 | 9,049 | `0..9048` | `85,244` kept / `N/A` | `85,244 / 0` | — | — | — | — | — |
| **Stage 2b** | 85,244 | 9,049 | `0..9048` | `80,666` valid / `4,578` skipped | — | — | — | — | — | — |
| **Stage 3 (Fwd)** | 79,250 | 9,043 | `2..9048` | `822` tracks | `79,250 / 0` | `1 / 17.5 / 96.41 / 277.9 / 1120` | `0.58 / 3.21 / 37.33` | `242 / 337` | `277` (`534` / `3,564`) | `776 / 822` (`46` starved) |
| **Stage 4 (Bwd)** | 79,369 | 9,045 | `0..9046` | `818` tracks | `79,369 / 0` | `1 / 17.5 / 97.03 / 298.0 / 1121` | `0.58 / 3.23 / 37.37` | `231 / 322` | `292` (`545` / `3,768`) | `776 / 818` (`42` starved) |
| **Stage 5 (Merge)** | 81,696 | 9,049 | `0..9048` | `1,096` (`822` fwd + `274` orphan) | `81,696 / 0` | `1 / 9.0 / 74.54 / 222.5 / 1123` | `0.30 / 2.48 / 37.43` | `418 / 571` | `374` (`993` / `10,459`) | `1,023 / 1,096` (`73` starved) |
| **Stage 6 (Stitch)** | 81,696 *(dup_tf=101)* | 9,049 | `0..9048` | `237` (`200` fwd + `37` orphan) | `81,696 / 0` | `1 / 12.0 / 344.71 / 907.6 / 5383` | `0.40 / 11.49 / 179.43` | `57 / 108` | `128` (`1,448` / `178,916`) | `221 / 237` (`16` starved) |
| **Stage 7 (Backfill)** | 90,801 *(dup_tf=101)* | 9,049 | `0..9048` | `237` tracks | `81,696 / 9,105` | `1 / 16.0 / 383.13 / 990.0 / 6017` | `0.53 / 12.77 / 200.57` | `53 / 91` | `43` (`260` / `169,811`) | *(same 221/237)* |
| **Stage 8 (GSI)** | 90,700 | 9,049 | `0..9048` | `237` tracks | `81,595 / 9,105` | `1 / 16.0 / 382.70 / 990.0 / 6006` | `0.53 / 12.76 / 200.20` | `53 / 91` | `43` (`260` / `169,811`) | *(same 221/237)* |
| **Stage 9 (Final)** | 90,700 | 9,049 | `0..9048` | `237` tracks | `81,595 / 9,105` | `1 / 16.0 / 382.70 / 990.0 / 6006` | `0.53 / 12.76 / 200.20` | `53 / 91` | `43` (`260` / `169,811`) | `221 / 237` (`16` starved) |

### Explicit Reduction Calculations (`reduction_pct = ((before - after) / before) * 100`)

- **Direction Separation Note:** Stage 3 (`1..`) and Stage 4 (`100001..`) are two parallel views of the *same* detections (never summed as `805 + 802` true players). Stage 5 combines them into a single namespace (`805` fwd/merged + orphans `>=200001`), increasing track count vs. `max(Stage3, Stage4)` because unmatched backward fragments become new orphan tracks (before S1 dedup drops zero-frame orphans):
  - **Obs A Stage 5 vs. Stage 3:** `((805 - 1084) / 805) * 100 = -34.66%` (expansion by `+279` orphan IDs; `20` zeroed orphans dropped by `_dedup_assignments`).
  - **Obs A Stage 6 (Geometric AFLink) vs. Stage 5:** `((1084 - 513) / 1084) * 100 = 52.68%` reduction (`571` links accepted out of `1,093` candidates).
  - **Obs B Stage 6 Total vs. Stage 5:** `((1096 - 237) / 1096) * 100 = 78.38%` reduction — decomposed into:
    - Geometric AFLink pass: `((1096 - 734) / 1096) * 100 = 33.03%` (`362` accepted, `550` app-vetoed).
    - Appearance-led AFLink pass (`G1 arm-4b`): `0.00%` (`734 -> 734`, `0` eligible / `7,120` abstain).
    - GAEC Multicut (`MULTICUT_FLOOR=0.95`, unmasked fallback): `((734 - 237) / 734) * 100 = 67.71%` (`497` clusters merged).
- **Canonical Player Identity Count:** `UNVERIFIED` / `NOT_MEASURED` (`0` human confirmations on `match_5a8abb57`; no GT identities in repo).

---

## 7. Stage 5 and Stage 6 Merge Mechanics

Verified from `src/exp_det_track/stage_5_merge_tracks.py`, `src/exp_det_track/stage_6_aflink.py`, `src/exp_det_track/postprocess/aflink.py`, `src/exp_det_track/postprocess/multicut.py`, and `src/exp_det_track/tracker/neg_graph.py`:

| Audit Question | Verified Code Behavior (`VERIFIED`) |
|---|---|
| **1. How fwd & bwd tracks are associated (`Stage 5`)** | `linear_sum_assignment(cost_matrix)` maximizes mean bounding-box IoU over overlapping frames where overlap ratio `>= MERGE_MIN_OVERLAP_RATIO` (`0.30`) and accepts pairs with `mean_iou >= MERGE_IOU_THRESH` (`0.25`) (`stage_5_merge_tracks.py:419-455`). |
| **2. Does Hungarian produce an explicit source->dest map?** | Only transiently in local memory (`accepted_pairs`, logged as text lines `[Stage 5] Match accepted: fwd_id=... bwd_id=...`); **no structured mapping file is saved**. |
| **3. How unmatched backward trajectories are represented** | Assigned sequentially from `ORPHAN_ID_START = 200_001` upward (`stage_5_merge_tracks.py:42, 497-506`). After that, S1 `_dedup_assignments` enforces `(frame_id, src_det_idx) -> 1 track`, dropping losing duplicate boxes (which dropped `20` empty orphans in Obs A). |
| **4. How AFLink associates fragments (`Stage 6`)** | Heuristic score = mean of spatial proximity (`<= 100 px`), temporal proximity (`0 < gap <= 60` frames), and box area ratio (`0.5..2.0`); accepted greedily descending for `score >= 0.50` (`aflink.py:12-28`). |
| **5. Does Stage 6 rewrite tracking IDs?** | **Yes.** Both greedy AFLink chains and GAEC Multicut root clusters overwrite `track_id` in place (`lower track_id wins` in AFLink; cluster root wins in `multicut.py`). |
| **6. Are original source IDs retained in output?** | **No.** `stage_6_tracks_stitched.parquet` has only a single scalar `track_id` column. |
| **7. Provenance record of merged sources?** | **`NOT_IMPLEMENTED` by default.** `LEVER_LOG_ENABLED` defaults to `False` (`src/config.py:658`), and `job_config.py` does not enable it (`stage_6_aflink.py:477` skips writing any attribution JSON). Text logs capture Multicut cluster lists only if verbose logging succeeded (`pipeline_execution.log:10154-10188`). |
| **8. Are duplicates removed, renamed, or merged?** | Stage 5 `_dedup_assignments` **drops** duplicate detection rows across tracks; Stage 6 AFLink/Multicut **renames** child `track_id`s onto parent `track_id`s. In Obs B, Multicut merged overlapping clusters (`<= NEG_GRAPH_MIN_OVERLAP=3` frames), creating `101` same-`(track_id, frame_id)` collisions later removed in Stage 8! |
| **9. Is the merge operation reversible?** | **No** from the Parquets alone; once rewritten in `stage_5`/`stage_6`, parent-child clusters cannot be unmerged deterministically without re-reading Stage 3/4 Parquets and replaying logs. |
| **10. Can false merges / false splits be detected automatically?** | **False splits:** Heuristic short-tracklet/gap metrics exist in `evaluator.py`, without truth attribution. **False merges:** **`NOT_IMPLEMENTED` / `UNVERIFIED`** except zero ground-truth checks; same-kit teammates cannot be separated visually in `JERSEY_MODE=True`, and Obs B Multicut (`497` merges, `169,811` gap frames) cannot be flagged for false merges automatically. |

---

## 8. Track Lineage and Provenance Analysis

- **Exact Missing Lineage (`VERIFIED`):**
  1. `stage_3` and `stage_4` retain `src_det_idx`, allowing exact lookup back to `(frame_id, det_idx)` in `stage_2b_embeddings.parquet`.
  2. When Stage 5 `_merge_pair` combines `fwd_id` and `bwd_id` on an overlapping frame (`stage_5_merge_tracks.py:235-258`), only the winning box's `src_det_idx` is kept (no `(fwd_id, bwd_id)` column or sidecar).
  3. Stage 5 -> Stage 6 transitions lose which `>=200001` orphan IDs and forward IDs were collapsed into each surviving `track_id` (unless `LEVER_LOG_ENABLED=True` is turned on).
  4. `stage_7` introduces `src_det_idx = -1` and `is_synthetic = True` cleanly, preserving genuine detection links, while `src/identity/workflow.py` tracks only `stage_9_final.parquet` SHA-256 rather than parent-track lineage.

---

## 9. Swin6 Embedding Coverage (Phase D — Part A)

Verified directly from `stage_2b_embeddings.parquet` schemas & contents, `stage_2b_embed.py`, and `tracking_metrics.json`:

| Metric | Observation A (`job_6fb903d0`) | Observation B (`Video_Jersey_Night`) | Verification Evidence |
|---|---:|---:|---|
| **Detector & Total NMS-Kept Eligible Detections** | `85,857` (`yolo26m.pt`) | `85,244` (`yolov8m.pt`) | `stage_2_nms_detections.parquet` (`nms_kept=True`: 100%) |
| **Valid Swin6 Embeddings** | **`81,691`** (`95.15%`) | **`80,666`** (`94.63%`) | `stage_2b_embeddings.parquet` (`embed_valid == True`) |
| **Skipped Detections** | **`4,166`** (`4.85%`) | **`4,578`** (`5.37%`) | `embed_valid == False` |
| **Skip Reasons Breakdown** | `below_min_height`: `4,166` (`100%`) | `below_min_height`: `4,578` (`100%`) | `REID_MIN_BBOX_H = 96` px (`crop_oob=0`, `model_nan=0`) |
| **Embedding Shape & Precision** | `3,072`-dim (`6` parts x `512` d), `float16` | `3,072`-dim (`6` parts x `512` d), `float16` | `stage_2b_embeddings.parquet` schema |
| **Visibility Mask Shape & Values** | `(81691, 6)` — **ALL `81,691` rows are `[0, 0, 0, 0, 0, 0]` (`100.0%` all-zero)** | `(80666, 6)` — **ALL `80,666` rows are `[0, 0, 0, 0, 0, 0]` (`100.0%` all-zero)** | Directly observed via `np.vstack(part_visibility)` and `tracking_metrics.json:34` (`mean_visible_parts_on_valid: 0.0`) |
| **Similarity Fallback Behavior** | `masked_mean_cosine()` returns `NaN` (`0.0 <= 0.5`); `masked_cosine_with_unmasked_fallback()` falls back to unweighted `mean_cosine()` | Identical | `reid_appearance.py:66-100` (`APP_VIS_THRESH=0.5`) |
| **Final Stage 9 Tracklet Feature Status** | `496 / 513` (`96.69%`) have `>=1` valid Swin6 vector; `17` appearance-starved | `221 / 237` (`93.25%`) have `>=1` valid Swin6 vector; `16` appearance-starved | Verified via `(frame_id, src_det_idx)` Parquet join |

> [!CAUTION]
> **Critical Visibility Head Finding (`VERIFIED`):** Although code comments in `reid_appearance.py:69` assume *"the in-domain swin6 model has a working visibility head"*, actual artifacts from `swin6_from_test2_220294995.pth.tar` (`sha256: ed8820fe...`) emit **all-zero `[0, 0, 0, 0, 0, 0]` visibility scores on 100% of detections**. Consequently, part-visibility weighting (`aggregate_track_parts`) degrades to uniform unweighted averaging (`reid_appearance.py:50`) and `masked_mean_cosine` always abstains into `unmasked_fallback`.

---

## 10. Re-ID Accuracy and Ground-Truth Availability (Phase D — Part B)

- **`REID_ACCURACY = NOT_MEASURED`** (`VERIFIED`).
- **Repository Ground-Truth Audit (`src/exp_det_track/evaluation/ground_truth_dataset.py`, `src/exp_det_track/annotation/workbench.py`, `tests/test_*.py`):**
  - Annotation ingestion schemas (`annotation_schemas.py`), offline HTML review generator (`workbench.py`), consensus builder (`ground_truth_dataset.py`), and `MatchCalibrator` exist in code and are covered by **synthetic/mock unit tests** (`test_annotation_*.py`, `test_ground_truth_dataset.py`, `test_match_calibrator.py`, `test_identity_reconciliation.py`).
  - Zero real labeled football ground-truth datasets or per-player evaluation labels exist in the repository or inside `match_5a8abb57` (`reviews: 0`, `players: []`).
  - Both `pipeline_manifest.json` / `tracking_metrics.json` (`match_5a8abb57`) and `master_manifest.json` (`Video_Jersey_Night`) record `ground_truth_labels_available: false`.

---

## 11. Long-Gap Re-ID Capability Audit (Phase E)

Evaluated against the verified effective configuration of **`match_5a8abb57` / `job_6fb903d0`** (`effective_config.json`, `pipeline.log`) and pipeline/API code:

1. **Deep-EIoU `max_age` (`stage_3` / `stage_4` / `effective_config.json`):** `20` frames (`0.67s` @ `30 fps`). Confirmed active inside `DeepEIoUTrackerConfig(max_age=20)`.
2. **API Maximum `max_age` (`src/pipeline/job_config.py:58`):** `PipelineParametersInput.max_age` validates `[1, 240]` frames (`8.0s` @ `30 fps`), and `stage_3`/`stage_4` pass `_max_age` directly to `DeepEIoUTrackerConfig`. However, pure ExpansionIoU geometric coasting without a Kalman motion model cannot relocate a player reliably after `8s` of broadcast panning or crowding.
3. **AFLink Max Gap (`effective_config.json`):** `aflink_gap = 60` frames (`2.0s` @ `30 fps`), API range `[5, 240]`. Passed to `run_aflink(..., max_gap=60)`.
4. **AFLink Activation:** `AFLINK_ENABLED = True` (geometric AFLink ran in Stage 6, reducing `1,084 -> 513`).
5. **Jersey-Mode Setting (`profile_resolver.py:69-93`, `effective_config.json:29`):** **`JERSEY_MODE = True`** for `player_identification_conditions="Standard Jerseys"`.
6. **Swin6 Appearance Consumer (`REID_APP_CONSUMER_ENABLED`):** **`False`** (`stage_6_aflink.py` force-disabled by `JERSEY_MODE=True`).
7. **Stage 6 Multicut (`STAGE6_MULTICUT_ENABLED`):** **`False`** (`stage_6_aflink.py` force-disabled by `JERSEY_MODE=True`). *(In Nov 11 Obs B, Multicut DID run with `JERSEY_MODE=False`, linking unconstrained gaps — but with zero ground-truth safety and severe over-merging across teammates.)*
8. **Geometric-Only Night Match Association:** **Yes (`VERIFIED`)** — `job_6fb903d0` ran strictly geometric Deep-EIoU + geometric AFLink (`pipeline.log:1345-1358`).
9. **Full-Match Appearance Gallery Lookup During Tracking:** **`NOT_IMPLEMENTED`**. Deep-EIoU runs Mode A (pure ExpansionIoU, `internal_app_enabled=False`); `IdentityMemoryBank` is disconnected.
10. **Candidate Ranker Timing:** Runs **strictly post-CV** on manual trigger (`POST /api/matches/{id}/identity/generate`), matching finished tracklets against *static player reference photos only* — **not** tracklet-to-tracklet across long absences.
11. **Persistent Tracklet-to-Player Association:** Only **manually persisted** via `POST /api/matches/{id}/reviews` (`decisions.json` + `audit_history.jsonl`). Never feeds back into CV tracking or gallery prototypes for subsequent unknown tracklets.
12. **Retrieve Existing Confirmed Identity for New Tracklet After Long Absence:** **`NOT_IMPLEMENTED`**. Confirmed tracklets do not enroll tracklet crops/embeddings into a dynamic gallery to match future Tracklet B.

### Gap-Duration Support Matrix (30 FPS, Verified `job_6fb903d0` Config)

| Duration | Required Frames at 30 FPS | Currently Supported by Verified Effective Config? | Mechanism & Failure Point |
|---|---:|---|---|
| **0.67 sec** | 20 | **Yes** | Covered by Deep-EIoU `max_age = 20` online coasting + Stage 5 bwd merge |
| **2 sec** | 60 | **Yes (Geometric Only)** | Covered by Stage 6 `AFLINK_MAX_GAP_FRAMES = 60` if displacement `<= 100 px` and size ratio `0.5..2.0` |
| **8 sec** | 240 | **No** *(default config)* | Exceeds `max_age=20` and `aflink_gap=60`. Even raising API `max_age`/`aflink_gap` to `240` fails without motion under camera pan (`<=100px` gate) |
| **15 sec** | 450 | **No** | Exceeds API `max_age` ceiling (`240`) and `aflink_gap` ceiling (`240`); geometric linking unsupported; `MULTICUT` disabled by `JERSEY_MODE=True` |
| **20 sec** | 600 | **No** | Same as above; no cross-tracklet long-term memory retrieval exists |
| **30 sec** | 900 | **No** | Same as above |

---

## 12. Pre-Knowledge Integration Audit (Phase F — Part 1)

Verified across `src/api_router.py`, `src/pipeline/profile_resolver.py`, `src/preprocessing/`, `src/identity/`, and inspected `match_5a8abb57` files (`roster/roster.json`, `references/manifest.json`, `knowledge/operator_knowledge.json`):

| Knowledge Source | Stored? | Used in Configuration? | Used in CV Association? | Used in Candidate Ranking? | Persistent After Confirmation? | Exact Supporting Evidence (`VERIFIED`) |
|---|---|---|---|---|---|---|
| **Team information** | **Yes** | Indirect (`match.json` context only) | **No** | **Yes** (team label & roster display) | **Yes** | `roster_manager.py`, `player_analytics.py` (`team_coverage`); `match_5a8abb57` has 2 teams (`Yellow Jersey`, `Black Jersey`) |
| **Player roster** | **Yes** | **No** | **No** | **Yes** (defines candidate pool) | **Yes** | `RosterManager` (`roster.json`), `candidate_ranker.py:123`; `match_5a8abb57` currently has `players: []` |
| **Player photograph** | **Yes** (`references/players/`) | **No** | **No** | **Yes** (Swin6 body feature comparison if `"Individual player photographs"` linked to active player) | Static file & link only (not updated from confirmed tracklets) | `reference_index.py:34-85` (`classify_reference_suitability`), `candidate_ranker.py:136-149` |
| **Team photograph** | **Yes** (`references/team_a/`, `team_b/`) | **No** | **No** | **Explicitly Excluded** | Stored asset only | `reference_index.py` skips `"Team group photographs"`; confirmed in `match_5a8abb57` (`img_9722f8e549`) |
| **Kit photograph** | **Yes** (`references/kits/`) | **No** | **No** | **Explicitly Excluded** | Stored asset only | `reference_index.py` skips `"Jersey back photographs"` etc.; confirmed in `match_5a8abb57` (`img_d069113306`) |
| **Jersey number** | **Yes** | **No** | **No** | Display + duplicate-number warning only (OCR missing) | **Yes** (`RosterManifest`) | `candidate_ranker.py:167` (`jersey_ocr_number: OCR not implemented`), `roster_manager.py` conflict checks |
| **Operator knowledge** | **Yes** (`knowledge/operator_knowledge.json`) | **No** | **No** | **No** | **Yes** | `local_store.py`, `knowledge_validator.py` (input readiness text check only) |
| **Match conditions** | **Yes** (`player_identification_conditions`) | **Yes** | **Yes** (controls `JERSEY_MODE`, Stage 6 appearance flags) | **Yes** (`uniform_caution` warning) | **Yes** | `profile_resolver.py:resolve_identification_profile()`, `candidate_ranker.py:93-94` |
| **Confirmed player identity** | **Yes** (`decisions.json`, `audit_history.jsonl`) | **No** | **No** | **Temporal overlap warning only** (`existing_assignments_by_player`) | **Yes** (audit + analytics) | `human_review.py`, `candidate_ranker.py:187-199`, `player_analytics.py` |

---

## 13. Existing Memory Capability Audit (Phase F — Part 2)

There is a sharp divide between **research-phase offline modules** (`src/exp_det_track/`) and the **wired production workflow** (`run.py`, `src/pipeline/`, `src/identity/`):

| Capability | Status (`VERIFIED`) | Actual Implementation State |
|---|---|---|
| **Short-term rolling appearance buffer** | **`NOT_IMPLEMENTED`** | Neither `deep_eiou.py` (Mode A geometric) nor `src/identity/` maintains a sliding frame-ID appearance buffer. |
| **Full-match identity gallery** | **`NOT_IMPLEMENTED`** | `IdentityMemoryBank` (`src/exp_det_track/postprocess/identity_memory.py`) is **orphaned** (zero runtime callers in `run.py`, `pipeline/`, or `identity/`). Production `src/identity/reference_index.py` indexes only static uploaded player photos. |
| **Stable player appearance prototypes** | **`PARTIALLY_IMPLEMENTED`** *(per-tracklet only)* | `tracklet_layer.py` computes 1 mean L2-normalized vector per tracklet via `aggregate_track_parts()`. Research `identity_memory.py` computes medoid anchors (`TrackletAppearanceGallery`), but is unused at runtime. |
| **Multiple prototypes per canonical identity** | **`PARTIALLY_IMPLEMENTED`** *(multi-photo refs only / research)* | `reference_index.py` supports multiple static uploaded photos per player (`max`/`mean` cosine); `identity_memory.py` (`K<=5` exemplars) is disconnected from canonical players and runtime jobs. |
| **Quality-gated feature updates** | **`PARTIALLY_IMPLEMENTED`** | Stage 2b filters `height >= 96 px` (`REID_MIN_BBOX_H`), `REID_CROP_GATE_ENABLED` defaults `False`. `identity_memory.py` has quality/outlier quarantine logic, unused in production. Confirmed tracklets never update player prototypes. |
| **Anti-poisoning gallery protection** | **`PARTIALLY_IMPLEMENTED`** *(unused in prod)* | Implemented in `identity_memory.py` (`FROZEN`, quarantine, synthetic exclusion) and unit-tested (`test_identity_memory.py`), **not wired into live CV or `src/identity/`**. |
| **Persistent reappearance retrieval** | **`NOT_IMPLEMENTED`** | No runtime lookup matches newly spawned tracklets against previously confirmed player embeddings. |
| **Tracklet-to-canonical-player mapping** | **`PARTIALLY_IMPLEMENTED`** *(manual human review only)* | `decisions.json` + `player_analytics.py` map `trk_XXXX -> player_id` strictly via human review actions (`confirm`/`manual_assign`/`reassign`), not via automated memory reconciliation. |

---

## 14. Human Review Frontend Failure Investigation (Phase G)

Tracing the exact flow observed in the user's `AnalysisWorkspacePage.tsx` screenshot (`513` tracklets shown at top; `"No tracklets available matching current filters."` and empty `Tracklet Evidence Inspector` at bottom):

```text
AnalysisWorkspacePage.tsx (useEffect)
  ├── fetchAnalysisSummary(matchId) ──▶ GET /api/matches/match_5a8abb57/analysis
  │     └── reads job_6fb903d0/diagnostics/tracking_metrics.json ──▶ returns persistent_tracks_count = 513
  └── fetchTracklets(matchId)       ──▶ GET /api/matches/match_5a8abb57/tracklets (defaults: limit=50, offset=0)
        └── api_router.py:1196 calls list_enriched_tracklets_for_job("match_5a8abb57", "job_6fb903d0")
              └── workflow.py:195 checks outputs/job_6fb903d0/identity/tracklets_index.json
                    └── FILE DOES NOT EXIST! returns { initialized: false, tracklets: [], total: 0 }
                          └── AnalysisWorkspacePage.tsx:58 ignores `initialized`, sets tracklets = []
                                └── Line 468 renders "No tracklets available matching current filters."
```

### Detailed Itemized Check (`Phase G #1–#10`)

1. **Endpoint count returned:** Returns **`0`** records (`tracklets: [], total: 0, initialized: false`), **not `513`**.
2. **Telemetry vs. Table `match_id` / `job_id`:** Both resolve the same `match_id` (`match_5a8abb57`) and `job_id` (`job_6fb903d0` via `resolve_latest_cv_job`), **not** a stale-job mismatch.
3. **Why `tracklets_index.json` is missing:** CV execution (`POST /process`) produces `stage_9_final.parquet` and `tracking_metrics.json`, **not** `identity/`. Building `identity/tracklets_index.json` requires a separate manual trigger (`POST /api/matches/{id}/identity/generate`) from the **Human Verification Queue** page (`HumanReviewPage.tsx`).
4. **Silent UX Failure in `AnalysisWorkspacePage.tsx`:** `AnalysisWorkspacePage.tsx:58` discards `trackletsRes.initialized` (`false`) and `fetchTracklets` errors are swallowed via `.catch(() => ({ tracklets: [], total: 0 }))` (`AnalysisWorkspacePage.tsx:51`). Therefore an uninitialized `identity/` state looks identical to an active search/filter mismatch!
5. **Secondary Pagination Defect (`limit = 50`):** `src/api_router.py:1178` defaults `GET /matches/{id}/tracklets` to **`limit: int = 50, offset: int = 0`**, and `frontend/src/services/api.ts:452` exposes **no `limit` or `offset` parameter** in `fetchTracklets()`. Therefore, **even after clicking `Extract Crops & Candidates`, both `AnalysisWorkspacePage.tsx` and `HumanReviewPage.tsx` silently load only `50` of `513` tracklets (`9.7%`), hiding `463` tracklets (`#51..#513`)!** *(Meanwhile `get_tracklet_detail` at `api_router.py:1263` caps at `limit=500`, still missing `13` of `513` tracklets!)*
6. **Secondary Filter Schema Mismatch in `AnalysisWorkspacePage.tsx`:** Lines `460–464` filter `t.human_review_status` against `'pending' | 'confirm' | 'manual_assign' | 'reject' | 'unresolved'` while ignoring `'mark_unknown'`, `'defer'`, `'reassign'`, and `lifecycle_state` (`'CANDIDATE_AVAILABLE'`, `'MANUALLY_ASSIGNED'`).
7. **Crop Availability:** Inside `match_5a8abb57/outputs/job_6fb903d0/`, `identity/crops/` does not exist yet because `identity/generate` has not run. When generated, crop URLs (`/api/matches/{id}/jobs/{job_id}/identity/crop/{rel}`) match `api_router.py:1460`.

---

## 15. Two-Layer Memory Feasibility Audit (Phase H — Parts A & B)

### A. Short-Term Rolling Memory (`20–30s` = `600–900` Frames @ `30 FPS`)
- **Architecture Fit:** Because `PipelineRunner` runs jobs offline against complete videos in deterministic frame order (`stage_1`..`stage_9`), an offline **post-Stage-5 / Stage-6** rolling appearance buffer keyed strictly by `frame_id` window (`[last_frame + 1, last_frame + 900]` at verified FPS) is cleanly feasible on CPU/NumPy using already computed `stage_2b_embeddings.parquet` (`81,691` vectors already stored on disk) without extra GPU inference.
- **Guardrail:** Must index by `frame_id / timestamp_s` (not fixed track count) and preserve `JERSEY_MODE=True` non-auto-merge guarantees on same-kit teammates.

### B. Long-Term Full-Match Identity Memory
- **Reusable Existing Components:**
  - `RosterManager` (`team_id`, `player_id`, `jersey_number`, `jersey_conflicts`)
  - `reference_index.py` (`classify_reference_suitability`, Swin6 checkpoint provenance checks)
  - `tracklet_layer.py` + `stage_2b_embeddings.parquet` (valid detection features joined on `(frame_id, src_det_idx)`)
  - `identity_memory.py` (`TrackletAppearanceGallery`, medoid anchors, outlier quarantine — currently unused, ready to adapt)
  - `reid_appearance.py` (`masked_cosine_with_unmasked_fallback`) & `neg_graph.py` / `human_review.py` overlap checks
- **New Schemas / Logic Needed:**
  - Canonical player prototype bank persisting **multi-exemplar Swin6 features + confirmed tracklet exemplars** under `matches/<match_id>/identity_memory/` (or job-linked), separating verified human confirmations (`confirmed_gallery`) from static references (`reference_gallery`) and rejected negatives (`cannot_link_history`).
  - Lineage tables in Stage 5 & Stage 6 so multi-tracklet merges remain inspectable and reversible when a human rejects an upstream link.

---

## 16. Periodic Snapshot & Quality-Based Sampling Feasibility (Phase H — Part C)

- **301.63-Second Video Count (`9,049` frames @ `30.0 fps`):**
  - Extracting every `20.0s` (`600` frames at `30.0 fps`) yields **`16` periodic thumbnails** if endpoint-inclusive (`frames 0, 600, 1200, ..., 9000`, `t = 0s..300s`), or **`15` interior intervals** (`600..9000`) plus optional final frame `9048` (`~2–3 MB` total JPEG overhead vs `336 MB` video).
- **Zero Duplicate Decode / Feature Waste:**
  - Stage 1 (`stage_1_detect.py:88`, `detect_video_batched`) **already decodes all `9,049` frames sequentially once**. Saving every `round(20 * fps)`-th resized full-frame JPEG thumbnail inside Stage 1 (or an explicit hook) avoids re-decoding the MP4 cleanly, contrasting with `video_inspector.py` (`8`-frame pre-flight overview) and `tracklet_crops.py` (player evidence crops).
  - Tracklet appearance pooling should strictly reuse valid `stage_2b_embeddings.parquet` rows rather than re-cropping and re-inferring Swin6.

---

## 17. Baseline Evaluation Metrics (Phase I)

| Metric | Definition | Current Measurement Status (`VERIFIED`) |
|---|---|---|
| **Embedding coverage** | Valid appearance features / eligible detections | **Verified:** Obs A `81,691 / 85,857 = 95.15%` (`4,166` skipped `<96px`); Obs B `80,666 / 85,244 = 94.63%` |
| **Re-ID Top-1 accuracy** | Correct canonical identity ranked #1 | **`NOT_MEASURED`** (no GT labels; `MatchCalibrator` unfitted) |
| **Re-ID Top-5 accuracy** | Correct canonical identity appears in top 5 | **`NOT_MEASURED`** |
| **Tracklet fragmentation** | Number of tracklets per true physical player | **`NOT_MEASURED`** (only total unique tracks known: `513` Obs A / `237` Obs B) |
| **Track reduction** | `(before - after) / before * 100` on compatible IDs | **Verified (structural only):** Stage 5->6 `-52.68%` (Obs A geometric `1,084->513`); `-78.38%` (Obs B geom+multicut `1,096->237`) |
| **False merge rate** | Incorrectly combined distinct players | **`NOT_MEASURED`** (no GT; Obs B `497` Multicut merges unvalidated) |
| **False split rate** | Same player separated across tracklets | **`NOT_MEASURED`** |
| **Reappearance recovery rate** | Correct player identity recovered after disappearance | **`NOT_MEASURED`** |
| **ID switches** | Identity switches within single trajectories | **`NOT_MEASURED`** |
| **HOTA** | Higher-Order Tracking Accuracy | **`NOT_MEASURED`** |
| **IDF1** | Identity F1 score | **`NOT_MEASURED`** |
| **Human review completion** | Decisions completed / reviewable tracklets | **Verified:** `0 / 513` (`0.0%`) on `match_5a8abb57` (`identity/` not generated) |
| **Human review effort** | Operator time/decisions per match | **`NOT_MEASURED`** |
| **Processing throughput** | End-to-end offline frames / pipeline second | **Verified:** Obs A `9,049 / 1,764.706s = 5.13 FPS` (`stage_1: 13.0 FPS`, `stage_2b: 8.7 FPS`); Obs B `9,049 / 3,319.62s = 2.73 FPS` *(Stage 1–9 sum, excluding 495.1s MP4 render)* |

---

## 18. Identified Defects and Technical Risks

1. **P0 — `GET /api/matches/{match_id}/tracklets` Silent Truncation (`limit=50`):** Cuts `513` tracklets down to `50` in both `AnalysisWorkspacePage.tsx` and `HumanReviewPage.tsx` (`api_router.py:1178`, `api.ts:452`), plus `get_tracklet_detail` cuts at `500` (`api_router.py:1263`).
2. **P0 — Ambiguous Uninitialized Empty State in `AnalysisWorkspacePage.tsx`:** Ignores `initialized: false`, displaying `"No tracklets available matching current filters."` alongside `513` total tracklets (`AnalysisWorkspacePage.tsx:51, 58, 468`).
3. **P0 — All-Zero Swin6 `part_visibility` Head Output:** `100%` of valid detections (`81,691` Obs A; `80,666` Obs B) emit `[0, 0, 0, 0, 0, 0]` visibility masks, disabling true masked cosine matching across occluded body parts (`tracking_metrics.json:34`, `reid_appearance.py`).
4. **P1 — Zero Persistent Stage 5/6 Track Lineage (`LEVER_LOG_ENABLED=False`):** Makes merges irreversible and untraceable inside `stage_5`/`stage_6`/`stage_9` Parquets.
5. **P1 — Stage 6 Multicut Overlapping `(track_id, frame_id)` Collisions (`NEG_GRAPH_MIN_OVERLAP=3`):** Caused `101` duplicate rows in Obs B (`stage_6` -> `stage_7` -> `stage_8` `-101` genuine row drops) and merged up to `52` uniform-jersey tracklets into `1` ID when `JERSEY_MODE=False`.
6. **P1 — Config/Provenance Reporting Drift:** In Obs A, `git_commit` is omitted from `pipeline_manifest.json`/`effective_config.json`; in Obs B, `resolved_config.json` recorded `merge_iou=0.5` & `aflink_gap=30` while runtime logs used `0.25` & `60`. Also `AnalysisWorkspacePage` status dropdown filters `confirm`/`reject`/`unresolved` instead of `lifecycle_state`.
7. **P1 — Orphaned `IdentityMemoryBank`:** Rich anti-poisoning/exemplar logic (`identity_memory.py`) is unlinked from `run.py` and `src/identity/`, leaving long-gap (`15–30s`) player recovery completely unimplemented.

---

## 19. Proposed Seven-Prompt Implementation Dependencies

The planned seven-prompt architecture remains **well-aligned** with the codebase, with two targeted adjustments uncovered by this audit:

1. **Before / Early in Prompt 02 (Prerequisites):**
   - Fix `GET /api/matches/{match_id}/tracklets` pagination (`limit`/total handling or frontend pagination/full fetch) and `AnalysisWorkspacePage.tsx` uninitialized banner + filter alignment (`lifecycle_state`), because **none of the 513 tracklets or upcoming memory diagnostics can be verified in UI while `limit=50` hides 90% of tracks and `initialized=false` looks like a filter error**.
   - Enable structured **Stage 5 & Stage 6 lineage artifacts** early (`stage_5_lineage.json` / `stage_6_lineage.json` or `LEVER_LOG_ENABLED` provenance) so merge accuracy and Stage 6 overlap collisions (`dup_tf=0` invariant check!) are observable throughout Prompts 02–07.
2. **Re-ID Calibration & Visibility Handling:** Account explicitly for all-zero `part_visibility` in `swin6_from_test2_220294995.pth.tar` (do not assume masked part cosine is active when visibility vector sums to `0`), and curate small manual review / GT validation sets on `match_5a8abb57` before trusting appearance thresholds.
3. **Reuse Without Rewriting:** Keep `LocalStorageService`, `InputRunner`, `PipelineRunner` (`max_workers=1`), `stage_1..9` checkpoint contracts, `reid_appearance.py`, `RosterManager`, and `player_analytics.py` frame-union math intact; wire/adapt existing `identity_memory.py` rather than reinventing gallery structures from scratch.

---

## 20. Recommended Next Actions (Strictly Read-Only Audit Complete)

1. **Prompt 02 Scope:** Fix the `AnalysisWorkspacePage` empty/uninitialized banner + `limit=50` API pagination bottleneck (`GET /api/matches/{id}/tracklets`) + add structured Stage 5/6 merge lineage logging (`source -> merged_id`) and a `dup_tf == 0` Stage 6 safety invariant.
2. **Ground-Truth Sample Curation:** Use the existing offline `annotation/workbench.py` or Human Review UI on a verified slice of `match_5a8abb57` (`job_6fb903d0`) so merge purity and reappearance recovery (`IDF1` / Top-1 / false merge rate) can actually be measured (`NOT_MEASURED` -> `MEASURED`).
3. **Two-Layer Memory Wiring:** Wire short-term `frame_id`-window (`600–900f`) appearance continuity + persistent full-match confirmed player memory gallery (`IdentityMemoryBank`) using quality-gated Swin6 embeddings and strict `JERSEY_MODE=True` human-confirmation boundaries.

---

## 21. Prompt 02 Foundational Resolution Status

The baseline defects documented above were addressed as foundational guarantees in **Prompt 02** (without modifying historical artifacts or running premature GPU jobs — see [`SPORTSALGO_IDENTITY_ARCHITECTURE.md`](./SPORTSALGO_IDENTITY_ARCHITECTURE.md) for the full contract):

- **P0 — Tracklet Visibility & Pagination Repaired:** `/api/matches/{match_id}/analysis` exposes `identity_initialized` and `lineage_available`; `/api/matches/{match_id}/tracklets` supports paginated (`limit=50`, `offset`) and `lifecycle_state` / `review_status` filtered access across all `513+` tracklets; `/api/matches/{match_id}/tracklets/{track_id}` scans the full index beyond `500`; and `AnalysisWorkspacePage.tsx` + `HumanReviewPage.tsx` separate uninitialized (`initialized: false`) vs filtered-empty vs error states cleanly.
- **P1 — Persistent Stage 5 & Stage 6 Lineage Sidecars:** Stage 5 (`stage_5_lineage.json`) and Stage 6 (`stage_6_lineage.json`) persist reversible source-to-output IDs, edge acceptances/rejections, S1 dedup drops, and composed lineage via `GET /api/matches/{match_id}/jobs/{job_id}/lineage` (returning `lineage_available: false` cleanly for historical runs such as `job_6fb903d0`).
- **P1 — `UNIQUE(track_id, frame_id)` Integrity Enforced:** `aflink.py`, `multicut.py`, `stage_6_aflink.py` (Gate 6), and `stage_7_backfill.py` block frame-overlapping merges (`DUPLICATE_TRACK_FRAME_CONFLICT`), while `evaluator.py` surfaces duplicate groups/excess rows and `part_visibility_all_zero_warning`.
- **Identity Contracts Formalized:** `DetectionRef`, `TrackletRef`, `CanonicalPlayerRef`, and `IdentityAssociationContract` (`src/identity/contracts.py`) enforce strict `canonical_player_id = None` for unverified tracklets while preserving full lineage provenance.
- **Next Prompts (03–07):** Ground-truth evaluation curation (`NOT_MEASURED` -> `MEASURED`), short-term `frame_id`-window memory, persistent confirmed-player `IdentityMemoryBank`, and periodic `20s` snapshot sampling remain scoped to Prompts 03–07.

## 22. Prompt 03 implementation addendum

- Stage 1 now captures periodic context thumbnails from decoded frames already entering detector batching. The 9,049-frame reference duration at 30 FPS schedules 16 frames with the default 20-second interval.
- Identity generation now selects quality-gated genuine tracklet crops using verified Stage 9 and Stage 2b provenance. Versioned artifact manifests preserve frame and detection keys, source and image checksums, visibility-mask status, and rejection counts.
- The read-only job API exposes context thumbnails, evidence samples, and paginated contact sheets. Historical jobs can report uninitialized evidence and stale sources suppress image access.
- Prompt 04 can use verified evidence manifests as input to future memory work. The original tracking-accuracy and long-gap Re-ID observations above remain the baseline.

## 23. Prompt 04 implementation addendum

- Added a bounded, default 30-second media-time replay cache and a persistent verified player gallery. The cache preserves anonymous recent observations, and verified prototypes remain available after expiry.
- The match audit drives a rebuildable projection with static references, human-confirmed prototypes, quarantine and cannot-link history. Reviews retain authority during projection failure and recovery.
- Stage 2b producer and source provenance protect compatible scope reuse. The diagnostics API exposes scope and player health without feature arrays.
- Prompt 05 owns long-gap reconciliation, Prompt 06 owns the memory UI, and Prompt 07 owns ground-truth validation. The original accuracy and long-gap results in this audit remain the baseline.

## 24. Prompt 05 implementation addendum (2026-12-09)

- Added `ShadowReconciliationService` ([`src/identity/reconciliation.py`](./src/identity/reconciliation.py)) implementing shadow-mode Tracklet-to-Player and Tracklet-to-Tracklet candidate generation on top of Prompt 03 evidence contracts and Prompt 04 `PlayerIdentityMemory` / `RollingAppearanceMemory`.
- Reappearance retrieval covers `15–20s` (default `30s` configurable rolling window) in Path 1 without propagating unverified `canonical_player_id`s, and retrieves confirmed player prototypes and static individual-player references beyond rolling expiry in Path 2 while honoring `CAUSAL` vs `RETROSPECTIVE` bounds.
- Preserves `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE`, `ALL_ZERO_UNAVAILABLE` visibility-mask warnings, cannot-link/temporal-overlap exclusions, immutable `stage_1..9` Parquets, checksummed `identity_reconciliation/` runs, and human review integration via `POST /api/matches/{id}/reviews`.
- **Not yet validated:** `REAL_MATCH_REID_ACCURACY = NOT_MEASURED` pending annotated ground-truth evaluation (Prompt 07); UI visualization of reconciliation runs is deferred to Prompt 06. The original Prompt 01 baseline observations above remain unchanged.

## 25. Prompt 06 implementation addendum (2026-12-09)

- Added the operator-facing **Reappearance Reconciliation Workspace** inside [`HumanReviewPage.tsx`](./frontend/src/pages/HumanReviewPage.tsx) (`ReconciliationOverviewPanel`, `CandidateReviewTable`, `CandidateComparisonPanel`, `ReconciliationWorkspaceSection`) wired cleanly to the existing Prompt 03–05 backend APIs.
- Operators can inspect Prompt 04 identity memory health, trigger `CAUSAL` / `RETROSPECTIVE` reconciliation explicitly, paginate/filter candidates, compare query vs retrieved crops/static references side by side with click-to-zoom, review `ALL_ZERO_UNAVAILABLE` & conflict explanations, and submit confirmed/rejected/manual/unknown/deferred decisions with `ConfirmModal` confirmation and server refresh.
- Added optional `tracklet_id` query filtering to `GET /api/matches/{match_id}/jobs/{job_id}/identity/evidence-samples` in [`api_router.py`](./src/api_router.py) for fast crop retrieval without altering existing schemas.
- **Not yet validated:** Tested against synthetic API/unit suites (`frontend/tests/reconciliationWorkflow.test.ts` + backend integration suites); live browser inspection of a newly processed GPU match and `REAL_MATCH_REID_ACCURACY` evaluation remain pending (Prompt 07). The original Prompt 01 baseline findings remain unchanged.

## 26. Prompt 07 implementation & real-match pilot status (2026-12-09)

- Added the independent **Blind Ground-Truth Annotation** system (`GroundTruthAnnotationService`, [`src/identity/ground_truth.py`](./src/identity/ground_truth.py)) and **Quantitative Re-ID Evaluation** framework (`ReIDEvaluationService`, [`src/identity/evaluation.py`](./src/identity/evaluation.py)), plus blind annotation (`GroundTruthAnnotationSection.tsx`) and evaluation dashboard (`EvaluationDashboardSection.tsx`) tabs in [`HumanReviewPage.tsx`](./frontend/src/pages/HumanReviewPage.tsx).
- Supports frozen immutable GT dataset revisions (`DRAFT` -> `FROZEN`), double-annotation adjudication, split leakage guards, separate per-candidate-type metrics, 7 non-overlapping temporal gap buckets (highlighting `15_to_20_seconds`), quality/visibility stratification, checksum-verified JSON/CSV/Markdown report exports, and zero raw embedding exposure.
- **Real-Match Pilot Audit (`match_5a8abb57` / `job_6fb903d0`, Read-Only):** Inspected local storage cleanly without modifying any Stage 1–9 Parquets or fabricating human labels: all `513` source tracklets resolve cleanly (`reid_backend = bpbreid_swin6_candidate`), while Prompt 03 crops (`evidence_available = False`), Prompt 04 memory, Prompt 05 reconciliation runs (`rec_initialized = False`), and real-match GT labels (`eval_runs = 0`) have not been executed on this historical job yet.
- **Status Integrity Preserved:** `REAL_MATCH_REID_ACCURACY = NOT_MEASURED`, `FRAME_LEVEL_TRACKING_METRICS = NOT_MEASURED`, `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`, and `auto_confirm_enabled = False`. The original Prompt 01 baseline findings remain intact.

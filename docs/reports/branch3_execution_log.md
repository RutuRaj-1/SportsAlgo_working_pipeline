# SportsAlgo Branch 3 — Comprehensive Execution Log

**Date:** 2026-10-14T23:50:00+05:30 to 2026-10-15T00:33:00+05:30  
**Repository:** `C:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree`  
**Active Branch:** `exp/03-ocsort-relink`  
**HEAD Commit:** `13f2ee32d62902b45d6ec50ffc09d281b1dd0190`  
**Hardware Executed On:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)  

---

## 1. Audit Phase (Phase 0)

1. **Git Status & Working Tree:**
   - Checked repository status, active branch, and baseline commit (`mot-baseline-v1` at `5a7f920`).
   - Verified that existing artifacts in `output/test_run/` and `experiments/c3-ocsort-relink/` remained untouched.
2. **Path Resolution & Renderer Investigation:**
   - Identified that `render_overlay.py` previously expected `data/experiments/<exp_id>/pipeline/stage_9_final.parquet`.
   - C3 experiment directories stored `stage_9_final.parquet` directly at the root.

---

## 2. Rendering Fix & Validation (Phase 1)

1. **Code Modification:**
   - Enhanced `_resolve_parquet(exp_id)` in `src/exp_det_track/render_overlay.py` to support both `pipeline/` subdirectories and root-level parquet files, supporting absolute paths.
2. **Regression Testing:**
   - Authored `tests/test_render_overlay_paths.py` (8 test cases). All passed.
3. **Existing C3 Overlay Video Verification:**
   - Decoded existing C3-A overlay video (`experiments/c3-ocsort-relink/C3-A_20261014_122034/tracking_overlay.mp4`): 768 frames, 1440x900, 29.892 FPS, frame 0 decoded.
   - Decoded existing preliminary motion-only C3-B overlay video (`experiments/c3-ocsort-relink/C3-B_20261014_122045/tracking_overlay.mp4`): 768 frames, 1440x900, 29.892 FPS, frame 0 decoded.

---

## 3. Dedicated Local GPU Environment (Phase 2)

1. **Creation of Environment:**
   - Created `<REPO_ROOT>\.venv_sportsalgo` using Python 3.11.9.
2. **PyTorch Installation:**
   - Installed `torch==2.2.0+cu121` and `torchvision==0.17.0+cu121` from `https://download.pytorch.org/whl/cu121`.
3. **Resolving Incompatibilities:**
   - Resolved NumPy 2.x failure by pinning `numpy==1.26.4`.
   - Installed PRTReID without Cython MSVC build errors using `ext_modules=[]` and `--no-deps`.
   - Installed all required runtime dependencies (`yacs`, `timm`, `pandas`, `pyarrow`, `scipy`, `opencv-python-headless`, `albumentations`, `monai`, `wandb`, `tensorboard`) under a strict constraints file.
4. **CUDA Verification:**
   - Verified `torch.cuda.is_available() == True` on NVIDIA GeForce RTX 4060 Laptop GPU.
   - Verified CUDA tensor matmul and memory allocation.

---

## 4. Checkpoint Integrity Verification (Phase 3)

1. **Candidate Checkpoint Attributes:**
   - Path: `models/reid/swin6_from_test2_220294995.pth.tar`
   - Exact size: `1,064,198,809` bytes
   - Verified SHA-256: `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0`
2. **Safe Registry Update:**
   - Added `bpbreid_swin6_candidate` to `REID_WEIGHT_REGISTRY`, `REID_BACKEND_WEIGHT`, and `REID_SWIN_BACKENDS` in `src/config.py`.
   - Made candidate parameters configurable via environment variables (`REID_BPBREID_SWIN6_CANDIDATE_*`).
   - Preserved original `bpbreid_swin6_from_test2` and all other entries without modification.
   - Added full 64-char SHA-256 validation support in `_verify_size_sha()` (`src/exp_det_track/stage_2b_embed.py`).

---

## 5. One-Crop Swin6 GPU Smoke Test (Phase 4)

1. **Script Execution:**
   - Script: `scripts/probe_bpbreid/smoke_1crop_swin6.py`
   - Crop: Frame 0, det_idx 0 (bbox `[787.8, 484.5, 864.8, 663.8]`, shape `179x77x3`).
   - Device: `cuda:0` (NVIDIA GeForce RTX 4060 Laptop GPU).
2. **Results:**
   - Model loaded in 5.82s.
   - Forward pass execution time: 20.86 ms.
   - Output embedding shape: `(1, 6, 512)` (3,072 dims).
   - Output visibility shape: `(1, 6)`.
   - All values finite, visibility in `[0.0, 1.0]`.
   - Peak VRAM allocated: 1,025.1 MB.
   - Saved report: `docs/reports/branch3_swin6_smoke_test.json`. Status: **PASSED**.

---

## 6. Stage 2b Full Video Embedding Extraction (Phase 5)

1. **Execution Settings:**
   - Video: `test_video.mp4` (768 frames).
   - Input detections: `data/experiments/exp_test_local/pipeline/stage_2_nms_detections.parquet` (15,283 total rows, 14,613 kept detections).
   - Batch size: 32 on local GPU.
   - Output path: `data/experiments/c3_swin6_test1/pipeline/stage_2b_embeddings.parquet`.
2. **Results & Validation:**
   - Extraction duration: 88.90s.
   - Processed 14,613 kept detections (8,185 valid embeddings, 6,428 below min height 96px, 0 NaNs).
   - Parquet size: 39.0 MB.
   - Parquet SHA-256: `44e0360cf86276d1656249769091f9bea6131655b01980492a82a928d4f0e117`.
   - 100% key bijection and alignment with input NMS detections verified.
   - Saved report: `docs/reports/branch3_embedding_validation.json`. Status: **PASSED**.

---

## 7. Genuine Appearance-Assisted C3-B Experiment & Video (Phases 6 & 7)

1. **Runner Script Improvements:**
   - Updated `scripts/run_c3_experiment.py` with explicit `--embeddings-path`, `--checkpoint`, `--render-overlay`, and `--motion-only` flags.
   - Configured loud failure if embeddings are missing (prevents silent fallback to motion-only).
2. **Experiment Execution:**
   - Output Directory: `experiments/c3-ocsort-relink/C3-B_swin6_20261015_002550/`
   - Consumed Swin6 appearance features during Stage 6 tracklet re-linking.
   - Stage 6 candidate evaluation accepted **21 appearance-consistent links**, consolidating tracks from **150 down to 129**.
   - Stage 9 emitted 16,362 rows, 129 tracks, 0 coordinate NaNs.
   - Tracking overlay video generated: `tracking_overlay.mp4` (61,203,556 bytes, 768 frames, 1920x1200, 29.892 FPS, SHA-256 `0a18aa60...`).
   - Run classification written to manifest: `OFFLINE_APPEARANCE_VERIFIED`.

---

## 8. Regression Testing (Phase 8)

1. **Test Suites Run:**
   - `tests/test_ocsort_relink.py`: 21 passed
   - `tests/test_render_overlay_paths.py`: 8 passed
   - `tests/test_branch3_regression.py`: 6 passed
   - **Total:** 35 passed, 0 failed in 5.16s.
2. `git diff --check`: 0 errors.

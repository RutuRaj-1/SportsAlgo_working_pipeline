# Branch 3 Initial Audit & Local Setup Findings

**Date:** 2026-10-14 / 2026-10-15  
**Repository:** `C:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree`  
**Active Branch:** `exp/03-ocsort-relink`  
**HEAD Commit:** `13f2ee32d62902b45d6ec50ffc09d281b1dd0190`  
**Target Video:** `test_video.mp4` (768 frames, 1440x900 / 1080p, SHA-256 `1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335`)

---

## 1. Baseline & Prior Experiment State

- **Baseline Tag:** `mot-baseline-v1` pointing to commit `5a7f92025744a5ce62a348beae664db876c5b9f7`.
- **Frozen Baseline Artifacts:** Stored in `output/test_run/` (contains 16,678 rows, 119 unique tracks).
- **Existing C3 Outputs:**
  - `experiments/c3-ocsort-relink/C3-A_20261014_122034` (15,770 rows, 150 tracks).
  - `experiments/c3-ocsort-relink/C3-B_20261014_122045` (15,770 rows, 150 tracks, preliminary motion-only).
  - Both experiments generated tracking data at the root of their respective experiment folders (`stage_9_final.parquet`).

---

## 2. Renderer Path Resolution Mismatch (Phase 1 Audit)

- **Audit Finding:** The renderer `src/exp_det_track/render_overlay.py` previously looked exclusively for `data/experiments/<exp_id>/pipeline/stage_9_final.parquet`.
- **Root Cause:** C3 experiment runners output artifacts directly to `experiments/c3-ocsort-relink/<run_dir>/stage_9_final.parquet` without the `pipeline/` subdirectory.
- **Resolution:** Updated `_resolve_parquet(exp_id)` to transparently resolve:
  1. Absolute experiment path with `pipeline/` subdirectory.
  2. Absolute experiment path with root-level `stage_9_final.parquet`.
  3. Relative experiment ID with `pipeline/` subdirectory.
  4. Relative experiment ID with root-level parquet.
- **Verification:** Unit tests added in `tests/test_render_overlay_paths.py` (8 passed). Both existing C3-A and preliminary C3-B videos verified and decoded cleanly.

---

## 3. Checkpoint Inventory & Registry Audit (Phase 3 Audit)

- **Candidate Checkpoint:** `models/reid/swin6_from_test2_220294995.pth.tar`
  - Exact file size: `1,064,198,809` bytes.
  - Verified Full SHA-256: `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0`.
  - Architecture: 6 body parts, 512 dimensions per part (total 3,072 dimensions), 6 visibility outputs.
- **Original Registered Checkpoint:** `models/reid/swin6_from_test2_390549449.pth.tar`
  - Registered size: `1,064,155,593` bytes.
  - Registered sha256_head: `cd35ec475d54ea68`.
- **Safety Decision:** The original entry `bpbreid_swin6_from_test2` in `REID_WEIGHT_REGISTRY` remains unchanged. A separate explicit entry `bpbreid_swin6_candidate` was added, configurable via environment variables (`REID_BPBREID_SWIN6_CANDIDATE_*`), accompanied by full 64-character SHA-256 integrity validation in `_verify_size_sha`.

---

## 4. Environment & Dependency Audit (Phase 2 Audit)

- **Python Interpreter:** Dedicated environment `<REPO_ROOT>\.venv_sportsalgo` built with Python 3.11.9.
- **PyTorch Build:** PyTorch `2.2.0+cu121` and Torchvision `0.17.0+cu121` installed with official CUDA wheels.
- **NumPy Conflict:** Default pip install pulled NumPy 2.x, which fails against PyTorch 2.2.0 (`_ARRAY_API not found`). Downgraded to `numpy==1.26.4`.
- **PRTReID Installation:** Cython C extension `rank_cylib.rank_cy` fails on Windows without MSVC C++ Build Tools. Because `rank_cy` is purely an optional fast-ranking evaluation metric with pure-Python fallback (unused during inference), `prtreid` was installed with `ext_modules=[]` and `--no-deps`.
- **Runtime Dependencies:** Installed `yacs==0.1.8`, `timm==1.0.30`, `pandas==2.2.2`, `pyarrow==17.0.0`, `scipy==1.13.1`, `opencv-python-headless==4.10.0.84`, `albumentations==1.3.1`, `monai==1.4.0`, `wandb==0.30.0`, and `tensorboard==2.21.0` under strict constraints.
- **GPU Hardware Verification:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM) verified via CUDA tensor operations and single-crop forward pass.

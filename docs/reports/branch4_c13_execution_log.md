# Combination 13 (C13): Execution Log

**Date:** 2026-10-15T00:42:00+05:30 to 2026-10-15T01:10:00+05:30  
**Repository:** `C:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree`  
**Base Branch:** `exp/03-ocsort-relink` (Commit `400c3b0985269f72e0b0730c91d99ebdf11a9ce7`)  
**Active Branch:** `exp/04-quality-gated-reid`  
**Hardware Executed On:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)  
**Environment:** `.venv_sportsalgo` (Python 3.11.9, PyTorch 2.2.0+cu121)  

---

## 1. Safety Gate & Branch Initialization (Phase 1)

1. **Working Tree Verification:**
   - Ran `git status`: clean working tree on `exp/03-ocsort-relink` at commit `400c3b0`.
   - Verified that `.gitignore` contains `.venv*` and `.venv_*` rules.
   - Verified that `output/test_run` (frozen baseline) and prior experiment outputs in `experiments/c3-ocsort-relink/` remain completely untouched.
2. **Branch Creation:**
   - Executed: `git checkout -b exp/04-quality-gated-reid` from commit `400c3b0`.
   - Verified new branch HEAD: `400c3b0`.

---

## 2. C3-B Reference Run Audit (Phase 2)

1. **Artifact Verification:**
   - Run directory: `experiments/c3-ocsort-relink/C3-B_swin6_20261015_002550/`
   - Video SHA-256: `1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335` (768 frames, 1440x900).
   - Candidate checkpoint SHA-256: `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0`.
   - Stage 2b embeddings SHA-256: `44e0360cf86276d1656249769091f9bea6131655b01980492a82a928d4f0e117` (14,613 detection keys, 8,185 valid embeddings, 0 NaNs).
   - Re-linking statistics: 150 merged tracks -> 129 final tracks (21 accepted links).
   - Mean track length: 126.84 frames (vs 105.13 in C3-A).
   - Overlay video: `tracking_overlay.mp4` (61,203,556 bytes, SHA-256 `0a18aa60...`).

---

## 3. Algorithm Implementation (Phase 3)

1. **Configuration Integration:**
   - Updated `src/config.py` with `SWIN6_QUALITY_GATED_ENABLED`, `SWIN6_QUALITY_MIN_THRESH`, `SWIN6_QUALITY_FLOOR`, component weights (`w_part`, `w_scale`, `w_conf`, `w_vol`), and validation function `validate_swin6_quality_config()`.
2. **Quality Module Creation:**
   - Implemented `src/exp_det_track/postprocess/reid_quality.py`:
     - `compute_appearance_quality()`: evaluates finiteness, part visibility / part agreement, crop scale, detector confidence, and observation volume.
     - `categorize_quality()`: maps $q \in [0, 1]$ to `HIGH` ($\ge 0.70$), `MEDIUM` ($0.40 - 0.70$), `LOW` ($< 0.40$), and `INVALID` ($\le 0.0$).
     - `adaptive_fusion()`: calculates dynamic appearance weight $\alpha(q) = w_{app} \cdot \beta(q)$ with normalized weight conservation ($\alpha + w_s + w_t = 1.0$).
     - `CandidateDiagnostic`: dataclass capturing per-pair telemetry.
3. **Re-Linker Enhancement:**
   - Enhanced `src/exp_det_track/postprocess/swin6_relink.py`:
     - Extended `TrackletSummary` with crop height and detector confidence stats.
     - Added quality-gating branch in candidate association loop.
     - Preserved 100% backward compatibility when `quality_gated=False`.
4. **Stage 6 Integration:**
   - Enhanced `src/exp_det_track/stage_6_aflink.py` to forward quality-gated parameters and diagnostics list.

---

## 4. Test Suite Execution (Phase 4)

1. Authored `tests/test_quality_gated_reid.py` (16 test cases covering all edge conditions: all visible, partially occluded, unreliable, missing embeddings, NaNs, zero norms, small crops, unequal samples, weight conservation, monotonicity, and invariant preservation).
2. Ran full project test suite in `.venv_sportsalgo`:
   - `tests/test_branch3_regression.py`: 6 passed
   - `tests/test_ocsort_relink.py`: 21 passed
   - `tests/test_render_overlay_paths.py`: 8 passed
   - `tests/test_quality_gated_reid.py`: 16 passed
   - **Total:** 51 passed in 5.25s.

---

## 5. Experiment Execution & Validation (Phase 5)

1. **C13 Main Experiment Execution:**
   - Command: `python scripts/run_c13_experiment.py --variant C13`
   - Run Directory: `experiments/c13-quality-relink/C13_20261015_010446/`
   - Consumed genuine Swin6 embeddings (SHA-256 `44e0360cf...`).
   - Timing: Total tracking runtime 14.00s.
   - Re-linking results: 150 merged tracks -> 129 final tracks (21 accepted links).
   - Quality Breakdown of Accepted Links: 10 HIGH quality, 11 MEDIUM quality, 0 LOW quality.
   - Stage 9 rows: 16,380 rows, 129 tracks, 0 coordinate NaNs, 0 fragmentations.
   - Mean track length: 126.98 frames (expanded from 96.36 frames in merged / 105.13 in C3-A).
   - Overlay video: `tracking_overlay.mp4` (61,202,599 bytes, SHA-256 `101c767d...`).
   - Video Validation: 768 frames, 29.892 FPS, frame 0 decoded = True, frame mid decoded = True, status = **PASSED**.
   - Diagnostics file: `association_diagnostics.json` (787 candidates evaluated, 61 eligible, 21 accepted, 704 insufficient crops, 22 low similarity, 40 hungarian suboptimal).

2. **C13-NoAdapt Ablation D Execution:**
   - Command: `python scripts/run_c13_experiment.py --variant C13-NoAdapt`
   - Run Directory: `experiments/c13-quality-relink/C13-NoAdapt_20261015_010703/`
   - Quality evaluation enabled, but adaptive fusion disabled (fixed C3-B weights).
   - Timing: Total tracking runtime 13.88s.
   - Stage 9 rows: exactly 16,362 rows, 129 tracks, 126.837 frames mean length.
   - Overlay video: `tracking_overlay.mp4` (61,203,556 bytes, SHA-256 `0a18aa60...`).
   - Byte-identical parity with Branch 3 Genuine C3-B confirmed.

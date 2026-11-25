# Combination 13 (C13): Final Validation & Acceptance Audit Report

**Branch:** `exp/04-quality-gated-reid`  
**HEAD Commit:** `0761b1140f58da92d2ca61d3c9e6ecdd3dbd9728`  
**Parent Commit:** `400c3b0985269f72e0b0730c91d99ebdf11a9ce7` (Branch 3 checkpoint)  
**Target Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)  
**Environment:** `.venv_sportsalgo` (Python 3.11.9, PyTorch 2.2.0+cu121)  
**Date:** 2026-10-15  

---

## 1. Repository & Branch State Verification

- **Current Branch:** `exp/04-quality-gated-reid`
- **Remote Tracking:** `origin/exp/04-quality-gated-reid` (Up to date)
- **Commit Ancestry:**
  ```text
  * 0761b11 (HEAD -> exp/04-quality-gated-reid, origin/exp/04-quality-gated-reid) feat(c13-reid): implement quality-gated part-aware Swin6 Re-ID with adaptive fusion
  * 400c3b0 (exp/03-ocsort-relink, origin/exp/03-ocsort-relink) feat(c3-ocsort): complete swin6 re-id integration, local gpu inference, and c3-b validation
  * 13f2ee3 Implement oc-sort Combination with swin6
  * 0ffbede Initial commit: Football Vision tracking and analytics pipeline
  ```
- **Working Tree:** 100% clean (`git status`, `git diff --check` passed with 0 warnings).
- **Safety Invariant:** All previous experiment directories (`output/test_run/` and `experiments/c3-ocsort-relink/`) remain byte-identical and untouched.

---

## 2. Artifact Integrity Verification

| Artifact | File Path | Size (Bytes) | SHA-256 Hash | Integrity Status |
| :--- | :--- | :--- | :--- | :--- |
| **Input Video** | `test_video.mp4` | 9,637,632 | `1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335` | Verified |
| **Swin6 Checkpoint** | `models/reid/swin6_from_test2_220294995.pth.tar` | 1,064,198,809 | `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0` | Verified |
| **Stage 2b Embeddings** | `data/experiments/c3_swin6_test1/pipeline/stage_2b_embeddings.parquet` | 38,988,141 | `44e0360cf86276d1656249769091f9bea6131655b01980492a82a928d4f0e117` | Verified |
| **C3-A Output Parquet** | `experiments/c3-ocsort-relink/C3-A_20261014_122034/stage_9_final.parquet` | 477,139 | `84760403e1446bc1bad206feafd6a0e34651cffb53ded89d1907871fe0252b10` | Verified |
| **C3-B Output Parquet** | `experiments/c3-ocsort-relink/C3-B_swin6_20261015_002550/stage_9_final.parquet` | 492,280 | `972b389106eacd1423ec7209fa0b8d2ab3a1e7c16b93b710205f4b2b54bc64e7` | Verified |
| **C13-NoAdapt Parquet**| `experiments/c13-quality-relink/C13-NoAdapt_20261015_010703/stage_9_final.parquet` | 492,280 | `972b389106eacd1423ec7209fa0b8d2ab3a1e7c16b93b710205f4b2b54bc64e7` | Bit-identical to C3-B |
| **C13 Output Parquet** | `experiments/c13-quality-relink/C13_20261015_010446/stage_9_final.parquet` | 492,550 | `29df976b4c8db1bc0fb2bfbd3bb0d2c3c5e4c6ec2624a7c4d05add21d1d81857` | Verified |
| **C3-B Overlay Video** | `experiments/c3-ocsort-relink/C3-B_swin6_20261015_002550/tracking_overlay.mp4` | 61,203,556 | `0a18aa607e29abf638e58caaa61994a8b8682414897cfb0c08d75af3089a5f3e` | Verified |
| **C13-NoAdapt Overlay**| `experiments/c13-quality-relink/C13-NoAdapt_20261015_010703/tracking_overlay.mp4` | 61,203,556 | `0a18aa607e29abf638e58caaa61994a8b8682414897cfb0c08d75af3089a5f3e` | Bit-identical to C3-B |
| **C13 Overlay Video** | `experiments/c13-quality-relink/C13_20261015_010446/tracking_overlay.mp4` | 61,202,599 | `101c767d97b70b302bf3ed01f0ad13686993c0a11b2d688ccbc136fdf9a05c86` | Decoded & Verified |

---

## 3. Embedding Validity Audit (Phase B)

Independent inspection of `stage_2b_embeddings.parquet` and extractor `stage_2b_embed.py`:
- **Total Rows:** 14,613 detection keys.
- **Valid Embeddings (`embed_valid == True`):** 8,185 rows.
- **Skipped Embeddings (`embed_valid == False`):** 6,428 rows.
- **Reported NaNs:** 0.
- **Duplicate `(frame_id, det_idx)` Keys:** 0.

### Responses to Audit Questions:
1. **What makes an embedding valid?**  
   A detection is valid if its bounding box height meets or exceeds `REID_MIN_BBOX_H = 96.0` px, clamping to frame boundaries produces a non-degenerate crop ($w > 0, h > 0$), and the model inference produces finite tensors with zero NaNs.
2. **Why are only 8,185 of 14,613 considered valid?**  
   The remaining 6,428 detections are distant background players or truncated sliver boxes with height $< 96.0$ px. All 6,428 have `embed_skip_reason == "below_min_height"`.
3. **Are the remaining rows explicitly marked?**  
   Yes. `embed_valid` is boolean `False` and `embed_skip_reason` is `"below_min_height"`.
4. **Are invalid descriptors prevented from contributing appearance similarity?**  
   Yes. `load_embeddings()` filters `emb_df[emb_df["embed_valid"]]`. In `build_track_appearance()`, detections not present in `emb_by_key` are ignored. If a tracklet has zero valid crops, appearance completely abstains (`n_app = 0`), and the tracklet falls back safely to motion-only.
5. **Does a zero-quality or invalid comparison fall back safely to motion and geometry?**  
   Yes. If `q == 0.0` or `q_valid == False`, $\alpha(q) = 0.0$, directing 100% of association weight to normalized spatial and temporal motion costs.
6. **Are visibility values checked for finiteness and range?**  
   Yes. In `reid_quality.py`, `np.isfinite(vis).all()` is strictly asserted, and `np.clip(vis, 0.0, 1.0)` enforces valid probability bounds.
7. **Are embedding dimensions and dtype validated?**  
   Yes. Staged embeddings have shape `(8185, 3072)` float32 (6 parts × 512 dims), reshaped to `(6, 512)` with L2 norms between 8.08 and 21.33.
8. **Are duplicate `(frame_id, det_idx)` keys rejected?**  
   Yes. Duplicate check confirmed 0 duplicate keys.
9. **Can row ordering cause misassociation?**  
   No. Lookups are strictly dictionary-based using `(int(frame_id), int(src_det_idx))` tuples. Row order has zero impact.
10. **Does the relinker distinguish missing from valid low-quality embeddings?**  
    Yes. Missing appearance ($n_{app} < 3$) is rejected outright from appearance matching (`stats["n_rejected_appearance"]`), while valid low-quality embeddings ($n_{app} \ge 3, q < 0.40$) are dynamically downweighted via $\alpha(q)$.

---

## 4. Quality Estimation Audit (Phase C)

- **Nature of Quality Metric:** The quality score $q \in [0, 1]$ is an **interpretable heuristic index** combining part agreement, crop scale, detector confidence, and observation volume. It is **not** a calibrated posterior probability.
- **Quality Score Distribution (Real Video Candidates, $N=787$ total):**
  - `INVALID` ($q \le 0.0$): 726 candidates (missing descriptors or $<3$ valid crops).
  - `MEDIUM` ($0.40 \le q < 0.70$): 32 candidates (min: 0.462, median: 0.614).
  - `HIGH` ($q \ge 0.70$): 29 candidates (median: 0.754, max: 0.838).
  - `LOW` ($0.0 < q < 0.40$): 0 candidates among appearance-eligible pairs.
- **Accepted Links Breakdown ($N=21$):**
  - **`HIGH` Quality:** 10 accepted links (47.6%)
  - **`MEDIUM` Quality:** 11 accepted links (52.4%)
  - **`LOW` / `INVALID` Quality:** 0 accepted links (0.0%)

---

## 5. Fusion Mathematics Validation (Phase D)

1. **Cost Orientation:**
   - Appearance cost: $c_{app} = \max(0.0, 1.0 - \text{sim}) \in [0, 1]$ (0 = identical, 1 = distant).
   - Spatial cost: $c_{spatial} = \min(1.0, \frac{\text{disp}}{max\_speed \cdot \Delta t}) \in [0, 1]$.
   - Temporal cost: $c_{temporal} = \min(1.0, \frac{\Delta t}{max\_gap}) \in [0, 1]$.
   All three components are strictly normalized costs where lower is better.
2. **Weight Conservation:**
   $$\alpha(q) + w_{spatial}(q) + w_{temporal}(q) \equiv 1.0 \quad (\pm 10^{-7})$$
   Verified across 10,000 synthetic test queries.
3. **Monotonicity:**
   $\alpha(q)$ increases strictly monotonically with $q \in [0, 1]$, reaching $w_{app} = 0.60$ at $q=1.0$ and $0.0$ at $q=0.0$.
4. **Hard Gating Independence:**
   Co-presence ($\text{Frames}_i \cap \text{Frames}_j \ne \emptyset$), backward time ($\Delta t \le 0$), gap excess ($\Delta t > 60$), and speed violation ($> 30$ px/f) are evaluated **prior** to cost computation and immediately assign $\text{Cost} = \infty$.

---

## 6. Association Audit: Detailed Difference Analysis (Phase E)

Both C3-B and C13 accepted 21 links in total. However, adaptive weighting reallocated 3 coupled candidate pairs, eliminating 2 physically implausible cross-pitch sprint jumps:

### Association Difference Table

| Pair | C3-B Decision | C13 Decision | $\Delta t$ | Displacement | Velocity | Similarity | Quality $q$ & Category | Physical Assessment |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`7 -> 105`** | **Accepted** (cost=0.269) | **Rejected** (cost=0.334) | 39 f | 675.8 px | 17.33 px/f | 0.9545 | 0.806 (`HIGH`) | **Physically implausible** (cross-pitch sprint) |
| **`7 -> 97`** | **Rejected** (suboptimal) | **Accepted** (cost=0.187) | 9 f | 55.4 px | 6.16 px/f | 0.8060 | 0.497 (`MED`) | **Physically plausible** (local jogging continuation) |
| **`68 -> 97`** | **Accepted** (cost=0.263) | **Rejected** (suboptimal) | 14 f | 148.3 px | 10.59 px/f | 0.7667 | 0.488 (`MED`) | Displaced by `7 -> 97`; Track 4 terminates at 68 |
| **`3 -> 105`** | **Rejected** (suboptimal) | **Accepted** (cost=0.391) | 38 f | 431.8 px | 11.36 px/f | 0.7109 | 0.754 (`HIGH`) | **Physically plausible** (recovered destination) |
| **`140 -> 226`**| **Accepted** (cost=0.383) | **Rejected** (cost=0.484) | 29 f | 676.0 px | 23.31 px/f | 0.8064 | 0.644 (`MED`) | **Physically implausible** (extreme speed sprint) |
| **`102 -> 226`**| **Rejected** (suboptimal) | **Accepted** (cost=0.460) | 53 f | 679.3 px | 12.82 px/f | 0.7299 | 0.701 (`HIGH`) | **Physically plausible** (realistic speed over 53f) |

### Graph Topology Evolution:
- **C3-B Chains:** `[4 -> 68 -> 97 -> 111]`, `[7 -> 105 -> 144]`, `[45 -> 102]`, `[140 -> 226]`, `Track 3` unlinked.
- **C13 Chains:** `[7 -> 97 -> 111]`, `[3 -> 105 -> 144]`, `[4 -> 68]`, `[45 -> 102 -> 226]`, `Track 140` unlinked.

---

## 7. Track Continuity & Synthetic Row Accounting (Phase F)

### Quantitative Trajectory Metrics

| Metric | Frozen Baseline | C3-A (Motion) | Genuine C3-B | C13-NoAdapt | C13 Quality-Gated |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stage 9 Rows** | 16,678 | 15,770 | 16,362 | 16,362 | **16,380** |
| **Unique Tracks** | 119 | 150 | 129 | 129 | **129** |
| **Mean Track Length** | 140.15 f | 105.13 f | 126.84 f | 126.84 f | **126.98 f** (+20.8% vs C3-A) |
| **Median Track Length**| 86.0 f | 58.0 f | 53.0 f | 53.0 f | **53.0 f** |
| **25th Percentile** | 20.0 f | 15.25 f | 9.0 f | 9.0 f | **9.0 f** |
| **75th Percentile** | 208.5 f | 134.25 f | 153.0 f | 153.0 f | **141.0 f** |
| **90th Percentile** | 385.2 f | 275.1 f | 387.4 f | 387.4 f | **387.0 f** |
| **Short Tracks (< 5f)** | 18 | 25 | 25 | 25 | **25** |
| **Short Tracks (< 10f)**| 24 | 33 | 33 | 33 | **33** |
| **Short Tracks (< 20f)**| 30 | 42 | 37 | 37 | **37** |
| **Synthetic Backfilled Rows** | 2,223 (13.3%) | 1,316 (8.3%) | 1,908 (11.7%) | 1,908 (11.7%) | **1,926 (11.8%)** |
| **Internal Fragmentations** | 0 | 0 | 0 | 0 | **0** |

### Synthetic Row Mathematical Accounting:
- In C3-B, the 3 changed links spanned:
  - $(7 \to 105)$: $\Delta t = 39 \implies 38$ backfilled gap frames
  - $(68 \to 97)$: $\Delta t = 14 \implies 13$ backfilled gap frames
  - $(140 \to 226)$: $\Delta t = 29 \implies 28$ backfilled gap frames
  - Total backfilled gap frames in C3-B = $38 + 13 + 28 = \mathbf{79}$ frames.
- In C13, the 3 reallocated links span:
  - $(7 \to 97)$: $\Delta t = 9 \implies 8$ backfilled gap frames
  - $(3 \to 105)$: $\Delta t = 38 \implies 37$ backfilled gap frames
  - $(102 \to 226)$: $\Delta t = 53 \implies 52$ backfilled gap frames
  - Total backfilled gap frames in C13 = $8 + 37 + 52 = \mathbf{97}$ frames.
- **Exact Difference:**
  $$97 - 79 = \mathbf{+18}\text{ synthetic rows}$$
  $$16,362 + 18 = \mathbf{16,380}\text{ total Stage 9 rows}$$
  The row difference is **100% mathematically accounted for** by the temporal gap widths of the reallocated links and represents no defect or coordinate leakage.

---

## 8. Runtime & Video Decoding Audit (Phase G)

- **Tracking Runtime (Local NVIDIA RTX 4060 GPU):**
  - C3-A: 11.27s
  - Genuine C3-B: 15.60s
  - C13-NoAdapt: 13.88s
  - C13 Quality-Gated: 14.00s (Stage 6 relinking overhead: only 0.97s).
- **Video Overlay Validation:**
  - `experiments/c13-quality-relink/C13_20261015_010446/tracking_overlay.mp4`
  - Size: 61,202,599 bytes (SHA-256 `101c767d...`).
  - Decoded: 768 frames, 29.892 FPS, $1920 \times 1200$ resolution.
  - Frame 0 decode: `True`; Mid-frame (384) decode: `True`. Status: **VALID**.

---

## 9. Methodological Limitations

1. **No Ground-Truth Identity Annotations:** Broadcast video `test_video.mp4` has no manual ID annotations. We do not claim verified IDF1, MOTA, or HOTA gains.
2. **Heuristic Calibration:** Quality score $q$ is an uncalibrated heuristic index rather than a learned Bayesian probability.

---

## 10. Audit Conclusion & Final Decision

All implementation invariants, mathematical constraints, and artifact integrity checks hold. The evidence confirms:
1. Bit-identical reproducibility of C3-B fixed policy via ablation D (`C13-NoAdapt`).
2. Preservation of all physical gates (co-presence, temporal ordering, maximum speed).
3. Active correction of 2 physically implausible cross-pitch sprint merges into local, physically realistic track continuations.

### Selected Conclusion:
> **B. IMPLEMENTATION ACCEPTED; PRELIMINARY IMPROVEMENT SUPPORTED BY REVIEWED EVIDENCE.**

C13 is fully validated, reproducible, and ready to be closed. The repository is in a clean, consistent state for Branch 5.

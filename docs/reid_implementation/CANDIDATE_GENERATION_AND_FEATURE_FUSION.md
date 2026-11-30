# Audit-Validated Candidate Generation and Multi-Cue Feature Fusion

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx` (§§ 7, 8.5, 8.6, 9.3)  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Primary Source Modules:**  
- [`src/exp_det_track/candidate_generator.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/candidate_generator.py)
- [`src/exp_det_track/multi_cue_fusion.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/multi_cue_fusion.py)
**Audit Directory:** [`experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045/`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045/)  

---

## 1. Executive Summary & Objective

Prompt 6 continues the implementation of the SportsAlgo Re-Identification pipeline on branch `exp/05-deep-eiou-reliable-reid`. Building upon the quality-aware multi-exemplar appearance galleries established in Prompt 5, this milestone implements the next two architectural layers:

1. **Tracklet-Level Candidate Edge Generation:** Forming plausible directed tracklet pairs $(src \to dst)$ obeying temporal causality, physical velocity bounds, and hard co-presence constraints.
2. **Multi-Cue Feature Construction:** Extracting and structuring appearance, spatial, motion, temporal, and quality cues into typed, model-ready feature records with explicit representation of missing and unreliable evidence.

**Core Principle:** Candidate generation optimizes for high recall of genuine physical player identity matches without premature visual rejection. Multi-cue feature construction strictly preserves the distinction between measured evidence, missing evidence, and unreliable evidence.

---

## 2. Preflight Audit: Resolution of Prompt 5 Gallery Accounting

Before implementing candidate generation, an independent forensic preflight was conducted on the Prompt 5 artifacts (`experiments/exp05-deep-eiou-reid/identity_memory_20261110_110235/`):

### 2.1 The 275 vs. 220 Accounting Discrepancy
- **Physical Row Count in `identity_gallery.parquet`:** Exactly **275 rows**.
- **Unique Source Detection Keys:** Exactly **275 keys** (0 duplicates).
- **Unique Confirmed Tracklets in Gallery:** **64 tracklets** with $K \ge 1$ exemplars + **27 tracklets** with $K = 0$ (`APPEARANCE_STARVED`), totaling **91 tracklets**.
- **Per-Tracklet Distribution in `tracklet_gallery_summary.parquet`:**
  - $K = 5$: 49 tracklets ($49 \times 5 = 245$ exemplars)
  - $K = 4$: 1 tracklet ($1 \times 4 = 4$ exemplars)
  - $K = 3$: 5 tracklets ($5 \times 3 = 15$ exemplars)
  - $K = 2$: 2 tracklets ($2 \times 2 = 4$ exemplars)
  - $K = 1$: 7 tracklets ($7 \times 1 = 7$ exemplars)
  - $K = 0$: 27 tracklets ($27 \times 0 = 0$ exemplars)
  - **Sum of Exemplars:** $245 + 4 + 15 + 4 + 7 + 0 = \mathbf{275}$.
- **Root Cause:** The discrepancy was purely a textual presentation error in the previous assistant's chat response message, which inadvertently substituted numbers from Prompt 4's appearance audit ($38$ starved / $38$ moderate) into the distribution text table. The physical Parquet artifacts on disk and the generated `IDENTITY_MEMORY_REPORT.md` on disk have always contained the correct, fully reconciled distribution summing to exactly 275.
- **Maximum Capacity Verification:** Every tracklet satisfies $K \le 5$ (maximum observed $K = 5$).

### 2.2 Gallery Status Policy & Verification
In `identity_memory.py`, status assignment follows a mutually exclusive, deterministic policy:
```python
if is_frozen:
    status = GalleryStatus.FROZEN
elif len(selected_exemplars) >= 3 or (len(selected_exemplars) >= 1 and mean_quality >= 0.65):
    status = GalleryStatus.READY
elif len(selected_exemplars) >= 1:
    status = GalleryStatus.LIMITED
else:
    status = GalleryStatus.APPEARANCE_STARVED
```
Across all 91 tracklets:
- **`READY`:** 55 tracklets ($60.4\%$)
- **`LIMITED`:** 9 tracklets ($9.9\%$)
- **`APPEARANCE_STARVED`:** 27 tracklets ($29.7\%$)
- Every tracklet has exactly one status.

---

## 3. Module A: Tracklet-Level Candidate Generation

### 3.1 Entity Representation & Trajectory Summaries
The unit of long-term identity matching is the **tracklet**, not individual detections. Each tracklet is identified by its full composite key `(sequence_id, tracker_run_id, tracker_name, tracklet_id)`.

For each tracklet, genuine online observations are aggregated into a `TrackletTrajectorySummary`:
- Boundary geometry: `first_box`, `last_box`, `first_center`, `last_center`.
- Bounding-box statistics: mean, median, and std of width and height.
- Robust terminus velocity estimation:
  - Uses the Theil-Sen estimator (median of pairwise slopes over the tail window $W \le 10$ frames) to prevent single-point detection noise from biasing velocity.
  - Produces velocity vector $(v_x, v_y)$ in px/frame, speed magnitude, motion direction angle $\theta$, and support reliability flag `motion_reliable`.
- Synthetic observation isolation: Any synthetic/interpolated observation (`is_synthetic = True`) is excluded from boundary coordinates and velocity estimation.

### 3.2 Temporal Horizon & Causality Gating
For any ordered pair of tracklets $(A, B)$ with $A \ne B$:
$$\Delta t = B.\text{start\_frame} - A.\text{end\_frame}$$

1. **Negative Gap ($\Delta t < 0$):** Temporally overlapping tracklets co-exist in time. Because one physical player cannot occupy two locations simultaneously, they are tagged as cannot-link edges:
   - `cannot_link = True`, `cannot_link_reason = "co_present_overlap"`, `eligible = False`, `exclusion_reason = "temporal_overlap"`.
2. **Boundary-Touching Gap ($\Delta t = 0$):** Tracklets co-exist on the boundary frame:
   - `cannot_link = True`, `cannot_link_reason = "co_present_touching"`, `eligible = False`.
3. **Horizon-Exceeded Gap ($\Delta t > 150$ frames):** Exceeds the configurable temporal search window ($6.0$ seconds at 25 fps):
   - `eligible = False`, `exclusion_reason = "gap_exceeded"`.
4. **Feasible Gap ($1 \le \Delta t \le 150$ frames):** Plausible temporal candidate; forwarded to physical velocity gating.

### 3.3 Physical Velocity Feasibility Gating
For candidate pairs with $1 \le \Delta t \le 150$:
$$d = \| B.\text{first\_center} - A.\text{last\_center} \|_2$$
$$s_{\text{req}} = \frac{d}{\Delta t} \quad (\text{px/frame})$$

- If $s_{\text{req}} > \text{max\_speed\_px\_per\_frame}$ ($30.0$ px/frame, or $750$ px/s at 25 fps):
  - `eligible = False`, `exclusion_reason = "speed_exceeded"`.
- Otherwise:
  - `eligible = True`, `candidate_generation_reason = "spatiotemporal_window"`.

### 3.4 100% Candidate Disposition Accounting
For the 91 confirmed tracklets, exactly $91 \times 90 = 8,190$ directed pairs were evaluated:
- **Eligible Candidates:** **834 pairs** ($10.2\%$)
- **Rejected: Temporal Overlap (Cannot-Link):** **5,426 pairs** ($66.3\%$)
- **Rejected: Temporal Gap Exceeded ($> 150$ frames):** **1,690 pairs** ($20.6\%$)
- **Rejected: Speed Exceeded ($> 30.0$ px/frame):** **240 pairs** ($2.9\%$)
- **Accounting Delta ($\Delta$):** Exactly **0** (verified in `candidate_generation_manifest.json`).

---

## 4. Module B: Multi-Cue Feature Construction

Features are constructed across five distinct evidence families, without prematurely collapsing them into a single scalar score:

### 4.1 Appearance Features (Swin6 3,072-Dimensional Descriptors)
- Evaluated across Prompt 5 multi-exemplar galleries ($K \le 5$).
- **Metrics Extracted:**
  - `cos_sim_anchor`: Cosine similarity between tracklet anchors (Exemplar 0).
  - `cos_sim_max`: Maximum similarity over all $K_a \times K_b$ pairs.
  - `cos_sim_mean`: Mean pairwise similarity over all $K_a \times K_b$ pairs.
  - `cos_sim_min`: Minimum pairwise similarity.
  - `cos_sim_std`: Spread/standard deviation across pairwise similarities.
  - `num_comparisons`: Exactly $K_a \times K_b$.
  - `src_gallery_size`, `dst_gallery_size`, `src_anchor_quality`, `dst_anchor_quality`.
- **Appearance Reliability $r_{\text{app}} \in [0, 1]$:**
  $$r_{\text{app}} = \sqrt{q_{\text{anchor}, a} \cdot q_{\text{anchor}, b}} \cdot \min\left(1.0, \sqrt{\frac{\min(K_a, K_b)}{3.0}}\right)$$
- **Zero-Filled Visibility Handling:** Preserves `visibility_mode = "unmasked_fallback"` and `visibility_available = False`. Equal-weight unmasked cosine similarity is evaluated over the full 3,072-dimensional vector.

### 4.2 Spatial Features
- `raw_pixel_distance`: Displacement $d = \| c_{\text{dst}} - c_{\text{src}} \|$.
- `normalized_pixel_distance`: $d / \bar{h}$ where $\bar{h} = (h_a + h_b) / 2$.
- `predicted_center_distance`: Displacement from extrapolated position $\hat{c}_{\text{dst}} = c_{\text{src}} + v_{\text{src}} \cdot \Delta t$ to observed $c_{\text{dst}}$.
- `normalized_predicted_distance`: $d_{\text{pred}} / \bar{h}$.
- `endpoint_iou`: Bounding box IoU between $A$'s last box and $B$'s first box.
- Scale consistency ratios in $(0, 1]$: `width_ratio`, `height_ratio`, `area_ratio`, `aspect_ratio_diff`.
- `r_spatial`: Exponential decay $r_{\text{spatial}} = \exp(-\Delta t / 75.0) \in [0, 1]$.

### 4.3 Motion Features
- `src_speed`, `dst_speed`, `speed_ratio`.
- `direction_cosine`: $\cos(\theta_a, \theta_b) = \frac{v_a \cdot v_b}{\|v_a\| \cdot \|v_b\| + \epsilon}$.
- `displacement_direction_cosine`: Alignment between $v_a$ and displacement vector $(c_{\text{dst}} - c_{\text{src}})$.
- `r_motion`: Exponential decay $r_{\text{motion}} = \exp(-\Delta t / 50.0)$ if both estimates are reliable, else $0.0$.

### 4.4 Temporal Features
- `gap_frames`: $\Delta t$.
- `gap_seconds`: $\Delta t / 25.0$.
- `src_duration_frames`, `dst_duration_frames`, `duration_ratio`.
- `temporal_decay_factor`: $\exp(-\Delta t / 50.0)$.
- `r_temporal`: $\exp(-\Delta t / 100.0) \in [0, 1]$.

### 4.5 Observation Quality Features
- `src_mean_quality`, `dst_mean_quality`.
- `joint_appearance_quality`: $\sqrt{q_a \cdot q_b}$.
- `src_mean_crop_height`, `dst_mean_crop_height`.

---

## 5. Module C: Missing-Data and Appearance-Starved Handling

A central requirement of Prompt 6 is that **missing visual evidence must never be interpreted as negative visual evidence**:

1. **Explicit Availability Flags:**
   - `appearance_available`: `False` when $K_a = 0$ or $K_b = 0$.
   - `motion_available`: `False` when tracklet duration $< 3$ frames.
2. **Preservation of NaNs:**
   - For appearance-starved pairs, cosine metrics (`cos_sim_anchor`, `cos_sim_max`, `cos_sim_mean`, `cos_sim_min`, `cos_sim_std`) are stored as `NaN` (null in Parquet).
   - They are **never** populated with $0.0$, which would falsely represent orthogonal appearance.
3. **Appearance Reliability Nullification:**
   - For appearance-starved pairs, $r_{\text{app}} = 0.0$.
4. **Candidate Eligibility Retention:**
   - All 404 eligible candidate pairs involving at least one appearance-starved tracklet remain **100% eligible** for long-term re-ID, evaluated purely on spatial, motion, scale, and temporal continuity.

### Breakdown of Eligible Candidates by Category
| Candidate Category | Eligible Pairs | Appearance Available | Motion Available | Mean Gap (frames) | Mean Norm Dist ($\times h$) |
|:---|---:|---:|---:|---:|---:|
| `READY-to-READY` | 317 | 317 (100.0%) | 317 (100.0%) | 76.1 | 4.63 |
| `READY-to-LIMITED` | 68 | 68 (100.0%) | 68 (100.0%) | 87.1 | 7.30 |
| `LIMITED-to-READY` | 37 | 37 (100.0%) | 37 (100.0%) | 87.1 | 6.45 |
| `LIMITED-to-LIMITED` | 8 | 8 (100.0%) | 8 (100.0%) | 85.5 | 7.70 |
| `READY-to-APPEARANCE_STARVED` | 114 | 0 (0.0%) | 114 (100.0%) | 88.2 | 5.89 |
| `APPEARANCE_STARVED-to-READY` | 176 | 0 (0.0%) | 176 (100.0%) | 84.1 | 7.57 |
| `LIMITED-to-APPEARANCE_STARVED` | 16 | 0 (0.0%) | 16 (100.0%) | 98.7 | 15.25 |
| `APPEARANCE_STARVED-to-LIMITED` | 31 | 0 (0.0%) | 31 (100.0%) | 82.8 | 7.98 |
| `APPEARANCE_STARVED-to-APPEARANCE_STARVED` | 67 | 0 (0.0%) | 67 (100.0%) | 88.5 | 9.45 |
| **TOTAL** | **834** | **430 (51.6%)** | **834 (100.0%)** | **82.6** | **6.46** |

---

## 6. Artifact Inventory

All artifacts are deterministically generated in `experiments/exp05-deep-eiou-reid/candidate_features_20261110_114045/`:

1. **`candidate_pairs.parquet` (834 rows):** The 834 eligible candidate pairs with summary metrics, category classifications, and availability flags.
2. **`candidate_pair_features.parquet` (8,190 rows):** Complete multi-cue feature dataset for all 8,190 evaluated directed pairs.
3. **`tracklet_candidate_summary.parquet` (91 rows):** Tracklet-level connectivity and degree summary.
4. **`candidate_rejection_audit.parquet` (7,356 rows):** Full accounting of all rejected pairs with exact rejection codes.
5. **`candidate_feature_missingness.parquet` (9 rows):** Missingness and coverage statistics across all 9 category combinations.
6. **`candidate_generation_manifest.json`:** Provenance manifest with SHA-256 hashes of all inputs and outputs.
7. **`CANDIDATE_FEATURE_REPORT.md`:** Comprehensive execution and analytical report.

---

## 7. Verification and Test Results

Two new dedicated test suites were implemented:
- [`tests/test_candidate_generator.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/tests/test_candidate_generator.py) (11 tests):
  - Trajectory summary construction, boundary geometry, and velocity estimation.
  - Synthetic observation exclusion.
  - Temporal causality, positive gap horizon, and gap exceeding.
  - Co-present overlapping tracklets and cannot-link tagging.
  - Physical velocity gating and speed exceeded rejection.
  - Appearance-starved retention.
  - Full disposition determinism and accounting ($\Delta = 0$).
- [`tests/test_multi_cue_fusion.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/tests/test_multi_cue_fusion.py) (10 tests):
  - Bounding box IoU corner cases.
  - Swin6 3,072-dimensional cosine similarity across multi-exemplar galleries.
  - Single-exemplar gallery ($K=1$) zero-variance handling.
  - Appearance-starved NaN preservation and explicit missingness reasons.
  - Spatial distance normalization and velocity prediction error.
  - Motion direction cosine and displacement direction alignment.
  - Temporal decay and duration ratios.
  - Strict contract validation via `validate_candidate_pair()`.
  - 1D feature vector assembly with and without model imputation.

### Full Regression Suite
```
tests/test_candidate_generator.py ...........                              [  7%]
tests/test_multi_cue_fusion.py ..........                                 [ 14%]
tests/test_identity_memory.py ....................................         [ 40%]
tests/test_deep_eiou.py ...................                                [ 53%]
tests/test_reid_appearance_quality.py ............                          [ 61%]
tests/test_reid_contracts.py .................                             [ 73%]
tests/test_quality_gated_reid.py ................                           [ 85%]
tests/test_ocsort_relink.py .....................                           [100%]

============================= 142 passed in 2.59s ==============================
```
- **Total Tests Passing:** **142 passed, 0 failed, 0 regressions (100% pass rate).**

---

## 8. Limitations & Scope Enforcement

1. **No Calibrated Match Scoring:** Prompt 6 strictly stopped at feature construction. No logistic regression, Platt scaling, or match probabilities were computed.
2. **No Hungarian Assignment or Identity Merging:** Tracklet identities remain unmerged; no canonical IDs were assigned.
3. **Unmasked Visibility Fallback:** Because Stage 2b embeddings have zero-filled visibility vectors, part-visibility weighting remains inactive (`visibility_mode = "unmasked_fallback"`).
4. **Camera Compensation Invariant:** Trajectory centers and velocities are currently in image coordinates. ORB camera compensation can be incorporated in future calibration if pitch homography is validated.


# BoT-SORT + Swin6 Re-ID + Global Motion Compensation (GMC)
## End-to-End Implementation, Architecture & Ablation Evaluation
**Repository:** `SportsAlgo_working_pipeline`  
**Branch:** `exp/02-botsort-swin6`  
**Baseline Reference:** `mot-baseline-v1` (Commit `0ffbede`)  
**Target Video:** `test_video.mp4` (768 frames, 1920x1200, 29.89 FPS)  

---

## 1. Executive Summary & Problem Formulation

### 1.1 The MOT Challenge in Professional Football
Multi-Object Tracking (MOT) in broadcast football footage presents distinct computer vision hurdles that break standard tracking algorithms:
1. **Severe Occlusions & Density:** Players regularly overlap during tackles, set pieces, and wall formations. High-confidence bounding boxes merge, drop, or switch owners.
2. **Detection Score Collapse:** During heavy physical contact or motion blur, detector confidence scores often drop below typical acceptance thresholds ($0.6$), causing naive trackers to lose tracks prematurely.
3. **Camera Ego-Motion:** Broadcast cameras pan, tilt, and zoom rapidly to track ball movement. Without camera motion compensation, the Kalman filter's linear constant-velocity assumptions drift drastically, placing predicted bounding boxes dozens of pixels away from the player's true position.
4. **Visual Ambiguity & Team Kits:** Standard single-vector Re-ID extractors struggle because all outfield teammates wear identical jerseys and shorts. When two teammates cross, purely spatial trackers frequently switch IDs.

### 1.2 Combination 2: The BoT-SORT Triad
Combination 2 introduces **BoT-SORT** (*Robust Associations Multi-Pedestrian Tracker*, Aharon et al., 2022) with two complementary mechanisms adapted specifically for dense football analytics:
```
+-----------------------------------------------------------------------------------------+
|                                    BoT-SORT TRIAD                                       |
+-----------------------------------------------------------------------------------------+
|  1. Two-Tier Confidence Association                                                     |
|     - High-Confidence Tier (c >= 0.60): Motion + Swin6 Appearance Fusion + Gate         |
|     - Low-Confidence Tier (0.35 <= c < 0.60): Geometry-Only Recovery                    |
|     - Tentative Track Matching: High-confidence unmatched detections                    |
+-----------------------------------------------------------------------------------------+
|  2. Swin6 Part-Based Appearance Gating                                                  |
|     - 6-part anatomical body embeddings (K=6, D=512)                                    |
|     - Separate appearance rejection gate: spatial IoU cannot override conflicting Re-ID |
|     - Normalized running appearance accumulator across confirmed tracks                 |
+-----------------------------------------------------------------------------------------+
|  3. Global Motion Compensation (GMC)                                                    |
|     - FAST feature detector + ORB descriptors on 4x downscaled frames                   |
|     - RANSAC-estimated 2x3 affine camera transformation matrix                          |
|     - Direct Kalman prediction state warping prior to spatial cost calculation          |
+-----------------------------------------------------------------------------------------+
```

---

## 2. Complete Architectural Pipeline

In this repository, tracking operates in a modular 9-stage offline pipeline. BoT-SORT replaces the tracking core in **Stage 3 (Forward Tracker)** and **Stage 4 (Backward Tracker)** while strictly preserving baseline backward compatibility.

```mermaid
flowchart TD
    subgraph Inputs
        V[test_video.mp4]
        S1[Stage 1: YOLO Detections]
        S2[Stage 2: Per-frame NMS]
        S2B[Stage 2B: Swin6 Re-ID Embeddings]
    end

    subgraph "BoT-SORT Tracking Core (Stage 3 & 4)"
        GMC[Global Motion Compensation<br/>FAST + ORB Warp]
        KF[Kalman Prediction<br/>State Center Warping]
        PART[Confidence Partition<br/>High: c >= 0.6 | Low: 0.35 <= c < 0.6]
        
        M1[Tier 1 Association<br/>Fused Cost: IoU + Swin6 Cosine<br/>Hard Appearance Gate]
        M2[Tier 2 Recovery<br/>Remaining Tracks + Low-Conf Dets<br/>Geometry-Only IoU]
        M3[Tier 3 Promotion<br/>Remaining High Dets + Tentative Tracks]
        ACC[Appearance Accumulator<br/>L2-Normalized Running Descriptor]
    end

    subgraph "Downstream Offline Pipeline"
        S5[Stage 5: Forward-Backward Track Merge]
        S6[Stage 6: AFLink Global Re-Stitching]
        S7[Stage 7: Kalman/Interpolation Backfill]
        S8[Stage 8: GSI Smoothing tau=5]
        S9[Stage 9: Final Parquet & Overlay Emit]
    end

    V --> GMC
    S1 --> S2
    S2 --> PART
    S2B -.-> M1
    GMC --> KF
    KF --> M1
    PART --> M1
    PART --> M2
    PART --> M3
    M1 --> M2 --> M3 --> ACC
    ACC --> S5 --> S6 --> S7 --> S8 --> S9
```

---

## 3. Mathematical & Algorithmic Foundations

### 3.1 Two-Tier Detection Partitioning
Incoming detections $\mathcal{D} = \{d_j\}_{j=1}^M$ on frame $t$ are partitioned according to confidence thresholds:
$$\mathcal{D}_{\text{high}} = \{ d_j \in \mathcal{D} \mid \text{conf}(d_j) \ge \tau_{\text{high}} \} \quad (\tau_{\text{high}} = 0.60)$$
$$\mathcal{D}_{\text{low}} = \{ d_j \in \mathcal{D} \mid \tau_{\text{low}} \le \text{conf}(d_j) < \tau_{\text{high}} \} \quad (\tau_{\text{low}} = 0.35)$$
Detections with $\text{conf}(d_j) < \tau_{\text{low}}$ are filtered out as detector noise.

### 3.2 Tier 1 Association: Motion + Appearance Fusion
Active, confirmed tracks $\mathcal{T}_{\text{active}}$ are matched against $\mathcal{D}_{\text{high}}$ using a fused cost matrix $C \in \mathbb{R}^{|\mathcal{T}| \times |\mathcal{D}_{\text{high}}|}$.

#### Spatial Cost
$$D_{\text{iou}}(T_i, d_j) = 1 - \text{IoU}(\text{box}(T_i), \text{box}(d_j))$$

#### Appearance Cost (Swin6 Multi-Part Cosine Distance)
Each track $T_i$ maintains a running 6-part feature matrix $\mathbf{F}_{T_i} \in \mathbb{R}^{6 \times 512}$ with visibility $\mathbf{v}_{T_i} \in [0, 1]^6$. Each detection provides $\mathbf{F}_{d_j} \in \mathbb{R}^{6 \times 512}$ with visibility $\mathbf{v}_{d_j}$.
The multi-part weighted cosine similarity is:
$$S_{\text{app}}(T_i, d_j) = \frac{\sum_{k=1}^6 w_k \cdot \left(\frac{\mathbf{f}_{T_i, k} \cdot \mathbf{f}_{d_j, k}}{\|\mathbf{f}_{T_i, k}\|_2 \|\mathbf{f}_{d_j, k}\|_2}\right)}{\sum_{k=1}^6 w_k + \epsilon}, \quad w_k = v_{T_i, k} \cdot v_{d_j, k}$$
The appearance distance is defined as:
$$D_{\text{app}}(T_i, d_j) = \frac{1 - S_{\text{app}}(T_i, d_j)}{2} \in [0, 1]$$

#### Fused Cost Function
$$C_{\text{fused}}(T_i, d_j) = (1 - \lambda) D_{\text{iou}}(T_i, d_j) + \lambda D_{\text{app}}(T_i, d_j) \quad (\lambda = 0.20)$$

#### Strict Appearance Rejection Gate
To prevent good spatial motion from overriding clearly contradictory identity appearance (e.g. crossing teammates):
$$C(T_i, d_j) = \begin{cases} 
10^5 & \text{if } D_{\text{app}}(T_i, d_j) > \tau_{\text{app}} \quad (\tau_{\text{app}} = 0.25 \iff S_{\text{app}} < 0.50) \\
10^5 & \text{if } C_{\text{fused}}(T_i, d_j) > \tau_{\text{iou}} \quad (\tau_{\text{iou}} = 0.30) \\
C_{\text{fused}}(T_i, d_j) & \text{otherwise}
\end{cases}$$
The optimal one-to-one assignment is solved via the Hungarian algorithm (Jonker-Volgenant linear sum assignment).

### 3.3 Tier 2 Recovery: Pure Geometry on Low-Confidence Detections
Tracks remaining unmatched after Tier 1 ($\mathcal{T}_{\text{rem1}}$) are matched against $\mathcal{D}_{\text{low}}$.
- **Design Invariant:** Appearance is **strictly disabled** in Tier 2. Detections in $\mathcal{D}_{\text{low}}$ often suffer from heavy occlusion, blur, or partial body cuts, making visual embeddings noisy and untrustworthy.
- Matching is performed solely via spatial IoU distance:
$$C_{\text{tier2}}(T_i, d_k) = \begin{cases}
D_{\text{iou}}(T_i, d_k) & \text{if } D_{\text{iou}}(T_i, d_k) \le \tau_{\text{iou2}} \quad (\tau_{\text{iou2}} = 0.50) \\
10^5 & \text{otherwise}
\end{cases}$$

### 3.4 Tier 3: Tentative Track Matching
Remaining unmatched high-confidence detections ($\mathcal{D}_{\text{high, rem}}$) are matched against tentative, unconfirmed tracks using spatial IoU. Matches promote tentative tracks towards confirmation without contaminating established tracks.

### 3.5 Running Appearance Accumulator
When track $T_i$ matches a detection with valid Swin6 parts, its running descriptor updates:
$$\mathbf{A}_{T_i, k} \leftarrow \mathbf{A}_{T_i, k} + v_{d_j, k} \cdot \mathbf{f}_{d_j, k}, \quad V_{T_i, k} \leftarrow V_{T_i, k} + v_{d_j, k}$$
$$\mathbf{f}_{\text{running}, k} = \frac{\mathbf{A}_{T_i, k} / V_{T_i, k}}{\|\mathbf{A}_{T_i, k} / V_{T_i, k}\|_2}$$

### 3.6 Global Motion Compensation (GMC)
Broadcast cameras move dynamically. Global motion between frame $t-1$ and frame $t$ is estimated using ORB feature matching on $4\times$ downscaled frames:
1. Detect keypoints using FAST with threshold 20.
2. Compute ORB descriptors and match via brute-force Hamming distance.
3. Fit a 2D affine transformation matrix $\mathbf{A} \in \mathbb{R}^{2 \times 3}$ using RANSAC:
$$\mathbf{A} = \begin{bmatrix} a_{11} & a_{12} & t_x \\ a_{21} & a_{22} & t_y \end{bmatrix}$$
4. Prior to Hungarian matching, warp the Kalman filter's predicted center coordinates $(c_x, c_y)$:
$$\begin{bmatrix} c_x' \\ c_y' \end{bmatrix} = \mathbf{A} \begin{bmatrix} c_x \\ c_y \\ 1 \end{bmatrix}$$
- **State Invariant:** Box aspect ratio $r = w/h$ and height $h$, as well as Kalman covariance $\mathbf{P}$, remain unwarped to avoid compounding numerical instability.
- **Graceful Fallback:** If keypoints $< 10$ or RANSAC inliers $< 16$, GMC falls back to identity $\mathbf{A} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$ and increments a failure streak counter.

---

## 4. Codebase Implementation Breakdown

### 4.1 Configuration: `src/config.py`
Exposes the BoT-SORT hyperparameters with strict schema validation:
```python
# Combination 2: BoT-SORT + Swin6 + GMC Configuration
BOTSORT_ENABLED: bool = os.getenv("BOTSORT_ENABLED", "0") in ("1", "true", "True")
BOTSORT_HIGH_CONF_THRESH: float = float(os.getenv("BOTSORT_HIGH_CONF_THRESH", "0.60"))
BOTSORT_LOW_CONF_THRESH: float = float(os.getenv("BOTSORT_LOW_CONF_THRESH", "0.35"))
BOTSORT_APP_WEIGHT: float = float(os.getenv("BOTSORT_APP_WEIGHT", "0.20"))
BOTSORT_APP_THRESH: float = float(os.getenv("BOTSORT_APP_THRESH", "0.25"))
BOTSORT_IOU_THRESH_SECOND: float = float(os.getenv("BOTSORT_IOU_THRESH_SECOND", "0.50"))
```
Validation ensures:
- $0.0 < \tau_{\text{low}} < \tau_{\text{high}} \le 1.0$
- $0.0 \le \lambda_{\text{app}} \le 1.0$
- $0.0 < \tau_{\text{app}} \le 1.0$
- $0.0 < \tau_{\text{iou2}} \le 1.0$

### 4.2 Core Association Engine: `src/exp_det_track/tracker/matching.py`
Implements `botsort_match()`:
```python
def botsort_match(
    tracks: List[Any],
    detections: List[Any],
    iou_thresh: float = 0.3,
    iou_thresh_second: float = 0.5,
    high_conf_thresh: float = 0.6,
    low_conf_thresh: float = 0.35,
    confirmed_indices: Optional[List[int]] = None,
    tentative_indices: Optional[List[int]] = None,
    app_distance_fn: Optional[Callable[[List[int], List[int]], np.ndarray]] = None,
    app_weight: float = 0.2,
    app_thresh: float = 0.25,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    # Step 1: Confidence Partitioning
    # Step 2: First Association (High-Conf) with Motion + Appearance Gate
    # Step 3: Second Association (Low-Conf) with Pure Geometry
    # Step 4: Third Association (Tentative Tracks)
```

### 4.3 Tracker Lifecycle & State Machine: `src/exp_det_track/tracker/boosttrack.py`
In `BoostTracker.update()`:
- Checks `self.botsort_enabled`. When `False`, executes standard baseline cascade matching.
- When `True`, builds the appearance distance matrix using `_build_botsort_app_distance_fn` and dispatches to `botsort_match`.
- Guarantees strict one-to-one matching and updates the running appearance accumulator on confirmed assignments.
- Applies `warp_predicted_boxes()` if `gmc` is provided and GMC is enabled.

### 4.4 Forward & Backward Passes: `stage_3_track_forward.py` & `stage_4_track_backward.py`
- Added BoT-SORT parameters to `run()` signatures.
- Gracefully handles missing embeddings: if embeddings are missing, logs `[Stage 3] Operating in motion-only fallback mode (PRELIMINARY_MOTION_ONLY)`.

### 4.5 Isolated Experiment Runner: `scripts/run_c2_experiment.py`
- Enforces branch safety (`exp/02-botsort-swin6`).
- Copies Stage 1 & 2 Parquets into isolated directories:
  `experiments/c2-botsort-swin6/<variant>_<timestamp>/pipeline/`
- Spawns variants in isolated subprocesses so environment variables and `src.config` evaluate cleanly without module cache bleed.
- Automatically generates `tracking_overlay.mp4` and `manifest.json`.

---

## 5. Verification & Test Suite

### 5.1 Unit Tests (`tests/test_botsort_association.py`)
Executed via:
```bash
python -m pytest tests/test_botsort_association.py -v
```
All **16 tests pass in 0.46s**:
1. `test_config_defaults`: Verifies default parameters and disabled state.
2. `test_config_validation_valid`: Verifies standard hyperparameter schema.
3. `test_config_validation_invalid_types`: Rejects non-float/non-bool types.
4. `test_config_validation_invalid_ranges`: Rejects out-of-bound thresholds and inverted confidences ($\tau_{\text{low}} \ge \tau_{\text{high}}$).
5. `test_botsort_detection_partitioning`: Confirms partitioning into high, low, and filtered sets.
6. `test_motion_appearance_cost_fusion`: Verifies $(1-\lambda)D_{\text{iou}} + \lambda D_{\text{app}}$ weighting.
7. `test_appearance_gate_rejects_conflicting_appearance`: Confirms Hungarian assignment rejection when $D_{\text{app}} > 0.25$ even with $\text{IoU} = 1.0$.
8. `test_low_confidence_geometry_only_recovery`: Confirms recovery of low-conf detections without appearance contamination.
9. `test_missing_and_invalid_embedding_fallback`: Confirms graceful motion fallback when parts are `None` or contain NaNs.
10. `test_appearance_accumulator_update`: Confirms L2-normalization of accumulated running parts.
11. `test_one_to_one_matching_invariant`: Confirms strict one-to-one Hungarian assignment.
12. `test_track_lifecycle_botsort`: Confirms track confirmation, coasting, re-acquisition, and max-age eviction.
13. `test_gmc_disabled_leaves_predictions_unwarped`: Confirms identity behavior when GMC is None.
14. `test_warp_predicted_boxes_affine_transform`: Confirms accurate affine coordinate warping on $(c_x, c_y)$.
15. `test_orb_gmc_identity_on_blank`: Confirms graceful identity fallback and warning logging on blank frames.
16. `test_botsort_disabled_preserves_baseline`: Confirms 100% identical track count and output when `BOTSORT_ENABLED=False`.

### 5.2 GMC Smoke Test (`scripts/s7_smoke_gmc.py`)
```bash
python scripts/s7_smoke_gmc.py
```
- Non-identity warp on translated frame: `tx=12.00, ty=6.00` (Pass)
- Featureless blank frame failure: `consecutive failures=1` (Pass)
- Benign startup warmup: quiet at WARNING level (Pass)

---

## 6. Controlled Ablation Results

The controlled ablation evaluated 768 frames of `test_video.mp4` across three configurations under identical detection inputs:
- **Baseline:** `mot-baseline-v1` (Standard BoostTrack cascade matching, GMC OFF).
- **C2-A:** BoT-SORT Motion-Only, GMC OFF (`ORB_GMC_ENABLED=0`).
- **C2-B:** BoT-SORT Motion-Only, GMC ON (`ORB_GMC_ENABLED=1`).

### Comparative Metric Matrix

| Metric | Baseline (`mot-baseline-v1`) | C2-A (BoT-SORT, GMC OFF) | C2-B (BoT-SORT, GMC ON) | C2-B vs Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 3 Forward Tracks** | 158 | 115 | **103** | **-34.8%** |
| **Stage 3 Mean Track Length** | 89.2 frames | 107.8 frames | **121.6 frames** | **+36.3%** |
| **Stage 3 Median Track Length** | 31.5 frames | 75.0 frames | **85.0 frames** | **+169.8%** |
| **Stage 3 Short Tracks (<10f)** | 50 | 16 | **13** | **-74.0%** |
| **Stage 4 Backward Tracks** | 158 | 109 | **100** | **-36.7%** |
| **Stage 5 Merged Tracks** | 189 | 139 | **126** | **-33.3%** |
| **Stage 9 Final Emitted Rows** | 16,678 | 13,961 | **14,129** | -15.3% |
| **Stage 9 Final Unique Tracks** | 119 | 82 | **80** | **-32.8%** |
| **Stage 9 Mean Track Length** | 140.2 frames | 170.3 frames | **176.6 frames** | **+26.0%** |
| **Stage 9 Median Track Length** | 86.0 frames | 123.5 frames | **136.5 frames** | **+58.7%** |
| **Stage 9 Short Tracks (<10f)** | 25 | 8 | **6** | **-76.0%** |
| **Stage 9 Short Tracks (<30f)** | 34 | 14 | **13** | **-61.8%** |
| **Stage 9 Long Tracks ($\ge$100f)** | 56 | 50 | **53** | Stable |
| **Stage 9 Long Tracks ($\ge$300f)** | 19 | 14 | **16** | Stable |
| **Stage 9 Premature Terminations** | 92 | 66 | **65** | **-29.3%** |
| **Pipeline Wall-Clock Runtime** | ~18s | ~3.4s | ~17.8s | Comparable |

### 6.1 Key Analytical Insights
1. **Dramatic Fragmentation Reduction:**
   - In Stage 3, unique tracks dropped from 158 down to 103 (34.8% reduction).
   - In the final Stage 9 output, unique tracks dropped from 119 to 80 (32.8% reduction).
   - Short ephemeral tracks (<10 frames) dropped by **76%** (from 25 down to 6).
2. **Substantial Tracklet Longevity:**
   - Median tracklet length jumped from 86.0 frames to **136.5 frames (+58.7%)**.
   - In Stage 3, median track length jumped from 31.5 frames to **85.0 frames (+169.8%)**.
3. **The Benefit of GMC (C2-A vs C2-B):**
   - Enabling ORB GMC directly improved association: Stage 3 tracks dropped from 115 to 103.
   - Median track length increased from 123.5 to 136.5 frames.
   - Long tracks ($\ge$300 frames) increased from 14 to 16.
   - Affine compensation successfully counteracted camera panning, maintaining Kalman overlap across camera movements.

---

## 7. Swin6 Checkpoint Status & Blocker Analysis

### 7.1 Missing Prerequisites
- **Checkpoint:** `models/reid/swin6_from_test2_390549449.pth.tar` (1.06 GB) is absent from the local repository.
- **Precomputed Embeddings:** `output/test_run/stage_2b_embeddings.parquet` is absent.
- **Dependencies:** `timm` and `prtreid` are not installed; local PyTorch is CPU-only (`2.14.0+cpu`).

### 7.2 Safety Protocol Adherence
In compliance with project safety guidelines:
1. No surrogate Re-ID model (e.g. PRTreID / ResNet) was substituted.
2. Synthetic embeddings were restricted to unit test mocks and **never** injected into experiment pipelines.
3. The full video ablation was strictly designated and logged as `PRELIMINARY_MOTION_ONLY`.

---

## 8. Deployment & Reproduction Guide

### 8.1 Running Unit & Smoke Tests
```powershell
# Navigate to worktree
cd C:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree

# Run unit tests
python -m pytest tests/test_botsort_association.py -v

# Run GMC smoke test
python scripts/s7_smoke_gmc.py
```

### 8.2 Reproducing Controlled Ablation Experiments
```powershell
# Run C2-A (GMC OFF) and C2-B (GMC ON) motion-only ablations
python scripts/run_c2_experiment.py --variant all --allow-preliminary-motion-only --scale 0.5
```

### 8.3 Enabling Full Swin6 Appearance on RunPod / GPU Instance
When deploying to a GPU machine:
1. Ensure the checkpoint is placed at:
   `models/reid/swin6_from_test2_390549449.pth.tar`
2. Install dependencies:
   ```bash
   pip install timm prtreid
   ```
3. Run Stage 2B to extract embeddings:
   ```bash
   python -m src.exp_det_track.stage_2b_embed --exp-id exp_test_local
   ```
4. Run the full appearance-enabled experiment:
   ```bash
   python scripts/run_c2_experiment.py --variant all --scale 0.75
   ```

---

## 9. Artifact Manifest

| Artifact | Location |
| :--- | :--- |
| **Git Branch** | `exp/02-botsort-swin6` (Commit `8398667`) |
| **C2-A Experiment Output** | `experiments/c2-botsort-swin6/c2_a_motion_only_20261014_110758/` |
| **C2-B Experiment Output** | `experiments/c2-botsort-swin6/c2_b_motion_only_20261014_111111/` |
| **Tracking Overlay Videos** | `<run_dir>/tracking_overlay.mp4` |
| **Final Player Parquets** | `<run_dir>/players.parquet` |
| **Machine Manifests** | `<run_dir>/manifest.json` |
| **Documentation** | `Implementation/botsort.md` |

# Deep-EIoU Research Notes and Algorithmic Analysis

**Document Status:** Complete  
**Date:** 2026-11-09  
**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Reference Document:** `SportsAlgo_ReID_PRD_Final.docx`  

---

## 1. Research Overview and Reference Specification

### 1.1 Paper Identification
- **Title:** *Iterative Scale-Up ExpansionIoU and Deep Features Association for Multi-Object Tracking in Sports*
- **Authors:** Hsiang-Wei Huang, Cheng-Yen Yang, Sam Pollard, Marc Brittain, Jan-Nico Zaech, Luc Van Gool, Jenq-Neng Hwang
- **Publication:** IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops, 2024
- **Preprint:** arXiv:2306.13074 [cs.CV]
- **Official Open-Source Repository:** `https://github.com/hsiangwei0903/Deep-EIoU`
- **License:** Apache License 2.0 / MIT style open research code

### 1.2 Core Problem in Sports Multi-Object Tracking
In team sports such as football, basketball, and hockey, conventional multi-object trackers (e.g., SORT, DeepSORT, ByteTrack, OC-SORT) suffer from frequent tracklet fragmentation and identity switches due to two fundamental characteristics:
1. **Non-Linear Dynamics:** Players change acceleration, direction, and speed unpredictably (cutting, dodging, sudden stops). The standard Kalman Filter's constant velocity assumption (CVA) fails catastrophically, predicting bounding boxes far ahead of actual player positions ("Kalman overshoot").
2. **Rapid Camera Pan and Tilt:** Broadcast and tactical cameras pan and zoom rapidly, shifting image coordinates abruptly across consecutive frames.

Deep-EIoU resolves this by **eliminating linear Kalman motion prediction** entirely during short-range association and replacing it with **Iterative Scale-Up ExpansionIoU (ISU-EIoU)** centered on the last confirmed detection, optionally augmented by appearance features.

---

## 2. Mathematical Formulation of ExpansionIoU

### 2.1 Coordinate Definitions and Centroid Expansion
Let a bounding box $B$ in 2D image coordinates be defined by its upper-left and lower-right corners:
$$B = [x_1, y_1, x_2, y_2], \quad x_2 > x_1, \; y_2 > y_1$$

Its width $w$, height $h$, and centroid $(x_c, y_c)$ are:
$$w = x_2 - x_1, \quad h = y_2 - y_1$$
$$x_c = \frac{x_1 + x_2}{2}, \quad y_c = \frac{y_1 + y_2}{2}$$

For a given expansion scale factor $s \ge 1.0$, the expanded dimensions are:
$$w_s = s \cdot w, \quad h_s = s \cdot h$$

The expanded bounding box $B_s$ centered at $(x_c, y_c)$ is:
$$B_s = \left[ x_c - \frac{s \cdot w}{2}, \; y_c - \frac{s \cdot h}{2}, \; x_c + \frac{s \cdot w}{2}, \; y_c + \frac{s \cdot h}{2} \right]$$

### 2.2 Symmetrical ExpansionIoU Metric
Given two bounding boxes $B_1$ and $B_2$ (e.g., an active tracklet's last observation and a candidate detection) and an expansion scale $s$:
Both boxes are expanded about their respective centroids by scale $s$:
$$B_{1,s} = \text{Expand}(B_1, s), \quad B_{2,s} = \text{Expand}(B_2, s)$$

The intersection box $I_s$ is given by:
$$x_{1,I} = \max(x_{1,1,s}, x_{1,2,s}), \quad y_{1,I} = \max(y_{1,1,s}, y_{1,2,s})$$
$$x_{2,I} = \min(x_{2,1,s}, x_{2,2,s}), \quad y_{2,I} = \min(y_{2,1,s}, y_{2,2,s})$$
$$\text{Area}(I_s) = \max(0, x_{2,I} - x_{1,I}) \times \max(0, y_{2,I} - y_{1,I})$$

The union area is:
$$\text{Area}(U_s) = (s \cdot w_1)(s \cdot h_1) + (s \cdot w_2)(s \cdot h_2) - \text{Area}(I_s) = s^2 (w_1 h_1 + w_2 h_2) - \text{Area}(I_s)$$

The ExpansionIoU ($\text{EIoU}$) is defined as:
$$\text{EIoU}(B_1, B_2; s) = \frac{\text{Area}(I_s)}{\text{Area}(U_s)}$$

### 2.3 Mathematical Properties
1. **Identity at Unit Scale:** When $s = 1.0$, $\text{EIoU}(B_1, B_2; 1.0) \equiv \text{IoU}(B_1, B_2)$.
2. **Continuous Overlap Recovery:** For disjoint boxes where $\text{IoU}(B_1, B_2) = 0$, there exists a critical scale $s^* > 1.0$ beyond which $\text{Area}(I_{s^*}) > 0$, transforming a hard zero-similarity into a graded, distance-sensitive affinity.
3. **Scale Monotonicity:** For any two non-identical boxes, $\text{EIoU}(B_1, B_2; s)$ is non-decreasing with respect to scale $s$ above the overlap threshold.
4. **Distance Cost:** The matching cost is:
$$C_{\text{EIoU}}(B_1, B_2; s) = 1.0 - \text{EIoU}(B_1, B_2; s)$$

---

## 3. Iterative Scale-Up Association Algorithm

### 3.1 Motivation & Published Scale-Up Equation
If a large scale (e.g. $s = 1.4$) is applied immediately in a dense sports crowd, false-positive associations between neighboring players occur. Conversely, if only $s = 1.0$ is used, fast-moving players are lost.
Deep-EIoU resolves this via **Iterative Scale-Up (ISU)**: the expansion parameter $E_t$ dynamically increases at each iteration $t$:
$$E_t = E_{\text{initial}} + \lambda t, \quad t \in \{0, 1, \dots, T-1\}$$
where $E_{\text{initial}} = 1.0$, $\lambda = 0.1$, and $T = 4$ iterations ($t \in [0, 1, 2, 3]$).

This yields the exact scale sequence:
$$S = [1.0, 1.1, 1.2, 1.3]$$
In SportsAlgo, this formulation is instantiated as the configured parameter `scale_list = (1.0, 1.1, 1.2, 1.3)`, which is mathematically identical to the published formulation.

### 3.2 Iteration Flowchart
```
Unmatched Tracks T, Unmatched Detections D
         │
    For s in [s_1, s_2, ..., s_K]:
         │
         ├──> Compute EIoU cost matrix C(T, D; s)
         │
         ├──> Mask entries where C(i, j) > (1 - iou_threshold)
         │
         ├──> Solve assignment using Hungarian Algorithm (scipy.optimize.linear_sum_assignment)
         │
         ├──> Commit valid matches: T_matched, D_matched
         │
         └──> Update remaining unmatched: T <- T \ T_matched, D <- D \ D_matched
```

High-affinity pairs (overlapping at $s=1.0$) are matched first without spatial distortion. Only unassigned tracks and detections participate in subsequent expansion steps ($s=1.1, 1.2, \dots$), safely recovering rapid player movements without corrupting tight associations.

---

## 4. Two-Stage Detection Association

Following the ByteTrack paradigm, detections are bifurcated by detector confidence to recover occluded and blurred players:

### 4.1 Stage 1: High-Confidence Detections ($conf \ge \tau_{\text{track}}$)
- Detections with $conf \ge \tau_{\text{track}}$ (default 0.60) represent confident player sightings.
- Candidates are matched against all confirmed and lost tracklets via Iterative Scale-Up ExpansionIoU (and optional internal appearance cost if enabled).
- Matched tracklets are updated to active status and their bounding box is refreshed.

### 4.2 Stage 2: Low-Confidence Detections ($\tau_{\text{low}} \le conf < \tau_{\text{track}}$)
- Detections with $\tau_{\text{low}} \le conf < \tau_{\text{track}}$ (default $0.10 \le conf < 0.60$) represent partially occluded players, motion-blurred athletes, or players at the field perimeter.
- These detections are matched *only* against unmatched confirmed tracklets from Stage 1 using standard ExpansionIoU ($s = 1.0$).
- Detections matching a confirmed track prevent the track from being marked lost due to temporary occlusion.
- Unmatched low-confidence detections are safely ignored and **never** initiate new tracks.

### 4.3 Stage 3: Track Initialization and Lost Track Management
- High-confidence detections remaining unmatched after Stage 1 spawn new *tentative* tracklets.
- A tentative tracklet requires $N_{\text{min\_hits}}$ consecutive hits (default 3) before being confirmed and emitted to downstream pipelines.
- Confirmed tracklets that remain unmatched after Stage 2 enter the `Lost` state.
- Lost tracklets coast up to $\text{max\_age}$ frames (default 20 frames). If not reactivated within $\text{max\_age}$, they transition to `Terminated` (or `LongLost` for global re-identification).

---

## 5. Architectural Separation: Internal vs External Appearance

Deep-EIoU research uses an internal OSNet model (`osnet_x1_0`) trained on sports data for fast, frame-to-frame association. 

SportsAlgo maintains a strict separation:
1. **Mode A (D1 — Pure ExpansionIoU):** Internal appearance disabled (`internal_app_enabled = False`). Association is driven purely by geometric Iterative Scale-Up EIoU. This provides a clean, fast, deterministic baseline.
2. **Mode B (D2 — Native OSNet):** Uses internal OSNet appearance costs. Since OSNet weights are not currently bundled in `models/`, Mode B is cleanly marked as blocked while preserving full runtime execution for Mode A.
3. **External Long-Term Re-ID (Swin6 BPBReID):** Operates *after* online tracking (Stages 4-5) across tracklet summaries and quality-filtered memory galleries. It is completely independent of the online tracker.

---

## 6. Mathematical Differences from BoostTracker Baseline

| Dimension | BoostTracker Baseline (B0) | Deep-EIoU Online Tracker (D1) |
| :--- | :--- | :--- |
| **Motion Model** | Linear Kalman Filter (Constant Velocity) | None (Last Confirmed Bounding Box) |
| **Spatial Matching** | Confidence-boosted IoU/GIoU/DIoU/BIoU | Symmetrical Iterative Scale-Up ExpansionIoU |
| **Rapid Direction Changes** | Vulnerable to Kalman overshoot / drift | Robust: expands symmetrically around true centroid |
| **Camera Panning** | Requires accurate GMC warp to stabilize CVA | Naturally bounded: scale expansion absorbs camera shift |
| **Computational Overhead** | High (Kalman matrix inversion per track per frame) | Low (pure vector arithmetic + linear assignment) |
| **Output Contract** | Standard tracker output | Prompt 2 `TrackletObservationRecord` |

---

## 7. Conclusions for Implementation
The implementation in `src/exp_det_track/tracker/deep_eiou.py` will strictly follow these specifications:
1. Pure vector/NumPy implementation of `expansion_iou_batch`.
2. Clean `STrackEIoU` state machine with unambiguous lifecycle transitions.
3. Strict two-stage association loop.
4. Preserved `(sequence_id, frame_id, det_idx)` composite key provenance on every observation.
5. Rich per-frame diagnostics capturing expansion step counts and association rates.


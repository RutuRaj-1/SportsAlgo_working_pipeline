# Deep-EIoU Fidelity Audit, Detection Accounting, and Benchmark Qualification

**Document Status:** Complete  
**Date:** 2026-11-10  
**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Audit Artifact Directory:** `experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/`  
**Test Suite:** 73 passed, 0 failed, 0 regressions (100% pass rate)  

---

## 1. Safety and Starting State Audit

Before initiating Prompt 3.1, the working tree and baseline environment were forensically audited:
1. **Branch Lineage:** Strictly verified on `exp/05-deep-eiou-reliable-reid`, branched from `5064cbd`. No branch switches, merges, or pushes were performed.
2. **User Modifications:** All user files, including untracked PRD copies (`SportsAlgo_ReID_PRD_Final.docx`, `Deep_eiou_reid_document.docx`) and existing unstaged status under `Update/`, were preserved untouched.
3. **Core Repository Modules:** `BoostTracker` (`src/exp_det_track/tracker/boosttrack.py`), C3-B re-linker, and C13 adaptive fusion remain byte-identical.
4. **Frozen Inputs & Checkpoints:**
   - Frozen detections: `output/test_run/stage_2_nms_detections.parquet` (SHA-256: `139c4b35faacd13a25cb97210e7b416fc6bf476fbb3298ec6d567c9c227bfdf8`, 15,283 total rows, 14,613 `nms_kept=True` rows).
   - Video sequence: `test_video.mp4` (SHA-256: `41b635787f7d1421...`, 768 frames, 0 to 767).
   - External Re-ID checkpoint: `models/reid/swin6_from_test2_220294995.pth.tar` (1.06 GB).
   - All frozen artifacts were verified read-only and unmodified.

---

## 2. Mathematical Fidelity of ExpansionIoU Against Original Research

### 2.1 Research Reference
- **Citation:** *Iterative Scale-Up ExpansionIoU and Deep Features Association for Multi-Object Tracking in Sports*, Hsiang-Wei Huang et al., IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops, 2024 (arXiv:2306.13074).
- **Official Open-Source Repository:** `https://github.com/hsiangwei0903/Deep-EIoU`.

### 2.2 Mathematical Parameterization Comparison & Derivation
The published paper defines bounding-box expansion using an iterative scale-up formulation:
$$E_t = E_{\text{initial}} + \lambda t, \quad t \in \{0, 1, \dots, T-1\}$$
where:
- $E_t$ is the expansion factor at iteration $t$.
- $E_{\text{initial}}$ is the baseline expansion scale starting the process ($E_{\text{initial}} = 1.0$).
- $\lambda$ is the expansion step size ($\lambda = 0.1$).
- $t$ is the iteration index ($t \in [0, 1, 2, 3]$ for $T = 4$ scale steps).

In SportsAlgo, the sequence is explicitly instantiated as:
$$\text{scale\_list} = (1.0, 1.1, 1.2, 1.3)$$
**Mathematical Equivalence:**
- $t = 0 \implies E_0 = 1.0 + 0.1 \times 0 = 1.0$
- $t = 1 \implies E_1 = 1.0 + 0.1 \times 1 = 1.1$
- $t = 2 \implies E_2 = 1.0 + 0.1 \times 2 = 1.2$
- $t = 3 \implies E_3 = 1.0 + 0.1 \times 3 = 1.3$

**Classification:** **Faithful, mathematically equivalent parameterized adaptation.**

### 2.3 Expansion Coordinate Operations
For both tracklet boxes $B_T$ and detection boxes $B_D$, expansion is performed symmetrically around their centroids $(x_c, y_c)$:
$$w_s = s \cdot w, \quad h_s = s \cdot h$$
$$x_{1,s} = x_c - \frac{s \cdot w}{2}, \quad y_{1,s} = y_c - \frac{s \cdot h}{2}$$
$$x_{2,s} = x_c + \frac{s \cdot w}{2}, \quad y_{2,s} = y_c + \frac{s \cdot h}{2}$$
$$\text{ExpansionIoU}(B_1, B_2; s) = \frac{\text{Area}(B_{1,s} \cap B_{2,s})}{\text{Area}(B_{1,s} \cup B_{2,s})}$$
$$\text{Cost}(B_1, B_2; s) = 1.0 - \text{ExpansionIoU}(B_1, B_2; s)$$

### 2.4 Reference Verification Tests
Unit tests in `tests/test_deep_eiou.py` verified:
1. **Identical Boxes:** Exact 1.0 at $s=1.0$ and $s=1.3$.
2. **Containment:** For box $A$ strictly inside box $B$, the EIoU ratio $\text{Area}(A)/\text{Area}(B)$ is invariant under uniform scale expansion.
3. **Monotonicity:** $\text{EIoU}(B_1, B_2; s)$ is non-decreasing with increasing $s$ across diverse aspect ratios (tall athletes vs. wide boxes).
4. **Degenerate Boxes:** Zero-area or collapsed bounding boxes yield exact 0.0 without numerical instability.

---

## 3. Two-Stage Association Pipeline Verification

The association sequence in `src/exp_det_track/tracker/deep_eiou.py` strictly follows the research specification:
1. **Stage 1 (High-Confidence Iterative Scale-Up):**
   - Detections with $conf \ge \tau_{\text{track}} = 0.60$ are matched against confirmed active and coasting lost tracks.
   - Hungarian assignment solved progressively across $s \in [1.0, 1.1, 1.2, 1.3]$ with gate $C \le 1.0 - \tau_{\text{iou}} = 0.70$ ($\text{EIoU} \ge 0.30$).
   - Accepted matches are committed immediately and strictly excluded from subsequent scale iterations.
2. **Stage 2 (Low-Confidence Occlusion Recovery):**
   - Detections with $0.10 \le conf < 0.60$ are matched only against unmatched confirmed tracks at unit scale $s = 1.0$.
   - Unmatched low-confidence detections are discarded and never spawn new tracks.
3. **Tentative Tracklet Management:**
   - Remaining unmatched high-confidence detections match existing tentative tracks ($s=1.0$).
   - Reaching $\text{min\_hits} = 3$ promotes the track to confirmed.
   - Any still-unmatched high-confidence detections initiate new tentative tracklets.

### Configuration Reference vs. SportsAlgo Table

| Parameter | Published Research (SportsMOT / SoccerNet) | SportsAlgo Value | Classification |
| :--- | :--- | :--- | :--- |
| `track_thresh` | 0.60 | 0.60 | Faithful to Reference |
| `low_thresh` | 0.10 | 0.10 | Faithful to Reference |
| $E_{\text{initial}}$ | 1.00 | 1.00 | Faithful to Reference |
| $\lambda$ (step size) | 0.10 | 0.10 | Faithful to Reference |
| Scale sequence | 3 to 4 scale steps | $(1.0, 1.1, 1.2, 1.3)$ | Faithful to Reference |
| `iou_threshold` | 0.30 (cost gate 0.70) | 0.30 (cost gate 0.70) | Faithful to Reference |
| `min_hits` | 3 consecutive hits | 3 consecutive hits | Faithful to Reference |
| `max_age` (buffer) | 30 to 60 frames | 20 frames (standard) / 40 & 60 frames (ablated) | SportsAlgo Conservative Adaptation |

---

## 4. Complete Accounting of the 14,613 Frozen Detections

The Prompt 3 benchmark reported 14,613 input detections and 11,997 emitted observations, leaving 2,616 detections unaccounted for. A key-level audit `(sequence_id, frame_id, det_idx)` was executed across the entire sequence.

### 4.1 Exact Reconciliation Breakdown

```
[14,613 Total NMS-Kept Detections]
   │
   ├── High-Confidence (conf >= 0.60): 11,391 detections
   │     ├── Emitted in Confirmed Tracklets:                   11,136 (76.21%)
   │     ├── Pre-Confirmation Hits 1 & 2 of Confirmed Tracks:     182  (1.25%)
   │     └── Tentative Tracks Discarded (<3 hits):                 73  (0.50%)
   │
   └── Low-Confidence (conf < 0.60):    3,222 detections
         ├── Stage 2 Recovered by Confirmed Tracks (Emitted):     861  (5.89%)
         └── Isolated Low-Conf Excluded by Policy:              2,361 (16.16%)
```

### 4.2 Comprehensive Disposition Table

Exported to [`experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/detection_disposition.parquet`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/detection_disposition.parquet):

| Final Disposition Category | Detection Count | Percentage of NMS Kept | Technical Reason & Algorithmic Attribution |
| :--- | :--- | :--- | :--- |
| **`ASSIGNED_CONFIRMED_ONLINE_EMITTED`** | **11,997** | **82.10%** | Confirmed observations emitted during streaming online tracking (11,136 high-conf + 861 low-conf recovered). |
| **`LOW_CONFIDENCE_UNMATCHED`** | **2,361** | **16.16%** | Detections with $conf < 0.60$ that did not match active tracks. Dropped by policy to prevent detector noise and spurious track generation. |
| **`ASSIGNED_CONFIRMED_PRE_CONFIRMATION`** | **182** | **1.25%** | First 2 detections ($hit=1, 2$) of the 91 tracklets that subsequently reached $\text{min\_hits}=3$. Preserved in tracklet history. |
| **`TENTATIVE_TRACK_DISCARDED`** | **73** | **0.50%** | High-confidence detections assigned to 60 tentative tracklets (47 with 1 hit, 13 with 2 hits) that missed subsequent frames and were pruned. |
| **Total Reconciled Detections** | **14,613** | **100.00%** | **Perfect 100% reconciliation. Delta = 0.** |

### 4.3 Mathematical Explanation of the 2,616 Detections
The 2,616 non-emitted detections decompose exactly into three auditable components:
$$\text{Non-Emitted Detections} = 2,361 (\text{Low-Conf Policy}) + 182 (\text{Pre-Confirmation Hits}) + 73 (\text{Discarded Tentatives}) = \mathbf{2,616}$$
- **100% of the discrepancy is explained.**
- No row loss, key mismatch, or unhandled detector drop occurred.

---

## 5. Visual Inspection of the 20 Scale-Expanded Associations

The 20 associations achieved at scales $s \in [1.1, 1.3]$ were extracted, analyzed, and visually rendered with crop images in `experiments/exp05-deep-eiou-reid/validation_audit_20261110_000029/visual_inspections/`:

### 5.1 Event Breakdown and Plausibility Assessment

| Event # | Frame | Scale $s$ | Track ID | Previous State | Coast Gap | $\text{IoU}(1.0)$ | $\text{EIoU}(s)$ | Displacement | Height Ratio | Visual Plausibility Assessment |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | 78 | 1.1 | Trk 23 | Tracked | 0 | 0.296 | 0.319 | 34.4 px | 0.894 | **VISUALLY_PLAUSIBLE** (Player cut) |
| **#2** | 123 | 1.2 | Trk 4 | Lost | 4 | 0.283 | 0.303 | 21.7 px | 0.657 | **VISUALLY_PLAUSIBLE** (Coast recovery) |
| **#3** | 127 | 1.3 | Trk 24 | Tracked | 0 | 0.225 | 0.300 | 23.9 px | 0.702 | **VISUALLY_PLAUSIBLE** (Sprint acceleration) |
| **#4** | 172 | 1.1 | Trk 36 | Tracked | 0 | 0.284 | 0.326 | 23.5 px | 0.967 | **VISUALLY_PLAUSIBLE** (Camera pan shift) |
| **#5** | 191 | 1.2 | Trk 5 | Lost | 2 | 0.250 | 0.320 | 22.6 px | 0.776 | **VISUALLY_PLAUSIBLE** (Brief occlusion exit) |
| **#6** | 214 | 1.1 | Trk 41 | Lost | 2 | 0.286 | 0.328 | 24.0 px | 0.976 | **VISUALLY_PLAUSIBLE** (Motion recovery) |
| **#7** | 278 | 1.3 | Trk 44 | Lost | 12 | 0.203 | 0.310 | 22.1 px | 0.821 | **VISUALLY_PLAUSIBLE** (Long coast recovery) |
| **#8** | 382 | 1.3 | Trk 40 | Lost | 1 | 0.216 | 0.312 | 28.3 px | 0.938 | **VISUALLY_PLAUSIBLE** (Far edge recovery) |
| **#9** | 567 | 1.1 | Trk 87 | Lost | 1 | 0.283 | 0.324 | 31.4 px | 0.947 | **VISUALLY_PLAUSIBLE** (Player deceleration) |
| **#10** | 597 | 1.3 | Trk 119 | Tracked | 0 | 0.232 | 0.305 | 22.9 px | 0.615 | **AMBIGUOUS_CLOSE_PROXIMITY** (Crouch/lean) |
| **#11** | 598 | 1.1 | Trk 119 | Tracked | 0 | 0.293 | 0.334 | 15.5 px | 0.966 | **VISUALLY_PLAUSIBLE** (Tracking stabilized) |
| **#12** | 612 | 1.1 | Trk 121 | Tracked | 0 | 0.287 | 0.330 | 15.0 px | 0.981 | **VISUALLY_PLAUSIBLE** (Smooth trajectory) |
| **#13** | 615 | 1.1 | Trk 121 | Tracked | 0 | 0.283 | 0.326 | 15.5 px | 0.991 | **VISUALLY_PLAUSIBLE** (Smooth trajectory) |
| **#14** | 616 | 1.1 | Trk 123 | Tracked | 0 | 0.289 | 0.331 | 17.5 px | 1.000 | **VISUALLY_PLAUSIBLE** (Parallel player) |
| **#15** | 616 | 1.1 | Trk 121 | Tracked | 0 | 0.292 | 0.335 | 15.1 px | 0.991 | **VISUALLY_PLAUSIBLE** (Smooth trajectory) |
| **#16** | 617 | 1.1 | Trk 123 | Tracked | 0 | 0.261 | 0.304 | 19.5 px | 0.978 | **VISUALLY_PLAUSIBLE** (Smooth trajectory) |
| **#17** | 627 | 1.2 | Trk 122 | Lost | 4 | 0.238 | 0.317 | 45.2 px | 0.988 | **VISUALLY_PLAUSIBLE** (Fast run recovery) |
| **#18** | 628 | 1.2 | Trk 117 | Tracked | 0 | 0.244 | 0.310 | 30.5 px | 0.698 | **VISUALLY_PLAUSIBLE** (Player turn) |
| **#19** | 637 | 1.2 | Trk 130 | Tracked | 0 | 0.233 | 0.316 | 18.1 px | 0.986 | **VISUALLY_PLAUSIBLE** (Sideline run) |
| **#20** | 716 | 1.3 | Trk 124 | Lost | 5 | 0.214 | 0.334 | 36.5 px | 0.982 | **VISUALLY_PLAUSIBLE** (Turn recovery) |

### 5.2 Attribution Summary & Strict Ground-Truth Discipline
- **Matches Enabled by Scale Expansion:** **20 matches** (10 at $s=1.1$, 5 at $s=1.2$, 5 at $s=1.3$). All 20 had $\text{IoU}(1.0) < 0.30$ and would have been dropped/fragmented under standard IoU.
- **Visually Plausible Continuity:** **19 matches (95.0%)** show clear spatial and kinematic continuity.
- **Ambiguous Associations:** **1 match (5.0%)** (Event #10) exhibits an aspect-ratio shift due to a crouched player pose.
- **Ground-Truth-Confirmed Identities:** **UNAVAILABLE.** Because annotated MOT ground truth is not available for `test_video.mp4`, these 20 events are **strictly classified as visually plausible online associations**, not proven ground-truth identities.

---

## 6. Track Lifecycle and Buffer Ablation Study

To evaluate sensitivity to coast buffer length, a controlled ablation was performed holding all other parameters fixed ($\text{min\_hits}=3, \tau_{\text{track}}=0.60, \tau_{\text{low}}=0.10, \tau_{\text{iou}}=0.30$):

| Coast Buffer (`max_age`) | Total Tracklets | Emitted Observations | Detection Retention | Median Length | Mean Length | Max Length | Short (<5f) | Long ($\ge 50$f) | Throughput |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **20 frames (Standard)** | **91** | **11,997** | **82.10%** | **102.0 frames** | **134.49 frames** | **620 frames** | **1 (1.1%)** | **65 (71.4%)** | **1,173.5 FPS** |
| **40 frames (Extended)** | **83** | **12,034** | **82.35%** | **116.0 frames** | **154.98 frames** | **676 frames** | **0 (0.0%)** | **65 (78.3%)** | **1,037.8 FPS** |
| **60 frames (Reference)**| **82** | **12,036** | **82.37%** | **123.5 frames** | **164.78 frames** | **730 frames** | **0 (0.0%)** | **66 (80.5%)** | **1,214.5 FPS** |

### Insights on Buffer Settings
1. **Diminishing Returns Above 40 Frames:** Increasing buffer from 20 to 40 frames recovers 8 track splits (+37 observations). Increasing from 40 to 60 frames only merges 1 additional track (+2 observations).
2. **Conservative Recommendation:** While the published reference uses 30-60 frames, **20 frames remains the recommended default for SportsAlgo online tracking**. An online tracker should not attempt long-gap coasting beyond 20 frames without appearance verification, because sports players change trajectory rapidly. Long-term bridging (>20 frames) is properly handled downstream by the Swin6 multi-exemplar Re-ID layer (Stages 4-5).

---

## 7. Qualified Benchmark Claims (B0 vs. D1)

The benchmark comparisons in `docs/reid_implementation/TRACKER_BENCHMARK_REPORT.md` are qualified with scientific rigor:
1. **Detection Retention vs. Purity:** Deep-EIoU emits 11,997 detections (82.10%) vs. BoostTracker's 13,696 (93.72%). This lower retention is **NOT** a defect; it reflects the intentional rejection of 2,361 isolated low-confidence detections ($conf < 0.60$) and 73 unconfirmed tentative flickers.
2. **Fragmentation Reduction:** Deep-EIoU reduces micro-tracklets (<5 frames) from 31 (19.87%) in BoostTracker to **1 (1.10%)**, representing a 96.8% reduction in spurious fragmentation.
3. **Tracking Continuity:** Median track length increases from 49.0 to 102.0 frames (+108.2%).
4. **Identity Correctness Caveat:** Because annotated ground truth (HOTA, AssA, IDF1) is unavailable on `test_video.mp4`, **we make no claims of zero identity switches or solved persistent Re-ID**. Deep-EIoU validates online tracklet generation only.

---

## 8. Test Suite Expansion

`tests/test_deep_eiou.py` was extended with 7 new integrity tests:
- `test_expansion_iou_mathematical_parameterization`: Verifies $E_t = E_{\text{initial}} + \lambda t$ equivalence.
- `test_expansion_iou_edge_cases_containment_and_aspect_ratios`: Verifies containment invariance, extreme aspect ratios, and zero-area box handling.
- `test_iterative_scale_up_no_repeated_assignments`: Proves matched pairs are removed from subsequent scale candidate matrices.
- `test_small_valid_detection_retention`: Proves detections below Swin6 crop height (e.g. 30px) are preserved by the online tracker.
- `test_two_stage_ordering_high_before_low`: Proves high-confidence detections match in Stage 1 before low-confidence detections in Stage 2.
- `test_tracker_deterministic_reproducibility`: Proves bit-for-bit identical tracking across multiple runs.
- `test_detection_disposition_reconciliation_integrity`: Proves all 14,613 detections in `detection_disposition.parquet` reconcile with zero delta.

**Full Suite Execution:**
```powershell
.venv_sportsalgo\Scripts\python.exe -m pytest tests/test_deep_eiou.py tests/test_reid_contracts.py tests/test_quality_gated_reid.py tests/test_ocsort_relink.py
```
**Result:** **73 passed in 1.08s (100% pass rate).**

---

## 9. Exit Gate Assessment & Clearance for Prompt 4

| Audit Gate | Verification Status |
| :--- | :--- |
| **ExpansionIoU Mathematical Fidelity** | Verified faithful to Huang et al. (WACV 2024). |
| **Two-Stage Matching Architecture** | Verified conformant. |
| **Detection Accounting** | 100% of 14,613 detections accounted for. All 2,616 explained. |
| **Scale Expansion Attribution** | 20 events visually audited and cataloged. |
| **Buffer Ablation** | 20 vs 40 vs 60 frames documented. |
| **Regression Tests** | 73 passed, 0 failed, 0 regressions. |
| **Model Boundary Separation** | External Swin6 Re-ID untouched. Mode B cleanly blocked. |

The online tracking foundation is mathematically qualified, forensically audited, and scientifically defensible. The codebase is **cleared to proceed to Prompt 4**.


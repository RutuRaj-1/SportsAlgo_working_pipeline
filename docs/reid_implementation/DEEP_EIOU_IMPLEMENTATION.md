# Deep-EIoU Online Tracker Implementation Document

**Document Status:** Complete  
**Date:** 2026-11-09  
**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Primary Module:** `src/exp_det_track/tracker/deep_eiou.py`  
**Unit Tests:** `tests/test_deep_eiou.py`  

---

## 1. Executive Summary and Architecture

The **Deep-EIoU Online Multi-Object Tracker** has been implemented from scratch in `src/exp_det_track/tracker/deep_eiou.py` in strict accordance with:
1. The research paper: *Iterative Scale-Up ExpansionIoU and Deep Features Association for Multi-Object Tracking in Sports* (Huang et al., WACV 2024 / arXiv:2306.13074).
2. The official open-source repository: `https://github.com/hsiangwei0903/Deep-EIoU`.
3. The project requirements and data contracts established in Prompt 2 (`TrackletObservationRecord`, `DetectionRecord`, `DeepEIoUTrackerConfig`).

### Key Implementation Innovations
- **No Kalman Filter:** Eliminates the linear Constant Velocity Assumption (CVA), preventing catastrophic Kalman overshoot and drift during rapid player direction changes and broadcast camera pans.
- **Iterative Scale-Up ExpansionIoU (ISU-EIoU):** Symmetrically expands bounding boxes around their true centroids across an ordered sequence of scales ($s \in [1.0, 1.1, 1.2, 1.3]$), recovering fast player displacements without causing false merges in crowded scenes.
- **Two-Stage Detection Association:** Partitions incoming detections into high-confidence ($conf \ge \tau_{\text{track}}$, default 0.60) and low-confidence ($\tau_{\text{low}} \le conf < \tau_{\text{track}}$, default $0.10 \le conf < 0.60$) pools. Low-confidence detections recover occluded or blurred players without spawning spurious tracklets.
- **Strict Data Contract Preservation:** Every emitted observation is a verified `TrackletObservationRecord` preserving the exact composite key provenance `(sequence_id, frame_id, det_idx)` and source bounding box coordinates.
- **Clean Model Separation:**
  - **Mode A (D1):** Pure ExpansionIoU geometric tracking (appearance disabled). Fully functional and validated.
  - **Mode B (D2):** Internal OSNet appearance association. Verified and cleanly reported as BLOCKED due to absence of OSNet weights in `models/`, without disrupting Mode A.
  - **External Long-Term Re-ID (Swin6 BPBReID):** Downstream post-processing pipeline (Stages 4-5) remains isolated.

---

## 2. Module Interfaces and Component Design

### 2.1 Vectorized ExpansionIoU (`expansion_iou_batch`)
Located in `src/exp_det_track/tracker/deep_eiou.py`:
```python
def expansion_iou_batch(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
```
- **Inputs:**
  - `boxes_a`: $(N, 4)$ array of $[x1, y1, x2, y2]$ boxes.
  - `boxes_b`: $(M, 4)$ array of $[x1, y1, x2, y2]$ boxes.
  - `scale`: expansion scalar $s \ge 1.0$.
- **Outputs:** $(N, M)$ array of overlap affinities in $[0.0, 1.0]$.
- **Vectorized Formula:**
  - Centroids: $xc = (x1 + x2)/2$, $yc = (y1 + y2)/2$.
  - Half-dimensions scaled: $half\_w = s \cdot w / 2$, $half\_h = s \cdot h / 2$.
  - Expanded corners: $[xc - half\_w, yc - half\_h, xc + half\_w, yc + half\_h]$.
  - Broadcasted intersection area divided by sum of expanded areas minus intersection.
  - Efficiently handles empty inputs returning `(N, M)` zeros.

### 2.2 Tracklet Lifecycle State Machine (`STrackEIoU`)
Tracklets transition through four unambiguous states:
```
[High-Conf Detection] ──> Tentative (hit 1)
                              │
               (hits >= min_hits)
                              ▼
                           Tracked (Active & Emitted)
                              │
                    (missed in frame)
                              ▼
                         Lost (Coasting)
                         │          │
    (matched in coast)   │          │ (time_since_update > max_age)
    ─────────────────────┘          ▼
                                 Removed (Terminated)
```
- **`Tentative`:** Spawned by high-confidence detection. Requires `min_hits` (default 3) consecutive detections to confirm. Missed tentative tracks are immediately pruned.
- **`Tracked`:** Active confirmed tracklet updated in the current frame.
- **`Lost`:** Confirmed tracklet missed in the current frame. Coasts in memory for up to `max_age` (default 20 frames).
- **`Removed`:** Terminated tracklet whose coast duration exceeded `max_age`.

### 2.3 `DeepEIoUTracker` Association Pipeline
The per-frame `update()` method executes in 10 atomic steps:
1. **Detection Partitioning:** Separates verified `DetectionRecord`s into high-confidence ($\ge 0.60$) and low-confidence ($[0.10, 0.60)$) subsets.
2. **Tracklet Pooling:** Combines currently active confirmed tracks and coasting lost tracks into `pool_tracks`.
3. **Stage 1 Association (Iterative Scale-Up):**
   - Progressively matches `pool_tracks` and `dets_high` across scales $[1.0, 1.1, 1.2, 1.3]$.
   - Cost gate: $1.0 - \text{iou\_threshold}$ (default $1.0 - 0.30 = 0.70$).
   - Solved via `linear_sum_assignment`.
   - Matched tracks are updated and promoted to active.
4. **Stage 2 Association (Low-Confidence Recovery):**
   - Unmatched confirmed tracks from Stage 1 are matched against `dets_low` at unit scale $s=1.0$.
   - Prevents active tracks from coasting due to momentary motion blur or occlusion.
   - Low-confidence detections never spawn new tracks.
5. **Tentative Track Association:** Matches remaining unmatched `dets_high` against existing tentative tracks. Promotes tracks reaching `min_hits` to confirmed.
6. **Track Initiation:** Remaining unmatched `dets_high` spawn new tentative tracklets.
7. **Lifecycle Updating:**
   - Unmatched confirmed tracks transition to `Lost` (`time_since_update = 1`).
   - Unmatched lost tracks increment `time_since_update`; if $> max_age$, marked `Removed`.
   - Unmatched tentative tracks are discarded.
8. **Pool Reconstitution:** Synchronizes `tracked_stracks`, `lost_stracks`, `tentative_stracks`, and `removed_stracks`.
9. **Diagnostics Logging:** Records frame-level counts (scale hits, active counts, lost counts).
10. **Record Emission:** Emits typed `TrackletObservationRecord` instances for all confirmed tracks observed in the frame.

---

## 3. Unit and Contract Test Verification

A dedicated test suite `tests/test_deep_eiou.py` was implemented and verified with 12 comprehensive unit tests:

| Test Name | Verified Behavior | Status |
| :--- | :--- | :--- |
| `test_expansion_iou_identity` | Identical boxes yield exact 1.0 at $s=1.0$ and $s=1.3$ | PASS |
| `test_expansion_iou_disjoint_and_scale_recovery` | Disjoint boxes (0.0 at $s=1.0$) achieve $>0$ overlap at $s=1.3$ | PASS |
| `test_expansion_iou_scale_monotonicity` | EIoU is non-decreasing with increasing scale | PASS |
| `test_expansion_iou_empty_inputs` | Zero-dimension arrays return empty matrices without crashing | PASS |
| `test_linear_assignment_gating` | Hungarian assignments exceeding cost threshold are rejected | PASS |
| `test_tracker_tentative_to_confirmed_lifecycle` | Promotion from tentative to confirmed strictly requires `min_hits=3` | PASS |
| `test_tracker_iterative_scale_up_association` | Fast-moving player with 0 IoU matches via scale expansion | PASS |
| `test_tracker_low_conf_recovery` | Low-conf detection recovers track; isolated low-conf does not spawn | PASS |
| `test_tracker_max_age_termination` | Lost track coasts up to `max_age=3` and terminates on frame 4 | PASS |
| `test_tracker_mode_b_missing_weights_blocked` | Mode B with missing weights cleanly raises descriptive `FileNotFoundError` | PASS |
| `test_tracker_composite_key_integrity` | Emitted observations preserve `sequence_id`, `frame_id`, and `det_idx` | PASS |
| `test_tracker_diagnostics_telemetry` | `get_tracker_diagnostics()` returns complete scale breakdown | PASS |

### Overall Regression Status
- Contract test suite: 17 / 17 passed.
- Deep-EIoU test suite: 12 / 12 passed.
- Legacy C3/C13 regression tests: 37 / 37 passed.
- **Total Passing Tests:** 66 / 66 (100% pass rate).


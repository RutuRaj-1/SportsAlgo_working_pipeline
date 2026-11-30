# Data Contracts & Schema Specification: Deep-EIoU Reliable Re-ID

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx`  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Reference Code:** `src/exp_det_track/contracts/schemas.py` and `validators.py`  

---

## 1. Primary Entity Schemas & Type Contracts

All entities are implemented as versioned dataclass records in [`src/exp_det_track/contracts/schemas.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/contracts/schemas.py).

### A. DetectionRecord (Frozen Input Contract)
Represents a raw or NMS-kept player observation. Joined strictly via composite key.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `sequence_id` | `str` | Video clip / sequence identifier (e.g. `"test_video"`). |
| `frame_id` | `int` | Sequential frame index ($\ge 0$). |
| `det_idx` | `int` | Sequential detection index within the frame ($\ge 0$). |
| `x1`, `y1` | `float` | Top-left bounding box pixel coordinates. |
| `x2`, `y2` | `float` | Bottom-right bounding box pixel coordinates ($x2 > x1, y2 > y1$). |
| `detector_confidence`| `float` | Upstream YOLO detection confidence in $[0.0, 1.0]$. |
| `source_video_hash` | `str` | Full or 16-hex SHA-256 of the source video. |
| `class_id` | `int` | Class identifier (default `0` for player). |
| `nms_kept` | `bool` | True if detection survived Stage 2 NMS filtering. |

**Composite Key:** `(sequence_id, frame_id, det_idx)` $\to$ e.g. `"test_video:000042:0007"`.

---

### B. EmbeddingRecord (Appearance Descriptor Contract)
Represents a precomputed part-based feature vector. Supports valid and unavailable descriptors.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `sequence_id` | `str` | Matches DetectionRecord composite key. |
| `frame_id` | `int` | Matches DetectionRecord composite key. |
| `det_idx` | `int` | Matches DetectionRecord composite key. |
| `embedding_backend` | `str` | Model identifier (e.g. `"bpbreid_swin6_from_test2"`). |
| `checkpoint_hash` | `str` | SHA-256 hash of the weight checkpoint. |
| `embedding_dimension`| `int` | Feature dimension per part ($D=512$). |
| `part_count` | `int` | Number of body parts ($K=6$). |
| `part_ids` | `list[int]` | List of part indices $[0, 1, \dots, K-1]$. |
| `embedding` | `list[float]` | Flattened vector of size $K \times D = 3,072$. `None` if invalid. |
| `part_visibility` | `list[float]` | Length-$K$ visibility scores in $[0.0, 1.0]$. |
| `embed_valid` | `bool` | True only if crop height $\ge 96$px, in-bounds, and non-NaN. |
| `appearance_quality` | `float` | Multi-signal quality score $q \in [0.0, 1.0]$. |
| `crop_height` | `float` | Height of original detector crop in pixels. |
| `crop_width` | `float` | Width of original detector crop in pixels. |
| `preprocessing_version`| `str` | ImageNet normalization and resize version string. |
| `embed_skip_reason` | `str` | Reason if invalid: `"below_min_height"`, `"crop_oob"`, `"model_nan"`. |

---

### C. TrackletObservationRecord (Frame-Level Tracking Output)
Represents a tracked box emitted by an online tracker.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `sequence_id` | `str` | Sequence identifier. |
| `tracker_name` | `str` | Tracker engine identifier (`"deep_eiou"` or `"boosttrack"`). |
| `tracker_version` | `str` | Version string (`"1.0.0"`). |
| `tracker_run_id` | `str` | Unique execution instance identifier. |
| `tracklet_id` | `int` | Integer track identifier assigned by online tracker. |
| `frame_id` | `int` | Video frame index. |
| `det_idx` | `int` | Upstream detection index, or `-1` for synthetic rows. |
| `x1`, `y1`, `x2`, `y2`| `float` | Bounding box coordinates. |
| `detector_confidence`| `float` | Detection confidence or interpolated confidence. |
| `observation_status`| `str` | Tracklet state: `"confirmed"`, `"tentative"`, or `"lost"`. |
| `is_synthetic` | `bool` | False for real detections; True for Kalman backfill / interp. |
| `box_source` | `str` | Provenance: `"original"`, `"kalman"`, `"interp"`, `"optflow"`. |
| `source_detection_key`| `str` | Exact `(sequence_id:frame_id:det_idx)` key or `None`. |

---

### D. TrackletSummaryRecord (Node Representation)
Summarizes a completed online tracklet across its lifespan.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `sequence_id` | `str` | Sequence identifier. |
| `tracklet_id` | `int` | Tracklet integer identifier. |
| `start_frame` | `int` | First observed frame index. |
| `end_frame` | `int` | Last observed frame index ($\ge start\_frame$). |
| `observation_count` | `int` | Total frames tracked. |
| `original_det_count` | `int` | Count of genuine (non-synthetic) detector observations. |
| `source_detection_keys`| `list[str]`| Chronological list of associated detection keys. |
| `duration_frames` | `int` | $end\_frame - start\_frame + 1$. |
| `first_box`, `last_box`| `tuple` | $[x1, y1, x2, y2]$ at track start and end. |
| `first_center`, `last_center`| `tuple` | Centroids $(cx, cy)$ at track start and end. |
| `trajectory_summary`| `dict` | Kinematics: displacement, mean speed, velocity direction. |
| `motion_reliability`| `float` | Continuity and motion smoothness metric in $[0.0, 1.0]$. |
| `appearance_quality_summary`| `dict` | Number of valid crops, mean quality $q$, mean height. |
| `tracker_config_hash`| `str` | Hash of tracker parameters that produced this tracklet. |

---

### E. IdentityExemplarRecord (Multi-Exemplar Memory Entry)
Stored in the multi-exemplar identity memory gallery ($K \le 5$).

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `identity_or_tracklet_key`| `str` | Owning tracklet or canonical identity key. |
| `exemplar_id` | `int` | Integer index in gallery ($0 \le exemplar\_id < 5$). |
| `source_detection_key`| `str` | Exact detection composite key providing this crop. |
| `frame_id` | `int` | Video frame where exemplar was captured. |
| `part_count` | `int` | $K=6$. |
| `embedding_dimension`| `int` | $D=512$. |
| `embedding` | `list[float]` | Flattened L2-normalized feature vector. |
| `part_visibility` | `list[float]` | Per-part visibility scores. |
| `crop_dimensions` | `tuple[int, int]` | $(height, width)$ of crop. |
| `appearance_quality` | `float` | Quality score $q \ge 0.40$. |
| `detector_confidence`| `float` | YOLO confidence for this crop. |
| `blur_var` | `float` | Laplacian variance blur measure. |
| `truncation_frac` | `float` | Frame truncation fraction. |
| `is_multi_person` | `bool` | Must be False (multi-person crops rejected). |
| `selection_reason` | `str` | e.g. `"initial_high_q"`, `"temporal_spread"`. |

---

### F. CandidatePairRecord (Multi-Cue Candidate Edge)
Directed association candidate edge between an earlier tracklet and a later tracklet.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `candidate_id` | `str` | Composite key: `"{src_key}__to__{dst_key}"`. |
| `source_tracklet_id` | `int` | Predecessor tracklet ID. |
| `target_tracklet_id` | `int` | Successor tracklet ID. |
| `gap_frames` | `int` | Forward frame gap: $dst.start\_frame - src.end\_frame > 0$. |
| `gap_seconds` | `float` | Gap duration in seconds. |
| `appearance_available`| `bool` | True if both tracklets have valid appearance exemplars. |
| `appearance_features` | `dict` | Masked cosine, unmasked cosine, part agreement. |
| `motion_features` | `dict` | Directional consistency, velocity error, displacement. |
| `spatial_features` | `dict` | Pixel endpoint distance, scale ratio, pitch distance (m). |
| `temporal_features` | `dict` | Gap penalty, gap category (`"short"`, `"medium"`, `"long"`). |
| `cue_reliabilities` | `dict` | $r_{app}, r_{motion}, r_{spatial}, r_{temporal} \in [0.0, 1.0]$. |
| `missing_cue_mask` | `dict` | Boolean flags indicating unobserved cues. |
| `cannot_link` | `bool` | True if tracklets co-occur in time or are forbidden. |
| `eligible` | `bool` | False if hard-gated out (gap, speed, or cannot-link). |

---

### G. AssociationDecisionRecord (Calibrated Output Contract)
Audit log entry for an association decision.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `decision_id` | `str` | Unique decision identifier. |
| `candidate_id` | `str` | Candidate pair identifier. |
| `raw_score` | `float` | Logit score $z_{ij}$. |
| `raw_probability` | `float` | $\sigma(z_{ij}) \in [0.0, 1.0]$. |
| `calibrated_probability`| `float` | $P(same \mid evidence) \in [0.0, 1.0]$. |
| `auto_link_threshold`| `float` | Auto-link floor (default `0.98`). |
| `review_threshold` | `float` | Review floor (default `0.80`). |
| `ambiguity_margin` | `float` | Required difference vs. competitor (default `0.05`). |
| `hard_gate_outcomes` | `dict` | Booleans for temporal, speed, and cannot-link gates. |
| `assignment_result` | `str` | `"assigned"`, `"unassigned"`, `"competing_match"`. |
| `decision` | `str` | Strict enum: `"LINK"`, `"REJECT"`, or `"ABSTAIN"`. |
| `reason_codes` | `list[str]` | Machine-readable explanation tags. |
| `model_checkpoint_sha256`| `str` | Checkpoint hash. |
| `config_hash` | `str` | Configuration hash. |

---

### H. CanonicalIdentityRecord (Reconciliation Output Contract)
Final canonical identity assignment post-reconciliation.

| Field Name | Type | Constraint / Description |
|:---|:---|:---|
| `sequence_id` | `str` | Video sequence identifier. |
| `canonical_identity_id`| `int` | Integer persistent player ID. |
| `original_tracklet_ids`| `list[int]` | Reversible list of merged online tracklet IDs. |
| `accepted_merge_edges` | `list[tuple]` | Directed edges $(src \to dst)$ in merge chain. |
| `merge_lineage` | `list[dict]` | Timestamped record of merged components. |
| `identity_group_validation_status`| `str` | `"VALID_ACYCLIC"`, `"VALID_SOLITARY"`. |
| `cannot_link_violation_count`| `int` | Must be strictly 0. |

---

## 2. Strict Validation & Invariant Rules

The following 15 validation rules are implemented in [`src/exp_det_track/contracts/validators.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/contracts/validators.py):

1. **RULE-01-DUP-KEY:** Duplicate composite keys `(sequence_id, frame_id, det_idx)` are strictly prohibited (FATAL).
2. **RULE-02-DET-KEY-MISMATCH:** Non-synthetic tracklet observations must match an upstream detection key in the frozen detection universe (FATAL).
3. **RULE-03-BBOX-COORDS:** Bounding boxes must have finite coordinates with $x2 > x1$ and $y2 > y1$ (FATAL).
4. **RULE-04-FRAME-ORDER:** Frame IDs must be non-negative; candidate pairs must have forward temporal gap $\Delta t = dst.start - src.end > 0$ (FATAL).
5. **RULE-05-EMB-DIMS:** Embedding vector length must equal $K \times D$; discovered dimensions must match verified checkpoint constants (FATAL).
6. **RULE-06-NON-FINITE-EMB:** Descriptors with NaN or Inf values are rejected from similarity computation (FATAL).
7. **RULE-07-ZERO-NORM-EMB:** Descriptors with L2 norm $< 10^{-6}$ are rejected as degenerate (FATAL).
8. **RULE-08-PART-VIS:** Part-visibility scores must have length $K$ and values in $[0.0, 1.0]$ (FATAL).
9. **RULE-09-PROB-RANGE:** Match probabilities must be strictly bounded in $[0.0, 1.0]$ (FATAL).
10. **RULE-10-CUE-RELIABILITY:** Cue reliabilities $r_{app}, r_{motion}, r_{spatial}, r_{temporal}$ must reside in $[0.0, 1.0]$ (FATAL).
11. **RULE-11-TRACKER-ID:** Observations must specify non-empty `tracker_name`, `tracker_version`, and `tracker_run_id` (FATAL).
12. **RULE-12-SYNTHETIC-MISUSE:** Synthetic boxes (`is_synthetic=True`) must have `box_source != "original"`, `det_idx == -1`, and must never enter appearance galleries (FATAL).
13. **RULE-13-CANONICAL-MAP:** Canonical identity groups must be non-empty, contain unique member IDs, and have 0 co-present cannot-link conflicts (FATAL).
14. **RULE-14-DECISION-STATE:** Decision must be strictly one of `{"LINK", "REJECT", "ABSTAIN"}` with non-empty reason codes (FATAL).
15. **RULE-15-PROVENANCE:** Every record must preserve source video hash, checkpoint SHA-256, and configuration hash (FATAL).


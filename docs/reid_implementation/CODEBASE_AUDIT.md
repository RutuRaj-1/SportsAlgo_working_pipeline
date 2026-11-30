# Codebase Forensic Audit & Implementation Baseline

**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx` — *Deep-EIoU Powered Tracking & Reliable Player Re-Identification*  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd` (*docs(c13): add Branch 4 validation audit, master SportsAlgo docx report, and research documents*)  
**Audit Date:** 2026-11-09  
**Execution Context:** Local Worktree (`c:\Users\bhome\OneDrive\Desktop\SportsAlgo\football_vision_worktree`)  

---

## 1. Executive Summary & Audit Objectives

This document establishes the comprehensive technical baseline for implementing the **Deep-EIoU Powered Tracking & Reliable Player Re-Identification** pipeline specified in `SportsAlgo_ReID_PRD_Final.docx`. 

The PRD defines a decoupled, two-level architecture:
1. **Online Tracklet Generation:** A fast, short-term online multi-object tracker based on Deep-EIoU (Iterative Scale-Up ExpansionIoU combined with deep appearance features) to generate temporally continuous, high-purity local tracklets.
2. **Reliability-Aware Long-Term Identity Layer:** An offline, multi-cue identity association and reconciliation engine consuming Swin6 part-based descriptors, maintaining a multi-exemplar memory bank (up to $K=5$ exemplars), calculating calibrated match probabilities $P(\text{same player} \mid \text{evidence})$, enforcing hard cannot-link constraints (co-presence negative graphs), and producing verifiable, auditable identity decisions.

In accordance with Prompt 1, this audit forensically inspects the actual codebase (source code, configuration, schemas, checkpoints, and tests), identifies reusable vs. missing components, documents technical debt and environmental boundaries, and establishes an exact requirement-to-module mapping before any production code modification begins.

---

## 2. Git Safety & Branch Audit

### 2.1 Branch Lineage and Active Status
- **Active Branch:** `exp/05-deep-eiou-reliable-reid`
- **Starting Point / Root:** Commit `5064cbd` on branch `exp/04-quality-gated-reid`.
- **Preceding Experiments & Lineage:**
  ```mermaid
  gitGraph
     commit id: "0ffbede (Initial pipeline)"
     branch exp/01-bytetrack-memory
     commit id: "e12d0d8 (ByteTrack)"
     commit id: "25639bc (Docs)"
     checkout main
     branch exp/02-botsort-swin6
     commit id: "8398667 (BoT-SORT + GMC)"
     commit id: "5d10986 (Docs)"
     checkout main
     branch exp/03-ocsort-relink
     commit id: "13f2ee3 (OC-SORT + Swin6)"
     commit id: "400c3b0 (C3-B validation)"
     branch exp/04-quality-gated-reid
     commit id: "0761b11 (C13 Quality-Gated Re-ID)"
     commit id: "5064cbd (Branch 4 audit & reports)"
     branch exp/05-deep-eiou-reliable-reid
     commit id: "HEAD (Active work)"
  ```

### 2.2 Working Tree Status & Preservation
- Prior to creating `exp/05-deep-eiou-reliable-reid`, `git status -s` revealed:
  - `D Update/SportsAlgo_Report.docx` (unstaged deletion)
  - `?? Update/SportsAlgo_Weekly_Report.docx` (untracked file)
- **Safety Guarantee:** No user files were discarded, reset, or cleaned. The working tree changes in `Update/` are preserved intact.
- **Isolation Invariant:**
  - Branch `main` is untouched.
  - No remote pushes, force pushes, or branch merges have occurred or will occur.
  - All experimental modifications are strictly contained within `exp/05-deep-eiou-reliable-reid`.

---

## 3. High-Level Repository Architecture

```
football_vision_worktree/
├── src/
│   ├── config.py                     # Master configuration, env resolvers, and feature flags
│   ├── detection/
│   │   ├── detect.py                 # Core detection utilities
│   │   └── detector_adapter.py       # Batched detector abstraction (YOLO / Ultralytics)
│   ├── exp_det_track/                # Primary 9-Stage Offline Detection & Tracking Pipeline
│   │   ├── stage_1_detect.py         # Stage 1: YOLO batched inference -> stage_1_detections.parquet
│   │   ├── stage_2_nms.py            # Stage 2: Per-frame torchvision NMS -> stage_2_nms_detections.parquet
│   │   ├── stage_2b_embed.py         # Stage 2b: Precompute Swin6 part embeddings -> stage_2b_embeddings.parquet
│   │   ├── stage_3_track_forward.py  # Stage 3: Forward Kalman tracking (BoostTracker / OC-SORT)
│   │   ├── stage_4_track_backward.py # Stage 4: Backward Kalman tracking (time-reversed)
│   │   ├── stage_5_merge_tracks.py   # Stage 5: Forward-backward mean-IoU consensus merge
│   │   ├── stage_5b_embed.py         # Stage 5b: Tracklet-sampled embedding producer (alternative to 2b)
│   │   ├── stage_5c_split.py         # Stage 5c: Tracklet-purity splitting pass (appearance seam detection)
│   │   ├── stage_6_aflink.py         # Stage 6: Offline association & re-linking (AFLink / Swin6 Relink / Multicut)
│   │   ├── stage_7_backfill.py       # Stage 7: Bidirectional occlusion backfill (Kalman / Interp / OptFlow)
│   │   ├── stage_8_smooth.py         # Stage 8: Trajectory smoothing (RTS smoother / GSI)
│   │   ├── stage_9_emit.py           # Stage 9: Final canonicalization, gate validation, schema emit
│   │   ├── reid_swin_backbone.py     # Timm-based Swin-B feature extractor registration
│   │   ├── render_overlay.py         # Video visualization and track ID bounding-box renderer
│   │   ├── run.py                    # Multi-stage pipeline orchestrator and CLI entry point
│   │   ├── utils.py                  # Schema validator, GPU VRAM logger, directory resolvers
│   │   ├── tracker/                  # Online tracking algorithms and primitives
│   │   │   ├── boosttrack.py         # BoostTrack++ core implementation with OC-SORT hooks
│   │   │   ├── matching.py           # HMIoU, Soft-BIoU, Hungarian, OCM momentum, OCR recovery
│   │   │   ├── kalman_filter.py      # 8-state Kalman Filter (cx, cy, ar, h, velocities)
│   │   │   ├── gmc.py                # ORB-based Global Motion Compensation (camera pan warp)
│   │   │   └── neg_graph.py          # Mutual exclusion negative graph primitive
│   │   └── postprocess/              # Post-tracking association and refinement
│   │       ├── swin6_relink.py       # Combinations 3 (C3-B) & 13 (C13) Swin6 offline re-linker
│   │       ├── reid_quality.py       # C13 appearance quality estimation & adaptive fusion
│   │       ├── reid_appearance.py    # Multi-part cosine similarity, visibility masking, track pooling
│   │       ├── crop_gate.py          # Crop quality assessment (blur, truncation, multi-person containment)
│   │       ├── aflink.py             # Geometric & appearance-guided AFLink association
│   │       ├── multicut.py           # WS-merge constrained multicut clustering
│   │       ├── tracklet_split.py     # Purity seam splitting logic
│   │       ├── backfill_kalman.py    # Bidirectional Kalman gap backfilling
│   │       ├── backfill_interp.py    # Linear box interpolation
│   │       ├── backfill_optflow.py   # Farneback optical flow box backfill
│   │       └── gsi.py                # Gaussian-Smoothed Interpolation
│   ├── core/                         # Video frame readers, timing utilities
│   ├── export.py                     # Downstream export to JSONL and player kinematics tables
│   ├── server.py                     # FastAPI backend server with Redis Queue integration
│   └── jobs.py                       # Background RQ job executor for pipeline tasks
├── scripts/
│   ├── run_c3_experiment.py          # Combination 3 (C3-B) benchmark runner
│   ├── run_c13_experiment.py         # Combination 13 (C13) benchmark runner
│   ├── compare_runs.py               # Comparative metric evaluation tool
│   ├── build_report_docx.py          # Automated DOCX audit report generator
│   └── probe_bpbreid/                # Swin6 diagnostic scripts (ROC-AUC, ship-gate verdict)
├── models/
│   └── reid/
│       └── swin6_from_test2_220294995.pth.tar # Verified Swin6 Re-ID checkpoint (1.06 GB)
├── output/
│   └── test_run/                     # Baseline 768-frame frozen run outputs (stages 1-9 parquets)
└── tests/
    ├── test_ocsort_relink.py         # C3-B unit tests (21 tests passing)
    ├── test_quality_gated_reid.py    # C13 unit tests (16 tests passing)
    └── test_branch3_regression.py    # Regression tests (5 passing, 1 path-permission error)
```

---

## 4. Deep Forensic Inspection of Existing Subsystems

### 4.1 Detector and NMS Contracts
- **Stage 1 (`stage_1_detect.py`):**
  - Consumes video frames and runs YOLO26-L (`PLAYER_MODEL_PATH`, default `models/yolo26l.pt`).
  - Emits `stage_1_detections.parquet`.
  - Schema:
    - `frame_id`: `int64`
    - `det_idx`: `int64` (zero-indexed within each frame)
    - `x1`, `y1`, `x2`, `y2`: `float32` (bounding box in pixels)
    - `conf`: `float32` (detector confidence)
- **Stage 2 (`stage_2_nms.py`):**
  - Consumes `stage_1_detections.parquet` and performs torchvision NMS (`tv_ops.nms`).
  - Emits `stage_2_nms_detections.parquet`.
  - Schema preserves all original rows and appends:
    - `nms_kept`: `bool` (indicates whether detection survived NMS)
  - Loader helper `load_nms_detections()` returns only rows where `nms_kept == True`.
- **Invariant:** In benchmark runs (C3, C13, and the future Deep-EIoU), the Stage 1 and Stage 2 NMS Parquet files are **frozen inputs**. The tracker must never re-run detection, ensuring exact detector parity across experiments.

### 4.2 Online Trackers (BoostTrack++, BoT-SORT, OC-SORT)
- **`src/exp_det_track/tracker/boosttrack.py` (`BoostTracker`):**
  - Encapsulates an 8-state Kalman Filter (`[cx, cy, ar, h, vcx, vcy, var, vh]`).
  - Features Height-Modulated IoU (`HMIoU`) and Soft-BIoU proximity buffer inflation in `matching.py`.
  - Implements Observation-Centric Re-Update (`ORU`) restoring Kalman velocity on coasting track recovery.
  - Implements an optional in-tracker appearance veto (§3) comparing detection embeddings against a running track appearance accumulator.
- **OC-SORT Hooks in `BoostTracker`:**
  - `ocsort_match` in `matching.py` implements:
    1. **Observation-Centric Momentum (OCM):** Motion direction consistency cost $\Delta \theta / \pi$ between tracklet velocity history over $\Delta t$ frames and candidate detection displacement.
    2. **Observation-Centric Recovery (OCR):** Re-checks unmatched confirmed tracks against unmatched detections using their last observed raw box, bypassing Kalman drift.
- **BoT-SORT / GMC:**
  - `src/exp_det_track/tracker/gmc.py` (`ORB_GMC`) calculates an affine warp matrix between consecutive video frames using ORB features to compensate for broadcast camera panning before Kalman matching.

### 4.3 Deep-EIoU Forensic Status
- **Comprehensive Codebase Audit Finding:**
  - An exhaustive forensic search across all branches (`main`, `exp/01`, `exp/02`, `exp/03`, `exp/04`, `audit/four-experiments-validation`) confirms that **no implementation of Deep-EIoU exists in this repository**.
  - In commit `fbbe4d3` (`docs/reports/validation/c9_results.md`), an audit of Teammate C9 (*Deep-EIoU + OSNet + GTA*) concluded:
    > *"no artifacts, source code, execution logs, or configuration entries corresponding to C9 exist in this codebase... formally classified as INCONCLUSIVE (MISSING EVIDENCE)."*
  - **Conclusion:** Deep-EIoU (ExpansionIoU scale-up formulation, appearance cost integration, and associated online tracker adapter) is completely absent and must be implemented from the ground up as required by the PRD.

### 4.4 Feature Extraction & Swin6 Checkpoints
- **Architecture:** `src/exp_det_track/reid_swin_backbone.py` registers a Timm-based `swin_base_patch4_window12_384` backbone into the BPBReID/PRTreID factory.
- **Checkpoint on Disk:** `models/reid/swin6_from_test2_220294995.pth.tar` (1,064,198,809 bytes).
- **Properties:**
  - Back-end: `bpbreid_swin6_from_test2`
  - Dimensions: $K = 6$ body parts, $D = 512$ feature dimensions per part (total flattened dimension = 3,072).
  - Normalization: L2 normalized per-part embedding.
  - Part Visibility: Explicit visibility vector $\mathbf{v} \in [0, 1]^K$ output by the model's learnable visibility head.

### 4.5 Stage 2b Precomputed Embeddings & Parquet Schema
- **Module:** `src/exp_det_track/stage_2b_embed.py`
- **Output:** `stage_2b_embeddings.parquet`
- **Arrow Schema Contract:**
  - `frame_id`: `int64`
  - `det_idx`: `int64`
  - `embedding`: `list<float16>` (size 3,072)
  - `part_visibility`: `list<float16>` (size 6)
  - `embed_valid`: `bool` (True if crop height $\ge 96$px, crop inside frame bounds, and non-NaN)
  - `embed_skip_reason`: `string` (`"below_min_height"`, `"crop_oob"`, `"model_nan"`, or `""`)
  - *Optional (when `REID_CROP_GATE_ENABLED=True`):* `crop_flagged` (`bool`), `crop_badness` (`float32`), `crop_multi` (`bool`), `crop_blur` (`float32`), `crop_trunc` (`float32`), `crop_minsize` (`bool`).
- **Key Integrity Contract:** Embeddings are strictly joined to detections via the composite key `(frame_id, det_idx)`.

### 4.6 C3-B and C13 Association Implementations
- **Module:** `src/exp_det_track/postprocess/swin6_relink.py` and `reid_quality.py`.
- **C3-B (Fixed-Weight Re-Linker):**
  - Combines appearance cost $c_{app} = 1 - \text{cosine}(A, B)$, spatial distance cost $c_{spatial} = d / (v_{max} \cdot \Delta t)$, and temporal cost $c_{temporal} = \Delta t / \Delta t_{max}$ using fixed static weights ($w_{app}=0.60, w_{spatial}=0.20, w_{temporal}=0.20$).
  - Evaluates bipartite global assignment via `scipy.optimize.linear_sum_assignment`.
- **C13 (Quality-Gated Adaptive Re-Linker):**
  - Evaluates multi-signal appearance quality $q \in [0, 1]$ via `compute_appearance_quality`:
    $$q = w_{part} \cdot q_{part} + w_{scale} \cdot q_{scale} + w_{conf} \cdot q_{conf} + w_{vol} \cdot q_{vol}$$
  - Dynamically modulates appearance vs. motion weights via `adaptive_fusion`:
    $$\alpha(q) = w_{app} \cdot \beta(q), \quad \beta(q) = \max(q, q_{floor})$$
    $$\text{effective\_weight}_{motion} = 1.0 - \alpha(q)$$
  - Enforces hard constraints:
    1. Negative graph: Co-present tracklets sharing any frame are prohibited from merging.
    2. Temporal causality: $\Delta t = \text{start}_B - \text{end}_A > 0$ and $\Delta t \le \text{max\_gap}$.
    3. Kinematic feasibility: speed $v = d / \Delta t \le v_{max}$.
  - Records full candidate diagnostics (`CandidateDiagnostic`) for every evaluated pair.

### 4.7 Downstream Processing & Emitted Outputs
- **Stage 5c (`stage_5c_split.py`):** Purity seam detection cutting tracklets where internal appearance cosine dips below 0.80.
- **Stage 6 (`stage_6_aflink.py`):** Coordinates AFLink, Swin6 Relinking, and WS-Merge Constrained Multicut.
- **Stage 7 (`stage_7_backfill.py`):** Reconstructs missed detections using bidirectional Kalman interpolation, tagging synthetic boxes with `is_synthetic=True` and `box_source="kalman"`.
- **Stage 8 (`stage_8_smooth.py`):** Trajectory smoothing using RTS Kalman smoothing or GSI.
- **Stage 9 (`stage_9_emit.py`):** Produces `stage_9_final.parquet`, validating bounding box coordinates, monotonic frame progression, and computing weighted track confidence.

---

## 5. Technical Debt, Risks & Compatibility Audit

### 5.1 Hardcoded Absolute Paths
- **Observation:** Multiple existing scripts (`scripts/run_c3_experiment.py`, `scripts/run_c13_experiment.py`, `tests/test_branch3_regression.py`) contain hardcoded external absolute paths such as:
  `C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink`
- **Impact:** When executed inside sandboxed environments or on different machines, these absolute paths cause `PermissionError` (as seen in `test_branch3_regression.py`) or file-not-found failures.
- **Remediation for exp/05:** All paths in the new Deep-EIoU pipeline must resolve relative to the workspace root or environment variables (`DATA_ROOT`, `EXP_OUTPUT_DIR`) with graceful directory fallback.

### 5.2 Appearance-Geometry Conflation
- In previous iterations, trackers frequently conflated detection confidence, crop scale, and match probability into single uncalibrated scalar costs.
- The PRD explicitly mandates maintaining **four distinct signals**:
  1. Detector confidence $s_{det}$
  2. Descriptor quality $q_{app}$
  3. Trajectory continuity/reliability $q_{motion}$
  4. Calibrated match probability $P(\text{same player} \mid \text{evidence})$

### 5.3 Single-Vector Track Memory
- Existing `TrackAppearance` in `reid_appearance.py` collapses all valid crops of a tracklet into a single mean embedding vector:
  $$\mathbf{e}_{track} = \frac{\sum_i v_i \cdot \mathbf{e}_i}{\sum_i v_i}$$
- **PRD Finding:** An unconditional running average or single-vector pool is susceptible to **gallery poisoning** (one wrong box or partial occlusion contaminates the entire track vector).
- **PRD Requirement:** Implement a multi-exemplar memory bank maintaining up to $K=5$ qualified, distinct exemplars per tracklet, with freeze-on-ambiguity semantics.

### 5.4 Class Imbalance in Negative Pairs
- If negative candidate pairs are constructed naively across all pairwise combinations, millions of trivial negatives are generated, falsely inflating Specificity and TN counts while masking true false merges.
- The evaluation candidate universe must be explicitly bounded and versioned.

---

## 6. PRD Requirement to Source Module Mapping Matrix

The table below maps every PRD requirement to existing modules, necessary extensions, and new modules to be implemented:

| PRD Req ID | Requirement Description | Status | Existing Module / Target File | Action Required |
|:---|:---|:---|:---|:---|
| **FR-001** | Standardized frozen detection input | Reusable | `src/exp_det_track/stage_1_detect.py`, `stage_2_nms.py` | Reuse frozen detections (`stage_2_nms_detections.parquet`). |
| **FR-002** | Exact `(frame_id, det_idx)` descriptor linkage | Reusable | `src/exp_det_track/stage_2b_embed.py` | Verify key parity and enforce strict dictionary join. |
| **FR-003** | Dynamic embedding schema discovery | Reusable | `stage_2b_embed.py`, `reid_swin_backbone.py` | Inspect checkpoint metadata dynamically ($K=6, D=512$). |
| **FR-004** | Immutability of inputs & checkpoints | Reusable | Read-only input discipline in runner scripts | Read-only ingestion; hash inputs at run start. |
| **FR-005** | Immutable run manifest | Needs Ext | `scripts/run_c13_experiment.py` -> `scripts/run_exp05_experiment.py` | Generate comprehensive `run_manifest.json` with all hashes. |
| **FR-006** | Dedicated experiment output namespace | Reusable | `experiments/exp05-deep-eiou-reid/` | Ensure all outputs write to isolated experiment folder. |
| **FR-007** | Deep-EIoU online tracker adapter | **Missing** | `src/exp_det_track/tracker/deep_eiou.py` | **Implement Deep-EIoU online tracker & ExpansionIoU algorithm.** |
| **FR-008** | Tracker parity comparison mode | Reusable | `src/exp_det_track/tracker/boosttrack.py` | Run Deep-EIoU and BoostTracker on identical NMS detections. |
| **FR-009** | Tracklet provenance & life cycle | Reusable | `Track` class in `boosttrack.py` / `TrackletSummary` | Track creation frame, termination reason, and observation keys. |
| **FR-010** | Appearance descriptor validity checks | Reusable | `src/exp_det_track/postprocess/reid_quality.py` | Reject zero-norm, non-finite, and NaN embeddings. |
| **FR-011** | Retention of small player crops | Reusable | `stage_2b_embed.py`, `crop_gate.py` | Retain small detections in track stream; mark appearance unavailable. |
| **FR-012** | Part-aware Swin6 similarity | Reusable | `src/exp_det_track/postprocess/reid_appearance.py` | Joint visibility masking (`masked_mean_cosine`). |
| **FR-013** | Independent appearance & motion quality | Reusable | `src/exp_det_track/postprocess/reid_quality.py` | Separate $q_{app}$ from $q_{motion}$ and match probability. |
| **FR-014** | Multi-exemplar identity memory ($K \le 5$) | **Missing** | `src/exp_det_track/postprocess/identity_memory.py` | **Implement multi-exemplar gallery with diverse exemplar storage.** |
| **FR-015** | Safe gallery update & anti-poisoning | **Missing** | `src/exp_det_track/postprocess/identity_memory.py` | **Freeze gallery on collisions, occlusions, and ambiguous links.** |
| **FR-016** | Bounded candidate pair generation | Needs Ext | `src/exp_det_track/postprocess/candidate_generator.py` | Implement gap, speed, and cannot-link candidate generation. |
| **FR-017** | Multi-cue feature vector construction | **Missing** | `src/exp_det_track/postprocess/multi_cue_fusion.py` | **Construct normalized appearance, motion, spatial, temporal cues.** |
| **FR-018** | Calibrated match probability $P_{match}$ | **Missing** | `src/exp_det_track/postprocess/match_calibrator.py` | **Implement logistic pair scorer + isotonic / Platt calibration.** |
| **FR-019** | Hard cannot-link & overlap constraints | Reusable | `src/exp_det_track/tracker/neg_graph.py`, `swin6_relink.py` | Enforce co-presence mutual exclusion and temporal ordering. |
| **FR-020** | One-to-one assignment with unmatched nodes| Reusable | `scipy.optimize.linear_sum_assignment` | Add dummy row/column nodes to Hungarian cost matrix. |
| **FR-021** | Explicit Link / Reject / Abstain policy | **Missing** | `src/exp_det_track/postprocess/identity_reconciliation.py`| **Auto-link ($\ge 0.98$), review band ($[0.80, 0.98)$), reject ($<0.80$).** |
| **FR-022** | Ambiguity margin thresholding | **Missing** | `src/exp_det_track/postprocess/identity_reconciliation.py`| **Abstain if top-1 and top-2 candidate probabilities differ $< \delta$.** |
| **FR-023** | Global constrained reconciliation | Reusable | `src/exp_det_track/postprocess/multicut.py`, `swin6_relink.py` | Verify full connected component consistency before merging. |
| **FR-024** | Reversible canonical identity mapping | Reusable | `swin6_relink.py` (`id_mapping`) | Export `identity_map.parquet` mapping tracklet IDs to canonical IDs. |
| **FR-025** | Structured association decision log | Needs Ext | `CandidateDiagnostic` -> `association_decisions.parquet` | Log all candidate evaluations, cue values, gates, and reason codes. |
| **FR-026** | Synthetic row separation | Reusable | `stage_7_backfill.py`, `stage_9_emit.py` | Ensure `is_synthetic` rows are excluded from appearance galleries. |
| **FR-027** | Confusion matrix & metric evaluation | **Missing** | `src/exp_det_track/evaluation/reid_metrics.py` | **Implement TP/TN/FP/FN, PR-AUC, ROC-AUC, ECE, Brier, HOTA/AssA.** |
| **FR-028** | Reproducible execution & determinism | Reusable | Deterministic seeding and manifest hashing | Enforce deterministic tie-breaking in linear assignment solvers. |

---

## 7. Implementation Plan & Exit Gate Criteria

### 7.1 Staged Implementation Phases
- **Phase 0 — Baseline & Data Freeze (Current):**
  - Verify frozen detector artifacts (`stage_1_detections.parquet`, `stage_2_nms_detections.parquet`).
  - Verify Swin6 checkpoint hash and Stage 2b embeddings (`stage_2b_embeddings.parquet`).
- **Phase 1 — Deep-EIoU Online Tracker Module:**
  - Implement `src/exp_det_track/tracker/deep_eiou.py` incorporating ExpansionIoU and appearance gating.
  - Implement parity comparison script evaluating Deep-EIoU vs. BoostTracker on identical NMS inputs.
- **Phase 2 — Multi-Exemplar Memory & Multi-Cue Model:**
  - Implement `src/exp_det_track/postprocess/identity_memory.py` ($K \le 5$ diverse exemplars, anti-poisoning).
  - Implement `src/exp_det_track/postprocess/multi_cue_fusion.py` and `match_calibrator.py`.
- **Phase 3 — Constrained Assignment & Global Reconciliation:**
  - Implement `src/exp_det_track/postprocess/identity_reconciliation.py` with dummy nodes, ambiguity margins, and cannot-link closure.
- **Phase 4 — Evaluation Suite & Pipeline Integration:**
  - Implement `src/exp_det_track/evaluation/reid_metrics.py` (confusion matrix, ECE, Brier, MOT metrics).
  - Implement `scripts/run_exp05_experiment.py` orchestrating end-to-end execution, overlay generation, and manifests.

### 7.2 Exit Gate Verification (Prompt 1 Sign-Off)
1. **Branch Verification:** Working strictly on `exp/05-deep-eiou-reliable-reid`, branched cleanly from commit `5064cbd`.
2. **Safety Verification:** No user changes were overwritten or discarded; `main` is untouched.
3. **Forensic Verification:** Confirmed that Deep-EIoU is absent from the repository and must be implemented from scratch, while Swin6 part embeddings, NMS contracts, and downstream pipelines are fully functional and ready for integration.
4. **Deliverable Delivered:** `docs/reid_implementation/CODEBASE_AUDIT.md` complete and saved.

Feature implementation is now cleared to proceed to the next prompt.


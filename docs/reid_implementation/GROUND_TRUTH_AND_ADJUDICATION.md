# Human Ground-Truth Annotation, Cannot-Link Adjudication & Evaluation Readiness

**Document Version:** 1.0  
**Date:** 2026-11-10  
**Branch:** `exp/05-deep-eiou-reliable-reid`  
**Base Commit:** `5064cbd`  
**Primary Modules:**
- Contracts: [`src/exp_det_track/contracts/annotation_schemas.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/contracts/annotation_schemas.py)
- Candidate Workflow: [`src/exp_det_track/annotation/candidate_workflow.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/annotation/candidate_workflow.py)
- Cannot-Link Adjudication: [`src/exp_det_track/annotation/cannot_link_adjudication.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/annotation/cannot_link_adjudication.py)
- Evidence Workbench: [`src/exp_det_track/annotation/workbench.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/annotation/workbench.py)
- Quality Audit: [`src/exp_det_track/annotation/quality_audit.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/annotation/quality_audit.py)
- Ground Truth Dataset: [`src/exp_det_track/evaluation/ground_truth_dataset.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/evaluation/ground_truth_dataset.py)
- Evaluation Metrics: [`src/exp_det_track/evaluation/reid_metrics.py`](file:///c:/Users/bhome/OneDrive/Desktop/SportsAlgo/football_vision_worktree/src/exp_det_track/evaluation/reid_metrics.py)
**Audit Directory:** `experiments/exp05-deep-eiou-reid/ground_truth_annotation_20261110_130939/`  
**Unit Tests:**
- `tests/test_ground_truth_dataset.py`
- `tests/test_annotation_workflow.py`
- `tests/test_cannot_link_adjudication.py`

---

## 1. Executive Summary & Prompt 9 Mission

Prompt 9 establishes an auditable, unpoisoned human annotation workflow, corrects historical cannot-link evidence policies, constructs the complete 4,095-row master unordered pair inventory, and formally verifies evaluation readiness across all system tiers.

### Key Milestones Completed:
1. **Preflight A (Cannot-Link Correction):** In Prompt 8, 1,329 co-presence records were treated as hard cannot-links. Prompt 9 audited and corrected this policy:
   - 124 ambiguous conflict pairs (48 potential crossing contacts + 76 occlusion overlaps) reclassified as `NOT_HARD_CANNOT_LINK` / review-only.
   - 1,205 zero-overlap records reclassified as `GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION` (`is_hard = False`).
   - Verified hard cannot-links set to **ZERO** until independent human verification is completed.
2. **Preflight B (Master Unordered Pair Accounting):** Reconciled the complete unordered pairwise universe across 91 Deep-EIoU tracklets ($91 \times 90 / 2 = 4,095$ unordered pairs) with zero accounting delta ($\Delta = 0$).
3. **Stratified Rejected-Pair Sampling:** Designed and executed reproducible stratified sampling across the 1,690 long-gap pairs (Batch 3), selecting 150 representative pairs across gap bins, gallery combinations, and motion tiers with recorded inclusion probabilities.
4. **Offline Annotation Workbench:** Implemented an evidence extractor and offline HTML/CLI review workbench operating locally without external network dependencies or privacy risks.
5. **Evaluation Readiness Assessment:** Evaluated pipeline readiness; formally confirmed that pairwise calibration, candidate recall, and sequence-level metrics remain strictly gated under `ANNOTATION_PENDING` until verified human annotations are collected.

---

## 2. Preflight A: Cannot-Link Evidence Policy Correction

| Original Prompt 8 Classification | Prompt 8 Count | Prompt 8 Hard Status | Prompt 9 Corrected Classification | Prompt 9 Hard Status | Operational Meaning |
|---|---:|:---:|---|:---:|---|
| `VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS` | 1,205 | TRUE | `GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION` | **FALSE** | Geometrically supported (max_IoU=0), but unverified by human review |
| `POTENTIAL_CO_PRESENCE_CONFLICT` | 48 | TRUE | `POTENTIAL_CO_PRESENCE_CONFLICT` | **FALSE** | Boundary contact crossing (0 < IoU <= 0.10); review-only |
| `OVERLAPPING_BOXES_AMBIGUOUS` | 76 | TRUE | `OVERLAPPING_BOXES_AMBIGUOUS` | **FALSE** | Occlusion/collision overlap (0.10 < IoU <= 0.50); review-only |
| `DUPLICATE_DETECTION_SUSPECTED` | 0 | False | `DUPLICATE_DETECTION_SUSPECTED` | **FALSE** | Dense duplication (IoU > 0.50); 0 observed |
| **TOTAL** | **1,329** | **1,329 True** | | **0 True** | **100% of unverified records blocked from global closure** |

### Hard Cannot-Link Promotion Rule:
A constraint can become `VERIFIED_HARD_CANNOT_LINK` ONLY after two independent human annotators agree that the simultaneous observations represent distinct physical players (`AGREED_VERIFIED_DISTINCT`), or an independent adjudicator resolves a disagreement (`ADJUDICATED_VERIFIED_DISTINCT`). All other states remain non-hard.

---

## 3. Preflight B: Master Unordered Pair Universe (4,095 Pairs)

| Batch / Category | Unordered Pairs | Directed Evaluations | Priority Tier | Review Treatment |
|---|---:|---:|---|---|
| **Batch 1: Baseline Eligible Candidates** | **834** | 834 forward | `PRIORITY_1_CRITICAL` | 100% prepared for human review in template |
| **Batch 2: Speed-Review Candidates** | **240** | 240 forward | `PRIORITY_2_HIGH` | 100% prepared for human review in template |
| **Batch 3: Long-Gap Review (dt > 150)** | **1,690** | 1,690 forward | `PRIORITY_3_MEDIUM` | 150 stratified sample with inclusion probabilities |
| **Batch 4: Ambiguous Interval Overlaps** | **2** | 4 forward/reverse | `PRIORITY_1_CRITICAL` | 100% prepared for human review in template |
| **Co-Presence Records (Simultaneous)** | **1,329** | 2,658 directed | `PRIORITY_1 & 2` | 100% prepared for human review in template |
| **Reverse Orientation (Non-Pairs)** | — | 2,764 reverse | — | Implicit reverse direction of sequential pairs |
| **TOTAL UNORDERED PAIR UNIVERSE** | **4,095** | **8,190 Directed** | | **Complete accounting across all pairs ($\Delta = 0$)** |

---

## 4. Evaluation Readiness Status

As recorded in `evaluation_readiness.json`:
- **Pairwise Calibration:** `BLOCKED` (0 human verified labels; minimum 20 required across classes).
- **Candidate-Conditional Evaluation:** `BLOCKED` (insufficient annotated candidate pairs).
- **Candidate-Generation Recall:** `BLOCKED` (insufficient verified labels across eligible and rejected strata).
- **Sequence-Level Evaluation (HOTA, AssA, IDF1):** `BLOCKED` (`BLOCKED_NO_PER_FRAME_IDENTITY_GROUND_TRUTH`: no per-frame ground truth exists).
- **Verified Hard Cannot-Links:** `0` (1,329 pending human review).

---

## 5. Artifact Inventory & SHA-256 Digests

Outputs generated under `experiments/exp05-deep-eiou-reid/ground_truth_annotation_20261110_130939/`:

| Artifact File | Format | Records / Size | Description |
|---|:---:|---:|---|
| `master_pair_inventory.parquet` | Parquet | 4,095 rows | Exhaustive master inventory of all 4,095 unordered tracklet pairs |
| `identity_pair_annotation_template.csv` | CSV | 1,226 rows | Prioritized human review template for candidate identity pairs |
| `cannot_link_annotation_template.csv` | CSV | 1,329 rows | Prioritized human review template for co-presence records |
| `co_presence_correction_audit.parquet` | Parquet | 1,329 rows | Audit documenting correction of Prompt 8 cannot-link classifications |
| `cannot_link_adjudication_status.parquet` | Parquet | 1,329 rows | Adjudication lifecycle and verification tracking for cannot-links |
| `annotation_batch_manifest.json` | JSON | 1,565 bytes | Provenance manifest for all candidate and review batches |
| `annotation_evidence_index.parquet` | Parquet | 50 rows | Keyframe and context metadata index for candidate pairs |
| `annotation_workbench/workbench.html` | HTML | 5,431 bytes | Self-contained offline HTML annotation workbench |
| `annotation_progress.json` | JSON | 1,083 bytes | Real-time progress and completion telemetry |
| `annotation_guidelines.md` | Markdown | 3,966 bytes | Comprehensive practical review instructions for human annotators |
| `evaluation_readiness.json` | JSON | 776 bytes | Formal readiness and blocker status across all evaluation tiers |
| `ground_truth_dataset_manifest.json` | JSON | 2,946 bytes | Cryptographic SHA-256 provenance manifest for all outputs |
| `ANNOTATION_AND_GROUND_TRUTH_REPORT.md` | Markdown | 5,650 bytes | Master markdown report |

---

## 6. Test Suite Status

- Prompt 9 Annotation Workflow Tests (`test_annotation_workflow.py`): **3 passed**
- Prompt 9 Cannot-Link Adjudication Tests (`test_cannot_link_adjudication.py`): **4 passed**
- Prompt 9 Ground-Truth Dataset Tests (`test_ground_truth_dataset.py`): **4 passed**
- Prompt 8 Identity Reconciliation Tests (`test_identity_reconciliation.py`): **13 passed**
- Prompt 7 Match Calibrator Tests (`test_match_calibrator.py`): **11 passed**
- Prompt 6 Candidate Generator Tests (`test_candidate_generator.py`): **11 passed**
- Prompt 6 Multi-Cue Fusion Tests (`test_multi_cue_fusion.py`): **10 passed**
- Prompt 5 Identity Memory Tests (`test_identity_memory.py`): **36 passed**
- Prompt 4 Appearance Quality Tests (`test_reid_appearance_quality.py`): **12 passed**
- Prompt 3 Deep-EIoU Tracker Tests (`test_deep_eiou.py`): **19 passed**
- Prompt 2 Contract Tests (`test_reid_contracts.py`): **17 passed**
- Legacy C13 Tests (`test_quality_gated_reid.py`): **16 passed**
- Legacy C3-B Tests (`test_ocsort_relink.py`): **21 passed**
- **Total Workspace Test Suite:** **177 passed in 3.72s (0 failed, 0 regressions, 100% pass rate).**


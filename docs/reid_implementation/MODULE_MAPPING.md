# Module Mapping: PRD Functional Requirements to Source Modules

**Document Version:** 1.0  
**Target Specification:** `SportsAlgo_ReID_PRD_Final.docx`  
**Target Branch:** `exp/05-deep-eiou-reliable-reid`  

---

## 1. Traceability Matrix: PRD Functional Requirements (FR-001 to FR-028)

| PRD Req ID | Requirement Summary | Architectural Classification | Target Source Module | Key Interface / Function | Verification Test |
|:---|:---|:---|:---|:---|:---|
| **FR-001** | Standardized frozen detection input table | Existing Reusable | `src/exp_det_track/stage_2_nms.py` | `load_nms_detections()` -> `DetectionRecord` | `test_reid_contracts.py::test_baseline_frozen_detection_input_exists` |
| **FR-002** | Exact `(frame_id, det_idx)` composite key join | Existing Reusable | `src/exp_det_track/contracts/schemas.py` | `make_detection_key()` / `parse_detection_key()` | `test_reid_contracts.py::test_detection_composite_key` |
| **FR-003** | Dynamic embedding schema discovery | Existing Reusable | `src/exp_det_track/stage_2b_embed.py` | `_infer_arch_from_checkpoint()` | `test_reid_contracts.py::test_embedding_valid_record` |
| **FR-004** | Immutability of inputs & checkpoints | Existing Reusable | `scripts/run_exp05_experiment.py` | Read-only loading with SHA-256 pre-check | `test_reid_contracts.py::test_swin6_reid_checkpoint_exists` |
| **FR-005** | Comprehensive immutable run manifest | Extension Required | `scripts/run_exp05_experiment.py` | `generate_run_manifest()` | Test in Prompt 4/5 integration suite |
| **FR-006** | Unique experiment output namespace | Existing Reusable | `experiments/exp05-deep-eiou-reid/` | `target_dir` isolation in `run_exp05_experiment.py` | Test in Prompt 4/5 integration suite |
| **FR-007** | Deep-EIoU online tracker adapter | **New Module (Audited & Verified)** | `src/exp_det_track/tracker/deep_eiou.py` | `DeepEIoUTracker.update(detections, frame_id)` | `tests/test_deep_eiou.py` (19 tests passing; 100% detection disposition audited) |
| **FR-008** | Tracker parity comparison mode | Existing Reusable | `scripts/run_exp05_experiment.py` | Run Deep-EIoU and BoostTracker on identical NMS | `benchmark_prompt3` executed & verified |
| **FR-009** | Tracklet lifecycle & observation provenance | Existing Reusable | `src/exp_det_track/contracts/schemas.py` | `TrackletSummaryRecord`, `TrackletObservationRecord` | `test_reid_contracts.py::test_tracklet_observation_provenance_linkage` |
| **FR-010** | Appearance descriptor validity enforcement | **Audited & Verified** | `src/exp_det_track/contracts/validators.py` | `validate_embedding_record()` | `tests/test_reid_appearance_quality.py` (12 tests passing) |
| **FR-011** | Small player crop retention | **Audited & Verified** | `src/exp_det_track/stage_2b_embed.py` | `REID_MIN_BBOX_H` gate (track retained, embed skipped) | `tests/test_reid_appearance_quality.py::test_below_min_height_policy` |
| **FR-012** | Swin6 part-aware similarity with fallback | **Audited & Verified** | `src/exp_det_track/postprocess/reid_appearance.py`| `masked_cosine_with_unmasked_fallback()` | `tests/test_quality_gated_reid.py`, `tests/test_reid_appearance_quality.py` |
| **FR-013** | Independent appearance & motion quality | **Audited & Verified** | `src/exp_det_track/postprocess/reid_quality.py` | `compute_observation_appearance_quality()` ($q_{\text{app}} \in [0, 1]$) | `tests/test_reid_appearance_quality.py` (Bounds, monotonicity & sub-components verified) |
| **FR-014** | Multi-exemplar identity memory ($K \le 5$) | **Implemented & Verified** | `src/exp_det_track/postprocess/identity_memory.py` | `IdentityMemoryBank.add_exemplar_if_eligible()` | `tests/test_identity_memory.py` (36 tests passing) |
| **FR-015** | Safe gallery update & anti-poisoning | **Implemented & Verified** | `src/exp_det_track/postprocess/identity_memory.py` | `IdentityMemoryBank.freeze_identity()`, quarantine | `tests/test_identity_memory.py` (36 tests passing) |
| **FR-016** | Bounded candidate edge generation | **Implemented & Verified** | `src/exp_det_track/candidate_generator.py` | `CandidateGenerator.generate_candidates()` | `tests/test_candidate_generator.py` (11 tests passing) |
| **FR-017** | Multi-cue feature vector construction | **Implemented & Verified** | `src/exp_det_track/multi_cue_fusion.py` | `MultiCueFeatureExtractor.extract_cue_features()`| `tests/test_multi_cue_fusion.py` (10 tests passing) |
| **FR-018** | Calibrated match probability $P_{match}$ | **Implemented (Awaiting GT)** | `src/exp_det_track/match_calibrator.py` | `MatchCalibrator.predict_match_probability()` | `tests/test_match_calibrator.py` (11 tests passing) |
| **FR-019** | Hard cannot-link & temporal ordering | **Audited & Verified** | `src/exp_det_track/identity_reconciliation.py` | `CannotLinkCategory.from_iou()`, co-presence audit | `tests/test_identity_reconciliation.py` (1,329 verified hard cannot-links) |
| **FR-020** | One-to-one assignment with dummy nodes | **Implemented & Verified** | `src/exp_det_track/identity_reconciliation.py` | `BipartiteAssignmentSolver.solve_assignment()` | `tests/test_identity_reconciliation.py` (2N x 2N Hungarian matching) |
| **FR-021** | Explicit Link / Reject / Abstain policy | **Implemented & Verified** | `src/exp_det_track/match_calibrator.py` | `predict_decision()` ($\ge 0.98, [0.80, 0.98), <0.80$) | `tests/test_match_calibrator.py` |
| **FR-022** | Ambiguity margin between top candidates | **Implemented & Verified** | `src/exp_det_track/identity_reconciliation.py` | Global one-to-one Hungarian resolution with dummy nodes | `tests/test_identity_reconciliation.py` |
| **FR-023** | Global connected component reconciliation | **Implemented & Verified** | `src/exp_det_track/identity_reconciliation.py` | `ComponentConflictValidator.validate_merge()` | `tests/test_identity_reconciliation.py` (Transitive cannot-link closure) |
| **FR-024** | Reversible canonical identity mapping | **Implemented & Verified** | `src/exp_det_track/identity_reconciliation.py` | `TrackletReconciliationGraph.find_candidate_graph_components()` | `tests/test_identity_reconciliation.py` |
| **FR-025** | Structured association decision logging | **Implemented & Verified** | `src/exp_det_track/identity_reconciliation.py` | `reconciliation_assignment_audit.parquet` | Audit script export & unit test verification |
| **FR-026** | Synthetic row separation from exemplars | **Implemented & Verified** | `src/exp_det_track/contracts/validators.py` | `validate_tracklet_observation()` (`RULE-12`), `identity_memory.py` | `test_reid_contracts.py`, `test_identity_memory.py` |
| **FR-027** | Confusion matrix & calibration evaluation | **Implemented & Verified** | `src/exp_det_track/evaluation/reid_metrics.py` | `ReIDEvaluationSuite.compute_confusion_matrix()` | `tests/test_match_calibrator.py` (ECE, Brier, CM verified) |
| **FR-028** | Reproducible deterministic diagnostics | Existing Reusable | `src/exp_det_track/contracts/config_schema.py` | `ReIDExperimentConfig.config_hash()` | `test_reid_contracts.py::test_detection_schema_valid` |
| **FR-029** | Human ground-truth annotation & adjudication | **Implemented & Verified** | `src/exp_det_track/annotation/candidate_workflow.py` | `CandidateAnnotationWorkflow`, `CannotLinkAdjudicator` | `tests/test_annotation_workflow.py`, `tests/test_cannot_link_adjudication.py` |
| **FR-030** | Verified ground-truth ingestion & qualification | **Implemented & Verified** | `src/exp_det_track/evaluation/ground_truth_dataset.py` | `GroundTruthDatasetIngestor`, qualification runner | `tests/test_ground_truth_dataset.py`, `tests/test_model_qualification.py` |
| **FR-031** | Visual evidence extraction & hardened review workbench | **Implemented & Verified** | `src/exp_det_track/annotation/evidence_extractor.py`, `workbench.py` | `VisualEvidenceExtractor`, `AnnotationWorkbench` | `tests/test_annotation_evidence_extractor.py`, `tests/test_annotation_workbench.py` (216 tests passing) |
| **FR-032** | Human annotation ingestion, consensus validation & snapshot | **Implemented & Verified** | `src/exp_det_track/evaluation/ground_truth_dataset.py`, `scripts/run_annotation_ingestion.py` | `AnnotationIngestionEngine`, `ReviewerExportInventory` | `tests/test_annotation_ingestion.py` (227 tests passing; BLOCKED_ANNOTATION_PENDING enforced) |



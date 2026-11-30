# tests/test_annotation_ingestion.py
"""
Unit and integration tests for Human Annotation Ingestion, Consensus Validation,
and Verified Ground-Truth Snapshot (Prompt 12).
"""
import json
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.exp_det_track.evaluation.ground_truth_dataset import (
    ReviewerExportInventory,
    AnnotationIngestionEngine,
    GroundTruthDatasetBuilder,
    compute_cohens_kappa,
    ConsensusRecord,
)


def test_export_inventory_classification(tmp_path):
    """Test classification of blank templates, drafts, and completed submissions."""
    # Blank template
    blank_csv = tmp_path / "blank.csv"
    blank_csv.write_text("pair_id,annotator_id,identity_label\npair_1,,\npair_2,,\n", encoding="utf-8")
    info_blank = ReviewerExportInventory.scan_export_file(blank_csv)
    assert info_blank["export_type"] == "BLANK_TEMPLATE"
    assert info_blank["record_count"] == 2
    assert info_blank["non_empty_label_count"] == 0

    # Incomplete draft
    draft_csv = tmp_path / "draft.csv"
    draft_csv.write_text("pair_id,annotator_id,identity_label\npair_1,revA,SAME_IDENTITY\npair_2,,\n", encoding="utf-8")
    info_draft = ReviewerExportInventory.scan_export_file(draft_csv)
    assert info_draft["export_type"] == "INCOMPLETE_DRAFT"
    assert info_draft["non_empty_label_count"] == 1

    # Completed submission
    sub_csv = tmp_path / "submitted.csv"
    sub_csv.write_text("pair_id,annotator_id,identity_label\npair_1,revA,SAME_IDENTITY\npair_2,revA,DIFFERENT_IDENTITY\n", encoding="utf-8")
    info_sub = ReviewerExportInventory.scan_export_file(sub_csv)
    assert info_sub["export_type"] == "SUBMITTED_EXPORT"
    assert info_sub["non_empty_label_count"] == 2


def test_identity_record_validation():
    """Verify validation rules: valid master pair ID, valid labels, valid confidence."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    df_inv = pd.DataFrame([
        {"pair_id": "pair_0001_0044", "tracklet_key_a": "t1", "tracklet_key_b": "t44"},
        {"pair_id": "pair_0001_0046", "tracklet_key_a": "t1", "tracklet_key_b": "t46"},
    ])

    # 1 valid, 1 invalid pair_id, 1 invalid label
    df_records = pd.DataFrame([
        {"pair_id": "pair_0001_0044", "annotator_id": "revA", "identity_label": "SAME_IDENTITY", "confidence_level": "HIGH"},
        {"pair_id": "pair_FAKE_9999", "annotator_id": "revA", "identity_label": "SAME_IDENTITY", "confidence_level": "HIGH"},
        {"pair_id": "pair_0001_0046", "annotator_id": "revA", "identity_label": "INVALID_LABEL_FOO", "confidence_level": "HIGH"},
    ])

    valid_df, audit_df = engine.validate_identity_records(df_records, df_inv, "test_source")
    assert len(valid_df) == 1
    assert valid_df.iloc[0]["pair_id"] == "pair_0001_0044"
    assert len(audit_df) == 3
    assert bool(audit_df.iloc[0]["is_valid"]) is True
    assert bool(audit_df.iloc[1]["is_valid"]) is False
    assert "PAIR_ID_NOT_IN_MASTER_INVENTORY" in audit_df.iloc[1]["error"]
    assert bool(audit_df.iloc[2]["is_valid"]) is False
    assert "INVALID_LABEL" in audit_df.iloc[2]["error"]


def test_cannot_link_record_validation():
    """Verify validation rules for simultaneous co-presence records."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    df_co = pd.DataFrame([
        {"conflict_id": "COPRESENCE_0001_AND_0004"},
    ])

    df_records = pd.DataFrame([
        {"conflict_id": "COPRESENCE_0001_AND_0004", "annotator_id": "revA", "co_presence_label": "DISTINCT_SIMULTANEOUS_PLAYERS"},
        {"conflict_id": "COPRESENCE_0001_AND_0004", "annotator_id": "revA", "co_presence_label": "INVALID_COPRES_LBL"},
        {"conflict_id": "COPRESENCE_UNKNOWN_9999", "annotator_id": "revA", "co_presence_label": "DISTINCT_SIMULTANEOUS_PLAYERS"},
    ])

    valid_df, audit_df = engine.validate_cannot_link_records(df_records, df_co, "test_source")
    assert len(valid_df) == 1
    assert valid_df.iloc[0]["conflict_id"] == "COPRESENCE_0001_AND_0004"
    assert len(audit_df) == 3
    assert bool(audit_df.iloc[0]["is_valid"]) is True
    assert bool(audit_df.iloc[1]["is_valid"]) is False
    assert bool(audit_df.iloc[2]["is_valid"]) is False


def test_identity_consensus_rules():
    """Verify consensus rules: unanimous same, unanimous diff, unanimous unk, disagreement, single review."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    pair_ids = ["p_same", "p_diff", "p_unk", "p_disag", "p_single", "p_unrev"]

    df_rev_a = pd.DataFrame([
        {"pair_id": "p_same", "annotator_id": "revA", "identity_label": "SAME_IDENTITY"},
        {"pair_id": "p_diff", "annotator_id": "revA", "identity_label": "DIFFERENT_IDENTITY"},
        {"pair_id": "p_unk", "annotator_id": "revA", "identity_label": "UNKNOWN"},
        {"pair_id": "p_disag", "annotator_id": "revA", "identity_label": "SAME_IDENTITY"},
        {"pair_id": "p_single", "annotator_id": "revA", "identity_label": "SAME_IDENTITY"},
    ])

    df_rev_b = pd.DataFrame([
        {"pair_id": "p_same", "annotator_id": "revB", "identity_label": "SAME_IDENTITY"},
        {"pair_id": "p_diff", "annotator_id": "revB", "identity_label": "DIFFERENT_IDENTITY"},
        {"pair_id": "p_unk", "annotator_id": "revB", "identity_label": "UNKNOWN"},
        {"pair_id": "p_disag", "annotator_id": "revB", "identity_label": "DIFFERENT_IDENTITY"},
    ])

    df_cons, df_dis = engine.reconcile_identity_pair_consensus(pair_ids, df_rev_a, df_rev_b)

    by_pid = {r["pair_id"]: r for _, r in df_cons.iterrows()}

    # Same agreed
    assert by_pid["p_same"]["consensus_status"] == "AGREED_SAME_IDENTITY"
    assert by_pid["p_same"]["is_verified_consensus"] is True

    # Diff agreed
    assert by_pid["p_diff"]["consensus_status"] == "AGREED_DIFFERENT_IDENTITY"
    assert by_pid["p_diff"]["is_verified_consensus"] is True

    # Unknown agreed
    assert by_pid["p_unk"]["consensus_status"] == "AGREED_UNKNOWN"
    assert by_pid["p_unk"]["is_verified_consensus"] is False

    # Disagreement
    assert by_pid["p_disag"]["consensus_status"] == "DISAGREED"
    assert by_pid["p_disag"]["is_verified_consensus"] is False

    # Single review
    assert by_pid["p_single"]["consensus_status"] == "SINGLE_REVIEW"
    assert by_pid["p_single"]["is_verified_consensus"] is False

    # Unreviewed
    assert by_pid["p_unrev"]["consensus_status"] == "UNREVIEWED"
    assert by_pid["p_unrev"]["is_verified_consensus"] is False

    # Disagreement audit table
    assert len(df_dis) == 1
    assert df_dis.iloc[0]["pair_id"] == "p_disag"


def test_disagreement_and_adjudication():
    """Verify that human adjudication resolves conflicting reviews."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    pair_ids = ["p_conflict"]

    df_rev_a = pd.DataFrame([{"pair_id": "p_conflict", "annotator_id": "revA", "identity_label": "SAME_IDENTITY"}])
    df_rev_b = pd.DataFrame([{"pair_id": "p_conflict", "annotator_id": "revB", "identity_label": "DIFFERENT_IDENTITY"}])
    df_adj = pd.DataFrame([{"pair_id": "p_conflict", "annotator_id": "adjudicator_01", "identity_label": "SAME_IDENTITY", "notes": "Clear boot match in F45"}])

    df_cons, df_dis = engine.reconcile_identity_pair_consensus(pair_ids, df_rev_a, df_rev_b, df_adjudications=df_adj)

    rec = df_cons.iloc[0]
    assert rec["consensus_status"] == "ADJUDICATED"
    assert rec["consensus_label"] == "SAME_IDENTITY"
    assert bool(rec["is_verified_consensus"]) is True
    assert rec["adjudicator_id"] == "adjudicator_01"


def test_cannot_link_strict_promotion_rule():
    """Verify that ONLY agreed/adjudicated DISTINCT_SIMULTANEOUS_PLAYERS become hard cannot-links."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    conflict_ids = ["c_distinct", "c_duplicate", "c_collision", "c_single"]

    df_rev_a = pd.DataFrame([
        {"conflict_id": "c_distinct", "annotator_id": "revA", "co_presence_label": "DISTINCT_SIMULTANEOUS_PLAYERS"},
        {"conflict_id": "c_duplicate", "annotator_id": "revA", "co_presence_label": "POSSIBLE_DUPLICATE_DETECTION"},
        {"conflict_id": "c_collision", "annotator_id": "revA", "co_presence_label": "OVERLAPPING_PLAYER_BOXES"},
        {"conflict_id": "c_single", "annotator_id": "revA", "co_presence_label": "DISTINCT_SIMULTANEOUS_PLAYERS"},
    ])

    df_rev_b = pd.DataFrame([
        {"conflict_id": "c_distinct", "annotator_id": "revB", "co_presence_label": "DISTINCT_SIMULTANEOUS_PLAYERS"},
        {"conflict_id": "c_duplicate", "annotator_id": "revB", "co_presence_label": "POSSIBLE_DUPLICATE_DETECTION"},
        {"conflict_id": "c_collision", "annotator_id": "revB", "co_presence_label": "OVERLAPPING_PLAYER_BOXES"},
    ])

    df_ver, df_unres = engine.reconcile_cannot_link_consensus(conflict_ids, df_rev_a, df_rev_b)

    # Only c_distinct promoted
    assert len(df_ver) == 1
    assert df_ver.iloc[0]["conflict_id"] == "c_distinct"
    assert bool(df_ver.iloc[0]["is_verified_hard_cannot_link"]) is True

    # Duplicate, collision, and single-review remain unresolved
    unres_ids = set(df_unres["conflict_id"])
    assert "c_duplicate" in unres_ids
    assert "c_collision" in unres_ids
    assert "c_single" in unres_ids


def test_inter_annotator_agreement_metrics():
    """Verify Cohen's kappa and confusion matrix calculations."""
    labels_a = ["SAME_IDENTITY", "SAME_IDENTITY", "DIFFERENT_IDENTITY", "UNKNOWN"]
    labels_b = ["SAME_IDENTITY", "DIFFERENT_IDENTITY", "DIFFERENT_IDENTITY", "UNKNOWN"]

    kappa = compute_cohens_kappa(labels_a, labels_b)
    assert kappa is not None
    # 3 out of 4 agree -> kappa should be positive and < 1.0
    assert 0.0 < kappa < 1.0

    # Perfect agreement
    kappa_perf = compute_cohens_kappa(labels_a, labels_a)
    assert kappa_perf == 1.0

    # Empty inputs
    assert compute_cohens_kappa([], []) is None


def test_real_snapshot_directory_integrity():
    """Verify that the generated snapshot directory exists and has all 12 deliverables."""
    exp_dir = Path("experiments/exp05-deep-eiou-reid")
    ingest_dirs = sorted(exp_dir.glob("annotation_ingestion_*"))
    if not ingest_dirs:
        pytest.skip("No annotation_ingestion_* directory found")

    snap_dir = ingest_dirs[-1]

    expected_files = [
        "reviewer_export_inventory.json",
        "annotation_validation_audit.parquet",
        "annotation_consensus.parquet",
        "annotation_disagreement_audit.parquet",
        "verified_identity_pairs.parquet",
        "unresolved_identity_pairs.parquet",
        "verified_cannot_link_constraints.parquet",
        "unresolved_cannot_link_records.parquet",
        "annotation_agreement_report.json",
        "ground_truth_snapshot_manifest.json",
        "dataset_sufficiency_report.json",
        "ANNOTATION_INGESTION_REPORT.md",
    ]
    for ef in expected_files:
        assert (snap_dir / ef).exists(), f"Missing required deliverable: {ef}"

    with open(snap_dir / "ground_truth_snapshot_manifest.json", "r", encoding="utf-8") as f:
        mf = json.load(f)

    assert mf["operational_status"] == "BLOCKED_ANNOTATION_PENDING"
    assert mf["training_permitted"] is False
    assert mf["shadow_mode_reconciliation"] is True
    assert mf["verified_positive_pairs_count"] == 0
    assert mf["verified_negative_pairs_count"] == 0


def test_candidate_recall_readiness_blocking():
    """Verify that candidate-generation recall remains blocked when only baseline candidates are labeled."""
    builder = GroundTruthDatasetBuilder()
    readiness = builder.assess_readiness(df_annotations=pd.DataFrame(), df_cannot_links=pd.DataFrame())

    assert readiness.candidate_generation_recall_ready is False
    assert readiness.pairwise_calibration_ready is False
    assert readiness.sequence_level_evaluation_ready is False
    assert any("Candidate-generation recall blocked" in b for b in readiness.exact_remaining_blockers)


def test_model_training_and_calibration_prohibition():
    """Verify that match model fitting and probability calibration are strictly prohibited."""
    from src.exp_det_track.match_calibrator import MatchCalibrator, MatchCalibratorConfig

    calibrator = MatchCalibrator(MatchCalibratorConfig())
    assert calibrator.is_fitted is False

    # Predict probability on unfitted calibrator returns NaN / NOT_CALIBRATED
    dummy_pair = {
        "swin6_masked_cosine_sim": 0.85,
        "spatial_displacement_px": 50.0,
        "temporal_gap_frames": 10,
        "quality_product": 0.75,
    }
    logit, raw_p, cal_p = calibrator.predict_match_probability(dummy_pair)
    assert np.isnan(cal_p)
    decision, reason = calibrator.predict_decision(dummy_pair)
    assert decision.value == "NOT_CALIBRATED" or decision.name == "NOT_CALIBRATED"


def test_duplicate_submission_detection():
    """Verify that duplicate submissions for the same pair and annotator are handled safely."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    df_inv = pd.DataFrame([{"pair_id": "p1"}])
    df_records = pd.DataFrame([
        {"pair_id": "p1", "annotator_id": "revA", "identity_label": "SAME_IDENTITY", "annotation_timestamp": "2026-11-10T10:00:00Z"},
        {"pair_id": "p1", "annotator_id": "revA", "identity_label": "DIFFERENT_IDENTITY", "annotation_timestamp": "2026-11-10T11:00:00Z"},
    ])
    valid_df, audit_df = engine.validate_identity_records(df_records, df_inv, "dup_source")
    # Both rows pass individual field checks
    assert len(valid_df) == 2
    # In consensus determination, de-duplication keeps the latest version per annotator
    cons, dis = engine.reconcile_identity_pair_consensus(["p1"], valid_df, None)
    assert len(cons) == 1
    assert cons.iloc[0]["consensus_status"] == "SINGLE_REVIEW"


def test_json_export_file_scanning(tmp_path):
    """Verify that JSON-formatted reviewer exports are parsed and scanned without NameError."""
    json_path = tmp_path / "reviewer_export.json"
    payload = {
        "annotations": {
            "p1": {"pair_id": "pair_0001_0044", "identity_label": "SAME_IDENTITY", "annotator_id": "reviewer_A"},
            "p2": {"pair_id": "pair_0001_0046", "identity_label": "DIFFERENT_IDENTITY", "annotator_id": "reviewer_A"},
        }
    }
    json_path.write_text(json.dumps(payload), encoding="utf-8")
    info = ReviewerExportInventory.scan_export_file(json_path)
    assert info["export_type"] == "SUBMITTED_EXPORT"
    assert info["target_category"] == "IDENTITY_PAIR"
    assert info["record_count"] == 2
    assert info["non_empty_label_count"] == 2
    assert "reviewer_A" in info["annotator_ids"]


def test_reconcile_cannot_link_with_mismatched_columns():
    """Verify that reconcile_cannot_link_consensus does not raise KeyError when given tables without conflict_id."""
    engine = AnnotationIngestionEngine(sequence_id="test_video")
    # Passing table with pair_id instead of conflict_id
    df_id = pd.DataFrame([{"pair_id": "pair_0001_0044", "identity_label": "SAME_IDENTITY"}])
    ver_df, unres_df = engine.reconcile_cannot_link_consensus(["COPRESENCE_0001_AND_0004"], df_id, None)
    assert len(ver_df) == 0
    assert len(unres_df) == 1
    assert unres_df.iloc[0]["review_status"] == "UNREVIEWED"


def test_run_annotation_ingestion_with_mock_submissions(tmp_path):
    """Verify end-to-end execution of run_annotation_ingestion with submitted exports."""
    from scripts.run_annotation_ingestion import run_annotation_ingestion

    f_a = tmp_path / "rev_a.csv"
    f_b = tmp_path / "rev_b.csv"
    pd.DataFrame([
        {"pair_id": "pair_0001_0044", "annotator_id": "reviewer_A", "identity_label": "SAME_IDENTITY", "confidence_level": "HIGH"}
    ]).to_csv(f_a, index=False)
    pd.DataFrame([
        {"pair_id": "pair_0001_0044", "annotator_id": "reviewer_B", "identity_label": "SAME_IDENTITY", "confidence_level": "HIGH"}
    ]).to_csv(f_b, index=False)

    out_dir = run_annotation_ingestion(
        base_experiments_dir=tmp_path,
        timestamp="test_mock_ingest",
        reviewer_a_export_path=f_a,
        reviewer_b_export_path=f_b,
    )

    manifest_path = out_dir / "ground_truth_snapshot_manifest.json"
    assert manifest_path.exists()
    with open(manifest_path, "r", encoding="utf-8") as f:
        mf = json.load(f)

    assert mf["operational_status"] == "CONSENSUS_INGESTED"
    assert mf["verified_positive_pairs_count"] == 1
    assert mf["verified_negative_pairs_count"] == 0
    assert mf["training_permitted"] is False
    assert mf["shadow_mode_reconciliation"] is True

    # Check verified identity pairs parquet
    df_ver = pd.read_parquet(out_dir / "verified_identity_pairs.parquet")
    assert len(df_ver) == 1
    assert df_ver.iloc[0]["pair_id"] == "pair_0001_0044"
    assert df_ver.iloc[0]["identity_label"] == "SAME_IDENTITY"
    assert df_ver.iloc[0]["binary_label"] == 1



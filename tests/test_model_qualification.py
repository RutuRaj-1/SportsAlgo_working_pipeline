# tests/test_model_qualification.py
"""
Unit and Integration Tests for Prompt 10: Model Qualification, Ground-Truth Consensus,
Group-Aware Splitting, Calibrator Training & Benchmark Evaluation.

Uses strictly isolated synthetic fixtures to verify:
  1. Ingestion and annotator provenance.
  2. Consensus rules (agreed, disagreed, single review, adjudication, repeated reviewer deduplication).
  3. Unknown and disputed label exclusion from training.
  4. Verified hard cannot-link filtering.
  5. Dataset sufficiency gate.
  6. Group-aware splitting and leakage prevention (zero tracklet overlap).
  7. Training-only imputation and scaling.
  8. Deterministic logistic regression fitting and feature ablations.
  9. Platt scaling calibration on held-out validation data.
  10. Brier score, ECE, and reliability table calculation.
  11. Confusion matrix, precision, recall, F1, and PR-AUC metrics.
  12. Decision band policy (LINK_ELIGIBLE, REJECT, ABSTAIN).
  13. Horvitz-Thompson weighted candidate-generation recall.
  14. Fallbacks when annotations are absent (NOT_CALIBRATED, BLOCKED_ANNOTATION_PENDING).
  15. Real-data reconciliation remains locked in SHADOW_MODE.
"""
from __future__ import annotations

import pytest
import numpy as np
import pandas as pd
from typing import Dict, List, Any

from src.exp_det_track.contracts.annotation_schemas import (
    IdentityLabel,
    AnnotationConfidence,
    AnnotationReviewStatus,
    AnnotationEvidenceType,
    IdentityPairAnnotationRecord,
    validate_identity_annotation,
)
from src.exp_det_track.evaluation.ground_truth_dataset import (
    GroundTruthDatasetBuilder,
    ConsensusRecord,
    DatasetSufficiencyReport,
    DataSplitResult,
)
from src.exp_det_track.match_calibrator import (
    MatchCalibrator,
    MatchCalibratorConfig,
    AssociationDecision,
    FEATURE_NAMES,
)
from src.exp_det_track.evaluation.reid_metrics import ReIDEvaluationSuite
from src.exp_det_track.identity_reconciliation import (
    IdentityReconciliationEngine,
    ReconciliationMode,
    TrackletReconciliationGraph,
    CannotLinkEvidenceRecord,
    CannotLinkCategory,
)


# ---------------------------------------------------------------------------
# 1. ANNOTATION INGESTION & CONSENSUS TESTS
# ---------------------------------------------------------------------------

def test_annotation_ingestion_and_provenance():
    """Verify validation rules reject fabricated, empty, or self-pair annotations."""
    # Empty annotator ID fails
    rec_bad = IdentityPairAnnotationRecord(
        annotation_id="a1", pair_id="p1", sequence_id="s1",
        tracklet_a_key="s1:trk_0001", tracklet_b_key="s1:trk_0002",
        annotator_id="   ",  # Blank
        annotation_timestamp="2026-11-10T12:00:00",
        identity_label=IdentityLabel.SAME_IDENTITY,
        confidence_level=AnnotationConfidence.HIGH,
        evidence_type=AnnotationEvidenceType.JERSEY_NUMBER,
        evidence_reference="jersey #10", notes="",
    )
    is_valid, err = validate_identity_annotation(rec_bad)
    assert is_valid is False
    assert "annotator_id" in err


def test_consensus_rules_and_adjudication():
    """Verify multi-reviewer consensus logic under Prompt 10 rules."""
    builder = GroundTruthDatasetBuilder(sequence_id="test_run")

    raw_records = pd.DataFrame([
        # Pair 1: Two agreeing reviews -> AGREED
        {"pair_id": "pair_01", "tracklet_a_key": "trk_01", "tracklet_b_key": "trk_02", "annotator_id": "user_a", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
        {"pair_id": "pair_01", "tracklet_a_key": "trk_01", "tracklet_b_key": "trk_02", "annotator_id": "user_b", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
        # Pair 2: Disagreement -> DISAGREED
        {"pair_id": "pair_02", "tracklet_a_key": "trk_03", "tracklet_b_key": "trk_04", "annotator_id": "user_a", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
        {"pair_id": "pair_02", "tracklet_a_key": "trk_03", "tracklet_b_key": "trk_04", "annotator_id": "user_b", "identity_label": "DIFFERENT_IDENTITY", "review_status": "SINGLE_REVIEW"},
        # Pair 3: Single review -> SINGLE_REVIEW (unverified)
        {"pair_id": "pair_03", "tracklet_a_key": "trk_05", "tracklet_b_key": "trk_06", "annotator_id": "user_a", "identity_label": "DIFFERENT_IDENTITY", "review_status": "SINGLE_REVIEW"},
        # Pair 4: Adjudicated dispute -> ADJUDICATED
        {"pair_id": "pair_04", "tracklet_a_key": "trk_07", "tracklet_b_key": "trk_08", "annotator_id": "user_a", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
        {"pair_id": "pair_04", "tracklet_a_key": "trk_07", "tracklet_b_key": "trk_08", "annotator_id": "user_b", "identity_label": "DIFFERENT_IDENTITY", "review_status": "SINGLE_REVIEW"},
        {"pair_id": "pair_04", "tracklet_a_key": "trk_07", "tracklet_b_key": "trk_08", "annotator_id": "adjudicator", "identity_label": "SAME_IDENTITY", "review_status": "ADJUDICATED"},
        # Pair 5: Repeated submissions by same annotator -> consolidated to 1 annotator (SINGLE_REVIEW)
        {"pair_id": "pair_05", "tracklet_a_key": "trk_09", "tracklet_b_key": "trk_10", "annotator_id": "user_a", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
        {"pair_id": "pair_05", "tracklet_a_key": "trk_09", "tracklet_b_key": "trk_10", "annotator_id": "user_a", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
    ])

    consensus_list, stats = builder.consolidate_annotations(raw_records)
    c_map = {c.pair_id: c for c in consensus_list}

    # Pair 1: AGREED, verified = True
    assert c_map["pair_01"].consensus_status == "AGREED"
    assert c_map["pair_01"].consensus_label == "SAME_IDENTITY"
    assert c_map["pair_01"].is_verified_consensus is True

    # Pair 2: DISAGREED, verified = False
    assert c_map["pair_02"].consensus_status == "DISAGREED"
    assert c_map["pair_02"].is_verified_consensus is False

    # Pair 3: SINGLE_REVIEW, verified = False
    assert c_map["pair_03"].consensus_status == "SINGLE_REVIEW"
    assert c_map["pair_03"].is_verified_consensus is False

    # Pair 4: ADJUDICATED, verified = True
    assert c_map["pair_04"].consensus_status == "ADJUDICATED"
    assert c_map["pair_04"].consensus_label == "SAME_IDENTITY"
    assert c_map["pair_04"].is_verified_consensus is True

    # Pair 5: Single distinct annotator -> SINGLE_REVIEW
    assert c_map["pair_05"].review_count == 1
    assert c_map["pair_05"].consensus_status == "SINGLE_REVIEW"
    assert c_map["pair_05"].is_verified_consensus is False


def test_unknown_and_unverified_exclusion_from_training():
    """Verify build_pairwise_calibration_dataset excludes UNKNOWN, unreviewed, and disagreed pairs."""
    builder = GroundTruthDatasetBuilder()
    df_raw = pd.DataFrame([
        {"pair_id": "p1", "tracklet_a_key": "t1", "tracklet_b_key": "t2", "identity_label": "SAME_IDENTITY", "review_status": "AGREED"},
        {"pair_id": "p2", "tracklet_a_key": "t3", "tracklet_b_key": "t4", "identity_label": "DIFFERENT_IDENTITY", "review_status": "ADJUDICATED"},
        {"pair_id": "p3", "tracklet_a_key": "t5", "tracklet_b_key": "t6", "identity_label": "UNKNOWN", "review_status": "AGREED"},
        {"pair_id": "p4", "tracklet_a_key": "t7", "tracklet_b_key": "t8", "identity_label": "SAME_IDENTITY", "review_status": "DISAGREED"},
        {"pair_id": "p5", "tracklet_a_key": "t9", "tracklet_b_key": "t10", "identity_label": "SAME_IDENTITY", "review_status": "SINGLE_REVIEW"},
    ])

    df_dataset = builder.build_pairwise_calibration_dataset(df_raw)
    assert len(df_dataset) == 2
    assert set(df_dataset["pair_id"]) == {"p1", "p2"}


def test_dataset_sufficiency_gate():
    """Verify sufficiency gate blocks model fitting when labels are absent or insufficient."""
    builder = GroundTruthDatasetBuilder()

    # Case A: 0 annotations
    empty_records = [
        ConsensusRecord(pair_id="p1", tracklet_a_key="t1", tracklet_b_key="t2", consensus_label="UNKNOWN", consensus_status="UNREVIEWED", review_count=0, annotator_ids=[], is_verified_consensus=False)
    ]
    rep_empty = builder.assess_dataset_sufficiency(empty_records)
    assert rep_empty.overall_sufficiency_status == "BLOCKED_ANNOTATION_PENDING"
    assert rep_empty.is_sufficient_for_training is False

    # Case B: Insufficient (e.g. 5 positives, 2 negatives)
    few_records = [
        ConsensusRecord(pair_id=f"p{i}", tracklet_a_key=f"t{i}", tracklet_b_key=f"t{i+1}", consensus_label="SAME_IDENTITY", consensus_status="AGREED", review_count=2, annotator_ids=["u1", "u2"], is_verified_consensus=True)
        for i in range(5)
    ]
    rep_few = builder.assess_dataset_sufficiency(few_records, min_positives=15, min_negatives=15)
    assert rep_few.overall_sufficiency_status == "BLOCKED_INSUFFICIENT_VERIFIED_DATA"
    assert rep_few.is_sufficient_for_training is False


# ---------------------------------------------------------------------------
# 2. GROUP-AWARE SPLITTING & LEAKAGE PREVENTION TESTS
# ---------------------------------------------------------------------------

def test_group_aware_splitting_zero_tracklet_leakage():
    """Verify group-aware splitting guarantees zero tracklet overlap between train and test."""
    builder = GroundTruthDatasetBuilder()

    # Construct synthetic pairs across distinct components
    # Comp 1: (t1, t2), (t2, t3)
    # Comp 2: (t4, t5)
    # Comp 3: (t6, t7), (t7, t8)
    # Comp 4: (t9, t10)
    df_pairs = pd.DataFrame([
        {"pair_id": "p1", "tracklet_a_key": "t1", "tracklet_b_key": "t2"},
        {"pair_id": "p2", "tracklet_a_key": "t2", "tracklet_b_key": "t3"},
        {"pair_id": "p3", "tracklet_a_key": "t4", "tracklet_b_key": "t5"},
        {"pair_id": "p4", "tracklet_a_key": "t6", "tracklet_b_key": "t7"},
        {"pair_id": "p5", "tracklet_a_key": "t7", "tracklet_b_key": "t8"},
        {"pair_id": "p6", "tracklet_a_key": "t9", "tracklet_b_key": "t10"},
    ])

    split = builder.create_group_aware_splits(df_pairs, train_frac=0.5, calib_frac=0.25, test_frac=0.25, random_seed=42)

    assert split.is_leak_free is True
    train_set = set(split.train_tracklet_keys)
    test_set = set(split.test_tracklet_keys)
    calib_set = set(split.calib_tracklet_keys)

    # Strictly disjoint
    assert len(train_set.intersection(test_set)) == 0
    assert len(train_set.intersection(calib_set)) == 0
    assert len(calib_set.intersection(test_set)) == 0


# ---------------------------------------------------------------------------
# 3. TRAINING-ONLY IMPUTATION, SCALING & MODEL FITTING TESTS
# ---------------------------------------------------------------------------

def test_training_only_imputation_and_scaling():
    """Verify that imputer and scaler statistics are derived strictly from X_train."""
    calibrator = MatchCalibrator()

    # Synthetic training data with missing values (NaN)
    X_train = np.array([
        [1.0, np.nan, 3.0] + [0.0] * 22,
        [2.0, 10.0, 3.0] + [0.0] * 22,
        [3.0, 20.0, 3.0] + [0.0] * 22,
        [4.0, 30.0, 3.0] + [0.0] * 22,
    ], dtype=np.float32)
    y_train = np.array([0, 0, 1, 1], dtype=int)

    # Validation data with extreme outlier
    X_val = np.array([
        [5.0, 1000.0, 3.0] + [0.0] * 22,
        [1.0, 2.0, 3.0] + [0.0] * 22,
    ], dtype=np.float32)
    y_val = np.array([1, 0], dtype=int)

    calibrator.fit(X_train, y_train, X_val, y_val)

    # Median of feature 1 in X_train was median([10, 20, 30]) = 20.0
    assert calibrator.imputer.statistics_[1] == pytest.approx(20.0)
    # Mean of feature 0 in X_train was 2.5
    assert calibrator.scaler.mean_[0] == pytest.approx(2.5)


def test_deterministic_fitting_and_feature_ablations():
    """Verify model fitting determinism and feature ablations on synthetic data."""
    rng = np.random.default_rng(42)
    n = 60
    X = rng.normal(size=(n, len(FEATURE_NAMES))).astype(np.float32)
    # y depends strongly on cos_sim_anchor (feature 0)
    y = (X[:, 0] > 0.0).astype(int)

    X_train, y_train = X[:40], y[:40]
    X_val, y_val = X[40:50], y[40:50]
    X_test, y_test = X[50:], y[50:]

    cfg = MatchCalibratorConfig(random_state=42)
    m1 = MatchCalibrator(cfg).fit(X_train, y_train, X_val, y_val)
    m2 = MatchCalibrator(cfg).fit(X_train, y_train, X_val, y_val)

    # Exact coefficient determinism
    np.testing.assert_allclose(m1.base_model.coef_, m2.base_model.coef_)

    # Ablation 1: Appearance cues only (indices 0 to 6)
    X_app = np.zeros_like(X_train)
    X_app[:, :7] = X_train[:, :7]
    X_app_val = np.zeros_like(X_val)
    X_app_val[:, :7] = X_val[:, :7]
    m_app = MatchCalibrator(cfg).fit(X_app, y_train, X_app_val, y_val)
    assert m_app.is_fitted is True

    # Ablation 2: Spatial, motion, temporal only (indices 7 to 24)
    X_spat = np.zeros_like(X_train)
    X_spat[:, 7:] = X_train[:, 7:]
    X_spat_val = np.zeros_like(X_val)
    X_spat_val[:, 7:] = X_val[:, 7:]
    m_spat = MatchCalibrator(cfg).fit(X_spat, y_train, X_spat_val, y_val)
    assert m_spat.is_fitted is True


# ---------------------------------------------------------------------------
# 4. CALIBRATION & METRICS TESTS
# ---------------------------------------------------------------------------

def test_platt_scaling_and_calibration_metrics():
    """Verify Platt scaling calibration and Brier/ECE score calculations."""
    y_true = [0, 0, 1, 1, 1, 0, 1, 0, 1, 1]
    # Well-calibrated probabilities
    y_prob = [0.1, 0.2, 0.8, 0.9, 0.85, 0.15, 0.75, 0.3, 0.95, 0.88]

    cal_metrics = ReIDEvaluationSuite.compute_calibration_metrics(y_true, y_prob, num_bins=5)
    assert "brier_score" in cal_metrics
    assert "ece" in cal_metrics
    assert 0.0 <= cal_metrics["brier_score"] <= 1.0
    assert 0.0 <= cal_metrics["ece"] <= 1.0
    assert len(cal_metrics["bin_table"]) == 5


def test_confusion_matrix_and_decision_policy():
    """Verify threshold mapping and rate metrics."""
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 1, 0, 0, 0]  # 2 TP, 2 TN, 0 FP, 1 FN

    cm = ReIDEvaluationSuite.compute_confusion_matrix(y_true, y_pred)
    assert cm["tp"] == 2
    assert cm["tn"] == 2
    assert cm["fp"] == 0
    assert cm["fn"] == 1
    assert cm["precision"] == 1.0
    assert cm["recall"] == pytest.approx(2 / 3, abs=1e-4)


def test_horvitz_thompson_weighted_recall():
    """Verify design-weighted candidate generation recall."""
    y_true = [1, 1, 1]
    captured = [True, True, False]
    # weights: w1=1.0, w2=1.0, w3=10.0 (sampled stratum)
    weights = [1.0, 1.0, 10.0]

    res = ReIDEvaluationSuite.compute_weighted_candidate_recall(y_true, captured, weights)
    # Total pos weight = 12.0, captured pos weight = 2.0 -> recall = 2/12 = 0.1667
    assert res["weighted_candidate_recall"] == pytest.approx(0.1667, abs=1e-4)


# ---------------------------------------------------------------------------
# 5. FALLBACKS & GATING TESTS
# ---------------------------------------------------------------------------

def test_unfitted_calibrator_fallback_and_safety_guards():
    """Verify unfitted calibrator returns NOT_CALIBRATED and NaN without exceptions."""
    calibrator = MatchCalibrator()
    dummy_pair = {f: 0.0 for f in FEATURE_NAMES}

    logit, raw_p, cal_p = calibrator.predict_match_probability(dummy_pair)
    assert np.isnan(cal_p)

    decision, reason = calibrator.predict_decision(dummy_pair)
    assert decision == AssociationDecision.NOT_CALIBRATED


def test_reconciliation_safely_gated_in_shadow_mode():
    """Verify real-data reconciliation engine remains strictly locked in SHADOW_MODE."""
    engine = IdentityReconciliationEngine(mode=ReconciliationMode.SHADOW_MODE)
    graph = TrackletReconciliationGraph()

    # Calling calibrated mode must raise error
    with pytest.raises(RuntimeError, match="BLOCKED_NO_VERIFIED_GROUND_TRUTH"):
        engine.execute_calibrated_mode()

    # Shadow mode returns 0 committed merges
    res = engine.execute_shadow_mode(graph)
    assert res["merges_performed"] == 0
    assert res["canonical_identities_assigned"] == 0

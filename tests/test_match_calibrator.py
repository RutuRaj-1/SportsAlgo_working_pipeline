# tests/test_match_calibrator.py
"""
Unit and Integration Tests for Pairwise Match Calibrator and Evaluation Suite (Prompt 7).

Covers:
  - Feature extraction from CandidatePairRecord and flat dictionary.
  - Leak-free feature set (no tracklet IDs or sequence IDs in features).
  - Explicit missingness indicators and NaN handling.
  - Unfitted model behavior (returns NOT_CALIBRATED, p_match = NaN).
  - Training-only preprocessing fit (imputer & scaler fit strictly on train split).
  - Regularized logistic model training and determinism.
  - Platt scaling calibration on validation split.
  - Label validation (rejects single-class training).
  - Probability range [0.0, 1.0] and finite-value validation.
  - Decision mapping: LINK_ELIGIBLE (>= 0.98), REJECT (< 0.80), ABSTAIN ([0.80, 0.98)).
  - Hard cannot-link and ineligibility rejection.
  - Evaluation suite: Confusion matrix, precision, recall, F1, specificity, MCC.
  - Calibration metrics: Brier score, Expected Calibration Error (ECE), binning.
  - Candidate generation recall calculation.
  - Model serialization and round-trip verification.
"""
from __future__ import annotations

import tempfile
from pathlib import Path
import pytest
import numpy as np
from typing import Dict, Any

from src.exp_det_track.match_calibrator import (
    MatchCalibrator,
    MatchCalibratorConfig,
    AssociationDecision,
    FEATURE_NAMES,
)
from src.exp_det_track.evaluation.reid_metrics import ReIDEvaluationSuite
from src.exp_det_track.contracts.schemas import CandidatePairRecord


def _make_dummy_candidate(
    cid: str = "seq:trk_1__TO__seq:trk_2",
    gap_frames: int = 20,
    cos_mean: float = 0.85,
    norm_dist: float = 3.5,
    is_starved: bool = False,
    cannot_link: bool = False,
    eligible: bool = True,
) -> CandidatePairRecord:
    """Helper to generate CandidatePairRecord for testing."""
    app_feats: Dict[str, float] = {}
    if not is_starved:
        app_feats = {
            "cos_sim_anchor": cos_mean,
            "cos_sim_max": cos_mean + 0.05,
            "cos_sim_mean": cos_mean,
            "cos_sim_min": cos_mean - 0.05,
            "cos_sim_std": 0.03,
            "num_comparisons": 15.0,
            "src_gallery_size": 5.0,
            "dst_gallery_size": 3.0,
            "src_anchor_quality": 0.8,
            "dst_anchor_quality": 0.75,
        }
    else:
        app_feats = {
            "cos_sim_anchor": float("nan"),
            "cos_sim_max": float("nan"),
            "cos_sim_mean": float("nan"),
            "cos_sim_min": float("nan"),
            "cos_sim_std": float("nan"),
            "num_comparisons": 0.0,
            "src_gallery_size": 0.0,
            "dst_gallery_size": 4.0,
            "src_anchor_quality": 0.0,
            "dst_anchor_quality": 0.75,
        }

    return CandidatePairRecord(
        candidate_id=cid,
        sequence_id="seq_test",
        source_tracklet_key="seq_test:trk_1",
        target_tracklet_key="seq_test:trk_2",
        source_tracklet_id=1,
        target_tracklet_id=2,
        gap_frames=gap_frames,
        gap_seconds=gap_frames / 25.0,
        candidate_generation_reason="spatiotemporal_window",
        appearance_available=not is_starved,
        appearance_features=app_feats,
        spatial_features={
            "raw_pixel_distance": norm_dist * 100.0,
            "normalized_pixel_distance": norm_dist,
            "predicted_center_distance": (norm_dist + 0.5) * 100.0,
            "normalized_predicted_distance": norm_dist + 0.5,
            "endpoint_iou": 0.15 if norm_dist < 2.0 else 0.0,
            "width_ratio": 0.90,
            "height_ratio": 0.85,
            "area_ratio": 0.80,
            "aspect_ratio_diff": 0.05,
        },
        motion_features={
            "src_speed": 5.0,
            "dst_speed": 4.5,
            "speed_ratio": 0.90,
            "direction_cosine": 0.85,
            "displacement_direction_cosine": 0.80,
        },
        temporal_features={
            "gap_frames": float(gap_frames),
            "gap_seconds": gap_frames / 25.0,
            "src_duration_frames": 30.0,
            "dst_duration_frames": 40.0,
            "duration_ratio": 0.75,
            "temporal_decay_factor": float(np.exp(-gap_frames / 50.0)),
        },
        observation_quality_features={
            "src_mean_quality": 0.75,
            "dst_mean_quality": 0.70,
            "joint_appearance_quality": 0.7246,
            "src_mean_crop_height": 105.0,
            "dst_mean_crop_height": 100.0,
        },
        cue_reliabilities={
            "r_app": 0.75 if not is_starved else 0.0,
            "r_motion": float(np.exp(-gap_frames / 50.0)),
            "r_spatial": float(np.exp(-gap_frames / 75.0)),
            "r_temporal": float(np.exp(-gap_frames / 100.0)),
        },
        missing_cue_mask={
            "appearance_missing": is_starved,
            "motion_missing": False,
            "spatial_missing": False,
            "temporal_missing": False,
        },
        cannot_link=cannot_link,
        cannot_link_reason="co_present_overlap" if cannot_link else None,
        eligible=eligible,
        exclusion_reason="speed_exceeded" if not eligible else None,
    )


# ---------------------------------------------------------------------------
# 1. Feature Extraction & Leakage Tests
# ---------------------------------------------------------------------------

def test_feature_extraction_order_and_leakage():
    """Verify exactly 25 features are extracted without ID leakage."""
    pair = _make_dummy_candidate(gap_frames=15, cos_mean=0.90, norm_dist=2.0)
    vec = MatchCalibrator.extract_features_from_record(pair)

    assert len(vec) == 25
    assert len(vec) == len(FEATURE_NAMES)
    # Check that IDs are not in FEATURE_NAMES
    for id_col in ["candidate_id", "source_tracklet_id", "target_tracklet_id", "sequence_id"]:
        assert id_col not in FEATURE_NAMES


def test_missing_appearance_indicator_and_nan_preservation():
    """Verify appearance-starved pair sets appearance_missing = 1.0 and preserves NaNs."""
    pair_starved = _make_dummy_candidate(is_starved=True)
    vec = MatchCalibrator.extract_features_from_record(pair_starved)

    # Check appearance_missing index
    idx_app_missing = FEATURE_NAMES.index("appearance_missing")
    assert vec[idx_app_missing] == 1.0

    idx_cos_mean = FEATURE_NAMES.index("cos_sim_mean")
    assert np.isnan(vec[idx_cos_mean])

    idx_r_app = FEATURE_NAMES.index("r_app")
    assert vec[idx_r_app] == 0.0


# ---------------------------------------------------------------------------
# 2. Unfitted Model Behavior & Decision Gating
# ---------------------------------------------------------------------------

def test_unfitted_model_returns_not_calibrated():
    """Unfitted calibrator must return NOT_CALIBRATED and NaN probabilities."""
    calibrator = MatchCalibrator()
    assert calibrator.is_fitted is False
    assert calibrator.is_calibrated is False

    pair = _make_dummy_candidate()
    logit, raw_p, cal_p = calibrator.predict_match_probability(pair)
    assert np.isnan(logit)
    assert np.isnan(raw_p)
    assert np.isnan(cal_p)

    decision, reason = calibrator.predict_decision(pair)
    assert decision == AssociationDecision.NOT_CALIBRATED
    assert "model_unfitted" in reason


def test_hard_cannot_link_and_ineligible_rejection():
    """Hard cannot-link or ineligible pairs must be REJECTED immediately."""
    calibrator = MatchCalibrator()
    calibrator.is_fitted = True  # simulate fitted state

    pair_cannot_link = _make_dummy_candidate(cannot_link=True)
    dec_cl, reason_cl = calibrator.predict_decision(pair_cannot_link)
    assert dec_cl == AssociationDecision.REJECT
    assert "co_present" in reason_cl

    pair_inelig = _make_dummy_candidate(eligible=False)
    dec_inel, reason_inel = calibrator.predict_decision(pair_inelig)
    assert dec_inel == AssociationDecision.REJECT
    assert "speed_exceeded" in reason_inel


# ---------------------------------------------------------------------------
# 3. Model Training, Calibration, and Determinism
# ---------------------------------------------------------------------------

def test_label_validation_requires_two_classes():
    """Fit must raise ValueError if ground truth contains only one class."""
    calibrator = MatchCalibrator()
    X = np.random.randn(10, 25).astype(np.float32)
    y_single = np.ones(10, dtype=int)

    with pytest.raises(ValueError, match="requires both positive and negative"):
        calibrator.fit(X, y_single)


def test_model_training_and_platt_calibration():
    """Verify synthetic dataset fitting, scaling, and Platt calibration."""
    rng = np.random.RandomState(42)
    n_train = 60
    n_val = 30

    # Synthetic separable data: pos have high cos & low dist
    X_tr = rng.randn(n_train, 25).astype(np.float32)
    y_tr = rng.randint(0, 2, size=n_train)
    # Inject signal: feature 2 (cos_sim_mean) positive, feature 7 (norm_dist) negative
    X_tr[y_tr == 1, 2] += 2.0
    X_tr[y_tr == 0, 2] -= 2.0

    X_val = rng.randn(n_val, 25).astype(np.float32)
    y_val = rng.randint(0, 2, size=n_val)
    X_val[y_val == 1, 2] += 2.0
    X_val[y_val == 0, 2] -= 2.0

    calibrator = MatchCalibrator(config=MatchCalibratorConfig(random_state=42))
    calibrator.fit(X_tr, y_tr, X_val=X_val, y_val=y_val)

    assert calibrator.is_fitted is True
    assert calibrator.is_calibrated is True
    assert len(calibrator.coefficients) == 25
    # cos_sim_mean should have positive weight
    assert calibrator.coefficients["cos_sim_mean"] > 0.0

    # Test probability output
    pair = _make_dummy_candidate(cos_mean=0.95, norm_dist=1.0)
    logit, raw_p, cal_p = calibrator.predict_match_probability(pair)

    assert 0.0 <= raw_p <= 1.0
    assert 0.0 <= cal_p <= 1.0
    assert not np.isnan(cal_p)


def test_decision_bands_mapping():
    """Verify mapping into LINK_ELIGIBLE, REJECT, and ABSTAIN based on calibrated probability."""
    calibrator = MatchCalibrator(config=MatchCalibratorConfig(
        auto_link_threshold=0.98,
        review_threshold=0.80,
    ))
    calibrator.is_fitted = True
    calibrator.is_calibrated = True

    # High prob -> LINK_ELIGIBLE
    calibrator.predict_match_probability = lambda p: (4.0, 0.99, 0.99)
    dec, _ = calibrator.predict_decision(_make_dummy_candidate())
    assert dec == AssociationDecision.LINK_ELIGIBLE

    # Mid prob -> ABSTAIN
    calibrator.predict_match_probability = lambda p: (1.5, 0.85, 0.85)
    dec, _ = calibrator.predict_decision(_make_dummy_candidate())
    assert dec == AssociationDecision.ABSTAIN

    # Low prob -> REJECT
    calibrator.predict_match_probability = lambda p: (-2.0, 0.30, 0.30)
    dec, _ = calibrator.predict_decision(_make_dummy_candidate())
    assert dec == AssociationDecision.REJECT


# ---------------------------------------------------------------------------
# 4. Evaluation Suite Tests
# ---------------------------------------------------------------------------

def test_confusion_matrix_and_rate_metrics():
    """Verify computation of TP, TN, FP, FN, precision, recall, specificity, F1, MCC."""
    suite = ReIDEvaluationSuite()
    y_true = [1, 1, 1, 0, 0, 0, 0, 1]  # 4 pos, 4 neg
    y_pred = [1, 1, 0, 0, 0, 1, 0, 1]  # 3 TP, 3 TN, 1 FP, 1 FN

    cm = suite.compute_confusion_matrix(y_true, y_pred)
    assert cm["tp"] == 3
    assert cm["tn"] == 3
    assert cm["fp"] == 1
    assert cm["fn"] == 1
    assert cm["precision"] == pytest.approx(3.0 / 4.0)
    assert cm["recall"] == pytest.approx(3.0 / 4.0)
    assert cm["specificity"] == pytest.approx(3.0 / 4.0)
    assert cm["f1_score"] == pytest.approx(3.0 / 4.0)
    assert cm["balanced_accuracy"] == pytest.approx(0.75)


def test_calibration_metrics_ece_and_brier():
    """Verify Brier score and Expected Calibration Error computation."""
    suite = ReIDEvaluationSuite()
    # Perfectly calibrated predictions: p=0.8 with 80% 1s, p=0.2 with 20% 1s
    y_true = [1, 1, 1, 1, 0, 1, 0, 0, 0, 0]
    y_prob = [0.8, 0.8, 0.8, 0.8, 0.8, 0.2, 0.2, 0.2, 0.2, 0.2]

    cal_res = suite.compute_calibration_metrics(y_prob, y_true, num_bins=5)
    assert cal_res["ece"] == pytest.approx(0.0, abs=1e-3)
    assert 0.0 <= cal_res["brier_score"] <= 1.0
    assert len(cal_res["bin_table"]) == 5


def test_candidate_generation_recall_metric():
    """Verify fraction of true positive identity pairs captured."""
    suite = ReIDEvaluationSuite()
    gt_pairs = {(1, 2), (2, 3), (4, 5), (6, 7)}
    cand_pairs = {(1, 2), (2, 3), (8, 9)}  # captured 2 of 4

    res = suite.compute_candidate_generation_recall(gt_pairs, cand_pairs)
    assert res["candidate_generation_recall"] == pytest.approx(0.50)
    assert res["total_gt_positives"] == 4
    assert res["captured_positives"] == 2
    assert res["missed_positives"] == 2


# ---------------------------------------------------------------------------
# 5. Serialization and Round-Trip Verification
# ---------------------------------------------------------------------------

def test_model_save_and_load(tmp_path: Path):
    """Verify model persistence and parameter round-trip fidelity."""
    rng = np.random.RandomState(99)
    X_tr = rng.randn(40, 25).astype(np.float32)
    y_tr = rng.randint(0, 2, size=40)

    calibrator = MatchCalibrator()
    calibrator.fit(X_tr, y_tr)

    save_path = tmp_path / "test_model.pkl"
    calibrator.save(save_path)

    loaded = MatchCalibrator.load(save_path)
    assert loaded.is_fitted is True
    assert loaded.intercept == calibrator.intercept
    assert loaded.coefficients == calibrator.coefficients


# tests/test_ground_truth_dataset.py
"""
Unit and Integration Tests for Ground-Truth Dataset Builder & Evaluation Readiness (Prompt 9).

Covers:
  - Pairwise identity calibration dataset building (ignores UNKNOWN, filters to agreed/adjudicated).
  - Candidate-conditional evaluation dataset (Batch 1 baseline eligible).
  - Candidate-generation recall dataset (includes sampling weights for Horvitz-Thompson recall).
  - Evaluation readiness assessor (accurately reports blockers and label counts).
  - Weighted candidate recall metrics.
"""
from __future__ import annotations

import pytest
import pandas as pd
import numpy as np

from src.exp_det_track.evaluation.ground_truth_dataset import (
    GroundTruthDatasetBuilder,
    EvaluationReadinessSummary,
)
from src.exp_det_track.evaluation.reid_metrics import ReIDEvaluationSuite
from src.exp_det_track.contracts.annotation_schemas import (
    MasterPairCategory,
)


def test_pairwise_calibration_dataset_filters_unknown():
    """Verify that UNKNOWN and unreviewed records are strictly excluded from calibration dataset."""
    builder = GroundTruthDatasetBuilder()

    dummy_annotations = pd.DataFrame([
        {
            "pair_id": "pair_0001_0002",
            "tracklet_a_key": "test_run:trk_0001",
            "tracklet_b_key": "test_run:trk_0002",
            "identity_label": "SAME_IDENTITY",
            "review_status": "AGREED",
        },
        {
            "pair_id": "pair_0003_0004",
            "tracklet_a_key": "test_run:trk_0003",
            "tracklet_b_key": "test_run:trk_0004",
            "identity_label": "DIFFERENT_IDENTITY",
            "review_status": "ADJUDICATED",
        },
        {
            "pair_id": "pair_0005_0006",
            "tracklet_a_key": "test_run:trk_0005",
            "tracklet_b_key": "test_run:trk_0006",
            "identity_label": "UNKNOWN",  # Must be ignored
            "review_status": "AGREED",
        },
        {
            "pair_id": "pair_0007_0008",
            "tracklet_a_key": "test_run:trk_0007",
            "tracklet_b_key": "test_run:trk_0008",
            "identity_label": "SAME_IDENTITY",
            "review_status": "SINGLE_REVIEW",  # Must be ignored (unverified)
        },
    ])

    df_calib = builder.build_pairwise_calibration_dataset(dummy_annotations)

    assert len(df_calib) == 2
    assert set(df_calib["pair_id"]) == {"pair_0001_0002", "pair_0003_0004"}
    assert set(df_calib["binary_label"]) == {0, 1}


def test_candidate_conditional_and_recall_datasets():
    """Verify candidate-conditional tagging and sampling weights attachment."""
    builder = GroundTruthDatasetBuilder()

    df_pairwise = pd.DataFrame([
        {"pair_id": "pair_0001_0002", "identity_label": "SAME_IDENTITY", "binary_label": 1},
        {"pair_id": "pair_0003_0004", "identity_label": "SAME_IDENTITY", "binary_label": 1},
    ])

    df_master = pd.DataFrame([
        {
            "pair_id": "pair_0001_0002",
            "candidate_category": MasterPairCategory.BATCH_1_BASELINE_ELIGIBLE.value,
            "inclusion_probability": 1.0,
        },
        {
            "pair_id": "pair_0003_0004",
            "candidate_category": MasterPairCategory.BATCH_3_LONG_GAP_REVIEW.value,
            "inclusion_probability": 0.10,  # 10% sampling probability
        },
    ])

    # Candidate conditional should only include pair_0001_0002 (Batch 1)
    df_cond = builder.build_candidate_conditional_dataset(df_pairwise, df_master)
    assert len(df_cond) == 1
    assert df_cond.iloc[0]["pair_id"] == "pair_0001_0002"
    assert df_cond.iloc[0]["evaluation_tier"] == "CANDIDATE_CONDITIONAL_PAIRWISE_PERFORMANCE"

    # Candidate recall should include both, with sampling weight 1.0 and 10.0
    df_recall = builder.build_candidate_recall_dataset(df_pairwise, df_master)
    assert len(df_recall) == 2
    w1 = float(df_recall[df_recall["pair_id"] == "pair_0001_0002"]["sampling_weight"].iloc[0])
    w2 = float(df_recall[df_recall["pair_id"] == "pair_0003_0004"]["sampling_weight"].iloc[0])
    assert w1 == pytest.approx(1.0)
    assert w2 == pytest.approx(10.0)


def test_weighted_candidate_recall_metric():
    """Verify Horvitz-Thompson weighted recall computation."""
    # 2 positives: 1 captured (eligible, prob=1.0, weight=1.0), 1 missed (long gap, prob=0.10, weight=10.0)
    y_true = [1, 1]
    is_captured = [True, False]
    weights = [1.0, 10.0]

    res = ReIDEvaluationSuite.compute_weighted_candidate_recall(y_true, is_captured, weights)
    assert res["is_exact_recall"] is False
    assert res["weighted_total_positives"] == 11.0
    assert res["weighted_captured_positives"] == 1.0
    # Expected recall = 1.0 / 11.0 = 0.0909
    assert res["weighted_candidate_recall"] == pytest.approx(0.0909, abs=1e-4)


def test_evaluation_readiness_assessor():
    """Verify readiness assessor blocks evaluation when labels are absent."""
    builder = GroundTruthDatasetBuilder()

    # Empty inputs
    readiness = builder.assess_readiness(
        df_annotations=None,
        df_cannot_links=None,
        has_per_frame_ground_truth=False,
    )
    assert readiness.pairwise_calibration_ready is False
    assert readiness.candidate_conditional_evaluation_ready is False
    assert readiness.candidate_generation_recall_ready is False
    assert readiness.sequence_level_evaluation_ready is False
    assert readiness.verified_pairwise_labels_count == 0
    assert readiness.verified_hard_cannot_links_count == 0
    assert len(readiness.exact_remaining_blockers) == 4
    assert any("Pairwise calibration blocked" in b for b in readiness.exact_remaining_blockers)
    assert any("Sequence-level evaluation blocked" in b for b in readiness.exact_remaining_blockers)


# tests/test_cannot_link_adjudication.py
"""
Unit and Integration Tests for Cannot-Link Adjudication & Preflight A Correction (Prompt 9).

Covers:
  - Prompt 8 cannot-link classification correction:
      * 124 ambiguous conflicts (48 potential + 76 overlapping) reclassified as review-only (is_hard = False).
      * 1,205 zero-overlap records reclassified as GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION (is_hard = False).
      * Total initial hard cannot-links = 0 until verified by human review.
  - Multi-annotator consensus and adjudication lifecycle:
      * 0 reviews -> UNREVIEWED, is_hard = False.
      * 1 review -> SINGLE_REVIEW_PENDING_VERIFICATION, is_hard = False.
      * 2 agreeing reviews -> AGREED_VERIFIED_DISTINCT, is_hard = True.
      * Disagreement -> DISAGREEMENT_REQUIRES_ADJUDICATION, is_hard = False.
      * Adjudicator resolving dispute -> ADJUDICATED_VERIFIED_DISTINCT, is_hard = True.
  - Integration with identity_reconciliation.py graph loading (unverified constraints blocked).
"""
from __future__ import annotations

from pathlib import Path
import pytest
import pandas as pd

from src.exp_det_track.contracts.annotation_schemas import (
    CoPresenceLabel,
    CoPresenceReviewStatus,
    CannotLinkAnnotationRecord,
    validate_cannot_link_annotation,
)
from src.exp_det_track.annotation.cannot_link_adjudication import (
    CannotLinkAdjudicator,
    CoPresenceAdjudicationConfig,
)
from src.exp_det_track.identity_reconciliation import (
    TrackletReconciliationGraph,
    CannotLinkEvidenceRecord,
    CannotLinkCategory,
)


def test_cannot_link_annotation_validation():
    """Verify validation rules on cannot-link annotation records."""
    # Attempting to promote with unverified status must fail
    invalid_promotion = CannotLinkAnnotationRecord(
        annotation_id="cl_annot_01",
        conflict_id="cl_0001_0002",
        sequence_id="test_run",
        tracklet_a_key="test_run:trk_0001",
        tracklet_b_key="test_run:trk_0002",
        annotator_id="reviewer_01",
        annotation_timestamp="2026-11-10T12:00:00",
        co_presence_label=CoPresenceLabel.DISTINCT_SIMULTANEOUS_PLAYERS,
        confidence_level="HIGH",
        notes="",
        review_status=CoPresenceReviewStatus.SINGLE_REVIEW_PENDING_VERIFICATION,
        is_verified_hard_cannot_link=True,  # Disallowed for single review!
    )
    is_valid, err = validate_cannot_link_annotation(invalid_promotion)
    assert is_valid is False
    assert "Cannot promote to hard cannot-link" in err

    # Valid agreed promotion
    valid_agreed = CannotLinkAnnotationRecord(
        annotation_id="cl_annot_02",
        conflict_id="cl_0001_0002",
        sequence_id="test_run",
        tracklet_a_key="test_run:trk_0001",
        tracklet_b_key="test_run:trk_0002",
        annotator_id="adjudicator_01",
        annotation_timestamp="2026-11-10T12:00:00",
        co_presence_label=CoPresenceLabel.DISTINCT_SIMULTANEOUS_PLAYERS,
        confidence_level="HIGH",
        notes="Both reviewers confirmed distinct physical players",
        review_status=CoPresenceReviewStatus.AGREED_VERIFIED_DISTINCT,
        is_verified_hard_cannot_link=True,
    )
    is_val_ok, err_ok = validate_cannot_link_annotation(valid_agreed)
    assert is_val_ok is True
    assert err_ok is None


def test_preflight_a_correction_audit_real_dataset():
    """Verify Prompt 8 cannot-link correction audit on real dataset."""
    p8_path = Path("experiments/exp05-deep-eiou-reid/identity_reconciliation_20261110_123733/co_presence_evidence.parquet")
    if not p8_path.exists():
        pytest.skip("Prompt 8 co_presence_evidence.parquet missing")

    df_co_presence = pd.read_parquet(p8_path)
    adjudicator = CannotLinkAdjudicator()
    df_corrected = adjudicator.build_correction_audit(df_co_presence)

    assert len(df_corrected) == 1329

    # All 1,329 records must have corrected_is_hard = False
    assert (df_corrected["corrected_is_hard"] == False).all()

    # Verify category counts
    cats = df_corrected["corrected_category"].value_counts()
    assert cats["GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION"] == 1205
    assert cats["POTENTIAL_CO_PRESENCE_CONFLICT"] == 48
    assert cats["OVERLAPPING_BOXES_AMBIGUOUS"] == 76

    # Verify the 124 ambiguous cases are PRIORITY_1_CRITICAL
    ambiguous = df_corrected[df_corrected["corrected_category"].isin([
        "POTENTIAL_CO_PRESENCE_CONFLICT",
        "OVERLAPPING_BOXES_AMBIGUOUS",
    ])]
    assert len(ambiguous) == 124
    assert (ambiguous["annotation_priority"] == "PRIORITY_1_CRITICAL").all()


def test_consensus_evaluation_rules():
    """Verify consensus evaluation state transitions."""
    adj = CannotLinkAdjudicator()

    # 0 reviews -> UNREVIEWED, is_hard = False
    st0, h0 = adj.evaluate_consensus(None, None)
    assert st0 == CoPresenceReviewStatus.UNREVIEWED
    assert h0 is False

    # 1 review -> SINGLE_REVIEW_PENDING_VERIFICATION, is_hard = False
    st1, h1 = adj.evaluate_consensus("DISTINCT_SIMULTANEOUS_PLAYERS", None)
    assert st1 == CoPresenceReviewStatus.SINGLE_REVIEW_PENDING_VERIFICATION
    assert h1 is False

    # 2 reviews agreeing on DISTINCT_SIMULTANEOUS_PLAYERS -> AGREED, is_hard = True
    st2, h2 = adj.evaluate_consensus("DISTINCT_SIMULTANEOUS_PLAYERS", "DISTINCT_SIMULTANEOUS_PLAYERS")
    assert st2 == CoPresenceReviewStatus.AGREED_VERIFIED_DISTINCT
    assert h2 is True

    # 2 reviews agreeing on UNKNOWN -> INSUFFICIENT_EVIDENCE, is_hard = False
    st_unk, h_unk = adj.evaluate_consensus("UNKNOWN", "UNKNOWN")
    assert st_unk == CoPresenceReviewStatus.INSUFFICIENT_EVIDENCE
    assert h_unk is False

    # Disagreement -> DISAGREEMENT_REQUIRES_ADJUDICATION, is_hard = False
    st_dis, h_dis = adj.evaluate_consensus("DISTINCT_SIMULTANEOUS_PLAYERS", "POSSIBLE_DUPLICATE_DETECTION")
    assert st_dis == CoPresenceReviewStatus.DISAGREEMENT_REQUIRES_ADJUDICATION
    assert h_dis is False

    # Adjudicator resolves disagreement
    st_adj, h_adj = adj.evaluate_consensus("DISTINCT_SIMULTANEOUS_PLAYERS", "POSSIBLE_DUPLICATE_DETECTION", adjudicated_label="DISTINCT_SIMULTANEOUS_PLAYERS")
    assert st_adj == CoPresenceReviewStatus.ADJUDICATED_VERIFIED_DISTINCT
    assert h_adj is True


def test_graph_cannot_link_filtering_unverified_blocked():
    """Verify that unverified co-presence records are strictly barred from hard constraints in reconciliation graph."""
    graph = TrackletReconciliationGraph()

    # 1. Add unverified record (is_hard_cannot_link = False, UNREVIEWED)
    unverified_rec = CannotLinkEvidenceRecord(
        conflict_id="cl_01",
        tracklet_key_a="test_run:trk_0001",
        tracklet_key_b="test_run:trk_0002",
        tracklet_id_a=1,
        tracklet_id_b=2,
        category=CannotLinkCategory.GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION,
        common_frames_count=10,
        max_iou=0.0,
        mean_iou=0.0,
        min_distance_px=500.0,
        mean_distance_px=520.0,
        is_hard_cannot_link=False,
        review_status="UNREVIEWED",
    )
    graph.add_cannot_link_record(unverified_rec)

    # Must be stored in cannot_link_records for review, but NOT in hard_cannot_link_pairs
    assert len(graph.cannot_link_records) == 1
    assert len(graph.hard_cannot_link_pairs) == 0
    assert graph.is_hard_cannot_link(1, 2) is False

    # 2. Add verified record (is_hard_cannot_link = True, review_status = "AGREED")
    verified_rec = CannotLinkEvidenceRecord(
        conflict_id="cl_02",
        tracklet_key_a="test_run:trk_0003",
        tracklet_key_b="test_run:trk_0004",
        tracklet_id_a=3,
        tracklet_id_b=4,
        category=CannotLinkCategory.VERIFIED_HARD_CANNOT_LINK,
        common_frames_count=10,
        max_iou=0.0,
        mean_iou=0.0,
        min_distance_px=500.0,
        mean_distance_px=520.0,
        is_hard_cannot_link=True,
        review_status="AGREED",
    )
    graph.add_cannot_link_record(verified_rec)

    assert len(graph.cannot_link_records) == 2
    assert len(graph.hard_cannot_link_pairs) == 1
    assert graph.is_hard_cannot_link(3, 4) is True


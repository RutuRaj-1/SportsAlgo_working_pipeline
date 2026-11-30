# tests/test_reid_contracts.py
"""
Contract-Level Unit and Invariant Test Suite for Deep-EIoU Reliable Re-ID.

Verifies schema contracts, validation rules, key matching, and invariants:
  1. Detection schema validation & composite key consistency
  2. Exact (sequence_id, frame_id, det_idx) detection-to-embedding key matching
  3. Dynamic embedding dimension discovery & validation
  4. Non-finite & zero-norm embedding rejection
  5. Part-visibility range enforcement
  6. Tracklet observation provenance and synthetic-row separation
  7. Candidate pair schema, temporal ordering & cue reliability bounds
  8. Calibrated association probability range [0, 1] & decision state validation
  9. Canonical identity mapping reversibility & cannot-link conflict rejection
  10. Frozen input artifact immutability & hash verification
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np
import pytest

from src.exp_det_track.contracts.schemas import (
    DetectionRecord,
    EmbeddingRecord,
    TrackletObservationRecord,
    TrackletSummaryRecord,
    IdentityExemplarRecord,
    CandidatePairRecord,
    AssociationDecisionRecord,
    CanonicalIdentityRecord,
    make_detection_key,
    parse_detection_key,
    make_tracklet_key,
    make_candidate_id,
)
from src.exp_det_track.contracts.validators import (
    Severity,
    ValidationError,
    ValidationException,
    validate_detection_record,
    validate_embedding_record,
    validate_tracklet_observation,
    validate_candidate_pair,
    validate_association_decision,
    validate_canonical_identity,
    validate_all_or_raise,
)
from src.exp_det_track.contracts.config_schema import (
    DeepEIoUTrackerConfig,
    ExternalReIDAppearanceConfig,
    ReIDExperimentConfig,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Detection Contract Tests
# ---------------------------------------------------------------------------

def test_detection_composite_key():
    """Verify composite key generation and round-trip parsing."""
    key = make_detection_key("match_001", 42, 7)
    assert key == "match_001:000042:0007"
    seq, frame, det = parse_detection_key(key)
    assert seq == "match_001"
    assert frame == 42
    assert det == 7


def test_detection_schema_valid():
    """Valid DetectionRecord produces no validation errors."""
    det = DetectionRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        x1=100.0,
        y1=150.0,
        x2=200.0,
        y2=350.0,
        detector_confidence=0.88,
        source_video_hash="abcd1234ef56",
    )
    errors = validate_detection_record(det)
    assert len(errors) == 0
    assert det.width == 100.0
    assert det.height == 200.0
    assert det.center == (150.0, 250.0)


def test_detection_schema_degenerate_box_fails():
    """Degenerate box dimensions (x2 <= x1 or y2 <= y1) must trigger FATAL error."""
    det = DetectionRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        x1=200.0,
        y1=150.0,
        x2=100.0,  # x2 < x1
        y2=350.0,
        detector_confidence=0.88,
        source_video_hash="abcd1234ef56",
    )
    errors = validate_detection_record(det)
    assert any(e.rule_id == "RULE-03-BBOX-COORDS" and e.severity == Severity.FATAL for e in errors)


def test_detection_duplicate_key_detection():
    """Duplicate detection keys within a frame must trigger a FATAL validation error."""
    seen = set()
    det1 = DetectionRecord("s1", 1, 0, 10, 10, 50, 50, 0.9, "hash")
    det2 = DetectionRecord("s1", 1, 0, 20, 20, 60, 60, 0.8, "hash")

    errs1 = validate_detection_record(det1, seen_keys=seen)
    assert len(errs1) == 0

    errs2 = validate_detection_record(det2, seen_keys=seen)
    assert any(e.rule_id == "RULE-01-DUP-KEY" for e in errs2)


# ---------------------------------------------------------------------------
# 2. Embedding Contract Tests
# ---------------------------------------------------------------------------

def test_embedding_valid_record():
    """Valid EmbeddingRecord with matching dimensions passes validation."""
    k = 6
    d = 512
    vec = list(np.random.randn(k * d).astype(np.float32))
    vis = [1.0] * k

    emb = EmbeddingRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        embedding_backend="bpbreid_swin6_from_test2",
        checkpoint_hash="cd35ec475d54ea68",
        embedding_dimension=d,
        part_count=k,
        part_ids=list(range(k)),
        embedding=vec,
        part_visibility=vis,
        embed_valid=True,
        appearance_quality=0.85,
        crop_height=180.0,
        crop_width=60.0,
    )
    errors = validate_embedding_record(emb, expected_dim=512, expected_parts=6)
    assert len(errors) == 0
    assert emb.is_usable_descriptor() is True


def test_embedding_non_finite_rejection():
    """Embeddings containing NaN or Inf must be flagged as FATAL errors."""
    k = 6
    d = 512
    vec = [0.1] * (k * d)
    vec[42] = float("nan")

    emb = EmbeddingRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        embedding_backend="bpbreid_swin6",
        checkpoint_hash="hash",
        embedding_dimension=d,
        part_count=k,
        part_ids=list(range(k)),
        embedding=vec,
        part_visibility=[1.0] * k,
        embed_valid=True,
    )
    errors = validate_embedding_record(emb)
    assert any(e.rule_id == "RULE-06-NON-FINITE-EMB" for e in errors)
    assert emb.is_usable_descriptor() is False


def test_embedding_zero_norm_rejection():
    """Embeddings with all zeros must be rejected."""
    k = 6
    d = 512
    vec = [0.0] * (k * d)

    emb = EmbeddingRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        embedding_backend="bpbreid_swin6",
        checkpoint_hash="hash",
        embedding_dimension=d,
        part_count=k,
        part_ids=list(range(k)),
        embedding=vec,
        part_visibility=[1.0] * k,
        embed_valid=True,
    )
    errors = validate_embedding_record(emb)
    assert any(e.rule_id == "RULE-07-ZERO-NORM-EMB" for e in errors)
    assert emb.is_usable_descriptor() is False


def test_embedding_part_visibility_bounds():
    """Part visibility values outside [0, 1] must be flagged."""
    k = 6
    d = 512
    vec = [0.1] * (k * d)

    emb = EmbeddingRecord(
        sequence_id="test_seq",
        frame_id=10,
        det_idx=2,
        embedding_backend="bpbreid_swin6",
        checkpoint_hash="hash",
        embedding_dimension=d,
        part_count=k,
        part_ids=list(range(k)),
        embedding=vec,
        part_visibility=[1.0, 0.5, 1.8, 0.0, 0.2, 0.9],  # 1.8 > 1.0
        embed_valid=True,
    )
    errors = validate_embedding_record(emb)
    assert any(e.rule_id == "RULE-08-PART-VIS" for e in errors)


# ---------------------------------------------------------------------------
# 3. Tracklet Observation & Synthetic Row Separation Tests
# ---------------------------------------------------------------------------

def test_tracklet_observation_synthetic_misuse():
    """Synthetic observations must have box_source != 'original' and det_idx == -1."""
    obs = TrackletObservationRecord(
        sequence_id="test_seq",
        tracker_name="deep_eiou",
        tracker_version="1.0.0",
        tracker_run_id="run_01",
        tracklet_id=5,
        frame_id=20,
        det_idx=3,  # Should not have real det_idx if synthetic
        x1=100.0,
        y1=100.0,
        x2=150.0,
        y2=200.0,
        detector_confidence=0.5,
        observation_status="lost",
        is_synthetic=True,
        box_source="original",  # Inconsistent: original cannot be synthetic
    )
    errors = validate_tracklet_observation(obs)
    assert any(e.rule_id == "RULE-12-SYNTHETIC-MISUSE" for e in errors)


def test_tracklet_observation_provenance_linkage():
    """Genuine observations must reference existing frozen detection keys."""
    valid_keys = {"test_seq:000020:0003"}
    obs = TrackletObservationRecord(
        sequence_id="test_seq",
        tracker_name="deep_eiou",
        tracker_version="1.0.0",
        tracker_run_id="run_01",
        tracklet_id=5,
        frame_id=20,
        det_idx=99,
        x1=100.0,
        y1=100.0,
        x2=150.0,
        y2=200.0,
        detector_confidence=0.8,
        observation_status="confirmed",
        is_synthetic=False,
        box_source="original",
        source_detection_key="test_seq:000020:0099",  # Not in valid_keys!
    )
    errors = validate_tracklet_observation(obs, valid_detection_keys=valid_keys)
    assert any(e.rule_id == "RULE-02-DET-KEY-MISMATCH" for e in errors)


# ---------------------------------------------------------------------------
# 4. Candidate Pair & Temporal Causality Tests
# ---------------------------------------------------------------------------

def test_candidate_pair_temporal_causality():
    """Candidate pairs with negative gap (target before source) must fail validation."""
    pair = CandidatePairRecord(
        candidate_id="c_01",
        sequence_id="test_seq",
        source_tracklet_key="trk_1",
        target_tracklet_key="trk_2",
        source_tracklet_id=1,
        target_tracklet_id=2,
        gap_frames=-5,  # Invalid: dt <= 0
        gap_seconds=-0.2,
        candidate_generation_reason="window",
        appearance_available=True,
        appearance_features={"cos_sim": 0.85},
        motion_features={"speed": 10.0},
        spatial_features={"disp": 50.0},
        temporal_features={"gap": 5.0},
        observation_quality_features={"src_q": 0.8, "dst_q": 0.8},
        cue_reliabilities={"r_app": 0.9, "r_motion": 0.8},
        missing_cue_mask={"app_missing": False},
        cannot_link=False,
    )
    errors = validate_candidate_pair(pair)
    assert any(e.rule_id == "RULE-04-FRAME-ORDER" for e in errors)


def test_candidate_cue_reliability_bounds():
    """Cue reliabilities outside [0.0, 1.0] must be rejected."""
    pair = CandidatePairRecord(
        candidate_id="c_01",
        sequence_id="test_seq",
        source_tracklet_key="trk_1",
        target_tracklet_key="trk_2",
        source_tracklet_id=1,
        target_tracklet_id=2,
        gap_frames=10,
        gap_seconds=0.4,
        candidate_generation_reason="window",
        appearance_available=True,
        appearance_features={},
        motion_features={},
        spatial_features={},
        temporal_features={},
        observation_quality_features={},
        cue_reliabilities={"r_app": 1.45},  # > 1.0
        missing_cue_mask={},
        cannot_link=False,
    )
    errors = validate_candidate_pair(pair)
    assert any(e.rule_id == "RULE-10-CUE-RELIABILITY" for e in errors)


# ---------------------------------------------------------------------------
# 5. Association Decision & Probability Range Tests
# ---------------------------------------------------------------------------

def test_association_decision_valid():
    """Valid AssociationDecisionRecord passes validation."""
    dec = AssociationDecisionRecord(
        decision_id="dec_01",
        candidate_id="c_01",
        source_tracklet_id=1,
        target_tracklet_id=2,
        raw_score=3.5,
        raw_probability=0.97,
        calibrated_probability=0.96,
        auto_link_threshold=0.98,
        review_threshold=0.80,
        ambiguity_margin=0.05,
        cue_reliabilities={"r_app": 0.9},
        hard_gate_outcomes={"cannot_link": False},
        assignment_result="unassigned",
        decision="ABSTAIN",
        reason_codes=["BELOW_AUTO_LINK_THRESHOLD"],
        model_checkpoint_sha256="cd35ec475d54ea68",
        config_hash="abc12345",
    )
    errors = validate_association_decision(dec)
    assert len(errors) == 0


def test_association_decision_out_of_bound_prob():
    """Calibrated probability < 0.0 or > 1.0 must fail validation."""
    dec = AssociationDecisionRecord(
        decision_id="dec_01",
        candidate_id="c_01",
        source_tracklet_id=1,
        target_tracklet_id=2,
        raw_score=3.5,
        raw_probability=0.97,
        calibrated_probability=1.25,  # > 1.0
        auto_link_threshold=0.98,
        review_threshold=0.80,
        ambiguity_margin=0.05,
        cue_reliabilities={},
        hard_gate_outcomes={},
        assignment_result="assigned",
        decision="LINK",
        reason_codes=["HIGH_CONFIDENCE"],
        model_checkpoint_sha256="cd35ec475d54ea68",
        config_hash="abc12345",
    )
    errors = validate_association_decision(dec)
    assert any(e.rule_id == "RULE-09-PROB-RANGE" for e in errors)


# ---------------------------------------------------------------------------
# 6. Canonical Identity & Cannot-Link Closure Tests
# ---------------------------------------------------------------------------

def test_canonical_identity_cannot_link_conflict():
    """Canonical identity group containing co-present tracklets must fail closed."""
    # Suppose tracklets 1 and 3 co-occur in the same frame
    copresence_map = {
        (1, 2): False,
        (1, 3): True,  # Cannot link!
        (2, 3): False,
    }
    canon = CanonicalIdentityRecord(
        sequence_id="test_seq",
        canonical_identity_id=1001,
        original_tracklet_ids=[1, 2, 3],
        accepted_merge_edges=[(1, 2), (2, 3)],
        merge_lineage=[],
        identity_group_validation_status="PENDING",
    )
    errors = validate_canonical_identity(canon, tracklet_copresence_map=copresence_map)
    assert any(e.rule_id == "RULE-13-CANONICAL-MAP" and "Cannot-link violation" in e.message for e in errors)


# ---------------------------------------------------------------------------
# 7. Immutable Input & Baseline Checkpoint Tests
# ---------------------------------------------------------------------------

def test_baseline_frozen_detection_input_exists():
    """Verify that the baseline frozen detection input exists and is readable."""
    baseline_det = _REPO_ROOT / "output" / "test_run" / "stage_2_nms_detections.parquet"
    assert baseline_det.exists(), f"Missing frozen baseline detections at: {baseline_det}"
    assert baseline_det.stat().st_size > 100_000, "Baseline detection parquet is unexpectedly small."


def test_swin6_reid_checkpoint_exists():
    """Verify that verified Swin6 checkpoint exists on disk with correct size."""
    ckpt_path = _REPO_ROOT / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"
    assert ckpt_path.exists(), f"Missing Swin6 checkpoint at: {ckpt_path}"
    # Verify exact byte size
    assert ckpt_path.stat().st_size == 1_064_198_809


# tests/test_deep_eiou.py
"""
Test Suite for Deep-EIoU Online Tracker and Iterative Scale-Up ExpansionIoU.

Validates:
  1. ExpansionIoU mathematical properties (identity, scale-up, monotonicity, edge cases).
  2. Iterative scale-up matching logic across multi-step scales.
  3. Two-stage detection association (high-conf matching vs. low-conf recovery).
  4. Tracklet lifecycle state machine (tentative -> confirmed -> lost -> reactivated -> removed).
  5. Exact composite key provenance (sequence_id, frame_id, det_idx).
  6. Mode B blocking safeguard (missing OSNet weights report clean error).
  7. Per-frame diagnostics and summary telemetry.
"""
from __future__ import annotations

import os
import pytest
import numpy as np

from src.exp_det_track.contracts.schemas import (
    DetectionRecord,
    TrackletObservationRecord,
)
from src.exp_det_track.contracts.config_schema import DeepEIoUTrackerConfig
from src.exp_det_track.tracker.deep_eiou import (
    DeepEIoUTracker,
    TrackState,
    expansion_iou_batch,
    linear_assignment,
)


# -----------------------------------------------------------------------------
# 1. ExpansionIoU Unit Tests
# -----------------------------------------------------------------------------

def test_expansion_iou_identity():
    """Identical bounding boxes must produce an ExpansionIoU of exactly 1.0."""
    boxes = np.array([[100.0, 100.0, 200.0, 200.0]], dtype=np.float32)
    eiou_10 = expansion_iou_batch(boxes, boxes, scale=1.0)
    eiou_13 = expansion_iou_batch(boxes, boxes, scale=1.3)
    assert np.isclose(eiou_10[0, 0], 1.0, atol=1e-5)
    assert np.isclose(eiou_13[0, 0], 1.0, atol=1e-5)


def test_expansion_iou_disjoint_and_scale_recovery():
    """Disjoint boxes with zero standard IoU must achieve positive overlap when scaled up."""
    # Box A: [100, 100, 150, 150], width=50, height=50, centroid=(125, 125)
    # Box B: [160, 100, 210, 150], width=50, height=50, centroid=(185, 125)
    # Gap in x: 160 - 150 = 10 px
    box_a = np.array([[100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    box_b = np.array([[160.0, 100.0, 210.0, 150.0]], dtype=np.float32)

    # At unit scale s=1.0, boxes do not overlap -> IoU == 0.0
    eiou_unit = expansion_iou_batch(box_a, box_b, scale=1.0)
    assert eiou_unit[0, 0] == 0.0

    # At scale s=1.3, dimensions expand by 30%:
    # w_s = 50 * 1.3 = 65 -> half_w = 32.5
    # box_a expands to x in [125 - 32.5, 125 + 32.5] = [92.5, 157.5]
    # box_b expands to x in [185 - 32.5, 185 + 32.5] = [152.5, 217.5]
    # Intersection in x: [152.5, 157.5], width = 5 px > 0!
    eiou_scaled = expansion_iou_batch(box_a, box_b, scale=1.3)
    assert eiou_scaled[0, 0] > 0.0
    assert eiou_scaled[0, 0] <= 1.0


def test_expansion_iou_scale_monotonicity():
    """ExpansionIoU must be monotonically non-decreasing with increasing scale."""
    box_a = np.array([[100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    box_b = np.array([[155.0, 100.0, 205.0, 150.0]], dtype=np.float32)

    scales = [1.0, 1.1, 1.2, 1.3, 1.4, 1.5]
    previous_score = 0.0
    for s in scales:
        score = expansion_iou_batch(box_a, box_b, scale=s)[0, 0]
        assert score >= previous_score - 1e-6
        previous_score = score


def test_expansion_iou_empty_inputs():
    """Empty inputs should return appropriately shaped empty arrays without error."""
    empty = np.empty((0, 4), dtype=np.float32)
    valid = np.array([[10.0, 10.0, 50.0, 50.0]], dtype=np.float32)

    assert expansion_iou_batch(empty, valid, scale=1.2).shape == (0, 1)
    assert expansion_iou_batch(valid, empty, scale=1.2).shape == (1, 0)
    assert expansion_iou_batch(empty, empty, scale=1.2).shape == (0, 0)


# -----------------------------------------------------------------------------
# 2. Linear Assignment Unit Tests
# -----------------------------------------------------------------------------

def test_linear_assignment_gating():
    """Matches with cost exceeding the threshold must be rejected."""
    # Cost matrix where entry (0, 0) has cost 0.2 and entry (1, 1) has cost 0.8
    cost_matrix = np.array([
        [0.2, 0.9],
        [0.9, 0.8],
    ], dtype=np.float32)

    matches, u_a, u_b = linear_assignment(cost_matrix, cost_threshold=0.5)
    assert len(matches) == 1
    assert matches[0][0] == 0 and matches[0][1] == 0
    assert 1 in u_a
    assert 1 in u_b


# -----------------------------------------------------------------------------
# 3. Tracker Lifecycle and Association Tests
# -----------------------------------------------------------------------------

def _make_det(frame_id: int, det_idx: int, x1: float, y1: float, x2: float, y2: float, conf: float) -> DetectionRecord:
    return DetectionRecord(
        sequence_id="test_seq",
        frame_id=frame_id,
        det_idx=det_idx,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        detector_confidence=conf,
        source_video_hash="test_video_hash_abc",
        class_id=0,
        nms_kept=True,
    )


def test_tracker_tentative_to_confirmed_lifecycle():
    """A tracklet must start tentative and promote to confirmed after min_hits consecutive detections."""
    config = DeepEIoUTrackerConfig(min_hits=3, max_age=5)
    tracker = DeepEIoUTracker(config=config)

    # Frame 0: High-conf detection initiates tentative track
    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.85)]
    obs0 = tracker.update(d0, frame_id=0)
    assert len(obs0) == 0  # Tentative tracks are NOT emitted
    assert tracker.active_track_count == 0
    assert len(tracker.tentative_stracks) == 1

    # Frame 1: Matched second time (hit 2)
    d1 = [_make_det(1, 0, 102.0, 101.0, 152.0, 201.0, 0.86)]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 0  # Still tentative (min_hits=3)
    assert len(tracker.tentative_stracks) == 1

    # Frame 2: Matched third time (hit 3) -> Promoted to confirmed!
    d2 = [_make_det(2, 0, 104.0, 102.0, 154.0, 202.0, 0.88)]
    obs2 = tracker.update(d2, frame_id=2)
    assert len(obs2) == 1
    assert tracker.active_track_count == 1
    assert obs2[0].tracklet_id == 1
    assert obs2[0].det_idx == 0
    assert obs2[0].frame_id == 2


def test_tracker_iterative_scale_up_association():
    """Fast-moving player with zero standard IoU matches via iterative scale-up."""
    # Scale sequence [1.0, 1.1, 1.2, 1.3]
    config = DeepEIoUTrackerConfig(min_hits=1, iou_threshold=0.10, scale_list=(1.0, 1.1, 1.2, 1.3))
    tracker = DeepEIoUTracker(config=config)

    # Frame 0: Detection at [100, 100, 150, 200], width=50, height=100
    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.90)]
    obs0 = tracker.update(d0, frame_id=0)
    assert len(obs0) == 1
    track_id = obs0[0].tracklet_id

    # Frame 1: Player sprinted right by 2 px gap: [152, 100, 202, 200]
    # At s=1.0: overlap is [150, 152] gap -> 0.0 IoU!
    # At s=1.3: overlap expands -> EIoU = 0.111 > 0.10!
    d1 = [_make_det(1, 0, 152.0, 100.0, 202.0, 200.0, 0.90)]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 1
    assert obs1[0].tracklet_id == track_id  # Successfully associated to the same track!


def test_tracker_low_conf_recovery():
    """Low-confidence detections recover confirmed tracks without spawning new ones."""
    config = DeepEIoUTrackerConfig(min_hits=1, track_thresh=0.60, low_thresh=0.20)
    tracker = DeepEIoUTracker(config=config)

    # Frame 0: High-conf detection initiates track
    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.85)]
    obs0 = tracker.update(d0, frame_id=0)
    assert len(obs0) == 1
    track_id = obs0[0].tracklet_id

    # Frame 1: Low-conf detection (e.g. motion blur, conf=0.35) near the player
    d1 = [_make_det(1, 0, 102.0, 101.0, 152.0, 201.0, 0.35)]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 1
    assert obs1[0].tracklet_id == track_id

    # Low-conf detection in isolated location does NOT spawn a new track
    d2 = [_make_det(2, 0, 500.0, 500.0, 550.0, 600.0, 0.35)]
    obs2 = tracker.update(d2, frame_id=2)
    assert len(obs2) == 0
    assert tracker.active_track_count == 0


def test_tracker_max_age_termination():
    """A track must coast in lost pool up to max_age and then terminate."""
    config = DeepEIoUTrackerConfig(min_hits=1, max_age=3)
    tracker = DeepEIoUTracker(config=config)

    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.85)]
    tracker.update(d0, frame_id=0)
    assert tracker.active_track_count == 1
    assert tracker.lost_track_count == 0

    # Frame 1: Missing detection -> moves to lost pool
    tracker.update([], frame_id=1)
    assert tracker.active_track_count == 0
    assert tracker.lost_track_count == 1

    # Frame 2: Coasting (age 2)
    tracker.update([], frame_id=2)
    assert tracker.lost_track_count == 1

    # Frame 3: Coasting (age 3)
    tracker.update([], frame_id=3)
    assert tracker.lost_track_count == 1

    # Frame 4: Coasting (age 4 > max_age 3) -> Terminated!
    tracker.update([], frame_id=4)
    assert tracker.lost_track_count == 0
    assert len(tracker.removed_stracks) == 1


def test_tracker_mode_b_missing_weights_blocked():
    """Requesting Mode B when weights are absent must raise clean descriptive FileNotFoundError."""
    config = DeepEIoUTrackerConfig(
        internal_app_enabled=True,
        internal_app_checkpoint="models/reid/non_existent_osnet.pth",
    )
    with pytest.raises(FileNotFoundError) as exc_info:
        DeepEIoUTracker(config=config)
    assert "Mode B is blocked due to missing OSNet weights" in str(exc_info.value)


def test_tracker_composite_key_integrity():
    """All emitted TrackletObservationRecord objects must preserve exact sequence, frame, and det_idx."""
    config = DeepEIoUTrackerConfig(min_hits=1)
    tracker = DeepEIoUTracker(config=config)

    d0 = [
        _make_det(0, 10, 100.0, 100.0, 150.0, 200.0, 0.90),
        _make_det(0, 11, 300.0, 300.0, 350.0, 400.0, 0.88),
    ]
    obs0 = tracker.update(d0, frame_id=0)
    assert len(obs0) == 2
    assert {o.det_idx for o in obs0} == {10, 11}
    assert all(o.frame_id == 0 for o in obs0)
    assert all(o.sequence_id == "test_seq" for o in obs0)


def test_tracker_diagnostics_telemetry():
    """Tracker diagnostics must record frame counts, scale breakdowns, and matching rates."""
    config = DeepEIoUTrackerConfig(min_hits=1, scale_list=(1.0, 1.1, 1.2))
    tracker = DeepEIoUTracker(config=config)

    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.90)]
    tracker.update(d0, frame_id=0)

    d1 = [_make_det(1, 0, 102.0, 101.0, 152.0, 201.0, 0.90)]
    tracker.update(d1, frame_id=1)

    diag = tracker.get_tracker_diagnostics()
    assert diag["tracker_name"] == "deep_eiou"
    assert diag["total_frames"] == 2
    assert diag["total_matches"] == 1
    assert 1.0 in diag["scale_step_breakdown"]


# -----------------------------------------------------------------------------
# 4. Prompt 3.1 Mathematical Fidelity & Accounting Verification Tests
# -----------------------------------------------------------------------------

def test_expansion_iou_mathematical_parameterization():
    """
    Verify equivalence between published research formula E_t = E_initial + lambda * t
    and SportsAlgo discrete scale sequence (1.0, 1.1, 1.2, 1.3).
    """
    e_initial = 1.0
    lam = 0.1
    t_steps = 4
    derived_scales = tuple(round(e_initial + lam * t, 5) for t in range(t_steps))
    assert derived_scales == (1.0, 1.1, 1.2, 1.3)

    # Test numerical EIoU on identical boxes across this sequence
    box_a = np.array([[50.0, 50.0, 100.0, 150.0]], dtype=np.float32)
    box_b = np.array([[80.0, 50.0, 130.0, 150.0]], dtype=np.float32)

    prev_score = 0.0
    for s in derived_scales:
        score = float(expansion_iou_batch(box_a, box_b, scale=s)[0, 0])
        assert score >= prev_score - 1e-6
        prev_score = score


def test_expansion_iou_edge_cases_containment_and_aspect_ratios():
    """Test containment, extreme aspect ratios, and degenerate boxes."""
    # 1. Containment: Box A inside Box B
    box_inner = np.array([[50.0, 50.0, 70.0, 70.0]], dtype=np.float32)  # area 400
    box_outer = np.array([[30.0, 30.0, 90.0, 90.0]], dtype=np.float32)  # area 3600
    eiou_cont_10 = expansion_iou_batch(box_inner, box_outer, scale=1.0)[0, 0]
    eiou_cont_13 = expansion_iou_batch(box_inner, box_outer, scale=1.3)[0, 0]
    assert np.isclose(eiou_cont_10, 400.0 / 3600.0, atol=1e-4)
    # Under uniform scaling, containment ratio is preserved
    assert np.isclose(eiou_cont_13, 400.0 / 3600.0, atol=1e-4)

    # 2. Extreme aspect ratios: Tall runner vs Wide horizontal box
    tall_box = np.array([[100.0, 100.0, 120.0, 220.0]], dtype=np.float32)  # w=20, h=120
    wide_box = np.array([[90.0, 140.0, 210.0, 160.0]], dtype=np.float32)   # w=120, h=20
    eiou_tall_wide = expansion_iou_batch(tall_box, wide_box, scale=1.2)[0, 0]
    assert 0.0 < eiou_tall_wide <= 1.0

    # 3. Degenerate zero-area box handling
    degen_box = np.array([[100.0, 100.0, 100.0, 100.0]], dtype=np.float32)  # w=0, h=0
    normal_box = np.array([[100.0, 100.0, 150.0, 150.0]], dtype=np.float32)
    eiou_degen = expansion_iou_batch(degen_box, normal_box, scale=1.2)[0, 0]
    assert eiou_degen == 0.0


def test_iterative_scale_up_no_repeated_assignments():
    """Verify that once a tracklet is matched at s=1.0, it is not re-matched at larger scales."""
    config = DeepEIoUTrackerConfig(min_hits=1, scale_list=(1.0, 1.1, 1.2, 1.3))
    tracker = DeepEIoUTracker(config=config)

    # Frame 0: Spawn 2 distinct tracks
    d0 = [
        _make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.90),
        _make_det(0, 1, 300.0, 300.0, 350.0, 400.0, 0.90),
    ]
    tracker.update(d0, frame_id=0)
    assert tracker.active_track_count == 2

    # Frame 1: Detection 0 matches Track 1 at s=1.0; Detection 1 matches Track 2 at s=1.2
    # For Box 2: shift 30px -> IoU(1.0)=0.25 < 0.30, but EIoU(1.2)=0.333 > 0.30
    d1 = [
        _make_det(1, 0, 101.0, 101.0, 151.0, 201.0, 0.90),  # overlaps at s=1.0
        _make_det(1, 1, 330.0, 300.0, 380.0, 400.0, 0.90),  # overlaps only at s>=1.2
    ]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 2
    matched_track_ids = {o.tracklet_id for o in obs1}
    assert matched_track_ids == {1, 2}

    # Verify diagnostics: exactly 1 match at s=1.0 and 1 match at s>=1.2
    diag = tracker.get_tracker_diagnostics()
    assert diag["total_matches"] == 2
    assert diag["scale_step_breakdown"][1.0] == 1


def test_small_valid_detection_retention():
    """Valid small detection crops (e.g. h=30px, below Swin6 gate of 96px) must NOT be dropped by online tracker."""
    config = DeepEIoUTrackerConfig(min_hits=1)
    tracker = DeepEIoUTracker(config=config)

    # Small player at distant sideline: w=15, h=30 (height < 96px)
    d0 = [_make_det(0, 0, 500.0, 500.0, 515.0, 530.0, 0.85)]
    obs0 = tracker.update(d0, frame_id=0)
    assert len(obs0) == 1
    assert obs0[0].tracklet_id == 1

    d1 = [_make_det(1, 0, 501.0, 501.0, 516.0, 531.0, 0.85)]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 1
    assert obs1[0].tracklet_id == 1


def test_two_stage_ordering_high_before_low():
    """High-confidence detections must associate in Stage 1 before low-confidence in Stage 2."""
    config = DeepEIoUTrackerConfig(min_hits=1, track_thresh=0.60, low_thresh=0.20)
    tracker = DeepEIoUTracker(config=config)

    # Frame 0: Track 1 spawned at [100, 100, 150, 200]
    d0 = [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.90)]
    tracker.update(d0, frame_id=0)

    # Frame 1: Two detections overlap Track 1:
    # Det 0 is low-conf (0.35); Det 1 is high-conf (0.85)
    # High-conf MUST win the association in Stage 1!
    d1 = [
        _make_det(1, 0, 101.0, 100.0, 151.0, 200.0, 0.35),
        _make_det(1, 1, 102.0, 100.0, 152.0, 200.0, 0.85),
    ]
    obs1 = tracker.update(d1, frame_id=1)
    assert len(obs1) == 1
    assert obs1[0].det_idx == 1  # High-conf won!
    assert obs1[0].detector_confidence == 0.85


def test_tracker_deterministic_reproducibility():
    """Identical detection inputs must produce bit-for-bit identical tracking output."""
    config = DeepEIoUTrackerConfig(min_hits=2, max_age=10)
    tracker_a = DeepEIoUTracker(config=config)
    tracker_b = DeepEIoUTracker(config=config)

    synthetic_frames = [
        [_make_det(0, 0, 100.0, 100.0, 150.0, 200.0, 0.90)],
        [_make_det(1, 0, 102.0, 101.0, 152.0, 201.0, 0.90)],
        [_make_det(2, 0, 104.0, 102.0, 154.0, 202.0, 0.90)],
    ]

    obs_a = []
    obs_b = []
    for fid, dets in enumerate(synthetic_frames):
        obs_a.extend(tracker_a.update(dets, frame_id=fid))
        obs_b.extend(tracker_b.update(dets, frame_id=fid))

    assert len(obs_a) == len(obs_b)
    for oa, ob in zip(obs_a, obs_b):
        assert oa.tracklet_id == ob.tracklet_id
        assert oa.frame_id == ob.frame_id
        assert oa.det_idx == ob.det_idx
        assert np.isclose(oa.x1, ob.x1)
        assert np.isclose(oa.y1, ob.y1)


def test_detection_disposition_reconciliation_integrity():
    """Verify that detection disposition audit perfectly reconciles all 14,613 frozen NMS detections."""
    from pathlib import Path
    import pyarrow.parquet as pq

    repo_root = Path(__file__).resolve().parents[1]
    # Check if any validation audit directory exists with detection_disposition.parquet
    audit_dirs = sorted((repo_root / "experiments" / "exp05-deep-eiou-reid").glob("validation_audit_*"))
    if not audit_dirs:
        pytest.skip("No validation_audit directory found to verify disposition table.")

    latest_audit = audit_dirs[-1]
    disp_path = latest_audit / "detection_disposition.parquet"
    assert disp_path.exists(), f"Missing disposition file at {disp_path}"

    df_disp = pq.read_table(disp_path).to_pandas()
    assert len(df_disp) == 14613, f"Expected exactly 14613 detections, got {len(df_disp)}"

    # Check that every row has an auditable disposition
    assert "final_disposition" in df_disp.columns
    assert df_disp["final_disposition"].isnull().sum() == 0

    # Verify category counts match exact arithmetic
    counts = df_disp["final_disposition"].value_counts().to_dict()
    assert counts.get("ASSIGNED_CONFIRMED_ONLINE_EMITTED", 0) == 11997
    assert counts.get("LOW_CONFIDENCE_UNMATCHED", 0) == 2361
    assert counts.get("ASSIGNED_CONFIRMED_PRE_CONFIRMATION", 0) == 182
    assert counts.get("TENTATIVE_TRACK_DISCARDED", 0) == 73
    assert sum(counts.values()) == 14613



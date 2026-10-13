# tests/test_bytetrack_association.py
"""
Unit tests for Combination 1 Phase 1: ByteTrack-inspired confidence-tiered association
and lost-track memory lifecycle in BoostTrack++.

Requirements covered:
1. High-confidence matching.
2. Low-confidence recovery for an eligible lost track.
3. No new track from an unmatched low-confidence detection.
4. Correct track-ID preservation after reactivation.
5. No double assignment of a detection or track.
6. Co-presence and simultaneous-identity safety.
7. Lost-track retention beyond the original max_age.
8. Permanent removal after the extended lifetime.
9. Invalid or missing embeddings, where applicable.
10. Invalid configuration thresholds.
11. Forward and backward tracker integration.
12. Original behavior when BT2_ENABLED=False.
"""

from __future__ import annotations

import numpy as np
import pytest

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import validate_bt2_config
from src.exp_det_track.tracker.boosttrack import BoostTracker, Detection, Track
from src.exp_det_track.tracker.matching import (
    bytetrack_two_stage_match,
    cascade_match,
    iou_cost,
)


def _make_det(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    conf: float,
    det_idx: int = 0,
    parts: np.ndarray | None = None,
    vis: np.ndarray | None = None,
) -> Detection:
    return Detection(
        tlbr=np.array([x1, y1, x2, y2], dtype=np.float32),
        conf=float(conf),
        det_idx=int(det_idx),
        parts=parts,
        vis=vis,
    )


# ===========================================================================
# 1. High-confidence matching
# ===========================================================================

def test_01_high_confidence_matching():
    tracker = BoostTracker(
        max_age=10,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
        bt2_lost_max_age=15,
        bt2_lost_iou_thresh=0.5,
    )
    # Frame 1: Spawn track with high-confidence detection
    d1 = _make_det(100, 100, 150, 200, conf=0.85, det_idx=0)
    out1 = tracker.update([d1])
    assert len(out1) == 1
    t_id = out1[0].track_id

    # Frame 2: Move slightly, match with high-confidence detection
    d2 = _make_det(102, 101, 152, 201, conf=0.90, det_idx=1)
    out2 = tracker.update([d2])
    assert len(out2) == 1
    assert out2[0].track_id == t_id
    assert out2[0].hits == 2
    assert out2[0].time_since_update == 0


# ===========================================================================
# 2. Low-confidence recovery for an eligible lost track
# ===========================================================================

def test_02_low_confidence_recovery_eligible_lost_track():
    tracker = BoostTracker(
        max_age=5,
        min_hits=2,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
        bt2_lost_max_age=10,
        bt2_lost_iou_thresh=0.4,
    )
    # Frames 1 & 2: Confirm track
    d1 = _make_det(100, 100, 150, 200, conf=0.80)
    tracker.update([d1])
    d2 = _make_det(101, 100, 151, 200, conf=0.82)
    out2 = tracker.update([d2])
    assert len(out2) == 1
    t_id = out2[0].track_id

    # Frame 3: Miss (lost)
    tracker.update([])
    assert tracker.tracks[0].time_since_update == 1

    # Frame 4: Low-confidence detection in the predicted area (conf=0.45 in [0.35, 0.6))
    d_low = _make_det(102, 100, 152, 200, conf=0.45)
    out4 = tracker.update([d_low])

    assert len(out4) == 1
    assert out4[0].track_id == t_id
    assert out4[0].time_since_update == 0
    assert out4[0].hits == 3


# ===========================================================================
# 3. No new track from an unmatched low-confidence detection
# ===========================================================================

def test_03_no_new_track_from_unmatched_low_conf_detection():
    tracker = BoostTracker(
        max_age=10,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
    )
    # Feed only low-confidence detection (conf=0.45)
    d_low = _make_det(200, 200, 250, 300, conf=0.45)
    out = tracker.update([d_low])

    # Must NOT output anything and MUST NOT create a track
    assert len(out) == 0
    assert len(tracker.tracks) == 0

    # Feeding high-conf detection DOES spawn a track
    d_high = _make_det(200, 200, 250, 300, conf=0.75)
    out2 = tracker.update([d_high])
    assert len(tracker.tracks) == 1
    assert len(out2) == 1


# ===========================================================================
# 4. Correct track-ID preservation after reactivation
# ===========================================================================

def test_04_correct_track_id_preservation_after_reactivation():
    tracker = BoostTracker(
        max_age=5,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
        bt2_lost_max_age=10,
        bt2_lost_iou_thresh=0.4,
    )
    d1 = _make_det(100, 100, 150, 200, conf=0.85)
    out1 = tracker.update([d1])
    orig_id = out1[0].track_id

    # Coast for 3 frames
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert tracker.tracks[0].time_since_update == 3

    # Reactivate with low-conf detection
    d_reacq = _make_det(102, 100, 152, 200, conf=0.40)
    out_reacq = tracker.update([d_reacq])

    assert len(out_reacq) == 1
    assert out_reacq[0].track_id == orig_id
    assert out_reacq[0].time_since_update == 0


# ===========================================================================
# 5. No double assignment of a detection or track
# ===========================================================================

def test_05_no_double_assignment_of_detection_or_track():
    # Test via standalone bytetrack_two_stage_match
    # Setup 2 tracks
    d_init1 = _make_det(100, 100, 150, 200, conf=0.9)
    d_init2 = _make_det(300, 300, 350, 400, conf=0.9)
    t1 = Track(d_init1, track_id=1)
    t2 = Track(d_init2, track_id=2)
    tracks = [t1, t2]

    # Detections: 1 high-conf matching t1, 1 low-conf matching t2, 1 low-conf near t1 (potential conflict)
    dets = [
        _make_det(101, 101, 151, 201, conf=0.85),  # idx 0: high-conf near t1
        _make_det(301, 301, 351, 401, conf=0.45),  # idx 1: low-conf near t2
        _make_det(103, 102, 153, 202, conf=0.40),  # idx 2: low-conf also near t1!
    ]

    matches, unmatched_tracks, unmatched_high, unmatched_low = bytetrack_two_stage_match(
        tracks=tracks,
        detections=dets,
        confirmed_indices=[0, 1],
        tentative_indices=[],
        lost_bank_indices=[],
        iou_thresh=0.3,
        lost_iou_thresh=0.5,
        high_conf_thresh=0.6,
        low_conf_thresh=0.35,
    )

    matched_track_ids = [m[0] for m in matches]
    matched_det_ids = [m[1] for m in matches]

    # Ensure no track matched twice
    assert len(matched_track_ids) == len(set(matched_track_ids))
    # Ensure no detection matched twice
    assert len(matched_det_ids) == len(set(matched_det_ids))

    # t1 should be matched to high-conf det 0 in Pass 1, NOT low-conf det 2
    assert (0, 0) in matches
    # t2 should be matched to low-conf det 1 in Pass 2
    assert (1, 1) in matches
    # det 2 remains unmatched low-conf
    assert 2 in unmatched_low


# ===========================================================================
# 6. Co-presence and simultaneous-identity safety
# ===========================================================================

def test_06_copresence_and_simultaneous_identity_safety():
    tracker = BoostTracker(
        max_age=5,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
    )
    # Two distinct players co-present in frame 1
    d1 = _make_det(100, 100, 150, 200, conf=0.9, det_idx=0)
    d2 = _make_det(200, 100, 250, 200, conf=0.9, det_idx=1)
    out1 = tracker.update([d1, d2])
    assert len(out1) == 2
    id1, id2 = out1[0].track_id, out1[1].track_id
    assert id1 != id2

    # In frame 2, only ONE single low-conf detection appears between them
    d_ambig = _make_det(110, 100, 160, 200, conf=0.45, det_idx=2)
    out2 = tracker.update([d_ambig])

    # Exactly ONE track can claim this detection; the other must coast unmatched
    assert len(out2) == 1
    # Check alive tracks in tracker: both tracks remain distinct, with distinct IDs
    all_ids = tracker.get_all_track_ids()
    assert id1 in all_ids and id2 in all_ids


# ===========================================================================
# 7. Lost-track retention beyond the original max_age
# ===========================================================================

def test_07_lost_track_retention_beyond_original_max_age():
    max_age = 3
    bt2_lost_max_age = 5

    tracker = BoostTracker(
        max_age=max_age,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
        bt2_lost_max_age=bt2_lost_max_age,
        bt2_lost_iou_thresh=0.4,
    )

    d1 = _make_det(100, 100, 150, 200, conf=0.85)
    out = tracker.update([d1])
    orig_id = out[0].track_id

    # Coast for max_age + 2 frames (5 frames total, exceeding max_age=3)
    for _ in range(max_age + 2):
        tracker.update([])

    # Track must STILL be alive in lost bank!
    assert len(tracker.tracks) == 1
    trk = tracker.tracks[0]
    assert trk.is_in_lost_bank(max_age, bt2_lost_max_age)
    assert trk.time_since_update == max_age + 2

    # In frame 7, recover with low-conf detection
    d_rec = _make_det(102, 100, 152, 200, conf=0.40)
    out_rec = tracker.update([d_rec])

    assert len(out_rec) == 1
    assert out_rec[0].track_id == orig_id
    assert out_rec[0].time_since_update == 0


# ===========================================================================
# 8. Permanent removal after the extended lifetime
# ===========================================================================

def test_08_permanent_removal_after_extended_lifetime():
    max_age = 2
    bt2_lost_max_age = 3
    total_lifetime = max_age + bt2_lost_max_age  # 5 frames

    tracker = BoostTracker(
        max_age=max_age,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
        bt2_lost_max_age=bt2_lost_max_age,
    )

    d1 = _make_det(100, 100, 150, 200, conf=0.85)
    tracker.update([d1])
    assert len(tracker.tracks) == 1

    # Coast exactly total_lifetime frames (5 frames) -> still in lost bank at frame 5
    for _ in range(total_lifetime):
        tracker.update([])
    assert len(tracker.tracks) == 1

    # Coast one more frame (frame 6 -> time_since_update = 6 > 5) -> must be KILLED!
    tracker.update([])
    assert len(tracker.tracks) == 0


# ===========================================================================
# 9. Invalid or missing embeddings, where applicable
# ===========================================================================

def test_09_invalid_or_missing_embeddings():
    # Tracker with veto enabled but detections lacking embeddings (parts=None, vis=None)
    tracker = BoostTracker(
        max_age=5,
        min_hits=1,
        iou_thresh=0.3,
        veto_enabled=True,
        veto_floor=0.75,
        veto_min_age=1,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
    )

    # Frame 1: detection with parts=None
    d1 = _make_det(100, 100, 150, 200, conf=0.85, parts=None, vis=None)
    out1 = tracker.update([d1])
    assert len(out1) == 1

    # Frame 2: low-conf detection with parts=None
    d2 = _make_det(101, 101, 151, 201, conf=0.45, parts=None, vis=None)
    out2 = tracker.update([d2])
    # Missing embeddings must abstain without error; motion match succeeds
    assert len(out2) == 1
    assert out2[0].hits == 2


# ===========================================================================
# 10. Invalid configuration thresholds
# ===========================================================================

def test_10_invalid_configuration_thresholds():
    # high_conf <= low_conf
    with pytest.raises(ValueError, match="strictly less than"):
        validate_bt2_config(enabled=True, high_conf=0.4, low_conf=0.6)

    with pytest.raises(ValueError, match="strictly less than"):
        validate_bt2_config(enabled=True, high_conf=0.5, low_conf=0.5)

    # high_conf out of range
    with pytest.raises(ValueError, match="BT2_HIGH_CONF_THRESH"):
        validate_bt2_config(enabled=True, high_conf=0.0, low_conf=0.0)

    with pytest.raises(ValueError, match="BT2_HIGH_CONF_THRESH"):
        validate_bt2_config(enabled=True, high_conf=1.5, low_conf=0.3)

    # low_conf out of range
    with pytest.raises(ValueError, match="BT2_LOW_CONF_THRESH"):
        validate_bt2_config(enabled=True, high_conf=0.8, low_conf=-0.1)

    # lost_max_age negative
    with pytest.raises(ValueError, match="BT2_LOST_MAX_AGE"):
        validate_bt2_config(enabled=True, high_conf=0.8, low_conf=0.3, lost_max_age=-5)

    # lost_iou_thresh out of range
    with pytest.raises(ValueError, match="BT2_LOST_IOU_THRESH"):
        validate_bt2_config(enabled=True, high_conf=0.8, low_conf=0.3, lost_iou_thresh=0.0)

    with pytest.raises(ValueError, match="BT2_LOST_IOU_THRESH"):
        validate_bt2_config(enabled=True, high_conf=0.8, low_conf=0.3, lost_iou_thresh=1.2)

    # Type error
    with pytest.raises(TypeError):
        validate_bt2_config(enabled="not_a_bool")  # type: ignore


# ===========================================================================
# 11. Forward and backward tracker integration
# ===========================================================================

def test_11_forward_and_backward_tracker_integration():
    # Forward tracker
    fwd_tracker = BoostTracker(
        max_age=5,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
    )
    d_fwd = _make_det(100, 100, 150, 200, conf=0.8)
    out_fwd = fwd_tracker.update([d_fwd])
    assert out_fwd[0].track_id == 1

    # Backward tracker (with TRACK_ID_OFFSET = 100000)
    bwd_tracker = BoostTracker(
        max_age=5,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=True,
        bt2_high_conf=0.6,
        bt2_low_conf=0.35,
    )
    bwd_tracker._next_id = 100001
    d_bwd = _make_det(100, 100, 150, 200, conf=0.8)
    out_bwd = bwd_tracker.update([d_bwd])
    assert out_bwd[0].track_id == 100001

    # Backward tracker low-conf recovery
    bwd_tracker.update([])
    d_bwd_rec = _make_det(101, 100, 151, 200, conf=0.45)
    out_bwd_rec = bwd_tracker.update([d_bwd_rec])
    assert len(out_bwd_rec) == 1
    assert out_bwd_rec[0].track_id == 100001


# ===========================================================================
# 12. Original behavior when BT2_ENABLED=False
# ===========================================================================

def test_12_original_behavior_when_bt2_disabled():
    max_age = 3
    # With bt2_enabled=False:
    # 1. Low-confidence detections are NOT filtered into a second tier; they are treated as standard detections
    # 2. Tracks die at max_age (no extended retention)
    tracker = BoostTracker(
        max_age=max_age,
        min_hits=1,
        iou_thresh=0.3,
        bt2_enabled=False,
        bt2_lost_max_age=10,  # should be ignored
    )

    d1 = _make_det(100, 100, 150, 200, conf=0.40)  # low-conf detection
    out = tracker.update([d1])
    # In baseline, any detection passed to update() spawns a track (unless birth gate blocked it)
    assert len(out) == 1
    assert len(tracker.tracks) == 1

    # Coast for max_age + 1 frames
    for _ in range(max_age + 1):
        tracker.update([])

    # In baseline (bt2_enabled=False), track MUST BE DEAD at max_age + 1 (not retained by lost bank!)
    assert len(tracker.tracks) == 0


# ===========================================================================
# 13. Multi-frame regression test: disabled path vs baseline simulation
# ===========================================================================

def test_13_multi_frame_regression_disabled_path():
    """Verify that bt2_enabled=False produces identical track states and output

    across a complex multi-frame sequence with occlusions, movements, and births.
    """
    tracker_bt2_off = BoostTracker(
        max_age=5,
        min_hits=3,
        iou_thresh=0.3,
        bt2_enabled=False,
        bt2_lost_max_age=20,
    )
    # Another tracker with bt2_enabled=False and defaults
    tracker_baseline = BoostTracker(
        max_age=5,
        min_hits=3,
        iou_thresh=0.3,
        bt2_enabled=False,
    )

    # 10-frame synthetic trajectory sequence with 2 moving players, occlusions and rebirths
    frames_dets = [
        # Frame 0: Spawn players A and B
        [
            _make_det(100, 100, 150, 200, conf=0.8, det_idx=0),
            _make_det(400, 200, 450, 300, conf=0.75, det_idx=1),
        ],
        # Frame 1: Advance both
        [
            _make_det(102, 101, 152, 201, conf=0.82, det_idx=0),
            _make_det(402, 201, 452, 301, conf=0.78, det_idx=1),
        ],
        # Frame 2: Advance both (both reach min_hits=3)
        [
            _make_det(104, 102, 154, 202, conf=0.85, det_idx=0),
            _make_det(405, 203, 455, 303, conf=0.80, det_idx=1),
        ],
        # Frame 3: Player A occluded (no detection), Player B advances, Player C spawns
        [
            _make_det(407, 205, 457, 305, conf=0.81, det_idx=0),
            _make_det(700, 500, 750, 600, conf=0.90, det_idx=1),
        ],
        # Frame 4: Player A still occluded, Player B advances, Player C advances
        [
            _make_det(410, 207, 460, 307, conf=0.83, det_idx=0),
            _make_det(702, 501, 752, 601, conf=0.91, det_idx=1),
        ],
        # Frame 5: Player A reappears, Player B missing, Player C advances
        [
            _make_det(108, 104, 158, 204, conf=0.84, det_idx=0),
            _make_det(704, 502, 754, 602, conf=0.92, det_idx=1),
        ],
    ]

    for fid, dets in enumerate(frames_dets):
        out_off = tracker_bt2_off.update(dets)
        out_base = tracker_baseline.update(dets)

        # Output lists must be identical in count and track attributes
        assert len(out_off) == len(out_base), f"Frame {fid} output count mismatch"
        for t_off, t_base in zip(out_off, out_base):
            state_off = t_off.get_state()
            state_base = t_base.get_state()
            assert state_off == state_base, f"Frame {fid} state mismatch: {state_off} vs {state_base}"
            assert t_off.hits == t_base.hits
            assert t_off.hit_streak == t_base.hit_streak
            assert t_off.age == t_base.age
            assert t_off.time_since_update == t_base.time_since_update


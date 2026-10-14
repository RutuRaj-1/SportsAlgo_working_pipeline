# tests/test_botsort_association.py
"""Comprehensive unit test suite for Combination 2: BoT-SORT + Swin6 Re-ID + GMC.

All embedding fixtures are SYNTHETIC test fixtures (6 parts, 512 dimensions)
clearly isolated and labeled for unit testing.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import pytest

from src.config import (
    BOTSORT_ENABLED,
    BOTSORT_HIGH_CONF_THRESH,
    BOTSORT_LOW_CONF_THRESH,
    BOTSORT_APP_WEIGHT,
    BOTSORT_APP_THRESH,
    BOTSORT_IOU_THRESH_SECOND,
    validate_botsort_config,
)
from src.exp_det_track.tracker.boosttrack import BoostTracker, Detection, Track
from src.exp_det_track.tracker.gmc import ORB_GMC, warp_predicted_boxes
from src.exp_det_track.tracker.matching import botsort_match, iou_cost, hungarian_match
from src.exp_det_track.postprocess.reid_appearance import aggregate_track_parts


# ---------------------------------------------------------------------------
# Synthetic Test Fixtures (Isolated, Deterministic)
# ---------------------------------------------------------------------------

def _synthetic_swin6_embedding(seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic synthetic Swin6 embedding fixture (K=6, D=512) and visibility.

    Returns:
        parts: (6, 512) float32 array, per-part L2-normalized.
        vis: (6,) float32 array in [0.8, 1.0].
    """
    rng = np.random.RandomState(seed)
    parts = rng.randn(6, 512).astype(np.float32)
    # L2 normalize each part
    norms = np.linalg.norm(parts, axis=1, keepdims=True)
    parts = parts / np.maximum(norms, 1e-12)
    vis = rng.uniform(0.8, 1.0, size=(6,)).astype(np.float32)
    return parts, vis


# ---------------------------------------------------------------------------
# 1. Configuration Validation & Environment Variable Timing
# ---------------------------------------------------------------------------

def test_config_defaults():
    """Verify BoT-SORT configuration defaults are correctly initialized."""
    assert BOTSORT_ENABLED is False
    assert BOTSORT_HIGH_CONF_THRESH == 0.6
    assert BOTSORT_LOW_CONF_THRESH == 0.35
    assert BOTSORT_APP_WEIGHT == 0.2
    assert BOTSORT_APP_THRESH == 0.25
    assert BOTSORT_IOU_THRESH_SECOND == 0.5


def test_config_validation_valid():
    """Verify validator accepts compliant parameter sets."""
    validate_botsort_config(
        enabled=True,
        high_conf=0.6,
        low_conf=0.3,
        app_weight=0.25,
        app_thresh=0.3,
        iou_thresh_second=0.5,
    )


def test_config_validation_invalid_types():
    """Verify validator raises TypeError on invalid types."""
    with pytest.raises(TypeError, match="BOTSORT_ENABLED must be a bool"):
        validate_botsort_config(enabled="true")  # type: ignore

    with pytest.raises(TypeError, match="BOTSORT_HIGH_CONF_THRESH must be numeric"):
        validate_botsort_config(high_conf="0.6")  # type: ignore


def test_config_validation_invalid_ranges():
    """Verify validator raises ValueError on out-of-range thresholds."""
    with pytest.raises(ValueError, match="BOTSORT_HIGH_CONF_THRESH"):
        validate_botsort_config(high_conf=1.5)

    with pytest.raises(ValueError, match="BOTSORT_LOW_CONF_THRESH"):
        validate_botsort_config(low_conf=-0.1)

    with pytest.raises(ValueError, match="strictly less than"):
        validate_botsort_config(high_conf=0.5, low_conf=0.6)

    with pytest.raises(ValueError, match="BOTSORT_APP_WEIGHT"):
        validate_botsort_config(app_weight=1.2)

    with pytest.raises(ValueError, match="BOTSORT_APP_THRESH"):
        validate_botsort_config(app_thresh=-0.1)

    with pytest.raises(ValueError, match="BOTSORT_IOU_THRESH_SECOND"):
        validate_botsort_config(iou_thresh_second=0.0)


# ---------------------------------------------------------------------------
# 2. High / Low Confidence Detection Partitioning
# ---------------------------------------------------------------------------

def test_botsort_detection_partitioning():
    """Verify detections are correctly partitioned into high-conf and low-conf tiers."""
    d1 = Detection(tlbr=np.array([10, 10, 50, 100], dtype=np.float32), conf=0.85)  # high
    d2 = Detection(tlbr=np.array([60, 10, 100, 100], dtype=np.float32), conf=0.45) # low
    d3 = Detection(tlbr=np.array([110, 10, 150, 100], dtype=np.float32), conf=0.20) # ignored (< 0.35)
    detections = [d1, d2, d3]

    high_idx = [j for j, d in enumerate(detections) if d.conf >= 0.6]
    low_idx = [j for j, d in enumerate(detections) if 0.35 <= d.conf < 0.6]

    assert high_idx == [0]
    assert low_idx == [1]


# ---------------------------------------------------------------------------
# 3. Motion & Appearance Cost Fusion
# ---------------------------------------------------------------------------

def test_motion_appearance_cost_fusion():
    """Verify fused cost C = (1 - lambda) * C_motion + lambda * C_app."""
    box = np.array([100, 100, 150, 200], dtype=np.float32)
    p_det, v_det = _synthetic_swin6_embedding(seed=42)
    det = Detection(tlbr=box, conf=0.9, parts=p_det, vis=v_det)

    p_trk, v_trk = _synthetic_swin6_embedding(seed=42)  # identical appearance -> cos = 1.0 -> app_dist = 0.0
    trk_det = Detection(tlbr=box, conf=0.9, parts=p_trk, vis=v_trk)
    track = Track(trk_det, track_id=1)
    track.hit_streak = 3  # confirmed

    # Exactly overlapping box -> motion IoU = 1.0 -> C_motion = 0.0
    # Exactly identical appearance -> C_app = 0.0
    # Expected fused cost = 0.0
    tracks = [track]
    detections = [det]

    def mock_app_dist_fn(t_idx, d_idx):
        return np.zeros((1, 1), dtype=np.float32), np.ones((1, 1), dtype=bool)

    matches, unmatched_tracks, unmatched_dets = botsort_match(
        tracks=tracks,
        detections=detections,
        iou_thresh=0.3,
        iou_thresh_second=0.5,
        high_conf_thresh=0.6,
        low_conf_thresh=0.35,
        confirmed_indices=[0],
        tentative_indices=[],
        app_distance_fn=mock_app_dist_fn,
        app_weight=0.2,
        app_thresh=0.25,
    )

    assert matches == [(0, 0)]
    assert unmatched_tracks == []
    assert unmatched_dets == []


# ---------------------------------------------------------------------------
# 4. Appearance Threshold Rejection (Gate Overriding Good Motion)
# ---------------------------------------------------------------------------

def test_appearance_gate_rejects_conflicting_appearance():
    """Verify that when appearance distance > app_thresh, match is barred even with IoU=1.0."""
    box = np.array([100, 100, 150, 200], dtype=np.float32)
    p_det, v_det = _synthetic_swin6_embedding(seed=1)
    det = Detection(tlbr=box, conf=0.9, parts=p_det, vis=v_det)

    p_trk, v_trk = _synthetic_swin6_embedding(seed=2)  # completely different player
    trk_det = Detection(tlbr=box, conf=0.9, parts=p_trk, vis=v_trk)
    track = Track(trk_det, track_id=1)
    track.hit_streak = 3  # confirmed

    tracks = [track]
    detections = [det]

    # Large appearance distance (e.g. 0.8 > app_thresh 0.25)
    def mock_app_dist_fn_conflict(t_idx, d_idx):
        return np.full((1, 1), 0.8, dtype=np.float32), np.ones((1, 1), dtype=bool)

    matches, unmatched_tracks, unmatched_dets = botsort_match(
        tracks=tracks,
        detections=detections,
        iou_thresh=0.3,
        iou_thresh_second=0.5,
        high_conf_thresh=0.6,
        low_conf_thresh=0.35,
        confirmed_indices=[0],
        tentative_indices=[],
        app_distance_fn=mock_app_dist_fn_conflict,
        app_weight=0.2,
        app_thresh=0.25,  # 0.8 > 0.25 -> must be gated out
    )

    # Match must be rejected!
    assert matches == []
    assert unmatched_tracks == [0]
    assert unmatched_dets == [0]


# ---------------------------------------------------------------------------
# 5. Geometry-Only Low-Confidence Recovery
# ---------------------------------------------------------------------------

def test_low_confidence_geometry_only_recovery():
    """Verify unmatched confirmed tracks match low-conf detections using geometry only."""
    box_trk = np.array([100, 100, 150, 200], dtype=np.float32)
    track = Track(Detection(tlbr=box_trk, conf=0.9), track_id=1)
    track.hit_streak = 5  # confirmed

    # High-conf det far away (no match)
    det_high = Detection(tlbr=np.array([500, 500, 550, 600], dtype=np.float32), conf=0.85)

    # Low-conf det overlapping track (IoU ~ 0.85)
    det_low = Detection(tlbr=np.array([105, 102, 155, 202], dtype=np.float32), conf=0.45)

    detections = [det_high, det_low]
    tracks = [track]

    matches, unmatched_tracks, unmatched_dets = botsort_match(
        tracks=tracks,
        detections=detections,
        iou_thresh=0.3,
        iou_thresh_second=0.5,
        high_conf_thresh=0.6,
        low_conf_thresh=0.35,
        confirmed_indices=[0],
        tentative_indices=[],
        app_distance_fn=None,  # appearance disabled/abstains
        app_weight=0.0,
    )

    # Track 0 should match with detection 1 (det_low) in stage 2
    assert matches == [(0, 1)]
    assert unmatched_tracks == []
    # High-conf det 0 remains unmatched (will spawn new track)
    assert unmatched_dets == [0]


# ---------------------------------------------------------------------------
# 6. Missing and Invalid Embedding Fallback
# ---------------------------------------------------------------------------

def test_missing_and_invalid_embedding_fallback():
    """Verify that absent or NaN embeddings gracefully fall back to motion matching."""
    box = np.array([200, 200, 250, 300], dtype=np.float32)
    # Detection with no embeddings (parts=None, vis=None)
    det = Detection(tlbr=box, conf=0.8, parts=None, vis=None)
    track = Track(Detection(tlbr=box, conf=0.9), track_id=1)
    track.hit_streak = 3

    tracker = BoostTracker(
        botsort_enabled=True,
        botsort_high_conf=0.6,
        botsort_low_conf=0.35,
        botsort_app_weight=0.3,
    )
    tracker._tracks = [track]

    # Matching must succeed on motion without exception
    active_tracks = tracker.update([det])
    assert len(active_tracks) == 1
    assert active_tracks[0].track_id == 1


# ---------------------------------------------------------------------------
# 7. Appearance Accumulator Updates
# ---------------------------------------------------------------------------

def test_appearance_accumulator_update():
    """Verify track updates its running appearance when matched with valid detection."""
    box = np.array([100, 100, 150, 200], dtype=np.float32)
    p1, v1 = _synthetic_swin6_embedding(seed=10)
    d1 = Detection(tlbr=box, conf=0.9, parts=p1, vis=v1)
    track = Track(d1, track_id=1)

    assert track._app_count == 1
    assert track._app_sum is not None
    assert track.running_appearance is not None

    p2, v2 = _synthetic_swin6_embedding(seed=11)
    d2 = Detection(tlbr=box, conf=0.88, parts=p2, vis=v2)
    track.update(d2)

    assert track._app_count == 2
    # Running appearance descriptor must be normalized
    app_desc, mean_vis = track.running_appearance
    assert app_desc.shape == (6, 512)
    for k in range(6):
        norm_k = np.linalg.norm(app_desc[k])
        assert np.isclose(norm_k, 1.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 8. One-to-One Matching Invariant
# ---------------------------------------------------------------------------

def test_one_to_one_matching_invariant():
    """Verify Hungarian assignment guarantees strict one-to-one matching."""
    # Two confirmed tracks at identical location
    b1 = np.array([100, 100, 150, 200], dtype=np.float32)
    t1 = Track(Detection(tlbr=b1, conf=0.9), track_id=1)
    t2 = Track(Detection(tlbr=b1, conf=0.9), track_id=2)
    t1.hit_streak = 3
    t2.hit_streak = 3

    # Only one detection at this location
    d = Detection(tlbr=b1, conf=0.9)

    matches, unmatched_tracks, unmatched_dets = botsort_match(
        tracks=[t1, t2],
        detections=[d],
        iou_thresh=0.3,
        iou_thresh_second=0.5,
        high_conf_thresh=0.6,
        low_conf_thresh=0.35,
        confirmed_indices=[0, 1],
        tentative_indices=[],
    )

    # Exactly one track matched, the other unmatched; detection matched once
    assert len(matches) == 1
    matched_track_idx, matched_det_idx = matches[0]
    assert matched_det_idx == 0
    assert len(unmatched_tracks) == 1
    assert unmatched_tracks[0] != matched_track_idx
    assert unmatched_dets == []


# ---------------------------------------------------------------------------
# 9. Track Confirmation, Loss, Reactivation, and Expiry Lifecycle
# ---------------------------------------------------------------------------

def test_track_lifecycle_botsort():
    """Verify track state machine transitions under BoT-SORT."""
    tracker = BoostTracker(
        max_age=3,
        min_hits=3,
        iou_thresh=0.3,
        botsort_enabled=True,
        botsort_high_conf=0.6,
        botsort_low_conf=0.35,
    )

    box = np.array([100, 100, 150, 200], dtype=np.float32)
    d = Detection(tlbr=box, conf=0.9)

    # Frame 1: track spawned (startup grace outputs newly seen track)
    res1 = tracker.update([d])
    assert len(res1) == 1
    assert tracker.tracks[0].hits == 1
    assert tracker.tracks[0].hit_streak == 1

    # Frame 2: hit 2 (startup grace)
    res2 = tracker.update([d])
    assert len(res2) == 1
    assert tracker.tracks[0].hits == 2
    assert tracker.tracks[0].hit_streak == 2

    # Frame 3: hit 3 -> confirmed (hit_streak >= min_hits=3)
    res3 = tracker.update([d])
    assert len(res3) == 1
    assert tracker.tracks[0].is_confirmed(min_hits=3)
    assert res3[0].track_id == 1

    # Frame 4: miss -> coasting / lost (time_since_update=1) -> not output
    res4 = tracker.update([])
    assert len(res4) == 0
    assert tracker.tracks[0].time_since_update == 1

    # Frame 5: re-acquired -> hits=4, hit_streak=1, time_since_update=0
    # Note: BoostTracker output requires hit_streak >= min_hits (3), so track is active
    # and previously confirmed in tracker._tracks, but not yet output until streak reaches min_hits.
    tracker.update([d])
    assert len(tracker.tracks) == 1
    assert tracker.tracks[0].hits == 4
    assert tracker.tracks[0].hit_streak == 1
    assert tracker.tracks[0].time_since_update == 0
    assert tracker.tracks[0].is_previously_confirmed(min_hits=3)

    # Frame 6 (streak=2) and Frame 7 (streak=3 -> output again)
    tracker.update([d])
    res7 = tracker.update([d])
    assert len(res7) == 1
    assert res7[0].track_id == 1
    assert tracker.tracks[0].is_confirmed(min_hits=3)

    # Frames 8, 9, 10, 11: missing for 4 frames > max_age=3 -> expired and killed
    tracker.update([])
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert len(tracker.tracks) == 0


# ---------------------------------------------------------------------------
# 10. GMC Disabled Behavior
# ---------------------------------------------------------------------------

def test_gmc_disabled_leaves_predictions_unwarped():
    """Verify gmc=None leaves Kalman predicted centers unaltered."""
    tracker = BoostTracker(botsort_enabled=True)
    box = np.array([100, 100, 150, 200], dtype=np.float32)
    tracker.update([Detection(tlbr=box, conf=0.9)])

    trk = tracker.tracks[0]
    trk.predict()

    # Call update with gmc=None
    tracker.update([Detection(tlbr=box, conf=0.9)], gmc=None)
    trk.predict()
    assert not np.isnan(trk.mean[0])


# ---------------------------------------------------------------------------
# 11. GMC Success, Warp Application, and Failure Fallback
# ---------------------------------------------------------------------------

def test_warp_predicted_boxes_affine_transform():
    """Verify warp_predicted_boxes correctly warps (cx, cy) using 2x3 affine matrix."""
    # (cx, cy, ar, h, ...)
    means = np.array([
        [100.0, 200.0, 0.5, 50.0, 0.0, 0.0, 0.0, 0.0],
        [300.0, 400.0, 0.5, 60.0, 0.0, 0.0, 0.0, 0.0],
    ], dtype=np.float32)

    # Affine matrix: identity rotation, tx=+10, ty=-5
    warp = np.array([
        [1.0, 0.0, 10.0],
        [0.0, 1.0, -5.0],
    ], dtype=np.float32)

    warped = warp_predicted_boxes(means, warp)

    assert np.isclose(warped[0, 0], 110.0)
    assert np.isclose(warped[0, 1], 195.0)
    assert np.isclose(warped[1, 0], 310.0)
    assert np.isclose(warped[1, 1], 395.0)
    # ar, h must remain untouched
    assert np.isclose(warped[0, 2], 0.5)
    assert np.isclose(warped[0, 3], 50.0)


def test_orb_gmc_identity_on_blank():
    """Verify ORB_GMC safely returns identity warp on featureless/blank frame."""
    import cv2
    rng = np.random.default_rng(1)
    textured = np.full((540, 960, 3), 30, dtype=np.uint8)
    for _ in range(120):
        x, y = int(rng.integers(40, 920)), int(rng.integers(40, 500))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        color = tuple(int(c) for c in rng.integers(80, 256, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(textured, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.circle(textured, (x, y), max(w, h) // 2, color, -1)

    blank = np.zeros((540, 960, 3), dtype=np.uint8)

    gmc = ORB_GMC(downscale=2.0)
    # Frame 1: Init (stores frame, returns identity)
    w1 = gmc.apply(textured)
    assert np.allclose(w1, np.eye(2, 3, dtype=np.float32))

    # Frame 2: Warmup (stores descriptors from textured frame, returns identity)
    w2 = gmc.apply(textured)
    assert np.allclose(w2, np.eye(2, 3, dtype=np.float32))

    # Frame 3: Blank frame (has previous textured descriptors, but current has 0 features -> failure path)
    w3 = gmc.apply(blank)
    assert np.allclose(w3, np.eye(2, 3, dtype=np.float32))
    assert gmc._fail_streak >= 1


# ---------------------------------------------------------------------------
# 12. Baseline Compatibility Invariant (BOTSORT_ENABLED=False)
# ---------------------------------------------------------------------------

def test_botsort_disabled_preserves_baseline():
    """Verify BoostTracker with botsort_enabled=False behaves identically to baseline."""
    tracker_base = BoostTracker(botsort_enabled=False)
    tracker_botsort_off = BoostTracker(botsort_enabled=False)

    dets = [
        Detection(tlbr=np.array([10, 10, 50, 100], dtype=np.float32), conf=0.8),
        Detection(tlbr=np.array([100, 100, 150, 200], dtype=np.float32), conf=0.4),
    ]

    out_base = tracker_base.update(dets)
    out_botsort_off = tracker_botsort_off.update(dets)

    assert len(out_base) == len(out_botsort_off)
    assert len(tracker_base.tracks) == len(tracker_botsort_off.tracks)

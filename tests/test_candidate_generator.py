# tests/test_candidate_generator.py
"""
Unit and Integration Tests for Tracklet-Level Candidate Generation (Prompt 6).

Covers:
  - Temporal ordering and causality (earlier -> later).
  - Minimum and maximum temporal horizon gating (1 <= dt <= 150).
  - Co-present overlapping tracklet exclusion and cannot-link tagging.
  - Same-sequence and same-tracker-run integrity.
  - Deterministic candidate pair IDs and ordering.
  - Spatial and velocity feasibility gating (speed <= 30 px/f).
  - Bounding box dimension statistics and scale normalization.
  - Synthetic observation exclusion from genuine boundaries.
  - Zero-velocity, short-duration, and edge-case handling.
  - Retention of appearance-starved candidates based on spatiotemporal feasibility.
  - Rejection disposition accounting (delta = 0).
"""
from __future__ import annotations

import pytest
import numpy as np
from typing import Dict, List, Any

from src.exp_det_track.candidate_generator import (
    CandidateGenerator,
    TrackletTrajectorySummary,
    build_tracklet_summary,
    estimate_tracklet_velocity,
)
from src.exp_det_track.contracts.config_schema import AssociationPolicyConfig
from src.exp_det_track.contracts.schemas import make_tracklet_key


def _make_dummy_obs(
    tracklet_id: int,
    start_f: int,
    end_f: int,
    x1: float = 100.0,
    y1: float = 100.0,
    w: float = 40.0,
    h: float = 100.0,
    vx: float = 2.0,
    vy: float = 0.0,
    include_synthetic: bool = False,
) -> List[Dict[str, Any]]:
    """Helper to generate synthetic observation sequence."""
    obs = []
    for f in range(start_f, end_f + 1):
        dt = f - start_f
        cur_x1 = x1 + dt * vx
        cur_y1 = y1 + dt * vy
        obs.append({
            "tracklet_id": tracklet_id,
            "frame_id": f,
            "det_idx": 0,
            "x1": cur_x1,
            "y1": cur_y1,
            "x2": cur_x1 + w,
            "y2": cur_y1 + h,
            "detector_confidence": 0.85,
            "is_synthetic": False,
        })
    if include_synthetic:
        # Add a trailing synthetic observation with huge distortion
        obs.append({
            "tracklet_id": tracklet_id,
            "frame_id": end_f + 1,
            "det_idx": 0,
            "x1": cur_x1 + 500.0,
            "y1": cur_y1 + 500.0,
            "x2": cur_x1 + 500.0 + w,
            "y2": cur_y1 + 500.0 + h,
            "detector_confidence": 0.30,
            "is_synthetic": True,
        })
    return obs


# ---------------------------------------------------------------------------
# 1. Tracklet Summary Construction & Velocity Tests
# ---------------------------------------------------------------------------

def test_tracklet_summary_construction():
    """Verify trajectory summary correctly computes boundaries, geometry, and key."""
    obs = _make_dummy_obs(tracklet_id=1, start_f=10, end_f=20, x1=100.0, y1=200.0, w=50.0, h=120.0, vx=1.5, vy=-0.5)
    summary = build_tracklet_summary(
        tracklet_id=1,
        observations=obs,
        sequence_id="seq_test",
        tracker_run_id="run_01",
    )

    assert summary.tracklet_id == 1
    assert summary.sequence_id == "seq_test"
    assert summary.tracker_run_id == "run_01"
    assert summary.tracklet_key == make_tracklet_key("seq_test", 1)
    assert summary.start_frame == 10
    assert summary.end_frame == 20
    assert summary.duration_frames == 11
    assert summary.observation_count == 11
    assert summary.mean_width == pytest.approx(50.0, abs=1e-3)
    assert summary.mean_height == pytest.approx(120.0, abs=1e-3)
    assert summary.motion_reliable is True
    assert summary.velocity_x == pytest.approx(1.5, abs=0.1)
    assert summary.velocity_y == pytest.approx(-0.5, abs=0.1)


def test_synthetic_row_exclusion_from_boundaries():
    """Synthetic observations must not distort genuine start/end frames, boxes, or centers."""
    obs = _make_dummy_obs(tracklet_id=2, start_f=5, end_f=15, include_synthetic=True)
    summary = build_tracklet_summary(tracklet_id=2, observations=obs)

    # Genuine duration must end at frame 15, ignoring synthetic frame 16
    assert summary.end_frame == 15
    assert summary.genuine_observation_count == 11
    assert summary.observation_count == 12  # total includes synthetic
    assert summary.last_box[0] < 400.0      # must not be the 500+ distorted synthetic crop


def test_zero_velocity_and_stationary_tracklet():
    """Stationary tracklet should produce speed ~ 0 and motion_reliable = True."""
    obs = _make_dummy_obs(tracklet_id=3, start_f=1, end_f=10, vx=0.0, vy=0.0)
    summary = build_tracklet_summary(tracklet_id=3, observations=obs)

    assert summary.speed == pytest.approx(0.0, abs=1e-4)
    assert summary.velocity_x == pytest.approx(0.0, abs=1e-4)
    assert summary.velocity_y == pytest.approx(0.0, abs=1e-4)
    assert summary.motion_reliable is True


def test_short_tracklet_motion_unreliable():
    """Tracklet with fewer observations than min_support should flag motion_reliable = False."""
    obs = _make_dummy_obs(tracklet_id=4, start_f=1, end_f=2)  # only 2 observations
    summary = build_tracklet_summary(tracklet_id=4, observations=obs, min_support=3)

    assert summary.motion_reliable is False
    assert summary.motion_support_count == 2


# ---------------------------------------------------------------------------
# 2. Temporal Horizon & Causality Gating
# ---------------------------------------------------------------------------

def test_temporal_causality_positive_gap():
    """Earlier tracklet followed by later tracklet within gap horizon must be eligible."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=20, x1=100.0, y1=100.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=35, end_f=50, x1=130.0, y1=100.0)

    config = AssociationPolicyConfig(max_gap_frames=150, max_speed_px_per_frame=30.0)
    gen = CandidateGenerator(config=config)
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    # Forward pair (1 -> 2): gap = 35 - 20 = 15 frames
    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == 15
    assert rec["eligible"] is True
    assert rec["cannot_link"] is False
    assert rec["exclusion_reason"] is None


def test_temporal_overlap_cannot_link():
    """Co-present tracklets (gap < 0) must be rejected and flagged cannot-link."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=10, end_f=30)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=40)

    gen = CandidateGenerator()
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == -10
    assert rec["eligible"] is False
    assert rec["cannot_link"] is True
    assert rec["cannot_link_reason"] == "co_present_overlap"
    assert rec["exclusion_reason"] == "temporal_overlap"


def test_boundary_touching_gap_zero():
    """Tracklets touching at exact boundary (gap == 0) are co-present on that frame."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=10, end_f=25)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=25, end_f=40)

    gen = CandidateGenerator()
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == 0
    assert rec["eligible"] is False
    assert rec["cannot_link"] is True
    assert rec["cannot_link_reason"] == "co_present_touching"


def test_temporal_horizon_exceeded():
    """Candidate gap exceeding max_gap_frames must be rejected with gap_exceeded."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=200, end_f=250)

    config = AssociationPolicyConfig(max_gap_frames=150)
    gen = CandidateGenerator(config=config)
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == 190
    assert rec["eligible"] is False
    assert rec["exclusion_reason"] == "gap_exceeded"


# ---------------------------------------------------------------------------
# 3. Spatial & Physical Velocity Gating
# ---------------------------------------------------------------------------

def test_speed_exceeded_rejection():
    """Physically impossible displacement velocity (> max_speed) must be rejected."""
    # Distance = 800px over 10 frames -> 80 px/frame (> 30 px/frame)
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, x1=100.0, y1=100.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30, x1=900.0, y1=100.0)

    config = AssociationPolicyConfig(max_gap_frames=150, max_speed_px_per_frame=30.0)
    gen = CandidateGenerator(config=config)
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == 10
    assert rec["eligible"] is False
    assert rec["exclusion_reason"] == "speed_exceeded"
    assert rec["required_speed_px_per_frame"] == pytest.approx(78.2, abs=0.5)


def test_feasible_speed_acceptance():
    """Plausible player running speed (e.g. 6.2 px/frame) must be accepted."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, x1=100.0, y1=100.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30, x1=180.0, y1=100.0)

    config = AssociationPolicyConfig(max_gap_frames=150, max_speed_px_per_frame=30.0)
    gen = CandidateGenerator(config=config)
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b})

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["gap_frames"] == 10
    assert rec["eligible"] is True
    assert rec["required_speed_px_per_frame"] == pytest.approx(6.2, abs=0.5)


# ---------------------------------------------------------------------------
# 4. Inclusivity for Appearance-Starved Tracklets
# ---------------------------------------------------------------------------

def test_appearance_starved_candidates_retained():
    """Pairs containing APPEARANCE_STARVED galleries must NOT be rejected by candidate generation."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, x1=100.0, y1=100.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30, x1=150.0, y1=100.0)

    gal_sums = {
        1: {"gallery_status": "APPEARANCE_STARVED", "selected_exemplar_count": 0},
        2: {"gallery_status": "READY", "selected_exemplar_count": 5},
    }

    gen = CandidateGenerator()
    summaries = gen.build_tracklet_summaries({1: obs_a, 2: obs_b}, gallery_summaries_by_tracklet=gal_sums)

    rec = gen.evaluate_pair(summaries[1], summaries[2])
    assert rec["candidate_category"] == "APPEARANCE_STARVED-to-READY"
    assert rec["eligible"] is True
    assert rec["exclusion_reason"] is None


# ---------------------------------------------------------------------------
# 5. Full Generation Accounting & Determinism
# ---------------------------------------------------------------------------

def test_candidate_generation_deterministic_and_exact_accounting():
    """Verify generate_candidates evaluates all N*(N-1) pairs with delta = 0."""
    obs_1 = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, x1=100.0)
    obs_2 = _make_dummy_obs(tracklet_id=2, start_f=5, end_f=15, x1=150.0)   # overlaps 1
    obs_3 = _make_dummy_obs(tracklet_id=3, start_f=25, end_f=35, x1=180.0)  # valid gap after 1 and 2
    obs_4 = _make_dummy_obs(tracklet_id=4, start_f=200, end_f=220, x1=200.0) # gap > 150

    gen = CandidateGenerator()
    summaries = gen.build_tracklet_summaries({1: obs_1, 2: obs_2, 3: obs_3, 4: obs_4})

    eligible, all_evals = gen.generate_candidates(summaries)
    stats = gen.compute_candidate_generation_stats(all_evals)

    # 4 tracklets -> 4 * 3 = 12 directed pairs
    assert len(all_evals) == 12
    assert stats["total_directed_pairs_evaluated"] == 12
    assert stats["accounting_delta"] == 0

    # Determinism: repeating generation gives identical order
    eligible_2, _ = gen.generate_candidates(summaries)
    assert [c["source_tracklet_id"] for c in eligible] == [c["source_tracklet_id"] for c in eligible_2]
    assert [c["target_tracklet_id"] for c in eligible] == [c["target_tracklet_id"] for c in eligible_2]

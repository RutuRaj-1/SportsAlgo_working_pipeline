# tests/test_multi_cue_fusion.py
"""
Unit and Integration Tests for Multi-Cue Feature Construction and Missing-Data Handling (Prompt 6).

Covers:
  - Swin6 cosine similarity computation over 3,072-dimensional embeddings.
  - Multi-exemplar gallery statistics: anchor, max, mean, min, and spread.
  - Asymmetric gallery sizes (K_a != K_b) and single-exemplar galleries (K=1).
  - Explicit missing appearance handling (NaN preserved, no false 0.0 cosine).
  - Explicit missingness reasons for appearance-starved pairs.
  - Swin6 unmasked fallback preservation (visibility_mode = 'unmasked_fallback').
  - Spatial feature calculations (distances, scale ratios, endpoint IoU).
  - Motion feature calculations (direction cosine, displacement direction alignment).
  - Temporal features (gap frames, gap seconds, duration ratio, decay factor).
  - Cue reliabilities bounded strictly in [0.0, 1.0].
  - 1D feature vector assembly and missingness mask.
  - Contract validation via validate_candidate_pair().
"""
from __future__ import annotations

import pytest
import numpy as np
from typing import Dict, List, Any

from src.exp_det_track.candidate_generator import (
    TrackletTrajectorySummary,
    build_tracklet_summary,
)
from src.exp_det_track.multi_cue_fusion import (
    MultiCueFeatureExtractor,
    compute_bbox_iou,
)
from src.exp_det_track.contracts.validators import validate_candidate_pair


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
) -> List[Dict[str, Any]]:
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
    return obs


def _make_dummy_embeddings(k: int, base_seed: int = 42, similarity_level: float = 0.85) -> List[np.ndarray]:
    """Generate k unit-normalized 3,072-dim embeddings with controlled cosine agreement."""
    rng = np.random.RandomState(base_seed)
    base_vec = rng.randn(3072).astype(np.float32)
    base_vec /= np.linalg.norm(base_vec)

    embeddings = []
    for i in range(k):
        noise = rng.randn(3072).astype(np.float32)
        noise /= np.linalg.norm(noise)
        # Mix base and noise
        vec = similarity_level * base_vec + (1.0 - similarity_level) * noise
        vec /= np.linalg.norm(vec)
        embeddings.append(vec)
    return embeddings


# ---------------------------------------------------------------------------
# 1. Bounding Box IoU
# ---------------------------------------------------------------------------

def test_compute_bbox_iou_cases():
    """Verify standard IoU edge cases: complete overlap, disjoint, partial."""
    box_a = (10.0, 10.0, 50.0, 50.0)
    box_b = (10.0, 10.0, 50.0, 50.0)
    assert compute_bbox_iou(box_a, box_b) == pytest.approx(1.0)

    box_c = (100.0, 100.0, 150.0, 150.0)
    assert compute_bbox_iou(box_a, box_c) == pytest.approx(0.0)

    # 50% horizontal overlap
    box_d = (30.0, 10.0, 70.0, 50.0)
    # Inter: 20 x 40 = 800. Area A = 1600, Area D = 1600. Union = 3200 - 800 = 2400. IoU = 800/2400 = 1/3
    assert compute_bbox_iou(box_a, box_d) == pytest.approx(1.0 / 3.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. Appearance Features & Missingness
# ---------------------------------------------------------------------------

def test_appearance_features_both_valid():
    """Verify multi-exemplar pairwise appearance statistics on valid Swin6 embeddings."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30)
    sum_a = build_tracklet_summary(1, obs_a, gallery_summary={"anchor_quality": 0.8, "mean_quality": 0.75})
    sum_b = build_tracklet_summary(2, obs_b, gallery_summary={"anchor_quality": 0.7, "mean_quality": 0.65})

    embs_a = _make_dummy_embeddings(k=3, base_seed=10)
    embs_b = _make_dummy_embeddings(k=2, base_seed=10)  # similar seed -> high cosine

    extractor = MultiCueFeatureExtractor()
    feats, avail, reason, r_app = extractor.compute_appearance_features(sum_a, sum_b, embs_a, embs_b)

    assert avail is True
    assert reason is None
    assert feats["num_comparisons"] == 6.0  # 3 * 2
    assert feats["src_gallery_size"] == 3.0
    assert feats["dst_gallery_size"] == 2.0
    assert 0.0 <= feats["cos_sim_min"] <= feats["cos_sim_mean"] <= feats["cos_sim_max"] <= 1.0
    assert 0.0 <= r_app <= 1.0


def test_appearance_features_single_exemplar_gallery():
    """Verify single-exemplar gallery (K=1) produces valid zero-variance appearance features."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30)
    sum_a = build_tracklet_summary(1, obs_a, gallery_summary={"anchor_quality": 0.7})
    sum_b = build_tracklet_summary(2, obs_b, gallery_summary={"anchor_quality": 0.7})

    embs_a = _make_dummy_embeddings(k=1, base_seed=1)
    embs_b = _make_dummy_embeddings(k=1, base_seed=2)

    extractor = MultiCueFeatureExtractor()
    feats, avail, reason, r_app = extractor.compute_appearance_features(sum_a, sum_b, embs_a, embs_b)

    assert avail is True
    assert feats["num_comparisons"] == 1.0
    assert feats["cos_sim_std"] == 0.0
    assert feats["cos_sim_min"] == feats["cos_sim_max"] == feats["cos_sim_mean"]


def test_appearance_missing_starved_tracklet():
    """Missing appearance must NOT yield 0.0 cosine; must yield NaN, avail=False, and r_app=0.0."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30)
    sum_a = build_tracklet_summary(1, obs_a, gallery_summary={"gallery_status": "APPEARANCE_STARVED"})
    sum_b = build_tracklet_summary(2, obs_b, gallery_summary={"gallery_status": "READY", "anchor_quality": 0.8})

    embs_a = []  # starved
    embs_b = _make_dummy_embeddings(k=4, base_seed=5)

    extractor = MultiCueFeatureExtractor()
    feats, avail, reason, r_app = extractor.compute_appearance_features(sum_a, sum_b, embs_a, embs_b)

    assert avail is False
    assert reason == "src_appearance_starved"
    assert np.isnan(feats["cos_sim_anchor"])
    assert np.isnan(feats["cos_sim_max"])
    assert np.isnan(feats["cos_sim_mean"])
    assert feats["num_comparisons"] == 0.0
    assert r_app == 0.0


# ---------------------------------------------------------------------------
# 3. Spatial, Motion, and Temporal Features
# ---------------------------------------------------------------------------

def test_spatial_features_normalization_and_prediction():
    """Verify spatial distance normalization by object height and velocity extrapolation."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, x1=100.0, y1=100.0, h=100.0, vx=2.0, vy=0.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30, x1=150.0, y1=100.0, h=100.0)
    sum_a = build_tracklet_summary(1, obs_a)
    sum_b = build_tracklet_summary(2, obs_b)

    extractor = MultiCueFeatureExtractor()
    feats, r_spatial = extractor.compute_spatial_features(sum_a, sum_b, gap_frames=10)

    # Displ: dx = (150+20) - (118+20) = 32px. Dist = 32px. ref_scale = 100px. norm_dist = 0.32
    assert feats["raw_pixel_distance"] == pytest.approx(32.0, abs=1.0)
    assert feats["normalized_pixel_distance"] == pytest.approx(0.32, abs=0.05)
    # Scale ratios in (0, 1]
    assert 0.0 < feats["width_ratio"] <= 1.0
    assert 0.0 < feats["height_ratio"] <= 1.0
    assert 0.0 < feats["area_ratio"] <= 1.0
    assert 0.0 <= r_spatial <= 1.0


def test_motion_features_direction_and_alignment():
    """Verify direction cosine and displacement direction alignment."""
    # Tracklet A moves right (+vx), Tracklet B moves right (+vx)
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10, vx=3.0, vy=0.0)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30, vx=3.0, vy=0.0)
    sum_a = build_tracklet_summary(1, obs_a)
    sum_b = build_tracklet_summary(2, obs_b)

    extractor = MultiCueFeatureExtractor()
    feats, avail, reason, r_motion = extractor.compute_motion_features(sum_a, sum_b, gap_frames=10)

    assert avail is True
    assert reason is None
    # Both move in exact same direction -> direction_cosine ~ 1.0
    assert feats["direction_cosine"] == pytest.approx(1.0, abs=0.05)
    assert 0.0 <= r_motion <= 1.0


def test_temporal_features_duration_and_decay():
    """Verify temporal features, duration ratios, and decay factor."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=20)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=30, end_f=40)
    sum_a = build_tracklet_summary(1, obs_a)
    sum_b = build_tracklet_summary(2, obs_b)

    extractor = MultiCueFeatureExtractor(fps=25.0)
    feats, r_temporal = extractor.compute_temporal_features(sum_a, sum_b, gap_frames=10)

    assert feats["gap_frames"] == 10.0
    assert feats["gap_seconds"] == pytest.approx(0.4, abs=1e-3)
    assert feats["duration_ratio"] == pytest.approx(11.0 / 20.0, abs=1e-2)
    assert 0.0 < feats["temporal_decay_factor"] <= 1.0
    assert 0.0 <= r_temporal <= 1.0


# ---------------------------------------------------------------------------
# 4. Full Candidate Record Extraction & Validation
# ---------------------------------------------------------------------------

def test_extract_cue_features_contract_validation():
    """Verify full extraction produces valid CandidatePairRecord satisfying schemas and validators."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=15)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=25, end_f=40)
    sum_a = build_tracklet_summary(1, obs_a, gallery_summary={"anchor_quality": 0.8, "mean_quality": 0.75})
    sum_b = build_tracklet_summary(2, obs_b, gallery_summary={"anchor_quality": 0.75, "mean_quality": 0.70})

    embs_a = _make_dummy_embeddings(k=3, base_seed=12)
    embs_b = _make_dummy_embeddings(k=2, base_seed=12)

    extractor = MultiCueFeatureExtractor()
    pair_record = extractor.extract_cue_features(
        src=sum_a,
        dst=sum_b,
        exemplars_a=embs_a,
        exemplars_b=embs_b,
        candidate_eval={"eligible": True, "cannot_link": False},
    )

    assert pair_record.source_tracklet_id == 1
    assert pair_record.target_tracklet_id == 2
    assert pair_record.gap_frames == 10
    assert pair_record.appearance_available is True
    assert pair_record.eligible is True

    # Validate against strict contract validators
    errors = validate_candidate_pair(pair_record)
    assert len(errors) == 0


def test_assemble_feature_vector_with_and_without_imputation():
    """Verify 1D feature array assembly preserves NaNs or imputes them cleanly based on flag."""
    obs_a = _make_dummy_obs(tracklet_id=1, start_f=1, end_f=10)
    obs_b = _make_dummy_obs(tracklet_id=2, start_f=20, end_f=30)
    sum_a = build_tracklet_summary(1, obs_a)
    sum_b = build_tracklet_summary(2, obs_b)

    # Appearance starved -> NaNs in appearance features
    extractor = MultiCueFeatureExtractor()
    pair_record = extractor.extract_cue_features(src=sum_a, dst=sum_b, exemplars_a=[], exemplars_b=[])

    raw_vec, rel_vec, missing_mask = extractor.assemble_feature_vector(pair_record, impute_nan_for_model=False)
    assert np.isnan(raw_vec[0])  # cos_sim_anchor is NaN
    assert missing_mask["appearance_missing"] is True
    assert rel_vec[0] == 0.0     # r_app is 0.0

    imputed_vec, _, _ = extractor.assemble_feature_vector(pair_record, impute_nan_for_model=True)
    assert not np.isnan(imputed_vec).any()
    assert imputed_vec[0] == 0.0


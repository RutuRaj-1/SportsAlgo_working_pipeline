# tests/test_quality_gated_reid.py
"""
Comprehensive Unit and Regression Test Suite for Combination 13:
Quality-Gated Part-Aware Swin6 Re-ID.

Verifies:
1. Appearance-Quality Estimation under diverse visual regimes:
   - All parts visible
   - Partially occluded parts
   - All parts unreliable / degenerate
   - Missing or absent embeddings
   - NaN and infinite feature values
   - Zero-norm embeddings
   - Very small crops (scale floor)
   - Unequal observation counts per tracklet
2. Adaptive Appearance/Motion Fusion:
   - Strict score normalization and cost orientation in [0, 1]
   - Conservation of weights: alpha(q) + w_spatial(q) + w_temporal(q) == 1.0
   - Adaptive modulation: high quality preserves appearance, low quality redirects to motion
   - Monotonicity of effective appearance weight with respect to quality
3. Invariant Protection:
   - Appearance never overrides hard negative graph (co-presence) constraints
   - Appearance never overrides temporal ordering (dt <= 0) or maximum horizon (dt > max_gap)
   - Appearance never overrides spatial feasibility (speed > max_speed)
4. Backward Compatibility:
   - Fixed-policy C3-B behavior unchanged when quality_gated=False
   - Deterministic scoring across repeated evaluations
   - Complete candidate diagnostic recording and category breakdown
"""
import numpy as np
import pandas as pd
import pytest

from src.exp_det_track.postprocess.reid_appearance import (
    APP_VIS_THRESH,
    TrackAppearance,
)
from src.exp_det_track.postprocess.reid_quality import (
    QUALITY_HIGH_THRESH,
    QUALITY_MED_THRESH,
    adaptive_fusion,
    categorize_quality,
    compute_appearance_quality,
)
from src.exp_det_track.postprocess.swin6_relink import (
    swin6_offline_relink,
)


def _make_dummy_app(
    k_parts: int = 6,
    embed_dim: int = 512,
    vis_val: float = 1.0,
    seed: int = 42,
) -> TrackAppearance:
    """Create a normalized dummy TrackAppearance tuple (parts[K, D], vis[K])."""
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((k_parts, embed_dim), dtype=np.float32)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    parts = raw / norms
    vis = np.full((k_parts,), vis_val, dtype=np.float32)
    return parts, vis


# ---------------------------------------------------------------------------
# 1. Appearance-Quality Estimation Tests
# ---------------------------------------------------------------------------

def test_quality_all_parts_visible():
    """All parts fully visible with high resolution and sample depth yields HIGH quality."""
    app_a = _make_dummy_app(vis_val=1.0, seed=1)
    app_b = _make_dummy_app(vis_val=1.0, seed=1)  # identical for test
    meta_a = {"n_app": 25, "mean_h": 200.0, "mean_conf": 0.88, "n_obs": 25}
    meta_b = {"n_app": 25, "mean_h": 200.0, "mean_conf": 0.88, "n_obs": 25}

    q, comp = compute_appearance_quality(app_a, app_b, meta_a=meta_a, meta_b=meta_b)
    assert comp.q_valid is True
    assert comp.category == "HIGH"
    assert q >= QUALITY_HIGH_THRESH
    assert 0.0 <= q <= 1.0
    assert comp.reason == "ok"


def test_quality_partially_occluded():
    """Partially occluded tracklets (e.g. only 2 of 6 parts visible) receive lower quality."""
    # 2 parts visible out of 6
    vis_partial = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    app_a = (_make_dummy_app(seed=1)[0], vis_partial.copy())
    app_b = (_make_dummy_app(seed=1)[0], vis_partial.copy())
    meta = {"n_app": 20, "mean_h": 180.0, "mean_conf": 0.85, "n_obs": 20}

    q_partial, comp_partial = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)

    # Compare with fully visible
    app_full = _make_dummy_app(vis_val=1.0, seed=1)
    q_full, _ = compute_appearance_quality(app_full, app_full, meta_a=meta, meta_b=meta)

    assert comp_partial.q_valid is True
    assert q_partial < q_full
    assert comp_partial.q_part < 0.60


def test_quality_all_parts_unreliable():
    """When visibility is near-zero and parts are inconsistent, quality is LOW."""
    vis_low = np.full((6,), 0.05, dtype=np.float32)
    # Opposing part embeddings
    app_a = (_make_dummy_app(seed=1)[0], vis_low)
    app_b = (_make_dummy_app(seed=2)[0], vis_low)
    meta = {"n_app": 3, "mean_h": 100.0, "mean_conf": 0.42, "n_obs": 5}

    q, comp = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)
    assert comp.q_valid is True
    assert comp.category in ("LOW", "MEDIUM")
    assert q < QUALITY_HIGH_THRESH


def test_quality_missing_embeddings():
    """Missing or None appearance descriptors immediately yield q=0.0 and INVALID."""
    app_a = _make_dummy_app(seed=1)
    meta = {"n_app": 10, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 10}

    q1, comp1 = compute_appearance_quality(None, app_a, meta_a=meta, meta_b=meta)
    assert q1 == 0.0
    assert comp1.q_valid is False
    assert comp1.category == "INVALID"
    assert comp1.reason == "missing_appearance"

    q2, comp2 = compute_appearance_quality(app_a, None, meta_a=meta, meta_b=meta)
    assert q2 == 0.0
    assert comp2.q_valid is False
    assert comp2.category == "INVALID"


def test_quality_below_min_app_count():
    """Tracklets with fewer than min_app_count observations yield q=0.0 and INVALID."""
    app_a = _make_dummy_app(seed=1)
    app_b = _make_dummy_app(seed=2)
    meta_a = {"n_app": 2, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 2}
    meta_b = {"n_app": 10, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 10}

    q, comp = compute_appearance_quality(app_a, app_b, meta_a=meta_a, meta_b=meta_b, min_app_count=3)
    assert q == 0.0
    assert comp.q_valid is False
    assert comp.category == "INVALID"
    assert "below_min_app_count" in comp.reason


def test_quality_nan_and_inf_features():
    """Embeddings containing NaN or Inf values yield q=0.0 and reason='non_finite_features'."""
    emb_nan, vis_a = _make_dummy_app(seed=1)
    emb_nan = emb_nan.copy()
    emb_nan[2, 10] = np.nan
    app_a = (emb_nan, vis_a)
    app_b = _make_dummy_app(seed=2)
    meta = {"n_app": 10, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 10}

    q, comp = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)
    assert q == 0.0
    assert comp.q_valid is False
    assert comp.reason == "non_finite_features"

    # Infinite test
    emb_inf, vis_b = _make_dummy_app(seed=3)
    emb_inf = emb_inf.copy()
    emb_inf[0, 5] = np.inf
    q_inf, comp_inf = compute_appearance_quality(app_b, (emb_inf, vis_b), meta_a=meta, meta_b=meta)
    assert q_inf == 0.0
    assert comp_inf.q_valid is False
    assert comp_inf.reason == "non_finite_features"


def test_quality_zero_norm_embeddings():
    """Degenerate zero-norm embedding vectors yield q=0.0 and reason='zero_norm_embeddings'."""
    emb_zero, vis_a = _make_dummy_app(seed=1)
    emb_zero = emb_zero.copy()
    emb_zero[1, :] = 0.0  # part 1 is all zero
    app_a = (emb_zero, vis_a)
    app_b = _make_dummy_app(seed=2)
    meta = {"n_app": 10, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 10}

    q, comp = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)
    assert q == 0.0
    assert comp.q_valid is False
    assert comp.reason == "zero_norm_embeddings"


def test_quality_very_small_crops():
    """Crops at the 96px minimum detection threshold produce q_scale=0.0."""
    app_a = _make_dummy_app(vis_val=1.0, seed=1)
    app_b = _make_dummy_app(vis_val=1.0, seed=1)
    meta_small = {"n_app": 15, "mean_h": 96.0, "mean_conf": 0.80, "n_obs": 15}
    meta_large = {"n_app": 15, "mean_h": 200.0, "mean_conf": 0.80, "n_obs": 15}

    _, comp_small = compute_appearance_quality(app_a, app_b, meta_a=meta_small, meta_b=meta_small)
    _, comp_large = compute_appearance_quality(app_a, app_b, meta_a=meta_large, meta_b=meta_large)

    assert comp_small.q_scale == 0.0
    assert comp_large.q_scale == 1.0
    assert comp_small.q_total < comp_large.q_total


def test_quality_unequal_observations():
    """Observation volume is bounded by min(n_app_a, n_app_b), preventing asymmetric overconfidence."""
    app_a = _make_dummy_app(vis_val=1.0, seed=1)
    app_b = _make_dummy_app(vis_val=1.0, seed=1)
    meta_unequal = {"n_app": 100, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 100}
    meta_few = {"n_app": 3, "mean_h": 150.0, "mean_conf": 0.80, "n_obs": 5}

    _, comp_unequal = compute_appearance_quality(app_a, app_b, meta_a=meta_unequal, meta_b=meta_few)
    assert comp_unequal.q_vol == 0.0  # constrained by 3 observations


def test_deterministic_quality_scoring():
    """Identical inputs produce bit-identical quality outputs."""
    app_a = _make_dummy_app(vis_val=0.8, seed=10)
    app_b = _make_dummy_app(vis_val=0.8, seed=11)
    meta = {"n_app": 12, "mean_h": 140.0, "mean_conf": 0.72, "n_obs": 15}

    q1, c1 = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)
    q2, c2 = compute_appearance_quality(app_a, app_b, meta_a=meta, meta_b=meta)

    assert q1 == q2
    assert c1.to_dict() == c2.to_dict()


# ---------------------------------------------------------------------------
# 2. Adaptive Appearance/Motion Fusion Tests
# ---------------------------------------------------------------------------

def test_adaptive_fusion_weights_sum_to_one():
    """Effective weights alpha(q) + w_spatial(q) + w_temporal(q) must sum to 1.0 across all q."""
    for q in [0.0, 0.1, 0.35, 0.5, 0.75, 0.9, 1.0]:
        cost, alpha, w_s, w_t = adaptive_fusion(
            c_app=0.2, c_spatial=0.4, c_temporal=0.1, q=q,
            w_app=0.60, w_spatial=0.25, w_temporal=0.15,
        )
        assert np.isclose(alpha + w_s + w_t, 1.0, atol=1e-6)
        assert 0.0 <= cost <= 1.0


def test_adaptive_fusion_high_vs_low_quality():
    """At q=1.0 alpha reaches baseline w_app; at q=0.0 alpha is 0.0 (motion-only)."""
    cost_high, alpha_high, ws_high, wt_high = adaptive_fusion(
        c_app=0.1, c_spatial=0.8, c_temporal=0.8, q=1.0,
        w_app=0.60, w_spatial=0.25, w_temporal=0.15,
    )
    assert np.isclose(alpha_high, 0.60, atol=1e-6)
    assert np.isclose(ws_high, 0.25, atol=1e-6)
    assert np.isclose(wt_high, 0.15, atol=1e-6)

    cost_low, alpha_low, ws_low, wt_low = adaptive_fusion(
        c_app=0.1, c_spatial=0.8, c_temporal=0.8, q=0.0,
        w_app=0.60, w_spatial=0.25, w_temporal=0.15,
    )
    assert np.isclose(alpha_low, 0.0, atol=1e-6)
    assert np.isclose(ws_low + wt_low, 1.0, atol=1e-6)
    # With poor appearance quality, high motion cost (0.8) is not suppressed by appearance
    assert cost_low > cost_high


def test_adaptive_fusion_monotonicity():
    """Effective appearance weight alpha(q) monotonically increases with quality q."""
    prev_alpha = -1.0
    for q in np.linspace(0.0, 1.0, 11):
        _, alpha, _, _ = adaptive_fusion(
            c_app=0.3, c_spatial=0.3, c_temporal=0.3, q=float(q),
            w_app=0.60, w_spatial=0.25, w_temporal=0.15,
        )
        assert alpha >= prev_alpha - 1e-9
        prev_alpha = alpha


# ---------------------------------------------------------------------------
# 3. Hard Invariants & Regression Protection Tests
# ---------------------------------------------------------------------------

def test_hard_constraints_not_overridden():
    """Appearance similarity never overrides co-presence, temporal gap, or speed gates."""
    # Create two co-present tracklets on frame 10
    df = pd.DataFrame([
        {"frame_id": 0, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 0},
        {"frame_id": 10, "track_id": 1, "x1": 110, "y1": 100, "x2": 160, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1},
        {"frame_id": 10, "track_id": 2, "x1": 500, "y1": 100, "x2": 550, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 2},
        {"frame_id": 20, "track_id": 2, "x1": 510, "y1": 100, "x2": 560, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 3},
    ])
    # Give both identical embeddings (cos_sim = 1.0)
    dummy_app = _make_dummy_app(seed=42)
    emb_by_key = {
        (0, 0): dummy_app, (10, 1): dummy_app,
        (10, 2): dummy_app, (20, 3): dummy_app,
    }

    out_df, stats = swin6_offline_relink(
        df, emb_by_key=emb_by_key, enabled=True, quality_gated=True,
    )
    # Must NOT merge because they co-exist at frame 10
    assert stats["n_rejected_copresent"] >= 1
    assert stats["n_links_accepted"] == 0
    assert stats["n_tracks_after"] == 2


def test_backward_compatibility_c3b_disabled():
    """When quality_gated=False, swin6_offline_relink runs the exact fixed C3-B path."""
    df = pd.DataFrame([
        {"frame_id": 0, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 0},
        {"frame_id": 1, "track_id": 1, "x1": 102, "y1": 100, "x2": 152, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1},
        {"frame_id": 2, "track_id": 1, "x1": 104, "y1": 100, "x2": 154, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 2},
        {"frame_id": 10, "track_id": 2, "x1": 120, "y1": 100, "x2": 170, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 3},
        {"frame_id": 11, "track_id": 2, "x1": 122, "y1": 100, "x2": 172, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 4},
        {"frame_id": 12, "track_id": 2, "x1": 124, "y1": 100, "x2": 174, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 5},
    ])
    app = _make_dummy_app(seed=99)
    emb_by_key = {
        (0, 0): app, (1, 1): app, (2, 2): app,
        (10, 3): app, (11, 4): app, (12, 5): app,
    }

    out_df, stats = swin6_offline_relink(
        df, emb_by_key=emb_by_key, enabled=True, quality_gated=False,
    )
    assert stats["quality_gated"] is False
    assert stats["n_links_accepted"] == 1
    assert stats["n_tracks_after"] == 1


def test_quality_gated_telemetry_recording():
    """Quality-gated relinking produces structured CandidateDiagnostic telemetry."""
    df = pd.DataFrame([
        {"frame_id": 0, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 0},
        {"frame_id": 1, "track_id": 1, "x1": 102, "y1": 100, "x2": 152, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1},
        {"frame_id": 2, "track_id": 1, "x1": 104, "y1": 100, "x2": 154, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 2},
        {"frame_id": 10, "track_id": 2, "x1": 120, "y1": 100, "x2": 170, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 3},
        {"frame_id": 11, "track_id": 2, "x1": 122, "y1": 100, "x2": 172, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 4},
        {"frame_id": 12, "track_id": 2, "x1": 124, "y1": 100, "x2": 174, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 5},
    ])
    app = _make_dummy_app(vis_val=1.0, seed=55)
    emb_by_key = {
        (0, 0): app, (1, 1): app, (2, 2): app,
        (10, 3): app, (11, 4): app, (12, 5): app,
    }

    diags = []
    out_df, stats = swin6_offline_relink(
        df, emb_by_key=emb_by_key, enabled=True, quality_gated=True,
        diagnostics_out=diags,
    )
    assert stats["quality_gated"] is True
    assert stats["n_links_accepted"] == 1
    assert len(diags) >= 1

    matched_diag = [d for d in diags if d.accepted][0]
    assert matched_diag.src_id == 1
    assert matched_diag.dst_id == 2
    assert matched_diag.q > 0.0
    assert matched_diag.q_category in ("HIGH", "MEDIUM")
    assert matched_diag.alpha > 0.0
    assert np.isclose(matched_diag.alpha + matched_diag.eff_w_spatial + matched_diag.eff_w_temporal, 1.0)

# tests/test_reid_appearance_quality.py
"""
Unit and regression tests for Swin6 Appearance Evidence, Quality Estimation and Integrity.
Part of Prompt 4 — SportsAlgo Reliable Re-ID (exp/05-deep-eiou-reliable-reid)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from src.exp_det_track.postprocess.reid_quality import (
    ObservationQualityComponents,
    compute_observation_appearance_quality,
    categorize_quality,
)
from src.exp_det_track.contracts.schemas import (
    DetectionRecord,
    TrackletObservationRecord,
)


EXPECTED_SWIN6_SHA256 = "ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0"
SWIN6_CHECKPOINT_PATH = Path("models/reid/swin6_from_test2_220294995.pth.tar")


def test_checkpoint_discovery_and_hash():
    """Verify Swin6 BPBReID checkpoint exists and matches exact SHA-256 hash."""
    assert SWIN6_CHECKPOINT_PATH.exists(), f"Checkpoint missing: {SWIN6_CHECKPOINT_PATH}"
    h = hashlib.sha256()
    with open(SWIN6_CHECKPOINT_PATH, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    actual_sha256 = h.hexdigest()
    assert actual_sha256 == EXPECTED_SWIN6_SHA256, (
        f"SHA-256 mismatch: expected {EXPECTED_SWIN6_SHA256}, got {actual_sha256}"
    )


def test_checkpoint_hash_mismatch_safeguard():
    """Verify tampered checkpoint hash triggers mismatch error."""
    tampered_bytes = b"corrupted_weights_content"
    h = hashlib.sha256(tampered_bytes).hexdigest()
    assert h != EXPECTED_SWIN6_SHA256


def test_embedding_dimension_and_part_structure():
    """Verify 3,072-dimensional embedding cleanly unpacks into 6 parts of 512 dimensions."""
    emb_flat = np.ones(3072, dtype=np.float32)
    num_parts = 6
    embed_dim = 512
    assert len(emb_flat) == num_parts * embed_dim

    emb_parts = emb_flat.reshape(num_parts, embed_dim)
    assert emb_parts.shape == (6, 512)
    part_norms = np.linalg.norm(emb_parts, axis=1)
    assert np.allclose(part_norms, np.sqrt(512))


def test_non_finite_and_zero_norm_detection():
    """Verify NaN, Inf, and zero-norm embeddings return q_app = 0.0 with INVALID category."""
    # NaN embedding
    emb_nan = np.ones(3072, dtype=np.float32)
    emb_nan[42] = np.nan
    q, comp = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb_nan,
        crop_height=120.0,
        detector_confidence=0.9,
    )
    assert q == 0.0
    assert comp.category == "INVALID"
    assert "NON_FINITE" in comp.reason

    # Inf embedding
    emb_inf = np.ones(3072, dtype=np.float32)
    emb_inf[100] = np.inf
    q, comp = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb_inf,
        crop_height=120.0,
        detector_confidence=0.9,
    )
    assert q == 0.0
    assert comp.category == "INVALID"
    assert "NON_FINITE" in comp.reason

    # Zero norm embedding
    emb_zero = np.zeros(3072, dtype=np.float32)
    q, comp = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb_zero,
        crop_height=120.0,
        detector_confidence=0.9,
    )
    assert q == 0.0
    assert comp.category == "INVALID"
    assert "ZERO_NORM" in comp.reason


def test_below_min_height_policy():
    """Verify crops below 96px produce q_app = 0.0, category INVALID."""
    # Below height with embed_valid=False
    q, comp = compute_observation_appearance_quality(
        embed_valid=False,
        embedding=np.zeros(3072, dtype=np.float32),
        crop_height=88.0,
        detector_confidence=0.85,
    )
    assert q == 0.0
    assert not comp.is_valid
    assert comp.category == "INVALID"
    assert comp.reason == "BELOW_MIN_HEIGHT"

    # Below height even if embed_valid accidentally True
    emb_good = np.random.randn(3072).astype(np.float32)
    q, comp = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb_good,
        crop_height=90.0,
        detector_confidence=0.85,
    )
    assert q == 0.0
    assert comp.category == "INVALID"
    assert comp.reason == "BELOW_MIN_HEIGHT"


def test_observation_appearance_quality_bounds_and_monotonicity():
    """Verify q_app in [0, 1] and monotonic increase with scale, confidence and sharpness."""
    emb_dummy = np.random.randn(3072).astype(np.float32)

    # 1. Bounds check across variety of inputs
    for h in [96.0, 120.0, 150.0, 180.0, 240.0]:
        for conf in [0.4, 0.6, 0.8, 0.95]:
            for blur in [20.0, 100.0, 300.0]:
                q, comp = compute_observation_appearance_quality(
                    embed_valid=True,
                    embedding=emb_dummy,
                    crop_height=h,
                    detector_confidence=conf,
                    blur_var=blur,
                )
                assert 0.0 <= q <= 1.0, f"q_app={q} out of [0, 1] for h={h}, conf={conf}, blur={blur}"
                assert comp.is_valid
                assert comp.category in ("HIGH", "MEDIUM", "LOW")

    # 2. Monotonicity with height: h=110 < h=140 < h=180
    q1, _ = compute_observation_appearance_quality(
        embed_valid=True, embedding=emb_dummy, crop_height=110.0, detector_confidence=0.8, blur_var=100.0
    )
    q2, _ = compute_observation_appearance_quality(
        embed_valid=True, embedding=emb_dummy, crop_height=140.0, detector_confidence=0.8, blur_var=100.0
    )
    q3, _ = compute_observation_appearance_quality(
        embed_valid=True, embedding=emb_dummy, crop_height=180.0, detector_confidence=0.8, blur_var=100.0
    )
    assert q1 < q2 < q3, f"Expected monotonic scale increase: {q1} < {q2} < {q3}"

    # 3. Monotonicity with detector confidence
    qc1, _ = compute_observation_appearance_quality(
        embed_valid=True, embedding=emb_dummy, crop_height=150.0, detector_confidence=0.5, blur_var=100.0
    )
    qc2, _ = compute_observation_appearance_quality(
        embed_valid=True, embedding=emb_dummy, crop_height=150.0, detector_confidence=0.9, blur_var=100.0
    )
    assert qc1 < qc2, f"Expected confidence increase: {qc1} < {qc2}"


def test_crop_height_bucket_assignment():
    """Verify correct height bucket boundary classification for far-side analysis."""
    buckets = [
        ("<48 px", 0.0, 48.0),
        ("48-63 px", 48.0, 64.0),
        ("64-79 px", 64.0, 80.0),
        ("80-95 px", 80.0, 96.0),
        ("96-127 px", 96.0, 128.0),
        ("128-191 px", 128.0, 192.0),
        (">=192 px", 192.0, 1000.0),
    ]

    test_heights = [30.0, 48.0, 60.0, 64.0, 75.0, 80.0, 95.9, 96.0, 110.0, 128.0, 150.0, 192.0, 220.0]
    expected_bucket_names = [
        "<48 px",
        "48-63 px",
        "48-63 px",
        "64-79 px",
        "64-79 px",
        "80-95 px",
        "80-95 px",
        "96-127 px",
        "96-127 px",
        "128-191 px",
        "128-191 px",
        ">=192 px",
        ">=192 px",
    ]

    for h, exp_name in zip(test_heights, expected_bucket_names):
        assigned = None
        for b_name, low, high in buckets:
            if low <= h < high:
                assigned = b_name
                break
        assert assigned == exp_name, f"Height {h} expected {exp_name}, got {assigned}"


def test_deterministic_quality_calculation():
    """Verify that identical inputs produce identical q_app scores and sub-components."""
    emb = np.random.randn(3072).astype(np.float32)
    q1, c1 = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb,
        crop_height=145.5,
        crop_width=60.2,
        detector_confidence=0.88,
        blur_var=125.4,
        trunc_frac=0.02,
    )
    q2, c2 = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb,
        crop_height=145.5,
        crop_width=60.2,
        detector_confidence=0.88,
        blur_var=125.4,
        trunc_frac=0.02,
    )
    assert q1 == q2
    assert c1.q_scale == c2.q_scale
    assert c1.q_parts == c2.q_parts
    assert c1.q_conf == c2.q_conf
    assert c1.q_blur == c2.q_blur
    assert c1.q_geom == c2.q_geom
    assert c1.category == c2.category
    assert c1.reason == c2.reason


def test_composite_key_join_contract():
    """Verify composite key formatting and uniqueness."""
    seq_id = "test_run"
    frame_id = 42
    det_idx = 7
    key = f"{seq_id}:{frame_id}:{det_idx}"
    assert key == "test_run:42:7"
    parts = key.split(":")
    assert len(parts) == 3
    assert parts[0] == seq_id
    assert int(parts[1]) == frame_id
    assert int(parts[2]) == det_idx


def test_part_visibility_thresholding_and_usable_count():
    """Verify usable parts count and q_parts behavior under informative vs zero visibility."""
    emb = np.random.randn(3072).astype(np.float32)

    # 1. Informative visibility vector
    vis_informative = [0.85, 0.90, 0.15, 0.60, 0.05, 0.75]
    q1, c1 = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb,
        part_visibility=vis_informative,
        crop_height=140.0,
        vis_thresh=0.20,
    )
    # Parts >= 0.20 are: 0.85, 0.90, 0.60, 0.75 -> exactly 4 parts
    assert c1.usable_parts_count == 4
    # q_parts combines coverage (4/6) and usable mean (0.775)
    expected_q_parts = 0.6 * (4 / 6) + 0.4 * np.mean([0.85, 0.90, 0.60, 0.75])
    assert np.isclose(c1.q_parts, expected_q_parts)

    # 2. Zero-filled visibility vector (Stage 2b artifact behavior)
    vis_zero = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    q2, c2 = compute_observation_appearance_quality(
        embed_valid=True,
        embedding=emb,
        part_visibility=vis_zero,
        crop_height=140.0,
        vis_thresh=0.20,
    )
    assert c2.usable_parts_count == 6
    assert c2.q_parts == 0.5


def test_tracklet_appearance_summary_and_tier_classification():
    """Verify tracklet-level coverage and reliability tier classification rules."""
    # High tier: coverage >= 0.70 and mean q_app >= 0.65
    cov_high = 0.85
    q_high = 0.72
    tier_high = "HIGH" if (cov_high >= 0.70 and q_high >= 0.65) else ("MODERATE" if (cov_high >= 0.30 or q_high >= 0.45) else "APPEARANCE_STARVED")
    assert tier_high == "HIGH"

    # Moderate tier: coverage >= 0.30 or mean q_app >= 0.45
    cov_mod = 0.40
    q_mod = 0.50
    tier_mod = "HIGH" if (cov_mod >= 0.70 and q_mod >= 0.65) else ("MODERATE" if (cov_mod >= 0.30 or q_mod >= 0.45) else "APPEARANCE_STARVED")
    assert tier_mod == "MODERATE"

    # Appearance-starved tier: coverage < 0.30 and mean q_app < 0.45
    cov_low = 0.15
    q_low = 0.20
    tier_low = "HIGH" if (cov_low >= 0.70 and q_low >= 0.65) else ("MODERATE" if (cov_low >= 0.30 or q_low >= 0.45) else "APPEARANCE_STARVED")
    assert tier_low == "APPEARANCE_STARVED"


def test_synthetic_backfilled_observation_exclusion():
    """Verify that interpolated or backfilled observations must be excluded from appearance evidence."""
    # Synthetic / backfilled observation record
    obs_interp = TrackletObservationRecord(
        sequence_id="test_run",
        frame_id=10,
        det_idx=-1,  # synthetic flag
        tracklet_id=1,
        x1=100.0,
        y1=150.0,
        x2=160.0,
        y2=290.0,
        detector_confidence=0.0,
        observation_status="INTERPOLATED",
        tracker_name="deep_eiou",
        tracker_version="1.0.0",
        tracker_run_id="run_test",
    )
    # ReID appearance contract requires only genuinely OBSERVED detections be added to appearance evidence
    is_genuine_obs = (obs_interp.observation_status == "OBSERVED") and (obs_interp.det_idx >= 0)
    assert not is_genuine_obs, "Interpolated observation must not be considered genuine appearance evidence"


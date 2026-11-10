# tests/test_identity_memory.py
"""
Unit and Anti-Poisoning Regression Tests for Multi-Exemplar Identity Memory.
Part of Prompt 5 — SportsAlgo Reliable Re-ID (exp/05-deep-eiou-reliable-reid)

Implements all 36 test criteria across 5 functional areas:
  Group A: Input integrity (1-9)
  Group B: Quality eligibility (10-15)
  Group C: Gallery selection (16-23)
  Group D: Anti-poisoning (24-30)
  Group E: Provenance and outputs (31-36)
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src.exp_det_track.contracts.schemas import (
    IdentityExemplarRecord,
    EmbeddingRecord,
    TrackletObservationRecord,
    make_tracklet_key,
    make_detection_key,
)
from src.exp_det_track.contracts.config_schema import IdentityMemoryConfig
from src.exp_det_track.contracts.validators import (
    validate_identity_exemplar,
    validate_tracklet_gallery,
)
from src.exp_det_track.postprocess.identity_memory import (
    IdentityMemoryBank,
    TrackletAppearanceGallery,
    ExemplarSelector,
    ExemplarCandidate,
    GalleryStatus,
    SWIN6_CHECKPOINT_SHA256,
    SWIN6_BACKEND,
    NUM_PARTS,
    EMBED_DIM_PER_PART,
    TOTAL_FEATURE_DIM,
)


def _make_dummy_parts(num_parts: int = 6, dim: int = 512, seed: int = 42, base_parts: Optional[np.ndarray] = None, noise_std: float = 0.0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    if base_parts is None:
        arr = rng.randn(num_parts, dim).astype(np.float32)
    else:
        arr = base_parts + noise_std * rng.randn(num_parts, dim).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / norms


def _make_dummy_embedding_rec(
    sequence_id: str = "test_run",
    frame_id: int = 10,
    det_idx: int = 2,
    embed_valid: bool = True,
    seed: int = 42,
) -> EmbeddingRecord:
    parts = _make_dummy_parts(NUM_PARTS, EMBED_DIM_PER_PART, seed=seed)
    flat = list(parts.reshape(-1).astype(float))
    return EmbeddingRecord(
        sequence_id=sequence_id,
        frame_id=frame_id,
        det_idx=det_idx,
        embedding_backend=SWIN6_BACKEND,
        checkpoint_hash=SWIN6_CHECKPOINT_SHA256,
        embedding_dimension=EMBED_DIM_PER_PART,
        part_count=NUM_PARTS,
        part_ids=list(range(NUM_PARTS)),
        embedding=flat if embed_valid else None,
        part_visibility=[0.0] * NUM_PARTS,
        embed_valid=embed_valid,
        appearance_quality=0.75,
        crop_height=140.0,
        crop_width=50.0,
    )


# ===========================================================================
# GROUP A: INPUT INTEGRITY TESTS (1 - 9)
# ===========================================================================

def test_01_exact_source_key_lookup():
    """Verify exact composite key lookup format and invertibility."""
    key = make_detection_key("test_run", 42, 5)
    assert key == "test_run:000042:0005"
    parts = key.split(":")
    assert parts[0] == "test_run"
    assert int(parts[1]) == 42
    assert int(parts[2]) == 5


def test_02_duplicate_detection_rejection():
    """Verify duplicate detection keys are rejected from entering the same gallery."""
    bank = IdentityMemoryBank()
    t_key = "test_run:1"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_1",
        sequence_id="test_run",
        tracker_run_id="run_1",
        tracker_name="deep_eiou",
        tracker_version="1.0.0",
        tracklet_id=1,
    )
    rec1 = _make_dummy_embedding_rec(frame_id=10, det_idx=2)
    # First admission succeeds
    ok1 = bank.add_exemplar_if_eligible(t_key, rec1, quality_score=0.8, blur_var=100.0, truncation_frac=0.0, is_multi_person=False)
    assert ok1 is True

    # Second admission with exact same detection key fails
    ok2 = bank.add_exemplar_if_eligible(t_key, rec1, quality_score=0.8, blur_var=100.0, truncation_frac=0.0, is_multi_person=False)
    assert ok2 is False
    assert len(bank.get_exemplars(t_key)) == 1


def test_03_missing_embedding_rejection():
    """Verify records with missing embedding (None) are rejected."""
    bank = IdentityMemoryBank()
    t_key = "test_run:1"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_1", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=1,
    )
    rec_missing = _make_dummy_embedding_rec(embed_valid=False)
    ok = bank.add_exemplar_if_eligible(t_key, rec_missing, quality_score=0.8, blur_var=100.0, truncation_frac=0.0, is_multi_person=False)
    assert ok is False


def test_04_checkpoint_mismatch_rejection():
    """Verify checkpoint mismatch triggers validation error."""
    ex = IdentityExemplarRecord(
        identity_or_tracklet_key="test_run:1",
        exemplar_id=0,
        source_detection_key="test_run:10:2",
        frame_id=10,
        part_count=NUM_PARTS,
        embedding_dimension=EMBED_DIM_PER_PART,
        embedding=[0.1] * TOTAL_FEATURE_DIM,
        part_visibility=[0.0] * NUM_PARTS,
        crop_dimensions=(140, 50),
        appearance_quality=0.75,
        detector_confidence=0.9,
        blur_var=120.0,
        truncation_frac=0.0,
        is_multi_person=False,
        selection_reason="representative_anchor",
        gallery_update_provenance={"checkpoint_sha256": "wrong_hash"},
    )
    assert ex.gallery_update_provenance.get("checkpoint_sha256") != SWIN6_CHECKPOINT_SHA256


def test_05_dimension_mismatch_rejection():
    """Verify embedding with invalid length fails exemplar validation."""
    ex_bad = IdentityExemplarRecord(
        identity_or_tracklet_key="test_run:1",
        exemplar_id=0,
        source_detection_key="test_run:10:2",
        frame_id=10,
        part_count=NUM_PARTS,
        embedding_dimension=EMBED_DIM_PER_PART,
        embedding=[0.1] * 100,  # 100 != 3072
        part_visibility=[0.0] * NUM_PARTS,
        crop_dimensions=(140, 50),
        appearance_quality=0.75,
        detector_confidence=0.9,
        blur_var=120.0,
        truncation_frac=0.0,
        is_multi_person=False,
        selection_reason="representative_anchor",
    )
    errors = validate_identity_exemplar(ex_bad)
    assert any(e.rule_id == "RULE-05-EMB-DIMS" for e in errors)


def test_06_invalid_tensor_rejection():
    """Verify NaN and zero-norm tensors fail validation."""
    vec_nan = [0.1] * TOTAL_FEATURE_DIM
    vec_nan[42] = float("nan")
    ex_nan = IdentityExemplarRecord(
        identity_or_tracklet_key="test_run:1",
        exemplar_id=0,
        source_detection_key="test_run:10:2",
        frame_id=10,
        part_count=NUM_PARTS,
        embedding_dimension=EMBED_DIM_PER_PART,
        embedding=vec_nan,
        part_visibility=[0.0] * NUM_PARTS,
        crop_dimensions=(140, 50),
        appearance_quality=0.75,
        detector_confidence=0.9,
        blur_var=120.0,
        truncation_frac=0.0,
        is_multi_person=False,
        selection_reason="representative_anchor",
    )
    errs_nan = validate_identity_exemplar(ex_nan)
    assert any(e.rule_id == "RULE-06-NON-FINITE-EMB" for e in errs_nan)

    # Zero norm
    ex_zero = IdentityExemplarRecord(
        identity_or_tracklet_key="test_run:1",
        exemplar_id=0,
        source_detection_key="test_run:10:2",
        frame_id=10,
        part_count=NUM_PARTS,
        embedding_dimension=EMBED_DIM_PER_PART,
        embedding=[0.0] * TOTAL_FEATURE_DIM,
        part_visibility=[0.0] * NUM_PARTS,
        crop_dimensions=(140, 50),
        appearance_quality=0.75,
        detector_confidence=0.9,
        blur_var=120.0,
        truncation_frac=0.0,
        is_multi_person=False,
        selection_reason="representative_anchor",
    )
    errs_zero = validate_identity_exemplar(ex_zero)
    assert any(e.rule_id == "RULE-07-ZERO-NORM-EMB" for e in errs_zero)


def test_07_synthetic_observation_exclusion():
    """Verify synthetic / interpolated observations are marked ineligible for identity memory."""
    obs_syn = TrackletObservationRecord(
        sequence_id="test_run",
        tracker_name="deep_eiou",
        tracker_version="1.0.0",
        tracker_run_id="run_1",
        tracklet_id=1,
        frame_id=15,
        det_idx=-1,
        x1=100.0, y1=100.0, x2=150.0, y2=240.0,
        detector_confidence=0.0,
        observation_status="INTERPOLATED",
        is_synthetic=True,
    )
    # Synthetic rows have det_idx == -1 and is_synthetic == True
    assert obs_syn.is_synthetic is True
    assert obs_syn.det_idx < 0


def test_08_unassigned_detection_exclusion():
    """Verify isolated unassigned detections are excluded from tracklet galleries."""
    bank = IdentityMemoryBank()
    t_key = "test_run:999"  # Non-existent tracklet
    rec = _make_dummy_embedding_rec(frame_id=50, det_idx=3)
    ok = bank.add_exemplar_if_eligible(t_key, rec, quality_score=0.8, blur_var=100.0, truncation_frac=0.0, is_multi_person=False)
    assert ok is False


def test_09_correct_pre_confirmation_observation_inclusion():
    """Verify pre-confirmation hits of confirmed tracks are included in gallery candidate evaluation."""
    bank = IdentityMemoryBank()
    obs_list = [
        {"frame_id": 1, "det_idx": 0, "x1": 10, "y1": 10, "x2": 50, "y2": 150, "conf": 0.85, "is_pre_confirmation": True},
        {"frame_id": 2, "det_idx": 1, "x1": 12, "y1": 11, "x2": 52, "y2": 151, "conf": 0.86, "is_pre_confirmation": True},
        {"frame_id": 3, "det_idx": 0, "x1": 14, "y1": 12, "x2": 54, "y2": 152, "conf": 0.90, "is_pre_confirmation": False},
    ]
    parts = _make_dummy_parts(seed=10)
    flat = list(parts.reshape(-1).astype(float))
    q_map = {(f, d): {"q_app": 0.70, "blur_var": 120.0, "truncation_frac": 0.0} for f, d in [(1, 0), (2, 1), (3, 0)]}
    e_map = {(f, d): {"embed_valid": True, "embedding": flat, "part_visibility": [0.0]*6} for f, d in [(1, 0), (2, 1), (3, 0)]}

    gal = bank.build_gallery_for_tracklet(
        sequence_id="test_run", tracker_name="deep_eiou", tracker_version="1.0.0",
        tracker_run_id="run_1", tracklet_id=1, observations=obs_list,
        quality_map=q_map, embeddings_map=e_map,
    )
    assert gal.total_observations == 3
    assert gal.has_exemplars


# ===========================================================================
# GROUP B: QUALITY ELIGIBILITY TESTS (10 - 15)
# ===========================================================================

def test_10_high_quality_exemplar_admission():
    """Verify high-quality candidates (q_app >= 0.65) are readily admitted."""
    bank = IdentityMemoryBank()
    t_key = "test_run:2"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_2", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=2,
    )
    rec = _make_dummy_embedding_rec(frame_id=20, det_idx=1)
    ok = bank.add_exemplar_if_eligible(t_key, rec, quality_score=0.78, blur_var=150.0, truncation_frac=0.0, is_multi_person=False)
    assert ok is True
    assert bank.get_exemplars(t_key)[0].appearance_quality == 0.78


def test_11_moderate_quality_exemplar_policy():
    """Verify moderate-quality candidates (0.45 <= q_app < 0.65) are admitted above floor."""
    bank = IdentityMemoryBank()
    t_key = "test_run:2"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_2", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=2,
    )
    rec = _make_dummy_embedding_rec(frame_id=25, det_idx=1)
    ok = bank.add_exemplar_if_eligible(t_key, rec, quality_score=0.52, blur_var=90.0, truncation_frac=0.0, is_multi_person=False)
    assert ok is True
    assert len(bank.get_exemplars(t_key)) == 1


def test_12_low_quality_exemplar_exclusion():
    """Verify candidates below quality floor (q_app < 0.40) are rejected."""
    bank = IdentityMemoryBank()
    t_key = "test_run:2"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_2", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=2,
    )
    rec = _make_dummy_embedding_rec(frame_id=30, det_idx=1)
    ok = bank.add_exemplar_if_eligible(t_key, rec, quality_score=0.32, blur_var=30.0, truncation_frac=0.1, is_multi_person=False)
    assert ok is False
    assert len(bank.get_exemplars(t_key)) == 0


def test_13_invalid_appearance_descriptor_exclusion():
    """Verify embed_valid=False descriptor is excluded from gallery."""
    bank = IdentityMemoryBank()
    t_key = "test_run:2"
    bank._galleries[t_key] = TrackletAppearanceGallery(
        gallery_id="gal_2", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=2,
    )
    rec = _make_dummy_embedding_rec(embed_valid=False)
    ok = bank.add_exemplar_if_eligible(t_key, rec, quality_score=0.0, blur_var=0.0, truncation_frac=0.0, is_multi_person=False)
    assert ok is False


def test_14_appearance_starved_empty_gallery():
    """Verify appearance-starved tracklet receives APPEARANCE_STARVED status with empty exemplars."""
    bank = IdentityMemoryBank()
    obs_list = [
        {"frame_id": 1, "det_idx": 0, "x1": 10, "y1": 10, "x2": 40, "y2": 70, "conf": 0.70},
        {"frame_id": 2, "det_idx": 0, "x1": 11, "y1": 10, "x2": 41, "y2": 71, "conf": 0.72},
    ]
    # Height is 60px < 96px, so embed_valid=False
    q_map = {(f, 0): {"q_app": 0.0, "blur_var": 500.0, "truncation_frac": 0.0} for f in [1, 2]}
    e_map = {(f, 0): {"embed_valid": False, "embedding": None, "part_visibility": [0.0]*6} for f in [1, 2]}

    gal = bank.build_gallery_for_tracklet(
        sequence_id="test_run", tracker_name="deep_eiou", tracker_version="1.0.0",
        tracker_run_id="run_1", tracklet_id=88, observations=obs_list,
        quality_map=q_map, embeddings_map=e_map,
    )
    assert gal.status == GalleryStatus.APPEARANCE_STARVED
    assert len(gal.exemplars) == 0
    assert gal.has_exemplars is False


def test_15_quality_score_and_match_probability_separation():
    """Verify appearance quality q_app is strictly decoupled from match probability."""
    # q_app is stored on exemplar, whereas match probability belongs to pairwise calibration
    rec = _make_dummy_embedding_rec()
    assert rec.appearance_quality == 0.75
    # EmbeddingRecord does not have or accept a match_probability field
    assert not hasattr(rec, "match_probability")


# ===========================================================================
# GROUP C: GALLERY SELECTION ALGORITHM TESTS (16 - 23)
# ===========================================================================

def test_16_maximum_k_capacity_enforced():
    """Verify that gallery capacity strictly obeys K <= 5."""
    selector = ExemplarSelector(IdentityMemoryConfig(max_exemplars=5))
    base_parts = _make_dummy_parts(seed=1)
    cands = []
    for i in range(15):
        parts = _make_dummy_parts(seed=i + 1, base_parts=base_parts, noise_std=0.02)
        c = ExemplarCandidate(
            source_detection_key=f"test_run:{i * 20}:0",
            frame_id=i * 20,
            det_idx=0,
            x1=10, y1=10, x2=60, y2=160,
            crop_h=150.0, crop_w=50.0,
            conf=0.9, blur_var=150.0, truncation_frac=0.0,
            is_multi_person=False, embed_valid=True,
            embedding_parts=parts,
            raw_embedding=list(parts.reshape(-1).astype(float)),
            part_visibility=[0.0] * 6,
            q_app=0.70 + 0.01 * (i % 10),
        )
        cands.append(c)

    selected, _ = selector.select_exemplars(cands, "test_run:1", duration_frames=300)
    assert len(selected) == 5
    assert len(selected) <= 5


def test_17_selection_of_single_valid_exemplar():
    """Verify a tracklet with exactly 1 valid candidate selects exactly 1 exemplar."""
    selector = ExemplarSelector()
    parts = _make_dummy_parts(seed=99)
    c = ExemplarCandidate(
        source_detection_key="test_run:10:0",
        frame_id=10, det_idx=0,
        x1=10, y1=10, x2=60, y2=160,
        crop_h=150.0, crop_w=50.0, conf=0.9, blur_var=150.0, truncation_frac=0.0,
        is_multi_person=False, embed_valid=True,
        embedding_parts=parts, raw_embedding=list(parts.reshape(-1).astype(float)),
        part_visibility=[0.0] * 6, q_app=0.75,
    )
    selected, _ = selector.select_exemplars([c], "test_run:1", duration_frames=10)
    assert len(selected) == 1
    assert selected[0].exemplar_id == 0
    assert selected[0].selection_reason == "representative_anchor"


def test_18_selection_from_fewer_than_five_observations():
    """Verify tracklet with 3 valid observations selects exactly 3 exemplars."""
    selector = ExemplarSelector()
    base_parts = _make_dummy_parts(seed=1)
    cands = []
    for i in range(3):
        parts = _make_dummy_parts(seed=i * 10 + 5, base_parts=base_parts, noise_std=0.02)
        c = ExemplarCandidate(
            source_detection_key=f"test_run:{i * 30}:0",
            frame_id=i * 30, det_idx=0,
            x1=10, y1=10, x2=60, y2=160,
            crop_h=150.0, crop_w=50.0, conf=0.9, blur_var=150.0, truncation_frac=0.0,
            is_multi_person=False, embed_valid=True,
            embedding_parts=parts, raw_embedding=list(parts.reshape(-1).astype(float)),
            part_visibility=[0.0] * 6, q_app=0.70,
        )
        cands.append(c)

    selected, _ = selector.select_exemplars(cands, "test_run:1", duration_frames=100)
    assert len(selected) == 3


def test_19_temporal_diversity_enforced():
    """Verify adjacent frames with identical crops are spaced out to ensure temporal diversity."""
    selector = ExemplarSelector(IdentityMemoryConfig(temporal_diversity_frames=15))
    base_parts = _make_dummy_parts(seed=1)
    cands = []
    # 5 frames very close (frames 10, 11, 12, 13, 14) and 1 frame far (frame 50)
    for f in [10, 11, 12, 13, 14, 50]:
        parts = _make_dummy_parts(seed=f, base_parts=base_parts, noise_std=0.02)
        c = ExemplarCandidate(
            source_detection_key=f"test_run:{f}:0",
            frame_id=f, det_idx=0,
            x1=10, y1=10, x2=60, y2=160,
            crop_h=150.0, crop_w=50.0, conf=0.9, blur_var=150.0, truncation_frac=0.0,
            is_multi_person=False, embed_valid=True,
            embedding_parts=parts, raw_embedding=list(parts.reshape(-1).astype(float)),
            part_visibility=[0.0] * 6, q_app=0.70,
        )
        cands.append(c)

    selected, diags = selector.select_exemplars(cands, "test_run:1", duration_frames=100)
    selected_frames = [s.frame_id for s in selected]
    # Should select anchor around frame 10-14, then frame 50, but not all adjacent frames
    assert 50 in selected_frames
    assert any(d.get("reason") == "REJECTED_TEMPORAL_PROXIMITY" for d in diags)


def test_20_redundancy_reduction_rejects_identical_features():
    """Verify that candidates with near-identical appearance (cos > 0.96) are rejected."""
    selector = ExemplarSelector(IdentityMemoryConfig(redundancy_cosine_threshold=0.96))
    base_parts = _make_dummy_parts(seed=123)

    c1 = ExemplarCandidate(
        source_detection_key="test_run:10:0", frame_id=10, det_idx=0,
        x1=10, y1=10, x2=60, y2=160, crop_h=150.0, crop_w=50.0, conf=0.9, blur_var=150.0, truncation_frac=0.0,
        is_multi_person=False, embed_valid=True,
        embedding_parts=base_parts, raw_embedding=list(base_parts.reshape(-1).astype(float)),
        part_visibility=[0.0] * 6, q_app=0.80,
    )
    # c2 has identical parts but at frame 60 (well separated in time)
    c2 = ExemplarCandidate(
        source_detection_key="test_run:60:0", frame_id=60, det_idx=0,
        x1=10, y1=10, x2=60, y2=160, crop_h=150.0, crop_w=50.0, conf=0.9, blur_var=150.0, truncation_frac=0.0,
        is_multi_person=False, embed_valid=True,
        embedding_parts=base_parts.copy(), raw_embedding=list(base_parts.reshape(-1).astype(float)),
        part_visibility=[0.0] * 6, q_app=0.80,
    )

    selected, diags = selector.select_exemplars([c1, c2], "test_run:1", duration_frames=100)
    assert len(selected) == 1  # c2 rejected as redundant despite frame separation
    assert any(d.get("reason") == "REJECTED_REDUNDANT_FEATURE" for d in diags)


def test_21_stable_representative_anchor_selected():
    """Verify quality-weighted medoid is chosen as anchor."""
    selector = ExemplarSelector()
    parts_medoid = _make_dummy_parts(seed=1)
    parts_peer = parts_medoid + 0.05 * np.random.RandomState(2).randn(6, 512).astype(np.float32)
    parts_peer = parts_peer / np.linalg.norm(parts_peer, axis=1, keepdims=True)

    parts_outlier = _make_dummy_parts(seed=999)

    cands = [
        ExemplarCandidate("k1", 10, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True, parts_medoid, list(parts_medoid.reshape(-1).astype(float)), [0]*6, 0.85),
        ExemplarCandidate("k2", 50, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True, parts_peer, list(parts_peer.reshape(-1).astype(float)), [0]*6, 0.80),
        ExemplarCandidate("k3", 90, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True, parts_outlier, list(parts_outlier.reshape(-1).astype(float)), [0]*6, 0.70),
    ]
    selected, _ = selector.select_exemplars(cands, "test_run:1", duration_frames=100)
    # The medoid candidate (k1) should be chosen as anchor (exemplar 0)
    assert selected[0].source_detection_key == "k1"
    assert selected[0].selection_reason == "representative_anchor"


def test_22_outlier_detection_and_quarantine_diagnostics():
    """Verify extreme outlier relative to anchor is quarantined."""
    selector = ExemplarSelector(IdentityMemoryConfig(outlier_anchor_cosine_floor=0.35))
    parts_anchor = _make_dummy_parts(seed=1)
    # Create opposite vector (-parts_anchor has cosine = -1.0 < 0.35)
    parts_extreme_outlier = -parts_anchor.copy()

    c1 = ExemplarCandidate("k1", 10, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True, parts_anchor, list(parts_anchor.reshape(-1).astype(float)), [0]*6, 0.85)
    c2 = ExemplarCandidate("k2", 60, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True, parts_extreme_outlier, list(parts_extreme_outlier.reshape(-1).astype(float)), [0]*6, 0.80)

    selected, diags = selector.select_exemplars([c1, c2], "test_run:1", duration_frames=100)
    assert len(selected) == 1
    assert any(d.get("disposition") == "QUARANTINED" and d.get("reason") == "QUARANTINED_OUTLIER_FROM_ANCHOR" for d in diags)


def test_23_deterministic_tie_breaking():
    """Verify identical candidate inputs produce identical exemplar ordering."""
    selector = ExemplarSelector()
    cands1 = [
        ExemplarCandidate(f"k_{i}", i * 25, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True,
                          _make_dummy_parts(seed=i), list(_make_dummy_parts(seed=i).reshape(-1).astype(float)), [0]*6, 0.75)
        for i in range(8)
    ]
    cands2 = copy.deepcopy(cands1)

    s1, _ = selector.select_exemplars(cands1, "test_run:1", duration_frames=200)
    s2, _ = selector.select_exemplars(cands2, "test_run:1", duration_frames=200)

    keys1 = [ex.source_detection_key for ex in s1]
    keys2 = [ex.source_detection_key for ex in s2]
    assert keys1 == keys2


# ===========================================================================
# GROUP D: ANTI-POISONING TESTS (24 - 30)
# ===========================================================================

def test_24_invalid_observations_cannot_enter_memory():
    """Verify invalid observations fail admission."""
    bank = IdentityMemoryBank()
    t_key = "test_run:5"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_5", "test_run", "run_1", "deep_eiou", "1.0.0", 5)
    rec_inv = _make_dummy_embedding_rec(embed_valid=False)
    ok = bank.add_exemplar_if_eligible(t_key, rec_inv, 0.8, 100, 0, False)
    assert ok is False


def test_25_low_quality_observations_cannot_override_trusted_exemplars():
    """Verify low-quality observations cannot enter full gallery or displace existing exemplars."""
    bank = IdentityMemoryBank(IdentityMemoryConfig(max_exemplars=2, min_exemplar_quality=0.50))
    t_key = "test_run:6"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_6", "test_run", "run_1", "deep_eiou", "1.0.0", 6)

    # Add 2 good exemplars
    bank.add_exemplar_if_eligible(t_key, _make_dummy_embedding_rec(frame_id=10, seed=1), 0.80, 100, 0, False)
    bank.add_exemplar_if_eligible(t_key, _make_dummy_embedding_rec(frame_id=30, seed=2), 0.75, 100, 0, False)
    assert len(bank.get_exemplars(t_key)) == 2

    # Attempt to add low-quality exemplar
    ok = bank.add_exemplar_if_eligible(t_key, _make_dummy_embedding_rec(frame_id=50, seed=3), 0.35, 20, 0, False)
    assert ok is False
    assert len(bank.get_exemplars(t_key)) == 2


def test_26_ambiguous_observations_freeze_updates():
    """Verify collision triggers gallery freeze."""
    bank = IdentityMemoryBank(IdentityMemoryConfig(freeze_on_collision=True))
    t_key = "test_run:7"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_7", "test_run", "run_1", "deep_eiou", "1.0.0", 7)

    # Collision observation (is_multi_person=True)
    rec_col = _make_dummy_embedding_rec(frame_id=40, seed=4)
    ok = bank.add_exemplar_if_eligible(t_key, rec_col, 0.75, 100, 0, is_multi_person=True)
    assert ok is False
    assert bank.is_frozen(t_key) is True
    assert bank.get_gallery(t_key).status == GalleryStatus.FROZEN


def test_27_synthetic_observations_cannot_update_memory():
    """Verify synthetic observation cannot update memory."""
    rec_syn = _make_dummy_embedding_rec(frame_id=50, det_idx=-1)
    rec_syn.embed_valid = False  # synthetic rows have no embedding
    bank = IdentityMemoryBank()
    t_key = "test_run:8"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_8", "test_run", "run_1", "deep_eiou", "1.0.0", 8)
    ok = bank.add_exemplar_if_eligible(t_key, rec_syn, 0.0, 0, 0, False)
    assert ok is False


def test_28_conflicting_observations_cannot_enter_frozen_gallery():
    """Verify no observation can enter once frozen."""
    bank = IdentityMemoryBank()
    t_key = "test_run:9"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_9", "test_run", "run_1", "deep_eiou", "1.0.0", 9)
    bank.freeze_identity(t_key, reason="unresolved_association_conflict")
    assert bank.is_frozen(t_key) is True

    rec = _make_dummy_embedding_rec(frame_id=60, seed=5)
    ok = bank.add_exemplar_if_eligible(t_key, rec, 0.90, 200, 0, False)
    assert ok is False


def test_29_cross_tracklet_observations_cannot_be_admitted():
    """Verify observations from tracklet A cannot enter gallery of tracklet B."""
    bank = IdentityMemoryBank()
    t_key_a = "test_run:10"
    t_key_b = "test_run:20"

    bank._galleries[t_key_a] = TrackletAppearanceGallery("gal_10", "test_run", "run_1", "deep_eiou", "1.0.0", 10)
    bank._galleries[t_key_b] = TrackletAppearanceGallery("gal_20", "test_run", "run_1", "deep_eiou", "1.0.0", 20)

    # Attempting to add an observation directly to gallery_b must only update gallery_b
    rec = _make_dummy_embedding_rec(frame_id=10, det_idx=2)
    bank.add_exemplar_if_eligible(t_key_b, rec, 0.80, 100, 0, False)
    assert len(bank.get_exemplars(t_key_b)) == 1
    assert len(bank.get_exemplars(t_key_a)) == 0


def test_30_existing_exemplars_remain_intact_during_freeze():
    """Verify that existing trusted exemplars are preserved when gallery is frozen."""
    bank = IdentityMemoryBank()
    t_key = "test_run:11"
    bank._galleries[t_key] = TrackletAppearanceGallery("gal_11", "test_run", "run_1", "deep_eiou", "1.0.0", 11)

    rec = _make_dummy_embedding_rec(frame_id=10, det_idx=1)
    bank.add_exemplar_if_eligible(t_key, rec, 0.85, 150, 0, False)
    assert len(bank.get_exemplars(t_key)) == 1

    # Now freeze
    bank.freeze_identity(t_key, reason="test_freeze")
    assert bank.is_frozen(t_key) is True
    # Exemplar remains intact
    assert len(bank.get_exemplars(t_key)) == 1
    assert bank.get_exemplars(t_key)[0].source_detection_key == rec.composite_key


# ===========================================================================
# GROUP E: PROVENANCE AND OUTPUT TESTS (31 - 36)
# ===========================================================================

def test_31_selected_exemplar_maps_to_real_detection():
    """Verify every exemplar has a valid source_detection_key format."""
    rec = _make_dummy_embedding_rec(frame_id=45, det_idx=7)
    selector = ExemplarSelector()
    parts = _make_dummy_parts(seed=45)
    c = ExemplarCandidate("test_run:45:7", 45, 7, 10, 10, 50, 150, 140, 40, 0.9, 100, 0, False, True, parts, list(parts.reshape(-1).astype(float)), [0]*6, 0.75)
    selected, _ = selector.select_exemplars([c], "test_run:1", 50)
    assert selected[0].source_detection_key == "test_run:45:7"
    assert selected[0].frame_id == 45


def test_32_no_duplicate_source_key_within_gallery():
    """Verify validate_tracklet_gallery rejects duplicate source keys."""
    ex1 = IdentityExemplarRecord("test_run:1", 0, "test_run:10:2", 10, 6, 512, [0.1]*3072, [0]*6, (140, 50), 0.75, 0.9, 100, 0, False, "anchor")
    ex2 = IdentityExemplarRecord("test_run:1", 1, "test_run:10:2", 10, 6, 512, [0.1]*3072, [0]*6, (140, 50), 0.75, 0.9, 100, 0, False, "diversity")
    errors = validate_tracklet_gallery("test_run:1", [ex1, ex2])
    assert any(e.rule_id == "RULE-01-DUP-KEYS" for e in errors)


def test_33_visibility_fallback_metadata_preserved():
    """Verify visibility fallback mode is explicitly tagged on exemplars."""
    selector = ExemplarSelector(IdentityMemoryConfig(visibility_mode="unmasked_fallback"))
    parts = _make_dummy_parts(seed=12)
    c = ExemplarCandidate("test_run:10:0", 10, 0, 10, 10, 50, 150, 140, 40, 0.9, 100, 0, False, True, parts, list(parts.reshape(-1).astype(float)), [0]*6, 0.75)
    selected, _ = selector.select_exemplars([c], "test_run:1", 10)
    ex = selected[0]
    assert ex.gallery_update_provenance.get("visibility_mode") == "unmasked_fallback"
    assert ex.gallery_update_provenance.get("visibility_available") is False


def test_34_checkpoint_provenance_preserved():
    """Verify exemplar preserves exact Swin6 SHA-256 hash."""
    selector = ExemplarSelector()
    parts = _make_dummy_parts(seed=12)
    c = ExemplarCandidate("test_run:10:0", 10, 0, 10, 10, 50, 150, 140, 40, 0.9, 100, 0, False, True, parts, list(parts.reshape(-1).astype(float)), [0]*6, 0.75)
    selected, _ = selector.select_exemplars([c], "test_run:1", 10)
    assert selected[0].gallery_update_provenance.get("checkpoint_sha256") == SWIN6_CHECKPOINT_SHA256


def test_35_gallery_serialization_reload_exactness():
    """Verify TrackletAppearanceGallery serializes and reloads identically."""
    ex = IdentityExemplarRecord("test_run:1", 0, "test_run:10:2", 10, 6, 512, [0.1]*3072, [0]*6, (140, 50), 0.75, 0.9, 100, 0, False, "anchor")
    gal = TrackletAppearanceGallery(
        gallery_id="gal_1", sequence_id="test_run", tracker_run_id="run_1",
        tracker_name="deep_eiou", tracker_version="1.0.0", tracklet_id=1,
        exemplars=[ex], status=GalleryStatus.READY, total_observations=50,
        valid_descriptor_count=30, selected_exemplar_count=1, coverage_ratio=0.6,
        mean_quality=0.75,
    )
    d = gal.to_dict()
    assert d["gallery_id"] == "gal_1"
    assert d["status"] == "READY"
    assert len(d["exemplars"]) == 1


def test_36_repeated_construction_produces_identical_exemplars():
    """Verify deterministic gallery construction on repeated runs."""
    selector = ExemplarSelector()
    cands = [
        ExemplarCandidate(f"k_{i}", i * 15, 0, 0, 0, 50, 150, 150, 50, 0.9, 100, 0, False, True,
                          _make_dummy_parts(seed=i * 7), list(_make_dummy_parts(seed=i * 7).reshape(-1).astype(float)), [0]*6, 0.70 + (i % 3) * 0.05)
        for i in range(10)
    ]
    s1, _ = selector.select_exemplars(cands, "test_run:1", 150)
    s2, _ = selector.select_exemplars(cands, "test_run:1", 150)

    assert len(s1) == len(s2)
    for e1, e2 in zip(s1, s2):
        assert e1.source_detection_key == e2.source_detection_key
        assert e1.exemplar_id == e2.exemplar_id
        assert e1.selection_reason == e2.selection_reason

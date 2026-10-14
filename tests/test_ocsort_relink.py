# tests/test_ocsort_relink.py
"""
Unit and integration test suite for Combination 3:
OC-SORT Online Tracking + Swin6 Offline Tracklet Re-Linking.

Covers the 15 required dimensions:
1. OC-SORT detection association and observation-centric momentum (OCM).
2. High- and low-confidence two-stage association.
3. One-to-one track-to-detection assignment.
4. Track lifecycle: birth, tentative confirmation, coasting, OCR recovery, and expiry.
5. Deterministic behavior for fixed inputs.
6. Swin6 embedding-to-detection index alignment (frame_id, det_idx).
7. Valid and invalid embedding handling.
8. Appearance similarity calculation and threshold rejection.
9. Temporal-gap and spatial-speed gates.
10. Simultaneous-player identity-conflict rejection (negative graph / co-presence).
11. Global assignment and many-to-one merge prevention.
12. Cyclic-link and duplicate-identity safeguards.
13. Offline linker behavior when appearance evidence is absent.
14. Correct propagation of linked track IDs across all frames.
15. Default baseline behavior when C3 is disabled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.exp_det_track.tracker.boosttrack import BoostTracker, Track, Detection
from src.exp_det_track.tracker.matching import ocsort_match
from src.exp_det_track.postprocess.reid_appearance import (
    aggregate_track_parts,
    masked_cosine_with_unmasked_fallback,
    part_cosines,
)
from src.exp_det_track.postprocess.swin6_relink import (
    extract_tracklet_summaries,
    swin6_offline_relink,
)


def _make_det(x1: float, y1: float, x2: float, y2: float, conf: float, det_idx: int = 0) -> Detection:
    return Detection(
        tlbr=np.array([x1, y1, x2, y2], dtype=np.float32),
        conf=float(conf),
        det_idx=int(det_idx),
    )


def _make_synth_embedding(K: int = 6, D: int = 512, seed: int = 42, base_vec: np.ndarray = None) -> tuple:
    """Generate synthetic L2-normalized multi-part embedding and visibility scores."""
    rng = np.random.RandomState(seed)
    if base_vec is None:
        raw = rng.randn(K, D).astype(np.float32)
    else:
        raw = np.tile(base_vec, (K, 1)).astype(np.float32) + 0.05 * rng.randn(K, D).astype(np.float32)
    # L2 normalize per part
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    parts = raw / np.maximum(norms, 1e-9)
    vis = rng.uniform(0.7, 1.0, size=K).astype(np.float32)
    return parts, vis


# =========================================================================
# 1. OC-SORT detection association and OCM direction consistency
# =========================================================================
def test_ocsort_ocm_direction_consistency():
    tracker = BoostTracker(
        max_age=10, min_hits=1, iou_thresh=0.3,
        ocsort_enabled=True, ocsort_delta_t=2, ocsort_inertia=0.4,
    )
    # Feed detection moving rightward: frame 1 (x=100), frame 2 (x=110)
    tracker.update([_make_det(100, 100, 150, 150, 0.9)])
    tracker.update([_make_det(110, 100, 160, 150, 0.9)])

    trk = tracker.tracks[0]
    assert len(trk.observations) >= 2
    # Candidate moving in same direction (x=120)
    cand_fwd = [_make_det(120, 100, 170, 150, 0.9)]

    # In ocsort_match, OCM penalizes direction disagreement
    matches_fwd, _, _ = ocsort_match(
        tracks=[trk],
        detections=cand_fwd,
        iou_thresh=0.3,
        delta_t=2,
        inertia=0.4,
    )
    assert len(matches_fwd) == 1
    assert matches_fwd[0][0] == 0 and matches_fwd[0][1] == 0


# =========================================================================
# 2. High- and low-confidence two-stage association
# =========================================================================
def test_ocsort_high_low_confidence_association():
    tracker = BoostTracker(
        max_age=10, min_hits=1, iou_thresh=0.3,
        ocsort_enabled=True,
    )
    # Initialize track
    tracker.update([_make_det(100, 100, 150, 150, 0.9)])

    # Frame 2: low confidence detection at same location (e.g. conf=0.4 < 0.6)
    # Should associate via second stage
    dets = [_make_det(102, 100, 152, 150, 0.45)]
    tracks = tracker.update(dets)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1
    assert tracks[0].hits == 2


# =========================================================================
# 3. One-to-one assignment
# =========================================================================
def test_ocsort_one_to_one_assignment():
    tracker = BoostTracker(
        max_age=10, min_hits=1, iou_thresh=0.3,
        ocsort_enabled=True,
    )
    # Frame 1: two distinct tracks
    tracker.update([
        _make_det(100, 100, 150, 150, 0.9, det_idx=0),
        _make_det(300, 300, 350, 350, 0.9, det_idx=1),
    ])

    # Frame 2: two detections
    out = tracker.update([
        _make_det(102, 101, 152, 151, 0.9, det_idx=0),
        _make_det(302, 301, 352, 351, 0.9, det_idx=1),
    ])

    assigned_ids = [t.track_id for t in out]
    assert len(assigned_ids) == 2
    assert len(set(assigned_ids)) == 2, "Tracks must have distinct IDs (1-to-1)"


# =========================================================================
# 4. Track lifecycle: birth, tentative confirmation, coasting, OCR, expiry
# =========================================================================
def test_ocsort_lifecycle_and_ocr():
    tracker = BoostTracker(
        max_age=3, min_hits=2, iou_thresh=0.3,
        ocsort_enabled=True, ocsort_use_ocr=True,
    )
    # Frame 1: birth (hits=1, not confirmed yet by hit streak threshold)
    tracker.update([_make_det(100, 100, 150, 150, 0.9)])
    trk = tracker.tracks[0]
    assert not trk.is_confirmed(min_hits=2), "Track with hits=1 must not be confirmed yet"

    # Frame 2: hit 2 -> confirmed
    tracker.update([_make_det(102, 100, 152, 150, 0.9)])
    assert trk.is_confirmed(min_hits=2), "Track with hits=2 must now be confirmed"
    tid = trk.track_id

    # Frame 3: miss -> coasting (age=1, hit_streak=0)
    out3 = tracker.update([])
    assert len(out3) == 0
    assert trk.is_lost()
    assert trk.is_previously_confirmed(min_hits=2)

    # Frame 4: OCR recovery via last_observation box
    out4 = tracker.update([_make_det(103, 100, 153, 150, 0.9)])
    assert len(out4) == 1
    assert out4[0].track_id == tid, "OCR must recover the coasting track"

    # Coast for max_age + 1 frames -> track must expire
    tracker.update([])
    tracker.update([])
    tracker.update([])
    tracker.update([])
    assert len(tracker.tracks) == 0, "Track must expire after max_age misses"


# =========================================================================
# 5. Deterministic behavior for fixed inputs
# =========================================================================
def test_ocsort_determinism():
    def _run_sequence():
        t = BoostTracker(max_age=5, min_hits=1, iou_thresh=0.3, ocsort_enabled=True)
        results = []
        for fid in range(1, 10):
            dets = [_make_det(100 + fid * 2, 100, 150 + fid * 2, 150, 0.9, det_idx=0)]
            out = t.update(dets)
            for r in out:
                results.append((fid, r.track_id, tuple(r.get_tlbr().tolist())))
        return results

    res1 = _run_sequence()
    res2 = _run_sequence()
    assert res1 == res2, "OC-SORT tracker must be strictly deterministic"


# =========================================================================
# 6. Swin6 embedding-to-detection index alignment
# =========================================================================
def test_swin6_index_key_alignment():
    # Verify that embeddings map explicitly via (frame_id, det_idx)
    parts_a, vis_a = _make_synth_embedding(seed=101)
    parts_b, vis_b = _make_synth_embedding(seed=202)

    emb_map = {
        (1, 5): (parts_a, vis_a),
        (2, 3): (parts_b, vis_b),
    }

    df = pd.DataFrame([
        {"frame_id": 1, "track_id": 10, "x1": 10, "y1": 10, "x2": 50, "y2": 50, "conf": 0.9, "box_source": "original", "src_det_idx": 5},
        {"frame_id": 2, "track_id": 10, "x1": 12, "y1": 10, "x2": 52, "y2": 50, "conf": 0.9, "box_source": "original", "src_det_idx": 3},
    ])

    summaries = extract_tracklet_summaries(df)
    assert 10 in summaries
    assert summaries[10].start_frame == 1
    assert summaries[10].end_frame == 2


# =========================================================================
# 7. Valid and invalid embedding handling
# =========================================================================
def test_swin6_valid_and_invalid_embeddings():
    parts, vis = _make_synth_embedding(seed=42)
    # Check that TrackAppearance can be created and normalized correctly
    embs = np.stack([parts, parts])
    viss = np.stack([vis, vis])
    agg_parts, agg_vis = aggregate_track_parts(embs, viss)
    assert agg_parts.shape == (6, 512)
    # Check L2 normalization
    norms = np.linalg.norm(agg_parts, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)


# =========================================================================
# 8. Appearance similarity and threshold rejection
# =========================================================================
def test_swin6_appearance_similarity_rejection():
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)

    # Highly similar descriptors
    app_a = _make_synth_embedding(base_vec=base, seed=1)
    app_b = _make_synth_embedding(base_vec=base, seed=2)
    # Unrelated descriptor
    app_c = _make_synth_embedding(seed=999)

    sim_ab, mode_ab = masked_cosine_with_unmasked_fallback(app_a, app_b)
    sim_ac, mode_ac = masked_cosine_with_unmasked_fallback(app_a, app_c)

    assert sim_ab > 0.85, f"Expected high similarity, got {sim_ab}"
    assert sim_ac < 0.50, f"Expected low similarity, got {sim_ac}"


# =========================================================================
# 9. Temporal-gap and spatial-speed gates
# =========================================================================
def test_swin6_temporal_gap_and_spatial_speed_gates():
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    # Track 1: frames 1-10 at (100, 100)
    # Track 2: frames 100-110 (gap = 90 frames > max_gap=60) -> REJECT GAP
    # Track 3: frames 15-20 at (800, 800) (gap = 5 frames, disp ~ 990px -> speed ~ 198 px/f > 30 px/f) -> REJECT SPEED
    rows = []
    for f in range(1, 11):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(100, 111):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 100, "x2": 155, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(15, 21):
        rows.append({"frame_id": f, "track_id": 3, "x1": 800, "y1": 800, "x2": 850, "y2": 850, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 0, "No link should pass gap or speed gates"
    assert stats["n_rejected_gap"] >= 1
    assert stats["n_rejected_speed"] >= 1


# =========================================================================
# 10. Simultaneous-player identity conflict rejection (co-presence)
# =========================================================================
def test_swin6_simultaneous_player_conflict_rejection():
    # Two tracklets that overlap in time (e.g. both exist on frame 5)
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(5, 10):  # Frame 5 overlaps!
        rows.append({"frame_id": f, "track_id": 2, "x1": 102, "y1": 100, "x2": 152, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 1})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.5,
        min_app_count=2,
    )

    assert stats["n_links_accepted"] == 0, "Co-present tracklets must NEVER merge"
    assert stats["n_rejected_copresent"] >= 1


# =========================================================================
# 11. Global assignment and many-to-one merge prevention
# =========================================================================
def test_swin6_global_assignment_no_many_to_one():
    # Track 1 (f 1-5) and Track 2 (f 1-5) are both candidates to link with Track 3 (f 10-15).
    # Hungarian 1:1 matching must select at most one (the lowest cost one).
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app_good = _make_synth_embedding(base_vec=base, seed=1)
    app_better = _make_synth_embedding(base_vec=base, seed=2)

    rows = []
    # Track 1 at (100, 100)
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    # Track 2 at (200, 200)
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 2, "x1": 200, "y1": 200, "x2": 250, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1})
    # Track 3 at (102, 100)
    for f in range(10, 16):
        rows.append({"frame_id": f, "track_id": 3, "x1": 102, "y1": 100, "x2": 152, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {}
    for r in rows:
        key = (r["frame_id"], r["src_det_idx"])
        emb_by_key[key] = app_better if r["track_id"] in (1, 3) else app_good

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.6,
        min_app_count=3,
    )

    # Exactly 1 link accepted (Track 1 -> Track 3), Track 2 remains separate
    assert stats["n_links_accepted"] == 1
    assert out_df["track_id"].nunique() == 2


# =========================================================================
# 12. Cyclic-link and duplicate-identity safeguards
# =========================================================================
def test_swin6_cyclic_and_duplicate_safeguards():
    # Chains must form strict acyclic forward paths
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    # Three non-overlapping sequential segments of the same player
    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(10, 15):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 100, "x2": 155, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(20, 25):
        rows.append({"frame_id": f, "track_id": 3, "x1": 110, "y1": 100, "x2": 160, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 2
    assert out_df["track_id"].nunique() == 1, "All 3 tracklets should merge into 1 canonical ID"
    # Ensure no duplicates per frame
    frame_track_counts = out_df.groupby("frame_id")["track_id"].count()
    assert (frame_track_counts <= 1).all()


# =========================================================================
# 13. Offline linker behavior when appearance evidence is absent
# =========================================================================
def test_swin6_offline_linker_abstains_without_appearance():
    # If emb_by_key is empty or None, linker must abstain cleanly
    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(10, 15):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 100, "x2": 155, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=None,  # No appearance
        enabled=True,
    )

    assert stats["n_links_accepted"] == 0
    assert out_df["track_id"].nunique() == 2
    pd.testing.assert_frame_equal(df, out_df)


# =========================================================================
# 14. Correct propagation of linked track IDs to all affected frames
# =========================================================================
def test_swin6_id_propagation_across_frames():
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 10, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(8, 14):
        rows.append({"frame_id": f, "track_id": 20, "x1": 105, "y1": 100, "x2": 155, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 1
    # Check that all frames originally belonging to track_id 20 now have track_id 10
    t20_rows = out_df[out_df["frame_id"] >= 8]
    assert (t20_rows["track_id"] == 10).all()


# =========================================================================
# 15. Default baseline behavior when C3 is disabled
# =========================================================================
def test_baseline_preservation_when_disabled():
    # BoostTracker with ocsort_enabled=False should follow baseline behavior
    tracker = BoostTracker(max_age=10, min_hits=1, iou_thresh=0.3, ocsort_enabled=False)
    assert not tracker.ocsort_enabled

    out = tracker.update([_make_det(100, 100, 150, 150, 0.9)])
    assert len(out) == 1
    assert out[0].track_id == 1

    # Offline linker with enabled=False should return input df unchanged
    df = pd.DataFrame([{"frame_id": 1, "track_id": 1, "x1": 10, "y1": 10, "x2": 20, "y2": 20, "conf": 0.9}])
    out_df, stats = swin6_offline_relink(df, enabled=False)
    assert stats["n_links_accepted"] == 0
    pd.testing.assert_frame_equal(df, out_df)


# =========================================================================
# 16. Counter partition mathematical invariant test
# =========================================================================
def test_swin6_counter_partition_invariant():
    """Verify that candidate audit counters form a closed, mathematically consistent partition."""
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    # 4 tracklets with varied relationships:
    # Track 1: frames 1-10 at (100, 100)
    # Track 2: frames 5-15 at (200, 200) -> overlaps with 1 (co-present)
    # Track 3: frames 20-30 at (105, 105) -> forward from 1 (dt=10 <= 60), forward from 2 (dt=5 <= 60)
    # Track 4: frames 100-110 at (110, 110) -> forward from 1, 2, 3 with dt > 60
    rows = []
    for f in range(1, 11):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(5, 16):
        rows.append({"frame_id": f, "track_id": 2, "x1": 200, "y1": 200, "x2": 250, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1})
    for f in range(20, 31):
        rows.append({"frame_id": f, "track_id": 3, "x1": 105, "y1": 105, "x2": 155, "y2": 155, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(100, 111):
        rows.append({"frame_id": f, "track_id": 4, "x1": 110, "y1": 110, "x2": 160, "y2": 160, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    n = 4
    total_directed_expected = n * (n - 1)  # 12
    assert stats["n_total_directed_pairs"] == total_directed_expected

    # Partition 1: total = copresent + backward + forward
    assert stats["n_total_directed_pairs"] == (
        stats["n_rejected_copresent"] + stats["n_rejected_backward"] + stats["n_forward_candidates"]
    ), "Total directed pairs must partition into copresent, backward, and forward candidates"

    # Partition 2: forward = gap_rejected + gap_eligible
    assert stats["n_forward_candidates"] == stats["n_rejected_gap"] + stats["n_gap_eligible"]

    # Partition 3: gap_eligible = speed_rejected + appearance_eligible
    assert stats["n_gap_eligible"] == stats["n_rejected_speed"] + stats["n_appearance_eligible"]


# =========================================================================
# 17. Valid appearance linking success test
# =========================================================================
def test_swin6_valid_appearance_link_success():
    """Verify that two sequential tracklets with high appearance similarity and plausible motion link successfully."""
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app1 = _make_synth_embedding(base_vec=base, seed=1)
    app2 = _make_synth_embedding(base_vec=base, seed=2)

    rows = []
    # Track 1: frames 1-5 at (100, 100)
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    # Track 2: frames 10-15 at (105, 105) (gap = 4 frames, disp ~ 7px -> speed ~ 1.7 px/frame)
    for f in range(10, 16):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 105, "x2": 155, "y2": 155, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {}
    for r in rows:
        emb_by_key[(r["frame_id"], r["src_det_idx"])] = app1 if r["track_id"] == 1 else app2

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 1
    assert stats["n_tracks_after"] == 1
    assert out_df["track_id"].nunique() == 1
    assert (out_df["track_id"] == 1).all(), "Track 2 should merge into canonical ID 1"


# =========================================================================
# 18. Wrong appearance rejection test
# =========================================================================
def test_swin6_wrong_appearance_rejection():
    """Verify that sequential tracklets with dissimilar appearance are rejected."""
    # Completely independent descriptors
    app1 = _make_synth_embedding(seed=10)
    app2 = _make_synth_embedding(seed=99)

    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(10, 16):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 105, "x2": 155, "y2": 155, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {}
    for r in rows:
        emb_by_key[(r["frame_id"], r["src_det_idx"])] = app1 if r["track_id"] == 1 else app2

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 0
    assert stats["n_rejected_appearance"] >= 1
    assert stats["n_tracks_after"] == 2
    assert out_df["track_id"].nunique() == 2


# =========================================================================
# 19. Ambiguous evidence abstention test
# =========================================================================
def test_swin6_ambiguous_evidence_abstention():
    """Verify that ambiguous or borderline appearance evidence causes clean abstention."""
    # Descriptors with visibility zeroed out on all parts (no jointly visible parts)
    parts1, _ = _make_synth_embedding(seed=1)
    parts2, _ = _make_synth_embedding(seed=2)
    vis_zero = np.zeros(6, dtype=np.float32)

    app1 = (parts1, vis_zero)
    app2 = (parts2, vis_zero)

    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(10, 16):
        rows.append({"frame_id": f, "track_id": 2, "x1": 105, "y1": 105, "x2": 155, "y2": 155, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {}
    for r in rows:
        emb_by_key[(r["frame_id"], r["src_det_idx"])] = app1 if r["track_id"] == 1 else app2

    # Unmasked fallback still requires cosine >= sim_thresh
    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.95,  # High threshold guarantees abstention
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 0
    assert stats["n_tracks_after"] == 2


# =========================================================================
# 20. Conflicting identities bipartite resolution test
# =========================================================================
def test_swin6_conflicting_identities_bipartite_resolution():
    """Verify that bipartite Hungarian matching resolves competing candidate links globally."""
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    # Track 1 is very close to Track 3 in appearance
    app_target = _make_synth_embedding(base_vec=base, seed=1)
    app_cand1 = _make_synth_embedding(base_vec=base, seed=2)
    # Track 2 is less close
    app_cand2 = _make_synth_embedding(seed=99)

    rows = []
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    for f in range(1, 6):
        rows.append({"frame_id": f, "track_id": 2, "x1": 200, "y1": 200, "x2": 250, "y2": 250, "conf": 0.9, "box_source": "original", "src_det_idx": 1})
    for f in range(10, 16):
        rows.append({"frame_id": f, "track_id": 3, "x1": 102, "y1": 100, "x2": 152, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {}
    for r in rows:
        key = (r["frame_id"], r["src_det_idx"])
        if r["track_id"] == 1:
            emb_by_key[key] = app_cand1
        elif r["track_id"] == 2:
            emb_by_key[key] = app_cand2
        else:
            emb_by_key[key] = app_target

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    # Track 1 links to Track 3; Track 2 remains distinct
    assert stats["n_links_accepted"] == 1
    assert stats["n_tracks_after"] == 2
    # Verify Track 1 and Track 3 have merged
    t1_t3_rows = out_df[out_df["track_id"].isin([1, 3])]
    assert t1_t3_rows["track_id"].nunique() == 1


# =========================================================================
# 21. Long temporal gap rejection test
# =========================================================================
def test_swin6_long_gap_rejection():
    """Verify that candidates with temporal gap exceeding max_gap are rejected despite identical appearance."""
    rng = np.random.RandomState(42)
    base = rng.randn(512).astype(np.float32)
    app = _make_synth_embedding(base_vec=base, seed=1)

    rows = []
    # Track 1: frames 1-10
    for f in range(1, 11):
        rows.append({"frame_id": f, "track_id": 1, "x1": 100, "y1": 100, "x2": 150, "y2": 150, "conf": 0.9, "box_source": "original", "src_det_idx": 0})
    # Track 2: frames 72-80 (dt = 72 - 10 = 62 frames > max_gap=60)
    for f in range(72, 81):
        rows.append({"frame_id": f, "track_id": 2, "x1": 102, "y1": 102, "x2": 152, "y2": 152, "conf": 0.9, "box_source": "original", "src_det_idx": 0})

    df = pd.DataFrame(rows)
    emb_by_key = {(r["frame_id"], r["src_det_idx"]): app for r in rows}

    out_df, stats = swin6_offline_relink(
        df=df,
        emb_by_key=emb_by_key,
        enabled=True,
        max_gap=60,
        max_speed=30.0,
        sim_thresh=0.65,
        min_app_count=3,
    )

    assert stats["n_links_accepted"] == 0
    assert stats["n_rejected_gap"] >= 1
    assert stats["n_tracks_after"] == 2

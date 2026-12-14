"""
Phase 2 Task 2.2 regression tests: rolling-memory expiry anchored on the genuine tracklet end (R6).

A  sparse evidence, long trajectory (crops end 100 s, genuine end 120 s, query 138 s)
B  long active trajectory with early crops; active overlap still excluded
C  expiry boundary at exactly 30 s after the genuine end and just beyond
D  35 s after the genuine end: no recent-tracklet candidate
E  synthetic tail does not extend the genuine retention anchor
F  sparse evidence looks sequential but the full trajectories overlap
G  CAUSAL: no future tracklets, and retention equals a rule computed from past observations only
H  chronological sweep equals the reference replay under the corrected semantics
I  entry cap and byte budget enforced; capacity eviction distinct from time expiry; no resurrection
J  persistent gallery independent of rolling expiry
K  missing / inconsistent / unusable endpoint metadata handled explicitly
L  determinism, run signature and historical algorithm-version invalidation

Integration tests import only symbols that existed before Task 2.2, so this file can be run against the old
implementation to show the premature-expiry regressions; unit tests import the new classes locally.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

import src.identity.reconciliation as recon_mod
from src.identity import ReconciliationConfig, RosterManager, ShadowReconciliationService, submit_identity_decision
from src.identity.player_memory import PlayerIdentityMemory
from src.identity.reference_index import build_reference_embedding_index
from src.identity.rolling_memory import MemoryPolicy
from test_canonical_player_mapping import _jpg_bytes, _setup_prompt08_workspace, _unit_parts

FPS = 30.0
W = 30.0


def _trk(track_id: int, crops: List[float], dim: int, genuine: Optional[List[float]] = None,
         synthetic: Optional[List[float]] = None) -> Dict[str, Any]:
    """Tracklet whose first three samples become evidence crops; further samples are genuine Stage 9 rows only."""
    assert len(crops) == 3
    times = list(crops) + list(genuine or [])
    return {
        "track_id": track_id,
        "samples": [{"frame_id": int(round(t * FPS)), "timestamp_seconds": t, "weights": {dim: 1.0}} for t in times],
        "synthetic_frames": [int(round(t * FPS)) for t in (synthetic or [])],
    }


def _run(ws, mode: str, **cfg) -> Dict[str, Any]:
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    return svc.generate_tracklet_candidates(
        ws["job_id"], config=ReconciliationConfig(reconciliation_mode=mode, force_rebuild=True, **cfg)
    )


def _pairs(run) -> Dict[tuple, Dict[str, Any]]:
    return {(c["source_tracklet_id"], c["target_tracklet_id"]): c for c in run["candidates"]
            if c["candidate_type"] == "TRACKLET_REAPPEARANCE_CANDIDATE"}


def _exclusion_reasons(run, src: str, dst: str) -> set:
    return {e["exclusion_reason"] for e in run["exclusions"]
            if e["source_tracklet_id"] == src and e.get("target_id") == dst}


# ---------------------------------------------------------------------------
# A. Sparse evidence, long trajectory (the mandatory controlled example)
# ---------------------------------------------------------------------------
def test_a_sparse_evidence_long_trajectory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(101, [80.0, 90.0, 100.0], 5, genuine=[110.0, 120.0]),   # last crop 100 s, genuine end 120 s
        _trk(102, [138.0, 144.0, 150.0], 5),                         # query starts at 138 s
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        cand = _pairs(_run(ws, mode)).get(("trk_0102", "trk_0101"))
        assert cand is not None, f"{mode}: A expired at its last crop instead of its genuine end"
        assert cand["temporal_gap_seconds"] == pytest.approx(18.0)
        assert cand["genuine_temporal_gap_seconds"] == pytest.approx(18.0)
        assert cand["target_last_evidence_timestamp"] == pytest.approx(100.0)       # provenance unchanged
        assert cand["target_last_genuine_observation_timestamp"] == pytest.approx(120.0)
        assert cand["retained_by_genuine_observation_anchor"] is True
        assert cand["target_player_id"] is None and cand["canonical_player_id"] is None
        assert cand["human_review_required"] is True and cand["shadow_mode"] is True


# ---------------------------------------------------------------------------
# B. Long active trajectory
# ---------------------------------------------------------------------------
def test_b_long_active_trajectory_with_early_crops(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(201, [0.0, 5.0, 10.0], 5, genuine=[20.0 + 10.0 * i for i in range(9)]),  # active 0–100 s
        _trk(202, [50.0, 55.0, 60.0], 5),     # appears while 201 is still active
        _trk(203, [115.0, 120.0, 125.0], 5),  # appears 15 s after 201's genuine end
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        pairs = _pairs(run)
        assert ("trk_0203", "trk_0201") in pairs, mode
        assert pairs[("trk_0203", "trk_0201")]["genuine_temporal_gap_seconds"] == pytest.approx(15.0)
        # The active trajectory is retained but never offered as a completed reappearance.
        assert ("trk_0202", "trk_0201") not in pairs
        assert _exclusion_reasons(run, "trk_0202", "trk_0201") == {"TEMPORAL_OVERLAP_CONFLICT"}


# ---------------------------------------------------------------------------
# C. Boundary, D. extended gap
# ---------------------------------------------------------------------------
def test_c_expiry_boundary_after_genuine_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(301, [50.0, 60.0, 70.0], 5, genuine=[85.0, 100.0]), _trk(302, [130.0, 133.0, 136.0], 5),    # 30.0 s
        _trk(303, [300.0, 310.0, 320.0], 7, genuine=[330.0, 340.0]), _trk(304, [370.5, 373.0, 376.0], 7),  # 30.5 s
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        pairs = _pairs(_run(ws, mode, max_short_window_seconds=W))
        assert ("trk_0302", "trk_0301") in pairs, mode
        assert pairs[("trk_0302", "trk_0301")]["genuine_temporal_gap_seconds"] == pytest.approx(30.0)
        assert ("trk_0304", "trk_0303") not in pairs, mode


def test_d_35s_after_genuine_end_not_recent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(401, [80.0, 90.0, 100.0], 5, genuine=[110.0, 120.0]), _trk(402, [155.0, 158.0, 160.0], 5),
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert ("trk_0402", "trk_0401") not in _pairs(run)
        assert all(c["temporal_gap_seconds"] is None or c["temporal_gap_seconds"] <= W for c in run["candidates"]
                   if c["source_gallery_type"] == "RECENT_ROLLING_MEMORY")


# ---------------------------------------------------------------------------
# E. Synthetic tail
# ---------------------------------------------------------------------------
def test_e_synthetic_tail_does_not_extend_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        # Genuine observations end at 120 s; synthetic backfill continues to 140 s.
        _trk(501, [100.0, 105.0, 110.0], 5, genuine=[120.0], synthetic=[121.0 + i for i in range(20)]),
        # Query at 160 s: 20 s after the synthetic end but 40 s after the last genuine observation.
        _trk(502, [160.0, 163.0, 166.0], 5),
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        assert ("trk_0502", "trk_0501") not in _pairs(_run(ws, mode)), mode

    from src.identity.reconciliation import ShadowReconciliationService as Svc
    out_dir = ws["store"].get_job_output_dir(ws["match_id"], ws["job_id"])
    from src.identity.evidence_access import load_evidence
    evidence, _ = load_evidence(ws["store"], ws["match_id"], ws["job_id"], "samples")
    index, status = Svc._build_genuine_retention(out_dir, evidence, FPS, W)
    assert status == "AVAILABLE"
    assert index.final_genuine_observation_seconds("trk_0501") == pytest.approx(120.0)
    idx = json.loads((out_dir / "identity" / "tracklets_index.json").read_text(encoding="utf-8"))
    extent = next(t for t in idx["tracklets"] if t["tracklet_id"] == "trk_0501")
    assert extent["last_timestamp_s"] == pytest.approx(140.0)  # full extent still includes synthetic rows


# ---------------------------------------------------------------------------
# F. Temporal overlap hidden by sparse evidence
# ---------------------------------------------------------------------------
def test_f_sparse_evidence_cannot_hide_overlap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(601, [80.0, 90.0, 95.0], 5, genuine=[110.0, 130.0, 150.0]),  # crops end 95 s, on screen until 150 s
        _trk(602, [130.0, 135.0, 140.0], 5),
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert ("trk_0602", "trk_0601") not in _pairs(run)
        assert _exclusion_reasons(run, "trk_0602", "trk_0601") == {"TEMPORAL_OVERLAP_CONFLICT"}


# ---------------------------------------------------------------------------
# G. CAUSAL future-information protection
# ---------------------------------------------------------------------------
def test_g_causal_integration_no_future_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(701, [80.0, 90.0, 100.0], 5, genuine=[120.0]),
        _trk(702, [138.0, 144.0, 150.0], 5),
        _trk(703, [160.0, 165.0, 170.0], 5),
    ])
    pairs = _pairs(_run(ws, "CAUSAL"))
    assert ("trk_0702", "trk_0701") in pairs
    assert ("trk_0702", "trk_0703") not in pairs
    assert all(c["genuine_temporal_gap_seconds"] is None or c["genuine_temporal_gap_seconds"] > 0 for c in pairs.values())


def _random_world(seed: int, n_tracklets: int = 12):
    """Random genuine frame sets (with internal gaps, some longer than the window) and samples on genuine frames."""
    rng = random.Random(seed)
    frames: Dict[str, List[int]] = {}
    samples: List[Dict[str, Any]] = []
    for t in range(n_tracklets):
        tid = f"trk_{t:04d}"
        cursor = rng.randint(0, 3000)
        fs: List[int] = []
        for _ in range(rng.randint(1, 4)):
            run = rng.randint(1, 300)
            fs.extend(range(cursor, cursor + run))
            cursor += run + rng.choice([1, 30, 200, 600, 1200])  # gaps from 1 frame to 40 s
        frames[tid] = fs
        for k, f in enumerate(sorted(rng.sample(fs, min(len(fs), rng.randint(1, 4))))):
            samples.append({"match_id": "m", "job_id": "j", "tracklet_id": tid, "sample_id": f"{tid}_{k}",
                            "frame_id": f, "timestamp_seconds": f / FPS, "player_id": "p", "review_id": "r",
                            "canonical_player_id": "p"})
    return frames, samples


def _causal_present(tid, frames, samples, t, window):
    """Brute force from past information only: latest sample <= t, and no genuine silence > window since it."""
    own = sorted(s["frame_id"] / FPS for s in samples if s["tracklet_id"] == tid and s["timestamp_seconds"] <= t)
    if not own:
        return False
    obs = sorted(f / FPS for f in frames[tid] if own[-1] - 1e-9 <= f / FPS <= t + 1e-9)
    points = obs + [t]
    return all(b - a <= window + 1e-9 for a, b in zip(points, points[1:]))


@pytest.mark.parametrize("mode", ["CAUSAL", "RETROSPECTIVE"])
def test_g_retention_uses_only_past_observations(mode: str):
    from src.identity.rolling_memory import ChronologicalRollingReplay, GenuineRetentionIndex

    for seed in range(6):
        frames, samples = _random_world(seed)
        policy = MemoryPolicy(identity_memory_short_window_seconds=W, max_short_entries=5000,
                              short_term_max_bytes=16_777_216)
        retention = GenuineRetentionIndex.from_genuine_frames(frames, FPS, W)
        sweep = ChronologicalRollingReplay(samples, "m", "j", policy, mode, retention=retention)
        for t in sorted(random.Random(seed).uniform(0, 160) for _ in range(60)):
            present = {e["tracklet_id"]: e for e in sweep.advance_to(t)}
            for tid in frames:
                assert (tid in present) == _causal_present(tid, frames, samples, t, W), (seed, t, tid)
            for e in present.values():
                assert e["last_genuine_observation_timestamp"] <= t + 1e-9
                assert all(s["timestamp_seconds"] <= t for s in e["samples"])
                if mode == "CAUSAL":
                    assert e["canonical_player_id"] is None


# ---------------------------------------------------------------------------
# H. Reference replay equivalence, I. capacity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["CAUSAL", "RETROSPECTIVE"])
@pytest.mark.parametrize("cap,budget,window", [(5000, 16_777_216, 30.0), (3, 16_777_216, 10.0), (5000, 6000, 30.0)])
def test_h_sweep_equals_reference_replay(mode: str, cap: int, budget: int, window: float):
    from src.identity.rolling_memory import ChronologicalRollingReplay, GenuineRetentionIndex, replay_evidence

    policy = MemoryPolicy(identity_memory_short_window_seconds=window, max_short_entries=cap, short_term_max_bytes=budget)
    for seed in range(5):
        frames, samples = _random_world(100 + seed)
        retention = GenuineRetentionIndex.from_genuine_frames(frames, FPS, window)
        sweep = ChronologicalRollingReplay(samples, "m", "j", policy, mode, retention=retention)
        for t in sorted(random.Random(seed).uniform(0, 160) for _ in range(50)):
            ref = replay_evidence(samples, "m", "j", policy, t, mode, retention=retention).get_recent_tracklets()
            assert json.dumps(sweep.advance_to(t), sort_keys=True) == json.dumps(ref, sort_keys=True), (seed, t)
        assert sweep.rewinds == 0


def test_i_capacity_and_byte_budget_enforced():
    from src.identity.rolling_memory import GenuineRetentionIndex, RetentionAnchoredRollingMemory

    # Five long-lived tracklets, all genuinely active 0–100 s, each with one early crop.
    frames = {f"trk_{i:04d}": list(range(0, 3001)) for i in range(5)}
    retention = GenuineRetentionIndex.from_genuine_frames(frames, FPS, W)
    cache = RetentionAnchoredRollingMemory("m", "j", MemoryPolicy(max_short_entries=3), retention)
    for i in range(5):
        cache.add_or_update_tracklet({"match_id": "m", "job_id": "j", "tracklet_id": f"trk_{i:04d}",
                                      "sample_id": f"s{i}", "frame_id": 30 * i, "timestamp_seconds": float(i)})
        assert len(cache.entries) <= 3
    stats = cache.get_retention_statistics()
    assert stats["capacity_evicted_entries"] == 2 and stats["time_expired_entries"] == 0
    assert stats["peak_entries"] == 3
    evicted = {f"trk_{i:04d}" for i in range(5)} - set(cache.entries)
    cache.expire_before(60.0)  # still genuinely active: no time expiry, and no resurrection of evicted entries
    assert evicted.isdisjoint(cache.entries) and len(cache.entries) == 3
    cache.expire_before(140.0)  # 40 s after the genuine end (100 s): time expiry
    assert cache.entries == {} and cache.get_retention_statistics()["time_expired_entries"] == 3

    small = RetentionAnchoredRollingMemory("m", "j", MemoryPolicy(short_term_max_bytes=900), retention)
    for i in range(5):
        small.add_or_update_tracklet({"match_id": "m", "job_id": "j", "tracklet_id": f"trk_{i:04d}",
                                      "sample_id": f"s{i}", "frame_id": 30 * i, "timestamp_seconds": float(i)})
        assert small.bytes <= 900
    assert small.get_retention_statistics()["capacity_evicted_entries"] >= 1


# ---------------------------------------------------------------------------
# J. Persistent gallery independence
# ---------------------------------------------------------------------------
def test_j_rolling_expiry_preserves_persistent_gallery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(801, [10.0, 15.0, 20.0], 0, genuine=[40.0, 60.0]),
        _trk(802, [200.0, 205.0, 210.0], 0),
    ])
    st, mid, jid, p1 = ws["store"], ws["match_id"], ws["job_id"], ws["p1"]["player_id"]
    ref = st.save_reference_image(mid, original_filename="p1_body.jpg", content=_jpg_bytes(77),
                                  category="Individual player photographs", team="Canonical FC")
    RosterManager(st).update_player(mid, p1, reference_asset_ids=[*ws["p1"]["reference_asset_ids"], ref.asset_id])
    build_reference_embedding_index(mid, jid, store=st,
                                    feature_extractor=lambda path: (_unit_parts({0: 1.0}), np.zeros(6, dtype=np.float32)))
    submit_identity_decision(mid, job_id=jid, track_id=801, action="manual_assign", player_id=p1, store=st)
    mem = PlayerIdentityMemory(mid, store=st)
    before = mem._ready()
    assert before["confirmed_prototypes"] and before["static_references"]
    root = st.safe_resolve(Path("matches") / mid / "identity_memory")
    snap = lambda: {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
                    for p in root.rglob("*") if p.is_file()}
    hashes = snap()
    history = (st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")).read_bytes()
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert run["run_metrics"]["rolling_memory_replay"]["time_expired_entries"] >= 1
    assert snap() == hashes
    assert mem._ready()["confirmed_prototypes"] == before["confirmed_prototypes"]
    assert (st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")).read_bytes() == history
    retro = _run(ws, "RETROSPECTIVE")
    assert any(c["candidate_type"] == "PLAYER_REAPPEARANCE_CANDIDATE" and c["source_tracklet_id"] == "trk_0802"
               and c["target_player_id"] == p1 for c in retro["candidates"])


# ---------------------------------------------------------------------------
# K. Missing / inconsistent / unusable endpoint metadata
# ---------------------------------------------------------------------------
def test_k_endpoint_metadata_validation_and_fallback(tmp_path: Path):
    from src.identity.reconciliation import ShadowReconciliationService as Svc
    from src.identity.rolling_memory import GenuineRetentionIndex, RetentionAnchoredRollingMemory

    for bad_fps in (0.0, -1.0, float("nan"), None):
        with pytest.raises(ValueError):
            GenuineRetentionIndex({"t": [(0, 10)]}, bad_fps, W)
    with pytest.raises(ValueError):
        GenuineRetentionIndex({"t": [(0, 10), (5, 20)]}, FPS, W)  # overlapping intervals
    with pytest.raises(ValueError):
        GenuineRetentionIndex({"t": [(10, 5)]}, FPS, W)  # inverted

    retention = GenuineRetentionIndex.from_genuine_frames({"trk_0001": range(0, 3601)}, FPS, W)
    cache = RetentionAnchoredRollingMemory("m", "j", MemoryPolicy(), retention)
    base = {"match_id": "m", "job_id": "j"}
    cache.add_or_update_tracklet({**base, "tracklet_id": "trk_0002", "sample_id": "a", "frame_id": 300, "timestamp_seconds": 10.0})
    cache.add_or_update_tracklet({**base, "tracklet_id": "trk_0001", "sample_id": "b", "frame_id": 99999, "timestamp_seconds": 11.0})
    stats = cache.get_retention_statistics()
    assert stats["tracklets_missing_genuine_endpoint"] == 1        # trk_0002 absent from Stage 9 genuine rows
    assert stats["tracklets_with_inconsistent_genuine_endpoint"] == 1  # sample frame not a genuine frame
    entries = {e["tracklet_id"]: e for e in cache.get_recent_tracklets()}
    assert entries["trk_0002"]["retention_anchor_source"] == "EVIDENCE_SAMPLE_FALLBACK"
    assert entries["trk_0002"]["last_genuine_observation_timestamp"] is None
    cache.expire_before(41.0)  # fallback keeps the conservative crop-time rule: 41 - 10 > 30
    assert "trk_0002" not in cache.entries

    # Reconciliation-level guards: no FPS, Stage 9 not the evidence source, no synthetic flag.
    s9 = tmp_path / "stage_9_final.parquet"
    pd.DataFrame({"track_id": [1, 1], "frame_id": [0, 1], "is_synthetic": [False, False]}).to_parquet(s9, index=False)
    sha = hashlib.sha256(s9.read_bytes()).hexdigest()
    evidence = SimpleNamespace(sources=SimpleNamespace(stage_9_sha256=sha))
    assert Svc._build_genuine_retention(tmp_path, evidence, None, W) == (None, "UNAVAILABLE_NO_VALID_FPS")
    assert Svc._build_genuine_retention(tmp_path, SimpleNamespace(sources=SimpleNamespace(stage_9_sha256="0" * 64)),
                                        FPS, W) == (None, "UNAVAILABLE_STAGE9_NOT_EVIDENCE_SOURCE")
    index, status = Svc._build_genuine_retention(tmp_path, evidence, FPS, W)
    assert status == "AVAILABLE" and index.final_genuine_observation_seconds("trk_0001") == pytest.approx(1 / FPS)
    pd.DataFrame({"track_id": [1], "frame_id": [0]}).to_parquet(s9, index=False)
    evidence.sources.stage_9_sha256 = hashlib.sha256(s9.read_bytes()).hexdigest()
    assert Svc._build_genuine_retention(tmp_path, evidence, FPS, W) == (None, "UNAVAILABLE_NO_SYNTHETIC_FLAG")


# ---------------------------------------------------------------------------
# L. Determinism and historical compatibility
# ---------------------------------------------------------------------------
def test_l_determinism_signature_and_historical_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(901, [80.0, 90.0, 100.0], 5, genuine=[120.0]),
        _trk(902, [138.0, 144.0, 150.0], 5),
        _trk(903, [138.0, 141.0, 147.0], 6),  # same start time as 902: deterministic tie handling
    ])
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    first, second = _run(ws, "RETROSPECTIVE"), _run(ws, "RETROSPECTIVE")
    order = lambda r: [(c["candidate_id"], c["candidate_rank"], c["appearance_similarity"]) for c in r["candidates"]]  # noqa: E731
    assert first["manifest"]["reconciliation_run_id"] == second["manifest"]["reconciliation_run_id"]
    assert order(first) == order(second) and order(first)
    sig = first["manifest"]["input_signature"]
    assert sig["reconciliation_algorithm_version"] == recon_mod.RECONCILIATION_ALGORITHM_VERSION
    assert tuple(int(x) for x in sig["reconciliation_algorithm_version"].split(".")) >= (2, 2, 0)
    assert sig["rolling_retention_anchor"] == "GENUINE_TRACKLET_OBSERVATION"
    assert sig["rolling_retention_status"] == "AVAILABLE"
    assert first["run_metrics"]["rolling_retention_status"] == "AVAILABLE"
    assert first["run_metrics"]["candidates_recovered_by_genuine_retention"] >= 1
    reuse = svc.generate_tracklet_candidates(ws["job_id"], config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    assert reuse["idempotent_reuse"] is True

    monkeypatch.setattr(recon_mod, "RECONCILIATION_ALGORITHM_VERSION", "2.1.0")
    legacy_id = _run(ws, "RETROSPECTIVE")["manifest"]["reconciliation_run_id"]
    monkeypatch.undo()
    assert legacy_id != first["manifest"]["reconciliation_run_id"]
    assert svc.get_reconciliation_status(ws["job_id"], run_id=legacy_id)["run_health"] == "STALE_ALGORITHM_VERSION"
    again = svc.generate_tracklet_candidates(ws["job_id"], config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    assert again["manifest"]["reconciliation_run_id"] == first["manifest"]["reconciliation_run_id"]
    assert (svc._run_dir(legacy_id) / "manifest.json").is_file()

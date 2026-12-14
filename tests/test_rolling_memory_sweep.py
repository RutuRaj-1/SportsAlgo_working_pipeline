"""
Phase 2 Task 2.1 regression tests: chronological rolling identity memory (D1) and replay efficiency (R4).

A  mid-match 18 s reappearance found in CAUSAL and RETROSPECTIVE (fails on the end-of-match replay)
B  reappearances at the beginning, middle and end of a 10-minute match are all found retrospectively
C  a 35 s gap never qualifies through short-term (Path 1) retrieval
D  window boundary: exactly 30.0 s qualifies, 30.5 s does not
E  no future information in CAUSAL (later tracklets, post-cutoff samples, review labels)
F  temporal overlap stays excluded
G  sweeping/expiring the rolling cache never changes confirmed prototypes or static references
H  deterministic ordering, idempotent reuse, and algorithm-version invalidation of old runs
I  one chronological sweep per run: no per-query replay; sweep state equals a fresh replay
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import pytest

import src.identity.reconciliation as recon_mod
import src.identity.rolling_memory as rolling_mod
from src.identity import ReconciliationConfig, ShadowReconciliationService, submit_identity_decision
from src.identity.player_memory import PlayerIdentityMemory
from src.identity.rolling_memory import ChronologicalRollingReplay, MemoryPolicy, replay_evidence
import numpy as np

from src.identity import RosterManager
from src.identity.reference_index import build_reference_embedding_index
from test_canonical_player_mapping import _jpg_bytes, _setup_prompt08_workspace, _unit_parts

FPS = 30.0


def _trk(track_id: int, t0: float, t1: float, dim: int) -> Dict[str, Any]:
    """Tracklet observed from t0 to t1 (seconds) with appearance concentrated on one embedding dimension."""
    times = [t0, round((t0 + t1) / 2.0, 3), t1]
    return {
        "track_id": track_id,
        "samples": [{"frame_id": int(round(t * FPS)), "timestamp_seconds": t, "weights": {dim: 1.0}} for t in times],
    }


def _run(ws, mode: str, **cfg) -> Dict[str, Any]:
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    return svc.generate_tracklet_candidates(
        ws["job_id"], config=ReconciliationConfig(reconciliation_mode=mode, force_rebuild=True, **cfg)
    )


def _tracklet_pairs(run: Dict[str, Any]) -> Dict[tuple, Dict[str, Any]]:
    return {
        (c["source_tracklet_id"], c["target_tracklet_id"]): c
        for c in run["candidates"]
        if c["candidate_type"] == "TRACKLET_REAPPEARANCE_CANDIDATE"
    }


# ---------------------------------------------------------------------------
# A. Mid-match reappearance
# ---------------------------------------------------------------------------
def test_a_mid_match_18s_reappearance_in_both_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(101, 100.0, 120.0, 5),   # A ends at 120 s
        _trk(102, 138.0, 150.0, 5),   # B starts at 138 s (18 s gap)
        _trk(103, 590.0, 600.0, 9),   # the video continues to 600 s
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        pairs = _tracklet_pairs(_run(ws, mode))
        cand = pairs.get(("trk_0102", "trk_0101"))
        assert cand is not None, f"{mode}: missing mid-match A->B candidate; got {sorted(pairs)}"
        assert cand["temporal_gap_seconds"] == pytest.approx(18.0)
        assert cand["reconciliation_mode"] == mode
        assert cand["target_player_id"] is None and cand["human_review_required"] is True


# ---------------------------------------------------------------------------
# B. Beginning / middle / end
# ---------------------------------------------------------------------------
def test_b_reappearances_throughout_the_video(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(201, 0.0, 6.0, 4), _trk(202, 24.0, 30.0, 4),          # beginning, 18 s gap
        _trk(211, 280.0, 290.0, 6), _trk(212, 305.0, 310.0, 6),    # middle, 15 s gap
        _trk(221, 560.0, 570.0, 8), _trk(222, 588.0, 598.0, 8),    # end, 18 s gap
    ])
    pairs = _tracklet_pairs(_run(ws, "RETROSPECTIVE"))
    for src, dst, gap in (("trk_0202", "trk_0201", 18.0), ("trk_0212", "trk_0211", 15.0), ("trk_0222", "trk_0221", 18.0)):
        assert (src, dst) in pairs, f"missing {src}->{dst}; got {sorted(pairs)}"
        assert pairs[(src, dst)]["temporal_gap_seconds"] == pytest.approx(gap)


# ---------------------------------------------------------------------------
# C. Extended gap, D. boundary
# ---------------------------------------------------------------------------
def test_c_35s_gap_not_retrieved_by_short_term_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(301, 100.0, 120.0, 5), _trk(302, 155.0, 160.0, 5),
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert ("trk_0302", "trk_0301") not in _tracklet_pairs(run)
        assert all(c["source_gallery_type"] != "RECENT_ROLLING_MEMORY" or c["temporal_gap_seconds"] <= 30.0
                   for c in run["candidates"])


def test_d_window_boundary_inclusive_at_30s(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(401, 70.0, 100.0, 5), _trk(402, 130.0, 135.0, 5),     # gap exactly 30.0 s
        _trk(403, 300.0, 330.0, 7), _trk(404, 360.5, 365.0, 7),    # gap 30.5 s
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        pairs = _tracklet_pairs(_run(ws, mode, max_short_window_seconds=30.0))
        assert ("trk_0402", "trk_0401") in pairs
        assert pairs[("trk_0402", "trk_0401")]["temporal_gap_seconds"] == pytest.approx(30.0)
        assert ("trk_0404", "trk_0403") not in pairs


# ---------------------------------------------------------------------------
# E. Future-information leakage
# ---------------------------------------------------------------------------
def test_e_causal_has_no_future_information(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(501, 100.0, 120.0, 5), _trk(502, 138.0, 150.0, 5), _trk(503, 160.0, 170.0, 5),
    ])
    submit_identity_decision(ws["match_id"], job_id=ws["job_id"], track_id=501, action="manual_assign",
                             player_id=ws["p1"]["player_id"], store=ws["store"])
    run = _run(ws, "CAUSAL")
    pairs = _tracklet_pairs(run)
    # A query may only be matched to tracklets that ended before it started.
    for (src, dst), cand in pairs.items():
        assert cand["temporal_gap_seconds"] > 0
    assert ("trk_0502", "trk_0503") not in pairs
    assert ("trk_0502", "trk_0501") in pairs
    # CAUSAL never exposes review labels of the earlier tracklet
    assert pairs[("trk_0502", "trk_0501")]["target_tracklet_review_state"] is None

    # Sweep state at each cutoff never contains post-cutoff samples or review labels in CAUSAL
    manifest = PlayerIdentityMemory(ws["match_id"], store=ws["store"])._ready()
    sweep = ChronologicalRollingReplay(manifest["replay_samples"], ws["match_id"], ws["job_id"],
                                       MemoryPolicy.model_validate(manifest["policy"]), "CAUSAL")
    for cutoff in (100.0, 125.0, 138.0, 165.0):
        for entry in sweep.advance_to(cutoff):
            assert entry["canonical_player_id"] is None
            for s in entry["samples"]:
                assert s["timestamp_seconds"] <= cutoff
                assert "review_id" not in s and "player_id" not in s


# ---------------------------------------------------------------------------
# F. Temporal overlap
# ---------------------------------------------------------------------------
def test_f_temporal_overlap_remains_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(601, 100.0, 120.0, 5), _trk(602, 110.0, 130.0, 5),
    ])
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert ("trk_0602", "trk_0601") not in _tracklet_pairs(run)
        reasons = {e["exclusion_reason"] for e in run["exclusions"]
                   if e["source_tracklet_id"] == "trk_0602" and e.get("target_id") == "trk_0601"}
        assert reasons == {"TEMPORAL_OVERLAP_CONFLICT"}


# ---------------------------------------------------------------------------
# G. Long-term gallery preservation
# ---------------------------------------------------------------------------
def test_g_rolling_expiry_preserves_long_term_gallery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(701, 10.0, 20.0, 0), _trk(702, 200.0, 210.0, 0), _trk(703, 400.0, 410.0, 1),
    ])
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1 = ws["p1"]["player_id"]
    # Give p1 an individual body photograph so the static (pre-match) gallery is non-empty.
    ref = st.save_reference_image(mid, original_filename="p1_body.jpg", content=_jpg_bytes(77),
                                  category="Individual player photographs", team="Canonical FC")
    RosterManager(st).update_player(mid, p1, reference_asset_ids=[*ws["p1"]["reference_asset_ids"], ref.asset_id])
    build_reference_embedding_index(
        mid, jid, store=st,
        feature_extractor=lambda path: (_unit_parts({0: 1.0}), np.zeros(6, dtype=np.float32)),
    )
    submit_identity_decision(mid, job_id=jid, track_id=701, action="manual_assign", player_id=p1, store=st)
    mem = PlayerIdentityMemory(mid, store=st)
    before = mem._ready()
    assert before["confirmed_prototypes"], "fixture must hold a confirmed prototype"
    assert before["static_references"], "fixture must hold a static reference"
    root = st.safe_resolve(Path("matches") / mid / "identity_memory")
    hashes_before = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in root.rglob("*") if p.is_file()}

    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert run["run_metrics"]["rolling_memory_replay"]["samples_applied"] > 0
    after = mem._ready()
    assert after["confirmed_prototypes"] == before["confirmed_prototypes"]
    assert after["static_references"] == before["static_references"]
    assert after["memory_revision"] == before["memory_revision"]
    hashes_after = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in root.rglob("*") if p.is_file()}
    assert hashes_after == hashes_before
    # The confirmed player is still proposed 180 s later via the persistent gallery (Path 2), far beyond 30 s.
    retro = _run(ws, "RETROSPECTIVE")
    player_cands = [c for c in retro["candidates"] if c["candidate_type"] == "PLAYER_REAPPEARANCE_CANDIDATE"
                    and c["source_tracklet_id"] == "trk_0702" and c["target_player_id"] == ws["p1"]["player_id"]]
    assert player_cands and player_cands[0]["retrieved_after_short_window_expiry"] is True


# ---------------------------------------------------------------------------
# H. Determinism, idempotency and algorithm-version invalidation
# ---------------------------------------------------------------------------
def _ordering(run: Dict[str, Any]) -> List[tuple]:
    return [(c["candidate_id"], c["candidate_rank"], c["appearance_similarity"], c.get("temporal_gap_seconds"))
            for c in run["candidates"]]


def test_h_determinism_idempotency_and_algorithm_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        # Two tracklets start at the same timestamp to exercise deterministic tie handling.
        _trk(801, 50.0, 60.0, 5), _trk(802, 75.0, 80.0, 5), _trk(803, 75.0, 82.0, 6), _trk(804, 90.0, 95.0, 5),
    ])
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    first = _run(ws, "RETROSPECTIVE")
    second = _run(ws, "RETROSPECTIVE")
    assert first["manifest"]["reconciliation_run_id"] == second["manifest"]["reconciliation_run_id"]
    assert _ordering(first) == _ordering(second) and _ordering(first)
    reuse = svc.generate_tracklet_candidates(ws["job_id"], config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    assert reuse["idempotent_reuse"] is True
    assert reuse["manifest"]["reconciliation_algorithm_version"] == recon_mod.RECONCILIATION_ALGORITHM_VERSION

    # A run produced by the pre-2.1 algorithm must not be reused and must be reported stale.
    monkeypatch.setattr(recon_mod, "RECONCILIATION_ALGORITHM_VERSION", "1.0.0")
    legacy = _run(ws, "RETROSPECTIVE")
    legacy_id = legacy["manifest"]["reconciliation_run_id"]
    monkeypatch.undo()
    assert legacy_id != first["manifest"]["reconciliation_run_id"]
    status = svc.get_reconciliation_status(ws["job_id"], run_id=legacy_id)
    assert status["run_health"] == "STALE_ALGORITHM_VERSION"
    assert status["reconciliation_algorithm_version"] == "1.0.0"
    current = svc.generate_tracklet_candidates(ws["job_id"], config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE"))
    assert current["manifest"]["reconciliation_run_id"] == first["manifest"]["reconciliation_run_id"]
    assert (svc._run_dir(legacy_id) / "manifest.json").is_file()  # historical run preserved for audit
    assert svc.get_reconciliation_status(ws["job_id"])["run_health"] == "HEALTHY"


# ---------------------------------------------------------------------------
# I. Replay efficiency and equivalence
# ---------------------------------------------------------------------------
def test_i_single_sweep_no_per_query_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    specs = [_trk(900 + i, 20.0 * i, 20.0 * i + 8.0, 3 + (i % 4)) for i in range(12)]
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=specs)

    def _forbidden(*args, **kwargs):
        raise AssertionError("Path 1 must not replay the rolling cache per query")

    ready_calls = {"n": 0}
    original_ready = PlayerIdentityMemory._ready

    def _counting_ready(self):
        ready_calls["n"] += 1
        return original_ready(self)

    monkeypatch.setattr(rolling_mod, "replay_evidence", _forbidden)
    monkeypatch.setattr(ShadowReconciliationService, "retrieve_recent_tracklets", _forbidden)
    monkeypatch.setattr(PlayerIdentityMemory, "_ready", _counting_ready)
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        ready_calls["n"] = 0
        run = _run(ws, mode)
        stats = run["run_metrics"]["rolling_memory_replay"]
        eligible = run["run_metrics"]["eligible_source_tracklets"]
        assert stats["strategy"] == "CHRONOLOGICAL_SWEEP"
        assert stats["advance_calls"] == eligible == 12
        assert stats["rewinds"] == 0
        assert stats["samples_applied"] <= stats["evidence_samples"] == 36  # each sample applied at most once
        # Memory manifest verification is per run / per roster player, not per query tracklet.
        assert ready_calls["n"] <= 3 + 3, ready_calls["n"]


def _random_samples(seed: int, n_tracklets: int = 25) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    samples = []
    for t in range(n_tracklets):
        start = rng.uniform(0, 300)
        for k in range(rng.randint(1, 6)):
            ts = round(start + rng.uniform(0, 25), 3)
            samples.append({"match_id": "m", "job_id": "j", "tracklet_id": f"trk_{t:04d}", "sample_id": f"s{t}_{k}",
                            "frame_id": int(ts * 30), "timestamp_seconds": ts, "player_id": "p", "review_id": "r",
                            "canonical_player_id": "p"})
    samples.append({**samples[0], "job_id": "other", "sample_id": "foreign"})  # other job is ignored
    return samples


@pytest.mark.parametrize("mode", ["CAUSAL", "RETROSPECTIVE"])
@pytest.mark.parametrize("policy", [MemoryPolicy(), MemoryPolicy(identity_memory_short_window_seconds=10, max_short_entries=4)])
def test_i_sweep_state_equals_fresh_replay(mode: str, policy: MemoryPolicy):
    for seed in range(5):
        samples = _random_samples(seed)
        rng = random.Random(100 + seed)
        cutoffs = sorted(round(rng.uniform(0, 340), 3) for _ in range(40))
        sweep = ChronologicalRollingReplay(samples, "m", "j", policy, mode)
        for cutoff in cutoffs:
            expected = replay_evidence(samples, "m", "j", policy, cutoff, mode).get_recent_tracklets()
            assert json.dumps(sweep.advance_to(cutoff), sort_keys=True) == json.dumps(expected, sort_keys=True)
        assert sweep.rewinds == 0
        # A decreasing cutoff is still answered correctly (rebuild), never with a later state.
        early = cutoffs[0]
        expected = replay_evidence(samples, "m", "j", policy, early, mode).get_recent_tracklets()
        assert json.dumps(sweep.advance_to(early), sort_keys=True) == json.dumps(expected, sort_keys=True)
        assert sweep.rewinds == 1


# ---------------------------------------------------------------------------
# F2. Co-presence hidden by sparse evidence crops (found by the Phase 2.1 real-match benchmark)
# ---------------------------------------------------------------------------
def test_f2_true_tracklet_extent_blocks_copresent_pairs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(611, 100.0, 110.0, 5),   # crops end at 110 s ...
        _trk(612, 125.0, 140.0, 5),   # ... query crops start at 125 s (crop-only gap = 15 s)
    ])
    # ... but Stage 9 shows tracklet 611 actually lasted until 135 s, i.e. both were on screen together.
    idx_path = ws["store"].get_job_output_dir(ws["match_id"], ws["job_id"]) / "identity" / "tracklets_index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    for t in idx["tracklets"]:
        if t["tracklet_id"] == "trk_0611":
            t["last_frame"], t["last_timestamp_s"] = int(135.0 * FPS), 135.0
    idx_path.write_text(json.dumps(idx), encoding="utf-8")

    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert ("trk_0612", "trk_0611") not in _tracklet_pairs(run), mode
        reasons = {e["exclusion_reason"] for e in run["exclusions"]
                   if e["source_tracklet_id"] == "trk_0612" and e.get("target_id") == "trk_0611"}
        assert reasons == {"TEMPORAL_OVERLAP_CONFLICT"}, (mode, reasons)

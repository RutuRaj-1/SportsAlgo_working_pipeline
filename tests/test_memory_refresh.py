"""
Phase 2 Task 2.4: incremental identity-memory refresh (R1) and deterministic recovery.

The fixture holds a NON-EMPTY trusted gallery (a roster-confirmed tracklet -> confirmed prototypes, and an
individual body photograph -> static reference). Gallery work is counted by wrapping the real builder functions.

A T-2.6 equivalence      B decision-only cannot-link   C anonymous link       D revocation
E multiple supporters    F non-empty gallery preserved G roster reassignment  H source changes
I ineffective/duplicate  J historical log modified     K corrupt/missing      L interrupted persistence
M concurrent append      N restart                     O reconciliation stale P legacy manifests
Q no-change fast path
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

import src.identity.player_memory as pm
from src.identity import (
    IdentityEvent,
    ReconciliationConfig,
    RosterManager,
    ShadowReconciliationService,
    TrackletRef,
    submit_identity_decision,
)
from src.identity.player_memory import PlayerIdentityMemory, refresh_player_memory
from src.identity.reference_index import build_reference_embedding_index
from src.storage import LocalStorageService, StorageConflictError
from test_canonical_player_mapping import _jpg_bytes, _setup_prompt08_workspace, _unit_parts

FPS = 30.0
OPERATIONAL_FIELDS = {"created_at", "last_updated", "statistics", "refresh"}
A, B = "trk_0101", "trk_0102"


def _trk(track_id: int, t0: float, t1: float, dim: int) -> Dict[str, Any]:
    times = [t0, round((t0 + t1) / 2.0, 3), t1]
    return {"track_id": track_id,
            "samples": [{"frame_id": int(round(t * FPS)), "timestamp_seconds": t, "weights": {dim: 1.0}} for t in times]}


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        _trk(101, 100.0, 120.0, 0), _trk(102, 138.0, 150.0, 0), _trk(103, 300.0, 310.0, 5)])
    st, mid, jid, p1 = ws["store"], ws["match_id"], ws["job_id"], ws["p1"]["player_id"]
    ref = st.save_reference_image(mid, original_filename="p1_body.jpg", content=_jpg_bytes(77),
                                  category="Individual player photographs", team="Canonical FC")
    RosterManager(st).update_player(mid, p1, reference_asset_ids=[*ws["p1"]["reference_asset_ids"], ref.asset_id])
    build_reference_embedding_index(mid, jid, store=st,
                                    feature_extractor=lambda path: (_unit_parts({0: 1.0}), np.zeros(6, dtype=np.float32)))
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=p1, store=st)
    manifest = _mem(ws)._ready()
    assert manifest["confirmed_prototypes"] and manifest["static_references"], "fixture gallery must be non-empty"
    return ws


class Counters:
    def __init__(self, monkeypatch):
        self.calls = {"load_tracklet_evidence": 0, "_select_prototypes": 0, "load_static_references": 0}
        for name in self.calls:
            original = getattr(pm, name)

            def wrapper(*args, _name=name, _orig=original, **kwargs):
                self.calls[_name] += 1
                return _orig(*args, **kwargs)
            monkeypatch.setattr(pm, name, wrapper)

    def reset(self):
        for name in self.calls:
            self.calls[name] = 0

    @property
    def gallery_work(self):
        return sum(self.calls.values())


def _mem(ws) -> PlayerIdentityMemory:
    return PlayerIdentityMemory(ws["match_id"], store=ws["store"])


def _ref(ws, track_id: int) -> TrackletRef:
    return TrackletRef(job_id=ws["job_id"], tracklet_id=f"trk_{track_id:04d}", source_track_id=track_id)


def _ev(ws, event_id, event_type, a, b=None, revokes=None) -> IdentityEvent:
    return IdentityEvent(event_id=event_id, event_type=event_type, match_id=ws["match_id"], job_id=ws["job_id"],
                         subject=_ref(ws, a), object_tracklet=_ref(ws, b) if b is not None else None,
                         revokes_event_id=revokes, timestamp="2026-12-15T12:00:00Z", reviewer="Fixture")


def _log(ws) -> Path:
    return ws["store"].safe_resolve(Path("matches") / ws["match_id"] / "reviews" / "audit_history.jsonl")


def _append(ws, *events: IdentityEvent) -> None:
    with _log(ws).open("ab") as fh:
        for event in events:
            fh.write(json.dumps(event.model_dump(mode="json")).encode() + b"\n")


def _manifest(ws) -> Dict[str, Any]:
    return _mem(ws)._ready()


def _semantic(manifest: Dict[str, Any]) -> bytes:
    return pm.json_bytes({k: v for k, v in manifest.items() if k not in OPERATIONAL_FIELDS})


def _gallery_file(ws, manifest) -> Path:
    return _mem(ws)._directory(manifest["memory_scope_id"]) / f"{manifest['gallery_sha256']}.npz"


def _refresh(ws) -> Dict[str, Any]:
    return _mem(ws).refresh_from_review_history(ws["job_id"])


def _full(ws) -> Dict[str, Any]:
    return _mem(ws).rebuild_from_review_history(ws["job_id"])


# ---------------------------------------------------------------------------
# A. T-2.6 incremental vs full equivalence (several decision sequences)
# ---------------------------------------------------------------------------
SEQUENCES = {
    "cannot_link": [("c1", "cannot_link_tracklets", 101, 102, None)],
    "link": [("l1", "link_tracklets", 102, 103, None)],
    "revoke": [("c1", "cannot_link_tracklets", 101, 102, None), ("r1", "revoke", 102, None, "c1")],
    "conflict": [("l1", "link_tracklets", 101, 102, None), ("c1", "cannot_link_tracklets", 102, 101, None)],
    "duplicate_and_unresolved": [("c1", "cannot_link_tracklets", 101, 102, None),
                                 ("c1", "link_tracklets", 101, 102, None), ("g1", "cannot_link_tracklets", 101, 999, None)],
}


# Phase 5 gallery trust gate: in "conflict" the cannot-link makes the identity of the confirmed tracklets AMBIGUOUS,
# so their evidence must leave the trusted gallery; a decision-only refresh would keep it, hence a full rebuild.
EXPECTED_PATHS = {"conflict": [("DECISION_ONLY_REFRESH", "IDENTITY_EVENTS_APPENDED"),
                               ("FULL_REBUILD", "CANONICAL_CONFLICT_SET_CHANGED")]}


@pytest.mark.parametrize("name", sorted(SEQUENCES))
def test_a_t26_incremental_equals_full_rebuild(ws, monkeypatch, name):
    counters = Counters(monkeypatch)
    expected = EXPECTED_PATHS.get(name, [("DECISION_ONLY_REFRESH", "IDENTITY_EVENTS_APPENDED")] * len(SEQUENCES[name]))
    for step, (path, reason) in zip(SEQUENCES[name], expected):
        _append(ws, _ev(ws, step[0], step[1], step[2], step[3], step[4]))
        summary = _refresh(ws)
        assert (summary["refresh"]["refresh_path"], summary["refresh"]["reason"]) == (path, reason), summary["refresh"]
    if name not in EXPECTED_PATHS:
        assert counters.gallery_work == 0
    else:
        assert {q["reason"] for q in _manifest(ws)["quarantine"]} >= {"CANONICAL_IDENTITY_CONFLICT"}
        assert _manifest(ws)["canonical_gallery_exclusions"] == [[ws["job_id"], A]]  # the confirmed member
    incremental = _manifest(ws)
    inc_blob = _gallery_file(ws, incremental).read_bytes()
    full_summary = _full(ws)
    assert full_summary["refresh"]["refresh_path"] == "FULL_REBUILD" and counters.gallery_work > 0
    full = _manifest(ws)
    assert full["memory_revision"] == incremental["memory_revision"]
    assert full["decision_state_revision"] == incremental["decision_state_revision"]
    assert _semantic(full) == _semantic(incremental)
    assert hashlib.sha256(_semantic(full)).hexdigest() == hashlib.sha256(_semantic(incremental)).hexdigest()
    assert _gallery_file(ws, full).read_bytes() == inc_blob


# ---------------------------------------------------------------------------
# B/F. Decision-only cannot-link preserves a non-empty gallery byte for byte
# ---------------------------------------------------------------------------
def test_b_f_decision_only_cannot_link_reuses_nonempty_gallery(ws, monkeypatch):
    before = _manifest(ws)
    blob = _gallery_file(ws, before)
    blob_bytes, blob_mtime = blob.read_bytes(), blob.stat().st_mtime_ns
    counters = Counters(monkeypatch)
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "DECISION_ONLY_REFRESH" and info["reason"] == "IDENTITY_EVENTS_APPENDED"
    assert info["gallery_rebuilt"] is False and info["confirmed_prototypes_reused"] and info["static_references_reused"]
    assert info["relationship_changes"] == 1 and info["events_inspected"] == 2
    assert info["new_decision_state_revision"] != info["previous_decision_state_revision"]
    assert info["new_memory_revision"] != info["previous_memory_revision"]
    assert counters.gallery_work == 0
    after = _manifest(ws)
    for key in ("confirmed_prototypes", "static_references", "quarantine", "replay_samples", "gallery_sha256"):
        assert after[key] == before[key], key
    assert blob.read_bytes() == blob_bytes and blob.stat().st_mtime_ns == blob_mtime
    assert [r["event_ids"] for r in _mem(ws).get_cannot_link_history(constraint_type="TRACKLET_TRACKLET")] == [["c1"]]


# ---------------------------------------------------------------------------
# C. Anonymous link never enters the roster gallery
# ---------------------------------------------------------------------------
def test_c_anonymous_link_does_not_admit_prototypes(ws, monkeypatch):
    before = _manifest(ws)
    counters = Counters(monkeypatch)
    _append(ws, _ev(ws, "l1", "link_tracklets", 101, 102))  # 101 is roster-confirmed; 102 must not join p1
    assert _refresh(ws)["refresh"]["refresh_path"] == "DECISION_ONLY_REFRESH"
    after = _manifest(ws)
    assert counters.gallery_work == 0
    assert after["confirmed_prototypes"] == before["confirmed_prototypes"]
    assert {p["tracklet_id"] for p in after["confirmed_prototypes"]} == {A}
    assert len(after["tracklet_links"]) == 1
    _full(ws)
    assert {p["tracklet_id"] for p in _manifest(ws)["confirmed_prototypes"]} == {A}  # the reference agrees


# ---------------------------------------------------------------------------
# D/E. Revocation and multiple supporting events
# ---------------------------------------------------------------------------
def _run(ws, mode="RETROSPECTIVE"):
    return ShadowReconciliationService(ws["match_id"], store=ws["store"]).generate_tracklet_candidates(
        ws["job_id"], config=ReconciliationConfig(reconciliation_mode=mode))


def _pair(run):
    return any(c["source_tracklet_id"] == B and c.get("target_tracklet_id") == A for c in run["candidates"])


def test_d_revocation_restores_eligibility_with_reuse(ws, monkeypatch):
    initial = _manifest(ws)
    assert _pair(_run(ws))
    counters = Counters(monkeypatch)
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    _refresh(ws)
    assert not _pair(_run(ws))
    _append(ws, _ev(ws, "r1", "revoke", 102, revokes="c1"))
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "DECISION_ONLY_REFRESH" and counters.gallery_work == 0
    after = _manifest(ws)
    assert after["decision_state_revision"] == initial["decision_state_revision"]  # same effective decisions
    assert after["memory_revision"] != initial["memory_revision"]                  # different event history
    assert _pair(_run(ws))
    assert b'"c1"' in _log(ws).read_bytes()  # history preserved


def test_e_multiple_supporting_events(ws, monkeypatch):
    counters = Counters(monkeypatch)
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102), _ev(ws, "c2", "cannot_link_tracklets", 102, 101))
    _refresh(ws)
    _append(ws, _ev(ws, "r1", "revoke", 101, revokes="c1"))
    assert _refresh(ws)["refresh"]["refresh_path"] == "DECISION_ONLY_REFRESH"
    pair = _mem(ws).get_cannot_link_history(constraint_type="TRACKLET_TRACKLET")
    assert [r["event_ids"] for r in pair] == [["c2"]] and not _pair(_run(ws)) and counters.gallery_work == 0


# ---------------------------------------------------------------------------
# G/H. Gallery-affecting changes take the full path
# ---------------------------------------------------------------------------
def test_g_roster_reassignment_rebuilds_gallery(ws, monkeypatch):
    p1, p2 = ws["p1"]["player_id"], ws["p2"]["player_id"]
    counters = Counters(monkeypatch)
    summary = submit_identity_decision(ws["match_id"], job_id=ws["job_id"], track_id=101, action="reassign",
                                       player_id=p2, store=ws["store"])["identity_memory"]
    assert summary["refresh"]["refresh_path"] == "FULL_REBUILD"
    assert summary["refresh"]["reason"] == "ROSTER_DECISION_APPENDED" and counters.gallery_work > 0
    protos = _manifest(ws)["confirmed_prototypes"]
    assert protos and {p["player_id"] for p in protos} == {p2}  # obsolete p1 content removed


def test_h_source_changes_force_full_rebuild(ws, monkeypatch):
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    counters = Counters(monkeypatch)
    st.save_reference_image(mid, original_filename="extra.jpg", content=_jpg_bytes(91),
                            category="Jersey front photographs", team="Canonical FC")
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == "SOURCE_INPUTS_CHANGED:references"

    out = st.get_job_output_dir(mid, jid)
    pipeline_manifest = out / "pipeline_manifest.json"
    data = json.loads(pipeline_manifest.read_text(encoding="utf-8"))
    data["note"] = "changed provenance"
    pipeline_manifest.write_text(json.dumps(data), encoding="utf-8")
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == "SOURCE_INPUTS_CHANGED:jobs"

    crop = next((out / "identity").rglob("*.jpg"))
    crop.write_bytes(crop.read_bytes() + b"\x00")
    counters.reset()
    summary = _refresh(ws)
    assert summary["refresh"]["refresh_path"] == "FULL_REBUILD"
    assert summary["refresh"]["reason"] == "SOURCE_DEPENDENCIES_CHANGED" and counters.gallery_work > 0
    assert summary["memory_health"] == "READY"
    # The tampered crop is quarantined rather than trusted.
    assert any(q.get("reason") == "INVALID_GENUINE_SOURCE_OR_CROP" for q in _manifest(ws)["quarantine"])


# ---------------------------------------------------------------------------
# I. Ineffective / duplicate events
# ---------------------------------------------------------------------------
def test_i_ineffective_events_skip_gallery_work(ws, monkeypatch):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    _refresh(ws)
    before = _manifest(ws)
    counters = Counters(monkeypatch)
    _append(ws, _ev(ws, "c1", "link_tracklets", 101, 102),            # duplicate event id
            _ev(ws, "g1", "cannot_link_tracklets", 101, 999),          # unresolved tracklet
            _ev(ws, "r9", "revoke", 101, revokes="missing"))           # revoke of nothing
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "DECISION_ONLY_REFRESH" and counters.gallery_work == 0
    assert info["relationship_changes"] == 0
    after = _manifest(ws)
    assert after["decision_state_revision"] == before["decision_state_revision"]
    assert sorted(i["reason"] for i in after["decision_projection_issues"]) == [
        "DUPLICATE_EVENT_ID", "REVOKE_TARGET_NOT_FOUND", "UNRESOLVED_TRACKLET_REFERENCE"]


# ---------------------------------------------------------------------------
# J. Historical log modification
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("edit", ["modify", "truncate", "reorder"])
def test_j_modified_history_never_reuses_projection(ws, monkeypatch, edit):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102), _ev(ws, "c2", "cannot_link_tracklets", 102, 103))
    _refresh(ws)
    lines = _log(ws).read_bytes().splitlines(keepends=True)
    if edit == "modify":
        lines[-1] = lines[-1].replace(b'"trk_0103"', b'"trk_0101"').replace(b'"source_track_id":103', b'"source_track_id":101')
    elif edit == "truncate":
        lines = lines[:-1]
    else:
        lines = [lines[0], lines[2], lines[1]]
    _log(ws).write_bytes(b"".join(lines))
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == "EVENT_LOG_PREFIX_MISMATCH"
    projected = _manifest(ws)
    _full(ws)
    assert _semantic(_manifest(ws)) == _semantic(projected)


# ---------------------------------------------------------------------------
# K. Corrupt or missing previous projection
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("damage", ["pointer", "manifest", "gallery"])
def test_k_corrupt_projection_recovers_by_full_rebuild(ws, damage):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    reference = _refresh(ws)
    m = _manifest(ws)
    mem = _mem(ws)
    if damage == "pointer":
        mem.active.unlink()
        expected = "NO_PREVIOUS_PROJECTION"
    elif damage == "manifest":
        (mem._directory(m["memory_scope_id"]) / "manifest.json").write_bytes(b"{broken")
        expected = "PREVIOUS_PROJECTION_INVALID"
    else:
        _gallery_file(ws, m).write_bytes(b"not a gallery")
        expected = "GALLERY_BLOB_INVALID"
    assert mem.get_memory_summary()["memory_health"] != "READY"
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == expected
    assert _mem(ws).get_memory_summary()["memory_health"] == "READY"
    assert _manifest(ws)["memory_revision"] == reference["memory_revision"]


# ---------------------------------------------------------------------------
# L. Interrupted persistence
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fail_on", ["before_publish", "manifest.json", "active.json"])
def test_l_interrupted_refresh_is_never_ready(ws, monkeypatch, fail_on):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    if fail_on == "before_publish":
        def boom(*args, **kwargs):
            raise RuntimeError("simulated crash before publication")
        monkeypatch.setattr(PlayerIdentityMemory, "_project_decisions", boom)
    else:
        original = pm.atomic_write

        def failing(path, data):
            if Path(path).name == fail_on:
                raise OSError(f"simulated crash writing {fail_on}")
            return original(path, data)
        monkeypatch.setattr(pm, "atomic_write", failing)
    result = refresh_player_memory(ws["store"], ws["match_id"], ws["job_id"], review_id="c1")
    assert result["memory_health"] == "NEEDS_REBUILD"
    assert _mem(ws).get_memory_summary()["memory_health"] != "READY"
    monkeypatch.undo()
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] in {"REBUILD_MARKER_SET", "PREVIOUS_PROJECTION_INVALID"}
    assert _mem(ws).get_memory_summary()["memory_health"] == "READY"
    assert len(_mem(ws).get_cannot_link_history(constraint_type="TRACKLET_TRACKLET")) == 1


# ---------------------------------------------------------------------------
# M. Concurrent append during refresh
# ---------------------------------------------------------------------------
def test_m_concurrent_append_is_not_published_as_current(ws, monkeypatch):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    original = PlayerIdentityMemory._project_decisions

    def appending(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        monkeypatch.setattr(PlayerIdentityMemory, "_project_decisions", original)
        _append(ws, _ev(ws, "c2", "cannot_link_tracklets", 102, 103))  # arrives mid-refresh
        return result
    monkeypatch.setattr(PlayerIdentityMemory, "_project_decisions", appending)
    with pytest.raises(StorageConflictError):
        _refresh(ws)
    assert _mem(ws).get_memory_summary()["memory_health"] != "READY"
    _refresh(ws)
    ids = sorted(r["event_ids"][0] for r in _mem(ws).get_cannot_link_history(constraint_type="TRACKLET_TRACKLET"))
    assert ids == ["c1", "c2"]


# ---------------------------------------------------------------------------
# N. Restart, Q. no-change fast path
# ---------------------------------------------------------------------------
def test_n_q_restart_and_unchanged_fast_path(ws, monkeypatch):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    first = _refresh(ws)
    root = _mem(ws).root
    snapshot = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
    counters = Counters(monkeypatch)
    fresh_store = LocalStorageService(ws["store"].root)  # "restart": new service objects, no in-process caches
    restarted = PlayerIdentityMemory(ws["match_id"], store=fresh_store)
    assert restarted.get_memory_summary()["memory_revision"] == first["memory_revision"]
    info = restarted.refresh_from_review_history(ws["job_id"])["refresh"]
    assert info["refresh_path"] == "UNCHANGED" and info["new_memory_revision"] == first["memory_revision"]
    assert counters.gallery_work == 0
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()} == snapshot


# ---------------------------------------------------------------------------
# O. Reconciliation invalidation with unchanged gallery
# ---------------------------------------------------------------------------
def test_o_decision_change_makes_old_runs_stale(ws):
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    run1 = _run(ws)
    gallery = _manifest(ws)["gallery_sha256"]
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    assert _refresh(ws)["refresh"]["refresh_path"] == "DECISION_ONLY_REFRESH"
    assert _manifest(ws)["gallery_sha256"] == gallery
    status = svc.get_reconciliation_status(ws["job_id"], run_id=run1["manifest"]["reconciliation_run_id"])
    assert status["run_health"] == "STALE_MEMORY_REVISION"
    run2 = _run(ws)
    assert run2["manifest"]["reconciliation_run_id"] != run1["manifest"]["reconciliation_run_id"]
    assert run2["manifest"]["decision_state_revision"] != run1["manifest"]["decision_state_revision"]
    assert not _pair(run2) and svc._run_dir(run1["manifest"]["reconciliation_run_id"]).is_dir()


# ---------------------------------------------------------------------------
# P. Legacy manifests
# ---------------------------------------------------------------------------
def test_p_manifest_without_refresh_provenance(ws, monkeypatch):
    mem = _mem(ws)
    m = mem._ready()
    legacy = {k: v for k, v in m.items() if k not in {"event_log_bytes", "refresh"}}  # both outside the digest
    (mem._directory(m["memory_scope_id"]) / "manifest.json").write_bytes(pm.json_bytes(legacy))
    assert mem.get_memory_summary()["memory_health"] == "READY"
    assert _refresh(ws)["refresh"]["refresh_path"] == "UNCHANGED"  # nothing to do: still no rebuild
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == "MISSING_REFRESH_PROVENANCE"
    _append(ws, _ev(ws, "c2", "cannot_link_tracklets", 102, 103))
    assert _refresh(ws)["refresh"]["refresh_path"] == "DECISION_ONLY_REFRESH"  # provenance now recorded


# ---------------------------------------------------------------------------
# D14. The revision must not depend on whether a previous manifest existed
# ---------------------------------------------------------------------------
def test_d14_revision_independent_of_previous_projection(ws):
    import shutil

    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    reference = _refresh(ws)["memory_revision"]
    shutil.rmtree(_mem(ws).root)  # lose every derived artifact; authoritative inputs unchanged
    info = _refresh(ws)["refresh"]
    assert info["refresh_path"] == "FULL_REBUILD" and info["reason"] == "NO_PREVIOUS_PROJECTION"
    assert info["new_memory_revision"] == reference
    assert _manifest(ws)["policy"]["identity_memory_short_window_seconds"] == 30.0

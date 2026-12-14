"""
Phase 2 Task 2.3: identity-event projection into memory and reconciliation.

Unit tests exercise the pure ``project_tracklet_relations``; integration tests append fixture identity events
to the audit log of a temporary store (never real match data), rebuild identity memory, and reconcile.

A legacy compatibility       B link projection             C cannot-link projection (T-2.7)
D reconciliation exclusion   E pair symmetry               F revocation
G independent constraints    H conflicts                   I match/job isolation
J deterministic replay       K confirmed-gallery isolation L existing roster behaviour
M CAUSAL cutoff              N stale-run detection         P read-only projection
(O = Task 2.1/2.2 suites, unchanged.)  ``test_demo_*`` is the §14 A->B decision-memory demonstration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.identity import (
    IdentityEvent,
    ReconciliationConfig,
    RosterManager,
    ShadowReconciliationService,
    TrackletRef,
    submit_identity_decision,
)
from src.identity.identity_events import project_tracklet_relations, read_identity_events, tracklet_pair_key
from src.identity.player_memory import (
    COLLECTIONS, PlayerIdentityMemory, _decision_projection, _digest, decision_state_revision,
)
from src.identity.human_review import list_review_audit_history
from test_canonical_player_mapping import _setup_prompt08_workspace

FPS = 30.0
M, J = "match_unit", "job_unit"


def _ref(track_id: int, job_id: str = J) -> TrackletRef:
    return TrackletRef(job_id=job_id, tracklet_id=f"trk_{track_id:04d}", source_track_id=track_id)


def _ev(event_id: str, event_type: str, a: int, b: int | None = None, *, match_id: str = M, job_id: str = J,
        object_job_id: str | None = None, revokes: str | None = None, ts: str = "2026-12-15T10:00:00Z") -> IdentityEvent:
    return IdentityEvent(
        event_id=event_id, event_type=event_type, match_id=match_id, job_id=job_id, subject=_ref(a, job_id),
        object_tracklet=_ref(b, object_job_id or job_id) if b is not None else None,
        revokes_event_id=revokes, timestamp=ts, reviewer="Analyst",
    )


# ---------------------------------------------------------------------------
# Pure projection unit tests
# ---------------------------------------------------------------------------
def test_e_pair_symmetry():
    assert tracklet_pair_key(_ref(1), _ref(2)) == tracklet_pair_key(_ref(2), _ref(1))
    proj = project_tracklet_relations([_ev("e1", "cannot_link_tracklets", 1, 2),
                                       _ev("e2", "cannot_link_tracklets", 2, 1)], M)
    assert len(proj.cannot_links) == 1 and proj.cannot_links[0]["event_ids"] == ["e1", "e2"]
    assert (proj.cannot_links[0]["tracklet_id"], proj.cannot_links[0]["other_tracklet_id"]) == ("trk_0001", "trk_0002")


def test_f_revocation_withdraws_only_the_referenced_event():
    events = [_ev("c1", "cannot_link_tracklets", 1, 2), _ev("c2", "cannot_link_tracklets", 1, 3),
              _ev("r1", "revoke", 1, revokes="c1")]
    proj = project_tracklet_relations(events, M)
    assert [(c["tracklet_id"], c["other_tracklet_id"]) for c in proj.cannot_links] == [("trk_0001", "trk_0003")]
    assert proj.revoked_event_ids == ["c1"]
    # Duplicate revoke is a reported no-op.
    proj2 = project_tracklet_relations(events + [_ev("r2", "revoke", 2, revokes="c1")], M)
    assert proj2.cannot_links == proj.cannot_links
    assert [i["reason"] for i in proj2.issues] == ["REVOKE_DUPLICATE"]


def test_f_revocation_edge_cases_are_explicit():
    base = [_ev("c1", "cannot_link_tracklets", 1, 2)]
    cases = {
        "REVOKE_TARGET_NOT_FOUND": [_ev("r", "revoke", 1, revokes="missing")],
        "REVOKE_SUBJECT_MISMATCH": [_ev("r", "revoke", 9, revokes="c1")],
        "REVOKE_SCOPE_MISMATCH": [_ev("r", "revoke", 1, revokes="c1", job_id="job_other")],
    }
    for reason, extra in cases.items():
        proj = project_tracklet_relations(base + extra, M)
        assert [i["reason"] for i in proj.issues] == [reason], reason
        assert len(proj.cannot_links) == 1, reason  # the constraint stays active
    # A revoke placed before its target does not apply retroactively.
    proj = project_tracklet_relations([_ev("r", "revoke", 1, revokes="c1"), *base], M)
    assert [i["reason"] for i in proj.issues] == ["REVOKE_TARGET_NOT_FOUND"] and len(proj.cannot_links) == 1
    # Revoking a non-pairwise (e.g. roster) event is reported, not applied.
    legacy_like = IdentityEvent(event_id="rev_x", event_type="manual_assign", match_id=M, job_id=J, subject=_ref(1),
                                roster_player_id="player_1", timestamp="t", source_schema_version="1.0.0")
    proj = project_tracklet_relations([legacy_like, _ev("r", "revoke", 1, revokes="rev_x")], M)
    assert [i["reason"] for i in proj.issues] == ["REVOKE_TARGET_NOT_SUPPORTED_IN_TASK_2_3"]


def test_g_independent_supporting_events():
    proj = project_tracklet_relations([_ev("c1", "cannot_link_tracklets", 1, 2), _ev("c2", "cannot_link_tracklets", 2, 1),
                                       _ev("r1", "revoke", 1, revokes="c1")], M)
    assert len(proj.cannot_links) == 1 and proj.cannot_links[0]["event_ids"] == ["c2"]


def test_h_conflict_is_explicit_and_order_independent():
    a = project_tracklet_relations([_ev("l1", "link_tracklets", 1, 2), _ev("c1", "cannot_link_tracklets", 2, 1)], M)
    b = project_tracklet_relations([_ev("c1", "cannot_link_tracklets", 2, 1), _ev("l1", "link_tracklets", 1, 2)], M)
    for proj in (a, b):
        assert proj.links == [] and proj.cannot_links == []
        assert len(proj.conflicts) == 1 and proj.conflicts[0]["relation"] == "CONFLICT"
        assert set(proj.conflicts[0]["link_event_ids"]) == {"l1"}
        assert set(proj.conflicts[0]["cannot_link_event_ids"]) == {"c1"}
    # Revoking one side resolves the conflict to the remaining side.
    c = project_tracklet_relations([_ev("l1", "link_tracklets", 1, 2), _ev("c1", "cannot_link_tracklets", 2, 1),
                                    _ev("r1", "revoke", 1, revokes="l1")], M)
    assert c.conflicts == [] and len(c.cannot_links) == 1


def test_i_match_and_job_isolation():
    proj = project_tracklet_relations([
        _ev("c_a", "cannot_link_tracklets", 15, 16, job_id="job_A"),
        _ev("l_b", "link_tracklets", 15, 16, job_id="job_B"),
        _ev("x", "cannot_link_tracklets", 15, 16, job_id="job_A", object_job_id="job_B"),
        _ev("m", "cannot_link_tracklets", 15, 16, match_id="match_other"),
    ], M)
    assert [(c["job_id"], c["tracklet_id"]) for c in proj.cannot_links] == [("job_A", "trk_0015")]
    assert [(c["job_id"], c["tracklet_id"]) for c in proj.links] == [("job_B", "trk_0015")]
    assert proj.conflicts == []  # same local ids in different jobs are different observations
    assert sorted(i["reason"] for i in proj.issues) == ["MATCH_SCOPE_MISMATCH", "UNSUPPORTED_CROSS_JOB_PAIR"]


def test_j_deterministic_replay_and_duplicate_ids():
    events = [_ev("l1", "link_tracklets", 3, 4), _ev("c1", "cannot_link_tracklets", 1, 2),
              _ev("r1", "revoke", 3, revokes="l1"), _ev("l2", "link_tracklets", 4, 3)]
    first, second = project_tracklet_relations(events, M), project_tracklet_relations(list(events), M)
    assert first == second
    dup = project_tracklet_relations(events + [_ev("c1", "link_tracklets", 1, 2)], M)
    assert dup.cannot_links == first.cannot_links and dup.links == first.links
    assert [i["reason"] for i in dup.issues] == ["DUPLICATE_EVENT_ID"]
    deferred = project_tracklet_relations([IdentityEvent(event_id="s", event_type="split_identity", match_id=M, job_id=J,
                                                         subject=_ref(1), canonical_identity_id="cid_x",
                                                         departing_members=[_ref(2)], timestamp="t")], M)
    assert [i["reason"] for i in deferred.issues] == ["DEFERRED_TO_CANONICAL_STORE_PHASE_5"]


# ---------------------------------------------------------------------------
# Integration fixtures
# ---------------------------------------------------------------------------
def _trk(track_id: int, t0: float, t1: float, dim: int) -> Dict[str, Any]:
    times = [t0, round((t0 + t1) / 2.0, 3), t1]
    return {"track_id": track_id,
            "samples": [{"frame_id": int(round(t * FPS)), "timestamp_seconds": t, "weights": {dim: 1.0}} for t in times]}


SPECS = [_trk(101, 100.0, 120.0, 5), _trk(102, 138.0, 150.0, 5)]  # A ends 120 s, B starts 138 s, similar appearance
A, B = "trk_0101", "trk_0102"


def _append(ws, *events: IdentityEvent) -> None:
    path = ws["store"].safe_resolve(Path("matches") / ws["match_id"] / "reviews" / "audit_history.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as fh:
        for event in events:
            fh.write(json.dumps(event.model_dump(mode="json")).encode() + b"\n")


def _wev(ws, event_id, event_type, a, b=None, revokes=None):
    return IdentityEvent(event_id=event_id, event_type=event_type, match_id=ws["match_id"], job_id=ws["job_id"],
                         subject=_ref(a, ws["job_id"]),
                         object_tracklet=_ref(b, ws["job_id"]) if b is not None else None,
                         revokes_event_id=revokes, timestamp="2026-12-15T10:00:00Z", reviewer="Fixture")


def _mem(ws) -> PlayerIdentityMemory:
    return PlayerIdentityMemory(ws["match_id"], store=ws["store"])


def _rebuild(ws) -> Dict[str, Any]:
    return _mem(ws).rebuild_from_review_history(ws["job_id"])


def _run(ws, mode="RETROSPECTIVE", **cfg) -> Dict[str, Any]:
    return ShadowReconciliationService(ws["match_id"], store=ws["store"]).generate_tracklet_candidates(
        ws["job_id"], config=ReconciliationConfig(reconciliation_mode=mode, **cfg))


def _pair(run) -> Dict[str, Any] | None:
    return next((c for c in run["candidates"] if c["source_tracklet_id"] == B and c["target_tracklet_id"] == A), None)


def _pair_exclusions(run) -> List[str]:
    return [e["exclusion_reason"] for e in run["exclusions"] if e["source_tracklet_id"] == B and e.get("target_id") == A]


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=SPECS)


# ---------------------------------------------------------------------------
# §14 demonstration (also covers D, N, F at integration level)
# ---------------------------------------------------------------------------
def test_demo_cannot_link_and_revoke_lifecycle(ws, capsys):
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    for player in ("p1", "p2", "p3"):  # empty active roster, as on every real match
        RosterManager(st).archive_player(mid, ws[player]["player_id"])
    _rebuild(ws)
    svc = ShadowReconciliationService(mid, store=st)
    log: List[Dict[str, Any]] = []

    def record(step, run=None):
        summary = _mem(ws).get_memory_summary()
        row = {"step": step, "memory_health": summary["memory_health"], "memory_revision": summary.get("memory_revision"),
               "decision_state_revision": summary.get("decision_state_revision"),
               "tracklet_cannot_links": summary.get("tracklet_cannot_link_count"),
               "confirmed_prototypes": summary.get("confirmed_prototype_count"), "roster_players": summary.get("confirmed_player_count")}
        if run is not None:
            cand = _pair(run)
            row.update(run_id=run["manifest"]["reconciliation_run_id"], a_to_b_candidate=cand is not None,
                       a_to_b_decision=(cand or {}).get("pair_decision_state"), a_to_b_exclusions=_pair_exclusions(run))
        log.append(row)
        return row

    # 1. Initial reconciliation: eligible B->A (18 s) candidate.
    run1 = _run(ws)
    s1 = record("1_initial_run", run1)
    assert s1["a_to_b_candidate"] and _pair(run1)["temporal_gap_seconds"] == pytest.approx(18.0)
    assert _pair(run1)["pair_decision_state"] == "UNREVIEWED"

    # 2-3. Fixture cannot-link event; memory is stale until rebuilt; the old run is not healthy.
    _append(ws, _wev(ws, "evt_cl_1", "cannot_link_tracklets", 101, 102))
    s2 = record("2_event_appended")
    assert s2["memory_health"] == "STALE"
    assert svc.get_reconciliation_status(jid, run_id=run1["manifest"]["reconciliation_run_id"])["run_health"] != "HEALTHY"
    _rebuild(ws)
    s3 = record("3_rebuilt")
    assert s3["memory_health"] == "READY" and s3["tracklet_cannot_links"] == 1
    assert s3["decision_state_revision"] != s1["decision_state_revision"]
    assert svc.get_reconciliation_status(jid, run_id=run1["manifest"]["reconciliation_run_id"])["run_health"] == "STALE_MEMORY_REVISION"

    # 4-5. Re-run: the pair is blocked before becoming a reviewable association.
    run2 = _run(ws)
    s4 = record("4_blocked_run", run2)
    assert not s4["a_to_b_candidate"] and s4["a_to_b_exclusions"] == ["TRACKLET_CANNOT_LINK"]
    assert run2["manifest"]["reconciliation_run_id"] != run1["manifest"]["reconciliation_run_id"]
    assert run2["run_metrics"]["tracklet_pair_decisions_blocked"] == 1
    excl = next(e for e in run2["exclusions"] if e["exclusion_reason"] == "TRACKLET_CANNOT_LINK")
    assert excl["decision_event_ids"] == ["evt_cl_1"]

    # 6-9. Revoke, rebuild: the pair is eligible again; the cannot-link event stays in history.
    _append(ws, _wev(ws, "evt_rv_1", "revoke", 102, revokes="evt_cl_1"))
    _rebuild(ws)
    run3 = _run(ws)
    s9 = record("9_after_revoke", run3)
    assert s9["a_to_b_candidate"] and s9["a_to_b_exclusions"] == [] and s9["tracklet_cannot_links"] == 0
    assert s9["decision_state_revision"] == s1["decision_state_revision"]  # same effective decisions ...
    assert s9["memory_revision"] != s1["memory_revision"]                  # ... but a newer event history
    assert [e.event_id for e in read_identity_events(st, mid).events] == ["evt_cl_1", "evt_rv_1"]
    assert svc.get_reconciliation_status(jid, run_id=run2["manifest"]["reconciliation_run_id"])["run_health"] == "STALE_MEMORY_REVISION"

    # 10. Nothing fabricated: no roster identity, no trusted prototype, candidate still unconfirmed.
    assert all(row["confirmed_prototypes"] == 0 and row["roster_players"] == 0 for row in log if row["confirmed_prototypes"] is not None)
    cand = _pair(run3)
    assert cand["target_player_id"] is None and cand["canonical_player_id"] is None and cand["human_review_required"]
    with capsys.disabled():
        print("\nTASK_2_3_DEMO " + json.dumps(log))


# ---------------------------------------------------------------------------
# A, L. Legacy compatibility and existing roster behaviour
# ---------------------------------------------------------------------------
def test_a_l_legacy_reviews_project_exactly_as_before(ws):
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1, p2 = ws["p1"]["player_id"], ws["p2"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=p1, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=101, action="reassign", player_id=p2, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=102, action="reject", player_id=p1, store=st)
    manifest = _mem(ws)._ready()
    history = list_review_audit_history(mid, store=st, append_order=True)
    confirmed, legacy_cannot, _ = _decision_projection(history)
    assert manifest["cannot_link"] == legacy_cannot  # legacy records byte-identical, no constraint_type added
    assert all("constraint_type" not in item and item["player_id"] == p1 for item in manifest["cannot_link"])
    assert {k[1]: v["assigned_player_id"] for k, v in confirmed.items()} == {A: p2}
    assert {item["player_id"] for item in manifest["confirmed_prototypes"]} == {p2}
    assert manifest["tracklet_links"] == [] and manifest["decision_conflicts"] == []
    assert manifest["decision_projection_issues"] == []
    mem = _mem(ws)
    assert mem.get_cannot_link_history(constraint_type="TRACKLET_PLAYER") == legacy_cannot
    assert mem.get_cannot_link_history(constraint_type="TRACKLET_TRACKLET") == []
    # Player cannot-link still blocks the player candidate (Path 2).
    run = _run(ws)
    assert not any(c["candidate_type"] == "PLAYER_REAPPEARANCE_CANDIDATE" and c["source_tracklet_id"] == B
                   and c["target_player_id"] == p1 for c in run["candidates"])


def test_a_manifest_written_before_task_2_3_still_verifies(ws):
    """Real matches hold manifests without the new collections; they must stay READY until rebuilt."""
    mem = _mem(ws)
    manifest = mem._ready()
    legacy = {k: v for k, v in manifest.items()
              if k not in {"tracklet_links", "decision_conflicts", "decision_projection_issues", "decision_state_revision"}}
    legacy["memory_revision"] = _digest([legacy["memory_scope_id"], legacy["active_job_id"], legacy["inputs"],
                                         legacy["dependencies"], legacy["policy"], legacy["gallery_sha256"],
                                         {key: legacy[key] for key in COLLECTIONS}])
    directory = mem._directory(legacy["memory_scope_id"])
    (directory / "manifest.json").write_bytes(json.dumps(legacy).encode())
    mem.active.write_bytes(json.dumps({"memory_scope_id": legacy["memory_scope_id"],
                                       "memory_revision": legacy["memory_revision"]}).encode())
    (mem.root / "rebuild_needed.json").write_bytes(json.dumps({"revision": legacy["memory_revision"]}).encode())
    summary = mem.get_memory_summary()
    assert summary["memory_health"] == "READY"
    assert summary["tracklet_link_count"] == 0 and summary["decision_state_revision"] == decision_state_revision(legacy)
    assert _pair(_run(ws)) is not None


# ---------------------------------------------------------------------------
# B, C, K. Links, cannot-link history, gallery trust boundary
# ---------------------------------------------------------------------------
def test_b_k_accepted_link_is_annotated_but_never_a_roster_identity(ws):
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=ws["p1"]["player_id"], store=st)
    before = _mem(ws)._ready()["confirmed_prototypes"]
    _append(ws, _wev(ws, "evt_link_1", "link_tracklets", 102, 101))
    _rebuild(ws)
    rel = _mem(ws).get_tracklet_relations()
    assert [(r["tracklet_id"], r["other_tracklet_id"], r["event_ids"]) for r in rel["tracklet_links"]] == [(A, B, ["evt_link_1"])]
    after = _mem(ws)._ready()["confirmed_prototypes"]
    assert after == before and {item["tracklet_id"] for item in after} == {A}  # B's samples never admitted
    retro, causal = _pair(_run(ws)), _pair(_run(ws, "CAUSAL"))
    assert retro["pair_decision_state"] == "ACCEPTED_LINK" and retro["pair_decision_event_ids"] == ["evt_link_1"]
    assert retro["target_player_id"] is None and retro["human_review_required"] is True
    assert causal["pair_decision_state"] == "NOT_EVALUATED_IN_CAUSAL" and causal["pair_decision_event_ids"] == []


def test_c_cannot_link_history_t27(ws):
    _append(ws, _wev(ws, "evt_cl", "cannot_link_tracklets", 102, 101))
    _rebuild(ws)
    mem = _mem(ws)
    pair = mem.get_cannot_link_history(constraint_type="TRACKLET_TRACKLET")
    assert len(pair) == 1 and pair[0]["event_ids"] == ["evt_cl"] and "player_id" not in pair[0]
    assert (pair[0]["job_id"], pair[0]["tracklet_id"], pair[0]["other_tracklet_id"]) == (ws["job_id"], A, B)
    assert pair[0] in mem.get_cannot_link_history()
    assert mem.get_memory_summary()["tracklet_cannot_link_count"] == 1


# ---------------------------------------------------------------------------
# H. Conflict, I. unresolved / other-job references, D both modes
# ---------------------------------------------------------------------------
def test_h_conflict_blocks_without_assignment(ws):
    _append(ws, _wev(ws, "l1", "link_tracklets", 101, 102), _wev(ws, "c1", "cannot_link_tracklets", 102, 101))
    _rebuild(ws)
    rel = _mem(ws).get_tracklet_relations()
    assert rel["tracklet_links"] == [] and rel["tracklet_cannot_links"] == [] and len(rel["decision_conflicts"]) == 1
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert _pair(run) is None and _pair_exclusions(run) == ["TRACKLET_DECISION_CONFLICT"]
        assert not any(c.get("target_player_id") for c in run["candidates"] if c["source_tracklet_id"] == B
                       and c["candidate_type"] == "TRACKLET_REAPPEARANCE_CANDIDATE")


def test_i_other_job_and_unresolved_references_do_not_apply(ws):
    other = IdentityEvent(event_id="cl_other_job", event_type="cannot_link_tracklets", match_id=ws["match_id"],
                          job_id="job_other", subject=_ref(101, "job_other"), object_tracklet=_ref(102, "job_other"),
                          timestamp="t")
    ghost = _wev(ws, "cl_ghost", "cannot_link_tracklets", 101, 999)
    _append(ws, other, ghost)
    _rebuild(ws)
    rel = _mem(ws).get_tracklet_relations()
    assert rel["tracklet_cannot_links"] == []
    assert sorted(i["reason"] for i in rel["decision_projection_issues"]) == ["UNRESOLVED_TRACKLET_REFERENCE"] * 2
    assert _pair(_run(ws)) is not None  # same local ids in another job never block this job


def test_d_cannot_link_blocks_in_both_modes(ws):
    _append(ws, _wev(ws, "c1", "cannot_link_tracklets", 101, 102))
    _rebuild(ws)
    for mode in ("CAUSAL", "RETROSPECTIVE"):
        run = _run(ws, mode)
        assert _pair(run) is None and _pair_exclusions(run) == ["TRACKLET_CANNOT_LINK"], mode


# ---------------------------------------------------------------------------
# M. CAUSAL cutoff
# ---------------------------------------------------------------------------
def test_m_causal_cutoff_and_label_withholding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, fps=FPS, track_specs=[
        *SPECS, _trk(103, 160.0, 170.0, 7), _trk(104, 185.0, 195.0, 7)])
    _append(ws, _wev(ws, "l_ab", "link_tracklets", 101, 102), _wev(ws, "c_cd", "cannot_link_tracklets", 103, 104))
    _rebuild(ws)
    run = _run(ws, "CAUSAL", as_of_timestamp=130.0)  # B, C, D start after the cutoff
    assert run["candidates"] == [] or all(c["source_tracklet_id"] == A for c in run["candidates"])
    assert not any(e["exclusion_reason"] in {"TRACKLET_CANNOT_LINK", "TRACKLET_DECISION_CONFLICT"} for e in run["exclusions"])
    full = _run(ws, "CAUSAL")
    assert _pair(full)["pair_decision_state"] == "NOT_EVALUATED_IN_CAUSAL"  # positive label withheld
    assert any(e["exclusion_reason"] == "TRACKLET_CANNOT_LINK" for e in full["exclusions"])


# ---------------------------------------------------------------------------
# P. Read-only projection
# ---------------------------------------------------------------------------
def test_p_projection_does_not_modify_sources(ws):
    _append(ws, _wev(ws, "c1", "cannot_link_tracklets", 101, 102))
    match_dir = ws["store"].safe_resolve(Path("matches") / ws["match_id"])

    def snap():
        out = {}
        for sub in ("reviews", "roster", "knowledge", "preprocessing"):
            for path in sorted((match_dir / sub).rglob("*")) if (match_dir / sub).exists() else []:
                if path.is_file():
                    out[path.relative_to(match_dir).as_posix()] = (hashlib.sha256(path.read_bytes()).hexdigest(),
                                                                   path.stat().st_mtime_ns)
        return out

    before = snap()
    _rebuild(ws)
    _mem(ws).get_tracklet_relations()
    read_identity_events(ws["store"], ws["match_id"])
    _run(ws)
    assert snap() == before

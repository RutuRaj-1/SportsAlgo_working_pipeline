"""Phase 6: production identity event API, event-first transactions, torn-log protection, D4/D8 and canonical reads.

Every test uses a temporary store. Events are written only through the production HTTP API / services (the Phase 5
fixture helper is used only to set up legacy rows or bulk data that the scenario does not exercise).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from src.identity import canonical_store as cs
from src.identity import resolve_overlay_identity_map
from src.identity.contracts import allocate_canonical_identity_id
from src.identity.identity_transactions import (
    IdentityEventSubmission,
    event_id_for,
    inspect_audit_bytes,
    read_audit_log,
    submit_identity_event,
)
from src.storage import LocalStorageService, reset_local_store_cache
from tests.canonical_fixtures import CanonicalFixture, frames

ROOT = Path(__file__).resolve().parents[1]


def _client() -> TestClient:
    from src.server import app

    return TestClient(app)


class Api:
    """Thin HTTP helper over the production routes."""

    def __init__(self, fx: CanonicalFixture, job: str):
        self.fx, self.job, self.m = fx, job, fx.match_id
        self.c = _client()
        self._n = 0

    def post(self, event_type: str, *, key: str = None, expect: int = None, **body) -> Any:
        self._n += 1
        payload = {"event_type": event_type, "job_id": body.pop("job_id", self.job),
                   "idempotency_key": key or f"key-{event_type}-{self._n:04d}", "reviewer": "QA analyst", **body}
        res = self.c.post(f"/api/matches/{self.m}/identity/events", json=payload)
        if expect is not None:
            assert res.status_code == expect, res.text
        return res

    def link(self, a: int, b: int, **kw):
        return self.post("link_tracklets", subject={"source_track_id": a}, object={"source_track_id": b}, **kw)

    def cannot(self, a: int, b: int, **kw):
        return self.post("cannot_link_tracklets", subject={"source_track_id": a}, object={"source_track_id": b}, **kw)

    def revoke(self, event_id: str, **kw):
        return self.post("revoke", revokes_event_id=event_id, **kw)

    def tracklet(self, track: int) -> Dict[str, Any]:
        res = self.c.get(f"/api/matches/{self.m}/jobs/{self.job}/tracklets/{track}/canonical")
        assert res.status_code == 200, res.text
        return res.json()

    def identities(self, **params) -> Dict[str, Any]:
        res = self.c.get(f"/api/matches/{self.m}/canonical-identities", params=params)
        assert res.status_code == 200, res.text
        return res.json()

    def detail(self, cid: str) -> Dict[str, Any]:
        res = self.c.get(f"/api/matches/{self.m}/canonical-identities/{cid}")
        assert res.status_code == 200, res.text
        return res.json()

    def status(self) -> Dict[str, Any]:
        return self.c.get(f"/api/matches/{self.m}/identity/projection-status").json()

    def rows(self) -> List[Dict[str, Any]]:
        return read_audit_log(self.fx.store, self.m)["rows"]

    def overlay(self) -> Dict[str, Any]:
        return resolve_overlay_identity_map(self.m, self.job, store=self.fx.store)["tracks"]


def _restart(store: LocalStorageService) -> List[Dict[str, Any]]:
    """Simulate a service restart: drop every in-process cache and run the startup recovery hook."""
    cs._EPHEMERAL.clear()
    cs._OBS_CACHE.clear()
    reset_local_store_cache()
    return cs.recover_identity_projections(LocalStorageService(store.root), repair=True)


def _tree(root: Path) -> Dict[str, Any]:
    return {p.relative_to(root).as_posix(): (p.stat().st_size, p.stat().st_mtime_ns,
                                             hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _detail_code(res) -> str:
    return res.json()["detail"]["code"]


@pytest.fixture()
def abc(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch, name="Phase 6 acceptance (empty roster)")
    job = fx.add_job({1: frames(100, 120), 2: frames(138, 145), 3: frames(165, 180)})
    return fx, job, Api(fx, job)


# ------------------------------------------------------------------------------------------------ §17 acceptance
def test_production_api_abc_acceptance(abc):
    fx, job, api = abc
    A, B, C = 1, 2, 3
    transcript: List[Dict[str, Any]] = []

    def record(step: str, **values):
        transcript.append({"step": step, **values})

    def overlay_labels():
        tracks = api.overlay()
        return {t: (tracks[str(t)]["status"], tracks[str(t)].get("display_label")) for t in (A, B, C)}

    # 1. initial unresolved states
    initial = [api.tracklet(t) for t in (A, B, C)]
    assert [r["state"] for r in initial] == ["UNKNOWN"] * 3
    assert initial[0]["display_label"] == "#1 unresolved" and initial[0]["projection"]["initialized"] is False
    record("1_initial", states=[r["state"] for r in initial], overlay=overlay_labels())

    # 2-3. link A-B through the production endpoint -> one PROVISIONAL identity with two members
    res = api.link(A, B, key="accept-link-ab", expect=201).json()
    ab_event = res["event_id"]
    assert ab_event == event_id_for(fx.match_id, "accept-link-ab") and res["commit_status"] == "COMMITTED"
    listing = api.identities()
    assert listing["total"] == 1
    ident = listing["identities"][0]
    cid, number = ident["canonical_identity_id"], ident["display_player_number"]
    assert cid == allocate_canonical_identity_id(fx.match_id, ab_event) and number == 1
    assert ident["state"] == "PROVISIONAL" and ident["member_count"] == 2 and ident["roster_player_id"] is None
    assert res["affected_canonical_identity_ids"] == [cid] and res["projection_status"] == "CONSISTENT"
    record("2_link_ab", event_id=ab_event, canonical_identity_id=cid, display_player_number=number,
           members=[m["tracklet_id"] for m in ident["members"]], revision=res["canonical_revision"],
           overlay=overlay_labels())

    # 4-5. link B-C -> same ID and number cover three tracklets
    res = api.link(B, C, key="accept-link-bc", expect=201).json()
    bc_event = res["event_id"]
    ident = api.identities()["identities"][0]
    assert (ident["canonical_identity_id"], ident["display_player_number"], ident["member_count"]) == (cid, 1, 3)
    rev_abc = res["canonical_revision"]
    record("4_link_bc", event_id=bc_event, canonical_identity_id=cid, display_player_number=1,
           members=[m["tracklet_id"] for m in ident["members"]], revision=rev_abc, overlay=overlay_labels())

    # 6. detail endpoint: members, genuine chronological gaps (not limited to 30 s) and supporting events
    detail = api.detail(cid)
    gaps = [g["genuine_gap_seconds"] for g in detail["identity"]["segment_gaps"]]
    assert gaps == [pytest.approx(18.0), pytest.approx(20.0)]
    assert detail["identity"]["supporting_event_ids"] == [ab_event, bc_event]
    assert [e["event_id"] for e in detail["events"]] == [ab_event, bc_event]
    assert detail["resolved_from_alias"] is False and detail["allocation_status"] == "ACTIVE"
    record("6_detail", member_count=len(detail["identity"]["members"]), genuine_gaps_seconds=gaps)

    # 7-8. tracklet endpoint: every member resolves to the same display identifier
    per = [api.tracklet(t) for t in (A, B, C)]
    assert {(r["canonical_identity_id"], r["display_player_number"], r["display_label"]) for r in per} == \
        {(cid, 1, "P1 (unverified)")}
    assert overlay_labels() == {t: ("PROVISIONAL", "P1 (unverified)") for t in (A, B, C)}

    # 9-10. retry with the original idempotency key -> original event, no duplicate authoritative row
    retry = api.link(A, B, key="accept-link-ab", expect=200).json()
    assert retry["idempotent_replay"] is True and retry["event_id"] == ab_event
    assert retry["commit_status"] == "ALREADY_COMMITTED"
    assert [r["event_id"] for r in api.rows()] == [ab_event, bc_event]
    record("9_retry", status=200, event_id=retry["event_id"], audit_rows=len(api.rows()))

    # 11. restart -> same identity, persisted projection READY at the same revision
    _restart(fx.store)
    api = Api(fx, job)
    after = api.identities()
    assert after["projection"]["persisted_status"] == "READY" and after["projection"]["source"] == "PERSISTED"
    assert after["projection"]["revision"] == rev_abc
    assert (after["identities"][0]["canonical_identity_id"], after["identities"][0]["display_player_number"]) == (cid, 1)
    record("11_restart", revision=after["projection"]["revision"], persisted_status="READY")

    # 12-13. cannot-link A-C -> explicit AMBIGUOUS, no trusted group
    res = api.cannot(A, C, key="accept-cannot-ac", expect=201).json()
    cl_event = res["event_id"]
    state = res["resulting_state"]["identities"][0]
    assert (state["canonical_identity_id"], state["state"], state["trusted"]) == (cid, "AMBIGUOUS", False)
    assert state["conflicts"][0]["type"] == "CANNOT_LINK_VIOLATION"
    assert api.identities(state="PROVISIONAL,VERIFIED")["total"] == 0
    assert api.identities(state="AMBIGUOUS")["total"] == 1
    assert {v[0] for v in overlay_labels().values()} == {"AMBIGUOUS"}
    record("12_cannot_link_ac", event_id=cl_event, state="AMBIGUOUS", revision=res["canonical_revision"],
           overlay=overlay_labels())

    # 14-15. revoke the cannot-link -> PROVISIONAL again
    res = api.revoke(cl_event, key="accept-revoke-cl", expect=201).json()
    assert api.identities()["identities"][0]["state"] == "PROVISIONAL"
    assert overlay_labels() == {t: ("PROVISIONAL", "P1 (unverified)") for t in (A, B, C)}
    record("14_revoke_cannot_link", event_id=res["event_id"], state="PROVISIONAL", revision=res["canonical_revision"])

    # 16-17. revoke B-C -> A-B keep the original identity and number; C unresolved
    res = api.revoke(bc_event, key="accept-revoke-bc", expect=201).json()
    ident = api.identities()["identities"]
    assert len(ident) == 1 and (ident[0]["canonical_identity_id"], ident[0]["display_player_number"]) == (cid, 1)
    assert [m["tracklet_id"] for m in ident[0]["members"]] == ["trk_0001", "trk_0002"]
    assert api.tracklet(C)["state"] == "UNKNOWN"
    labels = overlay_labels()
    assert labels[A] == labels[B] == ("PROVISIONAL", "P1 (unverified)") and labels[C][0] == "UNKNOWN"
    record("16_revoke_bc", event_id=res["event_id"], members=[m["tracklet_id"] for m in ident[0]["members"]],
           c_state="UNKNOWN", revision=res["canonical_revision"], overlay=labels)

    final_rows = api.rows()
    assert len(final_rows) == 5 and len({r["event_id"] for r in final_rows}) == 5
    assert api.status()["status"] == "CONSISTENT"
    out = os.environ.get("SPORTSALGO_PHASE6_TRANSCRIPT")
    if out:
        Path(out).write_text(json.dumps({"match_id": fx.match_id, "job_id": job, "steps": transcript}, indent=2))


def test_production_api_roster_binding_and_revocation(tmp_path, monkeypatch):
    """§17 step 18 (separate fixture): assign the anonymous identity to a roster player, then revoke it."""
    fx = CanonicalFixture(tmp_path, monkeypatch, name="Phase 6 acceptance (roster)")
    job = fx.add_job({1: frames(100, 120), 2: frames(138, 145)})
    player = fx.add_player("Alex Example", "9")
    api = Api(fx, job)
    link = api.link(1, 2, expect=201).json()
    cid = link["affected_canonical_identity_ids"][0]
    assign = api.post("assign_identity_to_roster", canonical_identity_id=cid, roster_player_id=player,
                      expect=201).json()
    ident = assign["resulting_state"]["identities"][0]
    assert (ident["canonical_identity_id"], ident["display_player_number"], ident["state"]) == (cid, 1, "VERIFIED")
    assert ident["roster_player_id"] == player
    assert api.tracklet(2)["display_label"] == "Alex Example #9 | P1"
    assert {v["status"] for v in api.overlay().values()} == {"VERIFIED"}
    api.revoke(assign["event_id"], expect=201)
    ident = api.identities()["identities"][0]
    assert (ident["canonical_identity_id"], ident["display_player_number"], ident["state"]) == (cid, 1, "PROVISIONAL")
    assert ident["roster_player_id"] is None
    # Unknown / archived roster players are refused before anything is appended.
    assert _detail_code(api.post("assign_identity_to_roster", canonical_identity_id=cid,
                                 roster_player_id="plr_missing", expect=404)) == "ROSTER_PLAYER_NOT_FOUND"
    assert len(api.rows()) == 3


# ------------------------------------------------------------------------------------------------ T-6.1 / validation
def test_t61_link_creates_provisional_identity_and_validates_scope(abc):
    fx, job, api = abc
    assert _detail_code(api.link(1, 99, expect=404)) == "TRACKLET_NOT_FOUND"
    assert _detail_code(api.link(1, 1, expect=422)) == "SELF_RELATION"
    assert _detail_code(api.post("link_tracklets", job_id="job_missing", subject={"source_track_id": 1},
                                 object={"source_track_id": 2}, expect=404)) == "JOB_NOT_FOUND"
    assert _detail_code(api.post("link_tracklets", subject={"tracklet_id": "trk_0001", "source_track_id": 5},
                                 object={"source_track_id": 2}, expect=422)) == "TRACKLET_REFERENCE_MISMATCH"
    no_job = api.c.post(f"/api/matches/{fx.match_id}/identity/events", json={
        "event_type": "link_tracklets", "idempotency_key": "missing-job-1", "reviewer": "QA",
        "subject": {"source_track_id": 1}, "object": {"source_track_id": 2}})
    assert no_job.status_code == 422 and _detail_code(no_job) == "INVALID_REQUEST"   # D8: job_id is required
    legacy_type = api.post("confirm", subject={"source_track_id": 1}, expect=422)
    assert _detail_code(legacy_type) == "UNSUPPORTED_EVENT_TYPE"
    assert api.rows() == []
    res = api.link(1, 2, expect=201).json()
    tracklets = res["resulting_state"]["tracklets"]
    assert [(t["tracklet_id"], t["state"], t["display_player_number"]) for t in tracklets] == \
        [("trk_0001", "PROVISIONAL", 1), ("trk_0002", "PROVISIONAL", 1)]


def test_cross_job_tracklet_link_is_refused(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job_a = fx.add_job({15: frames(0, 10)})
    job_b = fx.add_job({15: frames(20, 30)})
    api = Api(fx, job_a)
    res = api.post("link_tracklets", subject={"source_track_id": 15}, object={"source_track_id": 15, "job_id": job_b},
                   expect=422)
    assert _detail_code(res) == "CROSS_JOB_PAIR_UNSUPPORTED" and api.rows() == []
    # The same raw track ID in two jobs resolves to two independent tracklets.
    assert api.tracklet(15)["job_id"] == job_a
    other = api.c.get(f"/api/matches/{fx.match_id}/jobs/{job_b}/tracklets/trk_0015/canonical").json()
    assert other["job_id"] == job_b and other["state"] == "UNKNOWN"


# ------------------------------------------------------------------------------------------------ T-6.4 / T-6.5 / §10
def test_t64_genuine_overlap_link_refused_even_when_acknowledged(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({1: frames(0, 10), 2: frames(5, 15)})
    api = Api(fx, job)
    for ack in (False, True):
        res = api.link(1, 2, acknowledge_conflict=ack, expect=409)
        assert _detail_code(res) == "IDENTITY_CONFLICT" and res.json()["detail"]["committed"] is False
        assert res.json()["detail"]["new_conflicts"][0]["type"] == "GENUINE_CO_PRESENCE"
    assert api.rows() == [] and api.identities()["total"] == 0


def test_t64_synthetic_only_overlap_requires_and_records_acknowledgement(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({1: frames(0, 10), 2: frames(12, 20)}, synthetic={2: frames(8, 11.9)})
    api = Api(fx, job)
    res = api.link(1, 2, expect=409)
    assert _detail_code(res) == "ACKNOWLEDGEMENT_REQUIRED"
    assert res.json()["detail"]["warnings"][0]["type"] == "FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY"
    ok = api.link(1, 2, acknowledge_conflict=True, expect=201).json()
    assert ok["event"]["acknowledge_conflict"] is True
    ident = ok["resulting_state"]["identities"][0]
    assert ident["state"] == "PROVISIONAL" and ident["warnings"][0]["type"] == "FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY"


def test_t65_transitive_cannot_link_blocks_positive_link(abc):
    fx, job, api = abc
    api.link(1, 2, expect=201)
    cl = api.cannot(1, 3, expect=201).json()
    assert cl["resulting_state"]["tracklets"][1]["state"] == "UNKNOWN"   # C is not in the group: no conflict yet
    res = api.link(2, 3, acknowledge_conflict=True, expect=409)
    detail = res.json()["detail"]
    assert detail["code"] == "IDENTITY_CONFLICT" and detail["new_conflicts"][0]["type"] == "CANNOT_LINK_VIOLATION"
    assert detail["new_conflicts"][0]["conflicting_event_ids"] == [cl["event_id"]]
    assert len(api.rows()) == 2 and api.identities()["identities"][0]["state"] == "PROVISIONAL"


def test_merge_validates_union_and_keeps_aliases(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    # Groups {1,2} and {3,4} are compatible; {5,6} has a genuine co-presence with 2.
    job = fx.add_job({1: frames(0, 10), 2: frames(20, 30), 3: frames(40, 50), 4: frames(60, 70),
                      5: frames(25, 26), 6: frames(80, 90), 7: frames(100, 110), 8: frames(120, 130)})
    api = Api(fx, job)
    cid1 = api.link(1, 2, expect=201).json()["affected_canonical_identity_ids"][0]
    cid2 = api.link(3, 4, expect=201).json()["affected_canonical_identity_ids"][0]
    cid3 = api.link(5, 6, expect=201).json()["affected_canonical_identity_ids"][0]
    bad = api.post("merge_identities", canonical_identity_id=cid1, other_canonical_identity_id=cid3,
                   acknowledge_conflict=True, expect=409)
    assert bad.json()["detail"]["new_conflicts"][0]["type"] == "GENUINE_CO_PRESENCE"
    merged = api.post("merge_identities", canonical_identity_id=cid2, other_canonical_identity_id=cid1,
                      expect=201).json()
    survivor = merged["resulting_state"]["identities"][0]
    assert survivor["canonical_identity_id"] == cid1 and survivor["display_player_number"] == 1
    assert [a["canonical_identity_id"] for a in survivor["aliases"]] == [cid2]
    alias = api.detail(cid2)
    assert alias["resolved_from_alias"] is True and alias["resolved_canonical_identity_id"] == cid1
    assert alias["allocation"]["status"] == "SUPERSEDED"
    superseded = api.identities(state="SUPERSEDED")
    assert [(r["canonical_identity_id"], r["display_player_number"]) for r in superseded["identities"]] == [(cid2, 2)]
    # Absorbed numbers are never reused.
    nxt = api.link(7, 8, expect=201).json()["resulting_state"]["identities"][0]
    assert nxt["display_player_number"] == 4
    assert _detail_code(api.post("merge_identities", canonical_identity_id=cid1, other_canonical_identity_id=cid2,
                                 expect=409)) == "MERGE_SAME_IDENTITY"


def test_merge_with_incompatible_roster_bindings_is_refused(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({1: frames(0, 10), 2: frames(20, 30), 3: frames(40, 50), 4: frames(60, 70)})
    p1, p2 = fx.add_player("One", "1"), fx.add_player("Two", "2")
    api = Api(fx, job)
    cid1 = api.link(1, 2, expect=201).json()["affected_canonical_identity_ids"][0]
    cid2 = api.link(3, 4, expect=201).json()["affected_canonical_identity_ids"][0]
    api.post("assign_identity_to_roster", canonical_identity_id=cid1, roster_player_id=p1, expect=201)
    api.post("assign_identity_to_roster", canonical_identity_id=cid2, roster_player_id=p2, expect=201)
    res = api.post("merge_identities", canonical_identity_id=cid1, other_canonical_identity_id=cid2, expect=409)
    assert res.json()["detail"]["new_conflicts"][0]["type"] == "ROSTER_BINDING_CONFLICT"
    # A link that would join them is refused the same way (no back door around merge validation).
    assert _detail_code(api.link(2, 3, expect=409)) == "IDENTITY_CONFLICT"
    assert len(api.rows()) == 4


def test_assignment_that_contradicts_a_rejection_is_refused(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({1: frames(0, 10), 2: frames(20, 30)})
    player = fx.add_player("Rejected", "5")
    fx.legacy(job, 2, "reject", player)        # controlled legacy fixture row: tracklet 2 is NOT this player
    api = Api(fx, job)
    cid = api.link(1, 2, expect=201).json()["affected_canonical_identity_ids"][0]
    res = api.post("assign_identity_to_roster", canonical_identity_id=cid, roster_player_id=player, expect=409)
    assert res.json()["detail"]["new_conflicts"][0]["type"] == "ROSTER_REJECTION_VIOLATION"


def test_cannot_link_contradicting_group_is_recorded_as_ambiguous(abc):
    fx, job, api = abc
    api.link(1, 2, expect=201)
    res = api.cannot(2, 1, expect=201).json()
    ident = res["resulting_state"]["identities"][0]
    assert ident["state"] == "AMBIGUOUS" and ident["trusted"] is False and res["new_conflicts"]
    # Positive operations cannot extend an AMBIGUOUS identity.
    assert _detail_code(api.link(2, 3, expect=409)) == "IDENTITY_CONFLICT"


# ------------------------------------------------------------------------------------------------ split / revoke
def test_split_keeps_source_identity_and_blocks_obsolete_rejoin(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({t: frames(20 * t, 20 * t + 10) for t in range(1, 7)})
    api = Api(fx, job)
    first = api.link(1, 2, expect=201).json()
    cid = first["affected_canonical_identity_ids"][0]
    api.link(2, 3, expect=201)
    api.link(3, 4, expect=201)
    split = api.post("split_identity", canonical_identity_id=cid,
                     departing_members=[{"source_track_id": 3}, {"source_track_id": 4}], expect=201).json()
    states = {r["canonical_identity_id"]: r for r in api.identities()["identities"]}
    assert [m["tracklet_id"] for m in states[cid]["members"]] == ["trk_0001", "trk_0002"]
    new = next(r for c, r in states.items() if c != cid)
    assert new["display_player_number"] == 2 and [m["tracklet_id"] for m in new["members"]] == ["trk_0003", "trk_0004"]
    assert new["canonical_identity_id"] == allocate_canonical_identity_id(fx.match_id, split["event_id"])
    api.link(5, 6, expect=201)                 # unrelated later event: the suppressed B-C link stays suppressed
    assert api.tracklet(3)["canonical_identity_id"] != cid
    assert _detail_code(api.post("split_identity", canonical_identity_id=cid,
                                 departing_members=[{"source_track_id": 1}, {"source_track_id": 2}],
                                 expect=409)) == "EVENT_NOT_APPLICABLE"   # would empty the source
    assert _detail_code(api.post("split_identity", canonical_identity_id=cid,
                                 departing_members=[{"source_track_id": 6}], expect=409)) == "EVENT_NOT_APPLICABLE"
    api.revoke(split["event_id"], expect=201)  # revoking the split restores the group under the original ID
    assert api.tracklet(4)["canonical_identity_id"] == cid


def test_split_contradicted_by_active_roster_relationship(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({1: frames(0, 10), 2: frames(20, 30)})
    player = fx.add_player("Bound", "7")
    fx.legacy(job, 1, "confirm", player)       # controlled legacy fixture rows: both tracklets confirmed as player
    fx.legacy(job, 2, "confirm", player)
    api = Api(fx, job)
    cid = api.tracklet(1)["canonical_identity_id"]
    assert api.tracklet(2)["canonical_identity_id"] == cid and api.tracklet(1)["state"] == "VERIFIED"
    res = api.post("split_identity", canonical_identity_id=cid, departing_members=[{"source_track_id": 2}],
                   expect=409)
    assert _detail_code(res) == "SPLIT_BLOCKED_BY_ACTIVE_RELATIONSHIP"
    assert res.json()["detail"]["projection_issues"][0]["reason"] == "SPLIT_BLOCKED_STILL_CONNECTED"


def test_revoke_validation_and_retirement(abc):
    fx, job, api = abc
    link = api.link(1, 2, expect=201).json()
    cid = link["affected_canonical_identity_ids"][0]
    assert _detail_code(api.revoke("ide_missing", expect=404)) == "REVOKE_TARGET_NOT_FOUND"
    retire = api.revoke(link["event_id"], expect=201).json()
    assert api.identities()["total"] == 0
    retired = api.detail(cid)
    assert retired["allocation_status"] == "RETIRED" and retired["identity"] is None
    assert api.identities(state="RETIRED")["identities"][0]["canonical_identity_id"] == cid
    assert _detail_code(api.revoke(link["event_id"], expect=409)) == "ALREADY_REVOKED"
    assert _detail_code(api.revoke(retire["event_id"], expect=409)) == "REVOKE_TARGET_NOT_SUPPORTED"
    assert _detail_code(api.post("assign_identity_to_roster", canonical_identity_id=cid, roster_player_id="p",
                                 expect=409)) == "CANONICAL_IDENTITY_NOT_ACTIVE"
    relink = api.link(1, 2, expect=201).json()["resulting_state"]["identities"][0]
    assert relink["display_player_number"] == 2 and relink["canonical_identity_id"] != cid  # never reused
    fx.legacy(job, 3, "mark_unknown")
    legacy_id = api.rows()[-1]["review_id"]
    assert _detail_code(api.revoke(legacy_id, expect=409)) == "REVOKE_TARGET_LEGACY_REVIEW"


# ------------------------------------------------------------------------------------------------ T-6.3 / §11
def test_t63_idempotency_and_key_reuse(abc):
    fx, job, api = abc
    first = api.link(1, 2, key="idem-key-0001", expect=201).json()
    again = api.link(1, 2, key="idem-key-0001", expect=200).json()
    assert again["event_id"] == first["event_id"] and again["idempotent_replay"] is True
    reused = api.link(2, 3, key="idem-key-0001", expect=409)
    assert _detail_code(reused) == "IDEMPOTENCY_KEY_REUSED"
    assert reused.json()["detail"]["original_event_id"] == first["event_id"]
    assert len(api.rows()) == 1


def test_stale_expected_revision_is_rejected_before_append(abc):
    fx, job, api = abc
    r0 = api.identities()["projection"]["revision"]
    first = api.link(1, 2, key="stale-0001", expected_canonical_revision=r0, expect=201).json()
    stale = api.link(2, 3, key="stale-0002", expected_canonical_revision=r0, expect=409)
    assert _detail_code(stale) == "STALE_CANONICAL_REVISION"
    assert stale.json()["detail"]["current_canonical_revision"] == first["canonical_revision"]
    assert len(api.rows()) == 1
    # The exact committed retry is still recognised although its expected revision is now outdated.
    retry = api.link(1, 2, key="stale-0001", expected_canonical_revision=r0, expect=200).json()
    assert retry["event_id"] == first["event_id"]
    api.link(2, 3, key="stale-0003", expected_canonical_revision=first["canonical_revision"], expect=201)


def test_concurrent_identical_submissions_in_threads_commit_once(abc):
    fx, job, api = abc
    sub = IdentityEventSubmission(event_type="link_tracklets", job_id=job, idempotency_key="thread-key-0001",
                                  reviewer="QA", subject={"source_track_id": 1}, object={"source_track_id": 2})
    results, barrier = [], threading.Barrier(6)

    def worker():
        barrier.wait()
        results.append(submit_identity_event(fx.match_id, sub, store=fx.store))

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(code for code, _ in results) == [200] * 5 + [201]
    assert {body["event_id"] for _, body in results} == {event_id_for(fx.match_id, "thread-key-0001")}
    assert len(api.rows()) == 1


def test_concurrent_processes_commit_once_and_lose_no_decision(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({t: frames(20 * t, 20 * t + 10) for t in range(1, 7)})
    start = tmp_path / "start.flag"
    requests = [("same", 1, 2)] * 3 + [("other-a", 3, 4), ("other-b", 5, 6)]
    procs = []
    env = {**os.environ, "SPORTSALGO_DATA_ROOT": str(fx.store.root), "PYTHONPATH": str(ROOT)}
    for i, (key, a, b) in enumerate(requests):
        req = tmp_path / f"req{i}.json"
        req.write_text(json.dumps({"event_type": "link_tracklets", "job_id": job, "idempotency_key": f"proc-{key}-01",
                                   "reviewer": "QA", "subject": {"source_track_id": a},
                                   "object": {"source_track_id": b}}))
        procs.append(subprocess.Popen([sys.executable, "-m", "tests.identity_event_worker", fx.match_id, str(req),
                                       str(start)], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    start.write_text("go")
    outcomes = []
    for p in procs:
        out, err = p.communicate(timeout=300)
        assert p.returncode == 0, err.decode()[-2000:]
        outcomes.append(json.loads(out.decode().strip().splitlines()[-1]))
    same = [o for o in outcomes[:3]]
    assert sorted(o["status"] for o in same) == [200, 200, 201]
    assert {o["event_id"] for o in same} == {event_id_for(fx.match_id, "proc-same-01")}
    assert [o["status"] for o in outcomes[3:]] == [201, 201]
    rows = read_audit_log(fx.store, fx.match_id)["rows"]
    assert len(rows) == 3 and len({r["event_id"] for r in rows}) == 3
    final = cs.CanonicalIdentityStore(fx.match_id, store=fx.store).load()
    assert final["status"] == "READY" and final["content"]["summary"]["identities"] == 3


# ------------------------------------------------------------------------------------------------ torn log (§5)
def test_torn_final_record_blocks_writes_until_explicit_quarantine(abc):
    fx, job, api = abc
    api.link(1, 2, expect=201)
    audit = fx.audit
    good = audit.read_bytes()
    torn = b'{"schema_version": "2.0.0", "event_id": "ide_torn", "event_ty'
    audit.write_bytes(good + torn)
    damaged = audit.read_bytes()
    res = api.link(2, 3, expect=409)
    detail = res.json()["detail"]
    assert detail["code"] == "AUTHORITATIVE_LOG_RECOVERY_REQUIRED" and detail["committed"] is False
    assert detail["audit_log"]["status"] == "TORN_FINAL_RECORD"
    assert audit.read_bytes() == damaged                       # never appended to, never silently truncated
    status = api.status()
    assert status["status"] == "AUTHORITATIVE_LOG_RECOVERY_REQUIRED"
    assert inspect_audit_bytes(damaged)["rows"][-1]["event_id"] == api.rows()[0]["event_id"]
    wrong = api.c.post(f"/api/matches/{fx.match_id}/identity/recovery", json={
        "action": "quarantine_torn_audit_tail", "reviewer": "Ops", "expected_audit_sha256": "0" * 64})
    assert wrong.status_code == 409 and _detail_code(wrong) == "STALE_AUDIT_CHECKSUM"
    rec = api.c.post(f"/api/matches/{fx.match_id}/identity/recovery", json={
        "action": "quarantine_torn_audit_tail", "reviewer": "Ops",
        "expected_audit_sha256": status["audit_log"]["sha256"]})
    assert rec.status_code == 200, rec.text
    body = rec.json()
    assert audit.read_bytes() == good and body["quarantined_bytes"] == len(torn)
    qrec = json.loads((fx.store.root / "matches" / fx.match_id / body["quarantine_record"]).read_text())
    import base64
    assert base64.b64decode(qrec["tail_base64"]) == torn and qrec["original_audit_sha256"] == \
        hashlib.sha256(damaged).hexdigest()
    assert (Path(fx.store.root / "matches" / fx.match_id / body["quarantine_record"]).with_suffix(".bin")
            .read_bytes() == torn)
    api.link(2, 3, expect=201)
    assert len(api.rows()) == 2 and api.status()["status"] == "CONSISTENT"


def test_unterminated_complete_record_is_terminated_not_merged(abc):
    fx, job, api = abc
    api.link(1, 2, expect=201)
    audit = fx.audit
    audit.write_bytes(audit.read_bytes().rstrip(b"\n"))        # complete record whose newline was lost
    assert read_audit_log(fx.store, fx.match_id)["status"] == "UNTERMINATED_COMPLETE_FINAL_RECORD"
    res = api.link(2, 3, expect=201).json()
    assert res["commit"]["log_repair"] == "NEWLINE_TERMINATED_COMPLETE_FINAL_RECORD"
    log = read_audit_log(fx.store, fx.match_id)
    assert log["status"] == "INTACT" and len(log["rows"]) == 2


def test_corrupt_interior_record_blocks_writes_without_automatic_recovery(abc):
    fx, job, api = abc
    api.link(1, 2, expect=201)
    audit = fx.audit
    damaged = b"{not json}\n" + audit.read_bytes()
    audit.write_bytes(damaged)
    assert _detail_code(api.link(2, 3, expect=409)) == "AUTHORITATIVE_LOG_RECOVERY_REQUIRED"
    rec = api.c.post(f"/api/matches/{fx.match_id}/identity/recovery", json={
        "action": "quarantine_torn_audit_tail", "reviewer": "Ops",
        "expected_audit_sha256": hashlib.sha256(damaged).hexdigest()})
    assert rec.status_code == 409 and _detail_code(rec) == "MANUAL_RECOVERY_REQUIRED"
    rebuild = api.c.post(f"/api/matches/{fx.match_id}/identity/recovery",
                         json={"action": "rebuild_projections", "reviewer": "Ops"})
    assert rebuild.status_code == 409
    assert audit.read_bytes() == damaged
    assert cs.recover_identity_projections(fx.store, match_ids=[fx.match_id])[0]["audit_log"]["status"] == \
        "CORRUPT_INTERIOR_RECORD"
    assert audit.read_bytes() == damaged


# ------------------------------------------------------------------------------------------------ T-6.8 / T-6.10
def test_t68_canonical_reads_are_side_effect_free(abc):
    fx, job, api = abc
    root = fx.store.root
    before = _tree(root)
    for path in ("canonical-identities", "canonical-identities?state=PROVISIONAL",
                 f"jobs/{job}/tracklets/trk_0001/canonical", "identity/projection-status"):
        assert api.c.get(f"/api/matches/{fx.match_id}/{path}").status_code == 200
    assert api.c.get(f"/api/matches/{fx.match_id}/canonical-identities/cid_000000000000000000000000").status_code == 404
    assert _tree(root) == before                                # uninitialised match: nothing created
    link = api.link(1, 2, expect=201).json()
    cid = link["affected_canonical_identity_ids"][0]
    before = _tree(root)
    for path in ("canonical-identities", f"canonical-identities/{cid}", f"jobs/{job}/tracklets/1/canonical",
                 "identity/projection-status"):
        assert api.c.get(f"/api/matches/{fx.match_id}/{path}").status_code == 200
    assert _tree(root) == before


def test_t610_pagination_and_state_filters_with_513_identities(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    job = fx.add_job({t: [10 * t, 10 * t + 1] for t in range(1, 1027)})
    for k in range(1, 514):                                      # bulk fixture links (setup only)
        fx.link(job, 2 * k - 1, 2 * k)
    api = Api(fx, job)
    page = api.identities(limit=100, offset=500)
    assert page["total"] == 513 and len(page["identities"]) == 13
    assert [r["display_player_number"] for r in page["identities"]] == list(range(501, 514))
    first = api.identities(limit=50, offset=0)
    assert [r["display_player_number"] for r in first["identities"]] == list(range(1, 51))
    assert api.identities(state="PROVISIONAL", limit=1)["total"] == 513
    assert api.identities(state="AMBIGUOUS")["total"] == 0
    assert api.c.get(f"/api/matches/{fx.match_id}/canonical-identities", params={"state": "BOGUS"}).status_code == 422
    assert page["unresolved_tracklets"] == 0


# ------------------------------------------------------------------------------------------------ D4 / D8 (T-6.7, T-6.9)
def _two_job_workspace(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store
    from src.storage.schemas import JobStatus

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True,
                          with_roster_player=True)
    st, mid, job_a = ws["store"], ws["match_id"], ws["job_id"]
    job_b = st.create_job(mid, pipeline_id="deep_eiou_swin6", pipeline_name="Second run", configuration={},
                          job_type="cv_pipeline", status=JobStatus.COMPLETED, current_stage="Completed").job_id
    shutil.copytree(st.get_job_output_dir(mid, job_a), st.get_job_output_dir(mid, job_b), dirs_exist_ok=True)
    return ws, st, mid, job_a, job_b


def test_t67_d4_same_track_id_in_two_jobs_keeps_independent_records(tmp_path, monkeypatch):
    ws, st, mid, job_a, job_b = _two_job_workspace(tmp_path, monkeypatch)
    pid = ws["player"]["player"]["player_id"]
    c = _client()
    ra = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": job_a, "action": "manual_assign",
                                                       "assigned_player_id": pid, "reviewer": "Coach"})
    rb = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": job_b, "action": "mark_unknown",
                                                       "reviewer": "Coach"})
    assert ra.status_code == rb.status_code == 200
    records = {(r["job_id"], r["track_id"]): r for r in c.get(f"/api/matches/{mid}/reviews").json()}
    assert set(records) == {(job_a, 101), (job_b, 101)}
    assert records[(job_a, 101)]["action"] == "manual_assign" and records[(job_b, 101)]["action"] == "unresolved"
    assert records[(job_a, 101)]["tracklet_id"] == "trk_0101"
    # A later review in job A supersedes only job A's record (archived, never deleted).
    c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": job_a, "action": "defer", "reviewer": "C"})
    records = {(r["job_id"], r["track_id"]): r for r in c.get(f"/api/matches/{mid}/reviews").json()}
    assert records[(job_a, 101)]["action"] == "unresolved" and records[(job_b, 101)]["review_id"] == rb.json()["review_id"]
    from src.identity.human_review import get_job_decision_state_map
    assert get_job_decision_state_map(mid, job_a, store=st)["trk_0101"]["lifecycle_state"] == "DEFERRED"
    assert get_job_decision_state_map(mid, job_b, store=st)["trk_0101"]["lifecycle_state"] == "UNKNOWN"
    # Pre-Phase 6 unscoped records stay in their own scope.
    legacy = st.save_review(mid, track_id=101, action="unresolved")
    st.save_review(mid, track_id=101, job_id=job_b, action="unresolved", review_id="rev_jobb0002")
    assert legacy.review_id in {r["review_id"] for r in st.list_reviews(mid)}
    assert rb.json()["review_id"] not in {r["review_id"] for r in st.list_reviews(mid)}


def test_t69_d8_omitted_job_id_policy(tmp_path, monkeypatch):
    ws, st, mid, job_a, job_b = _two_job_workspace(tmp_path, monkeypatch)
    c = _client()
    res = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "action": "mark_unknown"})
    assert res.status_code == 422
    detail = res.json()["detail"]
    assert detail["code"] == "JOB_ID_REQUIRED" and detail["eligible_job_ids"] == sorted([job_a, job_b])
    assert read_audit_log(st, mid)["rows"] == []

    from tests.test_diagnostic_fixes import _setup_job_store
    single = _setup_job_store(tmp_path / "single", monkeypatch, with_tracklets_index=True, with_evidence=False,
                              with_roster_player=False)
    one = c.post(f"/api/matches/{single['match_id']}/reviews", json={"track_id": 101, "action": "mark_unknown"}).json()
    assert one["job_id"] == single["job_id"] and one["warnings"] == ["JOB_ID_INFERRED_SINGLE_ELIGIBLE_JOB"]
    assert one["identity_decision_recorded"] is True and one["commit_status"] == "COMMITTED"

    none = _setup_job_store(tmp_path / "none", monkeypatch, with_tracklets_index=False, with_evidence=False,
                            with_roster_player=False)
    pre = c.post(f"/api/matches/{none['match_id']}/reviews", json={"track_id": 101, "action": "mark_unknown"}).json()
    assert pre["identity_decision_recorded"] is False and pre["warnings"] == ["JOB_ID_OMITTED_NO_CV_JOB"]
    assert read_audit_log(none["store"], none["match_id"])["rows"] == []


# ------------------------------------------------------------------------------------------------ legacy route (§16)
def test_legacy_review_is_event_first_and_globally_validated(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True,
                          with_roster_player=True)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    c = _client()
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id = st, mid
    fx.audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    api = Api(fx, jid)
    api.link(101, 102, expect=201)
    rej = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 102, "job_id": jid, "action": "reject",
                                                        "assigned_player_id": pid, "reviewer": "Coach"})
    assert rej.status_code == 200 and rej.json()["projection_status"] == "CONSISTENT"
    bad = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": jid, "action": "manual_assign",
                                                        "assigned_player_id": pid, "reviewer": "Coach"})
    assert bad.status_code == 409 and _detail_code(bad) == "IDENTITY_CONFLICT"
    assert bad.json()["detail"]["new_conflicts"][0]["type"] == "ROSTER_REJECTION_VIOLATION"
    assert len(api.rows()) == 2
    ok = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": jid, "action": "mark_unknown",
                                                       "reviewer": "Coach", "idempotency_key": "legacy-key-1"}).json()
    assert ok["commit_status"] == "COMMITTED" and ok["canonical_identity"]["state"] == "PROVISIONAL"
    again = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 101, "job_id": jid, "action": "mark_unknown",
                                                          "reviewer": "Coach", "idempotency_key": "legacy-key-1"}).json()
    assert again["review_id"] == ok["review_id"] and again["idempotent_replay"] is True
    assert len(api.rows()) == 3
    # decisions.json is the projection of the log, with provenance of the history it includes.
    dec = json.loads((st.get_job_output_dir(mid, jid) / "identity" / "review_results" / "decisions.json").read_text())
    assert dec["last_review_id"] == ok["review_id"] and dec["applied_review_rows"] == 2


# ------------------------------------------------------------------------------------------------ gallery (§7, T-6.2)
def _prompt08(tmp_path, monkeypatch):
    from tests.test_canonical_player_mapping import _setup_prompt08_workspace

    return _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}},
                                      {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
        {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}},
                                      {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
    ])


def test_t62_assignment_verifies_identity_without_promoting_unconfirmed_evidence(tmp_path, monkeypatch):
    from src.identity.player_memory import PlayerIdentityMemory

    ws = _prompt08(tmp_path, monkeypatch)
    st, mid, jid, pid = ws["store"], ws["match_id"], ws["job_id"], ws["p1"]["player_id"]
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id = st, mid
    api = Api(fx, jid)
    link = api.link(104, 218, expect=201).json()
    assert link["memory_health"] == "READY"
    cid = link["affected_canonical_identity_ids"][0]
    prototypes_before = PlayerIdentityMemory(mid, store=st)._load()[0]["confirmed_prototypes"]
    assign = api.post("assign_identity_to_roster", canonical_identity_id=cid, roster_player_id=pid, expect=201).json()
    assert assign["resulting_state"]["identities"][0]["state"] == "VERIFIED"
    assert assign["projections"]["memory"]["refresh_path"] == "DECISION_ONLY_REFRESH"
    manifest, health = PlayerIdentityMemory(mid, store=st)._load()
    # An identity-level roster assignment never promotes the members' unconfirmed appearance evidence.
    assert health == "READY" and manifest["confirmed_prototypes"] == prototypes_before
    assert not {p.get("tracklet_id") for p in manifest["confirmed_prototypes"]} & {"trk_0104", "trk_0218"}
    # An explicit per-tracklet human confirmation admits that tracklet's evidence only.
    c = _client()
    res = c.post(f"/api/matches/{mid}/reviews", json={"track_id": 104, "job_id": jid, "action": "manual_assign",
                                                        "assigned_player_id": pid, "reviewer": "Coach"})
    assert res.status_code == 200, res.text
    assert res.json()["projections"]["memory"]["gallery_rebuilt"] is True
    manifest, _ = PlayerIdentityMemory(mid, store=st)._load()
    admitted = {p.get("tracklet_id") for p in manifest["confirmed_prototypes"]} - \
        {p.get("tracklet_id") for p in prototypes_before}
    assert admitted == {"trk_0104"}
    # A conflict on the trusted identity removes the trusted evidence (AMBIGUOUS never stays in the gallery).
    cl = api.cannot(104, 218, expect=201).json()
    assert cl["projections"]["memory"]["refresh_reason"] == "CANONICAL_CONFLICT_SET_CHANGED"
    manifest, _ = PlayerIdentityMemory(mid, store=st)._load()
    assert "trk_0104" not in {p.get("tracklet_id") for p in manifest["confirmed_prototypes"]}
    assert manifest["canonical_gallery_exclusions"] == [[jid, "trk_0104"]]


# ------------------------------------------------------------------------------------------------ §15 reconciliation
def test_committed_event_marks_reconciliation_stale_and_never_confirms(tmp_path, monkeypatch):
    from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService

    ws = _prompt08(tmp_path, monkeypatch)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    svc = ShadowReconciliationService(mid, store=st)
    run = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE",
                                                                            force_rebuild=True))
    run_id = run["manifest"]["reconciliation_run_id"]
    audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    assert not audit.exists() or audit.read_bytes() == b""     # T-6.6: reconciliation appended no event
    baseline = svc.get_reconciliation_candidates(jid, run_id=run_id, limit=500)["candidates"]
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id = st, mid
    res = Api(fx, jid).link(104, 218, expect=201).json()
    assert svc.get_reconciliation_status(jid, run_id=run_id)["run_health"] == "STALE_MEMORY_REVISION"
    after = svc.get_reconciliation_candidates(jid, run_id=run_id, limit=500)["candidates"]
    strip = lambda rows: [(c["candidate_id"], c["appearance_similarity"], c["review_status"]) for c in rows]
    assert strip(after) == strip(baseline)                       # ranking and scores unchanged; nothing confirmed
    cand = next(c for c in after if c["source_tracklet_id"] == "trk_0218" and c.get("target_tracklet_id") == "trk_0104")
    assert cand["same_canonical_identity"] is True
    assert cand["target_canonical_identity_id"] == res["affected_canonical_identity_ids"][0]
    assert len(read_audit_log(st, mid)["rows"]) == 1

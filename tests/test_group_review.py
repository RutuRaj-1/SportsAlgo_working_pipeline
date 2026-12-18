"""Phase 8C: group-level Human Review, batch transactions, timelines, dashboard, evidence/video access and D18.

Every test uses a temporary store built by the shared Phase 5/6 fixture builder (empty roster, no canonical identity).
Human decisions here are *controlled fixture decisions* by a clearly labelled fixture reviewer on synthetic data;
they are never written to a real match workspace. All writes go through the production HTTP API / services.

Fixture (UNASSISTED, OPEN grouping profile):
  G001 = trk_0104 -> trk_0218 -> trk_0250  (compatible three-tracklet machine proposal; trk_0218 has synthetic rows)
  G002 = trk_0300 -> trk_0320              (becomes incompatible once a cannot-link between them exists)
  trk_0219                                 (competing tracklet; unresolved)
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.identity import group_review as gr
from src.identity import video_outputs as vo
from src.identity.grouping import GroupingConfig, GroupingProposalService
from src.identity.identity_transactions import read_audit_log
from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService

REVIEWER = "Fixture Reviewer (controlled test)"
OPEN = GroupingConfig(profile="CUSTOM", min_similarity=0.5, min_margin=0.0, abstain_on_reconciliation_ambiguity=False)


def _s(fid: int, weights: Dict[int, float]) -> Dict[str, Any]:
    return {"frame_id": fid, "timestamp_seconds": fid / 30.0, "weights": weights}


SPECS = [
    {"track_id": 104, "samples": [_s(0, {4: 1.0}), _s(180, {4: 1.0})]},
    {"track_id": 218, "samples": [_s(720, {4: 0.99, 5: 0.1}), _s(900, {4: 0.99, 5: 0.1})],
     "synthetic_frames": list(range(800, 811))},
    {"track_id": 219, "samples": [_s(740, {4: 0.9, 6: 0.44}), _s(880, {4: 0.9, 6: 0.44})]},
    {"track_id": 250, "samples": [_s(1200, {4: 0.97}), _s(1260, {4: 0.97})]},
    {"track_id": 300, "samples": [_s(1500, {7: 1.0}), _s(1560, {7: 1.0})]},
    {"track_id": 320, "samples": [_s(1800, {7: 0.98, 8: 0.1}), _s(1860, {7: 0.98, 8: 0.1})]},
]


class WS:
    def __init__(self, tmp_path, monkeypatch):
        from tests.test_canonical_player_mapping import _setup_prompt08_workspace

        ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=SPECS, empty_roster=True)
        self.st, self.m, self.j = ws["store"], ws["match_id"], ws["job_id"]
        ShadowReconciliationService(self.m, store=self.st).generate_tracklet_candidates(
            self.j, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE", force_rebuild=True))
        self.svc = GroupingProposalService(self.m, store=self.st)
        self.run = self.svc.generate(self.j, mode="UNASSISTED", config=OPEN)["proposal_run_id"]
        content = self.svc.load_run(self.run)["content"]
        self.sha = self.svc.load_run(self.run)["manifest"]["content_sha256"]
        self.groups = {g["proposal_label"]: g for g in content["groups"]}
        self.c = TestClient(_app())
        self._n = 0

    # -- helpers ----------------------------------------------------------------------------------------------
    def gid(self, label: str) -> str:
        return self.groups[label]["proposal_group_id"]

    def key(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}-{self._n:04d}-fixture"

    def revision(self) -> str:
        return self.c.get(f"/api/matches/{self.m}/identity/projection-status").json()["canonical"]["current_revision"]

    def plan(self, label: str = None, expect: int = 200, **body) -> Dict[str, Any]:
        payload = {"job_id": self.j, **body}
        if label:
            payload.update(proposal_run_id=self.run, proposal_group_id=self.gid(label))
        res = self.c.post(f"/api/matches/{self.m}/identity/review/plan", json=payload)
        assert res.status_code == expect, res.text
        return res.json()

    def commit(self, label: str = None, *, key: str = None, revision: str = None, **body):
        payload = {"job_id": self.j, "reviewer": REVIEWER, "idempotency_key": key or self.key("batch"),
                   "expected_canonical_revision": revision or self.revision(), **body}
        if label:
            payload.update(proposal_run_id=self.run, proposal_group_id=self.gid(label))
            payload.setdefault("expected_proposal_content_sha256", self.sha)
        return self.c.post(f"/api/matches/{self.m}/identity/review/batches", json=payload)

    def disposition(self, label: str, action: str, expect: int = 201, **body):
        res = self.c.post(f"/api/matches/{self.m}/identity/review/dispositions", json={
            "job_id": self.j, "proposal_run_id": self.run, "proposal_group_id": self.gid(label), "action": action,
            "reviewer": REVIEWER, "idempotency_key": self.key("disp"), **body})
        assert res.status_code == expect, res.text
        return res.json()

    def event(self, event_type: str, a: int, b: int, expect: int = 201, **body):
        res = self.c.post(f"/api/matches/{self.m}/identity/events", json={
            "event_type": event_type, "job_id": self.j, "idempotency_key": self.key("evt"), "reviewer": REVIEWER,
            "subject": {"source_track_id": a}, "object": {"source_track_id": b}, **body})
        assert res.status_code == expect, res.text
        return res.json()

    def identities(self) -> List[Dict[str, Any]]:
        return self.c.get(f"/api/matches/{self.m}/canonical-identities").json()["identities"]

    def audit_rows(self) -> List[Dict[str, Any]]:
        return read_audit_log(self.st, self.m)["rows"]

    def files(self) -> Dict[str, str]:
        root = self.st.root
        return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(root.rglob("*")) if p.is_file() and "locks" not in p.parts}


def _app():
    from src.server import app

    return app


def _restart(ws: WS) -> None:
    from tests.test_identity_event_api import _restart as restart

    restart(ws.st)
    ws.c = TestClient(_app())


@pytest.fixture
def ws(tmp_path, monkeypatch):
    return WS(tmp_path, monkeypatch)


def _members(identity: Dict[str, Any]) -> List[str]:
    return sorted(m["tracklet_id"] for m in identity["members"])


# ---------------------------------------------------------------------------------------------------------------
# §21 A-H: plan, exclusion, commit, stable identity, idempotent retry, restart persistence
# ---------------------------------------------------------------------------------------------------------------
def test_group_review_acceptance_flow_with_exclusion_retry_and_restart(ws):
    assert sorted(ws.groups) == ["G001", "G002"]
    assert [m["tracklet_id"] for m in ws.groups["G001"]["members"]] == ["trk_0104", "trk_0218", "trk_0250"]
    # A: the proposed group and its timeline (read-only)
    group = ws.c.get(f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/groups/{ws.gid('G001')}").json()
    assert group["authoritative"] is False and len(group["supporting_relationships"]) == 2
    before = ws.files()
    # B: full-group plan (no writes)
    plan = ws.plan("G001")
    assert plan["plan_status"] == "READY" and plan["committable"] and plan["component_count"] == 1
    assert [(o["subject_tracklet_id"], o["object_tracklet_id"]) for o in plan["operations"]] == [
        ("trk_0104", "trk_0218"), ("trk_0218", "trk_0250")]
    assert plan["resulting_identity"]["allocation"] == "NEW_IDENTITY"
    assert plan["resulting_identity"]["simulated_state"] == "PROVISIONAL" and plan["authoritative"] is False
    assert {r["relationship_id"] for r in plan["relationships"]["competing"]}            # competing edges reported
    assert ws.files() == before and ws.audit_rows() == []
    # C: exclude trk_0250 (review-session state only) -> the plan follows the persisted exclusion
    ws.disposition("G001", "EXCLUDE_MEMBER", tracklet_id="trk_0250", notes="end member looks different")
    assert ws.audit_rows() == []                                                         # never authoritative
    plan = ws.plan("G001")
    assert [t["tracklet_id"] for t in plan["selection"]["selected_tracklets"]] == ["trk_0104", "trk_0218"]
    assert plan["selection"]["excluded_tracklets"] == [{"tracklet_id": "trk_0250", "reason": "EXCLUDED_BY_DISPOSITION"}]
    assert len(plan["operations"]) == 1 and plan["plan_status"] == "READY"
    # D: commit the selected set
    key = ws.key("accept-g001")
    res = ws.commit("G001", key=key)
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["batch_status"] == "COMMITTED" and body["atomic"] is False and len(body["committed_event_ids"]) == 1
    assert body["projection_status"] == "CONSISTENT"
    # E: exactly one stable canonical identity; trk_0250 stays unresolved
    identities = ws.identities()
    assert len(identities) == 1 and _members(identities[0]) == ["trk_0104", "trk_0218"]
    cid, number = identities[0]["canonical_identity_id"], identities[0]["display_player_number"]
    assert identities[0]["state"] == "PROVISIONAL"
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/250/canonical").json()["state"] == "UNKNOWN"
    # F: exact retry -> ALREADY_COMMITTED, no duplicate events (even though the batch advanced the revision)
    rows = len(ws.audit_rows())
    again = ws.commit("G001", key=key, revision=body["expected_canonical_revision"])
    assert again.status_code == 200 and again.json()["batch_status"] == "ALREADY_COMMITTED"
    assert again.json()["committed_event_ids"] == body["committed_event_ids"] and len(ws.audit_rows()) == rows
    # key reuse with a different request is refused
    reuse = ws.commit("G002", key=key, revision=body["expected_canonical_revision"])
    assert reuse.status_code == 409 and reuse.json()["detail"]["code"] == "IDEMPOTENCY_KEY_REUSED"
    # G/H: restart; canonical identity, batch and review progress persist
    _restart(ws)
    identities = ws.identities()
    assert [(i["canonical_identity_id"], i["display_player_number"]) for i in identities] == [(cid, number)]
    batch = ws.c.get(f"/api/matches/{ws.m}/identity/review/batches/{body['batch_id']}").json()
    assert batch["batch_status"] == "COMMITTED"
    queue = ws.c.get(f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/review-queue").json()
    state = {g["proposal_label"]: g for g in queue["groups"]}
    assert state["G001"]["review_state"] == "ACCEPTED" and state["G001"]["excluded_tracklet_ids"] == ["trk_0250"]
    assert state["G002"]["review_state"] == "UNREVIEWED" and queue["pending_groups"] == 1
    events = [r for r in ws.audit_rows() if r.get("event_type") == "link_tracklets"]
    assert len(events) == 1 and events[0]["reviewer"] == REVIEWER and "group-review" in events[0]["notes"]


# ---------------------------------------------------------------------------------------------------------------
# §21 I + global component conflicts (with negative control)
# ---------------------------------------------------------------------------------------------------------------
def test_incompatible_group_is_refused_and_transitive_conflict_blocks_whole_group(ws, monkeypatch):
    ws.event("cannot_link_tracklets", 300, 320)                       # existing authoritative cannot-link
    plan = ws.plan("G002")
    assert plan["plan_status"] == "BLOCKED" and not plan["committable"]
    assert {c["type"] for c in plan["validation"]["blocking_conflicts"]} == {"CANNOT_LINK_VIOLATION"}
    rows = len(ws.audit_rows())
    res = ws.commit("G002")
    assert res.status_code == 409 and res.json()["batch_status"] == "REFUSED"
    assert len(ws.audit_rows()) == rows
    # Transitive: A-C cannot-link; A-B and B-C are each pairwise compatible, the whole group is not.
    ws.event("cannot_link_tracklets", 104, 250)
    for a, b in ((104, 218), (218, 250)):
        assert ws.c.post(f"/api/matches/{ws.m}/identity/events/validate", json={
            "event_type": "link_tracklets", "job_id": ws.j, "idempotency_key": ws.key("v"), "reviewer": REVIEWER,
            "subject": {"source_track_id": a}, "object": {"source_track_id": b}}).json()["valid"] is True
    plan = ws.plan("G001")
    assert plan["plan_status"] == "BLOCKED"
    conflict = plan["validation"]["blocking_conflicts"][0]
    assert conflict["type"] == "CANNOT_LINK_VIOLATION"
    assert {t["tracklet_id"] for t in conflict["tracklets"]} == {"trk_0104", "trk_0250"}
    rows = len(ws.audit_rows())
    assert ws.commit("G001").status_code == 409 and len(ws.audit_rows()) == rows
    assert not any(i["state"] == "AMBIGUOUS" for i in ws.identities())

    # Negative control: without whole-component plan validation the batch would start committing and stop half
    # way (the per-event gate still refuses the second link), leaving a partial identity behind.
    real = gr._evaluate

    def pairwise_only(ctx, events, after, job, selected, ack):
        result = real(ctx, events, after, job, selected, ack)
        return {**result, "status": "READY"}

    monkeypatch.setattr(gr, "_evaluate", pairwise_only)
    res = ws.commit("G001")
    assert res.status_code == 409 and res.json()["batch_status"] == "PARTIALLY_COMMITTED"
    assert res.json()["refused_operation"]["refusal"]["code"] == "IDENTITY_CONFLICT"
    assert len(ws.audit_rows()) == rows + 1
    assert not any(i["state"] == "AMBIGUOUS" for i in ws.identities())              # hard gate still held


# ---------------------------------------------------------------------------------------------------------------
# §21 J/K + §8: DIFFERENT_PERSON vs ordinary rejection vs deferral
# ---------------------------------------------------------------------------------------------------------------
def test_different_person_rejection_and_deferral_stay_distinct(ws):
    status = lambda: ws.c.get(f"/api/matches/{ws.m}/canonical-identities").json()["summary"]   # noqa: E731
    revision = ws.revision()
    # K: ordinary rejection of a proposal and of a relationship: no event, no cannot-link, no revision change
    ws.disposition("G002", "REJECT_PROPOSAL", notes="not convinced")
    rel = ws.groups["G001"]["supporting_relationships"][1]["relationship_id"]
    ws.disposition("G001", "DEFER_RELATIONSHIP", relationship_id=rel)
    assert ws.audit_rows() == [] and ws.revision() == revision
    assert ws.c.get(f"/api/matches/{ws.m}/canonical-identities").json()["summary"]["identities"] == 0
    queue = {g["proposal_label"]: g for g in ws.c.get(
        f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/review-queue").json()["groups"]}
    assert queue["G002"]["review_state"] == "REJECTED" and queue["G001"]["deferred_relationship_ids"] == [rel]
    # deferred relationship persists across restart and stays unselected (unresolved) by default
    _restart(ws)
    plan = ws.plan("G001")
    assert plan["plan_status"] == "DISCONNECTED_SELECTION"
    assert any(r["relationship_id"] == rel and r["reason"] == "DEFERRED_BY_DISPOSITION"
               for r in plan["relationships"]["not_selected"])
    ws.disposition("G002", "REOPEN_PROPOSAL")
    queue = {g["proposal_label"]: g for g in ws.c.get(
        f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/review-queue").json()["groups"]}
    assert queue["G002"]["review_state"] == "IN_REVIEW"
    # J: explicit DIFFERENT_PERSON is an authoritative cannot-link through the transaction service
    res = ws.c.post(f"/api/matches/{ws.m}/identity/review/different-person", json={
        "job_id": ws.j, "tracklet_a": "trk_0300", "tracklet_b": "trk_0320", "reviewer": REVIEWER,
        "idempotency_key": ws.key("dp"), "proposal_run_id": ws.run, "proposal_group_id": ws.gid("G002"),
        "relationship_id": ws.groups["G002"]["supporting_relationships"][0]["relationship_id"]})
    assert res.status_code == 201, res.text
    assert res.json()["event_type"] == "cannot_link_tracklets" and res.json()["decision"] == "DIFFERENT_PERSON"
    rows = ws.audit_rows()
    assert [r["event_type"] for r in rows] == ["cannot_link_tracklets"]
    canonical = ws.c.get(f"/api/matches/{ws.m}/canonical-identities").json()
    assert canonical["summary"]["identities"] == 0
    dispositions = ws.c.get(f"/api/matches/{ws.m}/identity/review/dispositions").json()
    assert dispositions["authoritative"] is False
    assert [d["action"] for d in dispositions["dispositions"]] == [
        "REJECT_PROPOSAL", "DEFER_RELATIONSHIP", "REOPEN_PROPOSAL", "DIFFERENT_PERSON_RECORDED"]
    assert dispositions["dispositions"][-1]["linked_event_id"] == rows[0]["event_id"]
    # invalid disposition targets are refused
    bad = ws.c.post(f"/api/matches/{ws.m}/identity/review/dispositions", json={
        "job_id": ws.j, "proposal_run_id": ws.run, "proposal_group_id": ws.gid("G001"), "action": "EXCLUDE_MEMBER",
        "tracklet_id": "trk_0300", "reviewer": REVIEWER, "idempotency_key": ws.key("disp")})
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "TRACKLET_NOT_GROUP_MEMBER"
    assert status()["identities"] == 0


# ---------------------------------------------------------------------------------------------------------------
# §21 L/M: interrupted multi-event batch, partial completion and safe resume
# ---------------------------------------------------------------------------------------------------------------
def test_interrupted_batch_reports_partial_completion_and_resumes_without_duplicates(ws, monkeypatch):
    real = gr.submit_identity_event
    calls = {"n": 0}

    def crash_after_first_append(*args, **kwargs):
        result = real(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("process killed after the first authoritative append")
        return result

    monkeypatch.setattr(gr, "submit_identity_event", crash_after_first_append)
    key = ws.key("interrupted")
    revision = ws.revision()
    with pytest.raises(RuntimeError):
        gr.commit_group_review(ws.st, ws.m, gr.GroupReviewCommit(
            job_id=ws.j, proposal_run_id=ws.run, proposal_group_id=ws.gid("G001"), reviewer=REVIEWER,
            idempotency_key=key, expected_canonical_revision=revision, expected_proposal_content_sha256=ws.sha))
    monkeypatch.setattr(gr, "submit_identity_event", real)
    batch_id = gr.batch_id_for(ws.m, key)
    _restart(ws)
    view = ws.c.get(f"/api/matches/{ws.m}/identity/review/batches/{batch_id}").json()
    assert view["batch_status"] == "PARTIALLY_COMMITTED" and len(view["committed_event_ids"]) == 1
    assert view["pending_operation_count"] == 1
    assert len(ws.audit_rows()) == 1
    queue = {g["proposal_label"]: g for g in ws.c.get(
        f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/review-queue").json()["groups"]}
    assert queue["G001"]["review_state"] == "PARTIALLY_ACCEPTED"
    # Resume with the exact same request (its own committed event advanced the revision: still identified)
    res = ws.commit("G001", key=key, revision=revision)
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["batch_status"] == "COMMITTED" and len(body["committed_event_ids"]) == 2
    assert body["operations"][0].get("recovered_from_audit") is True
    assert len(ws.audit_rows()) == 2                                                 # no duplicate event
    identities = ws.identities()
    assert len(identities) == 1 and _members(identities[0]) == ["trk_0104", "trk_0218", "trk_0250"]
    assert ws.commit("G001", key=key, revision=revision).json()["batch_status"] == "ALREADY_COMMITTED"


def test_unrelated_change_mid_batch_triggers_revalidation(ws, monkeypatch):
    real = gr.submit_identity_event
    calls = {"n": 0}

    def concurrent_writer(match_id, submission, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:   # another reviewer commits a conflicting decision between our two events
            ws.event("cannot_link_tracklets", 104, 250)
        return real(match_id, submission, **kwargs)

    monkeypatch.setattr(gr, "submit_identity_event", concurrent_writer)
    res = ws.commit("G001")
    body = res.json()
    assert res.status_code == 409 and body["batch_status"] == "STALE_REVIEW_PLAN", res.text
    assert len(body["committed_event_ids"]) == 1 and body["revalidations"][-1]["ok"] is False
    assert not any(i["state"] == "AMBIGUOUS" for i in ws.identities())
    assert sum(1 for r in ws.audit_rows() if r["event_type"] == "link_tracklets") == 1   # never silently revoked


def test_concurrent_overlapping_batches_never_create_an_invalid_identity(ws):
    ws.event("cannot_link_tracklets", 104, 250)
    revision = ws.revision()
    results: List[Any] = []

    def run(selected):
        c = TestClient(_app())
        results.append(c.post(f"/api/matches/{ws.m}/identity/review/batches", json={
            "job_id": ws.j, "proposal_run_id": ws.run, "proposal_group_id": ws.gid("G001"),
            "selected_tracklet_ids": selected, "reviewer": REVIEWER, "idempotency_key": f"conc-{selected[0]}-key",
            "expected_canonical_revision": revision, "expected_proposal_content_sha256": ws.sha}))

    threads = [threading.Thread(target=run, args=(sel,)) for sel in (["trk_0104", "trk_0218"],
                                                                     ["trk_0218", "trk_0250"])]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    statuses = sorted(r.json()["batch_status"] for r in results)
    assert statuses == ["COMMITTED", "STALE_REVIEW_PLAN"], [r.text for r in results]
    assert not any(i["state"] == "AMBIGUOUS" for i in ws.identities())
    assert len(ws.identities()) == 1 and len(_members(ws.identities()[0])) == 2


# ---------------------------------------------------------------------------------------------------------------
# §21 N/O: stale proposals and revisions; disconnected subsets are never bridged
# ---------------------------------------------------------------------------------------------------------------
def test_stale_revision_and_stale_proposal_are_rejected(ws):
    assisted = ws.svc.generate(ws.j, mode="ASSISTED", config=OPEN)["proposal_run_id"]   # needs a HEALTHY run
    old = ws.revision()
    ws.event("cannot_link_tracklets", 219, 300)                       # unrelated change after the plan was loaded
    res = ws.commit("G001", revision=old)
    assert res.status_code == 409 and res.json()["batch_status"] == "STALE_REVIEW_PLAN"
    assert res.json()["code"] == "STALE_CANONICAL_REVISION"
    wrong = ws.commit("G001", expected_proposal_content_sha256="0" * 64)
    assert wrong.status_code == 409 and wrong.json()["code"] == "STALE_PROPOSAL"
    # An ASSISTED run goes STALE when authoritative constraints change; it cannot be accepted until regenerated.
    ws.event("cannot_link_tracklets", 219, 320)
    assert ws.svc.freshness(assisted)["status"] == "STALE"
    label = ws.svc.load_run(assisted)["content"]["groups"][0]["proposal_group_id"]
    plan = ws.plan(job_id=ws.j, proposal_run_id=assisted, proposal_group_id=label)
    assert plan["plan_status"] == "STALE_PROPOSAL" and not plan["committable"]
    res = ws.c.post(f"/api/matches/{ws.m}/identity/review/batches", json={
        "job_id": ws.j, "proposal_run_id": assisted, "proposal_group_id": label, "reviewer": REVIEWER,
        "idempotency_key": ws.key("stale"), "expected_canonical_revision": ws.revision(),
        "expected_proposal_content_sha256": ws.svc.load_run(assisted)["manifest"]["content_sha256"]})
    assert res.status_code == 409 and res.json()["code"] == "STALE_PROPOSAL"
    assert not any(r["event_type"] == "link_tracklets" for r in ws.audit_rows())


def test_disconnected_subset_is_reported_and_never_bridged(ws):
    plan = ws.plan("G001", excluded_tracklet_ids=["trk_0218"])
    assert plan["plan_status"] == "DISCONNECTED_SELECTION" and plan["components"] == [["trk_0104"], ["trk_0250"]]
    assert plan["operations"] == []                                   # no invented trk_0104 <-> trk_0250 link
    res = ws.commit("G001", excluded_tracklet_ids=["trk_0218"])
    assert res.status_code == 409 and res.json()["code"] == "PLAN_DISCONNECTED_SELECTION"
    assert ws.audit_rows() == []
    # An explicit human link may connect them
    plan = ws.plan("G001", excluded_tracklet_ids=["trk_0218"], additional_links=[["trk_0104", "trk_0250"]])
    assert plan["plan_status"] == "READY" and [o["relationship_source"] for o in plan["operations"]] == ["HUMAN_ADDED"]
    res = ws.commit("G001", excluded_tracklet_ids=["trk_0218"], additional_links=[["trk_0104", "trk_0250"]])
    assert res.status_code == 201 and _members(ws.identities()[0]) == ["trk_0104", "trk_0250"]


def test_selected_relationship_acceptance_accepts_only_the_chosen_edges(ws):
    first, second = (r["relationship_id"] for r in ws.groups["G001"]["supporting_relationships"])
    # All members but only one relationship: trk_0250 is not connected by the chosen edges -> reported, not bridged
    plan = ws.plan("G001", selected_relationship_ids=[first])
    assert plan["plan_status"] == "DISCONNECTED_SELECTION" and ["trk_0250"] in plan["components"]
    # The operator accepts just that relationship for its two endpoints
    plan = ws.plan("G001", selected_tracklet_ids=["trk_0104", "trk_0218"], selected_relationship_ids=[first])
    assert plan["plan_status"] == "READY" and [o["relationship_id"] for o in plan["operations"]] == [first]
    assert any(r["relationship_id"] == second for r in plan["relationships"]["not_selected"])
    res = ws.commit("G001", selected_tracklet_ids=["trk_0104", "trk_0218"], selected_relationship_ids=[first])
    assert res.status_code == 201
    event = next(r for r in ws.audit_rows() if r["event_type"] == "link_tracklets")
    assert event["candidate_id"] == ws.groups["G001"]["supporting_relationships"][0]["candidate_id"]
    assert first in event["notes"] and ws.run in event["notes"]
    bad = ws.plan("G001", expect=422, selected_tracklet_ids=["trk_0104"], selected_relationship_ids=[second])
    assert bad["detail"]["code"] == "RELATIONSHIP_ENDPOINT_NOT_SELECTED"


def test_manual_extension_of_an_existing_identity_keeps_id_and_number(ws):
    first = ws.commit(additional_links=[["trk_0104", "trk_0218"]])
    assert first.status_code == 201, first.text
    identity = ws.identities()[0]
    plan = ws.plan(canonical_identity_id=identity["canonical_identity_id"], additional_links=[["trk_0218", "trk_0250"]])
    assert plan["plan_status"] == "READY" and plan["resulting_identity"]["allocation"] == "EXTENDS_EXISTING"
    assert plan["operations"][0]["effect"] == "EXTENDS_IDENTITY"
    res = ws.commit(canonical_identity_id=identity["canonical_identity_id"],
                    additional_links=[["trk_0218", "trk_0250"]])
    assert res.status_code == 201
    after = ws.identities()
    assert [(i["canonical_identity_id"], i["display_player_number"]) for i in after] == [
        (identity["canonical_identity_id"], identity["display_player_number"])]
    assert _members(after[0]) == ["trk_0104", "trk_0218", "trk_0250"]
    # Nothing to commit when every relationship is already satisfied
    noop = ws.commit("G001")
    assert noop.status_code == 200 and noop.json()["batch_status"] == "NOTHING_TO_COMMIT"


# ---------------------------------------------------------------------------------------------------------------
# Timelines and observation metrics
# ---------------------------------------------------------------------------------------------------------------
def test_canonical_and_proposal_timelines_and_genuine_metrics(ws):
    proposal = ws.c.get(f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/groups/G001/timeline").json()
    assert proposal["timeline_kind"] == "MACHINE_PROPOSAL" and proposal["authoritative"] is False
    assert [m["tracklet_id"] for m in proposal["members"]] == ["trk_0104", "trk_0218", "trk_0250"]
    assert [g["gap_kind"] for g in proposal["gaps"]] == ["NOT_OBSERVED", "NOT_OBSERVED"]
    assert proposal["supporting_relationships"][0]["score_semantics"].startswith("UNCALIBRATED")
    assert proposal["review_state"]["review_state"] == "UNREVIEWED" and proposal["acceptance"]["allowed"] is True
    assert proposal["members"][0]["representative_evidence"]["evidence_status"] == "READY"
    assert proposal["media_clock"]["status"] and isinstance(proposal["media_clock"]["verified"], bool)   # Phase 9A
    assert ws.commit("G001").status_code == 201
    cid = ws.identities()[0]["canonical_identity_id"]
    tl = ws.c.get(f"/api/matches/{ws.m}/canonical-identities/{cid}/timeline").json()
    assert tl["timeline_kind"] == "CANONICAL_IDENTITY" and tl["identity"]["state"] == "PROVISIONAL"
    apps = tl["appearances"]
    assert [a["tracklet_id"] for a in apps] == ["trk_0104", "trk_0218", "trk_0250"]
    b = apps[1]
    # full extent includes the synthetic rows; genuine observations do not
    assert b["full_extent"]["synthetic_row_count"] == 11 and b["genuine_observation_count"] == 2
    assert b["first_genuine_seconds"] == 24.0 and b["last_genuine_seconds"] == 30.0
    assert tl["gaps"][0]["genuine_gap_seconds"] == 18.0 and tl["gaps"][0]["gap_kind"] == "NOT_OBSERVED"
    metrics = tl["metrics"]
    assert metrics["genuine_observation_count"] == 6 and metrics["tracklet_appearance_count"] == 3
    assert metrics["reappearance_count"] == 2 and metrics["longest_unobserved_gap_seconds"] == 18.0
    assert metrics["genuine_visible_seconds"] == pytest.approx(6 / 30.0, abs=1e-5)   # 6 single-frame intervals
    assert set(metrics["unsupported_metrics"]) >= {"distance_travelled_m", "speed_kmh", "playing_time"}
    assert tl["first_genuine_observation"]["first_genuine_seconds"] == 0.0
    assert tl["last_genuine_observation"]["tracklet_id"] == "trk_0250"
    assert {e["event_type"] for e in tl["supporting_events"]} == {"link_tracklets"}
    obs = ws.c.get(f"/api/matches/{ws.m}/canonical-identities/{cid}/observations").json()
    assert obs["total"] == 6 and obs["coordinate_space"] == "IMAGE_PIXELS"
    with_syn = ws.c.get(f"/api/matches/{ws.m}/canonical-identities/{cid}/observations",
                        params={"include_synthetic": True, "limit": 2, "offset": 1}).json()
    assert with_syn["total"] == 17 and len(with_syn["observations"]) == 2
    metrics_list = ws.c.get(f"/api/matches/{ws.m}/identity/player-metrics").json()
    assert metrics_list["total"] == 1 and metrics_list["identities"][0]["metrics"]["genuine_observation_count"] == 6
    evidence = ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/218/evidence").json()
    assert evidence["canonical"]["canonical_identity_id"] == cid and evidence["evidence"]["samples"]
    assert evidence["playback"]["source_video_url"].endswith("/source-video")
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/999/evidence").status_code == 404


def test_timeline_helpers_coalesce_genuine_frames_without_double_counting():
    from src.identity.identity_timelines import coalesce, interval_rows
    from src.identity.media_clock import MediaClock

    clock = MediaClock.nominal(10.0)
    assert coalesce(np.asarray([1, 2, 3, 7, 8, 20])) == [(1, 3), (7, 8), (20, 20)]
    rows = interval_rows(coalesce(np.asarray([1, 2, 3, 7, 8])), clock)
    assert [r["duration_seconds"] for r in rows] == [0.3, 0.2]
    assert coalesce(np.asarray([], dtype=np.int64)) == []


# ---------------------------------------------------------------------------------------------------------------
# Dashboard counts, read-only GETs, D18
# ---------------------------------------------------------------------------------------------------------------
def test_dashboard_separates_machine_and_canonical_coverage_and_gets_are_read_only(ws):
    snapshot = ws.files()
    gets = [f"/api/matches/{ws.m}/overview", f"/api/matches/{ws.m}/videos",
            f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/review-queue",
            f"/api/matches/{ws.m}/identity/grouping-proposals/runs/{ws.run}/groups/G001/timeline",
            f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/104/evidence",
            f"/api/matches/{ws.m}/jobs/{ws.j}/tracklets/104/observations",
            f"/api/matches/{ws.m}/identity/review/dispositions", f"/api/matches/{ws.m}/identity/review/batches",
            f"/api/matches/{ws.m}/identity/player-metrics", f"/api/matches/{ws.m}/roster",
            f"/api/matches/{ws.m}/teams", f"/api/matches/{ws.m}/players"]
    for url in gets:
        assert ws.c.get(url).status_code == 200, url
    assert ws.files() == snapshot
    ov = ws.c.get(f"/api/matches/{ws.m}/overview", params={"proposal_run_id": ws.run}).json()
    assert ov["tracklets"]["total"] == 6 and ov["tracklets"]["evidence_eligible"] == 6
    assert ov["machine_proposals"]["proposal_group_count"] == 2 and ov["machine_proposals"]["authoritative"] is False
    assert ov["machine_proposals"]["machine_associated_tracklets"] == 5
    assert ov["machine_proposals"]["machine_unresolved_tracklets"] == 1
    assert ov["canonical"]["human_authorised_identity_count"] == 0 and ov["tracklets"]["canonically_unresolved"] == 6
    assert ov["review"]["pending_group_reviews"] == 2 and ov["evaluation"]["real_match_reid_accuracy"] == "NOT_MEASURED"
    assert ov["projection_consistency"]["status"] == "CONSISTENT"
    assert ws.commit("G001").status_code == 201
    ov = ws.c.get(f"/api/matches/{ws.m}/overview", params={"proposal_run_id": ws.run}).json()
    assert ov["canonical"]["human_authorised_identity_count"] == 1 and ov["tracklets"]["canonically_associated"] == 3
    assert ov["machine_proposals"]["proposal_group_count"] == 2                      # machine counts unchanged
    assert ov["review"]["pending_group_reviews"] == 1
    assert ov["review"]["batches"]["by_status"] == {"COMMITTED": 1}
    # isolation: another match's ids / unknown jobs are refused
    assert ws.c.get(f"/api/matches/{ws.m}/overview", params={"job_id": "job_other"}).status_code == 404
    assert ws.c.get(f"/api/matches/match_missing/overview").status_code == 404
    assert ws.c.post(f"/api/matches/{ws.m}/identity/review/plan",
                     json={"job_id": "job_other", "proposal_run_id": ws.run,
                           "proposal_group_id": ws.gid("G001")}).status_code == 404


def test_d18_roster_reads_are_side_effect_free_and_initialisation_is_explicit(ws):
    from src.identity.roster_manager import RosterManager

    roster_dir = ws.st.root / "matches" / ws.m / "roster"
    knowledge = ws.st.root / "matches" / ws.m / "knowledge"
    assert not roster_dir.exists()
    snapshot = ws.files()
    roster = ws.c.get(f"/api/matches/{ws.m}/roster").json()
    assert roster["initialized"] is False and roster["read_only"] is True
    assert {t["side"] for t in roster["teams"]} == {"team_a", "team_b"} and roster["players"] == []
    assert set(roster) >= {"match_id", "teams", "players", "jersey_conflicts", "updated_at"}   # shape kept
    assert [t["team_id"] for t in ws.c.get(f"/api/matches/{ws.m}/teams").json()] == [t["team_id"] for t in roster["teams"]]
    assert ws.c.get(f"/api/matches/{ws.m}/players").json() == []
    assert ws.files() == snapshot and not roster_dir.exists()
    # Empty-roster matches stay fully usable for identity work
    assert ws.commit("G001").status_code == 201 and ws.identities()[0]["roster_player_id"] is None
    # Negative control: the pre-D18 read (get_roster) writes roster files and knowledge
    probe = ws.files()
    RosterManager(ws.st).get_roster(ws.m)
    assert ws.files() != probe and roster_dir.exists()
    # Explicit initialisation is idempotent and team IDs match the in-memory defaults
    init = ws.c.post(f"/api/matches/{ws.m}/roster/initialize").json()
    assert init["initialized"] is True and [t["team_id"] for t in init["teams"]] == [t["team_id"] for t in roster["teams"]]
    assert sorted(p.stem for p in (roster_dir / "teams").glob("*.json")) == sorted(t["team_id"] for t in roster["teams"])
    assert ws.c.get(f"/api/matches/{ws.m}/roster").json()["initialized"] is True
    del knowledge


# ---------------------------------------------------------------------------------------------------------------
# Video access: ranges, scoping, path protection, freshness after review, D21
# ---------------------------------------------------------------------------------------------------------------
def _tiny_render(ws, monkeypatch):
    def tiny(out_dir, video, target, scale, overlay):
        frames = ws.st.get_video_metadata(ws.m).frame_count
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
        for i in range(frames):
            writer.write(np.full((48, 64, 3), i % 255, np.uint8))
        writer.release()

    monkeypatch.setattr(vo, "_render_frames", tiny)


def test_video_range_requests_scoping_and_path_protection(ws, monkeypatch):
    _tiny_render(ws, monkeypatch)
    raw = vo.render_video(ws.st, ws.m, ws.j, vo.RenderRequest(mode="RAW", include_audio=False))["render_id"]
    url = f"/api/matches/{ws.m}/jobs/{ws.j}/videos/{raw}/download"
    full = ws.c.get(url)
    size = int(full.headers["content-length"])
    assert full.status_code == 200 and full.headers["content-type"] == "video/mp4" and size == len(full.content)
    assert full.headers.get("accept-ranges") == "bytes"
    head = ws.c.head(url)
    assert head.status_code == 200 and int(head.headers["content-length"]) == size and head.content == b""
    part = ws.c.get(url, headers={"Range": "bytes=100-199"})
    assert part.status_code == 206 and part.headers["content-range"] == f"bytes 100-199/{size}"
    assert part.content == full.content[100:200]
    tail = ws.c.get(url, headers={"Range": "bytes=-50"})
    assert tail.status_code == 206 and tail.content == full.content[-50:]
    assert ws.c.get(url, headers={"Range": f"bytes={size + 10}-"}).status_code == 416
    # missing / invalid render ids, job and match mismatch, traversal
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/videos/rv_00000000000000000000/download").status_code == 404
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/videos/not_a_render/download").status_code in (400, 422)
    assert ws.c.get(f"/api/matches/{ws.m}/jobs/job_other/videos/{raw}/download").status_code == 404
    assert ws.c.get(f"/api/matches/match_other/jobs/{ws.j}/videos/{raw}/download").status_code == 404
    for bad in ("..%2F..%2Fmatch.json", "rv_..%5C..%5Cx", "%2e%2e"):
        assert ws.c.get(f"/api/matches/{ws.m}/jobs/{ws.j}/videos/{bad}/download").status_code in (400, 403, 404, 422)
    assert ws.c.get("/api/media/../../etc/passwd").status_code in (400, 403, 404)
    # source video: registered file only, with ranges
    src = ws.c.get(f"/api/matches/{ws.m}/source-video", headers={"Range": "bytes=0-3"})
    assert src.status_code == 206 and src.content == b"FAKE"
    assert ws.c.get(f"/api/matches/match_other/source-video").status_code == 404


def test_review_updates_video_freshness_without_auto_render_and_keeps_d21(ws, monkeypatch):
    from src.identity import generation_jobs as gj
    from src.identity.player_memory import PlayerIdentityMemory

    _tiny_render(ws, monkeypatch)
    videos = ws.c.get(f"/api/matches/{ws.m}/videos").json()["jobs"][0]
    assert videos["modes"]["CANONICAL"]["status"] == "NOT_RENDERED"                 # P: nothing current yet
    memory = PlayerIdentityMemory(ws.m, store=ws.st).get_memory_summary()
    revision = ws.revision()
    proposed = vo.render_video(ws.st, ws.m, ws.j, vo.RenderRequest(mode="PROPOSED", proposal_run_id=ws.run,
                                                                    include_audio=False))["render_id"]
    canonical = vo.render_video(ws.st, ws.m, ws.j, vo.RenderRequest(mode="CANONICAL", include_audio=False))["render_id"]
    # D21: rendering changed neither the identity memory nor the canonical revision
    after = PlayerIdentityMemory(ws.m, store=ws.st).get_memory_summary()
    assert ws.revision() == revision
    assert (after["memory_health"], after["memory_revision"]) == (memory["memory_health"], memory["memory_revision"])
    jobs_before = sorted(p.name for p in gj.jobs_root(ws.st, ws.m).iterdir()) if gj.jobs_root(ws.st, ws.m).is_dir() else []
    res = ws.commit("G001")
    assert res.status_code == 201
    affected = {v["render_id"]: v["freshness"]["status"] for v in res.json()["affected"]["video_outputs"]}
    assert affected == {proposed: "CURRENT", canonical: "STALE"}                      # unassisted proposal stays current
    assert res.json()["affected"]["render_hint"]["body"] == {"mode": "CANONICAL"}
    jobs_after = sorted(p.name for p in gj.jobs_root(ws.st, ws.m).iterdir()) if gj.jobs_root(ws.st, ws.m).is_dir() else []
    assert jobs_after == jobs_before                                                  # no render started automatically
    videos = ws.c.get(f"/api/matches/{ws.m}/videos").json()["jobs"][0]
    assert videos["modes"]["CANONICAL"]["status"] == "STALE_ONLY"
    old = next(v for v in videos["videos"] if v["render_id"] == canonical)
    assert old["output_role"] == "HISTORICAL"
    assert ws.c.get(old["download_url"]).status_code == 200                          # historical stays downloadable
    fresh = vo.render_video(ws.st, ws.m, ws.j, vo.RenderRequest(mode="CANONICAL", include_audio=False))["render_id"]
    assert fresh != canonical
    after_render = ws.revision()
    videos = ws.c.get(f"/api/matches/{ws.m}/videos").json()["jobs"][0]
    assert videos["modes"]["CANONICAL"]["current_render_ids"] == [fresh]
    assert ws.revision() == after_render                                              # D21 after the review too


def test_validate_endpoint_is_a_dry_run_and_legacy_routes_still_work(ws):
    before = ws.files()
    ok = ws.c.post(f"/api/matches/{ws.m}/identity/events/validate", json={
        "event_type": "link_tracklets", "job_id": ws.j, "idempotency_key": ws.key("v"), "reviewer": REVIEWER,
        "subject": {"source_track_id": 104}, "object": {"source_track_id": 218}})
    assert ok.status_code == 200 and ok.json()["valid"] is True and ok.json()["authoritative"] is False
    assert ws.files() == before
    ws.event("cannot_link_tracklets", 104, 218)
    refused = ws.c.post(f"/api/matches/{ws.m}/identity/events/validate", json={
        "event_type": "link_tracklets", "job_id": ws.j, "idempotency_key": ws.key("v"), "reviewer": REVIEWER,
        "subject": {"source_track_id": 104}, "object": {"source_track_id": 218}})
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "IDENTITY_CONFLICT"
    assert len(ws.audit_rows()) == 1
    # legacy single-event route and canonical reads are unchanged
    created = ws.event("link_tracklets", 300, 320)
    assert created["commit_status"] == "COMMITTED"
    assert ws.c.get(f"/api/matches/{ws.m}/canonical-identities").json()["summary"]["identities"] == 1
    assert ws.c.post(f"/api/matches/{ws.m}/identity/review/batches", json={"job_id": ws.j}).status_code == 422


def test_d18_default_team_edit_works_before_explicit_initialisation(ws):
    """Phase 9A: the roster page edits the in-memory default teams returned by the read-only GET; the authorised
    write must persist them first instead of failing with 404."""
    roster = ws.c.get(f"/api/matches/{ws.m}/roster").json()
    assert roster["initialized"] is False
    team = roster["teams"][0]
    res = ws.c.put(f"/api/matches/{ws.m}/teams/{team['team_id']}", json={"kit_info": "red shirts"})
    assert res.status_code == 200, res.text
    after = ws.c.get(f"/api/matches/{ws.m}/roster").json()
    assert after["initialized"] is True
    assert next(t for t in after["teams"] if t["team_id"] == team["team_id"])["kit_info"] == "red shirts"

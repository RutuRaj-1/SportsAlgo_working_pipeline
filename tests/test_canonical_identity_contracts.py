"""
Phase 1 contract tests (T-1.1 – T-1.3 and stable canonical ID allocation T-1.2a – T-1.2f).

- T-1.1: legacy schema-1.0.0 review audit rows parse into IdentityEvent without loss; the reader is
  read-only, forward compatible and tolerant of an interrupted trailing append.
- T-1.2: canonical identity IDs and display numbers are event-allocated and stable when membership
  changes, deterministic on replay, and follow defined merge / split / retire survivor rules.
- T-1.3: CanonicalIdentity and TrackletIdentityResolution state invariants.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.identity import (
    CanonicalIdentity,
    CanonicalIdentityLedger,
    CanonicalIdentityState,
    IdentityEvent,
    IdentityEventType,
    TrackletIdentityResolution,
    TrackletRef,
    allocate_canonical_identity_id,
    parse_identity_event,
    read_identity_events,
    submit_identity_decision,
)
from test_canonical_player_mapping import _setup_prompt08_workspace

MATCH = "match_contract01"
JOB = "job_contract01"


def _ref(track_id: int, job_id: str = JOB) -> TrackletRef:
    return TrackletRef(job_id=job_id, tracklet_id=f"trk_{track_id:04d}", source_track_id=track_id)


# Exact shape written by human_review.submit_identity_decision at 07cb9ed (schema 1.0.0).
LEGACY_ROW = {
    "schema_version": "1.0.0",
    "review_id": "rev_0a1b2c3d",
    "match_id": MATCH,
    "job_id": JOB,
    "tracklet_id": "trk_0218",
    "track_id": 218,
    "action": "manual_assign",
    "lifecycle_state": "MANUALLY_ASSIGNED",
    "previous_decision_id": None,
    "previous_lifecycle_state": None,
    "previous_player_id": None,
    "previous_player_name": None,
    "assigned_player_id": "player_aarav_1",
    "assigned_player_name": "Aarav Nair",
    "assigned_team_id": "team_a_canonical_fc",
    "candidate_id": "rc_abc_trk_0218_player_aarav_1",
    "rejected_player_id": None,
    "reviewer": "Coach",
    "notes": "18s reappearance",
    "timestamp": "2026-12-09T10:00:00+00:00",
    "evidence_snapshot": {"tracklet_id": "trk_0218", "temporal_overlap_conflicts": [],
                          "candidate_snapshot": {"reconciliation_run_id": "recon_123"}},
    "rejected_candidate_ids": [],
    "rejected_player_ids": [],
    "temporal_conflict_warning": False,
    "idempotency_key": "idem-1",
    "idempotency_request": [JOB, 218, "manual_assign", "player_aarav_1", None, "Coach", None, False],
}


# ---------------------------------------------------------------------------
# T-1.1 legacy reader
# ---------------------------------------------------------------------------
def test_t11_legacy_row_maps_without_loss():
    ev = parse_identity_event(LEGACY_ROW)
    assert ev.schema_version == "2.0.0"
    assert ev.source_schema_version == "1.0.0"
    assert ev.event_id == "rev_0a1b2c3d"
    assert ev.event_type == IdentityEventType.MANUAL_ASSIGN
    assert (ev.match_id, ev.job_id) == (MATCH, JOB)
    assert ev.subject == TrackletRef(job_id=JOB, tracklet_id="trk_0218", source_track_id=218)
    assert ev.roster_player_id == "player_aarav_1"
    assert ev.lifecycle_state == "MANUALLY_ASSIGNED"
    assert ev.candidate_id == LEGACY_ROW["candidate_id"]
    assert ev.reconciliation_run_id == "recon_123"
    assert (ev.reviewer, ev.notes, ev.timestamp) == ("Coach", "18s reappearance", LEGACY_ROW["timestamp"])
    assert ev.idempotency_key == "idem-1"
    assert ev.evidence_snapshot["tracklet_id"] == "trk_0218"


def test_t11_legacy_unresolved_alias_and_reject_fields():
    ev = parse_identity_event({**LEGACY_ROW, "action": "unresolved", "assigned_player_id": None})
    assert ev.event_type == IdentityEventType.MARK_UNKNOWN
    rej = parse_identity_event({**LEGACY_ROW, "action": "reject", "assigned_player_id": None,
                                "rejected_player_id": "player_x", "rejected_player_ids": ["player_x"],
                                "rejected_candidate_ids": ["rc_1"]})
    assert rej.event_type == IdentityEventType.REJECT
    assert rej.rejected_roster_player_id == "player_x"
    assert rej.evidence_snapshot["legacy_rejected_player_ids"] == ["player_x"]
    assert rej.evidence_snapshot["legacy_rejected_candidate_ids"] == ["rc_1"]


def test_t11_real_audit_log_round_trip_is_read_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0}, {"frame_id": 60, "timestamp_seconds": 2.0}]},
        {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0}, {"frame_id": 780, "timestamp_seconds": 26.0}]},
        {"track_id": 301, "samples": [{"frame_id": 1500, "timestamp_seconds": 50.0}, {"frame_id": 1560, "timestamp_seconds": 52.0}]},
    ])
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    p1, p2 = ws["p1"]["player_id"], ws["p2"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=104, action="manual_assign", player_id=p1, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=104, action="reassign", player_id=p2, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=218, action="reject", player_id=p1, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=301, action="unresolved", store=st)
    submit_identity_decision(mid, job_id=jid, track_id=218, action="defer", store=st)

    audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    before = hashlib.sha256(audit.read_bytes()).hexdigest()
    log = read_identity_events(st, mid)
    assert hashlib.sha256(audit.read_bytes()).hexdigest() == before == log.digest

    raw = [json.loads(line) for line in audit.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert log.skipped == [] and log.total_lines == len(raw) == len(log.events) == 5
    assert [e.event_type.value for e in log.events] == ["manual_assign", "reassign", "reject", "mark_unknown", "defer"]
    for row, ev in zip(raw, log.events):  # append order and identity preserved
        assert ev.event_id == row["review_id"]
        assert ev.subject.source_track_id == row["track_id"]
        assert ev.roster_player_id == row["assigned_player_id"]
        assert ev.previous_event_id == row["previous_decision_id"]
    assert log.events[1].previous_roster_player_id == p1


def test_t11_reader_skips_future_and_incomplete_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0}, {"frame_id": 60, "timestamp_seconds": 2.0}]},
    ])
    st, mid = ws["store"], ws["match_id"]
    audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    audit.parent.mkdir(parents=True, exist_ok=True)
    good = {**LEGACY_ROW, "match_id": mid}
    future = {**LEGACY_ROW, "match_id": mid, "schema_version": "3.0.0", "review_id": "rev_future"}
    unknown_type = {**LEGACY_ROW, "match_id": mid, "action": "teleport", "review_id": "rev_unknown"}
    audit.write_bytes(
        (json.dumps(good) + "\n" + json.dumps(future) + "\n" + json.dumps(unknown_type) + "\n").encode()
        + b'{"schema_version": "1.0.0", "review_id": "rev_trunc'
    )
    log = read_identity_events(st, mid)
    assert [e.event_id for e in log.events] == ["rev_0a1b2c3d"]
    assert [s["reason"] for s in log.skipped] == [
        "UNREADABLE_OR_UNSUPPORTED_EVENT", "UNREADABLE_OR_UNSUPPORTED_EVENT", "INCOMPLETE_TRAILING_LINE",
    ]


def test_t11_schema2_event_validation():
    base = dict(event_id="evt_1", match_id=MATCH, job_id=JOB, subject=_ref(104), timestamp="2026-12-15T00:00:00Z")
    link = IdentityEvent(event_type="link_tracklets", object_tracklet=_ref(218), **base)
    assert parse_identity_event(link.model_dump(mode="json")) == link
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="link_tracklets", **base)  # missing object
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="link_tracklets", object_tracklet=_ref(104), **base)  # self link
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="confirm", **base)  # roster binding without player
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="revoke", **base)  # revoke without target
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="split_identity", canonical_identity_id="cid_x", **base)  # no departing members
    with pytest.raises(ValidationError):
        IdentityEvent(event_type="defer", **{**base, "subject": _ref(104, job_id="job_other")})


# ---------------------------------------------------------------------------
# T-1.2 stable canonical identity allocation
# ---------------------------------------------------------------------------
def test_t12a_id_is_event_allocated_not_member_derived():
    cid = allocate_canonical_identity_id(MATCH, "evt_found")
    assert cid.startswith("cid_") and cid == allocate_canonical_identity_id(MATCH, "evt_found")
    assert cid != allocate_canonical_identity_id(MATCH, "evt_other")
    assert cid != allocate_canonical_identity_id("match_other", "evt_found")

    common = dict(match_id=MATCH, allocated_by_event_id="evt_found", display_player_number=7,
                  state=CanonicalIdentityState.PROVISIONAL, projection_revision="rev_1")
    one = CanonicalIdentity(canonical_identity_id=cid, members=[_ref(104)], **common)
    grown = CanonicalIdentity(canonical_identity_id=cid, members=[_ref(104), _ref(218), _ref(512, "job_b")],
                              supporting_event_ids=["evt_found", "evt_link"], **{**common, "projection_revision": "rev_2"})
    bound = grown.model_copy(update={"state": CanonicalIdentityState.VERIFIED, "roster_player_id": "player_1"})
    assert one.canonical_identity_id == grown.canonical_identity_id == CanonicalIdentity.model_validate(bound.model_dump()).canonical_identity_id
    assert one.display_player_number == grown.display_player_number == bound.display_player_number == 7
    with pytest.raises(ValidationError):  # an ID not allocated from the founding event is rejected
        CanonicalIdentity(canonical_identity_id="cid_" + "0" * 24, members=[_ref(104)], **common)


def test_t12b_display_numbers_follow_log_order_and_are_never_reused():
    ledger = CanonicalIdentityLedger(MATCH)
    a, b, c = ledger.allocate("evt_1"), ledger.allocate("evt_2"), ledger.allocate("evt_3")
    assert [a.display_player_number, b.display_player_number, c.display_player_number] == [1, 2, 3]
    assert ledger.allocate("evt_2") is b  # re-applying the founding event is idempotent
    ledger.merge(b.canonical_identity_id, c.canonical_identity_id, "evt_merge")
    ledger.retire(a.canonical_identity_id, "evt_revoke")
    d = ledger.allocate("evt_4")
    assert d.display_player_number == 4  # 1 (retired) and 3 (merged) are not reused


def test_t12c_replay_after_restart_is_identical():
    ops = [("allocate", "e1"), ("allocate", "e2"), ("allocate", "e3"), ("merge", ("e3", "e1"), "e4"),
           ("split", "e2", "e5"), ("allocate", "e6")]

    def replay():
        ledger = CanonicalIdentityLedger(MATCH)
        cid = {}
        for op in ops:
            if op[0] == "allocate":
                cid[op[1]] = ledger.allocate(op[1]).canonical_identity_id
            elif op[0] == "merge":
                ledger.merge(cid[op[1][0]], cid[op[1][1]], op[2])
            elif op[0] == "split":
                cid[op[2]] = ledger.split(cid[op[1]], op[2]).canonical_identity_id
        return [(a.canonical_identity_id, a.display_player_number, a.allocated_by_event_id,
                 a.superseded_by_canonical_identity_id, a.retired_by_event_id) for a in ledger.allocations()]

    assert replay() == replay()


def test_t12d_merge_survivor_is_earliest_allocated_and_history_is_kept():
    ledger = CanonicalIdentityLedger(MATCH)
    first, second = ledger.allocate("evt_1"), ledger.allocate("evt_2")
    # Order of arguments must not decide the survivor.
    survivor = ledger.merge(second.canonical_identity_id, first.canonical_identity_id, "evt_merge")
    assert survivor.canonical_identity_id == first.canonical_identity_id
    assert survivor.display_player_number == 1
    absorbed = ledger.get(second.canonical_identity_id)
    assert absorbed.superseded_by_canonical_identity_id == first.canonical_identity_id
    assert absorbed.superseded_by_event_id == "evt_merge"
    assert ledger.resolve(second.canonical_identity_id) == first.canonical_identity_id
    assert {"op": "merged_into", "event_id": "evt_merge", "canonical_identity_id": first.canonical_identity_id} in absorbed.history
    assert ledger.merge(second.canonical_identity_id, first.canonical_identity_id, "evt_merge") is survivor  # idempotent
    with pytest.raises(ValueError):
        ledger.merge(first.canonical_identity_id, second.canonical_identity_id, "evt_merge_again")

    # Absorbed record is still a valid contract for history
    rec = CanonicalIdentity(
        canonical_identity_id=absorbed.canonical_identity_id, match_id=MATCH, allocated_by_event_id="evt_2",
        display_player_number=2, state=CanonicalIdentityState.PROVISIONAL, members=[],
        superseded_by_canonical_identity_id=first.canonical_identity_id, superseded_by_event_id="evt_merge",
        projection_revision="rev_x",
    )
    assert rec.members == []


def test_t12e_split_keeps_source_identity_and_allocates_departing_part():
    ledger = CanonicalIdentityLedger(MATCH)
    src = ledger.allocate("evt_1")
    ledger.allocate("evt_2")
    new = ledger.split(src.canonical_identity_id, "evt_split")
    assert ledger.get(src.canonical_identity_id).active
    assert src.display_player_number == 1
    assert new.canonical_identity_id == allocate_canonical_identity_id(MATCH, "evt_split")
    assert new.display_player_number == 3
    assert ledger.split(src.canonical_identity_id, "evt_split") is new  # idempotent replay


def test_t12f_retired_identity_cannot_be_reused_or_merged():
    ledger = CanonicalIdentityLedger(MATCH)
    a, b = ledger.allocate("evt_1"), ledger.allocate("evt_2")
    ledger.retire(a.canonical_identity_id, "evt_revoke")
    assert not ledger.get(a.canonical_identity_id).active
    with pytest.raises(ValueError):
        ledger.merge(a.canonical_identity_id, b.canonical_identity_id, "evt_m")
    with pytest.raises(ValueError):
        ledger.split(a.canonical_identity_id, "evt_s")
    with pytest.raises(KeyError):
        ledger.get("cid_missing")


# ---------------------------------------------------------------------------
# T-1.3 state invariants
# ---------------------------------------------------------------------------
def _identity(**overrides):
    data = dict(canonical_identity_id=allocate_canonical_identity_id(MATCH, "evt_1"), match_id=MATCH,
                allocated_by_event_id="evt_1", display_player_number=1, state=CanonicalIdentityState.PROVISIONAL,
                members=[_ref(104)], projection_revision="rev")
    data.update(overrides)
    return CanonicalIdentity(**data)


def test_t13_canonical_identity_state_invariants():
    assert _identity().roster_player_id is None
    assert _identity(state="VERIFIED", roster_player_id="player_1").roster_player_id == "player_1"
    assert _identity(state="AMBIGUOUS", conflicts=[{"reason": "CANNOT_LINK"}]).state == CanonicalIdentityState.AMBIGUOUS
    assert _identity(state="AMBIGUOUS", roster_player_id="player_1", conflicts=[{"reason": "OVERLAP"}])
    bad = [
        dict(state="VERIFIED"),                              # verified without roster
        dict(roster_player_id="player_1"),                   # provisional with roster
        dict(state="AMBIGUOUS"),                             # ambiguous without explanation
        dict(state="UNKNOWN"),                               # persistent identities are never UNKNOWN
        dict(members=[]),                                    # active identity without members
        dict(members=[_ref(104), _ref(104)]),                # duplicate members
        dict(superseded_by_canonical_identity_id="cid_x"),   # supersession without event
        dict(display_player_number=0),
    ]
    for override in bad:
        with pytest.raises(ValidationError):
            _identity(**override)


def test_t13_tracklet_resolution_invariants():
    unknown = TrackletIdentityResolution(match_id=MATCH, tracklet=_ref(104), state="UNKNOWN")
    assert unknown.canonical_identity_id is None
    cid = allocate_canonical_identity_id(MATCH, "evt_1")
    prov = TrackletIdentityResolution(match_id=MATCH, tracklet=_ref(104), state="PROVISIONAL",
                                      canonical_identity_id=cid, display_player_number=1)
    assert prov.display_player_number == 1
    for kwargs in (
        dict(state="UNKNOWN", canonical_identity_id=cid),
        dict(state="UNKNOWN", roster_player_id="player_1"),
        dict(state="PROVISIONAL"),
        dict(state="VERIFIED", canonical_identity_id=cid),
        dict(state="PROVISIONAL", canonical_identity_id=cid, roster_player_id="player_1"),
    ):
        with pytest.raises(ValidationError):
            TrackletIdentityResolution(match_id=MATCH, tracklet=_ref(104), **kwargs)

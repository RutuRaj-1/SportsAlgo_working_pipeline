"""Phase 5: persistent canonical identity store (T-5.1 to T-5.9 and stable-ID regressions).

All events are controlled fixture events in temporary storage; nothing here touches operational matches.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict

import pytest

from src.identity.canonical_store import (
    ACTIVE_FILE,
    CanonicalIdentityStore,
    CanonicalLookup,
    project_canonical_identities,
    recover_identity_projections,
)
from src.identity.contracts import allocate_canonical_identity_id
from src.identity.human_review import rebuild_decisions_from_audit, submit_identity_decision
from src.identity.identity_events import read_identity_events
from src.identity.player_memory import _decision_projection
from src.storage import LocalStorageService, StorageConflictError, reset_local_store_cache
from tests.canonical_fixtures import CanonicalFixture, frames

A, B, C, D = 1, 2, 3, 4


@pytest.fixture
def fx(tmp_path, monkeypatch):
    return CanonicalFixture(tmp_path, monkeypatch)


def _abc_job(fx: CanonicalFixture) -> str:
    # A genuine end 120 s, B 138-145 s, C from 165 s (30 fps); D genuinely co-present with A (110-115 s).
    return fx.add_job({A: frames(100, 120), B: frames(138, 145), C: frames(165, 180), D: frames(110, 115)},
                      synthetic={B: frames(120.5, 137.9)})


def _rebuild(fx: CanonicalFixture) -> Dict:
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    store.rebuild()
    loaded = store.load()
    assert loaded["status"] == "READY"
    return loaded["content"]


def _ids(content: Dict):
    return [(r["canonical_identity_id"], r["display_player_number"], r["state"],
             sorted(m["tracklet_id"] for m in r["members"])) for r in content["identities"]]


def _identity_of(content: Dict, job: str, track: int):
    row = CanonicalLookup({"content": content}).identity_of(job, f"trk_{track:04d}")
    return row


# --------------------------------------------------------------------------------------------- T-5.1 / A / E
def test_t51_link_chain_forms_one_stable_identity(fx):
    job = _abc_job(fx)
    assert _rebuild(fx)["identities"] == []
    ab = fx.link(job, A, B)
    first = _rebuild(fx)
    assert _ids(first) == [(allocate_canonical_identity_id(fx.match_id, ab), 1, "PROVISIONAL", ["trk_0001", "trk_0002"])]
    fx.link(job, B, C)
    grown = _rebuild(fx)
    assert _ids(grown) == [(allocate_canonical_identity_id(fx.match_id, ab), 1, "PROVISIONAL",
                            ["trk_0001", "trk_0002", "trk_0003"])]
    record = grown["identities"][0]
    assert record["roster_player_id"] is None and record["trusted"] is True
    assert record["projection_revision"] != first["identities"][0]["projection_revision"]
    rows = {r["tracklet_id"]: r for r in grown["tracklets"][job]}
    assert rows["trk_0004"]["state"] == "UNKNOWN" and rows["trk_0004"]["canonical_identity_id"] is None
    # Synthetic rows of B (120.5-137.9 s) are not genuine evidence: genuine extent stays 138-145 s.
    b = next(m for m in record["member_details"] if m["tracklet_id"] == "trk_0002")
    assert b["first_genuine_seconds"] == pytest.approx(138.0) and b["last_genuine_seconds"] == pytest.approx(145.0)
    assert [g["genuine_gap_seconds"] for g in record["segment_gaps"]] == [pytest.approx(18.0), pytest.approx(20.0)]


# --------------------------------------------------------------------------------------------- T-5.2 / B
def test_t52_transitive_cannot_link_is_ambiguous_with_event_ids(fx):
    job = _abc_job(fx)
    ab, bc = fx.link(job, A, B), fx.link(job, B, C)
    cl = fx.cannot_link(job, A, C)
    content = _rebuild(fx)
    record = content["identities"][0]
    assert record["state"] == "AMBIGUOUS" and record["trusted"] is False and record["roster_player_id"] is None
    conflict = next(c for c in record["conflicts"] if c["type"] == "CANNOT_LINK_VIOLATION")
    assert conflict["conflicting_event_ids"] == [cl]
    assert conflict["supporting_event_ids"] == [ab, bc]
    # Same immutable identity; recovery after revoking the constraint.
    fx.revoke(job, A, cl)
    recovered = _rebuild(fx)
    assert _ids(recovered)[0][:3] == (record["canonical_identity_id"], 1, "PROVISIONAL")


def test_direct_link_and_cannot_link_on_same_pair_is_ambiguous_not_last_write_wins(fx):
    job = _abc_job(fx)
    fx.cannot_link(job, A, B)
    fx.link(job, A, B)
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "AMBIGUOUS"


# --------------------------------------------------------------------------------------------- T-5.3 / C
def test_t53_transitive_genuine_copresence_conflict_and_acknowledgement_does_not_clear(fx):
    job = _abc_job(fx)
    ab = fx.link(job, A, B)
    bd = fx.link(job, B, D, acknowledge_conflict=True)  # A and D are both genuinely visible at 110-115 s
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "AMBIGUOUS"
    conflict = next(c for c in record["conflicts"] if c["type"] == "GENUINE_CO_PRESENCE")
    assert {t["tracklet_id"] for t in conflict["tracklets"]} == {"trk_0001", "trk_0004"}
    assert conflict["co_present_frame_count"] == len(frames(110, 115))
    assert conflict["supporting_event_ids"] == [ab, bd] and conflict["acknowledged"] is True


def test_synthetic_only_overlap_is_a_warning_and_missing_flag_is_conservative(fx, tmp_path, monkeypatch):
    # E's synthetic rows overlap A's genuine frames: full-extent overlap only -> warning, identity stays trusted.
    job = fx.add_job({1: frames(100, 120), 5: frames(125, 130)}, synthetic={5: frames(118, 124)})
    fx.link(job, 1, 5)
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "PROVISIONAL"
    assert [w["type"] for w in record["warnings"]] == ["FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY"]

    other = CanonicalFixture(tmp_path / "noflag", monkeypatch)
    job2 = other.add_job({1: frames(100, 120), 5: frames(118, 130)}, with_flag=False)
    other.link(job2, 1, 5)
    record2 = _rebuild(other)["identities"][0]
    assert record2["state"] == "AMBIGUOUS"
    assert record2["conflicts"][0]["type"] == "FULL_EXTENT_OVERLAP_GENUINE_UNVERIFIED"


# --------------------------------------------------------------------------------------------- T-5.4 / D
def test_t54_revoke_link_separates_and_survivor_keeps_id(fx):
    job = _abc_job(fx)
    ab = fx.link(job, A, B)
    bc = fx.link(job, B, C)
    fx.revoke(job, C, bc)
    content = _rebuild(fx)
    assert _ids(content) == [(allocate_canonical_identity_id(fx.match_id, ab), 1, "PROVISIONAL", ["trk_0001", "trk_0002"])]
    assert content["revoked_event_ids"] == [bc]
    # Revoking the founding edge retires the identity; its number is never reused.
    fx.revoke(job, A, ab)
    content = _rebuild(fx)
    assert content["identities"] == []
    assert content["allocations"][0]["status"] == "RETIRED"
    fx.link(job, B, C)
    assert _ids(_rebuild(fx))[0][1] == 2


def test_split_keeps_source_and_obsolete_link_cannot_rejoin(fx):
    job = _abc_job(fx)
    ab, bc = fx.link(job, A, B), fx.link(job, B, C)
    fx.link(job, A, C)  # second path between A and C
    source = allocate_canonical_identity_id(fx.match_id, ab)
    split = fx.event("split_identity", job, C, canonical_identity_id=source,
                     departing_members=[fx.ref(job, C)])
    content = _rebuild(fx)
    assert _ids(content) == [(source, 1, "PROVISIONAL", ["trk_0001", "trk_0002"])]
    assert len(content["split_suppressed_edges"][split]) == 2  # B~C and A~C suppressed, not deleted
    # Revoking the split restores the suppressed edges; the departing part rejoins the source identity.
    fx.revoke(job, C, split)
    assert _ids(_rebuild(fx)) == [(source, 1, "PROVISIONAL", ["trk_0001", "trk_0002", "trk_0003"])]


def test_split_of_a_qualifying_part_allocates_from_the_split_event(fx):
    job = fx.add_job({t: frames(10 * t, 10 * t + 5) for t in range(1, 5)})
    ab = fx.link(job, 1, 2)
    fx.link(job, 2, 3)
    fx.link(job, 3, 4)
    source = allocate_canonical_identity_id(fx.match_id, ab)
    split = fx.event("split_identity", job, 3, canonical_identity_id=source,
                     departing_members=[fx.ref(job, 3), fx.ref(job, 4)])
    content = _rebuild(fx)
    assert _ids(content) == [(source, 1, "PROVISIONAL", ["trk_0001", "trk_0002"]),
                             (allocate_canonical_identity_id(fx.match_id, split), 2, "PROVISIONAL",
                              ["trk_0003", "trk_0004"])]


def test_split_blocked_when_roster_binding_keeps_parts_connected(fx):
    pid = fx.add_player("Keeper", "1")
    job = _abc_job(fx)
    r1 = fx.legacy(job, A, "confirm", pid)
    fx.link(job, A, B)
    fx.legacy(job, B, "confirm", pid)
    source = allocate_canonical_identity_id(fx.match_id, r1)
    fx.event("split_identity", job, B, canonical_identity_id=source, departing_members=[fx.ref(job, B)])
    content = _rebuild(fx)
    assert [i["reason"] for i in content["issues"]] == ["SPLIT_BLOCKED_STILL_CONNECTED"]
    assert _ids(content) == [(source, 1, "VERIFIED", ["trk_0001", "trk_0002"])]


# --------------------------------------------------------------------------------------------- F / roster
def test_roster_binding_and_revocation_keep_identity_and_number(fx):
    pid = fx.add_player("Arjun Verma", "10")
    job = _abc_job(fx)
    ab = fx.link(job, A, B)
    cid = allocate_canonical_identity_id(fx.match_id, ab)
    assign = fx.event("assign_identity_to_roster", job, A, canonical_identity_id=cid, roster_player_id=pid)
    verified = _rebuild(fx)["identities"][0]
    assert (verified["canonical_identity_id"], verified["display_player_number"], verified["state"],
            verified["roster_player_id"]) == (cid, 1, "VERIFIED", pid)
    fx.revoke(job, A, assign)
    revoked = _rebuild(fx)["identities"][0]
    assert (revoked["canonical_identity_id"], revoked["display_player_number"], revoked["state"],
            revoked["roster_player_id"]) == (cid, 1, "PROVISIONAL", None)


def test_two_roster_players_in_one_component_and_rejection_violation_are_ambiguous(fx):
    p1, p2 = fx.add_player("One", "1"), fx.add_player("Two", "2")
    job = _abc_job(fx)
    fx.legacy(job, A, "confirm", p1)
    fx.legacy(job, B, "confirm", p2)
    fx.link(job, A, B)
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "AMBIGUOUS" and record["bound_roster_player_ids"] == sorted([p1, p2])
    assert record["conflicts"][0]["type"] == "ROSTER_BINDING_CONFLICT"

    fx2 = CanonicalFixture(fx.store.root.parent / "rej", _MonkeyEnv())
    p = fx2.add_player("Three", "3")
    job2 = _abc_job(fx2)
    rej = fx2.legacy(job2, C, "reject", p)
    fx2.legacy(job2, A, "confirm", p)
    fx2.link(job2, A, C)
    record2 = _rebuild(fx2)["identities"][0]
    assert record2["state"] == "AMBIGUOUS"
    assert record2["conflicts"][0]["type"] == "ROSTER_REJECTION_VIOLATION"
    assert record2["conflicts"][0]["conflicting_event_ids"] == [rej]


class _MonkeyEnv:
    def setenv(self, key, value):
        import os
        os.environ[key] = value


# --------------------------------------------------------------------------------------------- G / H
def test_merge_survivor_is_earliest_and_aliases_are_kept(fx):
    job = fx.add_job({t: frames(10 * t, 10 * t + 5) for t in range(1, 5)})
    first = fx.link(job, 1, 2)
    second = fx.link(job, 3, 4)
    content = _rebuild(fx)
    assert [i[1] for i in _ids(content)] == [1, 2]
    joiner = fx.link(job, 2, 3)
    merged = _rebuild(fx)
    survivor, absorbed = (allocate_canonical_identity_id(fx.match_id, e) for e in (first, second))
    assert _ids(merged) == [(survivor, 1, "PROVISIONAL", ["trk_0001", "trk_0002", "trk_0003", "trk_0004"])]
    assert merged["identities"][0]["aliases"] == [{"canonical_identity_id": absorbed, "display_player_number": 2,
                                                  "superseded_by_event_id": joiner}]
    assert {a["canonical_identity_id"]: a["status"] for a in merged["allocations"]} == {survivor: "ACTIVE",
                                                                                         absorbed: "SUPERSEDED"}
    # Display numbers are never reused after a merge.
    fx.link(job, 1, 2, event_id="unused_dup") if False else None
    job2_events = fx.add_job({9: frames(1, 2), 10: frames(3, 4)})
    fx.link(job2_events, 9, 10)
    assert [i[1] for i in _ids(_rebuild(fx))] == [1, 3]


def test_merge_identities_event_is_projected(fx):
    job = fx.add_job({t: frames(10 * t, 10 * t + 5) for t in range(1, 5)})
    first, second = fx.link(job, 1, 2), fx.link(job, 3, 4)
    a, b = (allocate_canonical_identity_id(fx.match_id, e) for e in (first, second))
    merge = fx.event("merge_identities", job, 1, (job, 4), canonical_identity_id=a, other_canonical_identity_id=b)
    content = _rebuild(fx)
    assert _ids(content)[0][:2] == (a, 1) and len(content["identities"]) == 1
    revoke = fx.revoke(job, 1, merge)
    # The revoke separates the parts; the departing part is allocated by the revoke (new number, 2 is not reused).
    assert [i[:2] for i in _ids(_rebuild(fx))] == [(a, 1), (allocate_canonical_identity_id(fx.match_id, revoke), 3)]


# --------------------------------------------------------------------------------------------- T / 30 s
def test_authorised_link_beyond_rolling_window_is_allowed(fx):
    job = fx.add_job({1: frames(10, 20), 2: frames(80, 90)})  # 60 s genuine gap
    fx.link(job, 1, 2)
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "PROVISIONAL"
    assert record["segment_gaps"][0]["genuine_gap_seconds"] == pytest.approx(60.0)


# --------------------------------------------------------------------------------------------- P / scope
def test_job_scope_isolation_and_cross_job_alignment(fx):
    pid = fx.add_player("Cross", "7")
    job_a = fx.add_job({15: frames(10, 20), 16: frames(30, 40)})
    job_b = fx.add_job({15: frames(10, 20)}, source_video_sha256="e" * 64)
    content = _rebuild(fx)
    assert {(j, r["tracklet_id"]) for j, rows in content["tracklets"].items() for r in rows} == {
        (job_a, "trk_0015"), (job_a, "trk_0016"), (job_b, "trk_0015")}
    fx.event("link_tracklets", job_a, 15, (job_b, 15))
    assert [i["reason"] for i in _rebuild(fx)["issues"]] == ["UNSUPPORTED_CROSS_JOB_PAIR"]
    # Same-match roster-backed cross-job grouping; different source videos -> alignment exposed, not invented.
    fx.legacy(job_a, 15, "confirm", pid)
    fx.legacy(job_b, 15, "confirm", pid)
    record = _rebuild(fx)["identities"][0]
    assert sorted((m["job_id"], m["tracklet_id"]) for m in record["members"]) == sorted([(job_a, "trk_0015"),
                                                                                              (job_b, "trk_0015")])
    assert record["state"] == "VERIFIED" and record["temporal_validation_status"] == "PARTIAL"
    assert record["warnings"][0]["type"] == "CROSS_JOB_ALIGNMENT_UNVERIFIED"


def test_cross_job_same_source_video_is_checked_for_copresence(fx):
    pid = fx.add_player("Same", "8")
    job_a = fx.add_job({1: frames(10, 20)})
    job_b = fx.add_job({1: frames(15, 25)})
    fx.legacy(job_a, 1, "confirm", pid)
    fx.legacy(job_b, 1, "confirm", pid)
    record = _rebuild(fx)["identities"][0]
    assert record["state"] == "AMBIGUOUS" and record["conflicts"][0]["type"] == "GENUINE_CO_PRESENCE"


# --------------------------------------------------------------------------------------------- Q / malformed
def test_malformed_unsupported_and_missing_reference_events_are_reported(fx):
    job = _abc_job(fx)
    ab = fx.link(job, A, B)
    fx.append({"schema_version": "2.0.0", "event_id": ab, "event_type": "link_tracklets", "match_id": fx.match_id,
               "job_id": job, "subject": fx.ref(job, C), "object_tracklet": fx.ref(job, D), "timestamp": "t"})
    fx.event("link_tracklets", job, A, (job, 99))                       # tracklet not in Stage 9
    fx.event("link_tracklets", job, A, (job, C), match_id="match_other")  # wrong match
    fx.event("assign_identity_to_roster", job, A, canonical_identity_id="cid_" + "0" * 24, roster_player_id="p")
    fx.legacy(job, C, "confirm", "player_not_on_roster")
    fx.revoke(job, A, "missing_event")
    fx.append({"schema_version": "9.0.0", "event_id": "future", "event_type": "link_tracklets"})
    with open(fx.audit, "ab") as fh:
        fh.write(b'{"schema_version": "2.0.0", "event_id": "torn"')  # incomplete trailing line
    content = _rebuild(fx)
    assert [i["reason"] for i in content["issues"]] == [
        "DUPLICATE_EVENT_ID", "UNRESOLVED_TRACKLET_REFERENCE", "MATCH_SCOPE_MISMATCH", "UNKNOWN_CANONICAL_IDENTITY",
        "ROSTER_PLAYER_NOT_ACTIVE", "REVOKE_TARGET_NOT_FOUND"]
    assert [s["reason"] for s in content["unreadable_events"]] == ["UNREADABLE_OR_UNSUPPORTED_EVENT",
                                                                   "INCOMPLETE_TRAILING_LINE"]
    assert content["history_status"] == "INCOMPLETE_UNREADABLE_EVENTS"
    assert _ids(content) == [(allocate_canonical_identity_id(fx.match_id, ab), 1, "PROVISIONAL", ["trk_0001", "trk_0002"])]


def test_revoke_rules(fx):
    pid = fx.add_player("R", "4")
    job = _abc_job(fx)
    review = fx.legacy(job, A, "confirm", pid)
    ab = fx.link(job, A, B)
    fx.revoke(job, A, review)
    fx.revoke(job, C, ab)
    fx.revoke(job, B, ab)
    fx.revoke(job, B, ab)
    content = _rebuild(fx)
    assert [i["reason"] for i in content["issues"]] == ["REVOKE_TARGET_LEGACY_REVIEW_USE_REVIEW_ACTION",
                                                        "REVOKE_SUBJECT_MISMATCH", "REVOKE_DUPLICATE"]
    assert _ids(content)[0][3] == ["trk_0001"]


# --------------------------------------------------------------------------------------------- T-5.5 / I
def test_t55_delete_projections_and_rebuild_identical(fx):
    pid = fx.add_player("P", "9")
    job = _abc_job(fx)
    fx.link(job, A, B)
    fx.legacy(job, C, "confirm", pid)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    first = store.rebuild()
    revision = first["revision"]
    content_path = store.root / revision / "identities.json"
    original = content_path.read_bytes()
    assert store.rebuild()["outcome"] == "UNCHANGED"
    shutil.rmtree(store.root)
    second = store.rebuild()
    assert second["revision"] == revision and content_path.read_bytes() == original
    # A fresh process view (new LocalStorageService) reads the same identities.
    reset_local_store_cache()
    again = CanonicalIdentityStore(fx.match_id, store=LocalStorageService(fx.store.root)).load()
    assert again["status"] == "READY" and again["revision"] == revision


def test_rebuild_is_deterministic_across_independent_projections(fx):
    job = _abc_job(fx)
    fx.link(job, A, B)
    fx.link(job, B, C)
    fx.cannot_link(job, A, D)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    deps = store.dependencies()
    one, two = store.compute(deps), store.compute(deps)
    assert json.dumps(one, sort_keys=True) == json.dumps(two, sort_keys=True)


# --------------------------------------------------------------------------------------------- K / corrupt
def test_corrupt_pointer_manifest_and_content_never_read_ready(fx):
    job = _abc_job(fx)
    fx.link(job, A, B)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    revision = store.rebuild()["revision"]
    pointer = store.root / ACTIVE_FILE
    good_pointer = pointer.read_bytes()
    for target, payload in ((pointer, b"{not json"), (store.root / revision / "manifest.json", b"{}"),
                            (store.root / revision / "identities.json", b'{"tampered": true}')):
        saved = target.read_bytes()
        target.write_bytes(payload)
        assert store.load()["status"] == "CORRUPT"
        assert store.current()["source"] == "EPHEMERAL"  # read path recomputes in memory, writes nothing
        target.write_bytes(saved)
    assert store.load()["status"] == "READY" and pointer.read_bytes() == good_pointer
    # A failed/partial publication leaves history intact; recovery republishes a valid pointer.
    pointer.unlink()
    outcome = recover_identity_projections(fx.store, match_ids=[fx.match_id])[0]
    assert outcome["canonical_before"] == "NOT_BUILT" or outcome["canonical"]["outcome"] in ("PUBLISHED",)
    assert store.load()["status"] == "READY" and store.list_revisions() == [revision]


def test_stale_projection_is_reported_and_not_ready(fx):
    job = _abc_job(fx)
    fx.link(job, A, B)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    old = store.rebuild()["revision"]
    fx.link(job, B, C)
    assert store.load()["status"] == "STALE"
    current = store.current()
    assert current["source"] == "EPHEMERAL" and current["persisted_status"] == "STALE"
    assert len(current["content"]["identities"][0]["members"]) == 3
    new = store.rebuild()["revision"]
    assert new != old and store.list_revisions() == sorted([old, new])  # history kept


# --------------------------------------------------------------------------------------------- L / concurrency
def test_source_event_appended_during_build_is_not_published_stale(fx, monkeypatch):
    job = _abc_job(fx)
    fx.link(job, A, B)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    original = store.compute
    calls = {"n": 0}

    def racing(deps=None):
        calls["n"] += 1
        result = original(deps)
        if calls["n"] == 1:
            fx.link(job, B, C)  # another writer appends while the first projection is being computed
        return result

    monkeypatch.setattr(store, "compute", racing)
    published = store.rebuild()
    assert published["attempts"] == 2
    assert len(store.load()["content"]["identities"][0]["members"]) == 3

    def always_racing(deps=None):
        result = original(deps)
        fx.link(job, C, D, event_id=f"race_{calls['n']}_{len(fx.audit.read_bytes())}")
        return result

    monkeypatch.setattr(store, "compute", always_racing)
    fx.cannot_link(job, A, D)  # the published revision is now stale, so a rebuild must compute
    published_before = store.load(check_current=False)["revision"]
    with pytest.raises(StorageConflictError):
        store.rebuild(max_attempts=2)
    assert store.load(check_current=False)["revision"] == published_before  # nothing stale was published


# --------------------------------------------------------------------------------------------- M / Stage 1-9
def test_t57_stage_outputs_unchanged_after_rebuilds(fx):
    job = _abc_job(fx)
    out = fx.store.get_job_output_dir(fx.match_id, job)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    fx.link(job, A, B)
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    for _ in range(3):
        store.rebuild()
        shutil.rmtree(store.root)
    store.rebuild()
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()}
    assert before == after


# --------------------------------------------------------------------------------------------- O / T-5.9
def test_t59_legacy_only_log_matches_decisions_view(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=True)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=pid, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=102, action="defer", store=st)
    submit_identity_decision(mid, job_id=jid, track_id=102, action="manual_assign", player_id=pid, store=st)
    rows = [json.loads(line) for line in (st.root / "matches" / mid / "reviews" / "audit_history.jsonl").read_text(
        encoding="utf-8").splitlines()]
    confirmed, _, _ = _decision_projection(rows)
    legacy_view = {(j, t): r["assigned_player_id"] for (j, t), r in confirmed.items()}
    content = CanonicalIdentityStore(mid, store=st).current()["content"]
    store_view = {(m["job_id"], m["tracklet_id"]): r["roster_player_id"]
                  for r in content["identities"] if r["state"] == "VERIFIED" for m in r["members"]}
    assert store_view == legacy_view == {(jid, "trk_0101"): pid, (jid, "trk_0102"): pid}
    assert len(content["identities"]) == 1
    first_review = rows[0]["review_id"]
    assert content["identities"][0]["canonical_identity_id"] == allocate_canonical_identity_id(mid, first_review)


# --------------------------------------------------------------------------------------------- D5 / J
def test_d5_decisions_rebuild_is_byte_identical_and_repairs_crash_after_audit_append(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=True)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=pid, store=st)
    submit_identity_decision(mid, job_id=jid, track_id=102, action="reject", player_id=pid, store=st)
    rev_dir = st.get_job_output_dir(mid, jid) / "identity" / "review_results"
    dec_path, audit = rev_dir / "decisions.json", st.root / "matches" / mid / "reviews" / "audit_history.jsonl"
    written = dec_path.read_bytes()
    assert rebuild_decisions_from_audit(mid, store=st)["status"] == "CONSISTENT"

    dec_path.unlink()  # derived projection lost
    report = rebuild_decisions_from_audit(mid, repair=True, store=st)
    assert report["jobs"][jid]["status"] == "MISSING" and report["status"] == "REPAIRED"
    assert dec_path.read_bytes() == written  # byte-identical to the production writer's output

    # Crash after the authoritative append: the audit has a row that neither decisions.json nor the job mirror has.
    audit_before = audit.read_bytes()
    row = json.loads(audit_before.splitlines()[0])
    row.update(review_id="crash_row", action="mark_unknown", lifecycle_state="UNKNOWN", assigned_player_id=None,
               timestamp="2026-12-15T12:00:00Z", tracklet_id="trk_0101", track_id=101)
    with open(audit, "ab") as fh:
        fh.write(json.dumps(row).encode() + b"\n")
    detected = rebuild_decisions_from_audit(mid, store=st)
    assert detected["jobs"][jid]["status"] == "DIVERGENT" and detected["jobs"][jid]["mirror_status"] == "LAGGING"
    authoritative = audit.read_bytes()
    outcome = recover_identity_projections(st, match_ids=[mid])[0]  # startup repair
    assert outcome["decisions"]["status"] == "REPAIRED"
    assert json.loads(dec_path.read_bytes())["by_tracklet"]["trk_0101"]["review_id"] == "crash_row"
    assert rebuild_decisions_from_audit(mid, store=st)["status"] == "CONSISTENT"
    assert audit.read_bytes() == authoritative  # the authoritative log is never modified


def test_d5_corrupt_history_and_orphan_projection_are_reported_not_repaired(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=True)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    pid = ws["player"]["player"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=101, action="manual_assign", player_id=pid, store=st)
    audit = st.root / "matches" / mid / "reviews" / "audit_history.jsonl"
    good = audit.read_bytes()
    audit.write_bytes(b"{broken\n" + good)
    dec_path = st.get_job_output_dir(mid, jid) / "identity" / "review_results" / "decisions.json"
    before = dec_path.read_bytes()
    report = rebuild_decisions_from_audit(mid, repair=True, store=st)
    assert report["status"] == "CORRUPT_AUTHORITATIVE_HISTORY" and dec_path.read_bytes() == before
    audit.write_bytes(b"")
    orphan = rebuild_decisions_from_audit(mid, repair=True, store=st)
    assert orphan["jobs"][jid]["status"] == "ORPHAN_PROJECTION_WITHOUT_HISTORY" and dec_path.read_bytes() == before


def test_startup_recovery_does_not_migrate_matches_without_projections(fx):
    job = _abc_job(fx)
    fx.link(job, A, B)
    before = sorted(p.relative_to(fx.store.root).as_posix() for p in fx.store.root.rglob("*"))
    outcome = recover_identity_projections(fx.store, match_ids=[fx.match_id])[0]
    after = sorted(p.relative_to(fx.store.root).as_posix() for p in fx.store.root.rglob("*"))
    assert outcome["canonical_before"] == "NOT_BUILT" and before == after


# --------------------------------------------------------------------------------------------- performance
def test_projection_of_500_tracklets_with_shared_observation_index(fx):
    tracks = {t: frames(t * 2.0, t * 2.0 + 1.5) for t in range(1, 501)}
    job = fx.add_job(tracks)
    for t in range(1, 500, 2):  # 250 anonymous pairs
        fx.link(job, t, t + 1)
    content = _rebuild(fx)
    assert content["summary"]["source_tracklets"] == 500 and content["summary"]["identities"] == 250
    assert [r["display_player_number"] for r in content["identities"]] == list(range(1, 251))


# --------------------------------------------------------------------------------------------- unit: pure projection
def test_pure_projection_without_observations_reports_unavailable_validation(fx):
    job = _abc_job(fx)
    fx.link(job, A, B)
    log = read_identity_events(fx.store, fx.match_id)
    universe = {(job, f"trk_{t:04d}"): t for t in (A, B, C, D)}
    content = project_canonical_identities(fx.match_id, log.events, universe=universe, active_players={})
    record = content["identities"][0]
    assert record["state"] == "PROVISIONAL" and record["temporal_validation_status"] == "UNAVAILABLE"

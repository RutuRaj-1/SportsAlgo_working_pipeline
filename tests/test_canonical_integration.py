"""Phase 5 read-side integration: overlay map (T-5.8), renderer contract, candidate canonical references (5.4),
side-effect-free reads and the mandatory A-B-C acceptance scenario (fixture events in temporary storage only)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict

import cv2
import pytest
from fastapi.testclient import TestClient

from src.exp_det_track.render_overlay import (
    _AMBIGUOUS_COLOR,
    _canonical_color,
    identity_box_color,
    identity_label_lines,
    render as render_overlay,
)
from src.identity import resolve_overlay_identity_map
from src.identity.canonical_store import CanonicalIdentityStore, canonical_lookup
from src.identity.contracts import allocate_canonical_identity_id
from src.identity.human_review import submit_identity_decision
from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService
from src.storage import LocalStorageService, reset_local_store_cache
from tests.canonical_fixtures import CanonicalFixture, frames


def _files(root: Path) -> Dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


# --------------------------------------------------------------------------------------------- N / T-5.8
def test_t58_overlay_map_four_states_and_renderer_contract(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch)
    pid = fx.add_player("Arjun Verma", "10")
    job = fx.add_job({1: frames(0, 5), 2: frames(10, 15), 3: frames(20, 25), 4: frames(30, 35), 5: frames(40, 45),
                      6: frames(50, 55), 7: frames(60, 65)})
    ab = fx.link(job, 1, 2)                         # PROVISIONAL
    fx.legacy(job, 3, "manual_assign", pid)         # VERIFIED (direct review) ...
    fx.link(job, 3, 4)                              # ... and by identity membership
    fx.link(job, 5, 6)
    fx.cannot_link(job, 6, 5)                       # AMBIGUOUS
    overlay = resolve_overlay_identity_map(fx.match_id, job, store=fx.store)
    tracks = overlay["tracks"]
    assert {k: v["status"] for k, v in tracks.items()} == {"1": "PROVISIONAL", "2": "PROVISIONAL", "3": "VERIFIED",
                                                         "4": "VERIFIED", "5": "AMBIGUOUS", "6": "AMBIGUOUS",
                                                         "7": "UNKNOWN"}
    cid = allocate_canonical_identity_id(fx.match_id, ab)
    assert tracks["1"]["canonical_identity_id"] == tracks["2"]["canonical_identity_id"] == cid
    assert tracks["1"]["display_label"] == tracks["2"]["display_label"] == "P1 (unverified)"
    assert tracks["2"]["is_reappearance"] is True and tracks["1"]["track_id"] == 1  # original IDs preserved
    for key in ("1", "2", "5", "6"):  # PROVISIONAL / AMBIGUOUS never carry a roster name
        assert "Arjun" not in json.dumps(tracks[key]) and "canonical_player_id" not in tracks[key]
    assert tracks["3"]["canonical_player_id"] == tracks["4"]["canonical_player_id"] == pid
    assert tracks["3"]["display_player_number"] == tracks["4"]["display_player_number"] == 2
    assert tracks["4"]["review_action"] == "identity_membership"
    assert tracks["5"]["conflict_types"] == ["CANNOT_LINK_VIOLATION"]
    assert tracks["7"]["display_label"] == "#7 unresolved"
    assert (overlay["verified_tracklets_count"], overlay["verified_players_count"], overlay["provisional_tracklets_count"],
            overlay["ambiguous_tracklets_count"], overlay["canonical_identities_count"]) == (2, 1, 2, 2, 3)

    # Renderer contract: one colour per identity, explicit conflict colour, labels keep the Stage 9 track ID.
    assert identity_box_color(tracks["1"], True, 1) == identity_box_color(tracks["2"], True, 2) == _canonical_color(cid)
    assert identity_box_color(tracks["5"], True, 5) == identity_box_color(tracks["6"], True, 6) == _AMBIGUOUS_COLOR
    assert identity_label_lines(tracks["1"], 1, 0.9, "original") == ("P1 | UNVERIFIED", "TRACKLET ID: #1 | PROVISIONAL")
    assert identity_label_lines(tracks["4"], 4, 0.9, "original")[0] == "Arjun Verma #10 | P2"
    assert identity_label_lines(tracks["5"], 5, 0.9, "original") == ("P3? | CONFLICT",
                                                                     "TRACKLET ID: #5 | AMBIGUOUS - NEEDS REVIEW")
    assert identity_label_lines(tracks["7"], 7, 0.9, "original")[0] == "UNKNOWN / UNASSIGNED"


def test_focused_render_with_provisional_identity(tmp_path, monkeypatch):
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=False)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id, fx._counter = st, mid, 0
    fx.audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    fx.link(jid, 101, 102)
    overlay = resolve_overlay_identity_map(mid, jid, store=st)
    assert overlay["tracks"]["101"]["display_player_number"] == overlay["tracks"]["102"]["display_player_number"] == 1
    out_dir = st.get_job_output_dir(mid, jid)
    stage9_before = (out_dir / "stage_9_final.parquet").read_bytes()
    out = tmp_path / "overlay.mp4"
    render_overlay(exp_id=str(out_dir), video_path=str(st.get_match_video_abs_path(mid)), out_path=str(out),
                   identity_overlay=overlay)
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) >= 8
    cap.release()
    assert (out_dir / "stage_9_final.parquet").read_bytes() == stage9_before  # Stage 9 IDs never rewritten


# --------------------------------------------------------------------------------------------- R / 5.4
def test_candidate_canonical_references_never_confirm(tmp_path, monkeypatch):
    from tests.test_canonical_player_mapping import _setup_prompt08_workspace

    ws = _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=[
        {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}},
                                      {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
        {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}},
                                      {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
        {"track_id": 250, "samples": [{"frame_id": 1200, "timestamp_seconds": 40.0, "weights": {4: 0.97}},
                                      {"frame_id": 1260, "timestamp_seconds": 42.0, "weights": {4: 0.97}}]},
    ])
    st, mid, jid, p1 = ws["store"], ws["match_id"], ws["job_id"], ws["p1"]["player_id"]
    svc = ShadowReconciliationService(mid, store=st)
    run = svc.generate_tracklet_candidates(jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE",
                                                                            force_rebuild=True))
    run_id = run["manifest"]["reconciliation_run_id"]
    run_dir = st.safe_resolve(Path("matches") / mid / "identity_reconciliation")
    artifacts_before = _files(run_dir)

    def candidates():
        return svc.get_reconciliation_candidates(jid, run_id=run_id, limit=500)["candidates"]

    baseline = candidates()
    assert all(c["source_canonical_identity_state"] == "UNKNOWN" for c in baseline)
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id, fx._counter = st, mid, 0
    fx.audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    link = fx.link(jid, 104, 218)
    cid = allocate_canonical_identity_id(mid, link)
    audit_lines = len(fx.audit.read_bytes().splitlines())

    linked = candidates()
    # Membership, order, scores and temporal eligibility are untouched by canonical metadata.
    strip = lambda rows: [(c["candidate_id"], c["appearance_similarity"], c.get("eligible"), c.get("temporal_gap_seconds"),
                           c["review_status"]) for c in rows]
    assert strip(linked) == strip(baseline)
    c218 = next(c for c in linked if c["source_tracklet_id"] == "trk_0218" and c.get("target_tracklet_id") == "trk_0104")
    assert (c218["source_canonical_identity_id"], c218["target_canonical_identity_id"]) == (cid, cid)
    assert c218["same_canonical_identity"] is True and c218["target_canonical_identity_state"] == "PROVISIONAL"
    assert c218["target_canonical_roster_player_id"] is None
    assert c218["canonical_resolution"]["eligible_for_canonical_assignment"] is False

    submit_identity_decision(mid, job_id=jid, track_id=104, action="manual_assign", player_id=p1, store=st)
    c250 = next(c for c in candidates() if c["source_tracklet_id"] == "trk_0250"
                and c.get("target_tracklet_id") == "trk_0218")
    assert c250["target_canonical_identity_id"] == cid and c250["target_canonical_identity_state"] == "VERIFIED"
    assert c250["target_canonical_roster_player_id"] == p1          # authorised roster info may be displayed ...
    assert c250["review_status"] != "CONFIRMED"                     # ... the candidate itself stays unconfirmed
    assert c250["canonical_resolution"]["resolution_status"] == "UNVERIFIED_SOURCE_TRACKLET"

    fx.cannot_link(jid, 218, 104)
    c218 = next(c for c in candidates() if c["source_tracklet_id"] == "trk_0218"
                and c.get("target_tracklet_id") == "trk_0104")
    assert c218["target_canonical_identity_state"] == "AMBIGUOUS" and c218["target_canonical_trusted"] is False
    assert "AMBIGUOUS_TARGET_IDENTITY" in c218["canonical_resolution"]["blocked_reasons"]
    # Reads never appended review events, and the immutable run artifacts are byte-identical.
    assert len(fx.audit.read_bytes().splitlines()) == audit_lines + 2  # manual_assign + fixture cannot-link only
    assert _files(run_dir) == artifacts_before


# --------------------------------------------------------------------------------------------- S
def test_identity_reads_are_side_effect_free(tmp_path, monkeypatch):
    from src.server import app
    from tests.test_diagnostic_fixes import _setup_job_store

    ws = _setup_job_store(tmp_path, monkeypatch, with_tracklets_index=True, with_evidence=True, with_roster_player=True)
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    fx = CanonicalFixture.__new__(CanonicalFixture)
    fx.store, fx.match_id, fx._counter = st, mid, 0
    fx.audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    fx.link(jid, 101, 102)
    client = TestClient(app)
    client.get(f"/api/matches/{mid}/identity/summary?job_id={jid}")  # warm-up: pre-existing empty-dir creation
    before = _files(st.root)
    for url in (f"/api/matches/{mid}/identity/summary?job_id={jid}",
                f"/api/matches/{mid}/jobs/{jid}/identity/canonical-players",
                f"/api/matches/{mid}/jobs/{jid}/identity/tracklet-associations"):
        response = client.get(url)
        assert response.status_code == 200, response.text
    summary = client.get(f"/api/matches/{mid}/identity/summary?job_id={jid}").json()
    assert summary["provisional_canonical_identities"] == 1 and summary["canonical_projection_status"] == "READY"
    resolve_overlay_identity_map(mid, jid, store=st)
    canonical_lookup(st, mid)
    assert _files(st.root) == before
    assert not (st.root / "matches" / mid / "identity_canonical").exists()


# --------------------------------------------------------------------------------------------- §18 acceptance
def test_mandatory_abc_acceptance_scenario(tmp_path, monkeypatch):
    fx = CanonicalFixture(tmp_path, monkeypatch, name="Phase 5 acceptance (empty roster)")
    A, B, C = 1, 2, 3
    job = fx.add_job({A: frames(100, 120), B: frames(138, 145), C: frames(165, 180)})
    store = CanonicalIdentityStore(fx.match_id, store=fx.store)
    record = []

    def step(name):
        result = store.rebuild()
        content = store.load()["content"]
        rows = {r["tracklet_id"]: r for r in content["tracklets"][job]}
        record.append({"step": name, "revision": result["revision"], "outcome": result["outcome"],
                       "identities": [(i["canonical_identity_id"], i["display_player_number"], i["state"],
                                       [m["tracklet_id"] for m in i["members"]], i["supporting_event_ids"])
                                      for i in content["identities"]],
                       "states": {t: rows[t]["state"] for t in ("trk_0001", "trk_0002", "trk_0003")}})
        return content

    c1 = step("1_initial")
    assert c1["identities"] == [] and set(record[-1]["states"].values()) == {"UNKNOWN"}
    ab = fx.link(job, A, B)
    cid = allocate_canonical_identity_id(fx.match_id, ab)
    step("2_link_AB")
    assert record[-1]["identities"] == [(cid, 1, "PROVISIONAL", ["trk_0001", "trk_0002"], [ab])]
    bc = fx.link(job, B, C)
    step("3_link_BC")
    assert record[-1]["identities"] == [(cid, 1, "PROVISIONAL", ["trk_0001", "trk_0002", "trk_0003"], [ab, bc])]
    revision_3 = record[-1]["revision"]

    reset_local_store_cache()  # step 4: restart (fresh storage service, nothing in memory)
    restarted = CanonicalIdentityStore(fx.match_id, store=LocalStorageService(fx.store.root)).load()
    assert restarted["status"] == "READY" and restarted["revision"] == revision_3
    assert [(i["canonical_identity_id"], i["display_player_number"]) for i in restarted["content"]["identities"]] == [
        (cid, 1)]

    overlay = resolve_overlay_identity_map(fx.match_id, job, store=fx.store)  # step 5
    assert {overlay["tracks"][str(t)]["display_label"] for t in (A, B, C)} == {"P1 (unverified)"}

    cl = fx.cannot_link(job, A, C)
    step("6_cannot_link_AC")
    assert record[-1]["identities"][0][:3] == (cid, 1, "AMBIGUOUS")
    overlay = resolve_overlay_identity_map(fx.match_id, job, store=fx.store)
    assert {overlay["tracks"][str(t)]["status"] for t in (A, B, C)} == {"AMBIGUOUS"}

    fx.revoke(job, A, cl)
    step("7_revoke_cannot_link")
    assert record[-1]["identities"][0][:3] == (cid, 1, "PROVISIONAL")

    fx.revoke(job, C, bc)
    step("8_revoke_BC")
    assert record[-1]["identities"] == [(cid, 1, "PROVISIONAL", ["trk_0001", "trk_0002"], [ab])]
    assert record[-1]["states"]["trk_0003"] == "UNKNOWN"

    # Step 9: separate controlled roster fixture: bind, then revoke; the identity ID and number never change.
    roster_fx = CanonicalFixture(tmp_path / "roster", monkeypatch, name="Phase 5 acceptance (roster)")
    pid = roster_fx.add_player("Fixture Player", "9")
    job2 = roster_fx.add_job({A: frames(100, 120), B: frames(138, 145)})
    link2 = roster_fx.link(job2, A, B)
    cid2 = allocate_canonical_identity_id(roster_fx.match_id, link2)
    assign = roster_fx.event("assign_identity_to_roster", job2, A, canonical_identity_id=cid2, roster_player_id=pid)
    rs = CanonicalIdentityStore(roster_fx.match_id, store=roster_fx.store)
    rs.rebuild()
    bound = rs.load()["content"]["identities"][0]
    roster_fx.revoke(job2, A, assign)
    rs.rebuild()
    unbound = rs.load()["content"]["identities"][0]
    assert (bound["canonical_identity_id"], bound["display_player_number"], bound["state"], bound["roster_player_id"]) == (
        cid2, 1, "VERIFIED", pid)
    assert (unbound["canonical_identity_id"], unbound["display_player_number"], unbound["state"],
            unbound["roster_player_id"]) == (cid2, 1, "PROVISIONAL", None)
    print(json.dumps({"acceptance_steps": record, "roster_step": {"bound": [cid2, 1, "VERIFIED", pid],
                                                                  "revoked": [cid2, 1, "PROVISIONAL", None]}}))

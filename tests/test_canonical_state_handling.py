"""
Phase 1 regression tests (T-1.4 – T-1.7):

- D2: canonical views report the real reconciliation run health (no stale run shown as READY).
- D3: corrupt reconciliation artifacts are reported as CORRUPT, never as NOT_RUN.
- Public response keys of /identity/summary and /canonical-players are preserved.
- D6: identity read paths never rewrite roster, operator knowledge or preprocessing state.

All tests use a temporary storage root built by the Prompt 08 workspace fixture.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Tuple

import pytest
from fastapi.testclient import TestClient

from src.identity import (
    ReconciliationConfig,
    ShadowReconciliationService,
    build_canonical_player_mapping_workspace,
    build_identity_workspace_summary,
    compute_player_analytics,
    get_player_tracklet_associations,
    resolve_overlay_identity_map,
    submit_identity_decision,
)
from src.identity.workflow import check_identity_staleness, list_enriched_tracklets_for_job
from test_canonical_player_mapping import _setup_prompt08_workspace

TRACK_SPECS = [
    # Tracklet 104: 0–6 s; tracklet 218 reappears after an 18 s gap (24–30 s) with similar appearance.
    {"track_id": 104, "samples": [{"frame_id": 0, "timestamp_seconds": 0.0, "weights": {4: 1.0}},
                                  {"frame_id": 180, "timestamp_seconds": 6.0, "weights": {4: 1.0}}]},
    {"track_id": 218, "samples": [{"frame_id": 720, "timestamp_seconds": 24.0, "weights": {4: 0.99, 5: 0.1}},
                                  {"frame_id": 900, "timestamp_seconds": 30.0, "weights": {4: 0.99, 5: 0.1}}]},
]

# Public keys observed at 07cb9ed (captured before the Phase 1 changes). They may grow, never shrink.
SUMMARY_KEYS_AT_07CB9ED = {
    "candidate_associations_awaiting_review", "canonical_state", "evidence_available", "evidence_status",
    "human_verified_canonical_identities", "initialized", "job_id", "last_reconciliation_at", "last_updated",
    "match_id", "memory_health", "memory_revision", "multi_tracklet_players_count",
    "reappearance_15_20s_gaps_count", "reappearance_associations_count", "reappearance_gaps_count",
    "reconciliation_mode", "reconciliation_run_id", "reconciliation_status", "rejected_associations_count",
    "schema_version", "source_video_sha256", "total_canonical_players", "total_stage9_tracklets",
    "unassigned_tracklets", "verified_mapped_tracklets",
}
CANONICAL_KEYS_AT_07CB9ED = {
    "canonical_state", "evidence_available", "evidence_error", "evidence_stale", "evidence_status", "fps",
    "identity_manifest_available", "identity_memory", "initialized", "jersey_conflicts", "job_exists", "job_id",
    "last_updated", "match_exists", "match_id", "players", "reconciliation_summary", "roster_empty",
    "schema_version", "source_video_sha256", "stage_9_available", "summary", "teams", "tracklets_index_available",
}
RECON_SUMMARY_KEYS_AT_07CB9ED = {
    "candidate_count", "exclusion_count", "last_reconciliation_at", "player_candidate_count",
    "reconciliation_mode", "reconciliation_run_id", "reconciliation_status", "tracklet_candidate_count",
}


@pytest.fixture()
def ws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    return _setup_prompt08_workspace(tmp_path, monkeypatch, track_specs=TRACK_SPECS)


def _run(ws) -> Dict:
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    return svc.generate_tracklet_candidates(ws["job_id"], config=ReconciliationConfig(force_rebuild=True))


def _run_dir(ws, run_id: str) -> Path:
    return ws["store"].safe_resolve(Path("matches") / ws["match_id"] / "identity_reconciliation" / "runs" / run_id)


# ---------------------------------------------------------------------------
# T-1.4 (D2)
# ---------------------------------------------------------------------------
def test_t14_fresh_run_reports_real_status_fields(ws):
    run = _run(ws)
    man = run["manifest"]
    assert man["candidate_count"] > 0

    summary = build_identity_workspace_summary(ws["match_id"], ws["job_id"], store=ws["store"])
    assert summary["reconciliation_status"] == "READY"
    assert summary["reconciliation_run_id"] == man["reconciliation_run_id"]
    assert summary["last_reconciliation_at"] == man["created_at"]

    rec = build_canonical_player_mapping_workspace(ws["match_id"], ws["job_id"], store=ws["store"])[
        "reconciliation_summary"
    ]
    assert rec["reconciliation_status"] == "READY"
    assert rec["run_health"] == "HEALTHY"
    assert rec["staleness_status"] == "CURRENT"
    assert rec["exclusion_count"] == man["excluded_candidate_count"]
    assert rec["last_reconciliation_at"] == man["created_at"]


def test_t14_stale_memory_revision_is_not_reported_ready(ws):
    run = _run(ws)
    # A human review changes the identity memory revision, which makes the run stale.
    submit_identity_decision(
        ws["match_id"], job_id=ws["job_id"], track_id=104, action="manual_assign",
        player_id=ws["p1"]["player_id"], reviewer="Analyst", store=ws["store"],
    )
    summary = build_identity_workspace_summary(ws["match_id"], ws["job_id"], store=ws["store"])
    assert summary["reconciliation_run_id"] == run["manifest"]["reconciliation_run_id"]
    assert summary["reconciliation_status"] == "STALE_MEMORY_REVISION"

    rec = build_canonical_player_mapping_workspace(ws["match_id"], ws["job_id"], store=ws["store"])[
        "reconciliation_summary"
    ]
    assert rec["reconciliation_status"] == "STALE_MEMORY_REVISION"
    assert rec["run_health"] == "STALE_MEMORY_REVISION"
    assert rec["staleness_status"] == "STALE"
    assert rec["reconciliation_error"] is None


def test_t14_changed_evidence_manifest_reports_stale(ws):
    run = _run(ws)
    ev_path = ws["store"].get_job_output_dir(ws["match_id"], ws["job_id"]) / "identity" / "evidence_samples" / "manifest.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    ev["sampling_seconds"] = float(ev["sampling_seconds"]) + 1.0
    ev_path.write_text(json.dumps(ev), encoding="utf-8")

    rec = build_canonical_player_mapping_workspace(ws["match_id"], ws["job_id"], store=ws["store"])[
        "reconciliation_summary"
    ]
    assert rec["reconciliation_run_id"] == run["manifest"]["reconciliation_run_id"]
    assert rec["reconciliation_status"] not in {"READY", "NOT_RUN"}
    assert rec["reconciliation_status"] in {"STALE", "STALE_MEMORY_REVISION"}

    # D13: listing candidates while identity memory is not READY must not raise NameError (was HTTP 500).
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    resp = client.get(f"/api/matches/{ws['match_id']}/jobs/{ws['job_id']}/identity/reconciliation/candidates")
    assert resp.status_code == 200, resp.text


def test_t14_no_run_reports_not_run(ws):
    summary = build_identity_workspace_summary(ws["match_id"], ws["job_id"], store=ws["store"])
    assert summary["reconciliation_status"] == "NOT_RUN"
    assert summary["reconciliation_run_id"] is None


# ---------------------------------------------------------------------------
# T-1.5 (D3)
# ---------------------------------------------------------------------------
def _assert_corrupt(ws, run_id: str) -> None:
    rec = build_canonical_player_mapping_workspace(ws["match_id"], ws["job_id"], store=ws["store"])[
        "reconciliation_summary"
    ]
    assert rec["reconciliation_status"] == "CORRUPT", rec
    assert rec["reconciliation_run_id"] == run_id
    assert rec["reconciliation_error"]
    summary = build_identity_workspace_summary(ws["match_id"], ws["job_id"], store=ws["store"])
    assert summary["reconciliation_status"] == "CORRUPT"


def test_t15_checksum_failure_is_corrupt_not_not_run(ws):
    run_id = _run(ws)["manifest"]["reconciliation_run_id"]
    cands = _run_dir(ws, run_id) / "candidates.jsonl"
    cands.write_bytes(cands.read_bytes() + b'{"tampered": true}\n')
    _assert_corrupt(ws, run_id)


def test_t15_unparseable_manifest_is_corrupt(ws):
    run_id = _run(ws)["manifest"]["reconciliation_run_id"]
    (_run_dir(ws, run_id) / "manifest.json").write_bytes(b"{not json")
    _assert_corrupt(ws, run_id)


def test_t15_dangling_latest_pointer_is_corrupt(ws):
    run_id = _run(ws)["manifest"]["reconciliation_run_id"]
    (_run_dir(ws, run_id) / "manifest.json").unlink()
    _assert_corrupt(ws, run_id)


def test_t15_corrupt_run_does_not_fake_overlay_candidates(ws):
    run_id = _run(ws)["manifest"]["reconciliation_run_id"]
    (_run_dir(ws, run_id) / "manifest.json").write_bytes(b"{not json")
    overlay = resolve_overlay_identity_map(ws["match_id"], ws["job_id"], store=ws["store"])
    assert overlay["reconciliation_run_id"] == run_id
    assert all(t["status"] != "VERIFIED" for t in overlay["tracks"].values())


# ---------------------------------------------------------------------------
# T-1.6 public keys preserved
# ---------------------------------------------------------------------------
def test_t16_public_response_keys_preserved(ws):
    _run(ws)
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    mid, jid = ws["match_id"], ws["job_id"]
    summary = client.get(f"/api/matches/{mid}/identity/summary?job_id={jid}")
    assert summary.status_code == 200, summary.text
    assert SUMMARY_KEYS_AT_07CB9ED <= set(summary.json())

    canonical = client.get(f"/api/matches/{mid}/canonical-players?job_id={jid}")
    assert canonical.status_code == 200, canonical.text
    body = canonical.json()
    assert CANONICAL_KEYS_AT_07CB9ED <= set(body)
    assert RECON_SUMMARY_KEYS_AT_07CB9ED <= set(body["reconciliation_summary"])


# ---------------------------------------------------------------------------
# T-1.7 (D6) read paths are side-effect free
# ---------------------------------------------------------------------------
GUARDED_DIRS = ("roster", "knowledge", "preprocessing")


def _snapshot(ws) -> Dict[str, Tuple[str, int]]:
    match_dir = ws["store"].safe_resolve(Path("matches") / ws["match_id"])
    snap: Dict[str, Tuple[str, int]] = {}
    for name in GUARDED_DIRS:
        root = match_dir / name
        if not root.exists():
            snap[name + "/"] = ("<absent>", 0)
            continue
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(match_dir).as_posix()
            if path.is_dir():
                snap[rel + "/"] = ("<dir>", 0)
            else:
                snap[rel] = (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
    return snap


def test_t17_identity_read_paths_do_not_mutate_roster_knowledge_or_preprocessing(ws):
    _run(ws)
    submit_identity_decision(
        ws["match_id"], job_id=ws["job_id"], track_id=104, action="manual_assign",
        player_id=ws["p1"]["player_id"], reviewer="Analyst", store=ws["store"],
    )
    mid, jid, st = ws["match_id"], ws["job_id"], ws["store"]
    pid = ws["p1"]["player_id"]
    before = _snapshot(ws)

    # Service-level read paths
    build_canonical_player_mapping_workspace(mid, jid, store=st)
    build_identity_workspace_summary(mid, jid, store=st)
    resolve_overlay_identity_map(mid, jid, store=st)
    get_player_tracklet_associations(mid, jid, store=st)
    compute_player_analytics(mid, jid, store=st)
    check_identity_staleness(mid, jid, store=st)
    list_enriched_tracklets_for_job(mid, jid, store=st)
    svc = ShadowReconciliationService(mid, store=st)
    svc.get_reconciliation_status(jid)
    svc.get_reconciliation_candidates(jid)

    # HTTP read routes
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    routes = [
        f"/api/matches/{mid}/identity/summary?job_id={jid}",
        f"/api/matches/{mid}/canonical-players?job_id={jid}",
        f"/api/matches/{mid}/jobs/{jid}/identity/canonical-players",
        f"/api/matches/{mid}/jobs/{jid}/identity/tracklet-associations",
        f"/api/matches/{mid}/jobs/{jid}/identity/unassigned-tracklets",
        f"/api/matches/{mid}/jobs/{jid}/identity/player/{pid}",
        f"/api/matches/{mid}/jobs/{jid}/identity/player/{pid}/reappearances",
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/status",
        f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation/candidates",
        f"/api/matches/{mid}/players/associations?job_id={jid}",
        f"/api/matches/{mid}/player-analytics?job_id={jid}",
        f"/api/matches/{mid}/identity-memory",
    ]
    for route in routes:
        resp = client.get(route)
        assert resp.status_code == 200, (route, resp.status_code, resp.text[:300])

    after = _snapshot(ws)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    assert changed == [], f"Read paths modified guarded files: {changed}"

"""
Phase 3D production safety checks (identified before the real-match backlog run).

B  ``sync: true`` must not bypass background execution in normal production configuration; it is honoured only
   with the explicit development/testing setting SPORTSALGO_ALLOW_SYNC_IDENTITY=1 (enabled for the suite by
   tests/conftest.py).
C  Completed-job reuse must never present corrupt or source-changed results as healthy: a reconciliation run
   bundle that fails checksum verification, an evidence manifest that no longer matches a completed generation
   job's result, or a roster / reference change since a completed reconciliation all lead to a new execution.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from identity_job_workers import prepare_generation_fixture  # noqa: F401
from src.identity import RosterManager, ShadowReconciliationService, generation_jobs as gj
from src.identity import reconciliation_jobs as rj
from src.identity.evidence_contracts import EVIDENCE_MANIFEST
from src.identity.generation_worker import EXIT_COMPLETED, run_job
from test_identity_generation_jobs import gen  # noqa: F401 - fixture
from test_memory_refresh import ws  # noqa: F401 - fixture
from test_video_evidence_sampling import evidence_job  # noqa: F401 - fixture used by gen


def _client(store, monkeypatch):
    monkeypatch.setattr("src.api_router.get_local_store", lambda: store)
    return TestClient(__import__("src.server", fromlist=["app"]).app)


def test_b_sync_is_rejected_without_explicit_development_setting(ws, monkeypatch):
    client = _client(ws["store"], monkeypatch)
    monkeypatch.delenv("SPORTSALGO_ALLOW_SYNC_IDENTITY", raising=False)
    mid, jid = ws["match_id"], ws["job_id"]
    for route in ("reconciliation", "reconciliation/run"):
        resp = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/{route}", json={"sync": True})
        assert resp.status_code == 403 and "SPORTSALGO_ALLOW_SYNC_IDENTITY" in resp.json()["detail"]
    resp = client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": jid, "sync": True})
    assert resp.status_code == 403
    assert not (ws["store"].safe_resolve(Path("matches") / mid / "identity_reconciliation" / "runs")).exists()
    monkeypatch.setenv("SPORTSALGO_ALLOW_SYNC_IDENTITY", "1")
    ok = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/reconciliation", json={"sync": True})
    assert ok.status_code == 200 and ok.json()["manifest"]["reconciliation_run_id"]


def _completed_reconciliation(ws):
    _, body = rj.submit(ws["store"], ws["match_id"], ws["job_id"], rj.ReconciliationJobRequest())
    assert run_job(ws["store"].root, ws["match_id"], body["identity_job_id"]) == EXIT_COMPLETED
    return body["identity_job_id"]


def test_c_corrupt_completed_run_is_not_reused(ws):
    job_id = _completed_reconciliation(ws)
    run_id = gj.job_status(ws["store"], ws["match_id"], job_id)["result"]["reconciliation_run_id"]
    run_dir = ShadowReconciliationService(ws["match_id"], store=ws["store"])._run_dir(run_id)
    (run_dir / "candidates.jsonl").write_text('{"tampered": true}\n', encoding="utf-8")
    code, body = rj.submit(ws["store"], ws["match_id"], ws["job_id"], rj.ReconciliationJobRequest())
    assert code == 202 and body["outcome"] == "CREATED" and body["identity_job_id"] != job_id
    assert run_job(ws["store"].root, ws["match_id"], body["identity_job_id"]) == EXIT_COMPLETED
    ShadowReconciliationService(ws["match_id"], store=ws["store"])._load_run_bundle(run_id)  # rebuilt, verifies


def test_c_roster_or_reference_change_is_a_new_reconciliation_execution(ws):
    job_id = _completed_reconciliation(ws)
    roster = RosterManager(ws["store"])
    team = roster.read_roster(ws["match_id"]).teams[0].team_id
    roster.create_player(ws["match_id"], team_id=team, player_name="Added After Run")
    code, body = rj.submit(ws["store"], ws["match_id"], ws["job_id"], rj.ReconciliationJobRequest())
    assert code == 202 and body["identity_job_id"] != job_id  # never 200 REUSED_COMPLETED on a changed roster
    run_job(ws["store"].root, ws["match_id"], body["identity_job_id"])
    status = gj.job_status(ws["store"], ws["match_id"], body["identity_job_id"])
    assert status["status"] == "failed" and status["error_message"].startswith("MEMORY_STALE")


def test_c_generation_reuse_requires_the_published_evidence_to_match(gen):
    store, mid, jid, output = gen["store"], gen["mid"], gen["jid"], gen["output"]
    code, body = gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid))
    igj = body["identity_generation_job_id"]
    assert run_job(store.root, mid, igj) == EXIT_COMPLETED
    assert gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid))[1]["outcome"] == "REUSED_COMPLETED"
    manifest = output / EVIDENCE_MANIFEST
    data = json.loads(manifest.read_bytes())
    data["candidates_examined"] += 1
    manifest.write_bytes(json.dumps(data).encode())  # evidence changed after the job completed
    code, again = gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid))
    assert code == 202 and again["outcome"] == "RERUN_RESULT_INVALID" and again["identity_generation_job_id"] == igj
    assert run_job(store.root, mid, igj) == EXIT_COMPLETED
    status = gj.job_status(store, mid, igj)
    assert status["result"]["evidence_manifest_sha256"] == gj.artifact_hash(manifest)
    assert gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid))[1]["outcome"] == "REUSED_COMPLETED"


def test_d17_identity_generation_does_not_rewrite_roster_knowledge_or_preprocessing(gen):
    """Found in the Phase 3D backlog run: generation called RosterManager.get_roster(), which materialised team
    records, rewrote roster.json / operator_knowledge.json and marked input-analysis preprocessing stale
    ('Operator knowledge updated') although no operator input changed. Derived identity work must be read-only
    for those artifacts."""
    store, mid, jid = gen["store"], gen["mid"], gen["jid"]
    match_dir = store.safe_resolve(Path("matches") / mid)
    latest = match_dir / "preprocessing" / "latest.json"
    latest.parent.mkdir(parents=True, exist_ok=True)
    latest.write_text(json.dumps({"latest_analysis_id": None, "is_stale": False, "runs": []}), encoding="utf-8")

    def snapshot():
        return {str(p.relative_to(match_dir)): p.read_bytes() for sub in ("roster", "knowledge", "preprocessing")
                for p in sorted((match_dir / sub).rglob("*")) if p.is_file()}
    before = snapshot()
    _, body = gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid))
    assert run_job(store.root, mid, body["identity_generation_job_id"]) == EXIT_COMPLETED
    assert snapshot() == before
    assert json.loads(latest.read_bytes())["is_stale"] is False

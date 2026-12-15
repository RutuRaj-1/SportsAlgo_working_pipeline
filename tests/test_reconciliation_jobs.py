"""
Phase 3C: reconciliation as persistent background jobs (remaining part of D7), on the Task 3.1 job architecture.

Fixtures: ``ws`` (tests/test_memory_refresh.py: READY memory with a non-empty gallery, evidence, 3 tracklets) for
reconciliation, and ``gen`` (tests/test_identity_generation_jobs.py: real MP4, no evidence yet) for the combined
evidence -> memory -> reconciliation workflow. Workers are real independent processes where it matters.

A async 202 + durable job      B blocked worker / responsiveness   C equals synchronous reference
D concurrent identical submits E completed-run reuse               F evidence prerequisites
G memory prerequisites         H combined workflow + failed dep    I review event during execution
J worker killed + recovery     K surviving worker not duplicated   L publication failure
M progress correctness         O lock / GPU-slot coordination      P read-only polling
Q both POST routes, one path
"""

from __future__ import annotations

import json
import multiprocessing
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import process_lock_workers
import reconciliation_job_workers as workers
import identity_job_workers
import src.identity.reconciliation as recon_mod
from src.identity import ReconciliationConfig, ShadowReconciliationService, generation_jobs as gj
from src.identity import reconciliation_jobs as rj
from src.identity import tracklet_crops as tc
from src.identity.evidence_contracts import EVIDENCE_MANIFEST
from src.identity.generation_worker import EXIT_COMPLETED, EXIT_FAILED, EXIT_OWNED, run_job
from src.identity.identity_lock import identity_writer_lock
from src.storage import LocalStorageService, StorageConflictError
from src.storage.process_lock import gpu_worker_lock_path
from test_identity_generation_jobs import gen  # noqa: F401 - fixture
from test_memory_refresh import _append, _ev, _log, ws  # noqa: F401 - ws is a fixture
from test_video_evidence_sampling import evidence_job  # noqa: F401 - fixture used by gen

CTX = multiprocessing.get_context("spawn")
JOIN = 180.0


@pytest.fixture()
def procs():
    started: List[Any] = []
    yield started
    for proc in started:
        if proc.is_alive():
            proc.kill()
        proc.join(10)
    gj.reset_identity_generation_runner_for_tests(wait=True)


@pytest.fixture()
def api(ws, monkeypatch):
    monkeypatch.setattr("src.api_router.get_local_store", lambda: ws["store"])
    return TestClient(__import__("src.server", fromlist=["app"]).app)


def _spawn(procs, target, *args):
    proc = CTX.Process(target=target, args=args, daemon=True)
    proc.start()
    procs.append(proc)
    return proc


def _get(queue, timeout=JOIN):
    item = queue.get(timeout=timeout)
    assert "error" not in item, item
    return item


def _url(ws, path="reconciliation"):
    return f"/api/matches/{ws['match_id']}/jobs/{ws['job_id']}/identity/{path}"


def _submit(ws, mode="RETROSPECTIVE", **kw):
    return rj.submit(ws["store"], ws["match_id"], ws["job_id"], rj.ReconciliationJobRequest(reconciliation_mode=mode, **kw))


def _status(ws, job_id):
    return gj.job_status(ws["store"], ws["match_id"], job_id, event_limit=0) | {
        "events": gj.read_events(ws["store"], ws["match_id"], job_id)}


def _wait(client, url, timeout=JOIN):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(url).json()
        if status["terminal"]:
            return status
        time.sleep(0.25)
    raise AssertionError("job did not finish")


def _rows(path: Path):
    return [{k: v for k, v in json.loads(line).items() if k != "created_at"}
            for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _run_dir(store, mid, run_id) -> Path:
    return ShadowReconciliationService(mid, store=store)._run_dir(run_id)


def _sync_reference(root: Path, mid: str, jid: str, mode="RETROSPECTIVE"):
    store = LocalStorageService(root)
    res = ShadowReconciliationService(mid, store=store).generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode=mode))
    return store, res["manifest"]["reconciliation_run_id"]


def _assert_same_run(store_a, store_b, mid, run_id):
    a, b = _run_dir(store_a, mid, run_id), _run_dir(store_b, mid, run_id)
    for name in ("candidates.jsonl", "comparisons.jsonl", "exclusions.jsonl"):
        assert _rows(a / name) == _rows(b / name), name
    ma, mb = (json.loads((d / "manifest.json").read_bytes()) for d in (a, b))
    for key in ("tracklet_outcomes", "candidate_count", "excluded_candidate_count", "input_signature",
                "memory_revision", "decision_state_revision", "reconciliation_algorithm_version"):
        assert ma[key] == mb[key], key


def _pcts(events, attempt):
    return [e["details"]["progress_pct"] for e in events
            if e.get("details") and "progress_pct" in e["details"] and e["details"].get("attempt") == attempt]


# ---------------------------------------------------------------------------
# A / C / M. Async submission, background run through the production runner, equal to the sync reference
# ---------------------------------------------------------------------------
def test_a_c_m_async_submission_matches_synchronous_reference(ws, api, procs, tmp_path):
    pristine = tmp_path / "pristine"
    shutil.copytree(ws["store"].root, pristine)
    ref_store, ref_run = _sync_reference(pristine, ws["match_id"], ws["job_id"])

    t0 = time.perf_counter()
    resp = api.post(_url(ws), json={"reconciliation_mode": "RETROSPECTIVE"})
    latency = time.perf_counter() - t0
    assert resp.status_code == 202, resp.text
    assert latency < 1.0, latency
    body = resp.json()
    job_id = body["reconciliation_job_id"]
    assert job_id.startswith("irj_") and body["source_job_id"] == ws["job_id"]
    assert "manifest" not in body and body["result"] is None
    assert (gj.job_dir(ws["store"], ws["match_id"], job_id) / "job.json").is_file()
    final = _wait(api, body["status_url"])
    assert final["status"] == "completed", final["error_message"]
    result = final["result"]
    assert result["reconciliation_run_id"] == ref_run  # job id != run id; run id deterministic
    assert result["reconciliation_run_id"] != job_id and result["idempotent_reuse"] is False
    _assert_same_run(ws["store"], ref_store, ws["match_id"], ref_run)
    assert ShadowReconciliationService(ws["match_id"], store=ws["store"]).get_reconciliation_status(
        ws["job_id"])["reconciliation_run_id"] == ref_run
    # M: monotonic progress, publication before completion, bounded events, 100 only at the end
    events = _status(ws, job_id)["events"]
    pcts = _pcts(events, 1)
    assert pcts == sorted(pcts) and pcts and max(pcts) < 100
    stages = [e["details"]["stage"] for e in events if e["event_type"] == "stage_started"]
    assert stages[:3] == ["prerequisites", "source_verification", "memory_verification"]
    assert stages.index("artifact_publication") > stages.index("candidate_generation")
    assert events[-1]["event_type"] == "pipeline_completed" and len(events) < 60
    assert final["progress_pct"] == 100


# ---------------------------------------------------------------------------
# B / O. A worker blocked at publication does not block requests; reconciliation does not need the GPU slot
# ---------------------------------------------------------------------------
def test_b_o_blocked_worker_keeps_api_responsive_and_gpu_slot_not_required(ws, api, procs):
    store, mid = ws["store"], ws["match_id"]
    q, gpu_acq, gpu_rel = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, identity_job_workers.hold_lock_worker, str(gpu_worker_lock_path(store)), gpu_acq, gpu_rel, q)
    assert gpu_acq.wait(JOIN)  # e.g. a CV job owns the GPU: reconciliation (CPU-only) must still run
    acq, rel = CTX.Event(), CTX.Event()
    _spawn(procs, process_lock_workers.hold_lock_worker, str(store.root), mid, acq, rel, q)
    assert acq.wait(JOIN)  # another process holds the match identity writer lock
    resp = api.post(_url(ws), json={"reconciliation_mode": "RETROSPECTIVE"})
    assert resp.status_code == 202
    url = resp.json()["status_url"]
    deadline = time.monotonic() + JOIN
    while "Publishing" not in (api.get(url).json()["current_stage"] or ""):
        assert time.monotonic() < deadline
        time.sleep(0.25)
    timings = []
    for mode in ("CAUSAL",):
        t0 = time.perf_counter()
        second = api.post(_url(ws), json={"reconciliation_mode": mode})
        timings.append(time.perf_counter() - t0)
        assert second.status_code == 202
    for _ in range(10):
        t0 = time.perf_counter()
        assert api.get(url).status_code == 200
        assert api.get(f"/api/matches/{mid}/identity-memory").status_code == 200
        timings.append(time.perf_counter() - t0)
    assert max(timings) < 1.0, timings
    rel.set()
    first = _wait(api, url)
    assert first["status"] == "completed", first["error_message"]
    assert _wait(api, second.json()["status_url"])["status"] == "completed"
    gpu_rel.set()
    _get(q)
    _get(q)


# ---------------------------------------------------------------------------
# D / Q. Duplicate submissions and both POST routes share one execution
# ---------------------------------------------------------------------------
def test_d_concurrent_identical_submissions_one_job(ws, procs):
    q, start = CTX.Queue(), CTX.Event()
    for _ in range(3):
        _spawn(procs, workers.submit_worker, str(ws["store"].root), ws["match_id"], ws["job_id"], "CAUSAL", start, q)
    start.set()
    out = [_get(q) for _ in range(3)]
    assert len({o["job_id"] for o in out}) == 1
    assert sorted(o["outcome"] for o in out) == ["CREATED", "DEDUPLICATED", "DEDUPLICATED"]
    assert len([p for p in gj.jobs_root(ws["store"], ws["match_id"]).iterdir() if p.name.startswith("irj_")]) == 1


def test_q_alias_route_uses_the_same_submission(ws, api, procs, monkeypatch):
    monkeypatch.setattr(gj.IdentityGenerationRunner, "enqueue", lambda *a, **k: True)  # submission only
    first = api.post(_url(ws, "reconciliation/run"), json={"reconciliation_mode": "CAUSAL"})
    second = api.post(_url(ws), json={"reconciliation_mode": "CAUSAL"})
    assert first.status_code == 202 and second.status_code == 202
    assert first.json()["reconciliation_job_id"] == second.json()["reconciliation_job_id"]
    assert second.json()["outcome"] == "DEDUPLICATED"
    assert api.post(_url(ws, "reconciliation/run"), json={"reconciliation_mode": "AUTO"}).status_code == 400


# ---------------------------------------------------------------------------
# E. Completed-run reuse; force_rebuild and dependency changes create new executions
# ---------------------------------------------------------------------------
def test_e_completed_run_reused_without_recomputation(ws):
    code, body = _submit(ws)
    job_id = body["identity_job_id"]
    assert run_job(ws["store"].root, ws["match_id"], job_id) == EXIT_COMPLETED
    events_before = len(_status(ws, job_id)["events"])
    t0 = time.perf_counter()
    code, again = _submit(ws)
    reuse_seconds = time.perf_counter() - t0
    assert code == 200 and again["outcome"] == "REUSED_COMPLETED" and again["identity_job_id"] == job_id
    assert len(_status(ws, job_id)["events"]) == events_before and reuse_seconds < 1.0
    code, forced = _submit(ws, force_rebuild=True)
    assert code == 202 and forced["identity_job_id"] != job_id and forced["identity_job_id"].startswith(job_id)
    assert run_job(ws["store"].root, ws["match_id"], forced["identity_job_id"]) == EXIT_COMPLETED
    forced_result = _status(ws, forced["identity_job_id"])["result"]
    assert forced_result["idempotent_reuse"] is False  # force_rebuild recomputed
    assert forced_result["reconciliation_run_id"] == _status(ws, job_id)["result"]["reconciliation_run_id"]
    code, other_mode = _submit(ws, mode="CAUSAL")
    assert other_mode["identity_job_id"] not in {job_id, forced["identity_job_id"]}
    # A historical completed job whose run bundle vanished is not reused.
    run_id = _status(ws, job_id)["result"]["reconciliation_run_id"]
    shutil.rmtree(_run_dir(ws["store"], ws["match_id"], run_id))
    code, rerun = _submit(ws)
    assert code == 202 and rerun["outcome"] == "CREATED" and rerun["identity_job_id"] != job_id


# ---------------------------------------------------------------------------
# F. Evidence prerequisites
# ---------------------------------------------------------------------------
def test_f_evidence_prerequisites_are_explicit(ws, api):
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    path = store.get_job_output_dir(mid, jid) / EVIDENCE_MANIFEST
    good = path.read_bytes()
    path.write_bytes(b'{"broken": ')
    resp = api.post(_url(ws), json={})
    assert resp.status_code == 409 and resp.json()["detail"].startswith("EVIDENCE_CORRUPT")
    path.unlink()
    assert api.post(_url(ws), json={}).json()["detail"].startswith("EVIDENCE_NOT_INITIALIZED")
    _, generation = gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=jid, extract_crops=False))
    assert api.post(_url(ws), json={}).json()["detail"].startswith("EVIDENCE_GENERATION_PENDING")
    gen_id = generation["identity_generation_job_id"]
    gj.update_job(store, mid, gen_id, status=gj.JobStatus.FAILED, error_message="simulated")
    assert api.post(_url(ws), json={}).json()["detail"].startswith("EVIDENCE_GENERATION_FAILED")
    path.write_bytes(good)
    assert not any(p.name.startswith("irj_") for p in gj.jobs_root(store, mid).iterdir())  # nothing accepted
    # Stale evidence passes structural checks but the worker refuses it explicitly (root cause first).
    with store.get_match_video_abs_path(mid).open("ab") as stream:
        stream.write(b"changed")
    code, body = _submit(ws)
    assert code == 202
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_FAILED
    status = _status(ws, body["identity_job_id"])
    assert status["error_message"].startswith("EVIDENCE_STALE") and status["result"] is None


# ---------------------------------------------------------------------------
# G. Memory prerequisites
# ---------------------------------------------------------------------------
def test_g_memory_prerequisites_never_produce_a_healthy_result(ws, api):
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    active = store.safe_resolve(Path("matches") / mid / "identity_memory" / "active.json")
    saved = active.read_bytes()
    active.unlink()
    resp = api.post(_url(ws), json={})
    assert resp.status_code == 409 and resp.json()["detail"].split(":")[0] in {"MEMORY_UNINITIALIZED",
                                                                                 "MEMORY_NEEDS_REBUILD"}
    active.write_bytes(saved)
    _append(ws, _ev(ws, "c_stale", "cannot_link_tracklets", 101, 102))  # review history ahead of memory
    code, body = _submit(ws)
    assert code == 202
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_FAILED
    status = _status(ws, body["identity_job_id"])
    assert status["error_message"].startswith("MEMORY_STALE") and status["status"] == "failed"
    assert status["result"] is None and status["progress_pct"] < 100
    # Explicit combined workflow refreshes memory through the existing service, then reconciles.
    code, body = _submit(ws, ensure_prerequisites=True)
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_COMPLETED
    run = _status(ws, body["identity_job_id"])["result"]
    assert run["memory_revision"] == ShadowReconciliationService(mid, store=store).memory._ready()["memory_revision"]


# ---------------------------------------------------------------------------
# H. Combined workflow waits for evidence generation; a failed dependency never starts reconciliation
# ---------------------------------------------------------------------------
def test_h_combined_workflow_waits_for_evidence_generation(gen, monkeypatch, procs):
    monkeypatch.setattr("src.api_router.get_local_store", lambda: gen["store"])
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    url = f"/api/matches/{gen['mid']}/jobs/{gen['jid']}/identity/reconciliation"
    plain = client.post(url, json={"reconciliation_mode": "RETROSPECTIVE"})
    assert plain.status_code == 409 and plain.json()["detail"].startswith("EVIDENCE_NOT_INITIALIZED")
    resp = client.post(url, json={"reconciliation_mode": "RETROSPECTIVE", "ensure_prerequisites": True})
    assert resp.status_code == 202, resp.text
    body = resp.json()
    dependency = body["dependency_job_id"]
    assert dependency and dependency.startswith("igj_")
    final = _wait(client, body["status_url"], timeout=300)
    assert final["status"] == "completed", final["error_message"]
    generation = client.get(f"/api/matches/{gen['mid']}/identity/jobs/{dependency}").json()
    assert generation["status"] == "completed"
    gen_done = generation["completed_at"]
    recon_events = gj.read_events(gen["store"], gen["mid"], body["reconciliation_job_id"])
    first_work = next(e for e in recon_events if e["event_type"] == "stage_started")
    assert first_work["timestamp"] >= gen_done  # no reconciliation work before evidence completed
    assert final["result"]["evidence_manifest_sha256"] == generation["result"]["evidence_manifest_sha256"]


def test_h_failed_dependency_does_not_start_reconciliation(gen, monkeypatch):
    store, mid, jid = gen["store"], gen["mid"], gen["jid"]
    code, body = rj.submit(store, mid, jid, rj.ReconciliationJobRequest(reconciliation_mode="CAUSAL",
                                                                        ensure_prerequisites=True))
    dependency = body["dependency_job_id"]
    monkeypatch.setattr(tc, "_evaluate_crop", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("decoder crash")))
    assert run_job(store.root, mid, dependency) == EXIT_FAILED
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_FAILED
    status = gj.job_status(store, mid, body["identity_job_id"])
    assert status["error_message"].startswith("DEPENDENCY_FAILED")
    events = gj.read_events(store, mid, body["identity_job_id"])
    assert not any(e["event_type"] == "stage_started" for e in events)
    assert not (store.safe_resolve(Path("matches") / mid / "identity_reconciliation" / "runs")).exists()


# ---------------------------------------------------------------------------
# I. A review event during computation prevents stale publication
# ---------------------------------------------------------------------------
def test_i_review_event_during_execution_is_not_published_as_current(ws, monkeypatch):
    from src.identity import submit_identity_decision

    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    _, first = _submit(ws, mode="CAUSAL")
    assert run_job(store.root, mid, first["identity_job_id"]) == EXIT_COMPLETED
    svc = ShadowReconciliationService(mid, store=store)
    pointer_before = svc._latest_ptr_path(jid).read_bytes()
    original = recon_mod.ShadowReconciliationService._build_genuine_retention

    def review_arrives(*args, **kwargs):
        result = original(*args, **kwargs)
        submit_identity_decision(mid, job_id=jid, track_id=103, action="mark_unknown", store=store)
        return result
    monkeypatch.setattr(recon_mod.ShadowReconciliationService, "_build_genuine_retention", staticmethod(review_arrives))
    _, body = _submit(ws, mode="RETROSPECTIVE")
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_FAILED
    status = _status(ws, body["identity_job_id"])
    assert status["error_message"].startswith("STALE_EXECUTION") and status["execution"]["recoverable"] is True
    assert svc._latest_ptr_path(jid).read_bytes() == pointer_before  # older pointer kept, nothing stale published
    monkeypatch.undo()
    code, again = _submit(ws, mode="RETROSPECTIVE")
    assert again["identity_job_id"] != body["identity_job_id"]  # review log / memory changed -> new execution
    assert run_job(store.root, mid, again["identity_job_id"]) == EXIT_COMPLETED


# ---------------------------------------------------------------------------
# J / K. Worker killed mid-computation; surviving worker not duplicated
# ---------------------------------------------------------------------------
def test_j_killed_worker_recovers_deterministically(ws, procs, tmp_path):
    pristine = tmp_path / "pristine"
    shutil.copytree(ws["store"].root, pristine)
    ref_store, ref_run = _sync_reference(pristine, ws["match_id"], ws["job_id"])
    _, body = _submit(ws)
    job_id = body["identity_job_id"]
    q, paused = CTX.Queue(), CTX.Event()
    proc = _spawn(procs, workers.pausing_reconciliation_worker, str(ws["store"].root), ws["match_id"], job_id, paused, q)
    assert paused.wait(JOIN)
    # O: candidate computation runs outside the writer lock.
    with identity_writer_lock(ws["store"], ws["match_id"], timeout=0.0):
        pass
    proc.kill()
    proc.join(JOIN)
    assert gj.recover_jobs(ws["store"], enqueue=None) == [
        {"match_id": ws["match_id"], "job_id": job_id, "outcome": "REQUEUED"}]
    _spawn(procs, workers.worker, str(ws["store"].root), ws["match_id"], job_id, q)
    assert _get(q)["code"] == EXIT_COMPLETED
    status = _status(ws, job_id)
    assert status["status"] == "completed" and status["execution"]["attempt"] == 2
    assert status["result"]["reconciliation_run_id"] == ref_run
    runs = sorted(p.name for p in _run_dir(ws["store"], ws["match_id"], ref_run).parent.iterdir())
    assert runs == [ref_run]  # one deterministic run, no partial or duplicate bundles
    _assert_same_run(ws["store"], ref_store, ws["match_id"], ref_run)
    for attempt in (1, 2):
        pcts = _pcts(status["events"], attempt)
        assert pcts == sorted(pcts)


def test_k_surviving_worker_is_not_duplicated(ws, procs):
    _, body = _submit(ws)
    job_id = body["identity_job_id"]
    q, paused = CTX.Queue(), CTX.Event()
    proc = _spawn(procs, workers.pausing_reconciliation_worker, str(ws["store"].root), ws["match_id"], job_id, paused, q)
    assert paused.wait(JOIN)
    record = (gj.job_dir(ws["store"], ws["match_id"], job_id) / "job.json").read_bytes()
    assert gj.recover_jobs(ws["store"], enqueue=None) == [
        {"match_id": ws["match_id"], "job_id": job_id, "outcome": "OWNER_ALIVE"}]
    assert (gj.job_dir(ws["store"], ws["match_id"], job_id) / "job.json").read_bytes() == record
    _spawn(procs, workers.worker, str(ws["store"].root), ws["match_id"], job_id, q)
    assert _get(q)["code"] == EXIT_OWNED
    assert sum(e["event_type"] == "worker_started" for e in _status(ws, job_id)["events"]) == 1
    proc.kill()
    proc.join(JOIN)


# ---------------------------------------------------------------------------
# L. Publication failure never yields a completed job
# ---------------------------------------------------------------------------
def test_l_publication_failure_is_not_completion(ws, monkeypatch):
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    original = recon_mod.atomic_write

    def failing(path, data):
        if Path(path).name == "manifest.json" and "runs" in Path(path).parts:
            raise OSError("simulated disk failure while publishing the run manifest")
        return original(path, data)
    monkeypatch.setattr(recon_mod, "atomic_write", failing)
    _, body = _submit(ws)
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_FAILED
    status = _status(ws, body["identity_job_id"])
    assert status["status"] == "failed" and "simulated disk failure" in status["error_message"]
    assert status["result"] is None and not any(e["event_type"] == "pipeline_completed" for e in status["events"])
    svc = ShadowReconciliationService(mid, store=store)
    assert not svc._latest_ptr_path(jid).exists()
    assert svc.get_reconciliation_status(jid)["initialized"] is False
    monkeypatch.undo()
    code, again = _submit(ws)
    assert code == 202 and again["outcome"] == "RESUMED"
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_COMPLETED


# ---------------------------------------------------------------------------
# P. Polling is read-only
# ---------------------------------------------------------------------------
def test_p_polling_is_side_effect_free(ws, api):
    store, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    _, body = _submit(ws)
    assert run_job(store.root, mid, body["identity_job_id"]) == EXIT_COMPLETED
    match_dir = store.safe_resolve(Path("matches") / mid)
    snapshot = lambda: {str(p.relative_to(match_dir)): (p.read_bytes(), p.stat().st_mtime_ns)  # noqa: E731
                        for p in sorted(match_dir.rglob("*")) if p.is_file()}
    before = snapshot()
    for _ in range(5):
        assert api.get(body["status_url"]).status_code == 200
        assert api.get(f"/api/matches/{mid}/identity/jobs").status_code == 200
        assert api.get(_url(ws, "reconciliation/status")).status_code == 200
        assert api.get(f"/api/matches/{mid}/identity-memory").status_code == 200
    assert snapshot() == before

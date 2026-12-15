"""
Phase 3 Task 3.1: identity evidence generation as persistent, resumable background jobs (D7, evidence part).

The fixture is a small real MP4 with real Stage 9 / Stage 2b artifacts (tests/test_video_evidence_sampling.py
``evidence_job``) upgraded so the complete, unmodified identity generation runs: 7 tracklets, of which track 2 is
synthetic-only and track 3 has no eligible observation. Workers are real independent processes.

A T-3.1 async 202 + persisted job     B blocked worker does not block requests   C T-3.2 kill + resume
D T-3.3 deterministic manifest        E duplicate submissions / workers          F source / config changes
G corrupted checkpoints               H worker failure / memory-refresh failure  I progress correctness
J restart ownership                   K GPU resource contention (CV runner too)  L lock order / timeouts
M T-3.5 synthetic-only tracklet       N read-only status                         O client compatibility
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

import identity_job_workers as workers
from identity_job_workers import prepare_generation_fixture
from src import api_router
from src.identity import generation_jobs as gj
from src.identity import tracklet_crops as tc
from src.identity.evidence_contracts import EVIDENCE_MANIFEST, EvidenceManifest
from src.identity.evidence_provenance import artifact_hash
from src.identity.generation_worker import EXIT_COMPLETED, EXIT_FAILED, EXIT_OWNED, run_job
from src.identity.identity_lock import GENERATION_LOCK_NAME, identity_lock_path
from src.identity.player_memory import PlayerIdentityMemory
from src.storage import LocalStorageService
from src.storage.process_lock import gpu_worker_lock_path, lock_held_by_current_thread
from src.storage.schemas import JobStatus
from test_video_evidence_sampling import evidence_job  # noqa: F401 - fixture

CTX = multiprocessing.get_context("spawn")
JOIN = 180.0
TRACKLETS = 7  # tracks 1, 2 (synthetic-only), 3 (no eligible obs) + 4 extra genuine tracks


@pytest.fixture()
def gen(evidence_job, monkeypatch):
    store, mid, jid, output = evidence_job
    prepare_generation_fixture(store, mid, jid, output, extra_tracks=4)
    monkeypatch.setattr("src.identity.reference_index._get_swin6_runtime",
                        lambda *_: pytest.fail("no reference images: Swin6 must not load"))
    yield {"store": store, "mid": mid, "jid": jid, "output": output, "root": str(store.root)}
    gj.reset_identity_generation_runner_for_tests(wait=True)


@pytest.fixture()
def procs():
    started: List[Any] = []
    yield started
    for proc in started:
        if proc.is_alive():
            proc.kill()
        proc.join(10)


def _spawn(procs, target, *args):
    proc = CTX.Process(target=target, args=args, daemon=True)
    proc.start()
    procs.append(proc)
    return proc


def _get(queue, timeout=JOIN) -> Dict[str, Any]:
    item = queue.get(timeout=timeout)
    assert "error" not in item, item
    return item


def _submit(g, **config) -> str:
    code, body = gj.submit(g["store"], g["mid"], gj.IdentityGenerationConfig(job_id=g["jid"], **config))
    assert code == 202
    return body["identity_generation_job_id"]


def _status(g, igj) -> Dict[str, Any]:
    return gj.job_status(g["store"], g["mid"], igj, event_limit=0) | {
        "events": gj.read_events(g["store"], g["mid"], igj)}


def _manifest_bytes(output: Path) -> bytes:
    return (output / EVIDENCE_MANIFEST).read_bytes()


def _crop_files(output: Path) -> List[str]:
    root = output / "identity" / "tracklets"
    return sorted(str(p.relative_to(output / "identity")).replace("\\", "/") for p in root.rglob("*.jpg"))


def _manifest_crops(output: Path) -> List[str]:
    manifest = EvidenceManifest.model_validate_json(_manifest_bytes(output))
    return sorted(s.crop_relative_path for t in manifest.tracklets for s in t.samples)


def _run_metrics(output: Path) -> Dict[str, Any]:
    return json.loads((output / tc.RUN_METRICS).read_bytes())


def _wait_until(predicate, timeout=JOIN, interval=0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not reached in time")


def _pcts(events, attempt=None):
    return [e["details"]["progress_pct"] for e in events if e.get("details") and "progress_pct" in e["details"]
            and (attempt is None or e["details"].get("attempt") == attempt)]


# ---------------------------------------------------------------------------
# A / O. Asynchronous submission through the production API and a real worker subprocess
# ---------------------------------------------------------------------------
def test_a_o_api_returns_202_fast_persists_job_and_completes_in_background(gen):
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    t0 = time.perf_counter()
    resp = client.post(f"/api/matches/{gen['mid']}/identity/generate", json={"job_id": gen["jid"]})
    latency = time.perf_counter() - t0
    assert resp.status_code == 202, resp.text
    assert latency < 1.0, latency
    body = resp.json()
    igj = body["identity_generation_job_id"]
    assert igj.startswith("igj_") and igj != gen["jid"] and body["source_job_id"] == gen["jid"]
    assert body["status_url"] == f"/api/matches/{gen['mid']}/identity/jobs/{igj}"
    assert "manifest" not in body and body["result"] is None  # O: nothing a legacy client could read as done
    folder = gj.job_dir(gen["store"], gen["mid"], igj)
    assert (folder / "job.json").is_file() and (folder / "events.jsonl").is_file()
    assert gj.read_events(gen["store"], gen["mid"], igj)[0]["event_type"] == "job_created"

    def done():
        status = client.get(body["status_url"]).json()
        return status if status["terminal"] else None
    final = _wait_until(done, interval=0.5)
    assert final["status"] == "completed", final["error_message"]
    assert final["progress_pct"] == 100
    assert final["result"]["tracklets_index"]["tracklet_count"] == TRACKLETS
    assert final["result"]["manifest"]["counts"]["crops_extracted"] > 0
    assert final["result"]["memory_health"] == "READY"
    assert final["result"]["evidence_manifest_sha256"] == artifact_hash(gen["output"] / EVIDENCE_MANIFEST)
    assert client.get(f"/api/matches/{gen['mid']}/identity/jobs").json()["jobs"][0]["status"] == "completed"
    # Identical resubmission reuses the completed job (200) and runs nothing.
    again = client.post(f"/api/matches/{gen['mid']}/identity/generate", json={"job_id": gen["jid"]})
    assert again.status_code == 200 and again.json()["outcome"] == "REUSED_COMPLETED"
    assert again.json()["identity_generation_job_id"] == igj
    # O: the explicit synchronous path still returns the legacy body.
    legacy = client.post(f"/api/matches/{gen['mid']}/identity/generate", json={"job_id": gen["jid"], "sync": True})
    assert legacy.status_code == 200 and legacy.json()["tracklets_index"]["tracklet_count"] == TRACKLETS


def test_o_invalid_sources_are_rejected_before_acceptance(gen):
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    store, mid = gen["store"], gen["mid"]
    assert client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": "job_missing"}).status_code == 404
    store.update_job(mid, gen["jid"], status=JobStatus.RUNNING)
    assert client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": gen["jid"]}).status_code == 409
    store.update_job(mid, gen["jid"], status=JobStatus.COMPLETED)
    (gen["output"] / "stage_9_final.parquet").rename(gen["output"] / "stage_9_final.bak")
    assert client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": gen["jid"]}).status_code == 400
    assert not gj.jobs_root(store, mid).exists() or not any(gj.jobs_root(store, mid).iterdir())


# ---------------------------------------------------------------------------
# B / K. A blocked worker does not block submission or status; GPU slot is respected
# ---------------------------------------------------------------------------
def test_b_k_worker_waiting_for_gpu_does_not_block_requests(gen, procs):
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, str(gpu_worker_lock_path(gen["store"])), acquired, release, queue)
    assert acquired.wait(JOIN)  # e.g. a CV pipeline job holds the single GPU
    t0 = time.perf_counter()
    resp = client.post(f"/api/matches/{gen['mid']}/identity/generate", json={"job_id": gen["jid"]})
    assert resp.status_code == 202 and time.perf_counter() - t0 < 1.0
    url = resp.json()["status_url"]
    waiting = _wait_until(lambda: (lambda s: s if "Waiting for GPU" in (s["current_stage"] or "") else None)(
        client.get(url).json()), interval=0.25)
    assert waiting["status"] == "running"
    latencies = []
    for _ in range(10):
        t0 = time.perf_counter()
        assert client.get(url).status_code == 200
        assert client.get(f"/api/matches/{gen['mid']}/identity-memory").status_code == 200
        latencies.append(time.perf_counter() - t0)
    assert max(latencies) < 1.0, latencies
    events = gj.read_events(gen["store"], gen["mid"], waiting["identity_generation_job_id"])
    assert not any((e.get("details") or {}).get("stage") == "tracklet_evidence" for e in events)  # no GPU work yet
    release.set()
    _get(queue)
    final = _wait_until(lambda: (lambda s: s if s["terminal"] else None)(client.get(url).json()), interval=0.5)
    assert final["status"] == "completed", final["error_message"]


def test_k_cv_runner_waits_for_gpu_slot_held_by_identity_worker(gen, procs, monkeypatch):
    from src.pipeline import cv_runner

    store, mid = gen["store"], gen["mid"]
    job = store.create_job(mid, pipeline_id="deep_eiou_swin6", pipeline_name="cv", configuration={},
                           job_id="job_cv_gpu", status=JobStatus.QUEUED)
    spec = store.get_job_dir(mid, job.job_id) / "job_spec.json"
    spec.write_text("{}", encoding="utf-8")
    seen = {}

    class FakeProc:
        stdout = iter(())

        def wait(self):
            return 0

    def fake_popen(*_args, **_kwargs):
        seen["gpu_held"] = lock_held_by_current_thread(gpu_worker_lock_path(store))
        seen["at"] = time.monotonic()
        return FakeProc()
    monkeypatch.setattr(cv_runner.subprocess, "Popen", fake_popen)
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, str(gpu_worker_lock_path(store)), acquired, release, queue)
    assert acquired.wait(JOIN)
    runner = cv_runner.PipelineRunner()
    thread = threading.Thread(target=runner._run_worker_task, args=(
        store.root, mid, job.job_id, spec, store.get_job_output_dir(mid, job.job_id), {}))
    thread.start()
    _wait_until(lambda: "Waiting for GPU" in store.get_job(job.job_id, match_id=mid)["current_stage"])
    assert "at" not in seen  # CV subprocess not launched while an identity worker holds the GPU
    released_at = time.monotonic()
    release.set()
    thread.join(JOIN)
    _get(queue)
    assert seen["gpu_held"] and seen["at"] >= released_at
    assert store.get_job(job.job_id, match_id=mid)["status"] == "completed"
    runner.shutdown(wait=True)


# ---------------------------------------------------------------------------
# C / D / I. Kill a real worker mid-generation, recover after "restart", resume without duplicates
# ---------------------------------------------------------------------------
def test_c_d_i_kill_restart_resume_is_deterministic_and_duplicate_free(gen, procs, tmp_path):
    pristine = tmp_path / "pristine_store"
    shutil.copytree(gen["root"], pristine)  # identical inputs (same match/job IDs) for the uninterrupted run
    igj = _submit(gen)
    queue, paused = CTX.Queue(), CTX.Event()
    worker = _spawn(procs, workers.pausing_worker, gen["root"], gen["mid"], igj, 3, paused, queue)
    assert paused.wait(JOIN), "worker never checkpointed 3 tracklets"
    ckpt_root = gen["output"] / "identity" / tc.CHECKPOINT_DIR
    assert len(list(ckpt_root.rglob("trk_*.json"))) == 3
    crops_before_kill = _crop_files(gen["output"])
    worker.kill()  # hard kill: no cleanup, job record still says RUNNING
    worker.join(JOIN)
    assert _status(gen, igj)["status"] == "running"
    assert not (gen["output"] / EVIDENCE_MANIFEST).exists()  # nothing published by the killed attempt

    outcomes = gj.recover_jobs(gen["store"], enqueue=None)  # what API startup does
    assert outcomes == [{"match_id": gen["mid"], "job_id": igj, "outcome": "REQUEUED"}]
    status = _status(gen, igj)
    assert status["status"] == "queued"
    assert [e["event_type"] for e in status["events"]][-2:] == ["job_interrupted", "job_requeued"]

    t0 = time.perf_counter()
    _spawn(procs, workers.plain_worker, gen["root"], gen["mid"], igj, queue)
    assert _get(queue)["code"] == EXIT_COMPLETED
    resume_seconds = time.perf_counter() - t0
    status = _status(gen, igj)
    assert status["status"] == "completed" and status["execution"]["attempt"] == 2
    reuse = _run_metrics(gen["output"])["reuse"]
    assert reuse["tracklets_reused"] == 3 and reuse["tracklets_processed"] == TRACKLETS - 3
    assert reuse["checkpoints_rejected"] == 0
    # No duplicate crops: every crop file on disk is referenced exactly once by the manifest.
    crops = _crop_files(gen["output"])
    assert crops == _manifest_crops(gen["output"]) and len(crops) == len(set(crops))
    assert set(crops_before_kill) <= set(crops)

    # I: progress monotonic within each attempt; 100 only after completion; ordering of publication.
    events = status["events"]
    for attempt in (1, 2):
        pcts = _pcts(events, attempt)
        assert pcts == sorted(pcts) and all(p < 100 for p in pcts)
    stages = [(e["details"] or {}).get("stage") for e in events if e["event_type"] == "stage_started"
              and (e["details"] or {}).get("attempt") == 2]
    assert stages.index("manifest_publication") < stages.index("memory_refresh")
    assert events[-1]["event_type"] == "pipeline_completed" and len(events) < 80

    # D (T-3.3): the uninterrupted run on identical inputs gives the identical manifest SHA and content.
    store2 = LocalStorageService(pristine)
    code, body = gj.submit(store2, gen["mid"], gj.IdentityGenerationConfig(job_id=gen["jid"]))
    assert code == 202 and body["identity_generation_job_id"] == igj  # same deterministic job identity
    _spawn(procs, workers.plain_worker, str(pristine), gen["mid"], igj, queue)
    assert _get(queue)["code"] == EXIT_COMPLETED
    out2 = store2.get_job_output_dir(gen["mid"], gen["jid"])
    assert hashlib.sha256(_manifest_bytes(out2)).hexdigest() == hashlib.sha256(_manifest_bytes(gen["output"])).hexdigest()
    assert EvidenceManifest.model_validate_json(_manifest_bytes(out2)) == EvidenceManifest.model_validate_json(
        _manifest_bytes(gen["output"]))
    assert _crop_files(out2) == crops
    assert _run_metrics(out2)["reuse"]["tracklets_processed"] == TRACKLETS
    print(f"resume_seconds={resume_seconds:.2f}")


# ---------------------------------------------------------------------------
# E / J. Duplicate submissions and worker ownership
# ---------------------------------------------------------------------------
def test_e_concurrent_identical_submissions_create_one_job(gen, procs):
    queue, start = CTX.Queue(), CTX.Event()
    for _ in range(3):
        _spawn(procs, workers.submit_worker, gen["root"], gen["mid"], gen["jid"], start, queue)
    start.set()
    out = [_get(queue) for _ in range(3)]
    assert len({item["job_id"] for item in out}) == 1
    assert sorted(item["outcome"] for item in out) == ["CREATED", "DEDUPLICATED", "DEDUPLICATED"]
    assert len(list(gj.jobs_root(gen["store"], gen["mid"]).iterdir())) == 1
    runner = gj.IdentityGenerationRunner()
    try:
        runner._run = lambda *args: time.sleep(1.0)  # occupy the dispatcher without launching a worker
        assert runner.enqueue(gen["store"].root, gen["mid"], out[0]["job_id"]) is True
        assert runner.enqueue(gen["store"].root, gen["mid"], out[0]["job_id"]) is False  # in-process dedup
    finally:
        runner.shutdown(wait=True)


def test_j_surviving_worker_is_not_duplicated_after_restart(gen, procs):
    igj = _submit(gen)
    queue, paused = CTX.Queue(), CTX.Event()
    worker = _spawn(procs, workers.pausing_worker, gen["root"], gen["mid"], igj, 1, paused, queue)
    assert paused.wait(JOIN)
    before = (gj.job_dir(gen["store"], gen["mid"], igj) / "job.json").read_bytes()
    assert gj.recover_jobs(gen["store"], enqueue=None) == [
        {"match_id": gen["mid"], "job_id": igj, "outcome": "OWNER_ALIVE"}]
    assert (gj.job_dir(gen["store"], gen["mid"], igj) / "job.json").read_bytes() == before
    t0 = time.perf_counter()
    _spawn(procs, workers.plain_worker, gen["root"], gen["mid"], igj, queue)  # a second worker for the same job
    assert _get(queue)["code"] == EXIT_OWNED
    assert time.perf_counter() - t0 < 60
    events = gj.read_events(gen["store"], gen["mid"], igj)
    assert sum(e["event_type"] == "worker_started" for e in events) == 1
    code, body = gj.submit(gen["store"], gen["mid"], gj.IdentityGenerationConfig(job_id=gen["jid"]))
    assert code == 202 and body["outcome"] == "DEDUPLICATED"
    worker.kill()
    worker.join(JOIN)


# ---------------------------------------------------------------------------
# F. Source / configuration changes never reuse incompatible work
# ---------------------------------------------------------------------------
def test_f_config_and_source_changes_create_distinct_executions(gen, procs):
    store, mid, jid, output = gen["store"], gen["mid"], gen["jid"], gen["output"]
    igj = _submit(gen)
    assert _submit(gen, max_crops_per_track=3) != igj  # different evidence configuration -> different job
    with store.get_match_video_abs_path(mid).open("ab") as stream:
        stream.write(b"changed")  # video changed after submission
    assert run_job(store.root, mid, igj) == EXIT_FAILED
    status = _status(gen, igj)
    assert status["status"] == "failed" and status["error_message"].startswith("SOURCE_CHANGED")
    assert status["execution"]["recoverable"] is False
    assert _submit(gen) != igj  # resubmission after a change is a new, distinguishable execution


def test_f_checkpoints_are_keyed_by_sources_and_policy(gen):
    store, mid, jid, output = gen["store"], gen["mid"], gen["jid"], gen["output"]
    tc.extract_tracklet_crops(mid, jid, store=store)
    first = _run_metrics(output)["reuse"]
    assert first["tracklets_processed"] == TRACKLETS
    (output / EVIDENCE_MANIFEST).unlink()
    tc.extract_tracklet_crops(mid, jid, store=store)
    assert _run_metrics(output)["reuse"]["tracklets_reused"] == TRACKLETS  # same inputs -> checkpoints reused
    (output / EVIDENCE_MANIFEST).unlink()
    tc.extract_tracklet_crops(mid, jid, store=store, max_crops_per_track=3)  # policy changed
    changed = _run_metrics(output)["reuse"]
    assert changed["fingerprint"] != first["fingerprint"] and changed["tracklets_reused"] == 0
    # Stage 2b re-produced (provenance hash changes) -> new fingerprint, no reuse.
    import pyarrow.parquet as pq
    table = pq.read_table(output / "stage_2b_embeddings.parquet")
    pq.write_table(table.slice(0, table.num_rows), output / "stage_2b_embeddings.parquet", compression="gzip")
    path = output / "pipeline_manifest.json"
    pipeline = json.loads(path.read_bytes())
    for item in pipeline["artifacts"]:
        item["sha256"] = artifact_hash(output / item["relative_path"])
    path.write_text(json.dumps(pipeline))
    tc.extract_tracklet_crops(mid, jid, store=store)
    assert _run_metrics(output)["reuse"]["tracklets_reused"] == 0


# ---------------------------------------------------------------------------
# G. Corrupted or incomplete checkpoints are never treated as completed work
# ---------------------------------------------------------------------------
def test_g_corrupt_checkpoints_and_crops_are_reprocessed(gen):
    store, mid, jid, output = gen["store"], gen["mid"], gen["jid"], gen["output"]
    tc.extract_tracklet_crops(mid, jid, store=store)
    reference_sha = artifact_hash(output / EVIDENCE_MANIFEST)
    manifest = EvidenceManifest.model_validate_json(_manifest_bytes(output))
    ready = [t for t in manifest.tracklets if t.samples]
    ckpt = output / "identity" / tc.CHECKPOINT_DIR / _run_metrics(output)["reuse"]["fingerprint"]
    (ckpt / f"{ready[0].tracklet_id}.json").write_bytes(b'{"truncated": ')                  # incomplete JSON
    tampered = json.loads((ckpt / f"{ready[1].tracklet_id}.json").read_bytes())
    tampered["candidates_examined"] += 1                                                       # checksum mismatch
    (ckpt / f"{ready[1].tracklet_id}.json").write_bytes(json.dumps(tampered).encode())
    (output / "identity" / ready[2].samples[0].crop_relative_path).write_bytes(b"not the crop")  # crop exists, wrong bytes
    (output / "identity" / ready[3].samples[0].crop_relative_path).unlink()                    # crop missing
    tc.extract_tracklet_crops(mid, jid, store=store)  # manifest reuse is refused too (crop hashes fail)
    reuse = _run_metrics(output)["reuse"]
    assert reuse["manifest_reused"] is False
    assert reuse["checkpoints_rejected"] == 4 and reuse["tracklets_processed"] == 4
    assert reuse["tracklets_reused"] == TRACKLETS - 4
    assert artifact_hash(output / EVIDENCE_MANIFEST) == reference_sha  # deterministic, crops restored
    assert all(artifact_hash(output / "identity" / s.crop_relative_path) == s.crop_sha256
               for t in ready for s in t.samples)


# ---------------------------------------------------------------------------
# H. Failures are persisted and never reported as completion
# ---------------------------------------------------------------------------
def test_h_worker_exception_is_persisted_as_failure(gen, procs):
    igj = _submit(gen)
    queue = CTX.Queue()
    _spawn(procs, workers.failing_worker, gen["root"], gen["mid"], igj, queue)
    assert _get(queue)["code"] == EXIT_FAILED
    status = _status(gen, igj)
    assert status["status"] == "failed" and "simulated decoder crash" in status["error_message"]
    assert status["progress_pct"] < 100 and status["execution"]["recoverable"] is True
    assert not any(e["event_type"] == "pipeline_completed" for e in status["events"])
    assert status["result"] is None
    _spawn(procs, workers.plain_worker, gen["root"], gen["mid"], igj, queue)  # FAILED is not re-run implicitly
    assert _get(queue)["code"] == EXIT_COMPLETED and _status(gen, igj)["status"] == "failed"
    code, body = gj.submit(gen["store"], gen["mid"], gj.IdentityGenerationConfig(job_id=gen["jid"]))
    assert code == 202 and body["outcome"] == "RESUMED"
    assert run_job(gen["store"].root, gen["mid"], igj) == EXIT_COMPLETED
    assert _status(gen, igj)["status"] == "completed"


def test_h_memory_refresh_failure_is_partial_not_complete(gen, monkeypatch):
    import src.identity.player_memory as pm

    monkeypatch.setattr(pm, "refresh_player_memory",
                        lambda *a, **k: {"initialized": False, "memory_health": "NEEDS_REBUILD"})
    igj = _submit(gen)
    assert run_job(gen["store"].root, gen["mid"], igj) == EXIT_FAILED
    status = _status(gen, igj)
    assert status["status"] == "failed" and "identity-memory refresh did not reach READY" in status["error_message"]
    assert status["result"]["memory_health"] == "NEEDS_REBUILD"  # partial result reported, evidence published
    assert (gen["output"] / EVIDENCE_MANIFEST).is_file()
    assert status["progress_pct"] < 100


# ---------------------------------------------------------------------------
# L. Task 3.3 lock order, waiting and bounded timeouts
# ---------------------------------------------------------------------------
def test_l_generation_lock_and_gpu_timeouts_are_bounded_and_recoverable(gen, procs, monkeypatch):
    store, mid = gen["store"], gen["mid"]
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, str(identity_lock_path(store, mid, GENERATION_LOCK_NAME)),
           acquired, release, queue)  # e.g. a synchronous generation for this match in another process
    assert acquired.wait(JOIN)
    monkeypatch.setenv("SPORTSALGO_GPU_WAIT_SECONDS", "1.5")
    igj = _submit(gen)
    t0 = time.perf_counter()
    assert run_job(store.root, mid, igj) == EXIT_FAILED
    assert time.perf_counter() - t0 < 15
    status = _status(gen, igj)
    assert "Resource wait timed out" in status["error_message"] and status["execution"]["recoverable"] is True
    assert any(e["event_type"] == "waiting_for_resource" for e in status["events"])
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    # A synchronous request while the generation slot is taken fails fast and explicitly.
    sync = client.post(f"/api/matches/{mid}/identity/generate", json={"job_id": gen["jid"], "sync": True})
    assert sync.status_code == 409
    release.set()
    _get(queue)
    assert gj.submit(store, mid, gj.IdentityGenerationConfig(job_id=gen["jid"]))[1]["outcome"] == "RESUMED"
    assert run_job(store.root, mid, igj) == EXIT_COMPLETED


# ---------------------------------------------------------------------------
# M. T-3.5 synthetic-only tracklet never becomes trusted evidence
# ---------------------------------------------------------------------------
def test_m_synthetic_only_tracklet_never_enters_evidence_or_gallery(gen):
    from src.identity import RosterManager, submit_identity_decision

    store, mid, jid, output = gen["store"], gen["mid"], gen["jid"], gen["output"]
    igj = _submit(gen)
    assert run_job(store.root, mid, igj) == EXIT_COMPLETED
    manifest = EvidenceManifest.model_validate_json(_manifest_bytes(output))
    synthetic = next(t for t in manifest.tracklets if t.tracklet_id == "trk_0002")
    assert synthetic.evidence_status == "NO_GENUINE_OBSERVATIONS" and not synthetic.samples
    assert synthetic.rejected_observation_counts["SYNTHETIC_OBSERVATION"] >= 1
    roster = RosterManager(store)
    team = roster.get_roster(mid).teams[0].team_id
    player = roster.create_player(mid, team_id=team, player_name="Synthetic Check")["player"]["player_id"]
    submit_identity_decision(mid, job_id=jid, track_id=2, action="manual_assign", player_id=player, store=store)
    memory = PlayerIdentityMemory(mid, store=store)._ready()
    assert not any(p.get("tracklet_id") == "trk_0002" for p in memory["confirmed_prototypes"])
    assert not any(s.get("tracklet_id") == "trk_0002" for s in memory["replay_samples"])


# ---------------------------------------------------------------------------
# N. Status polling is read-only
# ---------------------------------------------------------------------------
def test_n_status_polling_is_side_effect_free(gen):
    store, mid = gen["store"], gen["mid"]
    igj = _submit(gen)
    assert run_job(store.root, mid, igj) == EXIT_COMPLETED
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    match_dir = store.safe_resolve(Path("matches") / mid)
    snapshot = lambda: {str(p.relative_to(match_dir)): (p.read_bytes(), p.stat().st_mtime_ns)  # noqa: E731
                        for p in sorted(match_dir.rglob("*")) if p.is_file()}
    before = snapshot()
    for _ in range(5):
        assert client.get(f"/api/matches/{mid}/identity/jobs/{igj}").status_code == 200
        assert client.get(f"/api/matches/{mid}/identity/jobs").status_code == 200
        assert client.get(f"/api/matches/{mid}/identity-memory").status_code == 200
    assert client.get(f"/api/matches/{mid}/identity/jobs/igj_unknown0000").status_code == 404
    assert client.get(f"/api/matches/{mid}/identity/jobs/..%2Fevil").status_code in (400, 404)
    assert snapshot() == before

"""
Phase 3 Task 3.3: cross-process identity storage locking (risk R2).

Concurrency is exercised with real independent processes (multiprocessing "spawn", the Windows default), each
building its own LocalStorageService on the test's temporary root. Every wait is bounded.

A mutual exclusion            B concurrent review appends (T-3.4)  C concurrent idempotency
D concurrent memory refresh   E source change while computing      F process termination
G bounded timeout             H exception release                  I nested acquisition / ordering
J match isolation             K publication interruption           L read-only regression (no blocking)
M path safety                 R reconciliation publication revalidation and locking
"""

from __future__ import annotations

import json
import multiprocessing
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

import process_lock_workers as workers
import src.identity.reconciliation as recon_mod
from src.identity import RosterManager, ShadowReconciliationService, submit_identity_decision
from src.identity.human_review import list_review_audit_history
from src.identity.identity_lock import (
    identity_generation_lock,
    identity_lock_path,
    identity_write_section,
    identity_writer_lock,
)
from src.identity.player_memory import refresh_player_memory
from src.storage import StorageConflictError, StorageNotFoundError, StorageValidationError
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock, lock_held_by_current_thread
from test_memory_refresh import _append, _ev, _full, _log, _mem, _run, ws  # noqa: F401 - ws is a fixture

CTX = multiprocessing.get_context("spawn")
JOIN = 120.0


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


def _collect(queue, count: int, timeout: float = JOIN) -> List[Dict[str, Any]]:
    out = [queue.get(timeout=timeout) for _ in range(count)]
    failures = [item for item in out if not item.get("ok")]
    assert not failures, failures
    return out


def _root(ws) -> str:
    return str(ws["store"].root)


def _lines(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _snapshot(root: Path) -> Dict[str, Any]:
    return {str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
            for p in sorted(root.rglob("*")) if p.is_file() and "locks" not in p.parts}


# ---------------------------------------------------------------------------
# A. Mutual exclusion across processes
# ---------------------------------------------------------------------------
def test_a_writer_lock_is_mutually_exclusive_across_processes(ws, procs, tmp_path):
    log = tmp_path / "critical.log"
    queue, start = CTX.Queue(), CTX.Event()
    for _ in range(3):
        _spawn(procs, workers.critical_section_worker, _root(ws), ws["match_id"], str(log), 15, start, queue)
    start.set()
    _collect(queue, 3)
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 * 15 * 2
    for enter, leave in zip(lines[::2], lines[1::2]):
        assert enter.startswith("enter ") and leave == "exit " + enter.split()[1], (enter, leave)
    assert len({line.split()[1] for line in lines}) == 3


# ---------------------------------------------------------------------------
# B. Concurrent review-event appends (T-3.4)
# ---------------------------------------------------------------------------
def test_b_concurrent_review_appends_lose_nothing(ws, procs):
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    before = _lines(_log(ws))
    plans = {102: ["mark_unknown", "defer"] * 3, 103: ["defer", "mark_unknown"] * 3}
    queue, start = CTX.Queue(), CTX.Event()
    for track_id, actions in plans.items():
        reqs = [{"track_id": track_id, "action": action, "reviewer": f"proc-{track_id}"} for action in actions]
        _spawn(procs, workers.submit_worker, _root(ws), mid, jid, reqs, start, queue)
    start.set()
    results = {item["results"][0]["review_id"]: item for item in _collect(queue, 2)}
    returned = [r["review_id"] for item in results.values() for r in item["results"]]

    rows = _lines(_log(ws))  # every line is complete, valid JSON (no interleaved records)
    new = rows[len(before):]
    assert len(new) == 12 and sorted(r["review_id"] for r in new) == sorted(returned)
    assert len({r["review_id"] for r in rows}) == len(rows)
    for track_id, actions in plans.items():
        assert [r["action"] for r in new if r["track_id"] == track_id] == actions
    job_log = st.get_job_output_dir(mid, jid) / "identity" / "review_results" / "audit_history.jsonl"
    assert [r["review_id"] for r in _lines(job_log)] == [r["review_id"] for r in rows]

    decisions = json.loads((job_log.parent / "decisions.json").read_text(encoding="utf-8"))["by_tracklet"]
    assert set(decisions) == {"trk_0101", "trk_0102", "trk_0103"}  # no lost read-modify-write update
    for track_id in plans:
        last = [r for r in rows if r["track_id"] == track_id][-1]
        assert decisions[f"trk_{track_id:04d}"]["review_id"] == last["review_id"]
    assert decisions["trk_0101"]["lifecycle_state"] == "MANUALLY_ASSIGNED"

    summary = _mem(ws).get_memory_summary()
    assert summary["memory_health"] == "READY"
    assert _full(ws)["memory_revision"] == summary["memory_revision"]


# ---------------------------------------------------------------------------
# C. Concurrent idempotent submissions
# ---------------------------------------------------------------------------
def test_c_concurrent_idempotent_submission_is_recorded_once(ws, procs):
    queue, start = CTX.Queue(), CTX.Event()
    req = [{"track_id": 102, "action": "mark_unknown", "reviewer": "same", "idempotency_key": "same-key-1"}]
    for _ in range(2):
        _spawn(procs, workers.submit_worker, _root(ws), ws["match_id"], ws["job_id"], req, start, queue)
    start.set()
    out = _collect(queue, 2)
    ids = {item["results"][0]["review_id"] for item in out}
    keyed = [r for r in _lines(_log(ws)) if r.get("idempotency_key") == "same-key-1"]
    assert len(keyed) == 1 and ids == {keyed[0]["review_id"]}


# ---------------------------------------------------------------------------
# D. Concurrent memory refresh
# ---------------------------------------------------------------------------
def test_d_concurrent_refresh_is_serialised_and_deterministic(ws, procs):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    queue, start = CTX.Queue(), CTX.Event()
    for _ in range(2):
        _spawn(procs, workers.refresh_worker, _root(ws), ws["match_id"], ws["job_id"], start, queue)
    start.set()
    out = _collect(queue, 2)
    assert sorted(item["path"] for item in out) == ["DECISION_ONLY_REFRESH", "UNCHANGED"]
    assert len({item["revision"] for item in out}) == 1 and {item["health"] for item in out} == {"READY"}
    events = _mem(ws).root / "memory_events.jsonl"
    assert all(json.loads(line) for line in events.read_text(encoding="utf-8").splitlines())
    assert _full(ws)["memory_revision"] == out[0]["revision"]


# ---------------------------------------------------------------------------
# E. Source event changes while another process computes
# ---------------------------------------------------------------------------
def test_e_cooperating_writer_waits_for_projection_then_is_included(ws, procs):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    queue, paused, resume = CTX.Queue(), CTX.Event(), CTX.Event()
    refresher = _spawn(procs, workers.paused_refresh_worker, _root(ws), ws["match_id"], ws["job_id"],
                       paused, resume, queue)
    assert paused.wait(JOIN), "refresh never reached the pause point"
    log_size = _log(ws).stat().st_size
    ready, start = CTX.Event(), CTX.Event()
    _spawn(procs, workers.submit_worker, _root(ws), ws["match_id"], ws["job_id"],
           [{"track_id": 103, "action": "mark_unknown"}], start, queue, ready)
    assert ready.wait(JOIN)
    start.set()
    time.sleep(1.5)
    assert queue.empty() and _log(ws).stat().st_size == log_size, "review append did not wait for the writer lock"
    t_resume = time.time()
    resume.set()
    out = {item["name"]: item for item in _collect(queue, 2)}
    refresher.join(JOIN)
    assert out["paused_refresh"]["health"] == "READY"
    assert out["submit"]["t_done"] > t_resume
    final = _mem(ws).get_memory_summary()
    assert final["memory_health"] == "READY"
    assert final["memory_revision"] == out["submit"]["results"][0]["memory_revision"] != out["paused_refresh"]["revision"]
    assert final["memory_revision"] == _full(ws)["memory_revision"]


def test_e_uncooperative_append_mid_compute_is_never_published_as_current(ws, procs):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    queue, paused, resume = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.paused_refresh_worker, _root(ws), ws["match_id"], ws["job_id"], paused, resume, queue)
    assert paused.wait(JOIN)
    _append(ws, _ev(ws, "c2", "cannot_link_tracklets", 102, 103))  # bypasses the lock (legacy / foreign writer)
    resume.set()
    out = _collect(queue, 1)[0]
    assert out["health"] == "NEEDS_REBUILD"  # source re-check refused the stale projection
    assert _mem(ws).get_memory_summary()["memory_health"] != "READY"
    info = _mem(ws).refresh_from_review_history(ws["job_id"])
    assert info["memory_health"] == "READY" and info["memory_revision"] == _full(ws)["memory_revision"]
    assert len(_mem(ws).get_cannot_link_history(constraint_type="TRACKLET_TRACKLET")) == 2


# ---------------------------------------------------------------------------
# F / G. Process termination releases the lock; contention fails explicitly within the bound
# ---------------------------------------------------------------------------
def test_f_g_killed_owner_releases_lock_and_contention_is_bounded(ws, procs):
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    holder = _spawn(procs, workers.hold_lock_worker, _root(ws), ws["match_id"], acquired, release, queue)
    assert acquired.wait(JOIN)
    path = identity_lock_path(ws["store"], ws["match_id"], "identity_writer")
    for timeout in (0.0, 0.5):
        t0 = time.perf_counter()
        with pytest.raises(StorageLockTimeoutError) as exc:
            with identity_writer_lock(ws["store"], ws["match_id"], timeout=timeout):
                pass
        assert time.perf_counter() - t0 < timeout + 1.0
        assert isinstance(exc.value, StorageConflictError) and "Retry" in str(exc.value)
    # A competing process also gets the explicit failure (not a hang).
    _spawn(procs, workers.try_lock_worker, _root(ws), ws["match_id"], 0.3, queue)
    failed = queue.get(timeout=JOIN)
    assert not failed["ok"] and failed["error"] == "StorageLockTimeoutError"

    holder.kill()  # TerminateProcess / SIGKILL: no finally blocks run in the owner
    holder.join(JOIN)
    assert path.is_file(), "lock file must survive its owner; it is never deleted"
    with identity_writer_lock(ws["store"], ws["match_id"], timeout=10.0):
        pass
    _spawn(procs, workers.try_lock_worker, _root(ws), ws["match_id"], 10.0, queue)
    assert _collect(queue, 1)[0]["ok"]


# ---------------------------------------------------------------------------
# H. Exception inside the critical section releases the lock
# ---------------------------------------------------------------------------
def test_h_exception_releases_lock_in_process_and_child(ws, procs):
    path = identity_lock_path(ws["store"], ws["match_id"], "identity_writer")
    with pytest.raises(RuntimeError):
        with identity_write_section(ws["store"], ws["match_id"]):
            raise RuntimeError("boom")
    assert not lock_held_by_current_thread(path)
    queue = CTX.Queue()
    _spawn(procs, workers.try_lock_worker, _root(ws), ws["match_id"], 5.0, queue)
    assert _collect(queue, 1)[0]["ok"]

    acquired, release = CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, _root(ws), ws["match_id"], acquired, release, queue, True)
    out = _collect(queue, 1)[0]
    assert out["raised"]
    with identity_writer_lock(ws["store"], ws["match_id"], timeout=5.0):
        pass


# ---------------------------------------------------------------------------
# I. Nested service calls and documented ordering
# ---------------------------------------------------------------------------
def test_i_nested_acquisition_does_not_deadlock(ws, monkeypatch):
    monkeypatch.setenv("SPORTSALGO_IDENTITY_LOCK_TIMEOUT_SECONDS", "3")  # a deadlock would surface as a timeout
    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    path = identity_lock_path(st, mid, "identity_writer")
    with identity_generation_lock(st, mid):            # 1. generation (outermost)
        with identity_write_section(st, mid):          # 2+3. REVIEW_MEMORY_LOCK -> writer lock
            with identity_write_section(st, mid):      # reentrant
                result = submit_identity_decision(mid, job_id=jid, track_id=102, action="mark_unknown", store=st)
                assert result["identity_memory"]["memory_health"] == "READY"
                assert refresh_player_memory(st, mid, jid)["memory_health"] == "READY"
                assert _mem(ws).rebuild_from_review_history(jid)["memory_health"] == "READY"
            assert lock_held_by_current_thread(path)
            errors: List[BaseException] = []

            def other_thread():
                try:
                    with interprocess_lock(path, timeout=0.3, label="t"):
                        pass
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)
            thread = threading.Thread(target=other_thread)
            thread.start()
            thread.join(10)
            assert errors and isinstance(errors[0], StorageLockTimeoutError)  # other threads stay excluded
    assert not lock_held_by_current_thread(path)
    with identity_generation_lock(st, mid):  # generation is single-flight per match, also across threads
        with pytest.raises(StorageLockTimeoutError):
            _generation_in_other_thread(st, mid)


def _generation_in_other_thread(st, mid):
    box: List[BaseException] = []

    def run():
        try:
            with identity_generation_lock(st, mid):
                pass
        except BaseException as exc:  # noqa: BLE001
            box.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    thread.join(10)
    if box:
        raise box[0]


# ---------------------------------------------------------------------------
# J. Match isolation
# ---------------------------------------------------------------------------
def test_j_matches_do_not_share_writer_locks(ws, procs):
    other = ws["store"].create_match(
        match_id="match_other01", name="Other", match_date="2026-12-15", venue="V", team_a="H", team_b="A",
        competition_format="League", player_identification_conditions="Standard Jerseys").match_id
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, _root(ws), ws["match_id"], acquired, release, queue)
    assert acquired.wait(JOIN)
    with identity_writer_lock(ws["store"], other, timeout=0.0):
        pass
    with pytest.raises(StorageLockTimeoutError):
        with identity_writer_lock(ws["store"], ws["match_id"], timeout=0.0):
            pass
    assert identity_lock_path(ws["store"], other, "identity_writer") != identity_lock_path(
        ws["store"], ws["match_id"], "identity_writer")
    release.set()
    _collect(queue, 1)


# ---------------------------------------------------------------------------
# K. Publication interrupted by a hard process exit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("crash_on", ["manifest.json", "active.json", "rebuild_needed.json"])
def test_k_hard_exit_during_publication_is_never_ready(ws, procs, crash_on):
    _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
    queue = CTX.Queue()
    proc = _spawn(procs, workers.crash_during_publication_worker, _root(ws), ws["match_id"], ws["job_id"],
                  crash_on, queue)
    assert _collect(queue, 1)[0]["crashing_on"] == crash_on
    proc.join(JOIN)
    assert proc.exitcode == 17
    assert _mem(ws).get_memory_summary()["memory_health"] != "READY"
    with identity_writer_lock(ws["store"], ws["match_id"], timeout=10.0):  # released by the OS on exit
        pass
    info = _mem(ws).refresh_from_review_history(ws["job_id"])
    assert info["memory_health"] == "READY"
    # Crash before manifest.json: the previous projection is intact (STALE, not READY) and a verified
    # decision-only refresh is valid. Crash after it: the projection is inconsistent and must fully rebuild.
    expected = {"DECISION_ONLY_REFRESH"} if crash_on == "manifest.json" else {"FULL_REBUILD"}
    assert info["refresh"]["refresh_path"] in expected, info["refresh"]
    assert info["memory_revision"] == _full(ws)["memory_revision"]


# ---------------------------------------------------------------------------
# L. Read paths stay side-effect free and do not block behind a writer
# ---------------------------------------------------------------------------
def test_l_reads_do_not_block_or_mutate_while_writer_holds_lock(ws, procs):
    from fastapi.testclient import TestClient
    from src.identity.workflow import check_identity_staleness

    st, mid, jid = ws["store"], ws["match_id"], ws["job_id"]
    _run(ws)
    client = TestClient(__import__("src.server", fromlist=["app"]).app)
    match_dir = st.safe_resolve(Path("matches") / mid)
    before = _snapshot(match_dir)
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, _root(ws), mid, acquired, release, queue)
    assert acquired.wait(JOIN)
    t0 = time.perf_counter()
    assert _mem(ws).get_memory_summary()["memory_health"] == "READY"
    assert ShadowReconciliationService(mid, store=st).get_reconciliation_status(jid)["initialized"]
    list_review_audit_history(mid, store=st)
    RosterManager(st).read_roster(mid)
    check_identity_staleness(mid, jid, store=st)
    assert client.get(f"/api/matches/{mid}/identity-memory").status_code == 200
    elapsed = time.perf_counter() - t0
    release.set()
    _collect(queue, 1)
    assert elapsed < 20.0  # bounded by read work, not by the 60 s writer hold
    assert _snapshot(match_dir) == before


# ---------------------------------------------------------------------------
# M. Path safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["../evil", "..", "a/b", "a\\b", "", "x", "/abs", "C:evil"])
def test_m_invalid_identifiers_cannot_place_lock_files(ws, bad):
    root = Path(ws["store"].root)
    outside = sorted(p for p in root.parent.rglob("*.lock"))
    with pytest.raises((StorageValidationError, StorageNotFoundError)):
        identity_lock_path(ws["store"], bad, "identity_writer")
    with pytest.raises((StorageValidationError, StorageNotFoundError)):
        identity_lock_path(ws["store"], ws["match_id"], bad)
    with pytest.raises((StorageValidationError, StorageNotFoundError)):
        with identity_writer_lock(ws["store"], bad):
            pass
    assert sorted(p for p in root.parent.rglob("*.lock")) == outside


def test_m_unknown_match_creates_nothing(ws):
    matches = ws["store"].safe_resolve(Path("matches"))
    before = sorted(p.name for p in matches.iterdir())
    with pytest.raises(StorageNotFoundError):
        identity_lock_path(ws["store"], "match_missing01", "identity_writer")
    assert sorted(p.name for p in matches.iterdir()) == before
    path = identity_lock_path(ws["store"], ws["match_id"], "identity_writer")
    assert path == ws["store"].safe_resolve(Path("matches") / ws["match_id"] / "locks" / "identity_writer.lock")


# ---------------------------------------------------------------------------
# R. Reconciliation publication: revalidated and serialised
# ---------------------------------------------------------------------------
def test_r_reconciliation_refuses_to_publish_from_superseded_memory(ws, monkeypatch):
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    first = _run(ws)
    ptr = svc._latest_ptr_path(ws["job_id"])
    pointer_before = ptr.read_bytes()
    original = recon_mod.ShadowReconciliationService._build_genuine_retention

    def memory_changes_mid_run(*args, **kwargs):  # runs after the memory snapshot was taken
        result = original(*args, **kwargs)
        _append(ws, _ev(ws, "c1", "cannot_link_tracklets", 101, 102))
        _mem(ws).refresh_from_review_history(ws["job_id"])
        return result
    monkeypatch.setattr(recon_mod.ShadowReconciliationService, "_build_genuine_retention",
                        staticmethod(memory_changes_mid_run))
    with pytest.raises(StorageConflictError, match="memory changed"):
        svc.generate_tracklet_candidates(ws["job_id"], config=recon_mod.ReconciliationConfig(
            reconciliation_mode="RETROSPECTIVE", force_rebuild=True))
    assert ptr.read_bytes() == pointer_before
    monkeypatch.undo()
    second = _run(ws)
    assert second["manifest"]["reconciliation_run_id"] != first["manifest"]["reconciliation_run_id"]
    assert svc.get_reconciliation_status(ws["job_id"])["reconciliation_run_id"] == second["manifest"]["reconciliation_run_id"]


def test_r_reconciliation_publication_waits_for_writer_lock(ws, procs, monkeypatch):
    monkeypatch.setenv("SPORTSALGO_IDENTITY_LOCK_TIMEOUT_SECONDS", "0.5")
    queue, acquired, release = CTX.Queue(), CTX.Event(), CTX.Event()
    _spawn(procs, workers.hold_lock_worker, _root(ws), ws["match_id"], acquired, release, queue)
    assert acquired.wait(JOIN)
    with pytest.raises(StorageLockTimeoutError):
        _run(ws)
    svc = ShadowReconciliationService(ws["match_id"], store=ws["store"])
    assert not svc._latest_ptr_path(ws["job_id"]).exists()
    release.set()
    _collect(queue, 1)
    run = _run(ws)
    assert svc.get_reconciliation_status(ws["job_id"])["reconciliation_run_id"] == run["manifest"]["reconciliation_run_id"]

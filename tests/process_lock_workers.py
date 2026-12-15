"""Child-process entry points for tests/test_identity_process_locking.py (spawn-safe, Windows-compatible).

Every worker builds its own LocalStorageService on the parent's temporary root, reports through a queue and
bounds every wait, so a broken lock shows up as a failure rather than a hung test run.
"""

from __future__ import annotations

import os
import time
import traceback
from pathlib import Path
from typing import Any, Dict

WAIT = 60.0


def _store(root: str):
    os.environ["SPORTSALGO_DATA_ROOT"] = root
    from src.storage import LocalStorageService
    return LocalStorageService(root)


def _report(queue, **payload: Any) -> None:
    queue.put({"pid": os.getpid(), **payload})


def _run(queue, name: str, fn) -> None:
    try:
        _report(queue, name=name, ok=True, **(fn() or {}))
    except BaseException as exc:  # noqa: BLE001 - reported to the parent
        _report(queue, name=name, ok=False, error=type(exc).__name__, message=str(exc),
                trace=traceback.format_exc())


def critical_section_worker(root: str, match_id: str, log_path: str, rounds: int, start, queue) -> None:
    """A: enter/exit markers inside the writer lock; overlap would interleave markers from two pids."""
    def body():
        from src.identity.identity_lock import identity_writer_lock
        store = _store(root)
        start.wait(WAIT)
        waits = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            with identity_writer_lock(store, match_id, timeout=WAIT):
                waits.append(time.perf_counter() - t0)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(f"enter {os.getpid()}\n")
                    fh.flush()
                time.sleep(0.02)
                with open(log_path, "a", encoding="utf-8") as fh:
                    fh.write(f"exit {os.getpid()}\n")
                    fh.flush()
        return {"waits": waits}
    _run(queue, "critical_section", body)


def submit_worker(root: str, match_id: str, job_id: str, requests, start, queue, ready=None) -> None:
    """B/C/E: submit review decisions through the production function (``ready`` set once imports finished)."""
    def body():
        from src.identity import submit_identity_decision
        store = _store(root)
        if ready is not None:
            ready.set()
        start.wait(WAIT)
        out = []
        t_call = time.time()
        for req in requests:
            result = submit_identity_decision(match_id, job_id=job_id, store=store, **req)
            out.append({"review_id": result["review_id"], "memory_health": result["identity_memory"]["memory_health"],
                        "memory_revision": result["identity_memory"].get("memory_revision")})
        return {"results": out, "t_call": t_call, "t_done": time.time()}
    _run(queue, "submit", body)


def refresh_worker(root: str, match_id: str, job_id: str, start, queue) -> None:
    """D: refresh identity memory."""
    def body():
        from src.identity.player_memory import PlayerIdentityMemory
        store = _store(root)
        start.wait(WAIT)
        t0 = time.perf_counter()
        result = PlayerIdentityMemory(match_id, store=store).refresh_from_review_history(job_id)
        return {"revision": result["memory_revision"], "path": result["refresh"]["refresh_path"],
                "health": result["memory_health"], "seconds": time.perf_counter() - t0,
                "compute_seconds": result["refresh"].get("refresh_seconds")}
    _run(queue, "refresh", body)


def paused_refresh_worker(root: str, match_id: str, job_id: str, paused, resume, queue) -> None:
    """E: refresh that pauses after computing decisions (lock held) until the parent says resume."""
    def body():
        from src.identity import player_memory as pm
        store = _store(root)
        original = pm.PlayerIdentityMemory._project_decisions

        def pausing(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            paused.set()
            if not resume.wait(WAIT):
                raise TimeoutError("parent never resumed")
            return result
        pm.PlayerIdentityMemory._project_decisions = pausing
        result = pm.refresh_player_memory(store, match_id, job_id, review_id="paused")
        return {"health": result["memory_health"], "revision": result.get("memory_revision")}
    _run(queue, "paused_refresh", body)


def hold_lock_worker(root: str, match_id: str, acquired, release, queue, raise_inside: bool = False) -> None:
    """F/G/H/J/L: hold the match writer lock until released (or killed)."""
    def body():
        from src.identity.identity_lock import identity_writer_lock
        store = _store(root)
        try:
            with identity_writer_lock(store, match_id, timeout=WAIT):
                acquired.set()
                if raise_inside:
                    raise RuntimeError("simulated failure inside the critical section")
                if not release.wait(WAIT):
                    raise TimeoutError("parent never released")
        except RuntimeError as exc:
            if not raise_inside:
                raise
            return {"raised": str(exc)}
        return {}
    _run(queue, "hold", body)


def try_lock_worker(root: str, match_id: str, timeout: float, queue) -> None:
    """Acquire the writer lock from a fresh process with a bounded timeout."""
    def body():
        from src.identity.identity_lock import identity_writer_lock
        store = _store(root)
        t0 = time.perf_counter()
        with identity_writer_lock(store, match_id, timeout=timeout):
            pass
        return {"seconds": time.perf_counter() - t0}
    _run(queue, "try_lock", body)


def crash_during_publication_worker(root: str, match_id: str, job_id: str, crash_on: str, queue) -> None:
    """K: hard-exit the process (no cleanup, no marker) while publishing memory."""
    from src.identity import player_memory as pm
    store = _store(root)
    original = pm.atomic_write

    def crashing(path, data):
        if Path(path).name == crash_on:
            _report(queue, name="crash", ok=True, crashing_on=crash_on)
            time.sleep(0.2)  # let the queue feeder flush
            os._exit(17)
        return original(path, data)
    pm.atomic_write = crashing
    pm.PlayerIdentityMemory(match_id, store=store).refresh_from_review_history(job_id)
    _report(queue, name="crash", ok=False, message="publication completed without reaching the crash point")


def timed_lock_worker(root: str, match_id: str, rounds: int, queue) -> None:
    """Benchmark: uncontended acquire/release cost in a fresh process."""
    def body():
        from src.identity.identity_lock import identity_writer_lock
        store = _store(root)
        samples = []
        for _ in range(rounds):
            t0 = time.perf_counter()
            with identity_writer_lock(store, match_id, timeout=WAIT):
                pass
            samples.append(time.perf_counter() - t0)
        return {"samples": samples}
    _run(queue, "timed", body)

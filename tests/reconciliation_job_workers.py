"""Spawn-safe child-process entry points for tests/test_reconciliation_jobs.py."""

from __future__ import annotations

import os
import time
import traceback
from typing import Any

WAIT = 120.0


def _report(queue, **payload: Any) -> None:
    queue.put({"pid": os.getpid(), **payload})


def pausing_reconciliation_worker(store_root: str, match_id: str, job_id: str, paused, queue) -> None:
    """A real reconciliation worker that pauses mid-computation (after the memory snapshot, before candidate
    generation) while owning the job; the parent kills it or inspects state."""
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        import src.identity.reconciliation as recon
        from src.identity.generation_worker import run_job

        original = recon.ShadowReconciliationService._build_genuine_retention

        def pausing(*args, **kwargs):
            result = original(*args, **kwargs)
            paused.set()
            time.sleep(WAIT * 10)
            return result
        recon.ShadowReconciliationService._build_genuine_retention = staticmethod(pausing)
        _report(queue, name="pausing", code=run_job(store_root, match_id, job_id))
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="pausing", error=repr(exc), trace=traceback.format_exc())


def worker(store_root: str, match_id: str, job_id: str, queue) -> None:
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        from src.identity.generation_worker import run_job

        _report(queue, name="worker", code=run_job(store_root, match_id, job_id))
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="worker", error=repr(exc), trace=traceback.format_exc())


def submit_worker(store_root: str, match_id: str, source_job_id: str, mode: str, start, queue) -> None:
    try:
        os.environ["SPORTSALGO_DATA_ROOT"] = store_root
        from src.identity import reconciliation_jobs as rj
        from src.storage import LocalStorageService

        store = LocalStorageService(store_root)
        start.wait(WAIT)
        code, body = rj.submit(store, match_id, source_job_id, rj.ReconciliationJobRequest(reconciliation_mode=mode))
        _report(queue, name="submit", code=code, job_id=body["identity_job_id"], outcome=body["outcome"])
    except BaseException as exc:  # noqa: BLE001
        _report(queue, name="submit", error=repr(exc), trace=traceback.format_exc())

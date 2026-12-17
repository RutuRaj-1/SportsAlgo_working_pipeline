"""Identity job worker process (Phase 3 Task 3.1 generation; Phase 3C reconciliation).

``python -m src.identity.generation_worker --store-root R --match-id M --job-id igj_...``

The worker owns its job only while it holds the job's OS ownership lock, and it is the only writer of the job
record while running. It verifies the submission fingerprint, waits (bounded) for the match generation lock and
the host GPU slot, runs the unchanged ``run_identity_generation`` with work-based progress reporting and
per-tracklet resumable evidence checkpoints, and marks the job COMPLETED only after the evidence manifest,
identity index and a READY identity-memory refresh exist. Exit codes: 0 completed or nothing to do, 1 failed,
3 another live worker owns the job.
"""

from __future__ import annotations

import argparse
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
)
from src.storage.process_lock import (
    StorageLockTimeoutError,
    gpu_wait_seconds,
    gpu_worker_lock_path,
    interprocess_lock,
    interprocess_lock_waiting,
)
from src.storage.schemas import JobStatus

from . import generation_jobs as gj
from .identity_lock import GENERATION_LOCK_NAME, identity_lock_path

EXIT_COMPLETED, EXIT_FAILED, EXIT_OWNED = 0, 1, 3
OWNERSHIP_TIMEOUT_SECONDS = 10.0
PERMANENT_ERRORS = (StorageValidationError, StorageNotFoundError, ValueError)


class ProgressReporter:
    """Work-based, monotonic progress for one attempt; bounded events (stage changes + <= ~20 tracklet steps)."""

    def __init__(self, store: LocalStorageService, match_id: str, job_id: str, attempt: int,
                 stages: Optional[Dict[str, Any]] = None) -> None:
        self.store, self.match_id, self.job_id, self.attempt = store, match_id, job_id, attempt
        self.stages = stages or gj.STAGES
        self.pct = 0
        self.stage: Optional[str] = None

    def __call__(self, stage: str, completed: int, total: int, detail: Optional[Dict[str, Any]] = None) -> None:
        low, high, label = self.stages[stage]
        fraction = (completed / total) if total else 1.0
        pct = max(self.pct, int(low + (high - low) * min(max(fraction, 0.0), 1.0)))
        changed = stage != self.stage
        if changed or pct != self.pct:
            gj.update_job(self.store, self.match_id, self.job_id, status=JobStatus.RUNNING,
                          current_stage=label, progress_pct=pct)
        gj.append_event(self.store, self.match_id, self.job_id, "stage_started" if changed else "progress",
                        JobStatus.RUNNING, label, {"stage": stage, "completed": completed, "total": total,
                                                   "progress_pct": pct, "attempt": self.attempt, **(detail or {})})
        self.stage, self.pct = stage, pct

    def waiting(self, label: str):
        def on_wait(waited: float, first: bool) -> None:
            if first:
                gj.update_job(self.store, self.match_id, self.job_id, status=JobStatus.RUNNING, current_stage=label)
                gj.append_event(self.store, self.match_id, self.job_id, "waiting_for_resource", JobStatus.RUNNING,
                                label, {"attempt": self.attempt})
        return on_wait


def _fail(store, match_id, job_id, execution, message: str, *, recoverable: bool, stage: str) -> int:
    execution["recoverable"] = recoverable
    execution["history"].append({"attempt": execution["attempt"], "outcome": "FAILED", "at": _utc_now(),
                                 "worker_pid": os.getpid(), "recoverable": recoverable})
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.FAILED, current_stage=stage,
                  completed_at=_utc_now(), error_message=message)
    gj.append_event(store, match_id, job_id, "pipeline_failed", JobStatus.FAILED, message,
                    {"attempt": execution["attempt"], "recoverable": recoverable})
    return EXIT_FAILED


def _result_summary(store: LocalStorageService, match_id: str, source: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """Compact, client-compatible result: same ``manifest`` / ``tracklets_index.tracklet_count`` keys the
    synchronous response exposed, plus the published evidence-manifest hash."""
    from .evidence_contracts import EVIDENCE_MANIFEST
    from .evidence_provenance import artifact_hash

    index = result.get("tracklets_index") or {}
    output = store.get_job_output_dir(match_id, source)
    return {
        "manifest": result["manifest"],
        "tracklets_index": {"tracklet_count": index.get("tracklet_count")},
        "candidates_summary": {key: value for key, value in (result.get("candidates_summary") or {}).items()
                               if not isinstance(value, (list, dict))},
        "identity_memory": result.get("identity_memory"),
        "evidence": result["manifest"].get("evidence_sampling"),
        "evidence_manifest": EVIDENCE_MANIFEST,
        "evidence_manifest_sha256": artifact_hash(output / EVIDENCE_MANIFEST),
    }


def _execute(store: LocalStorageService, match_id: str, job_id: str) -> int:
    job = gj.read_job(store, match_id, job_id)
    if job.status not in gj.ACTIVE:
        return EXIT_COMPLETED
    execution = gj.read_execution(store, match_id, job_id)
    execution.setdefault("history", [])
    execution["attempt"] = int(execution.get("attempt", 0)) + 1
    execution.update(worker_pid=os.getpid(), worker_host=socket.gethostname(), attempt_started_at=_utc_now(),
                     recoverable=None)
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.RUNNING, progress_pct=0,
                  started_at=job.started_at or _utc_now(), current_stage="Worker started", error_message=None)
    gj.append_event(store, match_id, job_id, "worker_started", JobStatus.RUNNING,
                    f"Identity {job.job_type} worker started (attempt {execution['attempt']}).",
                    {"attempt": execution["attempt"], "worker_pid": os.getpid(), "job_type": job.job_type})
    if job.job_type == "reconciliation":
        from .reconciliation_jobs import RECONCILIATION_STAGES, execute_reconciliation

        report = ProgressReporter(store, match_id, job_id, execution["attempt"], RECONCILIATION_STAGES)
        return execute_reconciliation(store, match_id, job_id, job, execution, report)
    if job.job_type == "video_render":   # Phase 8B (render lane)
        from .video_outputs import RENDER_STAGES, execute_render

        report = ProgressReporter(store, match_id, job_id, execution["attempt"], RENDER_STAGES)
        return execute_render(store, match_id, job_id, job, execution, report)
    if job.job_type == "grouping_proposals":   # Phase 7B (CPU lane)
        from .grouping_jobs import GROUPING_STAGES, execute_grouping

        report = ProgressReporter(store, match_id, job_id, execution["attempt"], GROUPING_STAGES)
        return execute_grouping(store, match_id, job_id, job, execution, report)
    report = ProgressReporter(store, match_id, job_id, execution["attempt"])

    config = gj.IdentityGenerationConfig.model_validate(job.configuration["request"])
    source = job.configuration["source_job_id"]
    try:
        key, _ = gj.submission_fingerprint(store, match_id, source, config)
    except PERMANENT_ERRORS as exc:
        return _fail(store, match_id, job_id, execution, f"Source validation failed: {exc}",
                     recoverable=False, stage="Failed (source validation)")
    if key != job.configuration["submission_fingerprint"]:
        return _fail(store, match_id, job_id, execution,
                     "SOURCE_CHANGED: the CV job artifacts, video, roster, references or request changed since this "
                     "job was submitted. Submit identity generation again; a new job will be created.",
                     recoverable=False, stage="Failed (sources changed)")

    from .workflow import run_identity_generation

    try:
        with interprocess_lock_waiting(identity_lock_path(store, match_id, GENERATION_LOCK_NAME),
                                       label=f"identity generation ({match_id})", max_wait=gpu_wait_seconds(),
                                       on_wait=report.waiting("Waiting for identity generation slot (match busy)")):
            with interprocess_lock_waiting(gpu_worker_lock_path(store), label="GPU worker slot",
                                           max_wait=gpu_wait_seconds(),
                                           on_wait=report.waiting("Waiting for GPU worker slot")):
                result = run_identity_generation(
                    match_id, source, store=store, extract_crops=config.extract_crops,
                    max_crops_per_track=config.max_crops_per_track,
                    min_appearance_similarity=config.min_appearance_similarity, progress=report)
    except StorageLockTimeoutError as exc:
        return _fail(store, match_id, job_id, execution, f"Resource wait timed out: {exc}", recoverable=True,
                     stage="Failed (resource wait timeout)")
    except PERMANENT_ERRORS as exc:
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=False,
                     stage="Failed (validation)")
    except StorageConflictError as exc:
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=True,
                     stage="Failed (conflict)")
    except Exception as exc:  # noqa: BLE001 - persisted as an explicit, recoverable failure
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=True,
                     stage="Failed")

    summary = _result_summary(store, match_id, source, result)
    memory = result.get("identity_memory") or {}
    summary["memory_health"] = memory.get("memory_health")
    summary["completed_attempt"] = execution["attempt"]
    store._atomic_write_json(gj.job_dir(store, match_id, job_id) / "result.json", summary)
    if memory.get("memory_health") != "READY":
        return _fail(store, match_id, job_id, execution,
                     "Evidence and identity index were published, but the identity-memory refresh did not reach "
                     f"READY (memory_health={memory.get('memory_health')}). The job is not complete; resubmit "
                     "or rebuild identity memory.", recoverable=True, stage="Failed (memory refresh)")
    execution["recoverable"] = None
    execution["history"].append({"attempt": execution["attempt"], "outcome": "COMPLETED", "at": _utc_now(),
                                 "worker_pid": os.getpid()})
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.COMPLETED, progress_pct=100, current_stage="Completed",
                  completed_at=_utc_now(), error_message=None)
    gj.append_event(store, match_id, job_id, "pipeline_completed", JobStatus.COMPLETED,
                    "Identity evidence generation completed; evidence, index and identity memory are published.",
                    {"attempt": execution["attempt"], "memory_revision": memory.get("memory_revision")})
    return EXIT_COMPLETED


def run_job(store_root: str | Path, match_id: str, job_id: str) -> int:
    store = LocalStorageService(store_root)
    try:
        with interprocess_lock(gj.ownership_lock_path(store, match_id, job_id), timeout=OWNERSHIP_TIMEOUT_SECONDS,
                               label="identity job ownership"):
            return _execute(store, match_id, job_id)
    except StorageLockTimeoutError:
        return EXIT_OWNED


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store-root", required=True)
    parser.add_argument("--match-id", required=True)
    parser.add_argument("--job-id", required=True)
    args = parser.parse_args(argv)
    os.environ["SPORTSALGO_DATA_ROOT"] = args.store_root
    return run_job(args.store_root, args.match_id, args.job_id)


if __name__ == "__main__":
    sys.exit(main())

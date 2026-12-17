"""Phase 7B: grouping proposals as a persistent background identity job (prefix ``ipg_``, CPU lane).

Reuses the identity job store, dispatcher, worker process, ownership lock and startup recovery of
``generation_jobs`` / ``generation_worker`` (like reconciliation jobs). A job is an execution; the ``gpr_…``
proposal run is the deterministic result (run ID = digest of its semantic inputs), so a duplicate submission is
deduplicated against an active job and an identical completed job is reused while its run still verifies.
Proposal generation never writes review history, canonical projections, memory or galleries.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from src.storage.local_store import (LocalStorageService, StorageConflictError, StorageNotFoundError,
                                     StorageValidationError, _utc_now)
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock
from src.storage.schemas import JobManifest, JobStatus

from . import generation_jobs as gj
from .grouping import GroupingConfig, GroupingProposalService
from .multicue import CueWeights, HistoricalRetrievalConfig
from .identity_lock import identity_lock_path

JOB_TYPE = "grouping_proposals"
JOB_PREFIX = "ipg_"
SCHEMA_VERSION = "1.0.0"

GROUPING_STAGES: Dict[str, Tuple[int, int, str]] = {
    "inputs": (0, 30, "Verifying reconciliation run, Stage 9 observations and dependencies"),
    "grouping": (30, 90, "Assigning, validating and abstaining"),
    "publication": (90, 99, "Publishing proposal run"),
}


class GroupingJobRequest(BaseModel):
    mode: Literal["UNASSISTED", "ASSISTED"] = "UNASSISTED"
    profile: Literal["CONSERVATIVE", "EXPLORATORY", "CUSTOM"] = "CONSERVATIVE"
    configuration: Optional[GroupingConfig] = None     # required for CUSTOM, ignored otherwise
    reconciliation_run_id: Optional[str] = Field(None, max_length=128)
    # Phase 8A (additive, explicit opt-in; defaults reproduce the appearance-only baseline exactly)
    cue_profile: Literal["LEGACY_APPEARANCE_ONLY", "MULTICUE_EXPERIMENTAL_V1"] = "LEGACY_APPEARANCE_ONLY"
    cue_weights: Optional[CueWeights] = None
    historical_retrieval: Optional[HistoricalRetrievalConfig] = None

    def config(self) -> GroupingConfig:
        if self.profile == "CUSTOM":
            if self.configuration is None:
                raise StorageValidationError("profile CUSTOM requires a configuration.")
            base = self.configuration.model_copy(update={"profile": "CUSTOM"})
        else:
            base = GroupingConfig.for_profile(self.profile)
        historical = bool(self.historical_retrieval and self.historical_retrieval.enabled)
        if self.cue_profile == "LEGACY_APPEARANCE_ONLY" and not historical:
            return base
        return base.with_multicue(historical=historical, cue_profile=self.cue_profile, weights=self.cue_weights,
                                  historical_config=self.historical_retrieval if historical else None)


def _validate(store: LocalStorageService, match_id: str, source: str) -> None:
    store.get_match(match_id)
    job = store.get_job(source, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis" or job.get("status") != JobStatus.COMPLETED.value:
        raise StorageConflictError("Grouping proposals require a completed CV tracking job.")


def _fingerprint(store, match_id, source, request: GroupingJobRequest, run_id: str) -> str:
    audit = store.safe_resolve(f"matches/{match_id}/reviews/audit_history.jsonl")
    from .evidence_provenance import artifact_hash

    payload = {"schema_version": SCHEMA_VERSION, "operation": JOB_TYPE, "match_id": match_id, "source_job_id": source,
               "mode": request.mode, "config": request.config().semantic_dump(),
               "reconciliation_run_id": run_id,
               # ASSISTED proposals depend on review history; UNASSISTED ones never read it.
               "review_log_sha256": artifact_hash(audit) if request.mode == "ASSISTED" else None}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def submit(store: LocalStorageService, match_id: str, source: str, request: GroupingJobRequest, *,
           enqueue: Optional[Callable] = None) -> Tuple[int, Dict[str, Any]]:
    """202 CREATED / DEDUPLICATED / RESUMED, 200 REUSED_COMPLETED (identical completed job, run still verifies)."""
    _validate(store, match_id, source)
    request.config()   # validate CUSTOM
    service = GroupingProposalService(match_id, store=store)
    run_id = service.resolve_run(source, request.mode, request.reconciliation_run_id)
    if request.mode == "UNASSISTED":
        _require_review_free_run(store, match_id, run_id)
    key = _fingerprint(store, match_id, source, request, run_id)
    base = JOB_PREFIX + key[:20]
    should_enqueue = False
    with interprocess_lock(identity_lock_path(store, match_id, "identity_job_submit"), timeout=10.0,
                           label=f"identity job submission ({match_id})"):
        existing = _jobs_with_base(store, match_id, base)
        active = [job for job in existing if job.status in gj.ACTIVE]
        completed = [job for job in existing if job.status == JobStatus.COMPLETED]
        if active:
            job_id, outcome = active[-1].job_id, "DEDUPLICATED"
        elif completed and _run_still_valid(service, store, match_id, completed[-1]):
            job_id, outcome = completed[-1].job_id, "REUSED_COMPLETED"
        elif existing and existing[-1].status in {JobStatus.FAILED, JobStatus.CANCELLED}:
            job_id, outcome = existing[-1].job_id, "RESUMED"
            try:
                with interprocess_lock(gj.ownership_lock_path(store, match_id, job_id), timeout=0.0,
                                       label="identity job ownership"):
                    gj._requeue(store, match_id, job_id, reason="resubmitted; recomputing from verified inputs",
                                event_type="job_requeued", automatic=False)
            except StorageLockTimeoutError:
                raise StorageConflictError("Grouping job is busy; retry shortly.") from None
            should_enqueue = True
        else:
            job_id = base if not existing else f"{base}_{uuid.uuid4().hex[:8]}"
            outcome, should_enqueue = "CREATED", True
            _create(store, match_id, job_id, source, request, key, run_id)
    if should_enqueue and enqueue is not None:
        enqueue(store.root, match_id, job_id)
    body = gj.job_status(store, match_id, job_id, event_limit=10)
    body.update(outcome=outcome, deduplicated=outcome == "DEDUPLICATED", reused_completed=outcome == "REUSED_COMPLETED")
    return (200 if outcome == "REUSED_COMPLETED" else 202), body


def _require_review_free_run(store: LocalStorageService, match_id: str, run_id: str) -> None:
    """Cheap submission-time check (manifest only); the worker re-checks every candidate."""
    from .grouping import EMPTY_DECISION_STATE_REVISION

    path = store.safe_resolve(f"matches/{match_id}/identity_reconciliation/runs/{store.validate_identifier(run_id, 'run_id')}"
                              "/manifest.json")
    if not path.is_file():
        raise StorageNotFoundError(f"Reconciliation run '{run_id}' not found.")
    if json.loads(path.read_bytes()).get("decision_state_revision") != EMPTY_DECISION_STATE_REVISION:
        raise StorageValidationError(
            "UNASSISTED_REQUIRES_REVIEW_FREE_RUN: the selected reconciliation run was built with human decisions. "
            "Pass the reconciliation_run_id of a review-free run, or use ASSISTED mode.")


def _jobs_with_base(store, match_id, base):
    root = gj.jobs_root(store, match_id)
    if not root.is_dir():
        return []
    found = [gj.read_job(store, match_id, folder.name) for folder in sorted(root.iterdir())
             if (folder.name == base or folder.name.startswith(base + "_")) and (folder / "job.json").is_file()]
    return sorted(found, key=lambda job: job.created_at)


def _run_still_valid(service: GroupingProposalService, store, match_id, job: JobManifest) -> bool:
    result = gj._read_json(gj.job_dir(store, match_id, job.job_id) / "result.json") or {}
    run_id = result.get("proposal_run_id")
    if not run_id:
        return False
    try:
        return service.freshness(run_id)["status"] == "CURRENT"
    except (StorageConflictError, StorageNotFoundError, StorageValidationError, OSError, ValueError):
        return False


def _create(store, match_id, job_id, source, request: GroupingJobRequest, key: str, run_id: str) -> None:
    folder = gj.job_dir(store, match_id, job_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    now = _utc_now()
    job = JobManifest(
        job_id=job_id, match_id=match_id, created_at=now, updated_at=now, started_at=None, job_type=JOB_TYPE,
        pipeline_id=JOB_TYPE, pipeline_name="Shadow identity grouping proposals",
        configuration={"source_job_id": source, "request": request.model_dump(mode="json"),
                       "grouping_config": request.config().semantic_dump(),
                       "reconciliation_run_id": run_id, "submission_fingerprint": key,
                       "operation": JOB_TYPE, "schema_version": SCHEMA_VERSION},
        input_assets={"source_cv_job_id": source}, status=JobStatus.QUEUED, progress_pct=0,
        current_stage="Queued (waiting for worker)",
        output_dir_rel=store._to_store_rel(store.get_job_output_dir(match_id, source)),
    )
    gj.write_execution(store, match_id, job_id, {"attempt": 0, "automatic_recoveries": 0, "history": []})
    gj._write_job(store, match_id, job)
    gj.append_event(store, match_id, job_id, "job_created", JobStatus.QUEUED,
                    f"Grouping proposal job {job_id} accepted for CV job {source} ({request.mode}).",
                    {"submission_fingerprint": key, "reconciliation_run_id": run_id})


def execute_grouping(store, match_id, job_id, job, execution, report) -> int:
    from .generation_worker import EXIT_COMPLETED, _fail

    source = job.configuration["source_job_id"]
    request = GroupingJobRequest.model_validate(job.configuration["request"])
    run_id = job.configuration["reconciliation_run_id"]
    service = GroupingProposalService(match_id, store=store)
    try:
        result = service.generate(source, mode=request.mode, config=request.config(), reconciliation_run_id=run_id,
                                  progress=report)
    except StorageLockTimeoutError as exc:
        return _fail(store, match_id, job_id, execution, f"LOCK_CONTENTION: {exc}", recoverable=True,
                     stage="Failed (lock contention)")
    except StorageConflictError as exc:
        return _fail(store, match_id, job_id, execution, f"STALE_OR_CONFLICT: {exc}", recoverable=True,
                     stage="Failed (inputs changed or not current)")
    except (StorageValidationError, StorageNotFoundError, ValueError) as exc:
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=False,
                     stage="Failed (validation)")
    except Exception as exc:  # noqa: BLE001 - persisted as an explicit recoverable failure
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=True, stage="Failed")
    report("publication", 1, 1, None)
    try:
        verified = service.load_run(result["proposal_run_id"])   # checksum-verified re-read
    except Exception as exc:  # noqa: BLE001
        return _fail(store, match_id, job_id, execution, f"PUBLICATION_INVALID: {exc}", recoverable=True,
                     stage="Failed (publication invalid)")
    summary = {"ok": True, "proposal_run_id": result["proposal_run_id"], "idempotent_reuse": result["idempotent_reuse"],
               "mode": request.mode, "reconciliation_run_id": run_id, "summary": verified["manifest"]["summary"],
               "content_sha256": verified["manifest"]["content_sha256"], "completed_attempt": execution["attempt"]}
    store._atomic_write_json(gj.job_dir(store, match_id, job_id) / "result.json", summary)
    execution["recoverable"] = None
    execution["history"].append({"attempt": execution["attempt"], "outcome": "COMPLETED", "at": _utc_now(),
                                 "worker_pid": os.getpid()})
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.COMPLETED, progress_pct=100, current_stage="Completed",
                  completed_at=_utc_now(), error_message=None)
    gj.append_event(store, match_id, job_id, "pipeline_completed", JobStatus.COMPLETED,
                    f"Grouping proposal run {result['proposal_run_id']} published and verified.",
                    {"attempt": execution["attempt"], "proposal_run_id": result["proposal_run_id"]})
    return EXIT_COMPLETED


__all__ = ["GROUPING_STAGES", "GroupingJobRequest", "JOB_PREFIX", "JOB_TYPE", "execute_grouping", "submit"]

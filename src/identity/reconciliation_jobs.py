"""Reconciliation as a persistent background identity job (Phase 3C, remaining part of D7).

Reuses the Task 3.1 job store, dispatcher, worker process, ownership lock and recovery
(``generation_jobs`` / ``generation_worker``); reconciliation jobs use the ``irj_`` prefix and the CPU lane.

Two different identities:
* the **execution job** (``irj_…``): attempts, progress, ownership, recovery, errors;
* the **reconciliation run** (``recon_…``): the deterministic result, computed exactly as before by
  ``ShadowReconciliationService.generate_tracklet_candidates`` (run ID, artifacts, idempotent reuse unchanged).

The job ID is a digest of the request and the cheap dependency state seen at submission (active memory revision
from the pointer, evidence-manifest SHA, review-log SHA, algorithm version), so a changed dependency or
configuration yields a new, distinguishable job while an identical request reuses the active or completed one.

Prerequisites. Submission performs structural checks only (no video or artifact hashing): source job completed,
evidence manifest present and schema-valid, memory pointer/manifest/marker consistent and compatible with the job.
The worker performs the full checks (memory READY with source hashing, evidence not stale, feature space) and the
reconciliation's own validation, then publishes under the writer lock after revalidating memory revision and
evidence hash (Task 3.3). Failures carry explicit codes (``PREREQUISITE_CODES``). ``ensure_prerequisites`` is the
explicit, opt-in combined workflow: submit/reuse evidence generation, wait for it, refresh memory, reconcile.
Reconciliation is CPU-only (no torch), so it does not take the host GPU slot; the dispatcher's CPU lane runs at
most one reconciliation worker at a time.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from typing import Any, Callable, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
)
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock
from src.storage.schemas import JobManifest, JobStatus

from . import generation_jobs as gj
from .evidence_contracts import EVIDENCE_MANIFEST, EvidenceManifest
from .evidence_provenance import artifact_hash
from .identity_lock import identity_lock_path

JOB_TYPE = "reconciliation"
SCHEMA_VERSION = "1.0.0"
DEFAULT_DEPENDENCY_WAIT_SECONDS = 6 * 3600.0

PREREQUISITE_CODES = {
    "EVIDENCE_NOT_INITIALIZED": "No evidence manifest exists for this CV job; run identity generation.",
    "EVIDENCE_GENERATION_PENDING": "Evidence generation for this CV job is queued or running.",
    "EVIDENCE_GENERATION_FAILED": "The latest evidence generation for this CV job failed.",
    "EVIDENCE_STALE": "The evidence manifest no longer matches the video / Stage 9 / Stage 2b provenance.",
    "EVIDENCE_CORRUPT": "The evidence manifest is unreadable or fails validation.",
    "MEMORY_UNINITIALIZED": "Identity memory has not been built.",
    "MEMORY_NEEDS_REBUILD": "Identity memory requires a rebuild.",
    "MEMORY_STALE": "Identity memory is stale relative to its sources or review history.",
    "MEMORY_CORRUPT": "Identity memory failed integrity verification.",
    "MEMORY_INCOMPATIBLE_JOB": "The CV job does not share the active memory's feature space or source video.",
    "UNSUPPORTED_SOURCE_CONFIGURATION": "The CV job's feature space is unverified or incompatible.",
}

# Work-based bands. candidate_generation covers, per source tracklet, retrieval from rolling memory and the
# gallery, appearance comparison and ranking, and temporal / cannot-link / decision constraint evaluation (they
# are interleaved in the unchanged algorithm, so they are reported together, by completed source tracklets).
RECONCILIATION_STAGES: Dict[str, Tuple[int, int, str]] = {
    "prerequisites": (0, 2, "Checking evidence and memory prerequisites"),
    "source_verification": (2, 5, "Verifying sources and evidence"),
    "memory_verification": (5, 8, "Verifying identity memory revision"),
    "candidate_retrieval": (8, 15, "Loading verified features and tracklet spans"),
    "candidate_generation": (15, 85, "Retrieving, comparing, ranking and constraining candidates"),
    "result_validation": (85, 90, "Validating results"),
    "artifact_publication": (90, 99, "Publishing reconciliation run"),
}


class ReconciliationJobRequest(BaseModel):
    reconciliation_mode: Literal["CAUSAL", "RETROSPECTIVE"] = "CAUSAL"
    as_of_timestamp: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    max_short_window_seconds: Optional[float] = Field(None, gt=0.0, le=600.0, allow_inf_nan=False)
    top_k: int = Field(5, ge=1, le=25)
    tracklet_id: Optional[str] = None
    force_rebuild: bool = False
    ensure_prerequisites: bool = False

    def to_config(self):
        from .reconciliation import ReconciliationConfig

        return ReconciliationConfig(
            reconciliation_mode=self.reconciliation_mode, as_of_timestamp=self.as_of_timestamp,
            max_short_window_seconds=self.max_short_window_seconds, top_k=self.top_k,
            target_tracklet_ids=[self.tracklet_id] if self.tracklet_id else None, force_rebuild=self.force_rebuild)


class PrerequisiteError(StorageConflictError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {PREREQUISITE_CODES[code]}" + (f" {detail}" if detail else ""))
        self.code = code


# ---------------------------------------------------------------------------------------------------------------
# Prerequisites
# ---------------------------------------------------------------------------------------------------------------
def _validate_source_job(store: LocalStorageService, match_id: str, source: str) -> None:
    store.get_match(match_id)
    job = store.get_job(source, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis":
        raise StorageValidationError(f"Job '{source}' is an input_analysis job, not a CV tracking job.")
    if job.get("status") != JobStatus.COMPLETED.value:
        raise StorageConflictError("Reconciliation requires a completed CV job.")


def latest_generation_job(store: LocalStorageService, match_id: str, source: str) -> Optional[Dict[str, Any]]:
    jobs = [item for item in gj.list_jobs(store, match_id)
            if item["job_type"] == gj.JOB_TYPE and item.get("source_job_id") == source]
    return jobs[-1] if jobs else None


def _evidence_structural(store: LocalStorageService, match_id: str, source: str) -> str:
    path = store.get_job_output_dir(match_id, source) / EVIDENCE_MANIFEST
    if not path.is_file():
        generation = latest_generation_job(store, match_id, source)
        if generation and generation["status"] in {JobStatus.QUEUED.value, JobStatus.RUNNING.value}:
            raise PrerequisiteError("EVIDENCE_GENERATION_PENDING", generation["identity_job_id"])
        if generation and generation["status"] in {JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
            raise PrerequisiteError("EVIDENCE_GENERATION_FAILED",
                                    f"{generation['identity_job_id']}: {generation.get('error_message')}")
        raise PrerequisiteError("EVIDENCE_NOT_INITIALIZED")
    data = path.read_bytes()
    try:
        manifest = EvidenceManifest.model_validate_json(data)
    except ValueError:
        raise PrerequisiteError("EVIDENCE_CORRUPT") from None
    if manifest.match_id != match_id or manifest.job_id != source:
        raise PrerequisiteError("EVIDENCE_CORRUPT", "manifest belongs to another match or job")
    return hashlib.sha256(data).hexdigest()


def _memory_structural(store: LocalStorageService, match_id: str, source: str) -> Dict[str, Any]:
    from .player_memory import PlayerIdentityMemory, decision_state_revision

    memory = PlayerIdentityMemory(match_id, store=store)
    marker = memory.root / "rebuild_needed.json"
    if not memory.active.is_file():
        raise PrerequisiteError("MEMORY_NEEDS_REBUILD" if marker.exists() else "MEMORY_UNINITIALIZED")
    try:
        pointer = json.loads(memory.active.read_bytes())
        manifest = memory._load_manifest(memory._directory(pointer["memory_scope_id"]))
        marker_revision = json.loads(marker.read_bytes()).get("revision") if marker.is_file() else None
    except (OSError, KeyError, ValueError, StorageConflictError):
        raise PrerequisiteError("MEMORY_CORRUPT") from None
    if not manifest or pointer["memory_revision"] != manifest["memory_revision"]:
        raise PrerequisiteError("MEMORY_NEEDS_REBUILD")
    if marker.is_file() and marker_revision != manifest["memory_revision"]:
        raise PrerequisiteError("MEMORY_NEEDS_REBUILD")
    if source not in manifest.get("compatible_job_ids", []):
        raise PrerequisiteError("MEMORY_INCOMPATIBLE_JOB")
    return {"memory_revision": manifest["memory_revision"], "decision_state_revision": decision_state_revision(manifest)}


def structural_prerequisites(store: LocalStorageService, match_id: str, source: str) -> Dict[str, Any]:
    """Cheap submission-time checks (no video / artifact hashing). Raises PrerequisiteError."""
    evidence_sha = _evidence_structural(store, match_id, source)
    return {"evidence_manifest_sha256": evidence_sha, **_memory_structural(store, match_id, source)}


def full_prerequisites(store: LocalStorageService, match_id: str, source: str) -> Dict[str, Any]:
    """Worker-time verification with source hashing. Raises PrerequisiteError."""
    from .evidence_access import load_evidence, output_directory
    from .memory_sources import feature_space
    from .player_memory import PlayerIdentityMemory

    state = structural_prerequisites(store, match_id, source)
    # Evidence first: stale evidence always also makes memory stale (memory hashes the same sources), and the
    # evidence is the root cause to report.
    try:
        evidence, stale = load_evidence(store, match_id, source, "samples")
    except (StorageConflictError, StorageValidationError):
        raise PrerequisiteError("EVIDENCE_CORRUPT") from None
    if evidence is None:
        raise PrerequisiteError("EVIDENCE_NOT_INITIALIZED")
    if stale:
        raise PrerequisiteError("EVIDENCE_STALE")
    manifest, health = PlayerIdentityMemory(match_id, store=store)._load()
    if health != "READY":
        raise PrerequisiteError({"STALE": "MEMORY_STALE", "CORRUPT": "MEMORY_CORRUPT",
                                 "UNINITIALIZED": "MEMORY_UNINITIALIZED"}.get(health, "MEMORY_NEEDS_REBUILD"))
    space = feature_space(output_directory(store, match_id, source), evidence)
    if space is None or space != manifest.get("feature_space"):
        raise PrerequisiteError("UNSUPPORTED_SOURCE_CONFIGURATION")
    return state


# ---------------------------------------------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------------------------------------------
def _fingerprint(store, match_id, source, request: ReconciliationJobRequest, state: Dict[str, Any]) -> str:
    from .reconciliation import RECONCILIATION_ALGORITHM_VERSION

    audit = store.safe_resolve(f"matches/{match_id}/reviews/audit_history.jsonl")
    payload = {
        "schema_version": SCHEMA_VERSION, "operation": JOB_TYPE, "match_id": match_id, "source_job_id": source,
        "request": request.model_dump(mode="json", exclude={"force_rebuild"}),
        "algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
        "evidence_manifest_sha256": state.get("evidence_manifest_sha256"),
        "memory_revision": state.get("memory_revision"),
        "review_log_sha256": artifact_hash(audit),
        "dependency_job_id": state.get("dependency_job_id"),
        # Phase 3D: roster / reference / video changes invalidate memory without moving its pointer until a
        # refresh, so they must also produce a new execution rather than reuse of a completed one.
        **gj.match_source_digest(store, match_id),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _jobs_with_base(store, match_id, base: str):
    root = gj.jobs_root(store, match_id)
    if not root.is_dir():
        return []
    found = []
    for folder in sorted(root.iterdir()):
        if folder.name == base or folder.name.startswith(base + "_"):
            if (folder / "job.json").is_file():
                found.append(gj.read_job(store, match_id, folder.name))
    return sorted(found, key=lambda job: job.created_at)


def submit(store: LocalStorageService, match_id: str, source: str, request: ReconciliationJobRequest, *,
           enqueue: Optional[Callable] = None) -> Tuple[int, Dict[str, Any]]:
    """Validate, create or reuse a persistent reconciliation job and enqueue it.

    202 ``CREATED`` / ``DEDUPLICATED`` (identical active job) / ``RESUMED`` (identical failed job re-run from verified
    inputs); 200 ``REUSED_COMPLETED`` (identical completed job whose run bundle still exists). ``force_rebuild``
    never reuses a completed job but still deduplicates against an identical active one.
    """
    _validate_source_job(store, match_id, source)
    if request.tracklet_id:
        store.validate_identifier(request.tracklet_id, "tracklet_id")
    dependency_job_id = None
    try:
        state = structural_prerequisites(store, match_id, source)
    except PrerequisiteError as exc:
        if not request.ensure_prerequisites:
            raise
        state = {}
        if exc.code.startswith("EVIDENCE_"):
            _, body = gj.submit(store, match_id, gj.IdentityGenerationConfig(job_id=source), enqueue=enqueue)
            dependency_job_id = body["identity_generation_job_id"]
            state["dependency_job_id"] = dependency_job_id
    key = _fingerprint(store, match_id, source, request, state)
    base = "irj_" + key[:20]
    should_enqueue = False
    with interprocess_lock(identity_lock_path(store, match_id, "identity_job_submit"), timeout=10.0,
                           label=f"identity job submission ({match_id})"):
        existing = _jobs_with_base(store, match_id, base)
        active = [job for job in existing if job.status in gj.ACTIVE]
        completed = [job for job in existing if job.status == JobStatus.COMPLETED]
        if active:
            job_id, outcome = active[-1].job_id, "DEDUPLICATED"
        elif completed and not request.force_rebuild and _run_still_exists(store, match_id, completed[-1]):
            job_id, outcome = completed[-1].job_id, "REUSED_COMPLETED"
        elif existing and not request.force_rebuild and existing[-1].status in {JobStatus.FAILED, JobStatus.CANCELLED}:
            job_id, outcome = existing[-1].job_id, "RESUMED"
            try:
                with interprocess_lock(gj.ownership_lock_path(store, match_id, job_id), timeout=0.0,
                                       label="identity job ownership"):
                    gj._requeue(store, match_id, job_id, reason="resubmitted; recomputing from verified inputs",
                                event_type="job_requeued", automatic=False)
            except StorageLockTimeoutError:
                raise StorageConflictError("Reconciliation job is busy; retry shortly.") from None
            should_enqueue = True
        else:
            job_id = base if not existing else f"{base}_{uuid.uuid4().hex[:8]}"
            outcome, should_enqueue = "CREATED", True
            _create(store, match_id, job_id, source, request, key, state)
    if should_enqueue and enqueue is not None:
        enqueue(store.root, match_id, job_id)
    body = gj.job_status(store, match_id, job_id, event_limit=10)
    body.update(outcome=outcome, deduplicated=outcome == "DEDUPLICATED", reused_completed=outcome == "REUSED_COMPLETED")
    return (200 if outcome == "REUSED_COMPLETED" else 202), body


def _run_still_exists(store, match_id, job: JobManifest) -> bool:
    """Reusable only if the published run bundle still verifies (manifest scope + every artifact checksum)."""
    result = gj._read_json(gj.job_dir(store, match_id, job.job_id) / "result.json") or {}
    run_id = result.get("reconciliation_run_id")
    if not run_id:
        return False
    from .reconciliation import ShadowReconciliationService

    try:
        bundle = ShadowReconciliationService(match_id, store=store)._load_run_bundle(run_id)
    except (StorageConflictError, StorageNotFoundError, StorageValidationError, OSError, ValueError):
        return False
    return bundle["manifest"].get("memory_revision") == result.get("memory_revision")


def _create(store, match_id, job_id, source, request, key, state) -> None:
    from .reconciliation import RECONCILIATION_ALGORITHM_VERSION

    folder = gj.job_dir(store, match_id, job_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    now = _utc_now()
    waiting = state.get("dependency_job_id")
    job = JobManifest(
        job_id=job_id, match_id=match_id, created_at=now, updated_at=now, started_at=None, job_type=JOB_TYPE,
        pipeline_id=JOB_TYPE, pipeline_name="Shadow identity reconciliation",
        configuration={"source_job_id": source, "request": request.model_dump(mode="json"),
                       "reconciliation_config": request.to_config().model_dump(mode="json"),
                       "submission_fingerprint": key, "submission_state": state,
                       "dependency_job_id": waiting, "algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
                       "operation": JOB_TYPE, "schema_version": SCHEMA_VERSION},
        input_assets={"source_cv_job_id": source}, status=JobStatus.QUEUED, progress_pct=0,
        current_stage=(f"Queued (waiting for dependency {waiting})" if waiting else "Queued (waiting for worker)"),
        output_dir_rel=store._to_store_rel(store.get_job_output_dir(match_id, source)),
    )
    gj.write_execution(store, match_id, job_id, {"attempt": 0, "automatic_recoveries": 0, "history": []})
    gj._write_job(store, match_id, job)
    gj.append_event(store, match_id, job_id, "job_created", JobStatus.QUEUED,
                    f"Reconciliation job {job_id} accepted for CV job {source}.",
                    {"submission_fingerprint": key, "dependency_job_id": waiting, **state})


# ---------------------------------------------------------------------------------------------------------------
# Worker execution (called by generation_worker after the ownership claim)
# ---------------------------------------------------------------------------------------------------------------
def _dependency_wait_seconds() -> float:
    try:
        value = float(os.environ.get("SPORTSALGO_DEPENDENCY_WAIT_SECONDS", DEFAULT_DEPENDENCY_WAIT_SECONDS))
    except ValueError:
        return DEFAULT_DEPENDENCY_WAIT_SECONDS
    return value if value > 0 else DEFAULT_DEPENDENCY_WAIT_SECONDS


def execute_reconciliation(store, match_id, job_id, job, execution, report) -> int:
    from .generation_worker import EXIT_COMPLETED, _fail
    from .player_memory import refresh_player_memory
    from .reconciliation import ShadowReconciliationService

    source = job.configuration["source_job_id"]
    request = ReconciliationJobRequest.model_validate(job.configuration["request"])
    dependency = job.configuration.get("dependency_job_id")

    if dependency:
        deadline = time.monotonic() + _dependency_wait_seconds()
        on_wait = report.waiting(f"Waiting for dependency: evidence generation {dependency}")
        first = True
        while True:
            dep = gj.read_job(store, match_id, dependency)
            if dep.status not in gj.ACTIVE:
                break
            on_wait(0.0, first)
            first = False
            if time.monotonic() >= deadline:
                return _fail(store, match_id, job_id, execution, f"DEPENDENCY_TIMEOUT: {dependency} did not finish.",
                             recoverable=True, stage="Failed (dependency timeout)")
            time.sleep(0.5)
        if dep.status != JobStatus.COMPLETED:
            return _fail(store, match_id, job_id, execution,
                         f"DEPENDENCY_FAILED: evidence generation {dependency} ended {dep.status.value}: "
                         f"{dep.error_message}. Reconciliation was not started.", recoverable=False,
                         stage="Failed (dependency failed)")

    report("prerequisites", 0, 1, {"ensure_prerequisites": request.ensure_prerequisites})
    # Phase 4.2 (D20): establish the job's verified media clock before checking memory (a newly published index is
    # a memory input, so memory then reads STALE and is refreshed when ensure_prerequisites is set).
    from .media_clock import ensure_media_timestamp_index

    clock = ensure_media_timestamp_index(store, match_id, source)
    gj.append_event(store, match_id, job_id, "media_clock", JobStatus.RUNNING,
                    f"Media clock {clock.status if clock else 'UNAVAILABLE'}",
                    {"media_clock": clock.provenance() if clock else None, "attempt": execution["attempt"]})
    try:
        try:
            state = full_prerequisites(store, match_id, source)
        except PrerequisiteError as exc:
            if not (request.ensure_prerequisites and exc.code.startswith("MEMORY_")
                    and exc.code != "MEMORY_INCOMPATIBLE_JOB"):
                raise
            refreshed = refresh_player_memory(store, match_id, source)  # existing service (writer lock inside)
            if refreshed.get("memory_health") != "READY":
                raise PrerequisiteError("MEMORY_NEEDS_REBUILD", f"refresh returned {refreshed.get('memory_health')}")
            state = full_prerequisites(store, match_id, source)
    except PrerequisiteError as exc:
        return _fail(store, match_id, job_id, execution, str(exc), recoverable=False,
                     stage=f"Failed (prerequisite {exc.code})")
    report("prerequisites", 1, 1, state)

    service = ShadowReconciliationService(match_id, store=store)
    try:
        result = service.generate_tracklet_candidates(source, config=request.to_config(), progress=report)
    except StorageLockTimeoutError as exc:
        return _fail(store, match_id, job_id, execution, f"LOCK_CONTENTION: {exc}", recoverable=True,
                     stage="Failed (lock contention)")
    except StorageConflictError as exc:
        stale = "changed while reconciliation was running" in str(exc)
        return _fail(store, match_id, job_id, execution,
                     (f"STALE_EXECUTION: {exc} Resubmit to reconcile against the current inputs." if stale
                      else f"{type(exc).__name__}: {exc}"),
                     recoverable=True, stage="Failed (stale execution)" if stale else "Failed (conflict)")
    except (StorageValidationError, StorageNotFoundError, ValueError) as exc:
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=False,
                     stage="Failed (validation)")
    except Exception as exc:  # noqa: BLE001 - persisted as an explicit recoverable failure
        return _fail(store, match_id, job_id, execution, f"{type(exc).__name__}: {exc}", recoverable=True,
                     stage="Failed")

    run_id = result["manifest"]["reconciliation_run_id"]
    try:
        bundle = service._load_run_bundle(run_id)  # checksum-verified re-read of what was published
    except Exception as exc:  # noqa: BLE001
        return _fail(store, match_id, job_id, execution, f"PUBLICATION_INVALID: {exc}", recoverable=True,
                     stage="Failed (publication invalid)")
    manifest = bundle["manifest"]
    summary = {
        "ok": True, "reconciliation_run_id": run_id, "idempotent_reuse": result["idempotent_reuse"],
        "manifest": manifest, "run_metrics": bundle.get("run_metrics") or result.get("run_metrics"),
        "memory_revision": manifest["memory_revision"], "decision_state_revision": manifest.get("decision_state_revision"),
        "evidence_manifest_sha256": manifest.get("evidence_manifest_sha256"),
        "reconciliation_algorithm_version": manifest.get("reconciliation_algorithm_version"),
        "run_artifacts": sorted((manifest.get("artifact_checksums") or {}).keys()),
        "completed_attempt": execution["attempt"],
    }
    store._atomic_write_json(gj.job_dir(store, match_id, job_id) / "result.json", summary)
    execution["recoverable"] = None
    execution["history"].append({"attempt": execution["attempt"], "outcome": "COMPLETED", "at": _utc_now(),
                                 "worker_pid": os.getpid()})
    gj.write_execution(store, match_id, job_id, execution)
    gj.update_job(store, match_id, job_id, status=JobStatus.COMPLETED, progress_pct=100, current_stage="Completed",
                  completed_at=_utc_now(), error_message=None)
    gj.append_event(store, match_id, job_id, "pipeline_completed", JobStatus.COMPLETED,
                    f"Reconciliation run {run_id} published and verified.",
                    {"attempt": execution["attempt"], "reconciliation_run_id": run_id,
                     "idempotent_reuse": result["idempotent_reuse"]})
    return EXIT_COMPLETED


__all__ = ["PREREQUISITE_CODES", "PrerequisiteError", "RECONCILIATION_STAGES", "ReconciliationJobRequest",
           "execute_reconciliation", "full_prerequisites", "structural_prerequisites", "submit"]

"""Persistent, resumable background identity-evidence generation jobs (Phase 3 Task 3.1, D7 evidence part).

Records reuse the store's ``JobManifest``/``JobEvent`` schemas and ``events.jsonl`` convention, but live under
``matches/<match_id>/identity_jobs/<igj_id>/`` rather than ``jobs/``: every CV-job consumer (job lists, latest-CV
resolution, memory source inputs, dashboards, CV busy checks, CV restart recovery) iterates ``jobs/`` and treats
anything that is not ``input_analysis`` as a CV job. Keeping identity jobs separate leaves those consumers and
identity-memory revisions untouched.

Files per job: ``job.json`` (JobManifest, job_type ``identity_generation``), ``events.jsonl`` (JobEvent),
``execution.json`` (attempt / ownership / recoverability), ``result.json`` (published result summary) and
``logs/worker.log``.

Execution ownership: a worker is a separate process (``python -m src.identity.generation_worker``). It owns the
job only while holding the OS lock ``matches/<m>/locks/identity_job_<id>.lock`` and is the only writer of the
record while it runs. Submission and restart recovery modify a record only after taking that lock
non-blockingly, so a surviving worker is never duplicated or overwritten. Lock order inside a worker:
job ownership -> identity_generation (match) -> GPU worker slot (host) -> REVIEW_MEMORY_LOCK -> identity writer.
The submission lock (``identity_job_submit``) is only ever taken alone (it may probe job ownership non-blocking).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
)
from src.storage.fs_retry import read_bytes_with_retry
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock
from src.storage.schemas import JobEvent, JobManifest, JobStatus

from .dependency_fingerprints import PIPELINE_MANIFEST, pipeline_manifest_identity_digest
from .evidence_provenance import STAGE9, artifact_hash
from .identity_lock import identity_lock_path
from .roster_manager import RosterManager

JOB_TYPE = "identity_generation"
SCHEMA_VERSION = "1.0.0"
MAX_AUTOMATIC_RECOVERIES = 2  # an interrupted job is resumed at most twice automatically (3 attempts)
TERMINAL = {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
ACTIVE = {JobStatus.QUEUED, JobStatus.RUNNING}
WORKER_MODULE = "src.identity.generation_worker"
REPO_ROOT = Path(__file__).resolve().parents[2]

# Work-based progress bands (never time-based). Monotonic within an attempt; 100 only after completion.
STAGES: Dict[str, Tuple[int, int, str]] = {
    "source_verification": (0, 5, "Verifying CV job sources"),
    "media_timestamp_index": (5, 7, "Building media timestamp index"),
    "evidence_initialization": (7, 10, "Initialising evidence (tracklet index, checkpoints, features)"),
    "tracklet_evidence": (10, 75, "Processing tracklet evidence"),
    "evidence_validation": (75, 80, "Validating evidence"),
    "manifest_publication": (80, 85, "Publishing evidence manifest"),
    "identity_index": (85, 92, "Building reference index, candidates and analytics"),
    "memory_refresh": (92, 99, "Refreshing identity memory"),
}


class IdentityGenerationConfig(BaseModel):
    job_id: Optional[str] = None
    extract_crops: bool = True
    max_crops_per_track: int = Field(5, ge=1, le=5)
    min_appearance_similarity: float = Field(-1.0, ge=-1.0, le=1.0)


# ---------------------------------------------------------------------------------------------------------------
# Paths and record I/O (reusing the store's JobManifest / JobEvent persistence helpers)
# ---------------------------------------------------------------------------------------------------------------
def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode()


def jobs_root(store: LocalStorageService, match_id: str) -> Path:
    clean = store.validate_identifier(match_id, "match_id")
    return store.safe_resolve(Path("matches") / clean / "identity_jobs")


# Operation prefixes: one record format, store, dispatcher, worker and recovery for every identity operation.
JOB_PREFIXES = {"igj_": JOB_TYPE, "irj_": "reconciliation", "ipg_": "grouping_proposals", "irv_": "video_render"}
# Dispatcher lanes: GPU-capable generation and CPU-only reconciliation each run one worker at a time, so a
# generation waiting for the GPU slot never blocks reconciliation, and neither lane can fan out.
LANES = {"igj_": "gpu", "irj_": "cpu", "ipg_": "cpu",   # Phase 7B grouping proposals: CPU lane, no GPU slot
         "irv_": "render"}                               # Phase 8B video renders: own lane, never block the CPU lane


def job_prefix(job_id: str) -> str:
    prefix = job_id[:4]
    if prefix not in JOB_PREFIXES:
        raise StorageValidationError("Identity job IDs start with 'igj_' (generation), 'irj_' (reconciliation), "
                                     "'ipg_' (grouping proposals) or 'irv_' (video render).")
    return prefix


def job_dir(store: LocalStorageService, match_id: str, job_id: str) -> Path:
    clean = store.validate_identifier(job_id, "identity_job_id")
    job_prefix(clean)
    return jobs_root(store, match_id) / clean


def ownership_lock_path(store: LocalStorageService, match_id: str, job_id: str) -> Path:
    job_dir(store, match_id, job_id)
    return identity_lock_path(store, match_id, f"identity_job_{job_id}")


def read_job(store: LocalStorageService, match_id: str, job_id: str) -> JobManifest:
    path = job_dir(store, match_id, job_id) / "job.json"
    if not path.is_file():
        raise StorageNotFoundError(f"Identity generation job '{job_id}' not found.")
    return store._read_model(path, JobManifest)


def _write_job(store: LocalStorageService, match_id: str, job: JobManifest) -> None:
    store._atomic_write_model(job_dir(store, match_id, job.job_id) / "job.json", job)


def update_job(store: LocalStorageService, match_id: str, job_id: str, **updates: Any) -> JobManifest:
    data = read_job(store, match_id, job_id).model_dump()
    for key, value in updates.items():
        if key in data and key not in {"job_id", "match_id"}:
            data[key] = value
    data["updated_at"] = _utc_now()
    job = JobManifest.model_validate(data)
    _write_job(store, match_id, job)
    return job


def append_event(store: LocalStorageService, match_id: str, job_id: str, event_type: str, status: JobStatus,
                 message: str, details: Optional[Dict[str, Any]] = None) -> None:
    store._append_job_event_unlocked(job_dir(store, match_id, job_id), JobEvent(
        timestamp=_utc_now(), event_type=event_type, status=status, message=message, details=details))


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(read_bytes_with_retry(path).decode("utf-8"))
    except ValueError:
        return None


def read_execution(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    return _read_json(job_dir(store, match_id, job_id) / "execution.json") or {
        "attempt": 0, "automatic_recoveries": 0, "history": []}


def write_execution(store: LocalStorageService, match_id: str, job_id: str, execution: Dict[str, Any]) -> None:
    store._atomic_write_json(job_dir(store, match_id, job_id) / "execution.json", execution)


def read_events(store: LocalStorageService, match_id: str, job_id: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    path = job_dir(store, match_id, job_id) / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in read_bytes_with_retry(path).decode("utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events[-limit:] if limit else events


# ---------------------------------------------------------------------------------------------------------------
# Submission fingerprint (cheap: small files and recorded hashes only; the worker verifies the large artifacts)
# ---------------------------------------------------------------------------------------------------------------
def match_source_digest(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    """Cheap digest of match-level identity sources (no video hashing): recorded video SHA + size, roster
    content (timestamps excluded) and the reference set. Shared by generation and reconciliation job identity."""
    video = store.get_video_metadata(match_id)
    video_path = store.get_match_video_abs_path(match_id)
    manifest = RosterManager(store).read_roster(match_id)
    # Content only: generation itself rewrites roster.json/team records (get_roster), which must not make a
    # resumed or repeated identical request look like a source change.
    volatile = {"created_at", "updated_at"}
    roster = {"teams": sorted((team.model_dump(mode="json", exclude=volatile) for team in manifest.teams),
                              key=lambda item: item["team_id"]),
              "players": sorted((player.model_dump(mode="json", exclude=volatile) for player in manifest.players),
                                key=lambda item: item["player_id"])}
    references = sorted((item["image_id"], item.get("sha256"), item.get("category"))
                        for item in store.list_reference_images(match_id))
    return {
        "recorded_video_sha256": video.sha256 if video else None,
        "video_size_bytes": video_path.stat().st_size if video_path and video_path.is_file() else None,
        "roster_sha256": hashlib.sha256(_canonical(roster)).hexdigest(),
        "references_sha256": hashlib.sha256(_canonical(references)).hexdigest(),
    }


def _extraction_version() -> Dict[str, str]:
    from . import tracklet_crops
    from .evidence_contracts import CURRENT_EXTRACTION_ALGORITHM

    from .media_clock import SCHEMA_VERSION as MEDIA_CLOCK_SCHEMA

    return {"algorithm": CURRENT_EXTRACTION_ALGORITHM, "crop_schema": tracklet_crops.CROP_SCHEMA_VERSION,
            "media_clock": MEDIA_CLOCK_SCHEMA}


def submission_fingerprint(store: LocalStorageService, match_id: str, source_job_id: str,
                           config: IdentityGenerationConfig) -> Tuple[str, Dict[str, Any]]:
    job = store.get_job(source_job_id, match_id=match_id)
    output = store.get_job_output_dir(match_id, source_job_id)
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "match_id": match_id,
        "source_job_id": source_job_id,
        "source_job_completed_at": job.get("completed_at"),
        # D21: semantic fingerprint (contract name in the key), so registering a rendered video does not turn an
        # identical request into a new execution; any other manifest change still does.
        "pipeline_manifest_identity_digest": pipeline_manifest_identity_digest(output / PIPELINE_MANIFEST),
        "effective_config_sha256": artifact_hash(output / "effective_config.json"),
        "stage_9_size_bytes": (output / STAGE9).stat().st_size if (output / STAGE9).is_file() else None,
        **match_source_digest(store, match_id),
        # D19 (4.1): a changed extraction algorithm / crop schema is a new execution, never reuse of a job whose
        # evidence was produced by the previous (frame-index seek) extractor.
        "evidence_extraction": _extraction_version(),
        "request": config.model_dump(mode="json", exclude={"job_id"}),
    }
    return hashlib.sha256(_canonical(provenance)).hexdigest(), provenance


def _resolve_source_job(store: LocalStorageService, match_id: str, config: IdentityGenerationConfig) -> str:
    from .workflow import resolve_latest_cv_job

    if config.job_id:
        return config.job_id
    latest = resolve_latest_cv_job(match_id, store=store)
    if not latest:
        raise StorageValidationError(
            "No completed CV job with stage_9_final.parquet found for this match. Run CV processing first.")
    return latest["job_id"]


def validate_source(store: LocalStorageService, match_id: str, config: IdentityGenerationConfig) -> str:
    """Cheap, explicit validation done before a job is accepted (full integrity checks run in the worker)."""
    store.get_match(match_id)
    source = _resolve_source_job(store, match_id, config)
    job = store.get_job(source, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis":
        raise ValueError(f"Job '{source}' is input_analysis; provide a completed CV job_id.")
    if job.get("status") != JobStatus.COMPLETED.value:
        raise StorageConflictError("Identity generation requires a completed CV job.")
    if not (store.get_job_output_dir(match_id, source) / STAGE9).is_file():
        raise StorageValidationError(f"CV job '{source}' has no {STAGE9}.")
    if config.extract_crops:
        video = store.get_match_video_abs_path(match_id)
        if not video or not video.is_file():
            raise StorageValidationError("Crop extraction requires the match source video.")
    return source


# ---------------------------------------------------------------------------------------------------------------
# Status (side-effect free)
# ---------------------------------------------------------------------------------------------------------------
def status_url(match_id: str, job_id: str) -> str:
    return f"/api/matches/{match_id}/identity/jobs/{job_id}"


def job_status(store: LocalStorageService, match_id: str, job_id: str, *, event_limit: int = 50) -> Dict[str, Any]:
    """Read-only: never takes locks, never writes. Reports the record exactly as persisted."""
    job = read_job(store, match_id, job_id)
    folder = job_dir(store, match_id, job_id)
    result = _read_json(folder / "result.json")  # complete when COMPLETED; partial (if any) when FAILED
    reconciliation = job.job_type == "reconciliation"
    return {
        "identity_job_id": job.job_id,
        **({"reconciliation_job_id": job.job_id} if reconciliation
           else {"grouping_job_id": job.job_id} if job.job_type == "grouping_proposals"
           else {"render_job_id": job.job_id} if job.job_type == "video_render"
           else {"identity_generation_job_id": job.job_id}),
        "match_id": match_id,
        "source_job_id": job.configuration.get("source_job_id"),
        "job_type": job.job_type,
        "status": job.status.value,
        "terminal": job.status in TERMINAL,
        "progress_pct": job.progress_pct,
        "current_stage": job.current_stage,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "started_at": job.started_at,
        "completed_at": job.completed_at,
        "updated_at": job.updated_at,
        "configuration": job.configuration,
        "dependency_job_id": job.configuration.get("dependency_job_id"),
        "execution": read_execution(store, match_id, job_id),
        "result": result,
        "events": read_events(store, match_id, job_id, limit=event_limit),
        "status_url": status_url(match_id, job_id),
    }


def list_jobs(store: LocalStorageService, match_id: str) -> List[Dict[str, Any]]:
    root = jobs_root(store, match_id)
    if not root.is_dir():
        return []
    out = []
    for folder in sorted(root.iterdir()):
        if folder.is_dir() and (folder / "job.json").is_file():
            try:
                status = job_status(store, match_id, folder.name, event_limit=0)
            except (StorageValidationError, StorageNotFoundError, ValueError):
                continue
            status.pop("events", None)
            out.append(status)
    out.sort(key=lambda item: item.get("created_at") or "")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Submission (persist before accepting) and requeue
# ---------------------------------------------------------------------------------------------------------------
def _requeue(store: LocalStorageService, match_id: str, job_id: str, *, reason: str, event_type: str,
             automatic: bool) -> str:
    """Caller holds the job ownership lock."""
    execution = read_execution(store, match_id, job_id)
    if automatic:
        if execution.get("automatic_recoveries", 0) >= MAX_AUTOMATIC_RECOVERIES:
            message = (f"{reason} Automatic recovery limit ({MAX_AUTOMATIC_RECOVERIES}) reached; verified "
                       "checkpoints are retained and a resubmission resumes from them.")
            execution["recoverable"] = True
            write_execution(store, match_id, job_id, execution)
            update_job(store, match_id, job_id, status=JobStatus.FAILED, current_stage="Failed (Interrupted)",
                       completed_at=_utc_now(), error_message=message)
            append_event(store, match_id, job_id, "pipeline_failed", JobStatus.FAILED, message)
            return "FAILED_RECOVERY_LIMIT"
        execution["automatic_recoveries"] = execution.get("automatic_recoveries", 0) + 1
    else:
        execution["automatic_recoveries"] = 0
    execution["recoverable"] = None
    write_execution(store, match_id, job_id, execution)
    update_job(store, match_id, job_id, status=JobStatus.QUEUED, progress_pct=0, completed_at=None,
               error_message=None, current_stage=f"Queued ({reason})")
    append_event(store, match_id, job_id, event_type, JobStatus.QUEUED, reason,
                 {"next_attempt": execution.get("attempt", 0) + 1,
                  "automatic_recoveries": execution["automatic_recoveries"]})
    return "REQUEUED"


def _completed_result_valid(store: LocalStorageService, match_id: str, job: JobManifest) -> bool:
    """A completed generation is reusable only if its result exists and the evidence manifest on disk is the one
    it published (missing, replaced or tampered evidence -> not reusable)."""
    from .evidence_contracts import EVIDENCE_MANIFEST

    result = _read_json(job_dir(store, match_id, job.job_id) / "result.json")
    if not result:
        return False
    output = store.get_job_output_dir(match_id, job.configuration["source_job_id"])
    return artifact_hash(output / EVIDENCE_MANIFEST) == result.get("evidence_manifest_sha256")


def submit(store: LocalStorageService, match_id: str, config: IdentityGenerationConfig, *,
           enqueue: Optional[Callable[[Path, str, str], Any]] = None) -> Tuple[int, Dict[str, Any]]:
    """Validate, create or reuse a persistent job, enqueue it, and return (HTTP status, body).

    202: a new job was queued, or an identical active job was reused (``deduplicated``), or a failed job was
    resumed. 200: an identical job already completed (``reused_completed``); nothing is re-run.
    """
    source = validate_source(store, match_id, config)
    key, provenance = submission_fingerprint(store, match_id, source, config)
    job_id = "igj_" + key[:20]
    folder = job_dir(store, match_id, job_id)
    should_enqueue = False
    with interprocess_lock(identity_lock_path(store, match_id, "identity_job_submit"), timeout=10.0,
                           label=f"identity job submission ({match_id})"):
        outcome = "CREATED"
        if (folder / "job.json").is_file():
            job = read_job(store, match_id, job_id)
            if job.status in ACTIVE:
                outcome = "DEDUPLICATED"
            elif job.status == JobStatus.COMPLETED and _completed_result_valid(store, match_id, job):
                outcome = "REUSED_COMPLETED"
            elif job.status == JobStatus.COMPLETED:
                # Phase 3D: never present a completed job whose published evidence no longer matches its result.
                try:
                    with interprocess_lock(ownership_lock_path(store, match_id, job_id), timeout=0.0,
                                           label="identity job ownership"):
                        _requeue(store, match_id, job_id, reason="published evidence no longer matches the "
                                 "completed result; regenerating from verified checkpoints",
                                 event_type="job_requeued", automatic=False)
                except StorageLockTimeoutError:
                    raise StorageConflictError("Identity generation job is busy; retry shortly.") from None
                outcome, should_enqueue = "RERUN_RESULT_INVALID", True
            else:
                try:
                    with interprocess_lock(ownership_lock_path(store, match_id, job_id), timeout=0.0,
                                           label="identity job ownership"):
                        _requeue(store, match_id, job_id, reason="resubmitted; resuming from verified checkpoints",
                                 event_type="job_requeued", automatic=False)
                except StorageLockTimeoutError:
                    raise StorageConflictError("Identity generation job is busy; retry shortly.") from None
                outcome, should_enqueue = "RESUMED", True
        else:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "logs").mkdir(exist_ok=True)
            now = _utc_now()
            output = store.get_job_output_dir(match_id, source)
            job = JobManifest(
                job_id=job_id, match_id=match_id, created_at=now, updated_at=now, started_at=None,
                job_type=JOB_TYPE, pipeline_id=JOB_TYPE, pipeline_name="Identity evidence generation",
                configuration={"source_job_id": source, "request": config.model_dump(mode="json"),
                               "submission_fingerprint": key, "source_provenance": provenance,
                               "schema_version": SCHEMA_VERSION},
                input_assets={"source_cv_job_id": source}, status=JobStatus.QUEUED, progress_pct=0,
                current_stage="Queued (waiting for identity worker)", output_dir_rel=store._to_store_rel(output),
            )
            write_execution(store, match_id, job_id, {"attempt": 0, "automatic_recoveries": 0, "history": []})
            _write_job(store, match_id, job)
            append_event(store, match_id, job_id, "job_created", JobStatus.QUEUED,
                         f"Identity generation job {job_id} accepted for CV job {source}.",
                         {"submission_fingerprint": key})
            should_enqueue = True
    if should_enqueue and enqueue is not None:
        enqueue(store.root, match_id, job_id)
    body = job_status(store, match_id, job_id, event_limit=10)
    body.update(outcome=outcome, deduplicated=outcome == "DEDUPLICATED",
                reused_completed=outcome == "REUSED_COMPLETED")
    return (200 if outcome == "REUSED_COMPLETED" else 202), body


# ---------------------------------------------------------------------------------------------------------------
# Restart recovery
# ---------------------------------------------------------------------------------------------------------------
def handle_dead_worker(store: LocalStorageService, match_id: str, job_id: str, reason: str) -> str:
    """Called when no worker owns the job any more. Requeues an interrupted QUEUED/RUNNING job (bounded)."""
    try:
        with interprocess_lock(ownership_lock_path(store, match_id, job_id), timeout=0.0,
                               label="identity job ownership"):
            job = read_job(store, match_id, job_id)
            if job.status == JobStatus.QUEUED:
                return "QUEUED"
            if job.status != JobStatus.RUNNING:
                return "TERMINAL"
            append_event(store, match_id, job_id, "job_interrupted", JobStatus.FAILED, reason,
                         {"previous_stage": job.current_stage, "progress_pct": job.progress_pct})
            return _requeue(store, match_id, job_id, reason="resuming after interruption",
                            event_type="job_requeued", automatic=True)
    except StorageLockTimeoutError:
        return "OWNER_ALIVE"


def recover_jobs(store: LocalStorageService, *, enqueue: Optional[Callable[[Path, str, str], Any]] = None
                 ) -> List[Dict[str, Any]]:
    """Startup recovery. QUEUED -> enqueue. RUNNING with a live owner -> left alone (never duplicated).
    RUNNING without an owner -> interrupted, requeued to resume from checkpoints (bounded). Terminal -> untouched."""
    outcomes = []
    for match_dir in store._iter_match_dirs():
        root = match_dir / "identity_jobs"
        if not root.is_dir():
            continue
        for folder in sorted(root.iterdir()):
            if not (folder.is_dir() and (folder / "job.json").is_file() and folder.name[:4] in JOB_PREFIXES):
                continue
            match_id, job_id = match_dir.name, folder.name
            try:
                job = read_job(store, match_id, job_id)
                if job.status == JobStatus.QUEUED:
                    outcome = "QUEUED"
                elif job.status == JobStatus.RUNNING:
                    outcome = handle_dead_worker(store, match_id, job_id,
                                                 "Worker process is no longer running (application restart).")
                else:
                    outcome = "TERMINAL"
            except Exception as exc:  # noqa: BLE001 - one bad record must not stop recovery of others
                outcomes.append({"match_id": match_id, "job_id": job_id, "outcome": "ERROR", "error": str(exc)})
                continue
            if outcome in {"QUEUED", "REQUEUED"} and enqueue is not None:
                enqueue(store.root, match_id, job_id)
            outcomes.append({"match_id": match_id, "job_id": job_id, "outcome": outcome})
    return outcomes


# ---------------------------------------------------------------------------------------------------------------
# In-API dispatcher: launches one worker subprocess at a time (single-GPU host)
# ---------------------------------------------------------------------------------------------------------------
class IdentityGenerationRunner:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executors = {lane: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"sportsalgo-identity-{lane}")
                           for lane in set(LANES.values())}
        self._futures: Dict[str, Future] = {}
        self._procs: Dict[str, subprocess.Popen] = {}
        self._shutdown = False

    def enqueue(self, store_root: Path, match_id: str, job_id: str) -> bool:
        with self._lock:
            if self._shutdown:
                return False
            current = self._futures.get(job_id)
            if current is not None and not current.done():
                return False
            executor = self._executors[LANES[job_prefix(job_id)]]
            self._futures[job_id] = executor.submit(self._run, Path(store_root), match_id, job_id)
            return True

    def _run(self, store_root: Path, match_id: str, job_id: str) -> Optional[int]:
        store = LocalStorageService(store_root)
        try:
            if read_job(store, match_id, job_id).status not in ACTIVE:
                return None
        except StorageNotFoundError:
            return None
        log_path = job_dir(store, match_id, job_id) / "logs" / "worker.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(SPORTSALGO_DATA_ROOT=str(store_root), PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
        from src.pipeline.cv_runner import _resolve_worker_python

        with open(log_path, "a", encoding="utf-8") as log:
            proc = subprocess.Popen(
                [_resolve_worker_python(), "-u", "-m", WORKER_MODULE, "--store-root", str(store_root),
                 "--match-id", match_id, "--job-id", job_id],
                cwd=str(REPO_ROOT), env=env, stdout=log, stderr=subprocess.STDOUT)
            with self._lock:
                self._procs[job_id] = proc
            code = proc.wait()
        with self._lock:
            self._procs.pop(job_id, None)
        outcome = handle_dead_worker(store, match_id, job_id,
                                     f"Worker process exited with code {code} before finishing.")
        if outcome == "REQUEUED" and not self._shutdown:
            with self._lock:
                self._futures.pop(job_id, None)
            self.enqueue(store_root, match_id, job_id)
        return code

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> None:
        import time

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                future = self._futures.get(job_id)
            if future is None:
                return
            future.result(timeout=None if deadline is None else max(0.0, deadline - time.monotonic()))
            with self._lock:
                if self._futures.get(job_id) is future:
                    return

    def shutdown(self, wait: bool = False) -> None:
        """Stop dispatching. Running worker processes are deliberately NOT terminated: they own their job via
        an OS lock, keep updating its record, and survive an API restart (recovery never duplicates them)."""
        with self._lock:
            self._shutdown = True
        for executor in self._executors.values():
            executor.shutdown(wait=wait, cancel_futures=not wait)


_RUNNER: Optional[IdentityGenerationRunner] = None
_RUNNER_LOCK = threading.Lock()


def get_identity_generation_runner() -> IdentityGenerationRunner:
    global _RUNNER
    with _RUNNER_LOCK:
        if _RUNNER is None:
            _RUNNER = IdentityGenerationRunner()
        return _RUNNER


def reset_identity_generation_runner_for_tests(*, wait: bool = True) -> None:
    global _RUNNER
    with _RUNNER_LOCK:
        if _RUNNER is not None:
            _RUNNER.shutdown(wait=wait)
            _RUNNER = None


__all__ = [
    "IdentityGenerationConfig", "IdentityGenerationRunner", "JOB_TYPE", "STAGES", "get_identity_generation_runner",
    "job_status", "list_jobs", "recover_jobs", "reset_identity_generation_runner_for_tests", "submit",
    "submission_fingerprint",
]

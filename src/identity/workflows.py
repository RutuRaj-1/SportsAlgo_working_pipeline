"""Phase 8B: persistent, automated match-processing workflows over the existing child jobs.

    PREFLIGHT -> [INPUT_ANALYSIS -> CV_QUEUED -> CV_RUNNING] -> TRACKLETS_READY -> EVIDENCE_RUNNING -> MEMORY_RUNNING
      -> RECONCILIATION_RUNNING -> GROUPING_RUNNING -> PROPOSALS_READY -> [PREVIEW_RENDERING] -> COMPLETED

A workflow (``wf_…`` under ``matches/<m>/workflows/``) only coordinates: every unit of work is an existing child job
(input analysis, CV job, ``igj_`` evidence, ``irj_`` reconciliation with prerequisite chaining, ``ipg_`` grouping,
``irv_`` render). ``advance`` is a non-blocking state machine: it submits or reuses a child, records it, and returns
while the child runs. It never waits inside a worker or while holding a writer/GPU/CPU slot, so an orchestrator can
never deadlock the single CPU or GPU lane its own child needs. A small runner thread (and startup recovery) calls
``advance`` for RUNNING workflows; each call holds only a per-workflow lock (non-blocking).

Idempotency: the workflow ID is the digest of (match, source CV job or fresh-video source, configuration fingerprint,
optional client key). Children are submitted through their existing deduplicating submit functions, so a crash between
child creation and stage publication re-adopts the same child (DEDUPLICATED / REUSED_COMPLETED) instead of creating a
second one. Completed stages are never re-run on retry; retry resumes the failed stage only. Processing completion is
separate from identity verification: a COMPLETED workflow is ``READY_FOR_OPTIONAL_REVIEW``; no identity event is ever
created here.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from src.storage import LocalStorageService, StorageError, get_local_store
from src.storage.local_store import (StorageConflictError, StorageNotFoundError, StorageValidationError, _utc_now)
from src.storage.process_lock import StorageLockTimeoutError, interprocess_lock
from src.storage.schemas import JobStatus

from . import generation_jobs as gj
from .identity_lock import identity_lock_path
from .multicue import CueWeights, HistoricalRetrievalConfig
from .rolling_memory import json_bytes

SCHEMA_VERSION = "1.0.0"
WORKFLOW_DIR = "workflows"
PROFILES = ("RAW_TRACKING", "APPEARANCE_ONLY", "EXPERIMENTAL_MULTICUE", "EXPERIMENTAL_MULTICUE_HISTORICAL",
            "ASSISTED_IDENTITY_PROCESSING")
STAGES = ("PREFLIGHT", "INPUT_ANALYSIS", "CV_QUEUED", "CV_RUNNING", "TRACKLETS_READY", "EVIDENCE_RUNNING",
          "MEMORY_RUNNING", "RECONCILIATION_RUNNING", "GROUPING_RUNNING", "PROPOSALS_READY", "PREVIEW_RENDERING",
          "COMPLETED")
ACTIVE_STATUSES = {"RUNNING"}
MIN_FREE_BYTES = 2 * 1024 ** 3
RECOMMENDED_DETECTOR = "Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt"


class CvSettings(BaseModel):
    pipeline_id: str = "deep_eiou_swin6"
    parameters: Optional[Dict[str, Any]] = None
    detector_model_path: Optional[str] = None      # explicit choice required when the recommended detector is missing
    acknowledge_warnings: bool = False


class RenderSettings(BaseModel):
    enabled: bool = True
    scale: float = Field(1.0, ge=0.25, le=1.0)
    codec: Literal["H264", "MP4V"] = "H264"
    include_audio: bool = True


class WorkflowRequest(BaseModel):
    """Unified processing contract. Defaults reproduce the legacy appearance-only behaviour; experimental profiles are
    explicit opt-ins. Scores stay UNCALIBRATED_HEURISTIC (never confidences)."""
    source_job_id: Optional[str] = Field(None, max_length=64)   # completed CV job; omitted = fresh CV from the video
    processing_profile: Literal["RAW_TRACKING", "APPEARANCE_ONLY", "EXPERIMENTAL_MULTICUE",
                                "EXPERIMENTAL_MULTICUE_HISTORICAL", "ASSISTED_IDENTITY_PROCESSING"] = "APPEARANCE_ONLY"
    grouping_profile: Literal["CONSERVATIVE", "EXPLORATORY"] = "CONSERVATIVE"
    cue_weights: Optional[CueWeights] = None
    historical_retrieval: Optional[HistoricalRetrievalConfig] = None
    render: RenderSettings = Field(default_factory=RenderSettings)
    cv: CvSettings = Field(default_factory=CvSettings)
    idempotency_key: Optional[str] = Field(None, min_length=8, max_length=128)

    def grouping_job_request(self, reconciliation_run_id: Optional[str]):
        from .grouping_jobs import GroupingJobRequest

        profile = self.processing_profile
        historical = None
        if profile == "EXPERIMENTAL_MULTICUE_HISTORICAL":
            historical = (self.historical_retrieval or HistoricalRetrievalConfig()).model_copy(update={"enabled": True})
        return GroupingJobRequest(
            mode="ASSISTED" if profile == "ASSISTED_IDENTITY_PROCESSING" else "UNASSISTED",
            profile=self.grouping_profile, reconciliation_run_id=reconciliation_run_id,
            cue_profile="MULTICUE_EXPERIMENTAL_V1" if profile.startswith("EXPERIMENTAL_MULTICUE")
            else "LEGACY_APPEARANCE_ONLY",
            cue_weights=self.cue_weights if profile.startswith("EXPERIMENTAL_MULTICUE") else None,
            historical_retrieval=historical)

    def fingerprint(self) -> Tuple[str, Dict[str, Any]]:
        semantic = self.model_dump(mode="json", exclude={"idempotency_key"})
        if self.processing_profile != "RAW_TRACKING":
            semantic["grouping_config"] = self.grouping_job_request(None).config().semantic_dump()
        return hashlib.sha256(json_bytes(semantic)).hexdigest(), semantic


class WorkflowPorts:
    """Production child-job entry points (tests substitute in-process versions)."""

    def __init__(self, *, enqueue_identity: Optional[Callable] = None,
                 submit_cv: Optional[Callable[[LocalStorageService, str, CvSettings], str]] = None,
                 submit_analysis: Optional[Callable[[LocalStorageService, str], str]] = None):
        self.enqueue_identity = enqueue_identity
        self.submit_cv = submit_cv
        self.submit_analysis = submit_analysis


_CV_SUBMITTER: Optional[Callable[[LocalStorageService, str, CvSettings], str]] = None


def register_cv_submitter(fn: Callable[[LocalStorageService, str, CvSettings], str]) -> None:
    """The API layer registers the shared ``/process`` submission logic (one implementation for both entry points)."""
    global _CV_SUBMITTER
    _CV_SUBMITTER = fn


def production_ports() -> WorkflowPorts:
    def submit_analysis(store: LocalStorageService, match_id: str) -> str:
        from src.preprocessing import SamplingConfig, get_input_runner

        submission, _ = get_input_runner().submit_analysis(match_id, sampling_config=SamplingConfig())
        return submission["job_id"]

    return WorkflowPorts(enqueue_identity=gj.get_identity_generation_runner().enqueue, submit_cv=_CV_SUBMITTER,
                         submit_analysis=submit_analysis)


# ---------------------------------------------------------------------------------------------------------------
# Preflight (read-only)
# ---------------------------------------------------------------------------------------------------------------
def preflight(store: LocalStorageService, match_id: str, request: WorkflowRequest) -> Dict[str, Any]:
    """Explicit, read-only readiness diagnostics. Codes: MISSING_SOURCE_VIDEO, MISSING_MODEL,
    DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE, INSUFFICIENT_STORAGE, INCOMPATIBLE_SOURCE_JOB."""
    from .video_outputs import encoder_status

    checks: List[Dict[str, Any]] = []
    blocking: List[str] = []

    def check(name: str, ok: bool, code: Optional[str], **detail: Any) -> None:
        checks.append({"check": name, "status": "OK" if ok else ("BLOCKED" if code else "WARNING"), "code": None if ok else code,
                       **detail})
        if not ok and code:
            blocking.append(code)

    store.get_match(match_id)
    meta = store.get_video_metadata(match_id)
    video = store.get_match_video_abs_path(match_id)
    video_ok = bool(meta and video is not None and video.is_file() and video.stat().st_size > 0)
    check("source_video", video_ok, "MISSING_SOURCE_VIDEO", source_video_sha256=getattr(meta, "sha256", None),
          duration_s=getattr(meta, "duration_s", None), frame_count=getattr(meta, "frame_count", None))
    needs_cv = request.source_job_id is None
    video_bytes = video.stat().st_size if video_ok else 0
    free = shutil.disk_usage(str(store.root)).free
    required = max(MIN_FREE_BYTES, (6 if needs_cv else 3) * video_bytes)
    check("storage", free >= required, "INSUFFICIENT_STORAGE", free_bytes=free, required_bytes=required,
          basis="max(2 GiB, 6x video for fresh CV / 3x video for identity + render)")
    if request.source_job_id:
        try:
            job = store.get_job(request.source_job_id, match_id=match_id)
            out = store.get_job_output_dir(match_id, request.source_job_id)
            compatible = (job.get("status") == JobStatus.COMPLETED.value and job.get("pipeline_id") != "input_analysis"
                          and (out / "stage_9_final.parquet").is_file())
            from .canonical_store import _job_source_video

            same_video = bool(meta) and _job_source_video(store, match_id, request.source_job_id) == meta.sha256
            check("source_cv_job", compatible and same_video, "INCOMPATIBLE_SOURCE_JOB", job_id=request.source_job_id,
                  completed=job.get("status"), stage_9=(out / "stage_9_final.parquet").is_file(),
                  source_video_matches_match=same_video)
        except StorageNotFoundError:
            check("source_cv_job", False, "INCOMPATIBLE_SOURCE_JOB", job_id=request.source_job_id,
                  reason="job does not belong to this match")
    if needs_cv:
        from src.pipeline.model_registry import enumerate_reid_checkpoints, resolve_verified_detector

        try:
            det = resolve_verified_detector(request.cv.detector_model_path)
            substituted = request.cv.detector_model_path is None and det["relative_path"] != RECOMMENDED_DETECTOR
            check("detector", not substituted, "DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE",
                  selected=det["relative_path"], sha256=det.get("sha256"), recommended=RECOMMENDED_DETECTOR,
                  note=det.get("selection_note"))
        except (FileNotFoundError, ValueError) as exc:
            check("detector", False, "MISSING_MODEL", error=str(exc), recommended=RECOMMENDED_DETECTOR)
        swin = next((r for r in enumerate_reid_checkpoints() if r["backend"] == "bpbreid_swin6_candidate"), None)
        check("reid_checkpoint", bool(swin and swin["exists"] and swin["integrity_match"]), "MISSING_MODEL",
              backend="bpbreid_swin6_candidate", path=swin and swin["relative_path"])
    enc = encoder_status()
    check("h264_encoder", enc["h264_available"] or request.render.codec != "H264" or not request.render.enabled, None,
          **enc, note="mp4v is used when H.264 is unavailable")
    return {"status": "READY" if not blocking else "BLOCKED", "blocking_codes": sorted(set(blocking)),
            "needs_fresh_cv": needs_cv, "checks": checks}


# ---------------------------------------------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------------------------------------------
def _root(store: LocalStorageService, match_id: str) -> Path:
    return store.safe_resolve(Path("matches") / store.validate_identifier(match_id, "match_id") / WORKFLOW_DIR)


def _dir(store: LocalStorageService, match_id: str, workflow_id: str) -> Path:
    clean = store.validate_identifier(workflow_id, "workflow_id")
    if not clean.startswith("wf_"):
        raise StorageValidationError("Workflow IDs start with 'wf_'.")
    return _root(store, match_id) / clean


def read_workflow(store: LocalStorageService, match_id: str, workflow_id: str) -> Dict[str, Any]:
    path = _dir(store, match_id, workflow_id) / "workflow.json"
    if not path.is_file():
        raise StorageNotFoundError(f"Workflow '{workflow_id}' not found.")
    return json.loads(path.read_bytes())


def _write(store: LocalStorageService, record: Dict[str, Any], event: Optional[Dict[str, Any]] = None) -> None:
    from src.pipeline.image_artifacts import atomic_write

    folder = _dir(store, record["match_id"], record["workflow_id"])
    folder.mkdir(parents=True, exist_ok=True)
    record["updated_at"] = _utc_now()
    atomic_write(folder / "workflow.json", json_bytes(record))
    if event:
        with open(folder / "events.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": record["updated_at"], **event}, sort_keys=True) + "\n")


def list_workflows(store: LocalStorageService, match_id: str) -> List[Dict[str, Any]]:
    root = _root(store, match_id)
    if not root.is_dir():
        return []
    rows = [json.loads((d / "workflow.json").read_bytes()) for d in sorted(root.iterdir())
            if d.is_dir() and (d / "workflow.json").is_file()]
    return sorted(rows, key=lambda r: (r["created_at"], r["workflow_id"]))


def stage_plan(request: WorkflowRequest) -> List[str]:
    plan = ["PREFLIGHT"]
    if request.source_job_id is None:
        plan += ["INPUT_ANALYSIS", "CV_QUEUED", "CV_RUNNING"]
    plan.append("TRACKLETS_READY")
    if request.processing_profile != "RAW_TRACKING":
        plan += ["EVIDENCE_RUNNING", "MEMORY_RUNNING", "RECONCILIATION_RUNNING", "GROUPING_RUNNING", "PROPOSALS_READY"]
    if request.render.enabled:
        plan.append("PREVIEW_RENDERING")
    plan.append("COMPLETED")
    return plan


# ---------------------------------------------------------------------------------------------------------------
# Submission (idempotent)
# ---------------------------------------------------------------------------------------------------------------
def submit_workflow(store: LocalStorageService, match_id: str, request: WorkflowRequest, *,
                    ports: Optional[WorkflowPorts] = None, advance_now: bool = True) -> Tuple[int, Dict[str, Any]]:
    """202 CREATED / DEDUPLICATED / RESUMED, 200 REUSED_COMPLETED (identical completed workflow whose outputs are
    still CURRENT). 409 with the preflight report when blocked."""
    match = store.get_match(match_id)
    if request.source_job_id:
        job = store.get_job(request.source_job_id, match_id=match_id)   # never falls back to another job
        if job.get("pipeline_id") == "input_analysis":
            raise StorageValidationError("source_job_id is an input-analysis job, not a CV tracking job.")
    fingerprint, semantic = request.fingerprint()
    meta = store.get_video_metadata(match_id)
    source = request.source_job_id or f"FRESH_CV:{getattr(meta, 'sha256', None)}"
    key = hashlib.sha256(json_bytes([match_id, source, fingerprint, request.idempotency_key])).hexdigest()
    base = "wf_" + key[:20]
    with interprocess_lock(identity_lock_path(store, match_id, "workflow_submit"), timeout=10.0,
                           label=f"workflow submission ({match_id})"):
        existing = [w for w in list_workflows(store, match_id)
                    if w["workflow_id"] == base or w["workflow_id"].startswith(base + "_")]
        active = [w for w in existing if w["status"] in ACTIVE_STATUSES]
        latest = existing[-1] if existing else None
        if active:
            record, outcome = active[-1], "DEDUPLICATED"
        elif latest and latest["status"] == "COMPLETED" and outputs_current(store, latest):
            record, outcome = latest, "REUSED_COMPLETED"
        elif latest and latest["status"] in ("FAILED", "RECOVERY_REQUIRED"):
            record, outcome = _retry_record(store, latest, reason="identical resubmission"), "RESUMED"
        else:
            report = preflight(store, match_id, request)
            if report["status"] == "BLOCKED":
                raise WorkflowPreflightError(report)
            wid = base if not existing else f"{base}_{uuid.uuid4().hex[:8]}"
            plan = stage_plan(request)
            now = _utc_now()
            record = {
                "schema_version": SCHEMA_VERSION, "workflow_id": wid, "match_id": match_id, "match_name": match.name,
                "request": request.model_dump(mode="json"), "configuration": semantic,
                "config_fingerprint": fingerprint, "processing_profile": request.processing_profile,
                "source_job_id": request.source_job_id, "source_video_sha256": getattr(meta, "sha256", None),
                "started_from": "COMPLETED_CV_JOB" if request.source_job_id else "FRESH_VIDEO",
                "status": "RUNNING", "stage": "PREFLIGHT", "plan": plan,
                "stages": {s: {"status": "PENDING"} for s in plan}, "children": [], "outputs": {},
                "failure": None, "attempts": 1, "stale_recoveries": 0, "preflight": report,
                "review_readiness": {"status": "NOT_READY"}, "authoritative_events_created": 0,
                "created_at": now, "updated_at": now,
            }
            record["stages"]["PREFLIGHT"] = {"status": "COMPLETED", "started_at": now, "completed_at": now,
                                             "duration_seconds": 0.0, "outcome": report["status"]}
            record["stage"] = plan[1]
            _write(store, record, {"type": "workflow_created", "stage": record["stage"]})
            outcome = "CREATED"
    if advance_now and record["status"] == "RUNNING":
        record = advance(store, match_id, record["workflow_id"], ports=ports)
    return (200 if outcome == "REUSED_COMPLETED" else 202), {**status_view(store, record), "outcome": outcome}


class WorkflowPreflightError(StorageConflictError):
    def __init__(self, report: Dict[str, Any]):
        super().__init__("WORKFLOW_PREFLIGHT_BLOCKED: " + ", ".join(report["blocking_codes"]))
        self.report = report


def outputs_current(store: LocalStorageService, record: Dict[str, Any]) -> bool:
    from .grouping import GroupingProposalService
    from .video_outputs import load_render, render_freshness

    out = record.get("outputs") or {}
    try:
        if out.get("proposal_run_id"):
            if GroupingProposalService(record["match_id"], store=store).freshness(out["proposal_run_id"])["status"] != "CURRENT":
                return False
        if out.get("render_id"):
            prov = load_render(store, record["match_id"], record["source_job_id"], out["render_id"])
            if prov["integrity_status"] != "VERIFIED" or render_freshness(
                    store, record["match_id"], record["source_job_id"], prov)["status"] != "CURRENT":
                return False
    except (StorageError, OSError, ValueError):
        return False
    return True


def _retry_record(store: LocalStorageService, record: Dict[str, Any], *, reason: str) -> Dict[str, Any]:
    stage = (record.get("failure") or {}).get("stage") or record["stage"]
    record["stages"][stage] = {**record["stages"].get(stage, {}), "status": "PENDING", "child_job_id": None}
    record.update(status="RUNNING", stage=stage, failure=None, attempts=int(record.get("attempts", 1)) + 1)
    _write(store, record, {"type": "workflow_retry", "stage": stage, "reason": reason})
    return record


def retry_workflow(store: LocalStorageService, match_id: str, workflow_id: str, *, ports: Optional[WorkflowPorts] = None
                   ) -> Dict[str, Any]:
    with interprocess_lock(_lock(store, match_id, workflow_id), timeout=10.0, label="workflow"):
        record = read_workflow(store, match_id, workflow_id)
        if record["status"] not in ("FAILED", "RECOVERY_REQUIRED", "CANCELLED"):
            raise StorageConflictError(f"Workflow is {record['status']}; only FAILED, RECOVERY_REQUIRED or CANCELLED "
                                       "workflows can be retried.")
        _retry_record(store, record, reason="operator retry")
    return status_view(store, advance(store, match_id, workflow_id, ports=ports))


def cancel_workflow(store: LocalStorageService, match_id: str, workflow_id: str) -> Dict[str, Any]:
    """Stops orchestration. Running child jobs are not killed (they own their records and finish or fail on their own);
    their results are simply not consumed. A cancelled workflow can be retried."""
    with interprocess_lock(_lock(store, match_id, workflow_id), timeout=10.0, label="workflow"):
        record = read_workflow(store, match_id, workflow_id)
        if record["status"] != "RUNNING":
            raise StorageConflictError(f"Workflow is {record['status']}; only RUNNING workflows can be cancelled.")
        active = [c for c in record["children"] if c.get("job_id") == record["stages"].get(record["stage"], {}).get("child_job_id")]
        record.update(status="CANCELLED", failure={"stage": record["stage"], "code": "CANCELLED", "retry_eligible": True,
                                                   "message": "Cancelled by operator; active children were not killed.",
                                                   "active_children": active})
        _write(store, record, {"type": "workflow_cancelled", "stage": record["stage"]})
    return status_view(store, record)


def _lock(store: LocalStorageService, match_id: str, workflow_id: str) -> Path:
    return identity_lock_path(store, match_id, f"workflow_{store.validate_identifier(workflow_id, 'workflow_id')}")


# ---------------------------------------------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------------------------------------------
class _Wait(Exception):
    pass


class _Fail(Exception):
    def __init__(self, code: str, message: str, *, retry_eligible: bool = True, detail: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code, self.message, self.retry_eligible, self.detail = code, message, retry_eligible, detail or {}


def _identity_child(store, match_id: str, job_id: str) -> Dict[str, Any]:
    status = gj.job_status(store, match_id, job_id, event_limit=1)
    return {"status": status["status"], "progress_pct": status["progress_pct"], "current_stage": status["current_stage"],
            "error_message": status["error_message"], "result": status.get("result")}


def _start_stage(record: Dict[str, Any], stage: str) -> Dict[str, Any]:
    entry = record["stages"].setdefault(stage, {"status": "PENDING"})
    if entry.get("status") in ("PENDING", None):
        entry.update(status="RUNNING", started_at=_utc_now(), _t0=time.time())
    return entry


def _finish_stage(record: Dict[str, Any], stage: str, outcome: str, **detail: Any) -> None:
    entry = record["stages"][stage]
    t0 = entry.pop("_t0", None)
    entry.update(status="SKIPPED" if outcome.startswith("REUSED") or outcome.startswith("SKIPPED") else "COMPLETED",
                 completed_at=_utc_now(), outcome=outcome, **detail)
    if t0 is not None:
        entry["duration_seconds"] = round(time.time() - t0, 3)
    plan = record["plan"]
    record["stage"] = plan[plan.index(stage) + 1]


def _adopt(record: Dict[str, Any], stage: str, kind: str, job_id: str, outcome: str) -> None:
    record["stages"][stage]["child_job_id"] = job_id
    record["stages"][stage]["child_submission_outcome"] = outcome
    if not any(c["job_id"] == job_id and c["stage"] == stage for c in record["children"]):
        record["children"].append({"stage": stage, "kind": kind, "job_id": job_id, "submission_outcome": outcome,
                                   "submitted_at": _utc_now()})


def _await_identity_child(store, record, stage, code) -> Dict[str, Any]:
    child = _identity_child(store, record["match_id"], record["stages"][stage]["child_job_id"])
    record["stages"][stage]["child_progress_pct"] = child["progress_pct"]
    record["stages"][stage]["child_stage"] = child["current_stage"]
    if child["status"] in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
        raise _Wait()
    if child["status"] != JobStatus.COMPLETED.value:
        raise _Fail(code, f"Child {record['stages'][stage]['child_job_id']} ended {child['status']}: "
                          f"{child['error_message']}", detail={"child_job_id": record["stages"][stage]["child_job_id"]})
    return child


def _handle(store: LocalStorageService, record: Dict[str, Any], ports: WorkflowPorts) -> None:
    stage = record["stage"]
    request = WorkflowRequest.model_validate(record["request"])
    entry = _start_stage(record, stage)
    match_id = record["match_id"]
    source = record.get("source_job_id")

    if stage == "INPUT_ANALYSIS":
        latest = store.get_latest_preprocessing_summary(match_id)
        if latest and latest.get("latest_analysis_id"):
            analysis = store.get_preprocessing_run(match_id, str(latest["latest_analysis_id"]))
            readiness = analysis.get("readiness") or {}
            if not analysis.get("is_stale") and readiness.get("state") not in (None, "BLOCKED"):
                if readiness.get("state") == "NEEDS_OPERATOR_REVIEW" and not request.cv.acknowledge_warnings:
                    raise _Fail("INPUT_WARNINGS_REQUIRE_ACKNOWLEDGEMENT", "Input Analysis needs operator review; "
                                "resubmit with cv.acknowledge_warnings=true.", retry_eligible=False)
                return _finish_stage(record, stage, "REUSED_EXISTING_ANALYSIS", analysis_id=latest["latest_analysis_id"])
            if analysis.get("is_stale") is False and readiness.get("state") == "BLOCKED":
                raise _Fail("INPUT_BLOCKED", "Input Analysis reports BLOCKED inputs.", retry_eligible=False)
        if entry.get("child_job_id"):
            job = store.get_job(entry["child_job_id"], match_id=match_id)
            if job["status"] in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
                raise _Wait()
            if job["status"] != JobStatus.COMPLETED.value:
                raise _Fail("INPUT_ANALYSIS_FAILED", f"Input analysis {entry['child_job_id']} ended {job['status']}.")
            raise _Wait()   # completed: the next pass reads the fresh analysis summary
        if ports.submit_analysis is None:
            raise _Fail("INPUT_ANALYSIS_UNAVAILABLE", "No input-analysis runner is available.", retry_eligible=False)
        _adopt(record, stage, "input_analysis", ports.submit_analysis(store, match_id), "CREATED")
        raise _Wait()

    if stage == "CV_QUEUED":
        if not entry.get("child_job_id"):
            adopted = [j for j in store.list_match_jobs(match_id)
                       if j.get("pipeline_id") != "input_analysis" and (j.get("created_at") or "") >= record["created_at"]
                       and j.get("status") in (JobStatus.QUEUED.value, JobStatus.RUNNING.value, JobStatus.COMPLETED.value)]
            if adopted:   # crash after CV submission but before this stage was recorded: re-adopt, never resubmit
                _adopt(record, stage, "cv_job", sorted(adopted, key=lambda j: j["created_at"])[-1]["job_id"], "ADOPTED")
            else:
                if ports.submit_cv is None:
                    raise _Fail("CV_SUBMISSION_UNAVAILABLE", "No CV submitter is registered.", retry_eligible=False)
                _adopt(record, stage, "cv_job", ports.submit_cv(store, match_id, request.cv), "CREATED")
        record["stages"]["CV_RUNNING"]["child_job_id"] = entry["child_job_id"]
        return _finish_stage(record, stage, "SUBMITTED", child_job_id=entry["child_job_id"])

    if stage == "CV_RUNNING":
        job = store.get_job(entry["child_job_id"], match_id=match_id)
        entry["child_progress_pct"], entry["child_stage"] = job.get("progress_pct"), job.get("current_stage")
        if job["status"] in (JobStatus.QUEUED.value, JobStatus.RUNNING.value):
            raise _Wait()
        if job["status"] != JobStatus.COMPLETED.value:
            raise _Fail("CV_EXECUTION_FAILED", f"CV job {job['job_id']} ended {job['status']}: {job.get('error_message')}")
        record["source_job_id"] = job["job_id"]
        return _finish_stage(record, stage, "COMPLETED", cv_job_id=job["job_id"])

    if stage == "TRACKLETS_READY":
        out = store.get_job_output_dir(match_id, source)
        if not (out / "stage_9_final.parquet").is_file():
            raise _Fail("INCOMPATIBLE_ARTIFACTS", "Stage 9 output is missing for the source CV job.", retry_eligible=False)
        from .media_clock import resolve_media_clock

        clock = resolve_media_clock(store, match_id, source)
        return _finish_stage(record, stage, "VERIFIED", stage_9=True,
                             media_clock=clock.provenance() if clock is not None else None)

    if stage == "EVIDENCE_RUNNING":
        if not entry.get("child_job_id"):
            from .evidence_access import load_evidence

            try:
                evidence, stale = load_evidence(store, match_id, source, "samples")
            except StorageError:
                evidence, stale = None, True
            index = store.get_job_output_dir(match_id, source) / "identity" / "tracklets_index.json"
            if evidence is not None and not stale and index.is_file():
                return _finish_stage(record, stage, "REUSED_EXISTING_EVIDENCE")
            _, body = gj.submit(store, match_id, gj.IdentityGenerationConfig(job_id=source),
                                enqueue=ports.enqueue_identity)
            _adopt(record, stage, "identity_generation", body["identity_job_id"], body.get("outcome", "CREATED"))
        _await_identity_child(store, record, stage, "EVIDENCE_GENERATION_FAILED")
        return _finish_stage(record, stage, "COMPLETED")

    if stage == "MEMORY_RUNNING":
        from .player_memory import PlayerIdentityMemory

        manifest, health = PlayerIdentityMemory(match_id, store=store)._load()
        if health == "READY":
            return _finish_stage(record, stage, "REUSED_READY_MEMORY", memory_revision=manifest["memory_revision"])
        # Memory refresh runs inside the reconciliation job's prerequisite chaining (existing service, writer lock
        # inside the worker); the orchestrator never rebuilds memory itself.
        return _finish_stage(record, stage, "COMPLETED", memory_health_before=health,
                             handled_by="RECONCILIATION_PREREQUISITES (ensure_prerequisites=true)")

    if stage == "RECONCILIATION_RUNNING":
        from . import reconciliation_jobs as rj

        if not entry.get("child_job_id"):
            try:
                _, body = rj.submit(store, match_id, source, rj.ReconciliationJobRequest(
                    reconciliation_mode="RETROSPECTIVE", ensure_prerequisites=True), enqueue=ports.enqueue_identity)
            except rj.PrerequisiteError as exc:
                raise _Fail("MEMORY_RECOVERY_REQUIRED" if exc.code.startswith("MEMORY_") else "EVIDENCE_GENERATION_FAILED",
                            str(exc)) from None
            _adopt(record, stage, "reconciliation", body["identity_job_id"], body.get("outcome", "CREATED"))
        child = _await_identity_child(store, record, stage, "RECONCILIATION_FAILED")
        result = child["result"] or {}
        record["outputs"]["reconciliation_run_id"] = result.get("reconciliation_run_id")
        record["outputs"]["memory_revision"] = result.get("memory_revision")
        return _finish_stage(record, stage, "COMPLETED", reconciliation_run_id=result.get("reconciliation_run_id"))

    if stage == "GROUPING_RUNNING":
        from . import grouping_jobs as gpj

        if not entry.get("child_job_id"):
            job_request = request.grouping_job_request(record["outputs"].get("reconciliation_run_id"))
            try:
                _, body = gpj.submit(store, match_id, source, job_request, enqueue=ports.enqueue_identity)
            except StorageValidationError as exc:
                raise _Fail("GROUPING_INPUT_INCOMPATIBLE", str(exc), retry_eligible=False) from None
            _adopt(record, stage, "grouping_proposals", body["identity_job_id"], body.get("outcome", "CREATED"))
            entry["grouping_config_fingerprint"] = job_request.config().fingerprint()
        child = _await_identity_child(store, record, stage, "GROUPING_FAILED")
        record["outputs"]["proposal_run_id"] = (child["result"] or {}).get("proposal_run_id")
        record["outputs"]["proposal_summary"] = (child["result"] or {}).get("summary")
        return _finish_stage(record, stage, "COMPLETED", proposal_run_id=record["outputs"]["proposal_run_id"])

    if stage == "PROPOSALS_READY":
        from .grouping import GroupingProposalService

        fresh = GroupingProposalService(match_id, store=store).freshness(record["outputs"]["proposal_run_id"])
        if fresh["status"] != "CURRENT":
            if record.get("stale_recoveries", 0) >= 2:
                raise _Fail("STALE_DEPENDENCIES", f"Proposal run stale: {fresh['changed_dependencies']}",
                            detail={"recovery": "RECOVERY_REQUIRED"})
            record["stale_recoveries"] = record.get("stale_recoveries", 0) + 1
            for s in ("RECONCILIATION_RUNNING", "GROUPING_RUNNING", "PROPOSALS_READY"):
                record["stages"][s] = {"status": "PENDING", "previous_stale": fresh["changed_dependencies"]}
            record["stage"] = "RECONCILIATION_RUNNING"
            return None
        return _finish_stage(record, stage, "CURRENT")

    if stage == "PREVIEW_RENDERING":
        from .video_outputs import RenderRequest, submit as submit_render

        if not entry.get("child_job_id"):
            mode = "RAW" if request.processing_profile == "RAW_TRACKING" else "PROPOSED"
            render_request = RenderRequest(mode=mode, proposal_run_id=record["outputs"].get("proposal_run_id"),
                                           scale=request.render.scale, codec=request.render.codec,
                                           include_audio=request.render.include_audio)
            try:
                _, body = submit_render(store, match_id, source, render_request, enqueue=ports.enqueue_identity)
            except StorageConflictError as exc:
                raise _Fail("STALE_DEPENDENCIES", str(exc)) from None
            _adopt(record, stage, "video_render", body["identity_job_id"], body.get("outcome", "CREATED"))
        child = _await_identity_child(store, record, stage, "RENDERING_FAILED")
        record["outputs"]["render_id"] = (child["result"] or {}).get("render_id")
        record["outputs"]["video_mode"] = "RAW" if request.processing_profile == "RAW_TRACKING" else "PROPOSED"
        return _finish_stage(record, stage, "COMPLETED", render_id=record["outputs"]["render_id"])

    if stage == "COMPLETED":
        summary = record["outputs"].get("proposal_summary") or {}
        audit = store.safe_resolve(Path("matches") / match_id / "reviews" / "audit_history.jsonl")
        record["review_readiness"] = {
            "status": "READY_FOR_OPTIONAL_REVIEW" if record["outputs"].get("proposal_run_id") else "NO_PROPOSALS",
            "identity_verification": "HAS_AUTHORITATIVE_DECISIONS" if audit.is_file() and audit.stat().st_size
            else "NOT_REVIEWED",
            "proposal_groups": summary.get("proposal_groups"),
            "review_required_groups": (summary.get("groups_by_status") or {}).get("REVIEW_REQUIRED"),
            "note": "Processing is complete; machine proposals await optional human review via identity events."}
        entry.pop("_t0", None)
        entry.update(status="COMPLETED", completed_at=_utc_now(), outcome="COMPLETED")
        record["status"] = "COMPLETED"
        record["completed_at"] = _utc_now()
        return None
    raise _Fail("UNKNOWN_STAGE", f"Unknown stage {stage}", retry_eligible=False)


def advance(store: LocalStorageService, match_id: str, workflow_id: str, *,
            ports: Optional[WorkflowPorts] = None, max_steps: int = 32) -> Dict[str, Any]:
    """Advance as far as possible without waiting. Holds only the per-workflow lock (non-blocking)."""
    ports = ports or production_ports()
    try:
        with interprocess_lock(_lock(store, match_id, workflow_id), timeout=0.0, label="workflow"):
            record = read_workflow(store, match_id, workflow_id)
            for _ in range(max_steps):
                if record["status"] != "RUNNING":
                    break
                before = record["stage"]
                try:
                    _handle(store, record, ports)
                except _Wait:
                    _write(store, record)
                    break
                except (StorageError, OSError, ValueError) as exc:   # unexpected child/submission error: explicit
                    fail = _Fail("ORCHESTRATION_ERROR", f"{type(exc).__name__}: {exc}")
                    record["stages"][before]["status"] = "FAILED"
                    record["stages"][before].pop("_t0", None)
                    record.update(status="FAILED", failure={"stage": before, "code": fail.code, "message": fail.message,
                                                            "retry_eligible": True, "at": _utc_now()})
                    _write(store, record, {"type": "stage_failed", "stage": before, "code": fail.code})
                    break
                except _Fail as fail:
                    record["stages"][before]["status"] = "FAILED"
                    record["stages"][before].pop("_t0", None)
                    record.update(status="RECOVERY_REQUIRED" if fail.detail.get("recovery") else "FAILED",
                                  failure={"stage": before, "code": fail.code, "message": fail.message,
                                           "retry_eligible": fail.retry_eligible, **fail.detail, "at": _utc_now()})
                    _write(store, record, {"type": "stage_failed", "stage": before, "code": fail.code})
                    break
                _write(store, record, {"type": "stage_transition", "from": before, "to": record["stage"],
                                       "status": record["status"]})
            return record
    except StorageLockTimeoutError:
        return read_workflow(store, match_id, workflow_id)


def status_view(store: LocalStorageService, record: Dict[str, Any]) -> Dict[str, Any]:
    """Read-only progress view for clients (child progress, stage durations, failure and retry eligibility)."""
    stages = []
    for name in record["plan"]:
        entry = {k: v for k, v in record["stages"].get(name, {}).items() if not k.startswith("_")}
        if entry.get("status") == "RUNNING" and entry.get("child_progress_pct") is None:
            entry["progress"] = "INDETERMINATE"
        stages.append({"stage": name, **entry})
    return {k: record.get(k) for k in ("workflow_id", "match_id", "status", "stage", "processing_profile",
                                       "config_fingerprint", "source_job_id", "source_video_sha256", "started_from",
                                       "outputs", "failure", "attempts", "review_readiness", "created_at",
                                       "updated_at", "completed_at", "authoritative_events_created", "children")} | {
        "stages": stages, "completed_stages": [s["stage"] for s in stages if s.get("status") in ("COMPLETED", "SKIPPED")],
        "retry_eligible": bool(record.get("failure") and record["failure"].get("retry_eligible")),
        "outputs_ready": record["status"] == "COMPLETED",
        # Read-only: a completed workflow's outputs can later become STALE (dependency change, missing run/video);
        # an identical resubmission then starts a new execution that reuses every still-valid stage.
        "outputs_freshness": ("CURRENT" if outputs_current(store, record) else "STALE")
        if record["status"] == "COMPLETED" else "NOT_APPLICABLE"}


# ---------------------------------------------------------------------------------------------------------------
# Runner thread (API process) and startup recovery
# ---------------------------------------------------------------------------------------------------------------
def active_workflows(store: LocalStorageService) -> List[Tuple[str, str]]:
    found = []
    for match_dir in store._iter_match_dirs():
        root = match_dir / WORKFLOW_DIR
        if not root.is_dir():
            continue
        for d in sorted(root.iterdir()):
            path = d / "workflow.json"
            if path.is_file():
                try:
                    if json.loads(path.read_bytes()).get("status") in ACTIVE_STATUSES:
                        found.append((match_dir.name, d.name))
                except ValueError:
                    continue
    return found


class WorkflowRunner:
    def __init__(self, interval_seconds: float = 2.0, ports: Optional[WorkflowPorts] = None):
        self.interval = interval_seconds
        self.ports = ports
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="sportsalgo-workflows", daemon=True)
            self._thread.start()

    def tick(self) -> int:
        store = get_local_store()
        count = 0
        for match_id, workflow_id in active_workflows(store):
            try:
                advance(store, match_id, workflow_id, ports=self.ports)
                count += 1
            except Exception:  # noqa: BLE001 - one workflow must never stop the others
                continue
        return count

    def _loop(self) -> None:
        while not self._stop.wait(self.interval):
            self.tick()

    def stop(self) -> None:
        self._stop.set()


_RUNNER: Optional[WorkflowRunner] = None


def get_workflow_runner() -> WorkflowRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = WorkflowRunner()
    return _RUNNER


__all__ = ["CvSettings", "PROFILES", "RenderSettings", "STAGES", "WorkflowPorts", "WorkflowPreflightError",
           "WorkflowRequest", "WorkflowRunner", "advance", "cancel_workflow", "get_workflow_runner", "list_workflows",
           "preflight", "read_workflow", "register_cv_submitter", "retry_workflow", "status_view", "submit_workflow"]

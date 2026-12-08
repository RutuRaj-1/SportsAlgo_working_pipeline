"""Bounded single-worker local executor for Prompt 04 Input Intelligence."""

from __future__ import annotations

import datetime
import threading
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional

from src.storage import (
    JobStatus,
    LocalStorageService,
    get_local_store,
    register_active_job,
    unregister_active_job,
)
from src.storage.schemas import JobEvent

from .input_analyzer import MatchInputAnalyzer
from .input_schemas import SamplingConfig


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


class InputAnalysisRunner:
    """
    Single-worker bounded executor compatible with LocalStorageService's
    single-process threading.RLock model. Extensible for future Prompt 05 jobs.
    """

    def __init__(self, store: Optional[LocalStorageService] = None) -> None:
        self._fixed_store = store
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sportsalgo-input")
        self._lock = threading.RLock()
        self._futures: Dict[str, Future] = {}

    def _get_store(self) -> LocalStorageService:
        return self._fixed_store if self._fixed_store is not None else get_local_store()

    def submit_analysis(
        self,
        match_id: str,
        *,
        sampling_config: Optional[SamplingConfig] = None,
    ) -> tuple[Dict[str, Any], Future]:
        """Accept an input analysis request, create queued job & run dir, and enqueue bounded execution."""
        store = self._get_store()
        store.get_match(match_id)  # Validate match exists up front

        analysis_id = f"ana_{uuid.uuid4().hex[:10]}"
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        cfg = (sampling_config or SamplingConfig()).model_dump(mode="json")
        cfg["analysis_id"] = analysis_id

        run_dir = store.allocate_preprocessing_run_dir(match_id, analysis_id)
        job = store.create_job(
            match_id,
            job_id=job_id,
            job_type="input_analysis",
            pipeline_id="input_analysis",
            pipeline_name="Match Input Intelligence & Pre-Processing",
            configuration=cfg,
            status=JobStatus.QUEUED,
            current_stage="Accepted & Queued",
            progress_pct=None,
        )

        accept_evt = JobEvent(
            timestamp=_utc_now(),
            event_type="job_accepted",
            status=JobStatus.QUEUED,
            message=f"Input analysis {analysis_id} (job {job_id}) accepted.",
            details={"analysis_id": analysis_id, "job_id": job_id},
        )
        store.append_preprocessing_event(match_id, analysis_id, accept_evt)
        store.append_job_event(
            match_id,
            job_id,
            event_type="job_accepted",
            status=JobStatus.QUEUED,
            message=accept_evt.message,
            details=accept_evt.details,
        )

        with self._lock:
            register_active_job(job_id)
            fut = self._executor.submit(
                self._run_worker,
                store,
                match_id,
                job_id,
                analysis_id,
                run_dir,
                sampling_config or SamplingConfig(),
            )
            self._futures[job_id] = fut

        return {
            "ok": True,
            "match_id": match_id,
            "job_id": job_id,
            "analysis_id": analysis_id,
            "status": job.status.value,
            "current_stage": job.current_stage,
            "message": f"Input analysis job {job_id} queued.",
        }, fut

    def submit_and_wait(
        self,
        match_id: str,
        *,
        sampling_config: Optional[SamplingConfig] = None,
    ) -> Dict[str, Any]:
        """Submit analysis onto the bounded queue and block until completion."""
        meta, fut = self.submit_analysis(match_id, sampling_config=sampling_config)
        result = fut.result()
        return {"submission": meta, "analysis": result}

    def _run_worker(
        self,
        store: LocalStorageService,
        match_id: str,
        job_id: str,
        analysis_id: str,
        run_dir: Path,
        sampling_config: SamplingConfig,
    ) -> Dict[str, Any]:
        log_file = run_dir / "logs" / "analysis.log"

        def record_stage(event_type: str, message: str, status: JobStatus = JobStatus.RUNNING) -> None:
            now = _utc_now()
            stage_label = event_type.replace("_", " ").title()
            store.update_job(
                match_id,
                job_id,
                status=status,
                current_stage=stage_label,
            )
            evt = JobEvent(
                timestamp=now,
                event_type=event_type,
                status=status,
                message=message,
                details={"analysis_id": analysis_id},
            )
            store.append_job_event(
                match_id,
                job_id,
                event_type=event_type,
                status=status,
                message=message,
                details={"analysis_id": analysis_id},
            )
            store.append_preprocessing_event(match_id, analysis_id, evt)
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"[{now}] [{status.value}] {event_type}: {message}\n")

        try:
            analyzer = MatchInputAnalyzer(store)
            bundle = analyzer.analyze_match_inputs(
                match_id,
                analysis_id=analysis_id,
                job_id=job_id,
                sampling_config=sampling_config,
                on_stage=lambda evt_t, msg: record_stage(evt_t, msg, JobStatus.RUNNING),
            )
            readiness_state = (bundle.get("readiness") or {}).get("state", "COMPLETED")
            completed_at = _utc_now()
            store.update_job(
                match_id,
                job_id,
                status=JobStatus.COMPLETED,
                progress_pct=100,
                current_stage=f"Completed ({readiness_state})",
                completed_at=completed_at,
            )
            done_msg = f"Input analysis {analysis_id} completed with readiness state {readiness_state}."
            done_evt = JobEvent(
                timestamp=completed_at,
                event_type="job_completed",
                status=JobStatus.COMPLETED,
                message=done_msg,
                details={"analysis_id": analysis_id, "readiness_state": readiness_state},
            )
            store.append_job_event(
                match_id,
                job_id,
                event_type="job_completed",
                status=JobStatus.COMPLETED,
                message=done_msg,
                details=done_evt.details,
            )
            store.append_preprocessing_event(match_id, analysis_id, done_evt)
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"[{completed_at}] [completed] job_completed: {done_msg}\n")
            return bundle
        except Exception as exc:
            failed_at = _utc_now()
            err_msg = f"Input analysis failed: {exc}"
            try:
                store.update_job(
                    match_id,
                    job_id,
                    status=JobStatus.FAILED,
                    current_stage="Failed",
                    completed_at=failed_at,
                    error_message=err_msg,
                )
                fail_evt = JobEvent(
                    timestamp=failed_at,
                    event_type="job_failed",
                    status=JobStatus.FAILED,
                    message=err_msg,
                    details={"analysis_id": analysis_id},
                )
                store.append_job_event(
                    match_id,
                    job_id,
                    event_type="job_failed",
                    status=JobStatus.FAILED,
                    message=err_msg,
                    details=fail_evt.details,
                )
                store.append_preprocessing_event(match_id, analysis_id, fail_evt)
            except Exception:
                pass
            with open(log_file, "a", encoding="utf-8") as lf:
                lf.write(f"[{failed_at}] [failed] job_failed: {err_msg}\n")
            raise
        finally:
            unregister_active_job(job_id)

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is None:
            return None
        return fut.result(timeout=timeout)

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)


_RUNNER_LOCK = threading.Lock()
_DEFAULT_RUNNER: Optional[InputAnalysisRunner] = None


def get_input_runner() -> InputAnalysisRunner:
    global _DEFAULT_RUNNER
    with _RUNNER_LOCK:
        if _DEFAULT_RUNNER is None:
            _DEFAULT_RUNNER = InputAnalysisRunner()
        return _DEFAULT_RUNNER

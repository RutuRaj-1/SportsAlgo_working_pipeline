"""Bounded single-GPU subprocess runner for the SportsAlgo 9-stage CV pipeline."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.storage.local_store import (
    LocalStorageService,
    _utc_now,
    get_local_store,
    register_active_job,
    unregister_active_job,
)
from src.storage.process_lock import gpu_wait_seconds, gpu_worker_lock_path, interprocess_lock_waiting
from src.storage.schemas import JobStatus
from .job_config import EffectiveJobConfig

EVENT_PREFIX = "__SPORTSALGO_EVENT__:"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _sanitize_text(text: str) -> str:
    if not text:
        return text
    cleaned = text.replace(str(REPO_ROOT), "<repo>").replace(str(REPO_ROOT).replace("\\", "/"), "<repo>")
    try:
        home = str(Path.home())
        cleaned = cleaned.replace(home, "<home>").replace(home.replace("\\", "/"), "<home>")
    except Exception:
        pass
    return cleaned


class PipelineBusyError(RuntimeError):
    """Raised when attempting to enqueue a duplicate active CV job for the same match."""


def _resolve_worker_python() -> str:
    """Use current interpreter if it has full CV deps, else repo .venv_sportsalgo."""
    import importlib.util

    if importlib.util.find_spec("prtreid") is not None and importlib.util.find_spec("torch") is not None:
        return sys.executable
    venv_py = REPO_ROOT / ".venv_sportsalgo" / "Scripts" / "python.exe"
    if venv_py.is_file():
        return str(venv_py)
    venv_posix = REPO_ROOT / ".venv_sportsalgo" / "bin" / "python"
    if venv_posix.is_file():
        return str(venv_posix)
    return sys.executable


class PipelineRunner:
    """
    Executes CV pipeline jobs strictly sequentially (max_workers=1) inside isolated
    child Python processes so GPU VRAM, src.config env overrides, and logs stay clean.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sportsalgo-cv-worker")
        self._pending_or_active_matches: set[str] = set()
        self._futures: Dict[str, Future] = {}
        self._live_procs: Dict[str, subprocess.Popen] = {}
        self._shutdown_requested = False

    def is_match_busy(self, match_id: str, store: Optional[LocalStorageService] = None) -> bool:
        st = store or get_local_store()
        with self._lock:
            if match_id in self._pending_or_active_matches:
                return True
        for job in st.list_match_jobs(match_id):
            if job.get("job_type", "cv_pipeline") != "cv_pipeline" and job.get("pipeline_id") == "input_analysis":
                continue
            if job.get("pipeline_id") == "input_analysis":
                continue
            if job.get("status") in {JobStatus.QUEUED.value, JobStatus.RUNNING.value}:
                return True
        return False

    def submit_cv_job(
        self,
        *,
        store: LocalStorageService,
        match_id: str,
        pipeline_id: str,
        pipeline_name: str,
        effective_config: EffectiveJobConfig,
        video_abs_path: Path,
        acknowledge_warnings: bool = False,
        input_analysis_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._shutdown_requested:
                raise RuntimeError("PipelineRunner is shutting down and cannot accept new jobs.")
            if self.is_match_busy(match_id, store):
                raise PipelineBusyError(
                    f"Match '{match_id}' already has a queued or running CV processing job."
                )

            cfg_snapshot = {
                **effective_config.parameters_snapshot,
                "config_version": effective_config.config_version,
                "pipeline_id": pipeline_id,
                "input_analysis_id": effective_config.input_analysis_id,
                "source_video_sha256": effective_config.source_video_sha256,
                "input_analysis_status": input_analysis_status,
                "acknowledge_warnings": acknowledge_warnings,
                "detector_backend": effective_config.detector_backend,
                "detector_sha256": effective_config.detector_sha256,
                "reid_model_path": effective_config.reid_model_path,
                "reid_sha256": effective_config.reid_sha256,
                "hardware_profile": effective_config.hardware_profile.model_dump(mode="json"),
                "identification_profile": effective_config.identification_profile.model_dump(mode="json"),
                "provenance": [p.model_dump(mode="json") for p in effective_config.provenance],
            }

            job = store.create_job(
                match_id,
                pipeline_id=pipeline_id,
                pipeline_name=pipeline_name,
                configuration=cfg_snapshot,
                job_type="cv_pipeline",
                status=JobStatus.QUEUED,
                current_stage="Queued (Waiting for Single-GPU Worker)",
                progress_pct=None,
            )

            out_dir = store.get_job_output_dir(match_id, job.job_id)
            effective_config.env_overrides["PIPELINE_CHECKPOINT_DIR"] = str(out_dir.resolve())
            spec_path = store.get_job_dir(match_id, job.job_id) / "job_spec.json"
            spec_payload = {
                "match_id": match_id,
                "job_id": job.job_id,
                "exp_id": f"{match_id}_{job.job_id}",
                "video_path": str(video_abs_path.resolve()),
                "output_dir": str(out_dir.resolve()),
                "effective_config": effective_config.model_dump(mode="json"),
            }
            spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

            self._pending_or_active_matches.add(match_id)
            store_root = store.root
            future = self._executor.submit(
                self._run_worker_task,
                store_root,
                match_id,
                job.job_id,
                spec_path,
                out_dir,
                dict(effective_config.env_overrides),
            )
            self._futures[job.job_id] = future
            return store.get_job(job.job_id, match_id=match_id)

    def recover_queued_jobs(self, store: Optional[LocalStorageService] = None) -> List[Dict[str, Any]]:
        """Re-enqueue persisted QUEUED cv_pipeline jobs that have a valid job_spec.json."""
        st = store or get_local_store()
        resumed: List[Dict[str, Any]] = []
        queued = st.list_queued_jobs(job_type="cv_pipeline")
        for job in queued:
            m_id = job["match_id"]
            j_id = job["job_id"]
            with self._lock:
                if self._shutdown_requested or j_id in self._futures:
                    continue
                job_dir = st.get_job_dir(m_id, j_id)
                spec_path = job_dir / "job_spec.json"
                if not spec_path.is_file():
                    st.update_job(
                        m_id,
                        j_id,
                        status=JobStatus.FAILED,
                        current_stage="Interrupted (Missing Job Spec)",
                        completed_at=_utc_now(),
                        error_message="Queued CV job could not resume after restart because job_spec.json is missing.",
                    )
                    continue
                out_dir = st.get_job_output_dir(m_id, j_id)
                spec_data = json.loads(spec_path.read_text(encoding="utf-8"))
                env_overrides = dict(spec_data.get("effective_config", {}).get("env_overrides", {}))
                self._pending_or_active_matches.add(m_id)
                future = self._executor.submit(
                    self._run_worker_task,
                    st.root,
                    m_id,
                    j_id,
                    spec_path,
                    out_dir,
                    env_overrides,
                )
                self._futures[j_id] = future
                resumed.append({"match_id": m_id, "job_id": j_id})
        return resumed

    def _run_worker_task(
        self,
        store_root: Path,
        match_id: str,
        job_id: str,
        spec_path: Path,
        out_dir: Path,
        env_overrides: Dict[str, str],
    ) -> None:
        st = LocalStorageService(store_root)
        register_active_job(job_id)
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        pipeline_log_path = out_dir / "logs" / "pipeline.log"

        child_env = os.environ.copy()
        for k, v in env_overrides.items():
            child_env[str(k)] = str(v)
        child_env["PYTHONUNBUFFERED"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"

        now_start = _utc_now()
        gpu_slot = ExitStack()
        try:
            st.update_job(
                match_id,
                job_id,
                status=JobStatus.RUNNING,
                started_at=now_start,
                current_stage="Launching Isolated CV Subprocess",
                progress_pct=None,
            )
            st.update_match(match_id, status="running")
            st.append_job_event(
                match_id,
                job_id,
                event_type="worker_started",
                status=JobStatus.RUNNING,
                message="Isolated CV worker process started on bounded single-GPU queue.",
            )

            def _waiting_for_gpu(_waited: float, first: bool) -> None:
                if first:
                    st.update_job(match_id, job_id, status=JobStatus.RUNNING,
                                  current_stage="Waiting for GPU worker slot (identity generation running)")

            # Task 3.1: host-wide single-GPU slot shared with identity-generation workers (separate processes).
            gpu_slot.enter_context(interprocess_lock_waiting(
                gpu_worker_lock_path(st), label="GPU worker slot", max_wait=gpu_wait_seconds(),
                on_wait=_waiting_for_gpu))

            worker_py = _resolve_worker_python()
            proc = subprocess.Popen(
                [worker_py, "-u", "-m", "src.pipeline.worker_entry", "--job-spec", str(spec_path)],
                cwd=str(REPO_ROOT),
                env=child_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            with self._lock:
                self._live_procs[job_id] = proc

            last_non_empty_lines: List[str] = []
            saw_completed_event = False
            saw_failed_event = False
            failed_msg: Optional[str] = None

            with open(pipeline_log_path, "a", encoding="utf-8") as plog:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\r\n")
                    if line.startswith(EVENT_PREFIX):
                        payload_str = line[len(EVENT_PREFIX) :]
                        try:
                            evt = json.loads(payload_str)
                        except Exception:
                            plog.write(line + "\n")
                            plog.flush()
                            st.append_job_log(match_id, job_id, line)
                            continue

                        etype = str(evt.get("event_type", "worker_event"))
                        stage_txt = str(evt.get("label") or evt.get("stage") or "Running")
                        msg = str(evt.get("message") or etype)
                        details = evt.get("details")

                        plog.write(f"[{etype}] {msg}\n")
                        plog.flush()
                        st.append_job_log(match_id, job_id, f"[{stage_txt}] {msg}")

                        if etype in {"stage_started", "preflight_completed", "model_loading_started"}:
                            st.update_job(
                                match_id,
                                job_id,
                                status=JobStatus.RUNNING,
                                current_stage=stage_txt,
                                progress_pct=None,
                            )
                        elif etype == "pipeline_completed":
                            saw_completed_event = True
                        elif etype == "pipeline_failed":
                            saw_failed_event = True
                            failed_msg = msg

                        st.append_job_event(
                            match_id,
                            job_id,
                            event_type=etype,
                            status=JobStatus.FAILED if etype == "pipeline_failed" else JobStatus.RUNNING,
                            message=msg,
                            details=details if isinstance(details, dict) else None,
                        )
                    else:
                        if line.strip():
                            last_non_empty_lines.append(line)
                            if len(last_non_empty_lines) > 30:
                                last_non_empty_lines.pop(0)
                        plog.write(line + "\n")
                        plog.flush()
                        if line.strip():
                            st.append_job_log(match_id, job_id, line)

            rc = proc.wait()
            if rc == 0 and not saw_failed_event:
                done_ts = _utc_now()
                st.update_job(
                    match_id,
                    job_id,
                    status=JobStatus.COMPLETED,
                    current_stage="Completed",
                    progress_pct=100,
                    completed_at=done_ts,
                    error_message=None,
                )
                st.update_match(match_id, status="completed")
                if not saw_completed_event:
                    st.append_job_event(
                        match_id,
                        job_id,
                        event_type="pipeline_completed",
                        status=JobStatus.COMPLETED,
                        message="CV pipeline worker exited cleanly (code 0).",
                    )
            else:
                fail_ts = _utc_now()
                tail = " | ".join(last_non_empty_lines[-5:]) if last_non_empty_lines else ""
                err_txt = _sanitize_text(
                    failed_msg or f"Worker process exited with non-zero code {rc}" + (f": {tail}" if tail else "")
                )
                st.update_job(
                    match_id,
                    job_id,
                    status=JobStatus.FAILED,
                    current_stage="Failed",
                    completed_at=fail_ts,
                    error_message=err_txt,
                )
                st.update_match(match_id, status="failed")
                if not saw_failed_event:
                    st.append_job_event(
                        match_id,
                        job_id,
                        event_type="pipeline_failed",
                        status=JobStatus.FAILED,
                        message=err_txt,
                    )
        except Exception as exc:
            err_txt = f"CV runner error: {exc}"
            st.append_job_log(match_id, job_id, f"[RUNNER_ERROR] {err_txt}")
            try:
                st.update_job(
                    match_id,
                    job_id,
                    status=JobStatus.FAILED,
                    current_stage="Failed",
                    completed_at=_utc_now(),
                    error_message=err_txt,
                )
                st.update_match(match_id, status="failed")
                st.append_job_event(
                    match_id,
                    job_id,
                    event_type="pipeline_failed",
                    status=JobStatus.FAILED,
                    message=err_txt,
                )
            except Exception:
                pass
        finally:
            gpu_slot.close()
            unregister_active_job(job_id)
            with self._lock:
                self._live_procs.pop(job_id, None)
                self._pending_or_active_matches.discard(match_id)

    def wait_for_job(self, job_id: str, timeout: Optional[float] = None) -> None:
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            fut.result(timeout=timeout)

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            self._shutdown_requested = True
            procs = list(self._live_procs.values())
        for p in procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        self._executor.shutdown(wait=wait, cancel_futures=not wait)


_RUNNER_LOCK = threading.Lock()
_GLOBAL_RUNNER: Optional[PipelineRunner] = None


def get_pipeline_runner() -> PipelineRunner:
    global _GLOBAL_RUNNER
    with _RUNNER_LOCK:
        if _GLOBAL_RUNNER is None:
            _GLOBAL_RUNNER = PipelineRunner()
        return _GLOBAL_RUNNER


def reset_pipeline_runner_for_tests(*, wait: bool = True) -> None:
    global _GLOBAL_RUNNER
    with _RUNNER_LOCK:
        if _GLOBAL_RUNNER is not None:
            _GLOBAL_RUNNER.shutdown(wait=wait)
            _GLOBAL_RUNNER = None

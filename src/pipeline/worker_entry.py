"""Isolated child-process entrypoint executing the 9-stage SportsAlgo CV pipeline."""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Optional

# CRITICAL on Windows: import torch before pandas/numpy/cv2 to prevent MKL DLL load collisions.
import torch  # noqa: E402

EVENT_PREFIX = "__SPORTSALGO_EVENT__:"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _sanitize_paths(text: str) -> str:
    if not text:
        return text
    cleaned = text.replace(str(REPO_ROOT), "<repo>")
    cleaned = cleaned.replace(str(REPO_ROOT).replace("\\", "/"), "<repo>")
    try:
        home_dir = str(Path.home())
        cleaned = cleaned.replace(home_dir, "<home>").replace(home_dir.replace("\\", "/"), "<home>")
    except Exception:
        pass
    return cleaned


def emit_event(event_type: str, **payload: Any) -> None:
    record = {"event_type": event_type, "ts": time.time(), **payload}
    print(f"{EVENT_PREFIX}{json.dumps(record, default=str)}", flush=True)


def _gpu_peak_mb() -> Optional[float]:
    if not torch.cuda.is_available():
        return None
    try:
        return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    except Exception:
        return None


def _reset_gpu_cache_and_stats() -> None:
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


def _stage_row_count(parquet_path: Optional[Path]) -> Optional[int]:
    if parquet_path is None or not parquet_path.is_file():
        return None
    import pandas as pd  # local import after torch

    try:
        return int(len(pd.read_parquet(parquet_path)))
    except Exception:
        return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="SportsAlgo isolated CV worker")
    parser.add_argument("--job-spec", required=True, help="Path to job_spec.json")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    spec_path = Path(args.job_spec).resolve()
    spec: Dict[str, Any] = json.loads(spec_path.read_text(encoding="utf-8"))

    match_id: str = spec["match_id"]
    job_id: str = spec["job_id"]
    exp_id: str = spec["exp_id"]
    video_path: str = spec["video_path"]
    output_dir = Path(spec["output_dir"]).resolve()
    effective_cfg: Dict[str, Any] = spec["effective_config"]
    env_overrides: Dict[str, str] = effective_cfg["env_overrides"]

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "diagnostics").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)

    # Persist sanitized effective_config.json snapshot before pipeline starts
    safe_effective = {
        k: v
        for k, v in effective_cfg.items()
        if k != "env_overrides"
    }
    safe_effective["env_overrides_sanitized"] = {
        k: ("<job_output_dir>" if k == "PIPELINE_CHECKPOINT_DIR" else v)
        for k, v in env_overrides.items()
    }
    (output_dir / "effective_config.json").write_text(json.dumps(safe_effective, indent=2), encoding="utf-8")

    # Apply per-job environment BEFORE importing src.config / stage modules!
    for k, v in env_overrides.items():
        os.environ[str(k)] = str(v)
    os.environ["SPORTSALGO_JOB_ID"] = str(job_id)

    import cv2
    import pandas as pd  # noqa: F401
    from src.exp_det_track import (
        stage_1_detect,
        stage_2_nms,
        stage_2b_embed,
        stage_3_track_forward,
        stage_4_track_backward,
        stage_5_merge_tracks,
        stage_5c_split,
        stage_6_aflink,
        stage_7_backfill,
        stage_8_smooth,
        stage_9_emit,
    )
    from src.pipeline.evaluator import evaluate_tracking_outputs
    from src.pipeline.context_snapshots import ContextSampler
    from src.pipeline.model_registry import compute_sha256

    # Preflight video & detector verification
    v_path = Path(video_path)
    if not v_path.is_file() or v_path.stat().st_size == 0:
        raise FileNotFoundError(f"Match video file missing or empty: {video_path}")
    source_sha = effective_cfg.get("source_video_sha256")
    if source_sha and compute_sha256(v_path) != source_sha:
        raise RuntimeError("The source video changed after the job was submitted.")

    cap = cv2.VideoCapture(str(v_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV cannot open video file: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if frame_count <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid video dimensions/frames: frames={frame_count}, size={width}x{height}")

    det_abs = (REPO_ROOT / effective_cfg["detector_model_path"]).resolve()
    if not det_abs.is_file():
        raise FileNotFoundError(f"Verified detector missing: {effective_cfg['detector_model_path']}")

    emit_event(
        "preflight_completed",
        stage="Preflight",
        message=f"Preflight passed ({frame_count} frames @ {fps:.2f} fps, {width}x{height}, CUDA={torch.cuda.is_available()}).",
        details={
            "frame_count": frame_count,
            "fps": round(fps, 3),
            "width": width,
            "height": height,
            "cuda_available": torch.cuda.is_available(),
            "device": effective_cfg["hardware_profile"]["device_name"],
            "detector_model_path": effective_cfg["detector_model_path"],
            "reid_backend": effective_cfg.get("reid_backend"),
        },
    )

    timings: Dict[str, float] = {}
    overall_peak_vram = 0.0

    def run_stage(stage_key: str, stage_label: str, fn: Callable[[], Optional[Path]], *, gpu_heavy: bool = False) -> Optional[Path]:
        nonlocal overall_peak_vram
        emit_event(
            "stage_started",
            stage=stage_key,
            label=stage_label,
            message=f"Starting {stage_label}...",
        )
        if gpu_heavy and torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        t0 = time.perf_counter()
        out_path = fn()
        elapsed = time.perf_counter() - t0
        timings[stage_key] = elapsed
        peak_mb = _gpu_peak_mb() if gpu_heavy else None
        if peak_mb is not None:
            overall_peak_vram = max(overall_peak_vram, peak_mb)
        rows = _stage_row_count(out_path)
        if gpu_heavy:
            _reset_gpu_cache_and_stats()
        emit_event(
            "stage_completed",
            stage=stage_key,
            label=stage_label,
            message=f"Completed {stage_label} in {elapsed:.2f}s" + (f" ({rows} rows)" if rows is not None else ""),
            details={
                "elapsed_sec": round(elapsed, 3),
                "row_count": rows,
                "output_file": out_path.name if out_path else None,
                "peak_vram_mb": peak_mb,
            },
        )
        return out_path

    # Stage 1: Detection
    sampler = None
    if math.isfinite(fps) and fps > 0 and source_sha:
        sampler = ContextSampler(output_dir, match_id, job_id, source_sha,
                                 fps, frame_count, effective_cfg.get("context_snapshot_interval_seconds", 20))
    else:
        emit_event("context_snapshots_warning", message="Snapshots require source FPS and a video checksum.")
    emit_event(
        "model_loading_started",
        stage="stage_1",
        message=f"Loading YOLO detector {effective_cfg['detector_model_path']}...",
    )
    run_stage(
        "stage_1",
        "Stage 1: Detection",
        lambda: stage_1_detect.run(video_path=str(v_path), exp_id=exp_id, force_rerun=True, on_frame=sampler),
        gpu_heavy=True,
    )

    if sampler is not None:
        try:
            snapshots = sampler.finish()
        except OSError:
            emit_event("context_snapshots_warning", message="Context snapshot manifest could not be written.")
        else:
            emit_event(
                "context_snapshots_warning" if snapshots.failed_snapshots else "context_snapshots_completed",
                message=f"Saved {snapshots.successful_snapshots} context thumbnails; {snapshots.failed_snapshots} failed.",
                details=snapshots.model_dump(exclude={"snapshots"}),
            )

    # Stage 2: NMS
    run_stage(
        "stage_2",
        "Stage 2: NMS Filtering",
        lambda: stage_2_nms.run(exp_id=exp_id, force_rerun=True),
    )

    # Stage 2b: Swin6 Re-ID Embeddings (when enabled)
    if str(env_overrides.get("REID_EMBED_ENABLED", "0")) == "1":
        emit_event(
            "model_loading_started",
            stage="stage_2b",
            message=f"Loading Swin6 Re-ID model ({effective_cfg.get('reid_backend')})...",
        )
        run_stage(
            "stage_2b",
            "Stage 2b: Swin6 Re-ID Extraction",
            lambda: stage_2b_embed.run(video_path=str(v_path), exp_id=exp_id, force_rerun=True),
            gpu_heavy=True,
        )
    else:
        emit_event(
            "stage_skipped",
            stage="stage_2b",
            message="Stage 2b skipped (REID_EMBED_ENABLED=0 for selected pipeline/condition).",
        )

    # Stage 3: Forward Tracking
    run_stage(
        "stage_3",
        f"Stage 3: Forward Tracking ({effective_cfg['tracker_backend']})",
        lambda: stage_3_track_forward.run(video_path=str(v_path), exp_id=exp_id, force_rerun=True),
    )

    # Stage 4: Backward Tracking
    run_stage(
        "stage_4",
        f"Stage 4: Backward Tracking ({effective_cfg['tracker_backend']})",
        lambda: stage_4_track_backward.run(video_path=str(v_path), exp_id=exp_id, force_rerun=True),
    )

    # Stage 5: Forward-Backward Track Merge
    run_stage(
        "stage_5",
        "Stage 5: Track Merge & Dedup",
        lambda: stage_5_merge_tracks.run(exp_id=exp_id, force_rerun=True),
    )

    # Optional Stage 5c if enabled
    if str(env_overrides.get("STAGE5_SPLIT_ENABLED", "0")) == "1":
        run_stage(
            "stage_5c",
            "Stage 5c: Purity Split",
            lambda: stage_5c_split.run(exp_id=exp_id, force_rerun=True),
        )

    # Stage 6: AFLink Stitching
    run_stage(
        "stage_6",
        "Stage 6: AFLink Tracklet Stitching",
        lambda: stage_6_aflink.run(exp_id=exp_id, force_rerun=True),
    )

    # Stage 7: Gap Backfill
    run_stage(
        "stage_7",
        "Stage 7: Gap Backfill",
        lambda: stage_7_backfill.run(
            exp_id=exp_id,
            force_rerun=True,
            video_path=str(v_path),
            model_path=str(det_abs),
        ),
        gpu_heavy=True,
    )

    # Stage 8: Trajectory Smoothing
    smooth_method = str(env_overrides.get("SMOOTHING_METHOD", "gsi"))
    gsi_tau = int(env_overrides.get("GSI_TAU", "10"))
    run_stage(
        "stage_8",
        f"Stage 8: Trajectory Smoothing ({smooth_method}, tau={gsi_tau})",
        lambda: stage_8_smooth.run(exp_id=exp_id, force_rerun=True, method=smooth_method, tau=gsi_tau),
    )

    # Stage 9: Final Emit
    run_stage(
        "stage_9",
        "Stage 9: Final Emit",
        lambda: stage_9_emit.run(exp_id=exp_id, force_rerun=True),
    )

    extra_rels = ["effective_config.json"]
    if str(env_overrides.get("RENDER_ANNOTATED_VIDEO", "1")) == "1":
        overlay_out = output_dir / "annotated_overlay.mp4"
        emit_event(
            "stage_started",
            stage="render_overlay",
            label="Render Annotated Video",
            message="Rendering annotated_overlay.mp4 from stage_9_final.parquet...",
        )
        t_overlay = time.perf_counter()
        try:
            from src.exp_det_track.render_overlay import render as render_annotated_overlay
            from src.identity import resolve_overlay_identity_map

            overlay_identity = resolve_overlay_identity_map(match_id, job_id, store=store)
            render_annotated_overlay(
                exp_id=str(output_dir),
                video_path=str(v_path),
                out_path=str(overlay_out),
                identity_overlay=overlay_identity,
            )
            if overlay_out.is_file():
                meta_payload = {
                    "schema_version": "1.0.0",
                    "match_id": match_id,
                    "job_id": job_id,
                    "source_video_sha256": overlay_identity.get("source_video_sha256") or effective_cfg.source_video_sha256,
                    "reconciliation_run_id": overlay_identity.get("reconciliation_run_id"),
                    "identity_mapping_revision": overlay_identity.get("identity_mapping_revision"),
                    "verified_tracklets_count": overlay_identity.get("verified_tracklets_count", 0),
                    "verified_players_count": overlay_identity.get("verified_players_count", 0),
                    "generated_at": _utc_now(),
                }
                (output_dir / "annotated_overlay_meta.json").write_text(
                    json.dumps(meta_payload, indent=2),
                    encoding="utf-8",
                )
                extra_rels.extend(["annotated_overlay.mp4", "annotated_overlay_meta.json"])
            dt_overlay = round(time.perf_counter() - t_overlay, 3)
            timings["render_overlay"] = dt_overlay
            if overlay_out.is_file():
                emit_event(
                    "stage_completed",
                    stage="render_overlay",
                    label="Render Annotated Video",
                    elapsed_sec=dt_overlay,
                    message=f"Render Annotated Video completed in {dt_overlay:.2f}s (annotated_overlay.mp4).",
                )
        except Exception as overlay_exc:
            dt_overlay = round(time.perf_counter() - t_overlay, 3)
            timings["render_overlay"] = dt_overlay
            emit_event(
                "stage_completed",
                stage="render_overlay",
                label="Render Annotated Video",
                elapsed_sec=dt_overlay,
                warning=_sanitize_paths(f"Annotated overlay export skipped/failed: {overlay_exc}"),
                message=_sanitize_paths(f"Render Annotated Video skipped after tracking completed: {overlay_exc}"),
            )

    # Evaluation & Artifact Manifest
    emit_event("stage_started", stage="evaluation", label="Diagnostics & Manifest", message="Computing Parquet diagnostics and manifest...")
    if (output_dir / "logs" / "pipeline.log").is_file():
        extra_rels.append("logs/pipeline.log")

    metrics, manifest = evaluate_tracking_outputs(
        output_dir,
        exp_id=exp_id,
        match_id=match_id,
        job_id=job_id,
        effective_config=effective_cfg,
        stage_timings_sec=timings,
        peak_vram_mb=overall_peak_vram if overall_peak_vram > 0 else None,
        fps_hint=fps if fps > 0 else None,
        extra_artifact_rel_paths=extra_rels,
    )
    emit_event(
        "artifact_written",
        stage="evaluation",
        message=f"Wrote pipeline_manifest.json ({len(manifest['artifacts'])} artifacts) and diagnostics/tracking_metrics.json.",
        details={
            "artifact_count": len(manifest["artifacts"]),
            "summary": metrics["summary"],
            "peak_vram_mb": metrics["execution"]["peak_vram_mb"],
            "total_duration_sec": metrics["execution"]["total_duration_sec"],
        },
    )
    emit_event(
        "pipeline_completed",
        stage="Completed",
        message=f"CV pipeline finished in {metrics['execution']['total_duration_sec']:.2f}s (final tracks: {metrics['summary'].get('final_track_count')}).",
        details={
            "summary": metrics["summary"],
            "execution": metrics["execution"],
            "reid_swin6": metrics["reid_swin6"],
            "detection": metrics["detection"],
        },
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        emit_event(
            "pipeline_failed",
            stage="Failed",
            message=_sanitize_paths(f"CV pipeline failed: {exc}"),
            details={"error_type": type(exc).__name__, "traceback": _sanitize_paths(traceback.format_exc())},
        )
        traceback.print_exc()
        raise SystemExit(1)

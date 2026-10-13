# src/exp_det_track/run.py

from __future__ import annotations

import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    CONCURRENT_TRACKER_PASSES,
    TRACKER_N_CHUNKS,          # chunk-parallel tracker (> 1 enables chunking)
    STAGE5_SPLIT_ENABLED,      # Phase-1 #2: tracklet-purity split between Stage-5 and Stage-6
    SMOOTHING_METHOD,
    GSI_TAU,
    PIPELINE_FORCE_RERUN,
    PIPELINE_EXP_ID,
    BACKFILL_INTERP_ENABLED,
    BACKFILL_KALMAN_ENABLED,
    BACKFILL_OPTFLOW_ENABLED,
    BACKFILL_MAX_GAP_FRAMES,
    TRACKER_MAX_AGE,           # needed to pass overlap size to run_chunked
    TRACKER_MIN_HITS,
    TRACKER_IOU_THRESH,
    ORB_GMC_ENABLED,
    ORB_GMC_DOWNSCALE,
    REID_EMBED_ENABLED,
    REID_EMBED_MODE,
    # --- additionally imported for the B2 loud resolved-config startup dump ---
    VRAM_CAP_GB,
    VRAM_SAFETY_MARGIN_GB,
    DETECT_BATCH_SIZE,
    MERGE_IOU_THRESH,
    MERGE_MIN_OVERLAP_RATIO,
    AFLINK_ENABLED,
    AFLINK_MAX_GAP_FRAMES,
    AFLINK_MAX_DIST_PX,
    AFLINK_SCORE_THRESH,
    REID_BACKEND,
    NEG_GRAPH_ENABLED,
    REID_APP_CONSUMER_ENABLED,
    REID_APP_SIM_FLOOR,
    JERSEY_MODE,
    AFLINK_APP_LEAD_ENABLED,
    AFLINK_APP_STAB_GATE_PX,
    AFLINK_APP_MAX_GAP_FRAMES,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
)

# Stage module imports
import src.exp_det_track.stage_1_detect       as _stage1
import src.exp_det_track.stage_2_nms          as _stage2
import src.exp_det_track.stage_2b_embed       as _stage2b
import src.exp_det_track.stage_3_track_forward as _stage3
import src.exp_det_track.stage_4_track_backward as _stage4
import src.exp_det_track.stage_5_merge_tracks  as _stage5
import src.exp_det_track.stage_5b_embed         as _stage5b
import src.exp_det_track.stage_5c_split         as _stage5c
import src.exp_det_track.stage_6_aflink        as _stage6
import src.exp_det_track.stage_7_backfill      as _stage7
import src.exp_det_track.stage_8_smooth        as _stage8
import src.exp_det_track.stage_9_emit          as _stage9

_log = pipeline_logger(__name__)

# Ordered list of stage output filenames (stages 1-9; used for --force deletion and summary table).
# Stage 2b is handled separately (optional; gated by REID_EMBED_ENABLED) and is NOT in this list
# so the stage_N numbering and _should_skip(N, _STAGE_OUTPUT_FILES[N-1]) pattern stays intact.
_STAGE_OUTPUT_FILES = [
    "stage_1_detections.parquet",
    "stage_2_nms_detections.parquet",
    "stage_3_tracks_forward.parquet",
    "stage_4_tracks_backward.parquet",
    "stage_5_tracks_merged.parquet",
    "stage_6_tracks_stitched.parquet",
    "stage_7_tracks_backfilled.parquet",
    "stage_8_tracks_smoothed.parquet",
    "stage_9_final.parquet",
]
_STAGE_2B_OUTPUT_FILE = "stage_2b_embeddings.parquet"  # optional; outside the 1-9 slot system
_STAGE_5B_OUTPUT_FILE = "stage_5b_embeddings.parquet"  # G2: optional; runs after Stage 5 when REID_EMBED_MODE=sampled
_STAGE_5C_OUTPUT_FILE = "stage_5c_tracks_split.parquet"  # Phase-1 #2: optional purity split; runs after Stage 5 when STAGE5_SPLIT_ENABLED



def _mp_run_stage3(
    exp_id:      str,
    video_path:  str,
    force_rerun: bool,
    result_q:    "multiprocessing.Queue",  # receives elapsed_seconds: float
) -> None:
    """Subprocess target for Stage 3. Reports its own elapsed time via result_q."""
    import sys, time as _time
    from pathlib import Path
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    # Import inside the subprocess so it gets its own module state
    import src.exp_det_track.stage_3_track_forward as s3
    _t0 = _time.perf_counter()
    s3.run(
        video_path  = video_path,
        exp_id      = exp_id,
        force_rerun = force_rerun,
    )
    # Push actual elapsed so the orchestrator can record it correctly
    result_q.put(("stage_3", _time.perf_counter() - _t0))


def _mp_run_stage4(
    exp_id:      str,
    video_path:  str,
    force_rerun: bool,
    result_q:    "multiprocessing.Queue",  # receives elapsed_seconds: float
) -> None:
    """Subprocess target for Stage 4. Reports its own elapsed time via result_q."""
    import sys, time as _time
    from pathlib import Path
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    import src.exp_det_track.stage_4_track_backward as s4
    _t0 = _time.perf_counter()
    s4.run(
        video_path  = video_path,
        exp_id      = exp_id,
        force_rerun = force_rerun,
    )
    # Push actual elapsed so the orchestrator can record it correctly
    result_q.put(("stage_4", _time.perf_counter() - _t0))



def _run_stages_3_4_concurrent(
    exp_id:      str,
    video_path:  str,
    force_rerun: bool,
) -> dict:
    """
    Launch Stages 3 and 4 as concurrent subprocesses.
    Returns a dict with the actual per-stage elapsed times reported by each
    subprocess, e.g. {'stage_3': 116.7, 'stage_4': 105.2}.
    The orchestrator uses these for an accurate summary table instead of
    naively dividing the combined wall-clock by 2.

    When TRACKER_N_CHUNKS > 1: delegates to run_chunked() which splits the video
    into N chunks and runs 2N tracker processes concurrently. The default
    (TRACKER_N_CHUNKS=1) uses the existing two-process path unchanged.
    """

    # --- Chunk-parallel path (TRACKER_N_CHUNKS > 1) ---
    if TRACKER_N_CHUNKS > 1:
        # Import lazily so TRACKER_N_CHUNKS=1 users never load this module
        from src.exp_det_track.stage_3_4_chunk_orchestrator import run_chunked
        _log.info(
            "[Orchestrator] Launching stages 3+4 as CHUNK-PARALLEL "
            "(TRACKER_N_CHUNKS=%d, 2*N=%d processes)",
            TRACKER_N_CHUNKS, 2 * TRACKER_N_CHUNKS,
        )
        return run_chunked(
            exp_id       = exp_id,
            video_path   = video_path,
            n_chunks     = TRACKER_N_CHUNKS,
            force_rerun  = force_rerun,
            max_age      = TRACKER_MAX_AGE,
            min_hits     = TRACKER_MIN_HITS,
            iou_thresh   = TRACKER_IOU_THRESH,
            gmc_enabled  = ORB_GMC_ENABLED,
            gmc_downscale= ORB_GMC_DOWNSCALE,
        )

    # --- Existing single-pass concurrent path (TRACKER_N_CHUNKS <= 1) ---
    _log.info(
        "[Orchestrator] Launching stages 3 + 4 CONCURRENTLY "
        "(CONCURRENT_TRACKER_PASSES=true, TRACKER_N_CHUNKS=1)"
    )

    # Queue lets each subprocess report its own elapsed time back to parent
    result_q: multiprocessing.Queue = multiprocessing.Queue()

    # Build processes with module-level picklable targets
    p3 = multiprocessing.Process(
        target = _mp_run_stage3,
        args   = (exp_id, video_path, force_rerun, result_q),
        name   = "Stage-3-Forward",
        daemon = False,  # non-daemon so we can join()
    )
    p4 = multiprocessing.Process(
        target = _mp_run_stage4,
        args   = (exp_id, video_path, force_rerun, result_q),
        name   = "Stage-4-Backward",
        daemon = False,
    )

    # Start both processes simultaneously
    p3.start()
    _log.info("[Orchestrator] Stage 3 process started (PID=%s)", p3.pid)
    p4.start()
    _log.info("[Orchestrator] Stage 4 process started (PID=%s)", p4.pid)

    # Wait for both to complete before draining queue (prevents race where a
    # crashed process appears successful because its timing tuple was already queued)
    p3.join()
    p4.join()

    _log.info(
        "[Orchestrator] Stages 3+4 finished: "
        "stage3_exit=%d  stage4_exit=%d",
        p3.exitcode or 0, p4.exitcode or 0,
    )

    # Drain the queue AFTER all joins — collect per-stage elapsed times
    from queue import Empty
    per_stage_elapsed: dict = {}
    while True:
        try:
            key, elapsed = result_q.get_nowait()
            per_stage_elapsed[key] = elapsed
        except Empty:
            break

    # Check exit codes
    errors = []
    if p3.exitcode != 0:
        errors.append(f"Stage 3 (forward) exited with code {p3.exitcode}")
    if p4.exitcode != 0:
        errors.append(f"Stage 4 (backward) exited with code {p4.exitcode}")

    if errors:
        raise RuntimeError(
            "[Orchestrator] CRITICAL: One or more concurrent tracker processes failed:\n"
            + "\n".join(errors)
        )

    return per_stage_elapsed



def run_pipeline(
    exp_id:           str,
    video_path:       str,
    model_path:       str,
    force_rerun:      bool = False,
    run_optflow:      bool = False,    # opt-in: stage_7 optflow sub-method
    smoothing_method: str  = "gsi",
    tau:              Optional[int] = None,   # None -> config GSI_TAU
    stages:           Optional[Set[int]] = None,  # None -> all stages 1-9
) -> Dict[str, Path]:
    _tau          = tau if tau is not None else GSI_TAU
    run_all       = stages is None
    active_stages = stages if stages is not None else set(range(1, 10))

    ckpt_dir = get_checkpoint_dir(exp_id)

    # Result dict: stage name -> output path
    outputs: Dict[str, Path] = {}
    # Per-stage timing (seconds) and row counts for summary table
    timings: Dict[str, float] = {}
    row_counts: Dict[str, int] = {}

    t_pipeline_start = time.perf_counter()

    def _should_skip(stage_num: int, output_filename: str) -> bool:
        if stage_num not in active_stages:
            return True   # not in selected subset — treat as "skip"
        out_path = ckpt_dir / output_filename
        if out_path.exists() and not force_rerun:
            _log.info(
                "[Stage %d] Skipped (checkpoint found): %s",
                stage_num, out_path,
            )
            outputs[f"stage_{stage_num}"] = out_path
            # Record existing row count for the summary table
            try:
                _df = pd.read_parquet(out_path)
                row_counts[f"stage_{stage_num}"] = len(_df)
            except Exception:
                row_counts[f"stage_{stage_num}"] = -1
            timings[f"stage_{stage_num}"] = 0.0
            return True
        return False

    def _record(stage_num: int, out_path: Path, elapsed: float) -> None:
        outputs[f"stage_{stage_num}"] = out_path
        timings[f"stage_{stage_num}"] = elapsed
        try:
            _df = pd.read_parquet(out_path)
            row_counts[f"stage_{stage_num}"] = len(_df)
        except Exception:
            row_counts[f"stage_{stage_num}"] = -1

    if not _should_skip(1, _STAGE_OUTPUT_FILES[0]):
        _log.info("[Orchestrator] --- Stage 1: Detection ---")
        t0 = time.perf_counter()
        try:
            out = _stage1.run(
                video_path  = video_path,
                exp_id      = exp_id,
                force_rerun = True,   # within run_pipeline, per-stage force is always True
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 1 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 1] Pipeline failed: {exc}") from exc
        _record(1, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 1 complete in %.2fs", timings["stage_1"])

    if not _should_skip(2, _STAGE_OUTPUT_FILES[1]):
        _log.info("[Orchestrator] --- Stage 2: NMS ---")
        t0 = time.perf_counter()
        try:
            out = _stage2.run(
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 2 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 2] Pipeline failed: {exc}") from exc
        _record(2, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 2 complete in %.2fs", timings["stage_2"])

    # --- Stage 2b: ReID embedding precompute (gated; model freed before 3+4 start) ---
    # When REID_EMBED_ENABLED=False the stage logs a skip and returns immediately;
    # downstream stages 3-9 are unaffected (byte-identical to a pre-2b run).
    # Stage 2b is outside the 1-9 slot system: we checkpoint-check directly.
    # G2: REID_EMBED_MODE="all" (default) runs Stage 2b as before (byte-identical). "sampled" SKIPS 2b —
    # the tracklet-sampled Stage 5b (after Stage 5) produces the embeddings instead. mode=="all" keeps the
    # 2b gate condition identical to a pre-G2 build.
    _run_2b = REID_EMBED_ENABLED and REID_EMBED_MODE == "all"
    _2b_out_path = ckpt_dir / _STAGE_2B_OUTPUT_FILE
    _2b_needs_run = _run_2b and (not _2b_out_path.exists() or force_rerun)
    if _2b_needs_run:
        _log.info("[Orchestrator] --- Stage 2b: ReID Embedding (REID_EMBED_ENABLED=True) ---")
        t0 = time.perf_counter()
        try:
            out = _stage2b.run(
                video_path  = video_path,
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 2b (ReID) failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 2b] Pipeline failed: {exc}") from exc
        outputs["stage_2b"] = out
        timings["stage_2b"] = time.perf_counter() - t0
        try:
            row_counts["stage_2b"] = len(pd.read_parquet(out))
        except Exception:
            row_counts["stage_2b"] = -1
        _log.info("[Orchestrator] Stage 2b complete in %.2fs", timings["stage_2b"])
    elif _run_2b and _2b_out_path.exists():
        _log.info("[Orchestrator] Stage 2b: Checkpoint found — skipping. Delete %s to re-run.", _2b_out_path)
        outputs["stage_2b"] = _2b_out_path
    elif REID_EMBED_ENABLED and REID_EMBED_MODE == "sampled":
        _log.info(
            "[Orchestrator] Stage 2b: SKIPPED (REID_EMBED_MODE=sampled). "
            "Stage 5b will embed sampled crops per tracklet AFTER Stage 5."
        )
    else:
        _log.info(
            "[Orchestrator] Stage 2b: SKIPPED (REID_EMBED_ENABLED=False). "
            "Stages 3-9 proceed unchanged."
        )

    stage3_skip = _should_skip(3, _STAGE_OUTPUT_FILES[2])
    stage4_skip = _should_skip(4, _STAGE_OUTPUT_FILES[3])

    # Only run 3+4 if at least one of them needs to run
    if not stage3_skip or not stage4_skip:
        # Re-run both if either needs to run (to keep them consistent)
        needs_3 = 3 in active_stages and (
            not (ckpt_dir / _STAGE_OUTPUT_FILES[2]).exists() or force_rerun
        )
        needs_4 = 4 in active_stages and (
            not (ckpt_dir / _STAGE_OUTPUT_FILES[3]).exists() or force_rerun
        )

        if needs_3 or needs_4:
            _log.info(
                "[Orchestrator] --- Stages 3+4: Forward + Backward Tracker "
                "(concurrent=%s) ---",
                CONCURRENT_TRACKER_PASSES,
            )
            t0 = time.perf_counter()
            # per_stage_elapsed: dict from stage key -> actual subprocess elapsed
            per_stage_elapsed: dict = {}
            try:
                if CONCURRENT_TRACKER_PASSES and needs_3 and needs_4:
                    # Both need to run — launch concurrently; returns per-stage timings
                    per_stage_elapsed = _run_stages_3_4_concurrent(
                        exp_id      = exp_id,
                        video_path  = video_path,
                        force_rerun = True,
                    )
                else:
                    # Fallback: sequential (one or both might be skipped)
                    if needs_3:
                        _log.info("[Orchestrator] Running Stage 3 (sequential fallback)")
                        _t3 = time.perf_counter()
                        _stage3.run(
                            video_path  = video_path,
                            exp_id      = exp_id,
                            force_rerun = True,
                        )
                        per_stage_elapsed["stage_3"] = time.perf_counter() - _t3
                    if needs_4:
                        _log.info("[Orchestrator] Running Stage 4 (sequential fallback)")
                        _t4 = time.perf_counter()
                        _stage4.run(
                            video_path  = video_path,
                            exp_id      = exp_id,
                            force_rerun = True,
                        )
                        per_stage_elapsed["stage_4"] = time.perf_counter() - _t4
            except Exception as exc:
                _log.critical("[Orchestrator] CRITICAL: Stages 3+4 failed: %s", exc)
                _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
                raise RuntimeError(f"[Stages 3+4] Pipeline failed: {exc}") from exc

            elapsed_34 = time.perf_counter() - t0  # true wall-clock (both ran in parallel)

            # Record actual per-stage elapsed from each subprocess.
            # Previously this incorrectly used (elapsed_34 / 2) which made both
            # stages appear to take equal time — misleading for a concurrent run.
            out3 = ckpt_dir / _STAGE_OUTPUT_FILES[2]
            out4 = ckpt_dir / _STAGE_OUTPUT_FILES[3]
            if needs_3 and out3.exists():
                # Use subprocess-reported time; fall back to wall-clock if not received
                _record(3, out3, per_stage_elapsed.get("stage_3", elapsed_34))
            if needs_4 and out4.exists():
                _record(4, out4, per_stage_elapsed.get("stage_4", elapsed_34))
            _log.info(
                "[Orchestrator] Stages 3+4 complete in %.2fs (combined wall-clock)  "
                "stage3=%.2fs  stage4=%.2fs",
                elapsed_34,
                per_stage_elapsed.get("stage_3", float("nan")),
                per_stage_elapsed.get("stage_4", float("nan")),
            )

    if not _should_skip(5, _STAGE_OUTPUT_FILES[4]):
        _log.info("[Orchestrator] --- Stage 5: Track Merge ---")
        t0 = time.perf_counter()
        try:
            out = _stage5.run(
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 5 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 5] Pipeline failed: {exc}") from exc
        _record(5, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 5 complete in %.2fs", timings["stage_5"])

    # --- Stage 5b: tracklet-SAMPLED ReID embeddings (G2; runs only when REID_EMBED_MODE=sampled) ---
    # Optional producer AFTER Stage 5 (needs track_id). Feeds the Stage-6 appearance consumer, so it only
    # runs when Stage 6 is active. When REID_EMBED_MODE="all" (default) this block is inert => byte-identical.
    _5b_out_path = ckpt_dir / _STAGE_5B_OUTPUT_FILE
    _5b_active   = REID_EMBED_ENABLED and REID_EMBED_MODE == "sampled" and (6 in active_stages)
    _5b_needs_run = _5b_active and (not _5b_out_path.exists() or force_rerun)
    if _5b_needs_run:
        _log.info("[Orchestrator] --- Stage 5b: Tracklet-Sampled ReID Embedding (REID_EMBED_MODE=sampled) ---")
        t0 = time.perf_counter()
        try:
            out = _stage5b.run(
                video_path  = video_path,
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 5b (sampled ReID) failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 5b] Pipeline failed: {exc}") from exc
        outputs["stage_5b"] = out
        timings["stage_5b"] = time.perf_counter() - t0
        try:
            row_counts["stage_5b"] = len(pd.read_parquet(out))
        except Exception:
            row_counts["stage_5b"] = -1
        _log.info("[Orchestrator] Stage 5b complete in %.2fs", timings["stage_5b"])
    elif _5b_active and _5b_out_path.exists():
        _log.info("[Orchestrator] Stage 5b: Checkpoint found — skipping. Delete %s to re-run.", _5b_out_path)
        outputs["stage_5b"] = _5b_out_path

    # --- Stage 5c: tracklet-purity SPLIT (Phase-1 #2; runs only when STAGE5_SPLIT_ENABLED) ---
    # Optional pass AFTER Stage 5, BEFORE Stage 6. Cuts impure tracklets at their deepest appearance seam so
    # Stage 6 re-stitches pure fragments. Outside the 1-9 slot system (like 2b/5b). When OFF the stage writes
    # nothing and Stage 6 reads stage_5 unchanged => byte-identical. Only runs when Stage 6 is active.
    _5c_active = STAGE5_SPLIT_ENABLED and (6 in active_stages)
    if _5c_active:
        _log.info("[Orchestrator] --- Stage 5c: Tracklet-Purity Split (STAGE5_SPLIT_ENABLED) ---")
        t0 = time.perf_counter()
        try:
            out = _stage5c.run(exp_id=exp_id, force_rerun=force_rerun)
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 5c (split) failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 5c] Pipeline failed: {exc}") from exc
        if out is not None:
            outputs["stage_5c"] = out
            timings["stage_5c"] = time.perf_counter() - t0
            try:
                row_counts["stage_5c"] = len(pd.read_parquet(out))
            except Exception:
                row_counts["stage_5c"] = -1
            _log.info("[Orchestrator] Stage 5c complete in %.2fs", timings["stage_5c"])

    if not _should_skip(6, _STAGE_OUTPUT_FILES[5]):
        _log.info("[Orchestrator] --- Stage 6: AFLink Stitching ---")
        t0 = time.perf_counter()
        try:
            out = _stage6.run(
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 6 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 6] Pipeline failed: {exc}") from exc
        _record(6, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 6 complete in %.2fs", timings["stage_6"])

    if not _should_skip(7, _STAGE_OUTPUT_FILES[6]):
        _log.info("[Orchestrator] --- Stage 7: Backfill ---")
        t0 = time.perf_counter()
        try:
            out = _stage7.run(
                exp_id          = exp_id,
                force_rerun     = True,
                video_path      = video_path,
                model_path      = model_path,
                enable_interp   = BACKFILL_INTERP_ENABLED,
                enable_kalman   = BACKFILL_KALMAN_ENABLED,
                enable_optflow  = run_optflow,     # opt-in via CLI
                max_gap_frames  = BACKFILL_MAX_GAP_FRAMES,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 7 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 7] Pipeline failed: {exc}") from exc
        _record(7, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 7 complete in %.2fs", timings["stage_7"])

    if not _should_skip(8, _STAGE_OUTPUT_FILES[7]):
        _log.info("[Orchestrator] --- Stage 8: Smoothing (method=%s, tau=%d) ---",
                  smoothing_method, _tau)
        t0 = time.perf_counter()
        try:
            out = _stage8.run(
                exp_id      = exp_id,
                force_rerun = True,
                method      = smoothing_method,
                tau         = _tau,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 8 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 8] Pipeline failed: {exc}") from exc
        _record(8, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 8 complete in %.2fs", timings["stage_8"])

    if not _should_skip(9, _STAGE_OUTPUT_FILES[8]):
        _log.info("[Orchestrator] --- Stage 9: Final Emit ---")
        t0 = time.perf_counter()
        try:
            out = _stage9.run(
                exp_id      = exp_id,
                force_rerun = True,
            )
        except Exception as exc:
            _log.critical("[Orchestrator] CRITICAL: Stage 9 failed: %s", exc)
            _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
            raise RuntimeError(f"[Stage 9] Pipeline failed: {exc}") from exc
        _record(9, out, time.perf_counter() - t0)
        _log.info("[Orchestrator] Stage 9 complete in %.2fs", timings["stage_9"])

    total_elapsed = time.perf_counter() - t_pipeline_start
    _print_summary_table(outputs, timings, row_counts, _STAGE_OUTPUT_FILES)
    _log.info("[Orchestrator] Pipeline complete. Total elapsed: %.1fs", total_elapsed)

    return outputs



def _dump_resolved_config() -> None:
    """(B2) LOUD startup dump of every resolved tracker/pipeline config key + its source.

    The pipeline has NO dotenv loader: `.env` is NOT auto-loaded (see the .env.example header). A key's
    source is 'env' only when it is exported in the process environment; otherwise the config.py default
    is used. This surfaces the footgun where editing `.env` silently has no effect. Stdout only — does
    not touch any stage output (byte-identical parquet; new log lines only).
    """
    resolved = [
        ("VRAM_CAP_GB",               VRAM_CAP_GB),
        ("VRAM_SAFETY_MARGIN_GB",     VRAM_SAFETY_MARGIN_GB),
        ("DETECT_BATCH_SIZE",         DETECT_BATCH_SIZE),
        ("CONCURRENT_TRACKER_PASSES", CONCURRENT_TRACKER_PASSES),
        ("TRACKER_N_CHUNKS",          TRACKER_N_CHUNKS),
        ("TRACKER_MAX_AGE",           TRACKER_MAX_AGE),
        ("TRACKER_MIN_HITS",          TRACKER_MIN_HITS),
        ("TRACKER_IOU_THRESH",        TRACKER_IOU_THRESH),
        ("ORB_GMC_ENABLED",           ORB_GMC_ENABLED),
        ("ORB_GMC_DOWNSCALE",         ORB_GMC_DOWNSCALE),
        ("MERGE_IOU_THRESH",          MERGE_IOU_THRESH),
        ("MERGE_MIN_OVERLAP_RATIO",   MERGE_MIN_OVERLAP_RATIO),
        ("AFLINK_ENABLED",            AFLINK_ENABLED),
        ("AFLINK_MAX_GAP_FRAMES",     AFLINK_MAX_GAP_FRAMES),
        ("AFLINK_MAX_DIST_PX",        AFLINK_MAX_DIST_PX),
        ("AFLINK_SCORE_THRESH",       AFLINK_SCORE_THRESH),
        ("BACKFILL_INTERP_ENABLED",   BACKFILL_INTERP_ENABLED),
        ("BACKFILL_KALMAN_ENABLED",   BACKFILL_KALMAN_ENABLED),
        ("BACKFILL_OPTFLOW_ENABLED",  BACKFILL_OPTFLOW_ENABLED),
        ("BACKFILL_MAX_GAP_FRAMES",   BACKFILL_MAX_GAP_FRAMES),
        ("SMOOTHING_METHOD",          SMOOTHING_METHOD),
        ("GSI_TAU",                   GSI_TAU),
        ("REID_EMBED_ENABLED",        REID_EMBED_ENABLED),
        ("REID_BACKEND",              REID_BACKEND),
        ("NEG_GRAPH_ENABLED",         NEG_GRAPH_ENABLED),
        ("REID_APP_CONSUMER_ENABLED", REID_APP_CONSUMER_ENABLED),
        ("REID_APP_SIM_FLOOR",        REID_APP_SIM_FLOOR),
        ("JERSEY_MODE",               JERSEY_MODE),
        ("AFLINK_APP_LEAD_ENABLED",   AFLINK_APP_LEAD_ENABLED),
        ("AFLINK_APP_STAB_GATE_PX",   AFLINK_APP_STAB_GATE_PX),
        ("AFLINK_APP_MAX_GAP_FRAMES", AFLINK_APP_MAX_GAP_FRAMES),
    ]
    print("\n" + "=" * 70)
    print("  RESOLVED TRACKER/PIPELINE CONFIG (B2)  --  .env is NOT auto-loaded")
    print("  source=env: var is exported in the environment; else config.py default is used")
    print("  " + "-" * 66)
    for name, val in resolved:
        source = "env" if os.getenv(name) is not None else "default"
        print(f"  {name:<28} = {str(val):<22} [{source}]")
    print("=" * 70 + "\n")



def _print_summary_table(
    outputs:    Dict[str, Path],
    timings:    Dict[str, float],
    row_counts: Dict[str, int],
    stage_files: List[str],
) -> None:
    print("\n" + "=" * 70)
    print(f"  {'Stage':<6} {'Output File':<42} {'Rows':>7}  {'Time':>7}")
    print("  " + "-" * 66)

    total_time = 0.0
    total_rows = 0

    for i, fname in enumerate(stage_files, start=1):
        key = f"stage_{i}"
        if key not in outputs:
            continue  # stage was not run or skipped

        t     = timings.get(key, 0.0)
        rows  = row_counts.get(key, -1)
        rows_str = str(rows) if rows >= 0 else "?"
        time_str = f"{t:.1f}s" if t > 0 else "skip"
        print(f"  {i:<6} {fname:<42} {rows_str:>7}  {time_str:>7}")

        total_time += t
        if rows >= 0:
            total_rows = rows  # keep last valid (= stage 9 is final output)

    print("  " + "-" * 66)
    print(f"  {'TOTAL':<6} {'':<42} {total_rows:>7}  {total_time:.1f}s")
    print("=" * 70 + "\n")



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Full pipeline orchestrator: stages 1-9 in order. "
            "Reads/writes Parquet checkpoints in "
            "data/experiments/{exp_id}/pipeline/."
        )
    )
    parser.add_argument(
        "--exp-id", required=True,
        help="Experiment ID (determines checkpoint directory)",
    )
    parser.add_argument(
        "--video", default="",
        help="Path to source video file (required for stages 1, 3, 4, 7 optflow)",
    )
    parser.add_argument(
        "--model-path", default="",
        help="Path to YOLO weights file (required for stage 1)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Delete all checkpoints and re-run all stages from scratch",
    )
    # (B1) Config value is the argparse default so BACKFILL_OPTFLOW_ENABLED is live in the orchestrated run
    # (previously hardcoded default=False → the env key was dead here). Behavior unchanged for current users
    # (config default is False); passing the flag still forces on.
    parser.add_argument(
        "--enable-optflow", action="store_true", default=BACKFILL_OPTFLOW_ENABLED,
        help=f"Stage 7: enable optical flow backfill (CPU, slow on long videos). "
             f"Config default: BACKFILL_OPTFLOW_ENABLED={BACKFILL_OPTFLOW_ENABLED}",
    )
    parser.add_argument(
        "--method", default=SMOOTHING_METHOD,
        help=f"Stage 8 smoothing method (default: SMOOTHING_METHOD={SMOOTHING_METHOD})",
    )
    parser.add_argument(
        "--tau", type=int, default=None,
        help=f"Stage 8 GSI kernel half-width (default: GSI_TAU={GSI_TAU})",
    )
    parser.add_argument(
        "--stages", default=None,
        help=(
            "Comma-separated list of stages to run, e.g. '7,8,9'. "
            "Other stages are skipped (their checkpoints are NOT deleted). "
            "If absent, all 9 stages are run."
        ),
    )

    args = parser.parse_args()

    # (B2) Loud resolved-config dump — .env is NOT auto-loaded; surfaces the env-vs-default source.
    _dump_resolved_config()

    # Parse --stages as a set of ints
    if args.stages:
        try:
            selected_stages: Optional[Set[int]] = {
                int(s.strip()) for s in args.stages.split(",") if s.strip()
            }
        except ValueError:
            print(f"[ERROR] --stages must be comma-separated integers. Got: {args.stages}")
            sys.exit(1)
    else:
        selected_stages = None

    # --force deletes all checkpoint Parquets before running (stages 1-9 + optional 2b)
    if args.force:
        ckpt_dir = get_checkpoint_dir(args.exp_id)
        for fname in _STAGE_OUTPUT_FILES + [_STAGE_2B_OUTPUT_FILE, _STAGE_5B_OUTPUT_FILE, _STAGE_5C_OUTPUT_FILE]:
            p = ckpt_dir / fname
            if p.exists():
                p.unlink()
                print(f"[Force] Deleted checkpoint: {p}")

    result = run_pipeline(
        exp_id           = args.exp_id,
        video_path       = args.video,
        model_path       = args.model_path,
        force_rerun      = args.force,
        run_optflow      = args.enable_optflow,
        smoothing_method = args.method,
        tau              = args.tau,
        stages           = selected_stages,
    )

    print(f"\nPipeline complete for exp_id={args.exp_id}")
    final_key = "stage_9"
    if final_key in result:
        print(f"Final output: {result[final_key]}")



def __smoke_test__() -> None:
    import logging

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    PASS_SYMBOL = "PASS"
    FAIL_SYMBOL = "FAIL"
    results = []

    def check(condition: bool, description: str) -> bool:
        symbol = PASS_SYMBOL if condition else FAIL_SYMBOL
        print(f"  [{symbol}] {description}")
        results.append((condition, description))
        return condition

    print("\n=== run.py Smoke Test (stages 7, 8, 9 only) ===\n")
    print("Input: data/experiments/exp_test/pipeline/stage_6_tracks_stitched.parquet")
    print()

    # Verify stage_6 checkpoint exists
    stage6_path = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / "stage_6_tracks_stitched.parquet"
    )
    if not stage6_path.exists():
        print(f"[FAIL] Stage_6 checkpoint not found: {stage6_path}")
        print("Run stages 1-6 first (or use existing checkpoint from prior sessions).")
        sys.exit(1)

    # Delete stages 7, 8, 9 checkpoints so results are always fresh
    ckpt_dir = get_checkpoint_dir("exp_test")
    for fname in [
        "stage_7_tracks_backfilled.parquet",
        "stage_8_tracks_smoothed.parquet",
        "stage_9_final.parquet",
    ]:
        p = ckpt_dir / fname
        if p.exists():
            p.unlink()
            print(f"[INFO] Removed existing checkpoint: {p}")

    print()

    # Run pipeline stages 7, 8, 9 only
    try:
        result = run_pipeline(
            exp_id           = "exp_test",
            video_path       = str(_REPO_ROOT / "data" / "raw" / "test_clip_300.mp4"),
            model_path       = str(_REPO_ROOT / "models" / "yolo26l.pt"),
            force_rerun      = True,   # ignore any leftover checkpoints
            run_optflow      = False,  # no video seek in smoke test
            smoothing_method = "gsi",
            tau              = GSI_TAU,
            stages           = {7, 8, 9},
        )
    except Exception as exc:
        print(f"\n[FAIL] run_pipeline() raised an exception: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # Check 1-3: Output paths exist in result and on disk
    for stage_num, key in [(7, "stage_7"), (8, "stage_8"), (9, "stage_9")]:
        has_key = key in result
        check(has_key, f"run_pipeline() returned '{key}' key")
        if has_key:
            check(result[key].exists(), f"{result[key].name} exists on disk")

    # Load all three DataFrames for row count checks
    df7 = df8 = df9 = None
    if "stage_7" in result and result["stage_7"].exists():
        df7 = pd.read_parquet(result["stage_7"])
    if "stage_8" in result and result["stage_8"].exists():
        df8 = pd.read_parquet(result["stage_8"])
    if "stage_9" in result and result["stage_9"].exists():
        df9 = pd.read_parquet(result["stage_9"])

    # Check 4: stage_7 rows >= 5496
    if df7 is not None:
        check(
            len(df7) >= 5496,
            f"stage_7 has >= 5496 rows (stage_6 count); got {len(df7)}"
        )

    # Check 5: stage_8 same row count as stage_7
    if df7 is not None and df8 is not None:
        check(
            len(df8) == len(df7),
            f"stage_8 row count == stage_7 row count ({len(df7)}); got {len(df8)}"
        )

    # Check 6: stage_9 same row count as stage_8
    if df8 is not None and df9 is not None:
        check(
            len(df9) == len(df8),
            f"stage_9 row count == stage_8 row count ({len(df8)}); got {len(df9)}"
        )

    # Check 7: stage_9 has track_confidence with no NaN
    if df9 is not None:
        has_tc = "track_confidence" in df9.columns
        check(has_tc, "stage_9 has track_confidence column")
        if has_tc:
            tc_nan = int(df9["track_confidence"].isnull().sum())
            check(tc_nan == 0, f"track_confidence has no NaN (nan_count={tc_nan})")

    # Check 8: stage_9 row count == 5811
    if df9 is not None:
        check(
            len(df9) == 5811,
            f"stage_9 row count == 5811 (got {len(df9)})"
        )

    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'=' * 55}")
    print(f"Smoke test complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED -- run.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

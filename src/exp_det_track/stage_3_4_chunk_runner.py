# src/exp_det_track/stage_3_4_chunk_runner.py
#
# Chunk-parallel tracker sub-process targets for Stages 3 + 4.
#
# Each function in this module is a standalone, picklable subprocess target.
# Design constraints (ALL are non-negotiable):
#   - No shared state across processes.
#   - DataFrames are NEVER passed via Queue or Pipe — loaded fresh from disk.
#   - The Queue only carries (chunk_idx, pass_name, elapsed_s): ~50 bytes per process.
#   - VideoCapture, BoostTracker, and ORB_GMC are created INSIDE the subprocess.
#   - VideoCapture is ALWAYS released in a finally block.
#   - On success: puts (chunk_idx, "fwd"/"bwd", elapsed) to result_q as the LAST action.
#   - On failure: re-raises without putting to result_q. Orchestrator detects via exitcode != 0.
#
# ID Namespace Scheme (prevents cross-chunk collision):
#   ID_BLOCK    = 1_000   (max unique track IDs per chunk per pass)
#   CHUNK_STRIDE = 10_000  (gap between consecutive chunk ID ranges)
#
#   Forward,  chunk c: [c * CHUNK_STRIDE + 1,        c * CHUNK_STRIDE + ID_BLOCK]
#   Backward, chunk c: [c * CHUNK_STRIDE + 100_001,  c * CHUNK_STRIDE + 100_001 + ID_BLOCK]
#
# NOTE: Players at chunk boundaries will receive new track IDs in the adjacent chunk.
# This is expected and handled by Stage 5 (Hungarian merge) and Stage 6 (AFLink stitching).
# The overlap warmup (max_age * 2 frames) reduces, but does not eliminate, boundary splits.

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Repo root — subprocess must set up sys.path independently (spawn-safe)
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ID namespace constants
ID_BLOCK: int = 1_000       # max unique tracks per chunk per pass
CHUNK_STRIDE: int = 10_000  # distance between consecutive chunk forward ID ranges
BWD_OFFSET: int = 100_001   # additive offset from chunk's forward start → backward start


def _subprocess_logger(name: str) -> logging.Logger:
    """Minimal logger that works inside a forked/spawned subprocess."""
    log = logging.getLogger(name)
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
        log.addHandler(h)
    log.setLevel(logging.INFO)
    return log


# ---------------------------------------------------------------------------
# Shared internal helper
# ---------------------------------------------------------------------------

def _run_tracker_pass(
    *,
    chunk_idx: int,
    pass_name: str,           # "fwd" or "bwd"
    canonical_start: int,
    canonical_end: int,       # inclusive
    process_start: int,       # includes overlap warmup
    process_end: int,         # includes overlap warmup (inclusive)
    id_start: int,            # tracker._next_id initialised to this
    exp_id: str,
    video_path: str,
    max_age: int,
    min_hits: int,
    iou_thresh: float,
    gmc_enabled: bool,
    gmc_downscale: float,
    reverse: bool,            # True = backward pass (iterate frames in reverse)
    output_filename: str,     # e.g. "stage_3_chunk_02_fwd.parquet"
    result_q: "multiprocessing.Queue",
) -> None:
    """
    Internal implementation shared by run_chunk_forward and run_chunk_backward.
    All arguments are primitives or strings — safe to pass via multiprocessing.Process args.
    """
    import cv2  # lazy import — opens no windows in subprocess

    # Re-insert repo root: required for Windows spawn (harmless under Linux fork)
    _root = Path(__file__).resolve().parents[2]
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from src.exp_det_track.utils import get_checkpoint_dir
    from src.exp_det_track.tracker.boosttrack import BoostTracker, Detection
    from src.exp_det_track.tracker.gmc import ORB_GMC

    log = _subprocess_logger(f"chunk_{chunk_idx}_{pass_name}")
    log.info(
        "[Chunk %02d %s] Process started. frames=[%d..%d] canonical=[%d..%d] id_start=%d",
        chunk_idx, pass_name,
        process_start, process_end,
        canonical_start, canonical_end,
        id_start,
    )
    t0 = time.perf_counter()

    ckpt_dir = get_checkpoint_dir(exp_id)
    out_path = ckpt_dir / output_filename

    # --- Load NMS detections fresh from disk inside the subprocess ---
    # Never pass DataFrames via Queue or args — pickle of large objects is unreliable.
    nms_path = ckpt_dir / "stage_2_nms_detections.parquet"
    if not nms_path.exists():
        raise FileNotFoundError(
            f"[Chunk {chunk_idx} {pass_name}] stage_2_nms_detections.parquet not found: {nms_path}"
        )
    full_df = pd.read_parquet(nms_path)
    # Keep only nms_kept=True rows within [process_start, process_end]
    dets_df = full_df[
        (full_df["nms_kept"] == True) &  # noqa: E712
        (full_df["frame_id"] >= process_start) &
        (full_df["frame_id"] <= process_end)
    ].copy()
    log.info(
        "[Chunk %02d %s] Loaded %d NMS detections in frames [%d..%d]",
        chunk_idx, pass_name, len(dets_df), process_start, process_end,
    )

    # --- Initialise tracker ---
    tracker = BoostTracker(
        max_age=max_age,
        min_hits=min_hits,
        iou_thresh=iou_thresh,
    )
    # Assign chunk-specific ID namespace (prevents cross-chunk collisions)
    tracker._next_id = id_start

    # --- Initialise GMC ---
    gmc: Optional[ORB_GMC] = None
    if gmc_enabled:
        gmc = ORB_GMC(downscale=gmc_downscale)
        log.info("[Chunk %02d %s] ORB-GMC enabled (downscale=%.1f)", chunk_idx, pass_name, gmc_downscale)

    # --- VideoCapture for GMC — created here, never shared across processes ---
    cap: Optional[cv2.VideoCapture] = None
    if gmc_enabled:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"[Chunk {chunk_idx} {pass_name}] Cannot open video: {video_path}")

    all_rows: List[dict] = []

    try:
        # Group detections by frame_id for O(1) lookup per frame
        det_groups = {
            fid: grp
            for fid, grp in dets_df.groupby("frame_id", sort=True)
        }

        # Build frame iteration order
        frame_range = range(process_start, process_end + 1)
        iter_frames = reversed(list(frame_range)) if reverse else frame_range  # type: ignore[arg-type]

        prev_frame_id: Optional[int] = None  # used by video reader to skip seeks
        bwd_cache_frames: dict[int, np.ndarray] = {}
        BWD_CACHE_SIZE = 150  # Cache size for backward pass to avoid O(N^2) seek overhead

        for frame_id in iter_frames:
            # --- Build detection list for this frame ---
            if frame_id in det_groups:
                grp = det_groups[frame_id]
                frame_dets: List[Detection] = [
                    Detection(
                        tlbr=np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float32),
                        conf=float(row.conf),
                        det_idx=int(row.det_idx),
                    )
                    for row in grp.itertuples(index=False)
                ]
            else:
                frame_dets = []  # empty frame — tracker ages all active tracks

            # --- Read frame BGR (for GMC) ---
            frame_bgr: Optional[np.ndarray] = None
            if cap is not None:
                if not reverse:
                    # Forward pass: skip seek if the next frame is already sequential
                    need_seek = (prev_frame_id is None) or (frame_id != prev_frame_id + 1)
                    if need_seek:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_id))
                    ret, frame_bgr = cap.read()
                    if not ret:
                        log.warning(
                            "[Chunk %02d %s] Failed to read frame %d for GMC — skipping warp",
                            chunk_idx, pass_name, frame_id,
                        )
                        frame_bgr = None
                    prev_frame_id = frame_id
                else:
                    # Backward pass: O(1) mini-RAM cache to avoid O(N^2) backward seek thrashing
                    if frame_id not in bwd_cache_frames:
                        # Cache miss. Read a block of frames ending at `frame_id`.
                        # Because we iterate backwards, we need [frame_id - BWD_CACHE_SIZE + 1 ... frame_id]
                        cache_start = max(process_start, frame_id - BWD_CACHE_SIZE + 1)
                        cap.set(cv2.CAP_PROP_POS_FRAMES, float(cache_start))
                        
                        bwd_cache_frames.clear()  # Drop old cache to free memory immediately
                        
                        for f in range(cache_start, frame_id + 1):
                            ret, f_bgr = cap.read()
                            if ret:
                                bwd_cache_frames[f] = f_bgr
                            else:
                                break
                                
                    if frame_id in bwd_cache_frames:
                        frame_bgr = bwd_cache_frames.pop(frame_id)  # pop frees memory instantly!
                    else:
                        log.warning(
                            "[Chunk %02d %s] Failed to read frame %d for GMC — skipping warp",
                            chunk_idx, pass_name, frame_id,
                        )
                        frame_bgr = None

            # --- Tracker update ---
            active_tracks = tracker.update(
                detections=frame_dets,
                frame_bgr=frame_bgr,
                gmc=gmc,
            )

            # --- Collect output rows ---
            for track in active_tracks:
                state = track.get_state()
                state["frame_id"] = frame_id  # preserve original temporal frame_id
                all_rows.append(state)

            # Progress heartbeat every 500 frames
            frames_done = (
                (process_end - frame_id + 1) if reverse
                else (frame_id - process_start + 1)
            )
            if frames_done % 500 == 0:
                log.info(
                    "[Chunk %02d %s] frames_done=%d  active=%d  total_rows=%d",
                    chunk_idx, pass_name, frames_done, len(active_tracks), len(all_rows),
                )

    finally:
        # ALWAYS release VideoCapture, even on exception
        if cap is not None:
            cap.release()
            log.info("[Chunk %02d %s] VideoCapture released.", chunk_idx, pass_name)

    if not all_rows:
        raise RuntimeError(
            f"[Chunk {chunk_idx} {pass_name}] Tracker produced 0 output rows. "
            f"Canonical=[{canonical_start}..{canonical_end}], process=[{process_start}..{process_end}]."
        )

    # --- Build DataFrame ---
    out_df = pd.DataFrame(all_rows)
    out_df = out_df.astype({
        "frame_id": "int64",
        "track_id": "int64",
        "x1":       "float32",
        "y1":       "float32",
        "x2":       "float32",
        "y2":       "float32",
        "conf":     "float32",
        "src_det_idx": "int64",
    })
    out_df = out_df[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"]]

    # --- Assert ID namespace not violated ---
    id_end_exclusive = id_start + ID_BLOCK
    ids_out_of_range = out_df[
        (out_df["track_id"] < id_start) | (out_df["track_id"] >= id_end_exclusive)
    ]
    if not ids_out_of_range.empty:
        bad_ids = sorted(ids_out_of_range["track_id"].unique().tolist())
        raise RuntimeError(
            f"[Chunk {chunk_idx} {pass_name}] ID namespace violation: "
            f"track IDs {bad_ids[:10]} are outside [{id_start}, {id_end_exclusive}). "
            f"Increase ID_BLOCK (currently {ID_BLOCK}) or reduce chunk size."
        )

    # --- Trim to canonical range (overlap warmup rows are discarded) ---
    out_df = out_df[
        out_df["frame_id"].between(canonical_start, canonical_end)
    ].copy()

    if out_df.empty:
        raise RuntimeError(
            f"[Chunk {chunk_idx} {pass_name}] 0 rows remain after trimming to "
            f"canonical=[{canonical_start}..{canonical_end}]. "
            f"All tracking activity was outside the canonical range."
        )

    # --- Write chunk Parquet ---
    out_df.to_parquet(out_path, index=False)
    elapsed = time.perf_counter() - t0
    log.info(
        "[Chunk %02d %s] Written: %s  (%d rows, %d unique tracks, %.1f MB, %.2fs)",
        chunk_idx, pass_name,
        out_path, len(out_df), out_df["track_id"].nunique(),
        out_path.stat().st_size / 1e6, elapsed,
    )

    # --- Report timing to orchestrator via queue ---
    # This is the LAST operation before return. Only fires on success.
    # Orchestrator detects failure via exitcode != 0, not via missing queue entry.
    result_q.put((chunk_idx, pass_name, elapsed))


# ---------------------------------------------------------------------------
# Public subprocess targets
# ---------------------------------------------------------------------------

def run_chunk_forward(
    chunk_idx: int,
    canonical_start: int,
    canonical_end: int,
    process_start: int,
    process_end: int,
    fwd_id_start: int,
    exp_id: str,
    video_path: str,
    max_age: int,
    min_hits: int,
    iou_thresh: float,
    gmc_enabled: bool,
    gmc_downscale: float,
    result_q: "multiprocessing.Queue",
) -> None:
    """
    Forward tracker subprocess for chunk `chunk_idx`.
    Fully isolated — no shared state with any other process.
    Writes stage_3_chunk_{chunk_idx:02d}_fwd.parquet to the checkpoint dir.

    Args:
        chunk_idx:       Chunk index (0-based).
        canonical_start: First frame_id included in output (after overlap trim).
        canonical_end:   Last frame_id included in output (inclusive).
        process_start:   First frame_id fed to the tracker (includes warmup overlap).
        process_end:     Last frame_id fed to the tracker (includes warmup overlap, inclusive).
        fwd_id_start:    tracker._next_id is set to this before the tracking loop.
        exp_id:          Experiment ID (for checkpoint dir lookup).
        video_path:      Path to the source video file.
        max_age:         TRACKER_MAX_AGE.
        min_hits:        TRACKER_MIN_HITS.
        iou_thresh:      TRACKER_IOU_THRESH.
        gmc_enabled:     Whether to run ORB-GMC.
        gmc_downscale:   ORB-GMC downscale factor.
        result_q:        Queue to put (chunk_idx, "fwd", elapsed_s) on success.
    """
    _run_tracker_pass(
        chunk_idx=chunk_idx,
        pass_name="fwd",
        canonical_start=canonical_start,
        canonical_end=canonical_end,
        process_start=process_start,
        process_end=process_end,
        id_start=fwd_id_start,
        exp_id=exp_id,
        video_path=video_path,
        max_age=max_age,
        min_hits=min_hits,
        iou_thresh=iou_thresh,
        gmc_enabled=gmc_enabled,
        gmc_downscale=gmc_downscale,
        reverse=False,
        output_filename=f"stage_3_chunk_{chunk_idx:02d}_fwd.parquet",
        result_q=result_q,
    )


def run_chunk_backward(
    chunk_idx: int,
    canonical_start: int,
    canonical_end: int,
    process_start: int,
    process_end: int,
    bwd_id_start: int,
    exp_id: str,
    video_path: str,
    max_age: int,
    min_hits: int,
    iou_thresh: float,
    gmc_enabled: bool,
    gmc_downscale: float,
    result_q: "multiprocessing.Queue",
) -> None:
    """
    Backward tracker subprocess for chunk `chunk_idx`.
    Fully isolated — no shared state with any other process.
    Writes stage_4_chunk_{chunk_idx:02d}_bwd.parquet to the checkpoint dir.
    Frame IDs in output are the ORIGINAL (forward) frame indices.

    Args:
        chunk_idx:       Chunk index (0-based).
        canonical_start: First frame_id included in output (after overlap trim).
        canonical_end:   Last frame_id included in output (inclusive).
        process_start:   First frame_id fed to the tracker (includes warmup overlap).
        process_end:     Last frame_id fed to the tracker (includes warmup overlap, inclusive).
        bwd_id_start:    tracker._next_id is set to this before the tracking loop.
        exp_id:          Experiment ID (for checkpoint dir lookup).
        video_path:      Path to the source video file.
        max_age:         TRACKER_MAX_AGE.
        min_hits:        TRACKER_MIN_HITS.
        iou_thresh:      TRACKER_IOU_THRESH.
        gmc_enabled:     Whether to run ORB-GMC.
        gmc_downscale:   ORB-GMC downscale factor.
        result_q:        Queue to put (chunk_idx, "bwd", elapsed_s) on success.
    """
    _run_tracker_pass(
        chunk_idx=chunk_idx,
        pass_name="bwd",
        canonical_start=canonical_start,
        canonical_end=canonical_end,
        process_start=process_start,
        process_end=process_end,
        id_start=bwd_id_start,
        exp_id=exp_id,
        video_path=video_path,
        max_age=max_age,
        min_hits=min_hits,
        iou_thresh=iou_thresh,
        gmc_enabled=gmc_enabled,
        gmc_downscale=gmc_downscale,
        reverse=True,
        output_filename=f"stage_4_chunk_{chunk_idx:02d}_bwd.parquet",
        result_q=result_q,
    )

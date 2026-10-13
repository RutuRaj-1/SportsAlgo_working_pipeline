# src/exp_det_track/stage_3_4_chunk_orchestrator.py
#
# Chunk-parallel orchestrator for Stages 3 + 4.
#
# Replaces the body of _run_stages_3_4_concurrent() when TRACKER_N_CHUNKS > 1.
#
# IPC contract (deadlock-free by design):
#   - Subprocess → parent communication: files on disk ONLY (chunk Parquets).
#   - Queue carries ONLY (chunk_idx, pass_name, elapsed_s) tuples per process.
#   - Queue is drained AFTER all join() calls — never mid-run.
#   - Exit codes are checked AFTER drain — all processes are already dead by then.
#   - No Lock, Semaphore, Event, shared_memory, Pipe, or mmap anywhere.
#
# Ordering guarantee (NO deadlock possible):
#   1. Start 2N processes.
#   2. join() ALL 2N processes (blocks until every process exits).
#   3. Drain queue (all processes are dead; queue is finite; no producer alive to block on put()).
#   4. Check exit codes.
#   5. Read chunk Parquets only if ALL exit codes == 0.
#   6. Assemble and write final Parquets.

from __future__ import annotations

import multiprocessing
import sys
import time
from pathlib import Path
from queue import Empty
from typing import Dict, List, Optional, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.exp_det_track.utils import pipeline_logger, get_checkpoint_dir
from src.exp_det_track.stage_3_4_chunk_runner import (
    run_chunk_forward,
    run_chunk_backward,
    ID_BLOCK,
    CHUNK_STRIDE,
    BWD_OFFSET,
)

_log = pipeline_logger(__name__)


# ---------------------------------------------------------------------------
# Frame partitioning
# ---------------------------------------------------------------------------

def split_frames(
    total_frames: int,
    n_chunks: int,
    overlap: int,
) -> List[Tuple[int, int, int, int, int]]:
    """
    Partition [0, total_frames) into n_chunks approximately equal canonical ranges,
    each extended by `overlap` frames on both sides for tracker warmup.

    Returns:
        List of (chunk_idx, canonical_start, canonical_end_inclusive,
                 process_start, process_end_inclusive).

    Constraints:
        - canonical ranges are non-overlapping and cover [0, total_frames) exactly.
        - process_start = max(0, canonical_start - overlap).
        - process_end   = min(total_frames - 1, canonical_end + overlap).
        - Last chunk absorbs any remainder frames.
    """
    if n_chunks < 1:
        raise ValueError(f"n_chunks must be >= 1, got {n_chunks}")
    if total_frames < n_chunks:
        raise ValueError(
            f"total_frames={total_frames} < n_chunks={n_chunks}. "
            f"Cannot split {total_frames} frames into {n_chunks} chunks."
        )

    chunk_size = total_frames // n_chunks
    result: List[Tuple[int, int, int, int, int]] = []

    for c in range(n_chunks):
        c_start = c * chunk_size
        # Last chunk absorbs remainder
        c_end = (c + 1) * chunk_size - 1 if c < n_chunks - 1 else total_frames - 1

        p_start = max(0, c_start - overlap)
        p_end   = min(total_frames - 1, c_end + overlap)

        result.append((c, c_start, c_end, p_start, p_end))

    return result


def _fwd_id_start(chunk_idx: int) -> int:
    """First track ID for forward pass of chunk `chunk_idx`."""
    return chunk_idx * CHUNK_STRIDE + 1


def _bwd_id_start(chunk_idx: int) -> int:
    """First track ID for backward pass of chunk `chunk_idx`."""
    return chunk_idx * CHUNK_STRIDE + BWD_OFFSET


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_chunked(
    exp_id: str,
    video_path: str,
    n_chunks: int,
    force_rerun: bool,
    max_age: int,
    min_hits: int,
    iou_thresh: float,
    gmc_enabled: bool,
    gmc_downscale: float,
) -> dict:
    """
    Splits NMS detections into n_chunks, runs n_chunks * 2 tracker processes
    concurrently, collects results, assembles final stage_3 and stage_4 parquets.

    Returns:
        dict with per-chunk elapsed times for the summary table.
        Keys: "stage_3" → max fwd elapsed across chunks, "stage_4" → max bwd elapsed.

    Raises:
        RuntimeError if any subprocess fails (exit code != 0).

    Deadlock guarantee:
        Uses files-only IPC + join() before any read. Queue only carries tiny timing tuples.
        No synchronization primitives. See module docstring for full ordering proof.
    """
    ckpt_dir = get_checkpoint_dir(exp_id)

    # --- Step 1: Determine total_frames from stage_2 output ---
    nms_path = ckpt_dir / "stage_2_nms_detections.parquet"
    if not nms_path.exists():
        raise FileNotFoundError(
            f"[ChunkOrchestrator] stage_2_nms_detections.parquet not found: {nms_path}. "
            f"Run Stage 2 before Stage 3+4."
        )
    nms_df = pd.read_parquet(nms_path)
    total_frames = int(nms_df["frame_id"].max()) + 1
    _log.info(
        "[ChunkOrchestrator] total_frames=%d  n_chunks=%d  overlap=%d",
        total_frames, n_chunks, max_age * 2,
    )
    del nms_df  # free memory before forking

    # --- Step 2: Compute chunk boundaries ---
    overlap = max_age * 2
    chunks = split_frames(total_frames, n_chunks, overlap)
    _log.info(
        "[ChunkOrchestrator] Chunk boundaries: %s",
        [(c, cs, ce) for c, cs, ce, ps, pe in chunks],
    )

    # --- Step 3: Assign ID ranges ---
    for chunk_idx, cs, ce, ps, pe in chunks:
        fwd_start = _fwd_id_start(chunk_idx)
        bwd_start = _bwd_id_start(chunk_idx)
        _log.info(
            "[ChunkOrchestrator] Chunk %02d: canonical=[%d..%d]  process=[%d..%d]  "
            "fwd_ids=[%d..%d]  bwd_ids=[%d..%d]",
            chunk_idx, cs, ce, ps, pe,
            fwd_start, fwd_start + ID_BLOCK - 1,
            bwd_start, bwd_start + ID_BLOCK - 1,
        )

    # --- Step 4: Checkpoint skip — if ALL chunk parquets exist and not force_rerun ---
    fwd_parquets = [ckpt_dir / f"stage_3_chunk_{c:02d}_fwd.parquet" for c, *_ in chunks]
    bwd_parquets = [ckpt_dir / f"stage_4_chunk_{c:02d}_bwd.parquet" for c, *_ in chunks]
    all_exist = all(p.exists() for p in fwd_parquets + bwd_parquets)

    if all_exist and not force_rerun:
        _log.info(
            "[ChunkOrchestrator] All %d chunk parquets found — skipping tracking, assembling only.",
            2 * n_chunks,
        )
        return _assemble(ckpt_dir, chunks, fwd_parquets, bwd_parquets)

    # Delete any stale chunk parquets to avoid partial assembly on a re-run
    for p in fwd_parquets + bwd_parquets:
        if p.exists():
            p.unlink()
            _log.info("[ChunkOrchestrator] Deleted stale chunk parquet: %s", p.name)

    # --- Step 5: Create ONE shared result queue ---
    # This queue ONLY receives (chunk_idx, pass_name, elapsed_s) tuples.
    # Total payload = 2 * n_chunks * ~50 bytes << OS pipe buffer. No deadlock risk.
    result_q: multiprocessing.Queue = multiprocessing.Queue()

    # --- Steps 6+7: Build and start 2*N processes ---
    processes: List[multiprocessing.Process] = []

    for chunk_idx, canonical_start, canonical_end, process_start, process_end in chunks:
        fwd_id = _fwd_id_start(chunk_idx)
        bwd_id = _bwd_id_start(chunk_idx)

        # Forward process
        p_fwd = multiprocessing.Process(
            target=run_chunk_forward,
            args=(
                chunk_idx,
                canonical_start, canonical_end,
                process_start, process_end,
                fwd_id,
                exp_id, video_path,
                max_age, min_hits, iou_thresh,
                gmc_enabled, gmc_downscale,
                result_q,
            ),
            name=f"Chunk-{chunk_idx:02d}-FWD",
            daemon=False,  # non-daemon so we can join() reliably
        )

        # Backward process
        p_bwd = multiprocessing.Process(
            target=run_chunk_backward,
            args=(
                chunk_idx,
                canonical_start, canonical_end,
                process_start, process_end,
                bwd_id,
                exp_id, video_path,
                max_age, min_hits, iou_thresh,
                gmc_enabled, gmc_downscale,
                result_q,
            ),
            name=f"Chunk-{chunk_idx:02d}-BWD",
            daemon=False,
        )

        processes.extend([p_fwd, p_bwd])

    # Start all processes in a single loop (not interleaved with join)
    t_launch = time.perf_counter()
    for p in processes:
        p.start()
        _log.info("[ChunkOrchestrator] Started %s (PID=%s)", p.name, p.pid)

    # --- Step 8: join() ALL processes ---
    # This is a BLOCKING loop. We do NOT drain the queue here.
    # Draining mid-run could make a failed process appear successful if it
    # put to the queue before crashing.
    _log.info(
        "[ChunkOrchestrator] Waiting for %d processes to complete...", len(processes)
    )
    for p in processes:
        p.join()
        _log.info(
            "[ChunkOrchestrator] %s joined (exitcode=%s)", p.name, p.exitcode
        )

    t_elapsed = time.perf_counter() - t_launch
    _log.info(
        "[ChunkOrchestrator] All %d processes joined. Wall-clock=%.2fs",
        len(processes), t_elapsed,
    )

    # --- Step 9: Drain queue AFTER all joins ---
    # All processes are dead; the queue is finite; no producer is alive.
    # Use get_nowait() in a try/except loop — NOT while not q.empty() which is unreliable.
    timing_results: Dict[Tuple[int, str], float] = {}
    while True:
        try:
            chunk_idx_r, pass_name_r, elapsed_r = result_q.get_nowait()
            timing_results[(chunk_idx_r, pass_name_r)] = elapsed_r
            _log.info(
                "[ChunkOrchestrator] Timing: chunk=%02d pass=%s elapsed=%.2fs",
                chunk_idx_r, pass_name_r, elapsed_r,
            )
        except Empty:
            break

    # --- Step 10: Check exit codes — raise if ANY failed ---
    failures: List[str] = []
    for p in processes:
        if p.exitcode != 0:
            failures.append(f"{p.name} (exitcode={p.exitcode})")

    if failures:
        # Do NOT partially assemble — all or nothing
        raise RuntimeError(
            f"[ChunkOrchestrator] CRITICAL: {len(failures)} subprocess(es) failed:\n"
            + "\n".join(f"  - {f}" for f in failures)
        )

    # --- Steps 11-13: Assemble and return ---
    elapsed_dict = _assemble(ckpt_dir, chunks, fwd_parquets, bwd_parquets)

    # Compute representative stage_3 / stage_4 elapsed = max across chunks
    # (wall-clock for all chunks ran in parallel, so max is the honest bottleneck)
    max_fwd = max(
        (v for (c, p), v in timing_results.items() if p == "fwd"),
        default=float("nan"),
    )
    max_bwd = max(
        (v for (c, p), v in timing_results.items() if p == "bwd"),
        default=float("nan"),
    )
    elapsed_dict["stage_3"] = max_fwd
    elapsed_dict["stage_4"] = max_bwd

    return elapsed_dict


def _assemble(
    ckpt_dir: Path,
    chunks: List[Tuple[int, int, int, int, int]],
    fwd_parquets: List[Path],
    bwd_parquets: List[Path],
) -> dict:
    """
    Reads all chunk parquets, concatenates, sorts, writes final stage_3 and stage_4 parquets.
    Returns empty elapsed dict (timings must be filled by caller if known).
    """
    _log.info("[ChunkOrchestrator] Assembling %d chunk parquets...", 2 * len(chunks))

    fwd_frames: List[pd.DataFrame] = []
    for p in fwd_parquets:
        df = pd.read_parquet(p)
        fwd_frames.append(df)
        _log.info("[ChunkOrchestrator] Read fwd chunk: %s  (%d rows)", p.name, len(df))

    bwd_frames: List[pd.DataFrame] = []
    for p in bwd_parquets:
        df = pd.read_parquet(p)
        bwd_frames.append(df)
        _log.info("[ChunkOrchestrator] Read bwd chunk: %s  (%d rows)", p.name, len(df))

    fwd_df = pd.concat(fwd_frames, ignore_index=True)
    bwd_df = pd.concat(bwd_frames, ignore_index=True)

    # Sort for deterministic output (same schema as single-pass)
    fwd_df = fwd_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    bwd_df = bwd_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)

    out3 = ckpt_dir / "stage_3_tracks_forward.parquet"
    out4 = ckpt_dir / "stage_4_tracks_backward.parquet"

    fwd_df.to_parquet(out3, index=False)
    bwd_df.to_parquet(out4, index=False)

    _log.info(
        "[ChunkOrchestrator] stage_3_tracks_forward.parquet: %d rows, %d unique tracks, %.2f MB",
        len(fwd_df), fwd_df["track_id"].nunique(), out3.stat().st_size / 1e6,
    )
    _log.info(
        "[ChunkOrchestrator] stage_4_tracks_backward.parquet: %d rows, %d unique tracks, %.2f MB",
        len(bwd_df), bwd_df["track_id"].nunique(), out4.stat().st_size / 1e6,
    )

    return {}  # timing dict filled by caller

# src/exp_det_track/stage_7_backfill.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    BACKFILL_INTERP_ENABLED,
    BACKFILL_KALMAN_ENABLED,
    BACKFILL_OPTFLOW_ENABLED,
    BACKFILL_MAX_GAP_FRAMES,
    PIPELINE_FORCE_RERUN,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)

# Sub-method imports (do NOT re-implement logic here — just import and call)
from src.exp_det_track.postprocess.backfill_interp import run_interpolation
from src.exp_det_track.postprocess.backfill_kalman import run_kalman_backfill
from src.exp_det_track.postprocess.backfill_optflow import run_optflow_backfill
from src.exp_det_track.postprocess.lineage import assert_unique_track_frame

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME  = "stage_6_tracks_stitched.parquet"
STAGE_OUTPUT_FILENAME = "stage_7_tracks_backfilled.parquet"

# Valid box_source values after backfill
_VALID_BOX_SOURCES = {"original", "interp", "kalman", "optflow"}



def _snapshot_synthetic_flags(df: pd.DataFrame) -> pd.Series:
    if "is_synthetic" not in df.columns:
        return pd.Series(dtype=bool)
    # Only store the True rows — False rows will be handled correctly by each sub-method
    synthetic_mask = df["is_synthetic"].astype(bool)
    true_rows = df.loc[synthetic_mask, ["track_id", "frame_id"]].copy()
    if true_rows.empty:
        return pd.Series(dtype=bool)
    # Build MultiIndex for fast lookup; .duplicated() is OK — (track, frame) combos unique
    idx = pd.MultiIndex.from_frame(true_rows)
    return pd.Series(True, index=idx, dtype=bool)


def _restore_synthetic_flags(
    df: pd.DataFrame,
    snapshot: pd.Series,
) -> pd.DataFrame:
    if snapshot.empty:
        return df  # nothing to restore; first method or no prior synthetics

    # Ensure is_synthetic column exists (sub-method should have created it)
    if "is_synthetic" not in df.columns:
        df = df.copy()
        df["is_synthetic"] = False

    # Build a MultiIndex from (track_id, frame_id) in df to match against snapshot
    df_index = pd.MultiIndex.from_arrays([df["track_id"], df["frame_id"]])

    # Identify which positional indices in df match a (track, frame) from snapshot
    in_snapshot = df_index.isin(snapshot.index)

    if in_snapshot.any():
        df = df.copy()
        # Restore is_synthetic=True for rows that were in the prior-method snapshot
        # (using .loc with boolean mask — preserves any new True rows added by sub-method)
        df.loc[in_snapshot, "is_synthetic"] = True
        _log.debug(
            "[Stage 7] Restored is_synthetic=True for %d rows reset by sub-method",
            int(in_snapshot.sum()),
        )

    return df



def run_backfill(
    df: pd.DataFrame,
    video_path: str,
    model_path: str,
    max_gap_frames: int,
    enable_interp: bool,
    enable_kalman: bool,
    enable_optflow: bool,
) -> Tuple[pd.DataFrame, Dict]:
    accumulated_df = df.copy()

    # Stats containers — None means the method was disabled / not run
    kalman_stats:   Optional[Dict] = None
    interp_stats:   Optional[Dict] = None
    optflow_stats:  Optional[Dict] = None

    if enable_kalman:
        _log.info("[Stage 7] Running Kalman backfill (Priority 2)...")
        t0 = time.perf_counter()
        # Snapshot synthetic flags before calling kalman so we can restore them
        # after — backfill_kalman.py unconditionally sets is_synthetic=False for
        # all rows it considers "original", which would overwrite earlier synthetic flags.
        pre_kalman_synthetic = _snapshot_synthetic_flags(accumulated_df)
        accumulated_df, kalman_stats = run_kalman_backfill(
            df             = accumulated_df,
            max_gap_frames = max_gap_frames,
        )
        # Restore any is_synthetic=True flags that kalman reset on prior-method rows
        accumulated_df = _restore_synthetic_flags(accumulated_df, pre_kalman_synthetic)
        _log.info(
            "[Stage 7] Kalman done in %.2fs — synth_rows=%d gaps_filled=%d",
            time.perf_counter() - t0,
            kalman_stats.get("n_synthetic_rows", 0),
            kalman_stats.get("n_gaps_filled", 0),
        )
    else:
        _log.info("[Stage 7] Kalman DISABLED (BACKFILL_KALMAN_ENABLED=false)")

    if enable_interp:
        _log.info("[Stage 7] Running interpolation backfill (Priority 3)...")
        t0 = time.perf_counter()
        # Snapshot synthetic flags before calling interp — same issue as kalman:
        # backfill_interp.py resets is_synthetic=False for all rows it touches.
        pre_interp_synthetic = _snapshot_synthetic_flags(accumulated_df)
        accumulated_df, interp_stats = run_interpolation(
            df             = accumulated_df,
            max_gap_frames = max_gap_frames,
        )
        # Restore any is_synthetic=True flags that interp reset on prior-method rows
        accumulated_df = _restore_synthetic_flags(accumulated_df, pre_interp_synthetic)
        _log.info(
            "[Stage 7] interp done in %.2fs — synth_rows=%d gaps_filled=%d",
            time.perf_counter() - t0,
            interp_stats.get("n_synthetic_rows", 0),
            interp_stats.get("n_gaps_filled", 0),
        )
    else:
        _log.info("[Stage 7] interp DISABLED (BACKFILL_INTERP_ENABLED=false)")

    if enable_optflow:
        _log.info("[Stage 7] Running optical flow backfill (Priority 4)...")
        t0 = time.perf_counter()
        # Snapshot synthetic flags before calling optflow for the same reason.
        pre_optflow_synthetic = _snapshot_synthetic_flags(accumulated_df)
        accumulated_df, optflow_stats = run_optflow_backfill(
            df             = accumulated_df,
            video_path     = video_path,
            max_gap_frames = max_gap_frames,
        )
        # Restore any is_synthetic=True flags that optflow reset on prior-method rows
        accumulated_df = _restore_synthetic_flags(accumulated_df, pre_optflow_synthetic)
        _log.info(
            "[Stage 7] optflow done in %.2fs — synth_rows=%d gaps_filled=%d",
            time.perf_counter() - t0,
            optflow_stats.get("n_synthetic_rows", 0),
            optflow_stats.get("n_gaps_filled", 0),
        )
    else:
        _log.info("[Stage 7] optflow DISABLED (BACKFILL_OPTFLOW_ENABLED=false)")

    def _safe_get(stats_dict: Optional[Dict], key: str) -> int:
        if stats_dict is None:
            return 0
        return int(stats_dict.get(key, 0))

    total_synthetic_rows = (
        _safe_get(kalman_stats,   "n_synthetic_rows")
        + _safe_get(interp_stats,   "n_synthetic_rows")
        + _safe_get(optflow_stats,  "n_synthetic_rows")
    )
    total_gaps_filled = (
        _safe_get(kalman_stats,   "n_gaps_filled")
        + _safe_get(interp_stats,   "n_gaps_filled")
        + _safe_get(optflow_stats,  "n_gaps_filled")
    )

    stats_dict: Dict = {
        "kalman"              : kalman_stats,
        "interp"              : interp_stats,
        "optflow"             : optflow_stats,
        "total_synthetic_rows": total_synthetic_rows,
        "total_gaps_filled"   : total_gaps_filled,
    }

    return accumulated_df, stats_dict



def run(
    exp_id:          Optional[str]   = None,
    force_rerun:     Optional[bool]  = None,
    video_path:      str             = "",
    model_path:      str             = "",
    max_gap_frames:  Optional[int]   = None,
    enable_interp:   Optional[bool]  = None,
    enable_kalman:   Optional[bool]  = None,
    enable_optflow:  Optional[bool]  = None,
) -> Path:
    # --- Resolve parameters (CLI / caller args > config defaults) ---
    _max_gap      = max_gap_frames  if max_gap_frames  is not None else BACKFILL_MAX_GAP_FRAMES
    _en_interp    = enable_interp   if enable_interp   is not None else BACKFILL_INTERP_ENABLED
    _en_kalman    = enable_kalman   if enable_kalman   is not None else BACKFILL_KALMAN_ENABLED
    _en_optflow   = enable_optflow  if enable_optflow  is not None else BACKFILL_OPTFLOW_ENABLED
    should_force  = force_rerun     if force_rerun     is not None else PIPELINE_FORCE_RERUN

    ckpt_dir  = get_checkpoint_dir(exp_id)
    in_path   = ckpt_dir / STAGE_INPUT_FILENAME
    out_path  = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    if out_path.exists() and not should_force:
        _log.info(
            "[Stage 7] Checkpoint found -- skipping backfill. Delete %s to re-run.",
            out_path,
        )
        return out_path

    # --- Input validation ---
    if not in_path.exists():
        raise FileNotFoundError(
            f"[Stage 7] Stage 6 output not found: {in_path}. "
            "Run stage_6_aflink.py first."
        )

    _log.info("[Stage 7] Starting backfill orchestrator.")
    _log.info(
        "[Stage 7] Config: max_gap=%d  interp=%s  kalman=%s  optflow=%s",
        _max_gap, _en_interp, _en_kalman, _en_optflow,
    )

    t_start = time.perf_counter()

    # --- Load stage 6 output ---
    in_df = pd.read_parquet(in_path)
    assert_unique_track_frame(in_df, "Stage 7 Input (Stage 6)")
    n_input_rows   = len(in_df)
    n_input_tracks = in_df["track_id"].nunique()

    _log.info(
        "[Stage 7] Loaded stage 6: %d rows, %d unique tracks",
        n_input_rows, n_input_tracks,
    )

    # --- Run the backfill chain ---
    out_df, stats = run_backfill(
        df             = in_df,
        video_path     = video_path,
        model_path     = model_path,
        max_gap_frames = _max_gap,
        enable_interp  = _en_interp,
        enable_kalman  = _en_kalman,
        enable_optflow = _en_optflow,
    )

    elapsed = time.perf_counter() - t_start

    # --- §8: src_det_idx carry-through ---
    # Original rows carry src_det_idx from stage_6; synthetic backfill rows have
    # no source detection, so concat leaves them NaN — fill with the -1 sentinel.
    if "src_det_idx" not in out_df.columns:
        out_df["src_det_idx"] = -1
    out_df["src_det_idx"] = out_df["src_det_idx"].fillna(-1).astype("int64")

    # --- Type normalisation ---
    # Enforce consistent dtypes before verification and write.
    out_df = out_df.astype({
        "frame_id"    : "int64",
        "track_id"    : "int64",
        "x1"          : "float32",
        "y1"          : "float32",
        "x2"          : "float32",
        "y2"          : "float32",
        "conf"        : "float32",
        "box_source"  : "str",
        "is_synthetic": "bool",
        "src_det_idx" : "int64",
    })

    # Enforce canonical column order for stage_7
    out_df = out_df[[
        "frame_id", "track_id",
        "x1", "y1", "x2", "y2",
        "conf", "box_source", "is_synthetic", "src_det_idx",
    ]]

    # Sort for deterministic Parquet layout
    out_df = out_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)


    # Gate 1: No NaN values in any coordinate column
    coord_cols = ["x1", "y1", "x2", "y2"]
    nan_count = int(out_df[coord_cols].isnull().sum().sum())
    if nan_count > 0:
        raise RuntimeError(
            f"[Stage 7] CRITICAL Gate 1 FAILED: {nan_count} NaN values in "
            f"coordinate columns {coord_cols}. Check sub-method implementations."
        )
    _log.info("[Stage 7] Gate 1 PASSED: nan_count=%d in coordinate columns", nan_count)

    # Gate 2: No negative coordinates
    neg_count = int(
        ((out_df[coord_cols] < 0).any(axis=1)).sum()
    )
    if neg_count > 0:
        # [WARNING] Clamp rather than raise — defensive, matches stage_6 behaviour
        _log.warning(
            "[WARNING] Gate 2: %d rows have negative coordinates after backfill. "
            "Clamping to 0.",
            neg_count,
        )
        for col in coord_cols:
            out_df[col] = out_df[col].clip(lower=0.0).astype("float32")
    _log.info(
        "[Stage 7] Gate 2 PASSED: negative_coord_rows=%d (clamped if >0)", neg_count
    )

    # Gate 3: is_synthetic column exists and is bool dtype
    if "is_synthetic" not in out_df.columns:
        raise RuntimeError(
            "[Stage 7] CRITICAL Gate 3 FAILED: 'is_synthetic' column missing from output."
        )
    is_bool = str(out_df["is_synthetic"].dtype) == "bool"
    if not is_bool:
        # Coerce to bool — this should not happen after the astype() above
        _log.warning(
            "[WARNING] Gate 3: is_synthetic dtype=%s, expected bool — coercing.",
            out_df["is_synthetic"].dtype,
        )
        out_df["is_synthetic"] = out_df["is_synthetic"].astype(bool)
    _log.info(
        "[Stage 7] Gate 3 PASSED: is_synthetic exists, dtype=%s",
        out_df["is_synthetic"].dtype,
    )

    # Gate 4: box_source column exists; values must be a subset of allowed set
    if "box_source" not in out_df.columns:
        raise RuntimeError(
            "[Stage 7] CRITICAL Gate 4 FAILED: 'box_source' column missing from output."
        )
    found_sources = set(out_df["box_source"].unique().tolist())
    invalid_sources = found_sources - _VALID_BOX_SOURCES
    if invalid_sources:
        raise RuntimeError(
            f"[Stage 7] CRITICAL Gate 4 FAILED: box_source contains invalid values "
            f"{invalid_sources}. Allowed: {_VALID_BOX_SOURCES}"
        )
    _log.info(
        "[Stage 7] Gate 4 PASSED: box_source values=%s (all within allowed set)",
        sorted(found_sources),
    )

    # Gate 5: Row count >= stage_6 row count (no rows dropped)
    n_output_rows = len(out_df)
    if n_output_rows < n_input_rows:
        raise RuntimeError(
            f"[Stage 7] CRITICAL Gate 5 FAILED: output has {n_output_rows} rows "
            f"but input had {n_input_rows} rows. Backfill must not drop rows."
        )
    _log.info(
        "[Stage 7] Gate 5 PASSED: output_rows=%d >= input_rows=%d "
        "(synthetic_rows_added=%d)",
        n_output_rows, n_input_rows, n_output_rows - n_input_rows,
    )

    # --- Schema validation via utils.py ---
    validate_schema(out_df, "stage_7")

    # --- Summary log ---
    n_synthetic = int(out_df["is_synthetic"].sum())
    _log.info(
        "[Stage 7] Complete: rows=%d  tracks=%d  synthetic_rows=%d (%.1f%%)  "
        "total_gaps_filled=%d  elapsed=%.2fs",
        n_output_rows,
        out_df["track_id"].nunique(),
        n_synthetic,
        100.0 * n_synthetic / n_output_rows if n_output_rows > 0 else 0.0,
        stats["total_gaps_filled"],
        elapsed,
    )
    _log.info(
        "[Stage 7] Method breakdown: "
        "kalman_synth=%d  interp_synth=%d  optflow_synth=%d",
        stats["kalman"]["n_synthetic_rows"]   if stats["kalman"]   else 0,
        stats["interp"]["n_synthetic_rows"]   if stats["interp"]   else 0,
        stats["optflow"]["n_synthetic_rows"]  if stats["optflow"]  else 0,
    )

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 7] Written: %s  (%d rows, %d tracks, %.2f MB)",
        out_path, n_output_rows, out_df["track_id"].nunique(),
        out_path.stat().st_size / 1e6,
    )

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage 7: Backfill missing bounding boxes. "
            "Reads stage_6_tracks_stitched.parquet, writes stage_7_tracks_backfilled.parquet."
        )
    )
    parser.add_argument(
        "--exp-id", default=None,
        help="Experiment ID (default: from config PIPELINE_EXP_ID)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-run even if checkpoint exists",
    )
    parser.add_argument(
        "--video", default="",
        help="Path to source video file (required for optflow)",
    )
    parser.add_argument(
        "--model-path", default="",
        help="Path to YOLO weights file (unused by the current backfill sub-methods)",
    )
    parser.add_argument(
        "--max-gap", type=int, default=None,
        help=f"Max gap frames to fill (default: BACKFILL_MAX_GAP_FRAMES={BACKFILL_MAX_GAP_FRAMES})",
    )
    # --enable-interp / --no-interp (default: True via config)
    parser.add_argument(
        "--enable-interp", dest="enable_interp", action="store_true", default=None,
        help=f"Enable interpolation backfill (config default: BACKFILL_INTERP_ENABLED={BACKFILL_INTERP_ENABLED})",
    )
    parser.add_argument(
        "--no-interp", dest="enable_interp", action="store_false",
        help="Disable interpolation backfill",
    )
    # --enable-kalman / --no-kalman (default: True via config)
    parser.add_argument(
        "--enable-kalman", dest="enable_kalman", action="store_true", default=None,
        help=f"Enable Kalman backfill (config default: BACKFILL_KALMAN_ENABLED={BACKFILL_KALMAN_ENABLED})",
    )
    parser.add_argument(
        "--no-kalman", dest="enable_kalman", action="store_false",
        help="Disable Kalman backfill",
    )
    # --enable-optflow / --no-optflow (default: False via config)
    parser.add_argument(
        "--enable-optflow", dest="enable_optflow", action="store_true", default=None,
        help=f"Enable optical flow backfill (config default: BACKFILL_OPTFLOW_ENABLED={BACKFILL_OPTFLOW_ENABLED})",
    )
    parser.add_argument(
        "--no-optflow", dest="enable_optflow", action="store_false",
        help="Disable optical flow backfill",
    )

    args = parser.parse_args()

    out = run(
        exp_id          = args.exp_id,
        force_rerun     = args.force or None,
        video_path      = args.video,
        model_path      = args.model_path,
        max_gap_frames  = args.max_gap,
        enable_interp   = args.enable_interp,
        enable_kalman   = args.enable_kalman,
        enable_optflow  = args.enable_optflow,
    )
    print(f"Stage 7 complete -> {out}")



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

    print("\n=== stage_7_backfill.py Smoke Test ===\n")
    print("Config: interp=True  kalman=True  optflow=False")
    print("Input:  data/experiments/exp_test/pipeline/stage_6_tracks_stitched.parquet")
    print()

    # Stage_6 Parquet path
    stage6_path = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / "stage_6_tracks_stitched.parquet"
    )

    if not stage6_path.exists():
        print(f"[FAIL] Stage_6 Parquet not found: {stage6_path}")
        print("Run stage_6_aflink.py --exp-id exp_test first.")
        sys.exit(1)

    # Load stage_6
    df_in = pd.read_parquet(stage6_path)
    stage6_row_count = len(df_in)
    print(f"Stage_6 input: {stage6_row_count} rows | {df_in['track_id'].nunique()} tracks\n")

    # Force re-run for the smoke test (delete checkpoint if present)
    expected_out = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / STAGE_OUTPUT_FILENAME
    )
    if expected_out.exists():
        expected_out.unlink()
        print(f"[INFO] Removed existing checkpoint: {expected_out}\n")

    # Run the stage
    try:
        out_path = run(
            exp_id          = "exp_test",
            force_rerun     = True,
            video_path      = str(_REPO_ROOT / "data" / "raw" / "test_clip_300.mp4"),
            model_path      = str(_REPO_ROOT / "models" / "yolo26l.pt"),
            max_gap_frames  = BACKFILL_MAX_GAP_FRAMES,
            enable_interp   = True,
            enable_kalman   = True,
            enable_optflow  = False,   # no video seek required
        )
    except Exception as exc:
        import traceback
        print(f"\n[FAIL] run() raised an exception: {exc}")
        traceback.print_exc()
        sys.exit(1)

    # Load the written Parquet for assertions
    df_out = pd.read_parquet(out_path)

    # Also get the stats by re-running run_backfill() on the df (for stats_dict assertions)
    # We call run_backfill() directly on the in_df to get the stats dict
    _, stats = run_backfill(
        df             = df_in,
        video_path     = str(_REPO_ROOT / "data" / "raw" / "test_clip_300.mp4"),
        model_path     = str(_REPO_ROOT / "models" / "yolo26l.pt"),
        max_gap_frames = BACKFILL_MAX_GAP_FRAMES,
        enable_interp  = True,
        enable_kalman  = True,
        enable_optflow = False,
    )

    print(f"\nrun() completed. Output Parquet: {out_path}\n")
    print(f"Output: {len(df_out)} rows | {df_out['track_id'].nunique()} tracks\n")


    # 1. Output Parquet exists
    check(out_path.exists(), f"Output Parquet exists: {out_path}")

    # 2. is_synthetic column exists and is bool
    check(
        "is_synthetic" in df_out.columns,
        "is_synthetic column exists in output",
    )
    if "is_synthetic" in df_out.columns:
        check(
            df_out["is_synthetic"].dtype == bool or str(df_out["is_synthetic"].dtype) == "bool",
            f"is_synthetic is bool dtype (got {df_out['is_synthetic'].dtype})",
        )

    # 3. box_source column exists; values subset of allowed set
    check(
        "box_source" in df_out.columns,
        "box_source column exists in output",
    )
    if "box_source" in df_out.columns:
        found_sources = set(df_out["box_source"].unique().tolist())
        check(
            found_sources <= _VALID_BOX_SOURCES,
            f"box_source values {sorted(found_sources)} are a subset of {sorted(_VALID_BOX_SOURCES)}",
        )

    # 4. No NaN values in coordinate columns
    coord_cols = ["x1", "y1", "x2", "y2"]
    nan_count = int(df_out[coord_cols].isnull().sum().sum())
    check(
        nan_count == 0,
        f"No NaN values in coordinate columns (nan_count={nan_count})",
    )

    # 5. Row count >= stage_6 row count
    check(
        len(df_out) >= stage6_row_count,
        f"Row count {len(df_out)} >= stage_6 count {stage6_row_count}",
    )

    # 6. Synthetic rows > 0 (some gaps must have been filled)
    n_synthetic = int(df_out["is_synthetic"].sum()) if "is_synthetic" in df_out.columns else 0
    check(
        n_synthetic > 0,
        f"Synthetic rows > 0 (got {n_synthetic}) — at least some gaps filled",
    )

    # 7. stats_dict has all required keys
    required_stats_keys = {
        "interp", "kalman", "optflow",
        "total_synthetic_rows", "total_gaps_filled",
    }
    check(
        required_stats_keys <= set(stats.keys()),
        f"stats_dict has all required keys: {sorted(required_stats_keys)} "
        f"(found: {sorted(stats.keys())})",
    )

    # 8. stats["optflow"] is None (disabled)
    check(
        stats.get("optflow") is None,
        "stats['optflow'] is None (optflow was disabled)",
    )

    # 10. stats["interp"] is not None (enabled)
    check(
        stats.get("interp") is not None,
        "stats['interp'] is not None (interp was enabled)",
    )

    # 11. stats["kalman"] is not None (enabled)
    check(
        stats.get("kalman") is not None,
        "stats['kalman'] is not None (kalman was enabled)",
    )

    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'='*60}")
    print(f"Smoke test complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED -- stage_7_backfill.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

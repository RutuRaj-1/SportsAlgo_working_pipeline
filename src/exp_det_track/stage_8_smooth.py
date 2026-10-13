# src/exp_det_track/stage_8_smooth.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    SMOOTHING_METHOD,
    GSI_TAU,
    PIPELINE_FORCE_RERUN,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)
from src.exp_det_track.postprocess.gsi import run_gsi

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME  = "stage_7_tracks_backfilled.parquet"
STAGE_OUTPUT_FILENAME = "stage_8_tracks_smoothed.parquet"

# Coordinate columns that are smoothed (metadata columns preserved verbatim)
_COORD_COLS = ["x1", "y1", "x2", "y2"]



def run_smooth(
    df: pd.DataFrame,
    method: str,
    tau: int,
) -> Tuple[pd.DataFrame, Dict]:
    method_lower = method.lower().strip()

    if method_lower == "gsi":
        _log.info(
            "[Stage 8] Smoothing method=GSI  tau=%d  (kernel_len=%d)",
            tau, 2 * tau + 1,
        )
        return run_gsi(df=df, tau=tau)

    # Future methods — stubs for forward-compatibility
    elif method_lower in ("rts", "spline"):
        raise NotImplementedError(
            f"[Stage 8] Smoothing method '{method}' is not yet implemented in this session. "
            f"Only 'gsi' is supported.  Set SMOOTHING_METHOD=gsi (or --method gsi)."
        )
    else:
        raise NotImplementedError(
            f"[Stage 8] Unknown smoothing method '{method}'. "
            f"Supported: 'gsi'.  Future: 'rts', 'spline'."
        )



def run(
    exp_id:      Optional[str]  = None,
    force_rerun: Optional[bool] = None,
    method:      Optional[str]  = None,
    tau:         Optional[int]  = None,
) -> Path:
    # --- Resolve parameters (caller args > config defaults) ---
    _method       = method      if method      is not None else SMOOTHING_METHOD
    _tau          = tau         if tau         is not None else GSI_TAU
    should_force  = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN

    ckpt_dir  = get_checkpoint_dir(exp_id)
    in_path   = ckpt_dir / STAGE_INPUT_FILENAME
    out_path  = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    if out_path.exists() and not should_force:
        _log.info(
            "[Stage 8] Checkpoint found -- skipping smoothing. Delete %s to re-run.",
            out_path,
        )
        return out_path

    # --- Input validation ---
    if not in_path.exists():
        raise FileNotFoundError(
            f"[Stage 8] Stage 7 output not found: {in_path}. "
            "Run stage_7_backfill.py first."
        )

    _log.info("[Stage 8] Starting smoothing. method=%s  tau=%d", _method, _tau)

    t_start = time.perf_counter()

    # --- Load stage 7 output ---
    in_df = pd.read_parquet(in_path)

    # --- Defensive dedup on (track_id, frame_id) before GSI reindex ---
    # Any upstream merge (e.g. an appearance-led co-present stitch) can emit duplicate
    # (track_id, frame_id) rows, which break the per-track dense reindex inside GSI. Drop
    # duplicates keeping the highest-conf row (ties -> first). No-op (byte-identical) when the
    # input is already clean, so this cannot change default-path output.
    dup_mask = in_df.duplicated(subset=["track_id", "frame_id"], keep=False)
    n_dup = int(dup_mask.sum())
    if n_dup > 0:
        _log.warning(
            "[Stage 8][DEDUP] %d duplicate (track_id,frame_id) rows -- deduping "
            "(highest-conf wins) before smoothing. Upstream merge produced co-located rows.",
            n_dup,
        )
        in_df = (in_df.sort_values("conf", ascending=False)
                      .drop_duplicates(subset=["track_id", "frame_id"], keep="first")
                      .reset_index(drop=True))

    n_input_rows   = len(in_df)
    n_input_tracks = in_df["track_id"].nunique()

    _log.info(
        "[Stage 8] Loaded stage 7: %d rows, %d unique tracks",
        n_input_rows, n_input_tracks,
    )

    # Snapshot is_synthetic and box_source BEFORE smoothing (for Gate 3 comparison)
    # Use (track_id, frame_id) as key — these uniquely identify each row
    # We align by index after smoothing; sort ensures stable alignment
    in_df_sorted = in_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    snapshot_is_synthetic = in_df_sorted["is_synthetic"].values.copy()
    snapshot_box_source   = in_df_sorted["box_source"].values.copy()

    # --- Run smoothing ---
    out_df, stats = run_smooth(df=in_df, method=_method, tau=_tau)

    elapsed = time.perf_counter() - t_start

    # --- §8: re-attach src_det_idx ---
    # GSI only carries src_det_idx for single-row tracks (early return) and drops it
    # for smoothed multi-row tracks, so its column is unreliable. Drop whatever GSI
    # produced and re-attach authoritatively from in_df by (track_id, frame_id) key —
    # GSI preserves the exact row set, so this is a 1:1 join that cannot change the count.
    out_df = out_df.drop(columns=["src_det_idx"], errors="ignore")
    src_idx_lookup = in_df[["track_id", "frame_id", "src_det_idx"]]
    out_df = out_df.merge(src_idx_lookup, on=["track_id", "frame_id"], how="left")
    out_df["src_det_idx"] = out_df["src_det_idx"].fillna(-1).astype("int64")

    # --- Type normalisation before gates and write ---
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

    # Enforce canonical column order for stage_8
    out_df = out_df[[
        "frame_id", "track_id",
        "x1", "y1", "x2", "y2",
        "conf", "box_source", "is_synthetic", "src_det_idx",
    ]]

    # Sort for deterministic Parquet layout (same order as snapshot taken above)
    out_df = out_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)


    # Gate 1: No NaN values in any coordinate column
    nan_count = int(out_df[_COORD_COLS].isnull().sum().sum())
    if nan_count > 0:
        raise RuntimeError(
            f"[Stage 8] CRITICAL Gate 1 FAILED: {nan_count} NaN values in "
            f"coordinate columns {_COORD_COLS}. Check GSI implementation."
        )
    _log.info("[Stage 8] Gate 1 PASSED: nan_count=%d in coordinate columns", nan_count)

    # Gate 2: Row count == stage_7 row count (smoothing must not add or drop rows)
    n_output_rows = len(out_df)
    if n_output_rows != n_input_rows:
        raise RuntimeError(
            f"[Stage 8] CRITICAL Gate 2 FAILED: output has {n_output_rows} rows "
            f"but stage_7 input had {n_input_rows} rows. "
            "Smoothing must preserve row count exactly (strict equality)."
        )
    _log.info(
        "[Stage 8] Gate 2 PASSED: output_rows=%d == input_rows=%d",
        n_output_rows, n_input_rows,
    )

    # Gate 3: is_synthetic and box_source are unchanged (byte-for-byte identical)
    # Compare after sorting both by (track_id, frame_id) — same order as snapshot
    out_is_synthetic = out_df["is_synthetic"].values
    out_box_source   = out_df["box_source"].values

    is_synthetic_ok = (out_is_synthetic == snapshot_is_synthetic).all()
    if not is_synthetic_ok:
        n_diff = int((out_is_synthetic != snapshot_is_synthetic).sum())
        raise RuntimeError(
            f"[Stage 8] CRITICAL Gate 3 FAILED: is_synthetic changed for {n_diff} rows. "
            "GSI must not alter is_synthetic metadata."
        )
    _log.info("[Stage 8] Gate 3a PASSED: is_synthetic values unchanged")

    box_source_ok = (out_box_source == snapshot_box_source).all()
    if not box_source_ok:
        n_diff = int((out_box_source != snapshot_box_source).sum())
        raise RuntimeError(
            f"[Stage 8] CRITICAL Gate 3 FAILED: box_source changed for {n_diff} rows. "
            "GSI must not alter box_source metadata."
        )
    _log.info("[Stage 8] Gate 3b PASSED: box_source values unchanged")

    # --- Schema validation via utils.py ---
    validate_schema(out_df, "stage_8")

    # --- Summary log ---
    n_synthetic = int(out_df["is_synthetic"].sum())
    _log.info(
        "[Stage 8] Complete: rows=%d  tracks=%d  synthetic_rows=%d (%.1f%%)  "
        "method=%s  tau=%d  elapsed=%.2fs",
        n_output_rows,
        out_df["track_id"].nunique(),
        n_synthetic,
        100.0 * n_synthetic / n_output_rows if n_output_rows > 0 else 0.0,
        _method, _tau, elapsed,
    )
    _log.info("[Stage 8] Smoothing stats: %s", stats)

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 8] Written: %s  (%d rows, %d tracks, %.2f MB)",
        out_path, n_output_rows, out_df["track_id"].nunique(),
        out_path.stat().st_size / 1e6,
    )

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage 8: Smooth bounding box coordinates. "
            "Reads stage_7_tracks_backfilled.parquet, "
            "writes stage_8_tracks_smoothed.parquet."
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
        "--method", default=None,
        help=f"Smoothing method: 'gsi' (default: SMOOTHING_METHOD={SMOOTHING_METHOD})",
    )
    parser.add_argument(
        "--tau", type=int, default=None,
        help=f"GSI kernel half-width in frames (default: GSI_TAU={GSI_TAU})",
    )

    args = parser.parse_args()

    out = run(
        exp_id      = args.exp_id,
        force_rerun = args.force or None,
        method      = args.method,
        tau         = args.tau,
    )
    print(f"Stage 8 complete -> {out}")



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

    print("\n=== stage_8_smooth.py Smoke Test ===\n")
    print("Config: method=gsi  tau=10 (config default)")
    print("Input:  data/experiments/exp_test/pipeline/stage_7_tracks_backfilled.parquet")
    print()

    # Stage_7 Parquet path
    stage7_path = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / "stage_7_tracks_backfilled.parquet"
    )

    if not stage7_path.exists():
        print(f"[FAIL] Stage_7 Parquet not found: {stage7_path}")
        print("Run stage_7_backfill.py --exp-id exp_test first.")
        sys.exit(1)

    # Load stage_7 for reference counts and metadata
    df_stage7 = pd.read_parquet(stage7_path)
    stage7_row_count = len(df_stage7)
    print(f"Stage_7 input: {stage7_row_count} rows | {df_stage7['track_id'].nunique()} tracks\n")

    # Sort stage_7 by (track_id, frame_id) for metadata comparison
    df_stage7_sorted = df_stage7.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)
    stage7_is_synthetic = df_stage7_sorted["is_synthetic"].values
    stage7_box_source   = df_stage7_sorted["box_source"].values
    stage7_coords       = df_stage7_sorted[["x1", "y1", "x2", "y2"]].values.copy()

    # Force re-run for the smoke test (delete checkpoint so results are always fresh)
    expected_out = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / STAGE_OUTPUT_FILENAME
    )
    if expected_out.exists():
        expected_out.unlink()
        print(f"[INFO] Removed existing checkpoint: {expected_out}\n")

    # Run the stage
    try:
        out_path, stats_out = _run_and_capture_stats(
            exp_id      = "exp_test",
            force_rerun = True,
            method      = "gsi",
            tau         = GSI_TAU,
        )
    except Exception as exc:
        print(f"\n[FAIL] run() raised an exception: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    check(
        out_path.exists(),
        f"Output Parquet exists at {out_path}"
    )

    df_out = pd.read_parquet(out_path)
    df_out_sorted = df_out.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    # Row count == 5811 (strict equality per spec)
    check(
        len(df_out) == stage7_row_count,
        f"Row count == {stage7_row_count} (got {len(df_out)})"
    )

    # No NaN in coordinate columns
    nan_count = int(df_out_sorted[["x1", "y1", "x2", "y2"]].isnull().sum().sum())
    check(
        nan_count == 0,
        f"No NaN in coordinate columns (NaN count={nan_count})"
    )

    # is_synthetic column exists and values match stage_7 (unchanged)
    check(
        "is_synthetic" in df_out_sorted.columns,
        "is_synthetic column exists in output"
    )
    out_is_synthetic = df_out_sorted["is_synthetic"].values
    is_syn_unchanged = (out_is_synthetic == stage7_is_synthetic).all()
    check(
        is_syn_unchanged,
        f"is_synthetic values unchanged (True count: "
        f"stage7={stage7_is_synthetic.sum()}, out={out_is_synthetic.sum()})"
    )

    # box_source column exists and values match stage_7 (unchanged)
    check(
        "box_source" in df_out_sorted.columns,
        "box_source column exists in output"
    )
    out_box_source = df_out_sorted["box_source"].values
    box_src_unchanged = (out_box_source == stage7_box_source).all()
    check(
        box_src_unchanged,
        f"box_source values unchanged (unique: {set(out_box_source)})"
    )

    # Coordinates have changed (smoothing had effect on at least some tracks)
    out_coords = df_out_sorted[["x1", "y1", "x2", "y2"]].values
    import numpy as _np
    coord_diff = _np.abs(out_coords - stage7_coords)
    max_diff   = float(coord_diff.max())
    any_change = max_diff > 1e-3
    check(
        any_change,
        f"Coordinates changed after smoothing (max coord diff={max_diff:.3f} px)"
    )

    # stats_dict has required keys
    check(
        "n_tracks" in stats_out,
        f"stats_dict has 'n_tracks' key (value={stats_out.get('n_tracks')})"
    )
    check(
        "n_rows_smoothed" in stats_out,
        f"stats_dict has 'n_rows_smoothed' key (value={stats_out.get('n_rows_smoothed')})"
    )
    check(
        "tau" in stats_out,
        f"stats_dict has 'tau' key (value={stats_out.get('tau')})"
    )

    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'=' * 55}")
    print(f"Smoke test complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED — stage_8_smooth.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)


def _run_and_capture_stats(
    exp_id:      str,
    force_rerun: bool,
    method:      str,
    tau:         int,
) -> Tuple[Path, Dict]:
    # Step 1: Load stage_7 directly to get stats_dict
    ckpt_dir  = get_checkpoint_dir(exp_id)
    in_path   = ckpt_dir / STAGE_INPUT_FILENAME
    in_df     = pd.read_parquet(in_path)
    _, stats  = run_smooth(df=in_df, method=method, tau=tau)

    # Step 2: Run the full stage (writes Parquet, runs gates)
    out_path = run(
        exp_id      = exp_id,
        force_rerun = force_rerun,
        method      = method,
        tau         = tau,
    )

    return out_path, stats



if __name__ == "__main__":
    # Note: The CLI argparse block above already handles __main__.
    # To run the smoke test, call __smoke_test__() from an external script:
    #   python -c "from src.exp_det_track.stage_8_smooth import __smoke_test__; __smoke_test__()"
    pass

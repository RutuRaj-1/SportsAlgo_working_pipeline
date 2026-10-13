# src/exp_det_track/stage_9_emit.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    PIPELINE_FORCE_RERUN,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME  = "stage_8_tracks_smoothed.parquet"
STAGE_OUTPUT_FILENAME = "stage_9_final.parquet"

# 1080p bounds for Gate 4 (out-of-bounds warning — not a hard error)
_FRAME_WIDTH  = 1920
_FRAME_HEIGHT = 1080

# Coordinate columns used in gate checks
_COORD_COLS = ["x1", "y1", "x2", "y2"]



def compute_track_confidence(df: pd.DataFrame) -> pd.Series:
    required = {"track_id", "conf", "is_synthetic"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"[Stage 9] compute_track_confidence: missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    result: Dict[int, float] = {}

    for track_id, group in df.groupby("track_id"):
        # Boolean mask: True for original rows (weight=1), False for synthetic (weight=0)
        is_original = ~group["is_synthetic"].astype(bool)

        if is_original.any():
            # Weighted mean: only original rows contribute
            original_conf = group.loc[is_original, "conf"].values.astype(np.float64)
            track_conf = float(original_conf.mean())
        else:
            # Fallback: all rows are synthetic — use unweighted mean of all conf
            # This handles orphan backward tracks that were entirely backfilled.
            _log.warning(
                "[Stage 9] track_id=%d has ALL synthetic rows (%d rows). "
                "Falling back to unweighted mean conf for track_confidence.",
                int(track_id), len(group),
            )
            track_conf = float(group["conf"].values.astype(np.float64).mean())

        result[int(track_id)] = track_conf

    # Build Series indexed by track_id, dtype float32
    conf_series = pd.Series(result, name="track_confidence", dtype="float32")
    conf_series.index.name = "track_id"
    return conf_series



def run_emit(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    required_cols = [
        "frame_id", "track_id", "x1", "y1", "x2", "y2",
        "conf", "box_source", "is_synthetic",
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"[Stage 9] run_emit: missing required columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    # --- Compute per-track confidence ---
    track_conf_series = compute_track_confidence(df)

    # --- Broadcast to every row: merge on track_id ---
    # Convert Series to DataFrame for merge
    track_conf_df = track_conf_series.reset_index()
    track_conf_df.columns = ["track_id", "track_confidence"]
    track_conf_df["track_id"] = track_conf_df["track_id"].astype("int64")
    track_conf_df["track_confidence"] = track_conf_df["track_confidence"].astype("float32")

    emit_df = df.merge(track_conf_df, on="track_id", how="left")

    # Verify merge did not change row count
    if len(emit_df) != len(df):
        raise RuntimeError(
            f"[Stage 9] CRITICAL: merge changed row count: {len(df)} -> {len(emit_df)}. "
            "This should never happen — investigate merge logic."
        )

    # --- Compute stats dict ---
    n_tracks          = int(emit_df["track_id"].nunique())
    n_rows            = int(len(emit_df))
    n_synthetic_rows  = int(emit_df["is_synthetic"].astype(bool).sum())
    synthetic_ratio   = n_synthetic_rows / n_rows if n_rows > 0 else 0.0

    tc_values = track_conf_series.values.astype(np.float64)
    mean_tc   = float(tc_values.mean())   if len(tc_values) > 0 else 0.0
    min_tc    = float(tc_values.min())    if len(tc_values) > 0 else 0.0
    max_tc    = float(tc_values.max())    if len(tc_values) > 0 else 0.0

    stats_dict: Dict = {
        "n_tracks"              : n_tracks,
        "n_rows"                : n_rows,
        "n_synthetic_rows"      : n_synthetic_rows,
        "synthetic_ratio"       : synthetic_ratio,
        "mean_track_confidence" : mean_tc,
        "min_track_confidence"  : min_tc,
        "max_track_confidence"  : max_tc,
    }

    return emit_df, stats_dict



def run(
    exp_id:      Optional[str]  = None,
    force_rerun: Optional[bool] = None,
) -> Path:
    # --- Resolve parameters ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN

    ckpt_dir = get_checkpoint_dir(exp_id)
    in_path  = ckpt_dir / STAGE_INPUT_FILENAME
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    if out_path.exists() and not should_force:
        _log.info(
            "[Stage 9] Checkpoint found -- skipping emit. Delete %s to re-run.",
            out_path,
        )
        return out_path

    # --- Input validation ---
    if not in_path.exists():
        raise FileNotFoundError(
            f"[Stage 9] Stage 8 output not found: {in_path}. "
            "Run stage_8_smooth.py first."
        )

    _log.info("[Stage 9] Starting final emit.")
    t_start = time.perf_counter()

    # --- Load stage 8 output ---
    in_df = pd.read_parquet(in_path)
    n_input_rows   = len(in_df)
    n_input_tracks = in_df["track_id"].nunique()

    _log.info(
        "[Stage 9] Loaded stage 8: %d rows, %d unique tracks",
        n_input_rows, n_input_tracks,
    )

    # --- Run emit (adds track_confidence) ---
    out_df, stats = run_emit(df=in_df)

    elapsed = time.perf_counter() - t_start

    # --- Type normalisation before gates and write ---
    out_df = out_df.astype({
        "frame_id"        : "int64",
        "track_id"        : "int64",
        "x1"              : "float32",
        "y1"              : "float32",
        "x2"              : "float32",
        "y2"              : "float32",
        "conf"            : "float32",
        "box_source"      : "str",
        "is_synthetic"    : "bool",
        "track_confidence": "float32",
        "src_det_idx"     : "int64",
    })

    # Enforce canonical column order for stage_9
    out_df = out_df[[
        "frame_id", "track_id",
        "x1", "y1", "x2", "y2",
        "conf", "box_source", "is_synthetic",
        "track_confidence", "src_det_idx",
    ]]

    # Sort for deterministic Parquet layout
    out_df = out_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)


    # Gate 1: track_confidence column exists and has no NaN
    if "track_confidence" not in out_df.columns:
        raise RuntimeError(
            "[Stage 9] CRITICAL Gate 1 FAILED: 'track_confidence' column missing."
        )
    tc_nan_count = int(out_df["track_confidence"].isnull().sum())
    if tc_nan_count > 0:
        raise RuntimeError(
            f"[Stage 9] CRITICAL Gate 1 FAILED: {tc_nan_count} NaN values in "
            "'track_confidence' column. Check compute_track_confidence() logic."
        )
    _log.info(
        "[Stage 9] Gate 1 PASSED: track_confidence exists, nan_count=%d",
        tc_nan_count,
    )

    # Gate 2: No NaN in coordinate columns
    coord_nan_count = int(out_df[_COORD_COLS].isnull().sum().sum())
    if coord_nan_count > 0:
        raise RuntimeError(
            f"[Stage 9] CRITICAL Gate 2 FAILED: {coord_nan_count} NaN values in "
            f"coordinate columns {_COORD_COLS}."
        )
    _log.info(
        "[Stage 9] Gate 2 PASSED: nan_count=%d in coordinate columns", coord_nan_count
    )

    # Gate 3: No negative coordinates (clamp with [WARNING])
    neg_mask = (out_df[_COORD_COLS] < 0).any(axis=1)
    neg_count = int(neg_mask.sum())
    if neg_count > 0:
        # [WARNING] Clamp to 0 — matches stage_7 behaviour; does NOT raise
        _log.warning(
            "[WARNING] Gate 3: %d rows have negative coordinates after smoothing. "
            "Clamping to 0.0.",
            neg_count,
        )
        for col in _COORD_COLS:
            out_df[col] = out_df[col].clip(lower=0.0).astype("float32")
    _log.info(
        "[Stage 9] Gate 3 PASSED: negative_coord_rows=%d (clamped if > 0)",
        neg_count,
    )

    # Gate 4: All boxes within 1080p bounds — log WARNING only (not a hard error)
    oob_x = (
        (out_df["x1"] < 0) | (out_df["x1"] > _FRAME_WIDTH) |
        (out_df["x2"] < 0) | (out_df["x2"] > _FRAME_WIDTH)
    )
    oob_y = (
        (out_df["y1"] < 0) | (out_df["y1"] > _FRAME_HEIGHT) |
        (out_df["y2"] < 0) | (out_df["y2"] > _FRAME_HEIGHT)
    )
    oob_count = int((oob_x | oob_y).sum())
    if oob_count > 0:
        _log.warning(
            "[WARNING] Gate 4: %d rows have coordinates outside 1080p bounds "
            "(x in [0, %d], y in [0, %d]). Wide-angle lenses may produce valid "
            "out-of-frame coordinates — no action taken.",
            oob_count, _FRAME_WIDTH, _FRAME_HEIGHT,
        )
    else:
        _log.info(
            "[Stage 9] Gate 4 PASSED: all boxes within %dx%d bounds",
            _FRAME_WIDTH, _FRAME_HEIGHT,
        )

    # Gate 5: Row count == stage_8 row count (emit must not add or drop rows)
    n_output_rows = len(out_df)
    if n_output_rows != n_input_rows:
        raise RuntimeError(
            f"[Stage 9] CRITICAL Gate 5 FAILED: output has {n_output_rows} rows "
            f"but stage_8 input had {n_input_rows} rows. "
            "Emit must preserve row count exactly (strict equality)."
        )
    _log.info(
        "[Stage 9] Gate 5 PASSED: output_rows=%d == input_rows=%d",
        n_output_rows, n_input_rows,
    )

    # --- §8 LOUD-FAIL: a matched (original) box that lost its detection index ---
    # box_source=="original" rows are matched-detection rows (the tracker only emits
    # time_since_update==0 tracks). Such a row ending with src_det_idx==-1 means the
    # original det_idx was dropped somewhere in the pipeline — an anomaly worth flagging.
    orphan_idx_mask = (out_df["box_source"] == "original") & (out_df["src_det_idx"] == -1)
    n_orphan_idx = int(orphan_idx_mask.sum())
    if n_orphan_idx > 0:
        sample = out_df.loc[orphan_idx_mask, ["frame_id", "track_id"]].head(20)
        sample_pairs = list(zip(sample["frame_id"].tolist(), sample["track_id"].tolist()))
        _log.warning(
            "[WARNING] §8: %d box_source=='original' rows have src_det_idx==-1 "
            "(matched box that lost its detection index). Sample (frame_id, track_id): %s",
            n_orphan_idx, sample_pairs,
        )
    else:
        _log.info(
            "[Stage 9] §8 check PASSED: all box_source=='original' rows carry a real src_det_idx"
        )

    # --- Schema validation via utils.py ---
    validate_schema(out_df, "stage_9")

    # --- Summary log ---
    _log.info(
        "[Stage 9] Complete: rows=%d  tracks=%d  synthetic_rows=%d (%.1f%%)  "
        "mean_track_conf=%.4f  min=%.4f  max=%.4f  elapsed=%.2fs",
        n_output_rows,
        out_df["track_id"].nunique(),
        stats["n_synthetic_rows"],
        100.0 * stats["synthetic_ratio"],
        stats["mean_track_confidence"],
        stats["min_track_confidence"],
        stats["max_track_confidence"],
        elapsed,
    )

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 9] Written: %s  (%d rows, %d tracks, %.2f MB)",
        out_path, n_output_rows, out_df["track_id"].nunique(),
        out_path.stat().st_size / 1e6,
    )

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage 9: Final emit — compute track_confidence per track. "
            "Reads stage_8_tracks_smoothed.parquet, "
            "writes stage_9_final.parquet."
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

    args = parser.parse_args()

    out = run(
        exp_id      = args.exp_id,
        force_rerun = args.force or None,
    )
    print(f"Stage 9 complete -> {out}")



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

    print("\n=== stage_9_emit.py Smoke Test ===\n")
    print("Input: data/experiments/exp_test/pipeline/stage_8_tracks_smoothed.parquet")
    print()

    # Stage_8 Parquet path
    stage8_path = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / "stage_8_tracks_smoothed.parquet"
    )

    if not stage8_path.exists():
        print(f"[FAIL] Stage_8 Parquet not found: {stage8_path}")
        print("Run stage_8_smooth.py --exp-id exp_test first.")
        sys.exit(1)

    # Load stage_8 for reference counts and metadata
    df_stage8 = pd.read_parquet(stage8_path)
    stage8_row_count = len(df_stage8)
    print(f"Stage_8 input: {stage8_row_count} rows | {df_stage8['track_id'].nunique()} tracks\n")

    # Sort stage_8 by (track_id, frame_id) for metadata comparison
    df_stage8_sorted = df_stage8.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)
    stage8_is_synthetic = df_stage8_sorted["is_synthetic"].values.copy()
    stage8_box_source   = df_stage8_sorted["box_source"].values.copy()

    # Force re-run for the smoke test (delete checkpoint so results are always fresh)
    expected_out = (
        _REPO_ROOT / "data" / "experiments" / "exp_test" / "pipeline"
        / STAGE_OUTPUT_FILENAME
    )
    if expected_out.exists():
        expected_out.unlink()
        print(f"[INFO] Removed existing checkpoint: {expected_out}\n")

    # Also capture stats via run_emit directly (before run() writes the checkpoint)
    try:
        _, stats_out = run_emit(df=df_stage8)
    except Exception as exc:
        print(f"\n[FAIL] run_emit() raised an exception: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # Run the full stage (writes Parquet, runs gates)
    try:
        out_path = run(
            exp_id      = "exp_test",
            force_rerun = True,
        )
    except Exception as exc:
        print(f"\n[FAIL] run() raised an exception: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # Check 1: Output Parquet exists
    check(
        out_path.exists(),
        f"Output Parquet exists at {out_path}"
    )

    df_out = pd.read_parquet(out_path)
    df_out_sorted = df_out.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    # Check 2: Row count == 5811 (strict equality)
    check(
        len(df_out) == stage8_row_count,
        f"Row count == {stage8_row_count} (got {len(df_out)})"
    )

    # Check 3: No NaN in any column
    nan_count = int(df_out.isnull().sum().sum())
    check(
        nan_count == 0,
        f"No NaN in any column including track_confidence (NaN count={nan_count})"
    )

    # Check 4: track_confidence column exists; all values in [0.0, 1.0]
    has_tc = "track_confidence" in df_out_sorted.columns
    check(has_tc, "track_confidence column exists in output")
    if has_tc:
        tc_vals = df_out_sorted["track_confidence"].values
        tc_in_range = bool((tc_vals >= 0.0).all() and (tc_vals <= 1.0).all())
        check(
            tc_in_range,
            f"All track_confidence values in [0.0, 1.0] "
            f"(min={tc_vals.min():.4f}, max={tc_vals.max():.4f})"
        )
    else:
        check(False, "track_confidence values in [0.0, 1.0] — SKIPPED (column missing)")

    # Check 5: is_synthetic and box_source values unchanged from stage_8
    out_is_synthetic = df_out_sorted["is_synthetic"].values
    is_syn_unchanged = (out_is_synthetic == stage8_is_synthetic).all()
    check(
        is_syn_unchanged,
        f"is_synthetic values unchanged (True count: "
        f"stage8={stage8_is_synthetic.sum()}, out={out_is_synthetic.sum()})"
    )

    out_box_source = df_out_sorted["box_source"].values
    box_src_unchanged = (out_box_source == stage8_box_source).all()
    check(
        box_src_unchanged,
        f"box_source values unchanged (unique: {set(out_box_source)})"
    )

    # Check 6: track_confidence is constant within each track
    if has_tc:
        tc_constant = all(
            grp["track_confidence"].nunique() == 1
            for _, grp in df_out.groupby("track_id")
        )
        check(
            tc_constant,
            "track_confidence is constant within each track (one value per track)"
        )

    # Check 7: Tracks with ONLY original rows have track_confidence > 0
    original_only_tracks = (
        df_out.groupby("track_id")["is_synthetic"]
        .apply(lambda s: not s.any())
    )
    original_only_ids = original_only_tracks[original_only_tracks].index.tolist()
    if original_only_ids:
        # Check at least one such track exists and its confidence > 0
        sample_tc = df_out.loc[
            df_out["track_id"] == original_only_ids[0], "track_confidence"
        ].iloc[0]
        check(
            float(sample_tc) > 0.0,
            f"Tracks with only original rows have track_confidence > 0 "
            f"(sample track_id={original_only_ids[0]}, conf={sample_tc:.4f})"
        )
    else:
        check(True, "No all-original tracks to check (all tracks have some synthetic rows)")

    # Check 8: No negative coordinates
    neg_count = int((df_out_sorted[_COORD_COLS] < 0).any(axis=1).sum())
    check(
        neg_count == 0,
        f"No negative coordinates (neg_count={neg_count})"
    )

    # Check 9: stats_dict has all required keys
    required_keys = [
        "n_tracks", "n_rows", "n_synthetic_rows", "synthetic_ratio",
        "mean_track_confidence", "min_track_confidence", "max_track_confidence",
    ]
    for key in required_keys:
        check(
            key in stats_out,
            f"stats_dict has '{key}' key (value={stats_out.get(key)})"
        )

    # Check 10: Schema validates
    try:
        from src.exp_det_track.utils import validate_schema as _validate
        _validate(df_out, "stage_9")
        schema_ok = True
    except Exception as exc:
        schema_ok = False
        print(f"    Schema error: {exc}")
    check(schema_ok, "Schema validates as stage_9 (all required columns present)")

    # Check 11: track_confidence is float32 dtype
    if has_tc:
        tc_dtype = str(df_out["track_confidence"].dtype)
        check(
            tc_dtype == "float32",
            f"track_confidence dtype is float32 (got {tc_dtype})"
        )

    # Check 12: n_tracks == 52
    n_tracks_out = df_out["track_id"].nunique()
    check(
        n_tracks_out == 52,
        f"n_tracks == 52 (got {n_tracks_out})"
    )

    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'=' * 55}")
    print(f"Smoke test complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED -- stage_9_emit.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

# src/exp_det_track/postprocess/backfill_interp.py
"""
Backfill sub-method 7a: Linear Interpolation.

Fills gaps in a single track's frame sequence by linearly interpolating
bounding box coordinates (x1, y1, x2, y2) between the two boundary boxes
surrounding each gap.

Algorithm:
  1. Accept a single-track DataFrame (all rows for one track_id), sorted by frame_id.
  2. Identify gaps: consecutive frame_id ranges where the track has NO box,
     and the gap length <= max_gap_frames (BACKFILL_MAX_GAP_FRAMES).
  3. For each gap [last_known_frame .. next_known_frame], linearly interpolate
     x1, y1, x2, y2 between the two boundary boxes (one new row per missing frame).
  4. Mark each interpolated row: is_synthetic=True, box_source="interp".
  5. Mark each original row: is_synthetic=False, box_source unchanged from input.
  6. conf for interpolated rows = mean(conf_last_known, conf_next_known).
  7. Return completed DataFrame (originals + synthetic rows) sorted by frame_id.

  Gaps > max_gap_frames are intentionally left unfilled (reserved for
  re-detection or Kalman backfill which can handle longer absences).

Public API:
  interpolate_track(
      track_df      : pd.DataFrame,   # single track, sorted by frame_id
      max_gap_frames: int,             # BACKFILL_MAX_GAP_FRAMES
  ) -> pd.DataFrame                   # original rows + synthetic rows, sorted

  run_interpolation(
      df            : pd.DataFrame,   # full multi-track stage_6 output
      max_gap_frames: int,
  ) -> Tuple[pd.DataFrame, Dict]      # (backfilled_df, stats_dict)
      # stats_dict keys: n_tracks, n_gaps_found, n_gaps_filled, n_synthetic_rows

Output schema (stage_7 — adds is_synthetic and box_source):
  frame_id    int64
  track_id    int64
  x1          float32
  y1          float32
  x2          float32
  y2          float32
  conf        float32
  box_source  str    -- "original" (kept) | "interp" (new)
  is_synthetic bool  -- False (original) | True (interpolated)

Camera panning note:
  Linear interpolation assumes smooth motion between the two boundary frames.
  For a gap of 60 frames (~2.4 s at 25 fps) during a hard camera pan, the
  interpolated positions will be incorrect. However, this is acceptable as a
  fallback: Kalman and re-detection backfill methods handle longer/harder gaps.
  The max_gap_frames ceiling (default 60) limits the worst-case interpolation
  distance, keeping errors bounded.

Constraints:
  - Pure library module — no CLI, no Parquet I/O.
  - Does NOT import detect.py or track.py.
  - Does NOT modify the orchestrator (stage_7_backfill.py — Session 10).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-track interpolation
# ---------------------------------------------------------------------------

def interpolate_track(
    track_df: pd.DataFrame,
    max_gap_frames: int,
) -> pd.DataFrame:
    """Fill gaps in a single track by linear interpolation.

    Accepts all rows for ONE track_id, sorted by frame_id.
    Identifies missing frame_id ranges where no box exists, and fills each
    gap whose length <= max_gap_frames with linearly interpolated rows.

    Gap length is defined as (next_known_frame - last_known_frame - 1),
    i.e. the count of strictly missing frames between two known frames.

    Args:
        track_df      : DataFrame containing rows for exactly one track_id.
                        Must have columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.  Need not be pre-sorted (sorted here).
        max_gap_frames: Maximum gap length (in frames) to fill. Gaps strictly
                        larger than this are left unfilled (returned as-is).

    Returns:
        DataFrame with original rows (is_synthetic=False) plus interpolated rows
        (is_synthetic=True, box_source="interp"), sorted ascending by frame_id.
        Coordinate columns (x1, y1, x2, y2, conf) are cast to float32.

    Raises:
        ValueError: If track_df contains more than one unique track_id.
    """
    # --- Validate single-track contract ---
    unique_tids = track_df["track_id"].unique()
    if len(unique_tids) > 1:
        raise ValueError(
            f"[BackfillInterp] interpolate_track() received {len(unique_tids)} "
            f"unique track_ids ({unique_tids[:5]}); expected exactly 1. "
            "Call run_interpolation() for multi-track DataFrames."
        )

    # Sort by frame_id to ensure correct gap detection
    df_sorted = track_df.sort_values("frame_id").reset_index(drop=True)

    # Annotate original rows with metadata columns
    # is_synthetic=False for all originals; box_source preserved from input
    df_sorted = df_sorted.copy()
    df_sorted["is_synthetic"] = False
    # box_source is already present from stage_6 output (value: "original")
    # We do NOT overwrite it — the constraint says "box_source=<unchanged from input>"

    # If only one row, no gaps possible
    if len(df_sorted) < 2:
        return df_sorted

    # --- Identify gaps ---
    # A gap exists between consecutive known frames where the difference > 1
    frame_ids: List[int] = df_sorted["frame_id"].tolist()
    synthetic_rows: List[Dict] = []

    # Retrieve the scalar track_id once (used for every interpolated row)
    track_id_val = int(df_sorted["track_id"].iloc[0])

    for idx in range(len(frame_ids) - 1):
        f_last = frame_ids[idx]       # last known frame before gap
        f_next = frame_ids[idx + 1]  # next known frame after gap

        # Gap length = number of strictly missing frames between f_last and f_next
        gap_len = f_next - f_last - 1

        # Skip if no gap (consecutive frames) or gap exceeds the fill ceiling
        if gap_len <= 0:
            continue
        if gap_len > max_gap_frames:
            # Gap is too large — intentionally left unfilled; other methods handle it
            log.debug(
                "[BackfillInterp] track=%d: gap [%d..%d] length=%d > max=%d — skipped",
                track_id_val, f_last, f_next, gap_len, max_gap_frames,
            )
            continue

        # --- Extract boundary boxes ---
        row_last = df_sorted.iloc[idx]
        row_next = df_sorted.iloc[idx + 1]

        # Boundary coordinates (float for interpolation)
        x1_last, y1_last = float(row_last["x1"]), float(row_last["y1"])
        x2_last, y2_last = float(row_last["x2"]), float(row_last["y2"])
        conf_last        = float(row_last["conf"])

        x1_next, y1_next = float(row_next["x1"]), float(row_next["y1"])
        x2_next, y2_next = float(row_next["x2"]), float(row_next["y2"])
        conf_next        = float(row_next["conf"])

        # Confidence for synthetic rows = mean of the two boundary confs
        conf_interp = (conf_last + conf_next) / 2.0

        # --- Generate one synthetic row per missing frame ---
        # t in (0, 1): fraction of progress through the gap
        # t=0 corresponds to f_last+1, t=1 to f_next-1 (exclusive on both ends)
        for step in range(1, gap_len + 1):
            # Linear interpolation parameter: step / (gap_len + 1)
            # At step=1, t = 1/(gap+1) (just past f_last)
            # At step=gap_len, t = gap/(gap+1) (just before f_next)
            t = step / (gap_len + 1)

            interp_frame = f_last + step  # frame_id for this synthetic row

            # Linearly interpolated coordinates
            x1_i = x1_last + t * (x1_next - x1_last)
            y1_i = y1_last + t * (y1_next - y1_last)
            x2_i = x2_last + t * (x2_next - x2_last)
            y2_i = y2_last + t * (y2_next - y2_last)

            synthetic_rows.append({
                "frame_id"    : interp_frame,
                "track_id"    : track_id_val,
                "x1"          : np.float32(x1_i),
                "y1"          : np.float32(y1_i),
                "x2"          : np.float32(x2_i),
                "y2"          : np.float32(y2_i),
                "conf"        : np.float32(conf_interp),
                "box_source"  : "interp",     # new value for synthetic rows
                "is_synthetic": True,
            })

        log.debug(
            "[BackfillInterp] track=%d: gap [%d..%d] length=%d filled with %d rows",
            track_id_val, f_last, f_next, gap_len, gap_len,
        )

    # --- Combine originals + synthetics ---
    if not synthetic_rows:
        # No gaps were filled — return annotated originals only
        return df_sorted.sort_values("frame_id").reset_index(drop=True)

    df_synth = pd.DataFrame(synthetic_rows)

    # Ensure consistent dtypes in synthetic rows before concat
    df_synth["frame_id"] = df_synth["frame_id"].astype("int64")
    df_synth["track_id"] = df_synth["track_id"].astype("int64")
    for col in ("x1", "y1", "x2", "y2", "conf"):
        df_synth[col] = df_synth[col].astype("float32")

    # Also cast originals' coordinate columns to float32 for type uniformity
    df_out_orig = df_sorted.copy()
    for col in ("x1", "y1", "x2", "y2", "conf"):
        df_out_orig[col] = df_out_orig[col].astype("float32")

    # Concatenate and sort by frame_id
    df_combined = pd.concat([df_out_orig, df_synth], ignore_index=True)
    df_combined = df_combined.sort_values("frame_id").reset_index(drop=True)

    return df_combined


# ---------------------------------------------------------------------------
# Multi-track entry point
# ---------------------------------------------------------------------------

def run_interpolation(
    df: pd.DataFrame,
    max_gap_frames: int,
) -> Tuple[pd.DataFrame, Dict]:
    """Run linear interpolation backfill across all tracks in a stage_6 DataFrame.

    Groups the input DataFrame by track_id, applies interpolate_track() to each
    group, then concatenates results.  Original rows are annotated with
    is_synthetic=False; new rows with is_synthetic=True and box_source="interp".

    Args:
        df            : Full multi-track DataFrame from stage_6 output.
                        Required columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.
        max_gap_frames: Maximum gap length (in frames) to fill (BACKFILL_MAX_GAP_FRAMES).

    Returns:
        (backfilled_df, stats_dict) where:
          backfilled_df — same schema as df plus is_synthetic column,
                          sorted by (track_id, frame_id).
          stats_dict    — diagnostic counters:
            {
              "n_tracks"       : int  -- unique track_ids processed,
              "n_gaps_found"   : int  -- total gaps detected (any length),
              "n_gaps_filled"  : int  -- gaps that were within max_gap_frames,
              "n_synthetic_rows": int -- total synthetic rows inserted,
            }

    Raises:
        ValueError: If required columns are missing from df.
        RuntimeError: If output row count is less than input (rows were lost).
    """
    # --- Validate required input columns ---
    required_cols = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"[BackfillInterp] run_interpolation(): missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    n_input_rows = len(df)
    n_tracks     = df["track_id"].nunique()

    log.info(
        "[BackfillInterp] Input: %d rows | %d tracks | max_gap_frames=%d",
        n_input_rows, n_tracks, max_gap_frames,
    )

    # --- Counters accumulate across all tracks ---
    total_gaps_found  = 0
    total_gaps_filled = 0
    total_synth_rows  = 0

    track_results: List[pd.DataFrame] = []

    for track_id, grp in df.groupby("track_id", sort=True):
        # Sort within group (groupby sort=True sorts by group key, not values)
        grp_sorted = grp.sort_values("frame_id").reset_index(drop=True)

        # Count gaps in this track (before interpolation)
        frame_ids_arr = grp_sorted["frame_id"].values
        gaps_in_track = 0
        filled_in_track = 0

        for i in range(len(frame_ids_arr) - 1):
            gap_len = int(frame_ids_arr[i + 1]) - int(frame_ids_arr[i]) - 1
            if gap_len > 0:
                gaps_in_track += 1
                if gap_len <= max_gap_frames:
                    filled_in_track += 1

        total_gaps_found  += gaps_in_track
        total_gaps_filled += filled_in_track

        # Apply single-track interpolation
        filled_grp = interpolate_track(grp_sorted, max_gap_frames)

        # Count synthetic rows added for this track
        n_synth = int(filled_grp["is_synthetic"].sum())
        total_synth_rows += n_synth

        if n_synth > 0:
            log.info(
                "[BackfillInterp] track=%s: gaps_found=%d filled=%d synth_rows=%d",
                track_id, gaps_in_track, filled_in_track, n_synth,
            )

        track_results.append(filled_grp)

    # --- Concatenate all tracks ---
    if not track_results:
        raise RuntimeError(
            "[BackfillInterp] run_interpolation(): no track groups produced output. "
            "Input DataFrame may be empty."
        )

    backfilled_df = pd.concat(track_results, ignore_index=True)

    # Sort for deterministic Parquet layout
    backfilled_df = backfilled_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    # --- Sanity check: no rows dropped ---
    n_output_rows = len(backfilled_df)
    if n_output_rows < n_input_rows:
        raise RuntimeError(
            f"[BackfillInterp] CRITICAL: output has {n_output_rows} rows but "
            f"input had {n_input_rows}. Rows were lost during interpolation — bug!"
        )

    stats: Dict = {
        "n_tracks"        : n_tracks,
        "n_gaps_found"    : total_gaps_found,
        "n_gaps_filled"   : total_gaps_filled,
        "n_synthetic_rows": total_synth_rows,
    }

    log.info(
        "[BackfillInterp] Done: %d tracks | gaps_found=%d | gaps_filled=%d | "
        "synth_rows=%d | output_rows=%d (was %d)",
        n_tracks, total_gaps_found, total_gaps_filled,
        total_synth_rows, n_output_rows, n_input_rows,
    )

    return backfilled_df, stats


# ---------------------------------------------------------------------------
# Verification gate (standalone — run as: python -m src.exp_det_track.postprocess.backfill_interp)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained verification test for backfill_interp.py.

    Creates two synthetic tracks with known gaps, runs run_interpolation(),
    and asserts all correctness properties required by the Stage 7a spec.
    Prints a PASS/FAIL summary with individual assertion results.
    """
    import sys

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    PASS_SYMBOL = "PASS"
    FAIL_SYMBOL = "FAIL"
    results = []

    def check(condition: bool, description: str) -> bool:
        """Assert a condition and record result."""
        symbol = PASS_SYMBOL if condition else FAIL_SYMBOL
        print(f"  [{symbol}] {description}")
        results.append((condition, description))
        return condition

    print("\n=== backfill_interp.py Verification Gate ===\n")

    # -----------------------------------------------------------------------
    # Build synthetic test DataFrame
    # -----------------------------------------------------------------------
    # Track 1: frames 0,1,2,  gap of 3 (frames 3,4,5 missing),  frames 6,7,8
    #          gap of 3 <= BACKFILL_MAX_GAP_FRAMES (60) → should be filled
    # Track 1 also has a large gap: frames 9 .. 70 (gap = 60 frames, exactly at limit)
    #   → gap_len = 70 - 9 - 1 = 60 → exactly at max_gap_frames → should be filled
    # Track 2: frames 10,11,  gap of 100 (frames 12..111 missing), frame 112
    #          gap of 100 > BACKFILL_MAX_GAP_FRAMES (60) → should NOT be filled

    BACKFILL_MAX_GAP_FRAMES = 60  # mirrors config.py default

    def make_row(frame_id: int, track_id: int, x1: float, y1: float,
                 x2: float, y2: float, conf: float = 0.9) -> Dict:
        return {
            "frame_id" : frame_id,
            "track_id" : track_id,
            "x1"       : np.float32(x1),
            "y1"       : np.float32(y1),
            "x2"       : np.float32(x2),
            "y2"       : np.float32(y2),
            "conf"     : np.float32(conf),
            "box_source": "original",
        }

    rows = []

    # Track 1: frames 0-2 (3 frames), gap of 3, frames 6-9, gap of 60, frame 70
    for f in [0, 1, 2]:
        rows.append(make_row(f, 1, x1=10.0, y1=10.0, x2=50.0, y2=80.0))
    # Gap: frames 3, 4, 5 missing (gap_len = 3)
    for f in [6, 7, 8, 9]:
        rows.append(make_row(f, 1, x1=60.0, y1=10.0, x2=100.0, y2=80.0))
    # Gap: frames 10..69 missing (gap_len = 60) — exactly at max → should fill
    rows.append(make_row(70, 1, x1=200.0, y1=10.0, x2=240.0, y2=80.0))

    # Track 2: frames 10-11, gap of 100 (> 60) → should NOT fill
    rows.append(make_row(10, 2, x1=500.0, y1=200.0, x2=540.0, y2=280.0))
    rows.append(make_row(11, 2, x1=501.0, y1=200.0, x2=541.0, y2=280.0))
    # Gap: frames 12..111 (gap_len = 100 > 60) → left unfilled
    rows.append(make_row(112, 2, x1=600.0, y1=200.0, x2=640.0, y2=280.0))

    df_input = pd.DataFrame(rows)
    n_original = len(df_input)

    print(f"Input DataFrame: {n_original} rows (track 1: 8 rows, track 2: 3 rows)")
    print(f"  Track 1 gaps: [3-5] len=3 (<=60, fill), [10-69] len=60 (==60, fill)")
    print(f"  Track 2 gaps: [12-111] len=100 (>60, skip)\n")

    # -----------------------------------------------------------------------
    # Run interpolation
    # -----------------------------------------------------------------------
    try:
        df_out, stats = run_interpolation(df_input, BACKFILL_MAX_GAP_FRAMES)
        print(f"run_interpolation() returned {len(df_out)} rows\n")
        print(f"Stats: {stats}\n")
    except Exception as exc:
        print(f"\n[FAIL] run_interpolation() raised an exception: {exc}")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Assertions
    # -----------------------------------------------------------------------

    # 1. Column existence
    check("is_synthetic" in df_out.columns,
          "is_synthetic column exists in output")
    check("box_source" in df_out.columns,
          "box_source column exists in output")

    # 2. Synthetic rows have correct flags
    synth_rows = df_out[df_out["is_synthetic"] == True]
    orig_rows  = df_out[df_out["is_synthetic"] == False]

    check(len(synth_rows) > 0,
          "At least one interpolated row was created")
    check((synth_rows["box_source"] == "interp").all(),
          "All synthetic rows have box_source='interp'")

    # 3. Original rows retain is_synthetic=False
    check((orig_rows["is_synthetic"] == False).all(),
          "All original rows have is_synthetic=False")
    check(len(orig_rows) == n_original,
          f"Original row count preserved ({n_original} expected, got {len(orig_rows)})")

    # 4. No NaN in interpolated coordinates
    coord_cols = ["x1", "y1", "x2", "y2", "conf"]
    nan_in_synth = synth_rows[coord_cols].isna().any().any()
    check(not nan_in_synth,
          "No NaN values in interpolated coordinate columns")

    nan_in_all = df_out[coord_cols].isna().any().any()
    check(not nan_in_all,
          "No NaN values in any coordinate column (full output)")

    # 5. No small gaps remain in track 1 after interpolation
    t1_out = df_out[df_out["track_id"] == 1].sort_values("frame_id")
    t1_frames = t1_out["frame_id"].values
    t1_gaps_remaining = [
        (t1_frames[i + 1] - t1_frames[i] - 1)
        for i in range(len(t1_frames) - 1)
        if (t1_frames[i + 1] - t1_frames[i] - 1) > 0
    ]
    small_gaps_remain = [g for g in t1_gaps_remaining if g <= BACKFILL_MAX_GAP_FRAMES]
    check(len(small_gaps_remain) == 0,
          f"No gaps <= {BACKFILL_MAX_GAP_FRAMES} remain in track 1 "
          f"(found: {small_gaps_remain})")

    # 6. Large gap in track 2 is NOT filled
    t2_out = df_out[df_out["track_id"] == 2].sort_values("frame_id")
    t2_frames = t2_out["frame_id"].values
    t2_gaps = [
        (t2_frames[i + 1] - t2_frames[i] - 1)
        for i in range(len(t2_frames) - 1)
        if (t2_frames[i + 1] - t2_frames[i] - 1) > 0
    ]
    check(any(g > BACKFILL_MAX_GAP_FRAMES for g in t2_gaps),
          f"Track 2's large gap (100 > {BACKFILL_MAX_GAP_FRAMES}) remains unfilled "
          f"(gaps in t2: {t2_gaps})")
    check(len(t2_out) == 3,
          f"Track 2 row count = 3 (no synthetic rows added; got {len(t2_out)})")

    # 7. Total row count = original + synthetic (no rows dropped)
    expected_synth_count = (
        3    # track 1 gap [3-5]: 3 frames
        + 60  # track 1 gap [10-69]: 60 frames
    )
    expected_total = n_original + expected_synth_count
    check(len(df_out) == expected_total,
          f"Total rows = original ({n_original}) + synthetic ({expected_synth_count}) "
          f"= {expected_total} (got {len(df_out)})")
    check(len(synth_rows) == expected_synth_count,
          f"Synthetic row count = {expected_synth_count} (got {len(synth_rows)})")

    # 8. Verify exact interpolated value at midpoint of gap [3-5] in track 1
    # Gap: f_last=2 (x1=10), f_next=6 (x1=60); midpoint is frame 4
    # t = 2 / (3+1) = 0.5  → x1 = 10 + 0.5*(60-10) = 35.0
    row_f4 = df_out[(df_out["track_id"] == 1) & (df_out["frame_id"] == 4)]
    if len(row_f4) == 1:
        x1_f4 = float(row_f4["x1"].iloc[0])
        check(abs(x1_f4 - 35.0) < 0.1,
              f"Interpolated x1 at frame 4 = {x1_f4:.2f} (expected ~35.0)")
    else:
        check(False, f"Exactly 1 row expected at (track=1, frame=4); got {len(row_f4)}")

    # 9. Stats dictionary keys
    check("n_tracks" in stats and stats["n_tracks"] == 2,
          f"stats['n_tracks'] = {stats.get('n_tracks')} (expected 2)")
    check("n_gaps_found" in stats and stats["n_gaps_found"] >= 2,
          f"stats['n_gaps_found'] = {stats.get('n_gaps_found')} (expected >=2)")
    check("n_gaps_filled" in stats and stats["n_gaps_filled"] == 2,
          f"stats['n_gaps_filled'] = {stats.get('n_gaps_filled')} (expected 2)")
    check("n_synthetic_rows" in stats and stats["n_synthetic_rows"] == expected_synth_count,
          f"stats['n_synthetic_rows'] = {stats.get('n_synthetic_rows')} "
          f"(expected {expected_synth_count})")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'='*50}")
    print(f"Verification complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED — backfill_interp.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

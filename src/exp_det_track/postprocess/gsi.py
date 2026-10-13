# src/exp_det_track/postprocess/gsi.py
"""
Postprocess sub-module: Gaussian-Smoothed Interpolation (GSI).

Adapted from StrongSORT (https://github.com/dyhBUPT/StrongSORT) — MIT License.

Algorithm (applied PER TRACK):
  1. Densify: create a dense frame grid from min_frame to max_frame (every
     consecutive integer frame), inserting NaN for coordinates at missing frames.
  2. Linear interpolate: fill ALL NaN cells with pandas interpolate(method="linear",
     limit_direction="both") so that every frame in [min, max] has a valid box.
  3. Gaussian smooth: for each coordinate column (x1, y1, x2, y2), apply a 1-D
     Gaussian kernel with half-width tau (kernel length = 2*tau+1).
     Boundary handling: divide convolve(signal, kernel) by convolve(ones, kernel)
     to avoid edge attenuation ("valid divisor" trick — identical to StrongSORT).
  4. Trim: keep ONLY the rows whose frame_id was in the ORIGINAL input.
  5. Preserve metadata: is_synthetic and box_source are copied verbatim from the
     original input rows — GSI does NOT alter metadata.
  6. Preserve conf: GSI does NOT smooth confidence values; conf is copied verbatim.
  7. Cast x1, y1, x2, y2 to float32 before returning.

Key design note — "densify then smooth then trim":
  Smoothing directly over sparse (non-consecutive) frames would convolve unrelated
  positions and produce meaningless results.  The dense intermediate grid ensures
  the Gaussian sees a properly sampled signal; trimming afterwards restores the
  original row set.  This matches the canonical StrongSORT GSI approach.

Public API:
  smooth_track_gsi(track_df, tau) -> pd.DataFrame
  run_gsi(df, tau) -> Tuple[pd.DataFrame, Dict]

Constraints:
  - Pure library module — NO CLI, NO Parquet I/O.
  - Does NOT import detect.py, track.py, or any stage file.
  - Input schema expected: frame_id, track_id, x1, y1, x2, y2, conf,
    box_source (str), is_synthetic (bool).
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import convolve1d as _scipy_convolve1d

log = logging.getLogger(__name__)

# Coordinate columns that GSI smooths (conf and metadata preserved verbatim)
_COORD_COLS = ["x1", "y1", "x2", "y2"]


# ---------------------------------------------------------------------------
# Internal helper: build Gaussian kernel
# ---------------------------------------------------------------------------

def _gaussian_kernel(tau: int) -> np.ndarray:
    """Build a normalised 1-D Gaussian kernel of half-width tau.

    Kernel length = 2*tau + 1.  Each element k[i] = exp(-0.5 * (i/tau)^2)
    where i is the signed offset from the centre.  The kernel is then
    normalised to sum to 1.0.

    Args:
        tau: Half-width in frames (GSI_TAU).  Must be >= 1.

    Returns:
        1-D numpy array of float64, length 2*tau+1, sum=1.0.
    """
    if tau < 1:
        raise ValueError(f"[GSI] tau must be >= 1, got {tau}")
    offsets = np.arange(-tau, tau + 1, dtype=np.float64)  # shape (2*tau+1,)
    kernel = np.exp(-0.5 * (offsets / tau) ** 2)
    kernel /= kernel.sum()  # normalise to sum=1
    return kernel


# ---------------------------------------------------------------------------
# Per-track smoothing
# ---------------------------------------------------------------------------

def smooth_track_gsi(
    track_df: pd.DataFrame,
    tau: int,
) -> pd.DataFrame:
    """Apply GSI smoothing to a single track.

    Accepts all rows for ONE track_id, sorted or unsorted by frame_id.
    Returns the SAME rows (same frame_ids, same metadata) with smoothed
    coordinates.

    Algorithm:
      1. Sort by frame_id.
      2. Build dense frame grid [min_frame .. max_frame].
      3. Reindex to dense grid (missing frames get NaN coords).
      4. Linear interpolate all NaN coords, including edges (limit_direction="both").
      5. Apply Gaussian kernel to each coordinate column with boundary correction.
      6. Trim back to original frame_ids only.
      7. Fill in original metadata (conf, box_source, is_synthetic) verbatim.
      8. Cast x1, y1, x2, y2 to float32.

    Args:
        track_df: DataFrame with all rows for exactly one track_id.
                  Required columns: frame_id, track_id, x1, y1, x2, y2,
                  conf, box_source, is_synthetic.
        tau:      GSI_TAU — Gaussian kernel half-width in frames.
                  Kernel covers 2*tau+1 frames.  Must be >= 1.

    Returns:
        DataFrame with the same rows as input (same frame_ids, same row count),
        with x1/y1/x2/y2 replaced by smoothed values (float32).
        Sorted by frame_id.

    Raises:
        ValueError: If track_df contains more than one unique track_id.
        ValueError: If tau < 1.
    """
    # --- Validate single-track contract ---
    unique_tids = track_df["track_id"].unique()
    if len(unique_tids) > 1:
        raise ValueError(
            f"[GSI] smooth_track_gsi() received {len(unique_tids)} unique "
            f"track_ids ({unique_tids[:5]}); expected exactly 1. "
            "Call run_gsi() for multi-track DataFrames."
        )

    if tau < 1:
        raise ValueError(f"[GSI] tau must be >= 1, got {tau}")

    # Sort by frame_id (required for correct densification)
    df_sorted = track_df.sort_values("frame_id").reset_index(drop=True)

    # Single-row track: Gaussian over 1 point is a no-op; return as-is after cast
    if len(df_sorted) < 2:
        out = df_sorted.copy()
        for col in _COORD_COLS:
            out[col] = out[col].astype("float32")
        return out

    # --- Step 1: Densify — create dense frame grid ---
    min_frame = int(df_sorted["frame_id"].min())
    max_frame = int(df_sorted["frame_id"].max())
    dense_frames = np.arange(min_frame, max_frame + 1, dtype=np.int64)

    # Keep track of ORIGINAL frame_ids to trim after smoothing
    original_frame_set = set(df_sorted["frame_id"].tolist())

    # Build a coordinate-only DataFrame indexed by frame_id (one row per dense frame).
    # Missing frames will get NaN for all coord columns.
    coord_df = df_sorted.set_index("frame_id")[_COORD_COLS].astype("float64")
    # Reindex to dense grid — rows for missing frames become NaN
    coord_dense = coord_df.reindex(dense_frames)

    # --- Step 2: Linear interpolation to fill NaN rows ---
    # limit_direction="both" handles NaN at the edges (first/last frames missing)
    coord_dense = coord_dense.interpolate(method="linear", limit_direction="both")

    # --- Step 3: Apply Gaussian kernel per coordinate column ---
    # IMPORTANT: np.convolve(mode="same") returns max(M,N) elements, not len(signal),
    # when the kernel is longer than the signal (short tracks with tau=10 and <21 frames).
    # scipy.ndimage.convolve1d always returns the same length as the input signal,
    # which is the correct behaviour for all track lengths.
    kernel = _gaussian_kernel(tau)
    n_dense = len(dense_frames)
    ones = np.ones(n_dense, dtype=np.float64)
    # Denominator (edge correction): avoids attenuation at boundaries.
    # convolve1d applies the kernel with 'reflect' padding by default, but we want
    # zero padding for the denominator trick — use mode='constant' with cval=0.0.
    # This replicates StrongSORT's boundary correction.
    denom = _scipy_convolve1d(ones, kernel, mode="constant", cval=0.0)
    # Guard against zero denominator (can't happen with ones + non-negative kernel)
    denom = np.where(denom > 1e-10, denom, 1.0)

    smoothed_coords = {}
    for col in _COORD_COLS:
        signal = coord_dense[col].values.astype(np.float64)  # shape (n_dense,)
        # convolve1d output length == len(signal) guaranteed
        numerator = _scipy_convolve1d(signal, kernel, mode="constant", cval=0.0)
        smoothed = numerator / denom      # element-wise division, shape (n_dense,)
        smoothed_coords[col] = smoothed   # float64

    # --- Step 4: Trim — keep only original frame_ids ---
    # Build a mask over dense_frames for rows that belong to the original set
    trim_mask = np.array([f in original_frame_set for f in dense_frames], dtype=bool)
    kept_frames = dense_frames[trim_mask]

    # Assemble trimmed coordinate result
    smoothed_df = pd.DataFrame(
        {
            "frame_id": kept_frames,
            "x1": smoothed_coords["x1"][trim_mask].astype("float32"),
            "y1": smoothed_coords["y1"][trim_mask].astype("float32"),
            "x2": smoothed_coords["x2"][trim_mask].astype("float32"),
            "y2": smoothed_coords["y2"][trim_mask].astype("float32"),
        }
    )

    # --- Step 5: Re-attach original metadata (conf, box_source, is_synthetic, track_id) ---
    # Use original df_sorted indexed by frame_id for fast lookup
    meta_df = df_sorted.set_index("frame_id")[
        ["track_id", "conf", "box_source", "is_synthetic"]
    ]
    smoothed_df = smoothed_df.set_index("frame_id")
    smoothed_df = smoothed_df.join(meta_df, how="left")
    smoothed_df = smoothed_df.reset_index()

    # Restore canonical column order (consistent with stage_7 schema)
    smoothed_df = smoothed_df[
        ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "is_synthetic"]
    ]

    # Final float32 cast for coord columns (join may have widened to float64)
    for col in _COORD_COLS:
        smoothed_df[col] = smoothed_df[col].astype("float32")

    # Sort by frame_id for deterministic output
    smoothed_df = smoothed_df.sort_values("frame_id").reset_index(drop=True)

    return smoothed_df


# ---------------------------------------------------------------------------
# Multi-track entry point
# ---------------------------------------------------------------------------

def run_gsi(
    df: pd.DataFrame,
    tau: int,
) -> Tuple[pd.DataFrame, Dict]:
    """Apply GSI smoothing to all tracks in a multi-track DataFrame.

    Groups the input by track_id, applies smooth_track_gsi() to each group,
    then concatenates results.  Metadata columns (is_synthetic, box_source, conf)
    are preserved verbatim from the input.

    Args:
        df:  Full multi-track DataFrame (stage_7 output schema).
             Required columns: frame_id, track_id, x1, y1, x2, y2, conf,
             box_source, is_synthetic.
        tau: GSI_TAU — Gaussian kernel half-width in frames.  Must be >= 1.

    Returns:
        (smoothed_df, stats_dict) where:
          smoothed_df — same schema as df, same row count, with smoothed coords.
                        Sorted by (track_id, frame_id).
          stats_dict  — diagnostic counters:
            {
              "n_tracks"      : int  -- unique track_ids processed,
              "n_rows_smoothed": int  -- total rows in output (= input row count),
              "tau"           : int  -- GSI_TAU used,
            }

    Raises:
        ValueError: If required columns are missing or tau < 1.
        RuntimeError: If output row count != input row count.
    """
    # --- Validate required columns ---
    required_cols = {
        "frame_id", "track_id", "x1", "y1", "x2", "y2",
        "conf", "box_source", "is_synthetic",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"[GSI] run_gsi(): missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    if tau < 1:
        raise ValueError(f"[GSI] tau must be >= 1, got {tau}")

    n_input_rows = len(df)
    n_tracks = df["track_id"].nunique()

    log.info(
        "[GSI] Input: %d rows | %d tracks | tau=%d (kernel_len=%d)",
        n_input_rows, n_tracks, tau, 2 * tau + 1,
    )

    track_results = []

    for track_id, grp in df.groupby("track_id", sort=True):
        # Sort within group by frame_id before passing to smooth_track_gsi
        grp_sorted = grp.sort_values("frame_id").reset_index(drop=True)
        smoothed_grp = smooth_track_gsi(grp_sorted, tau)
        track_results.append(smoothed_grp)

        log.debug(
            "[GSI] track=%s: %d rows smoothed",
            track_id, len(smoothed_grp),
        )

    if not track_results:
        raise RuntimeError(
            "[GSI] run_gsi(): no track groups produced output. "
            "Input DataFrame may be empty."
        )

    # --- Concatenate all tracks ---
    smoothed_df = pd.concat(track_results, ignore_index=True)

    # Sort for deterministic Parquet layout
    smoothed_df = smoothed_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    # --- Sanity check: row count must be IDENTICAL to input ---
    n_output_rows = len(smoothed_df)
    if n_output_rows != n_input_rows:
        raise RuntimeError(
            f"[GSI] CRITICAL: output has {n_output_rows} rows but "
            f"input had {n_input_rows}. GSI must not add or drop rows — bug!"
        )

    stats: Dict = {
        "n_tracks"       : n_tracks,
        "n_rows_smoothed": n_output_rows,
        "tau"            : tau,
    }

    log.info(
        "[GSI] Done: %d tracks | %d rows smoothed | tau=%d",
        n_tracks, n_output_rows, tau,
    )

    return smoothed_df, stats


# ---------------------------------------------------------------------------
# Verification gate (run as: python -m src.exp_det_track.postprocess.gsi)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained verification test for gsi.py.

    Builds a synthetic single-track DataFrame with known coordinates, runs
    smooth_track_gsi() and run_gsi(), then asserts all properties required
    by the Stage 8 spec.  Prints a PASS/FAIL summary.

    Assertions checked:
      1. Output has same frame_ids as input (no frames added or dropped)
      2. is_synthetic values unchanged
      3. box_source values unchanged
      4. x1, y1, x2, y2 are float32
      5. No NaN in any coordinate column
      6. Smoothed coordinates differ from input (smoothing had an effect)
      7. stats_dict keys: n_tracks, n_rows_smoothed, tau
    """
    import sys
    import logging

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

    print("\n=== gsi.py Verification Gate ===\n")

    # -----------------------------------------------------------------------
    # Build a synthetic single track with known coordinates
    # -----------------------------------------------------------------------
    # Track 1: 30 frames (0..29), steady linear motion in x1.
    # GSI with tau=5 will smooth the signal — smoothed values should differ
    # from input because the Gaussian kernel has half-width 5.
    # We add a sharp bump in the middle to make smoothing detectable.
    # -----------------------------------------------------------------------
    TAU = 5
    N_FRAMES = 30
    TRACK_ID = 42

    # All frames 0..29 are present (dense, no gaps)
    frame_ids = list(range(N_FRAMES))

    # x1: linear ramp with a sharp spike at frame 15 (+100 px)
    x1_vals = [float(i * 5) for i in range(N_FRAMES)]
    x1_vals[15] += 100.0  # sharp spike — smoothing should reduce this

    rows = []
    for i, f in enumerate(frame_ids):
        rows.append({
            "frame_id"    : f,
            "track_id"    : TRACK_ID,
            "x1"          : np.float32(x1_vals[i]),
            "y1"          : np.float32(10.0 + i * 2),
            "x2"          : np.float32(x1_vals[i] + 40.0),
            "y2"          : np.float32(80.0),
            "conf"        : np.float32(0.85),
            "box_source"  : "original" if i % 3 != 0 else "kalman",   # mixed
            "is_synthetic": bool(i % 4 == 0),                          # some True
        })

    df_input = pd.DataFrame(rows)
    n_input = len(df_input)

    # Snapshot metadata BEFORE smoothing (for comparison)
    orig_is_synthetic = df_input["is_synthetic"].tolist()
    orig_box_source   = df_input["box_source"].tolist()
    orig_x1           = df_input["x1"].tolist()

    print(f"Input: {n_input} rows | track_id={TRACK_ID} | tau={TAU}")
    print(f"  is_synthetic True count: {sum(orig_is_synthetic)}")
    print(f"  box_source values: {set(orig_box_source)}")
    print(f"  x1 spike at frame 15: {orig_x1[15]:.1f}")
    print()

    # -----------------------------------------------------------------------
    # Run smooth_track_gsi()
    # -----------------------------------------------------------------------
    try:
        df_out_single = smooth_track_gsi(df_input, TAU)
        print(f"smooth_track_gsi() returned {len(df_out_single)} rows\n")
    except Exception as exc:
        print(f"\n[FAIL] smooth_track_gsi() raised: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Run run_gsi() on the same data (wraps smooth_track_gsi in multi-track API)
    # -----------------------------------------------------------------------
    try:
        df_out_multi, stats = run_gsi(df_input, TAU)
        print(f"run_gsi() returned {len(df_out_multi)} rows\n")
        print(f"stats: {stats}\n")
    except Exception as exc:
        print(f"\n[FAIL] run_gsi() raised: {exc}")
        import traceback; traceback.print_exc()
        sys.exit(1)

    # Use the multi-track output as the primary result for assertions
    df_out = df_out_multi.sort_values("frame_id").reset_index(drop=True)
    out_x1 = df_out["x1"].tolist()
    out_is_synthetic = df_out["is_synthetic"].tolist()
    out_box_source   = df_out["box_source"].tolist()

    # -----------------------------------------------------------------------
    # Assertion 1: Output has same frame_ids as input (no frames added/dropped)
    # -----------------------------------------------------------------------
    in_frames_sorted  = sorted(df_input["frame_id"].tolist())
    out_frames_sorted = sorted(df_out["frame_id"].tolist())
    check(
        in_frames_sorted == out_frames_sorted,
        f"Output has same frame_ids as input "
        f"(in={len(in_frames_sorted)}, out={len(out_frames_sorted)})"
    )
    check(
        len(df_out) == n_input,
        f"Row count preserved: input={n_input}, output={len(df_out)}"
    )

    # -----------------------------------------------------------------------
    # Assertion 2: is_synthetic values unchanged
    # -----------------------------------------------------------------------
    is_syn_unchanged = (out_is_synthetic == orig_is_synthetic)
    check(
        is_syn_unchanged,
        f"is_synthetic values unchanged (True count: "
        f"in={sum(orig_is_synthetic)}, out={sum(out_is_synthetic)})"
    )

    # -----------------------------------------------------------------------
    # Assertion 3: box_source values unchanged
    # -----------------------------------------------------------------------
    box_src_unchanged = (out_box_source == orig_box_source)
    check(
        box_src_unchanged,
        f"box_source values unchanged (sample: in={orig_box_source[:3]}, "
        f"out={out_box_source[:3]})"
    )

    # -----------------------------------------------------------------------
    # Assertion 4: x1, y1, x2, y2 are float32
    # -----------------------------------------------------------------------
    for col in ["x1", "y1", "x2", "y2"]:
        check(
            str(df_out[col].dtype) == "float32",
            f"{col} dtype is float32 (got {df_out[col].dtype})"
        )

    # -----------------------------------------------------------------------
    # Assertion 5: No NaN in any coordinate column
    # -----------------------------------------------------------------------
    coord_nan_count = int(df_out[["x1", "y1", "x2", "y2"]].isnull().sum().sum())
    check(
        coord_nan_count == 0,
        f"No NaN in coordinate columns (NaN count={coord_nan_count})"
    )

    # -----------------------------------------------------------------------
    # Assertion 6: Smoothed coordinates differ from input (smoothing had effect)
    # The spike at frame 15 should be attenuated by the Gaussian kernel
    # -----------------------------------------------------------------------
    spike_in  = orig_x1[15]
    spike_out = out_x1[15]
    spike_reduced = abs(spike_out) < abs(spike_in)  # smoothing should reduce spike
    check(
        spike_reduced,
        f"Spike at frame 15 reduced by smoothing: "
        f"in_x1={spike_in:.1f}, out_x1={spike_out:.1f} (reduction={spike_in - spike_out:.1f})"
    )

    # Also check: at least one coordinate column differs overall
    any_change = any(
        abs(float(df_out["x1"].iloc[i]) - float(orig_x1[i])) > 1e-3
        for i in range(n_input)
    )
    check(
        any_change,
        "At least one x1 value changed after smoothing (smoothing had effect)"
    )

    # -----------------------------------------------------------------------
    # Assertion 7: stats_dict has required keys
    # -----------------------------------------------------------------------
    check(
        "n_tracks" in stats,
        f"stats_dict has 'n_tracks' key (value={stats.get('n_tracks')})"
    )
    check(
        "n_rows_smoothed" in stats,
        f"stats_dict has 'n_rows_smoothed' key (value={stats.get('n_rows_smoothed')})"
    )
    check(
        "tau" in stats,
        f"stats_dict has 'tau' key (value={stats.get('tau')})"
    )
    check(
        stats.get("n_tracks") == 1,
        f"stats['n_tracks'] == 1 (got {stats.get('n_tracks')})"
    )
    check(
        stats.get("n_rows_smoothed") == n_input,
        f"stats['n_rows_smoothed'] == {n_input} (got {stats.get('n_rows_smoothed')})"
    )
    check(
        stats.get("tau") == TAU,
        f"stats['tau'] == {TAU} (got {stats.get('tau')})"
    )

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'=' * 55}")
    print(f"Verification complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED — gsi.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

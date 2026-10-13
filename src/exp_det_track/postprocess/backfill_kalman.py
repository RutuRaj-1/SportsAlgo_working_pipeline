# src/exp_det_track/postprocess/backfill_kalman.py
"""
Backfill sub-method 7b: Bidirectional Kalman.

Fills gaps in a single track's frame sequence using a bidirectional Kalman
predictor that blends forward and backward constant-velocity predictions.

Algorithm (per gap):
  1. Forward leg  — initialise a fresh KalmanFilter from last_known_frame's box;
                    predict forward one step per missing frame → fwd[1..gap_len].
  2. Backward leg — initialise a fresh KalmanFilter from next_known_frame's box;
                    predict backward one step per missing frame (step gap_len..1)
                    → bwd[gap_len..1].
  3. Blend        — for each missing step s (1-indexed from last_known_frame):
                      t = s / (gap_len + 1)
                      blended_box = (1 - t) * fwd[s] + t * bwd[gap_len+1-s]
                    This gives 100% forward at the gap start and 100% backward at
                    the gap end, crossing linearly at the midpoint.
  4. Metadata     — is_synthetic=True, box_source="kalman"
                    conf = mean(conf_last_known, conf_next_known)

Constraints:
  - Imports KalmanFilter, xyxy_to_cxcyarh, cxcyarh_to_xyxy from
    src.exp_det_track.tracker.kalman_filter — no duplication.
  - Each KalmanFilter instance is fresh per gap per direction (no state leaks).
  - Does NOT import detect.py or track.py.
  - Pure library — no CLI, no Parquet I/O.
  - Shares the stage_7 backfill output schema; stage_7_backfill.py orchestrator
    chains the sub-methods.

Public API:
  kalman_fill_track(
      track_df      : pd.DataFrame,   # single track, sorted by frame_id
      max_gap_frames: int,            # BACKFILL_MAX_GAP_FRAMES
  ) -> pd.DataFrame                   # original rows + synthetic rows, sorted

  run_kalman_backfill(
      df            : pd.DataFrame,   # full multi-track stage_6 output
      max_gap_frames: int,
  ) -> Tuple[pd.DataFrame, Dict]      # (backfilled_df, stats_dict)
      # stats_dict keys: n_tracks, n_gaps_found, n_gaps_filled, n_synthetic_rows

Output schema (identical to stage_7a):
  frame_id    int64
  track_id    int64
  x1          float32
  y1          float32
  x2          float32
  y2          float32
  conf        float32
  box_source  str    -- "original" (kept) | "kalman" (new)
  is_synthetic bool  -- False (original) | True (Kalman-filled)

Camera panning note:
  The Kalman filter uses a constant-velocity model initialised from a single
  boundary box (zero initial velocity). It does NOT compensate for camera pans.
  For gaps during hard pans, the predicted trajectory will drift. The blending
  reduces worst-case drift by anchoring both ends, but Kalman backfill is still
  most reliable for short gaps (< 30 frames) where player motion is smooth.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# --- Import Kalman components from the shared tracker module (no duplication) ---
from src.exp_det_track.tracker.kalman_filter import (
    KalmanFilter,
    cxcyarh_to_xyxy,
    xyxy_to_cxcyarh,
)

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _predict_forward(
    kf: KalmanFilter,
    start_xyxy: np.ndarray,
    n_steps: int,
) -> List[np.ndarray]:
    """Predict n_steps forward from start_xyxy using a fresh KalmanFilter.

    Returns a list of n_steps predicted boxes, each as [x1, y1, x2, y2].
    Index 0 = prediction for step 1 (one frame after last_known_frame).
    The initial KalmanFilter state is set from start_xyxy (velocity = 0).

    Args:
        kf         : Fresh KalmanFilter instance (will be mutated).
        start_xyxy : [x1, y1, x2, y2] of the last known box.
        n_steps    : Number of frames to predict (= gap_len).

    Returns:
        List of n_steps numpy arrays, each shape (4,) in [x1, y1, x2, y2].
    """
    # Convert boundary box to Kalman measurement format
    meas = xyxy_to_cxcyarh(start_xyxy)  # [cx, cy, ar, h]

    # Initialise Kalman state from boundary measurement (velocity initialised to 0)
    mean, cov = kf.initiate(meas)

    # Predict forward one step at a time; collect each prediction
    predictions: List[np.ndarray] = []
    for _ in range(n_steps):
        mean, cov = kf.predict(mean, cov)
        # Extract position component [cx, cy, ar, h] from state mean (first 4 dims)
        pos = mean[:4]
        xyxy = cxcyarh_to_xyxy(pos)
        predictions.append(xyxy)

    return predictions  # length = n_steps


def _predict_backward(
    kf: KalmanFilter,
    end_xyxy: np.ndarray,
    n_steps: int,
) -> List[np.ndarray]:
    """Predict n_steps backward from end_xyxy using a fresh KalmanFilter.

    Simulates a backward Kalman pass by initialising from next_known_frame and
    predicting 'forward' (i.e. into the past).  The resulting list is ordered
    so that index 0 = prediction for the frame immediately preceding end_xyxy,
    and index n_steps-1 = furthest-back prediction (closest to last_known_frame).

    Returns a list of n_steps predicted boxes, each as [x1, y1, x2, y2].
    List ordering: bwd[0] maps to gap step gap_len, bwd[n_steps-1] maps to step 1.

    Args:
        kf        : Fresh KalmanFilter instance (will be mutated).
        end_xyxy  : [x1, y1, x2, y2] of the next known box.
        n_steps   : Number of frames to predict (= gap_len).

    Returns:
        List of n_steps numpy arrays, each shape (4,), in temporal order from
        next_known_frame going backward (index 0 = one step before end_xyxy).
    """
    meas = xyxy_to_cxcyarh(end_xyxy)
    mean, cov = kf.initiate(meas)  # velocity initialised to 0

    predictions: List[np.ndarray] = []
    for _ in range(n_steps):
        mean, cov = kf.predict(mean, cov)
        pos = mean[:4]
        xyxy = cxcyarh_to_xyxy(pos)
        predictions.append(xyxy)

    # predictions[0] = one step "beyond" end_xyxy in backward direction
    # Reverse so predictions[0] = 1 step before end_xyxy (i.e. gap step gap_len)
    # and predictions[-1] = gap_len steps before end_xyxy (i.e. gap step 1)
    return predictions  # returned in backward-step order (no reversal needed here)


def _blend_gap(
    fwd_preds: List[np.ndarray],
    bwd_preds: List[np.ndarray],
    gap_len: int,
) -> List[np.ndarray]:
    """Linearly blend forward and backward Kalman predictions across a gap.

    For step s (1-indexed, 1..gap_len):
      t = s / (gap_len + 1)
      blended[s] = (1 - t) * fwd_preds[s-1] + t * bwd_preds[gap_len - s]

    At s=1:         t ≈ 0  → almost pure forward prediction.
    At s=gap_len:   t ≈ 1  → almost pure backward prediction.
    At midpoint:    t = 0.5 → equal weight from both ends.

    bwd_preds is ordered with bwd_preds[0] = prediction from next_known going
    backward by 1 step (= closest to next_known), so bwd_preds[gap_len - s]
    maps correctly to step s from last_known.

    Args:
        fwd_preds : List[ndarray] of length gap_len from _predict_forward.
        bwd_preds : List[ndarray] of length gap_len from _predict_backward.
        gap_len   : Number of missing frames.

    Returns:
        List of gap_len blended boxes in [x1, y1, x2, y2] format.
    """
    blended: List[np.ndarray] = []
    for s in range(1, gap_len + 1):
        t = s / (gap_len + 1)               # blend weight towards backward
        fwd_box = fwd_preds[s - 1]          # step s forward from last_known
        bwd_box = bwd_preds[gap_len - s]    # step s backward from next_known
        mixed = (1.0 - t) * fwd_box + t * bwd_box
        blended.append(mixed)
    return blended


# ---------------------------------------------------------------------------
# Single-track Kalman fill
# ---------------------------------------------------------------------------

def kalman_fill_track(
    track_df: pd.DataFrame,
    max_gap_frames: int,
) -> pd.DataFrame:
    """Fill gaps in a single track using bidirectional Kalman prediction.

    Accepts all rows for ONE track_id, sorted by frame_id.  Identifies missing
    frame_id ranges where no box exists, and fills each gap whose length <=
    max_gap_frames with blended Kalman-predicted rows.

    Gap length is (next_known_frame - last_known_frame - 1), i.e. the count of
    strictly missing frames between two known frames.

    Args:
        track_df      : DataFrame for exactly one track_id.
                        Required columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.
        max_gap_frames: Maximum gap length to fill (BACKFILL_MAX_GAP_FRAMES).

    Returns:
        DataFrame with original rows (is_synthetic=False, box_source unchanged)
        plus Kalman rows (is_synthetic=True, box_source="kalman"), sorted by
        frame_id.  Coordinates are float32.

    Raises:
        ValueError: If track_df contains more than one unique track_id.
    """
    # --- Validate single-track contract ---
    unique_tids = track_df["track_id"].unique()
    if len(unique_tids) > 1:
        raise ValueError(
            f"[BackfillKalman] kalman_fill_track() received {len(unique_tids)} "
            f"unique track_ids ({unique_tids[:5]}); expected exactly 1. "
            "Call run_kalman_backfill() for multi-track DataFrames."
        )

    # Sort by frame_id to ensure correct gap detection
    df_sorted = track_df.sort_values("frame_id").reset_index(drop=True).copy()

    # Annotate original rows: is_synthetic=False, box_source unchanged
    df_sorted["is_synthetic"] = False
    # box_source is already present from stage_6 (value: "original"); do NOT overwrite

    # If fewer than 2 rows, no gap is possible
    if len(df_sorted) < 2:
        return df_sorted

    # --- Identify gaps and produce synthetic rows ---
    frame_ids: List[int] = df_sorted["frame_id"].tolist()
    track_id_val = int(df_sorted["track_id"].iloc[0])
    synthetic_rows: List[Dict] = []

    for idx in range(len(frame_ids) - 1):
        f_last = frame_ids[idx]       # last known frame before gap
        f_next = frame_ids[idx + 1]  # next known frame after gap

        # gap_len = number of strictly missing frames
        gap_len = f_next - f_last - 1

        if gap_len <= 0:
            # Consecutive frames — no gap
            continue

        if gap_len > max_gap_frames:
            # Gap exceeds ceiling — leave unfilled (other methods handle it)
            log.debug(
                "[BackfillKalman] track=%d: gap [%d..%d] len=%d > max=%d — skipped",
                track_id_val, f_last, f_next, gap_len, max_gap_frames,
            )
            continue

        # --- Extract boundary boxes as numpy arrays ---
        row_last = df_sorted.iloc[idx]
        row_next = df_sorted.iloc[idx + 1]

        last_xyxy = np.array([
            float(row_last["x1"]),
            float(row_last["y1"]),
            float(row_last["x2"]),
            float(row_last["y2"]),
        ], dtype=np.float64)

        next_xyxy = np.array([
            float(row_next["x1"]),
            float(row_next["y1"]),
            float(row_next["x2"]),
            float(row_next["y2"]),
        ], dtype=np.float64)

        # conf for synthetic = mean of the two boundary confidences
        conf_last = float(row_last["conf"])
        conf_next = float(row_next["conf"])
        conf_synth = (conf_last + conf_next) / 2.0

        # --- Forward Kalman leg (fresh instance — no state leak between gaps) ---
        kf_fwd = KalmanFilter()
        fwd_preds = _predict_forward(kf_fwd, last_xyxy, gap_len)

        # --- Backward Kalman leg (fresh instance — no state leak) ---
        kf_bwd = KalmanFilter()
        bwd_preds = _predict_backward(kf_bwd, next_xyxy, gap_len)

        # --- Blend forward and backward predictions ---
        blended = _blend_gap(fwd_preds, bwd_preds, gap_len)

        # --- Build one synthetic row per missing frame ---
        for step, box in enumerate(blended, start=1):
            fill_frame = f_last + step  # absolute frame_id of this synthetic row
            x1_v, y1_v, x2_v, y2_v = float(box[0]), float(box[1]), float(box[2]), float(box[3])
            synthetic_rows.append({
                "frame_id"    : fill_frame,
                "track_id"    : track_id_val,
                "x1"          : np.float32(x1_v),
                "y1"          : np.float32(y1_v),
                "x2"          : np.float32(x2_v),
                "y2"          : np.float32(y2_v),
                "conf"        : np.float32(conf_synth),
                "box_source"  : "kalman",
                "is_synthetic": True,
            })

        log.debug(
            "[BackfillKalman] track=%d: gap [%d..%d] len=%d filled with %d Kalman rows",
            track_id_val, f_last, f_next, gap_len, gap_len,
        )

    # --- Combine originals + synthetics ---
    if not synthetic_rows:
        # No gaps were filled — return annotated originals only
        # Ensure float32 coordinates for type uniformity
        df_out = df_sorted.copy()
        for col in ("x1", "y1", "x2", "y2", "conf"):
            df_out[col] = df_out[col].astype("float32")
        return df_out.sort_values("frame_id").reset_index(drop=True)

    df_synth = pd.DataFrame(synthetic_rows)

    # Enforce dtypes in synthetic DataFrame
    df_synth["frame_id"] = df_synth["frame_id"].astype("int64")
    df_synth["track_id"] = df_synth["track_id"].astype("int64")
    for col in ("x1", "y1", "x2", "y2", "conf"):
        df_synth[col] = df_synth[col].astype("float32")

    # Cast originals' coordinate columns to float32 for type uniformity
    df_orig = df_sorted.copy()
    for col in ("x1", "y1", "x2", "y2", "conf"):
        df_orig[col] = df_orig[col].astype("float32")

    # Concatenate and sort by frame_id
    df_combined = pd.concat([df_orig, df_synth], ignore_index=True)
    df_combined = df_combined.sort_values("frame_id").reset_index(drop=True)

    return df_combined


# ---------------------------------------------------------------------------
# Multi-track entry point
# ---------------------------------------------------------------------------

def run_kalman_backfill(
    df: pd.DataFrame,
    max_gap_frames: int,
) -> Tuple[pd.DataFrame, Dict]:
    """Run bidirectional Kalman backfill across all tracks in a stage_6 DataFrame.

    Groups the input DataFrame by track_id, applies kalman_fill_track() to each
    group, then concatenates results.  Original rows are annotated with
    is_synthetic=False; Kalman-predicted rows with is_synthetic=True and
    box_source="kalman".

    Args:
        df            : Full multi-track DataFrame from stage_6 output.
                        Required columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.
        max_gap_frames: Maximum gap length to fill (BACKFILL_MAX_GAP_FRAMES).

    Returns:
        (backfilled_df, stats_dict) where:
          backfilled_df — same schema as df plus is_synthetic column,
                          sorted by (track_id, frame_id).
          stats_dict    — diagnostic counters:
            {
              "n_tracks"        : int — unique track_ids processed,
              "n_gaps_found"    : int — total gaps detected (any length),
              "n_gaps_filled"   : int — gaps that were within max_gap_frames,
              "n_synthetic_rows": int — total Kalman rows inserted,
            }

    Raises:
        ValueError  : If required columns are missing from df.
        RuntimeError: If output row count is less than input (rows were lost).
    """
    # --- Validate required input columns ---
    required_cols = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"[BackfillKalman] run_kalman_backfill(): missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    n_input_rows = len(df)
    n_tracks     = df["track_id"].nunique()

    log.info(
        "[BackfillKalman] Input: %d rows | %d tracks | max_gap_frames=%d",
        n_input_rows, n_tracks, max_gap_frames,
    )

    # --- Counters accumulate across all tracks ---
    total_gaps_found  = 0
    total_gaps_filled = 0
    total_synth_rows  = 0

    track_results: List[pd.DataFrame] = []

    for track_id, grp in df.groupby("track_id", sort=True):
        # Sort within group by frame_id
        grp_sorted = grp.sort_values("frame_id").reset_index(drop=True)

        # Count gaps in this track before filling (for stats)
        frame_ids_arr = grp_sorted["frame_id"].values
        gaps_in_track  = 0
        filled_in_track = 0

        for i in range(len(frame_ids_arr) - 1):
            gap_len = int(frame_ids_arr[i + 1]) - int(frame_ids_arr[i]) - 1
            if gap_len > 0:
                gaps_in_track += 1
                if gap_len <= max_gap_frames:
                    filled_in_track += 1

        total_gaps_found  += gaps_in_track
        total_gaps_filled += filled_in_track

        # Apply single-track Kalman fill
        filled_grp = kalman_fill_track(grp_sorted, max_gap_frames)

        # Count synthetic rows added for this track
        n_synth = int(filled_grp["is_synthetic"].sum())
        total_synth_rows += n_synth

        if n_synth > 0:
            log.info(
                "[BackfillKalman] track=%s: gaps_found=%d filled=%d kalman_rows=%d",
                track_id, gaps_in_track, filled_in_track, n_synth,
            )

        track_results.append(filled_grp)

    # --- Concatenate all tracks ---
    if not track_results:
        raise RuntimeError(
            "[BackfillKalman] run_kalman_backfill(): no track groups produced output. "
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
            f"[BackfillKalman] CRITICAL: output has {n_output_rows} rows but "
            f"input had {n_input_rows}. Rows were lost during Kalman fill — bug!"
        )

    stats: Dict = {
        "n_tracks"        : n_tracks,
        "n_gaps_found"    : total_gaps_found,
        "n_gaps_filled"   : total_gaps_filled,
        "n_synthetic_rows": total_synth_rows,
    }

    log.info(
        "[BackfillKalman] Done: %d tracks | gaps_found=%d | gaps_filled=%d | "
        "kalman_rows=%d | output_rows=%d (was %d)",
        n_tracks, total_gaps_found, total_gaps_filled,
        total_synth_rows, n_output_rows, n_input_rows,
    )

    return backfilled_df, stats


# ---------------------------------------------------------------------------
# Verification gate (standalone — run as:
#   python -m src.exp_det_track.postprocess.backfill_kalman)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained verification test for backfill_kalman.py.

    Creates two synthetic tracks with known gaps, runs run_kalman_backfill(),
    and asserts all correctness properties required by the Stage 7b spec.
    Prints a PASS/FAIL summary with individual assertion results.
    """
    import sys

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

    PASS_SYMBOL = "PASS"
    FAIL_SYMBOL = "FAIL"
    results = []

    def check(condition: bool, description: str) -> bool:
        """Record and print a single assertion result."""
        symbol = PASS_SYMBOL if condition else FAIL_SYMBOL
        print(f"  [{symbol}] {description}")
        results.append((condition, description))
        return condition

    print("\n=== backfill_kalman.py Verification Gate ===\n")

    # -----------------------------------------------------------------------
    # Build synthetic test DataFrame
    # -----------------------------------------------------------------------
    # Track 1:
    #   frames 0-2 (3 known rows),
    #   GAP len=5 (frames 3,4,5,6,7 missing) → <= 60 → should fill with Kalman
    #   frames 8-10 (3 known rows)
    #   GAP len=60 (frames 11..70 missing) → exactly == 60 → should fill
    #   frame 71 (1 known row)
    #
    # Track 2:
    #   frames 0-1 (2 known rows)
    #   GAP len=100 (frames 2..101 missing) → > 60 → should NOT fill
    #   frame 102 (1 known row)
    #
    # Midpoint blending check:
    #   Track 1, gap [2..8], midpoint step = 3 (frame 5), gap_len=5
    #   t = 3/6 = 0.5 → blended x1 should be between last_x1 and next_x1

    BACKFILL_MAX_GAP_FRAMES = 60

    def make_row(frame_id: int, track_id: int, x1: float, y1: float,
                 x2: float, y2: float, conf: float = 0.9) -> Dict:
        """Build a single raw row dict matching stage_6 schema."""
        return {
            "frame_id"  : frame_id,
            "track_id"  : track_id,
            "x1"        : np.float32(x1),
            "y1"        : np.float32(y1),
            "x2"        : np.float32(x2),
            "y2"        : np.float32(y2),
            "conf"      : np.float32(conf),
            "box_source": "original",
        }

    rows = []

    # --- Track 1: frames 0-2, gap=5, frames 8-10, gap=60, frame 71 ---
    for f in [0, 1, 2]:
        rows.append(make_row(f, 1, x1=10.0, y1=20.0, x2=50.0, y2=100.0, conf=0.9))
    # Gap: frames 3-7 (gap_len = 8 - 2 - 1 = 5) → should fill
    for f in [8, 9, 10]:
        rows.append(make_row(f, 1, x1=70.0, y1=20.0, x2=110.0, y2=100.0, conf=0.85))
    # Gap: frames 11-70 (gap_len = 71 - 10 - 1 = 60) → should fill
    rows.append(make_row(71, 1, x1=200.0, y1=20.0, x2=240.0, y2=100.0, conf=0.8))

    # --- Track 2: frames 0-1, gap=100, frame 102 ---
    rows.append(make_row(0, 2, x1=300.0, y1=150.0, x2=340.0, y2=230.0, conf=0.75))
    rows.append(make_row(1, 2, x1=302.0, y1=150.0, x2=342.0, y2=230.0, conf=0.75))
    # Gap: frames 2-101 (gap_len = 102 - 1 - 1 = 100 > 60) → leave unfilled
    rows.append(make_row(102, 2, x1=400.0, y1=150.0, x2=440.0, y2=230.0, conf=0.70))

    df_input = pd.DataFrame(rows)
    n_original = len(df_input)

    print(f"Input DataFrame: {n_original} rows")
    print(f"  Track 1: frames 0-2 | GAP len=5 | frames 8-10 | GAP len=60 | frame 71")
    print(f"  Track 2: frames 0-1 | GAP len=100 (> max) | frame 102")
    print()

    # -----------------------------------------------------------------------
    # Run Kalman backfill
    # -----------------------------------------------------------------------
    try:
        df_out, stats = run_kalman_backfill(df_input, BACKFILL_MAX_GAP_FRAMES)
        print(f"run_kalman_backfill() returned {len(df_out)} rows")
        print(f"Stats: {stats}\n")
    except Exception as exc:
        import traceback
        print(f"\n[FAIL] run_kalman_backfill() raised an exception: {exc}")
        traceback.print_exc()
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Assertions
    # -----------------------------------------------------------------------

    # 1. Column existence
    check("is_synthetic" in df_out.columns,
          "is_synthetic column exists in output")
    check("box_source" in df_out.columns,
          "box_source column exists in output")

    # 2. Kalman-filled rows have correct metadata
    kalman_rows = df_out[df_out["box_source"] == "kalman"]
    orig_rows   = df_out[df_out["is_synthetic"] == False]

    check(len(kalman_rows) > 0,
          "At least one Kalman-predicted row was created")
    check((kalman_rows["is_synthetic"] == True).all(),
          "All Kalman rows have is_synthetic=True")
    check((kalman_rows["box_source"] == "kalman").all(),
          "All Kalman rows have box_source='kalman'")

    # 3. Original rows retain is_synthetic=False
    check((orig_rows["is_synthetic"] == False).all(),
          "All original rows have is_synthetic=False")
    check(len(orig_rows) == n_original,
          f"Original row count preserved ({n_original} expected, got {len(orig_rows)})")

    # 4. No NaN values in any coordinate column
    coord_cols = ["x1", "y1", "x2", "y2", "conf"]
    nan_in_kalman = kalman_rows[coord_cols].isna().any().any()
    check(not nan_in_kalman,
          "No NaN values in Kalman coordinate columns")
    nan_in_all = df_out[coord_cols].isna().any().any()
    check(not nan_in_all,
          "No NaN values in any coordinate column (full output)")

    # 5. No gaps <= max_gap_frames remain in track 1 after fill
    t1_out = df_out[df_out["track_id"] == 1].sort_values("frame_id")
    t1_frames = t1_out["frame_id"].values
    small_gaps_remain = [
        t1_frames[i + 1] - t1_frames[i] - 1
        for i in range(len(t1_frames) - 1)
        if 0 < (t1_frames[i + 1] - t1_frames[i] - 1) <= BACKFILL_MAX_GAP_FRAMES
    ]
    check(len(small_gaps_remain) == 0,
          f"No gaps <= {BACKFILL_MAX_GAP_FRAMES} remain in track 1 "
          f"(remaining: {small_gaps_remain})")

    # 6. Large gap in track 2 is NOT filled (gap_len=100 > 60)
    t2_out = df_out[df_out["track_id"] == 2].sort_values("frame_id")
    t2_frames = t2_out["frame_id"].values
    t2_gaps = [
        t2_frames[i + 1] - t2_frames[i] - 1
        for i in range(len(t2_frames) - 1)
        if (t2_frames[i + 1] - t2_frames[i] - 1) > 0
    ]
    check(any(g > BACKFILL_MAX_GAP_FRAMES for g in t2_gaps),
          f"Track 2's large gap (100 > {BACKFILL_MAX_GAP_FRAMES}) remains unfilled "
          f"(gaps: {t2_gaps})")
    check(len(t2_out) == 3,
          f"Track 2 row count = 3 (no Kalman rows added; got {len(t2_out)})")

    # 7. Row count = original + Kalman (no rows dropped)
    expected_synth = (
        5   # track 1 gap frames 3-7 (gap_len=5)
        + 60  # track 1 gap frames 11-70 (gap_len=60)
    )
    expected_total = n_original + expected_synth
    check(len(df_out) == expected_total,
          f"Total rows = original ({n_original}) + Kalman ({expected_synth}) "
          f"= {expected_total} (got {len(df_out)})")
    check(len(kalman_rows) == expected_synth,
          f"Kalman row count = {expected_synth} (got {len(kalman_rows)})")

    # 8. Blending sanity check: midpoint of gap [2..8] (gap_len=5, step=3, frame=5)
    #    t = 3/6 = 0.5 → blended x1 should be BETWEEN last_x1=10 and next_x1=70
    row_f5 = df_out[(df_out["track_id"] == 1) & (df_out["frame_id"] == 5)]
    if len(row_f5) == 1:
        x1_f5 = float(row_f5["x1"].iloc[0])
        midpoint_between = 10.0 < x1_f5 < 70.0
        check(midpoint_between,
              f"Blended x1 at frame 5 = {x1_f5:.2f} is between boundary values "
              f"[10.0, 70.0] (sanity check on blending)")
    else:
        check(False,
              f"Exactly 1 row expected at (track=1, frame=5); got {len(row_f5)}")

    # 9. Stats dictionary correctness
    check("n_tracks" in stats and stats["n_tracks"] == 2,
          f"stats['n_tracks'] = {stats.get('n_tracks')} (expected 2)")
    check("n_gaps_found" in stats and stats["n_gaps_found"] >= 2,
          f"stats['n_gaps_found'] = {stats.get('n_gaps_found')} (expected >= 2)")
    check("n_gaps_filled" in stats and stats["n_gaps_filled"] == 2,
          f"stats['n_gaps_filled'] = {stats.get('n_gaps_filled')} (expected 2)")
    check("n_synthetic_rows" in stats and stats["n_synthetic_rows"] == expected_synth,
          f"stats['n_synthetic_rows'] = {stats.get('n_synthetic_rows')} "
          f"(expected {expected_synth})")

    # 10. All Kalman rows have valid (non-NaN, finite) coordinates
    kalman_finite = np.isfinite(
        kalman_rows[["x1", "y1", "x2", "y2"]].values.astype(np.float64)
    ).all()
    check(bool(kalman_finite),
          "All Kalman row coordinates are finite (no Inf/NaN)")

    # 11. conf of Kalman rows = mean of the two boundary confs (track 1 gap [2..8])
    #     last_known conf=0.9, next_known conf=0.85 → expected conf = 0.875
    kalman_t1_gap1 = df_out[
        (df_out["track_id"] == 1)
        & (df_out["frame_id"].between(3, 7))
        & (df_out["is_synthetic"] == True)
    ]
    if len(kalman_t1_gap1) > 0:
        expected_conf = (0.9 + 0.85) / 2.0
        actual_conf = float(kalman_t1_gap1["conf"].iloc[0])
        check(abs(actual_conf - expected_conf) < 1e-3,
              f"Kalman row conf = {actual_conf:.4f} "
              f"(expected mean of boundaries = {expected_conf:.4f})")
    else:
        check(False, "Could not find Kalman rows in track 1 gap [3-7]")

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)

    print(f"\n{'='*55}")
    print(f"Verification complete: {n_pass} PASSED | {n_fail} FAILED")
    if n_fail == 0:
        print("ALL CHECKS PASSED — backfill_kalman.py is correct.")
    else:
        print(f"FAILURES ({n_fail}):")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")

    sys.exit(0 if n_fail == 0 else 1)

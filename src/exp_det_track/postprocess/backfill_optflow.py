# src/exp_det_track/postprocess/backfill_optflow.py
"""
Backfill sub-method 7d: Dense Optical Flow Warp.

For each eligible gap in a track, warps the last known bounding box forward
frame-by-frame using dense optical flow (Farneback).  The warp is incremental:
the bbox centre of the *already-warped* box from the previous step is sampled in
the flow field, so the warp accumulates across the gap rather than always
referencing the original last-known-frame centre.

Box width and height are preserved throughout (optical flow gives displacement
only, not scale change).  The confidence of the first synthetic row equals the
confidence of the last known frame box and is held constant for the whole gap.

Algorithm (per gap [last_known_frame .. next_known_frame]):
  Starting from box = last_known_frame box, conf = last_known_frame conf:
  For each step f in [last_known_frame .. next_known_frame - 1]:
    1. Seek cap to frame f and read it (prev_frame).
       Seek cap to frame f+1 and read it (curr_frame).
       If either read fails: stop filling this gap at that point (partial fill OK).
    2. Convert both frames to grayscale (required by calcOpticalFlowFarneback).
    3. Compute dense Farneback optical flow (H, W, 2) from prev to curr.
    4. Sample flow at the *current* warped bbox centre (cx, cy) using bilinear
       interpolation via the helper _sample_flow_at_point().
       This gives (dx, dy) = displacement of that pixel from prev to curr.
    5. Translate the warped bbox by (dx, dy).  Width and height are unchanged.
    6. Clamp all four corners to [0, frame_w] x [0, frame_h].
    7. Insert synthetic row: is_synthetic=True, box_source="optflow",
       conf = conf of last_known_frame (constant for the whole gap).
    After inserting, update the current warped box for the next step.

Mark each original row: is_synthetic=False, box_source unchanged.
Return originals + optflow rows sorted by frame_id.

Public API:
  optflow_fill_track(
      track_df, cap, max_gap_frames, frame_w, frame_h
  ) -> pd.DataFrame

  run_optflow_backfill(
      df, video_path, max_gap_frames
  ) -> Tuple[pd.DataFrame, Dict]

Output schema (identical to 7a, 7b, 7c):
  frame_id    int64
  track_id    int64
  x1          float32
  y1           float32
  x2          float32
  y2          float32
  conf        float32
  box_source  str    -- "original" (kept) | "optflow" (new)
  is_synthetic bool  -- False (original) | True (optflow synthetic)

Constraints:
  - No YOLO / make_detector imports — pure OpenCV + NumPy.
  - xyxy_to_cxcyarh / cxcyarh_to_xyxy imported from tracker.kalman_filter
    for coordinate conversion (no duplication).
  - VideoCapture opened/closed by run_optflow_backfill, NOT by optflow_fill_track.
  - Optical flow computed on grayscale frames (calcOpticalFlowFarneback requirement).
  - Flow sampling uses the CURRENT warped bbox centre at each step (incremental warp).
  - Does NOT touch detect.py, track.py, or stage_7_backfill.py.
  - Pure library module — no CLI, no Parquet I/O.

Camera panning note:
  Dense optical flow inherently compensates for global camera motion because the
  flow at any point captures the total pixel displacement (background + foreground).
  For a player in a panning shot the flow at the player's bbox centre gives
  (dx_pan + dx_player_relative) which, when used to translate the box, correctly
  tracks the player in the new frame's coordinate system.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# --- Coordinate helpers from shared tracker module (no duplication) ---
# xyxy_to_cxcyarh and cxcyarh_to_xyxy used for bbox centre extraction and
# box reconstruction.  Imported at module level for clarity.
from src.exp_det_track.tracker.kalman_filter import (
    cxcyarh_to_xyxy,   # [cx, cy, ar, h] -> [x1, y1, x2, y2]
    xyxy_to_cxcyarh,   # [x1, y1, x2, y2] -> [cx, cy, ar, h]
)

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Farneback parameters (fixed — no config params required for optflow)
# ---------------------------------------------------------------------------
_FARNEBACK_PYR_SCALE  = 0.5   # pyramid scale factor
_FARNEBACK_LEVELS     = 3     # number of pyramid levels
_FARNEBACK_WINSIZE    = 15    # averaging window size
_FARNEBACK_ITERATIONS = 3     # iterations per level
_FARNEBACK_POLY_N     = 5     # size of pixel neighbourhood for poly expansion
_FARNEBACK_POLY_SIGMA = 1.2   # std dev of Gaussian for poly expansion
_FARNEBACK_FLAGS      = 0     # no hints to the algorithm


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _sample_flow_at_point(
    flow: np.ndarray,   # shape (H, W, 2): flow[y, x] = (dx, dy)
    cx: float,          # x-coordinate of sample point
    cy: float,          # y-coordinate of sample point
) -> Tuple[float, float]:
    """Sample the dense optical flow at a real-valued (cx, cy) point.

    Uses nearest-neighbour clamping rather than bilinear interpolation for
    simplicity and speed.  For the typical step sizes (sub-pixel bbox centres)
    nearest-neighbour is accurate enough.

    Args:
        flow: Dense optical flow array shape (H, W, 2).
              flow[y, x, 0] = dx, flow[y, x, 1] = dy.
        cx:   X-coordinate of the sample point (real-valued).
        cy:   Y-coordinate of the sample point (real-valued).

    Returns:
        (dx, dy) displacement at the given point.
    """
    H, W = flow.shape[:2]
    # Clamp to valid pixel coordinates (nearest-neighbour)
    ix = int(np.clip(round(cx), 0, W - 1))
    iy = int(np.clip(round(cy), 0, H - 1))
    dx = float(flow[iy, ix, 0])
    dy = float(flow[iy, ix, 1])
    return dx, dy


def _translate_and_clamp_box(
    box: np.ndarray,    # [x1, y1, x2, y2] as float64
    dx: float,
    dy: float,
    frame_w: int,
    frame_h: int,
) -> np.ndarray:
    """Translate a bbox by (dx, dy) and clamp all corners to frame bounds.

    Width and height are preserved — only the position shifts.

    Args:
        box:     [x1, y1, x2, y2] in pixel coordinates.
        dx:      Horizontal displacement to apply.
        dy:      Vertical displacement to apply.
        frame_w: Maximum x bound (exclusive).
        frame_h: Maximum y bound (exclusive).

    Returns:
        Translated + clamped [x1, y1, x2, y2] as float64 array.
    """
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    box_w = x2 - x1  # preserve width
    box_h = y2 - y1  # preserve height

    # Translate centre
    cx = (x1 + x2) / 2.0 + dx
    cy = (y1 + y2) / 2.0 + dy

    # Reconstruct corners from translated centre (w and h unchanged)
    x1_new = cx - box_w / 2.0
    y1_new = cy - box_h / 2.0
    x2_new = cx + box_w / 2.0
    y2_new = cy + box_h / 2.0

    # Clamp to frame bounds
    x1_c = float(np.clip(x1_new, 0.0, float(frame_w)))
    y1_c = float(np.clip(y1_new, 0.0, float(frame_h)))
    x2_c = float(np.clip(x2_new, 0.0, float(frame_w)))
    y2_c = float(np.clip(y2_new, 0.0, float(frame_h)))

    return np.array([x1_c, y1_c, x2_c, y2_c], dtype=np.float64)


def _read_gray_frame(
    cap: cv2.VideoCapture,
    frame_idx: int,
) -> Optional[np.ndarray]:
    """Seek to frame_idx, read it, convert to grayscale; return None on failure.

    Uses CAP_PROP_POS_FRAMES for reliable seeking (not sequential read).

    Args:
        cap:       Opened cv2.VideoCapture handle.
        frame_idx: Zero-based frame index to seek to.

    Returns:
        Grayscale frame as uint8 ndarray, or None if seek/read failed.
    """
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))
    ret, frame_bgr = cap.read()
    if not ret or frame_bgr is None:
        return None
    # calcOpticalFlowFarneback requires grayscale — convert from BGR
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------------------
# Single-track optical flow fill
# ---------------------------------------------------------------------------

def optflow_fill_track(
    track_df: pd.DataFrame,       # single track, sorted by frame_id
    cap: cv2.VideoCapture,        # opened VideoCapture handle (caller owns)
    max_gap_frames: int,          # BACKFILL_MAX_GAP_FRAMES
    frame_w: int,                 # full video frame width (for clamping)
    frame_h: int,                 # full video frame height
) -> pd.DataFrame:
    """Fill gaps in a single track using dense optical flow warping.

    For each consecutive pair of known frames (f_last, f_next) whose gap
    length is <= max_gap_frames, warps the f_last bounding box forward
    frame-by-frame using Farneback dense optical flow.

    The VideoCapture handle (cap) is managed by the caller; this function
    only calls cap.set(CAP_PROP_POS_FRAMES, ...) and cap.read().

    Args:
        track_df:       DataFrame for exactly one track_id, sorted by frame_id.
                        Required columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.
        cap:            Opened cv2.VideoCapture handle (caller manages open/close).
        max_gap_frames: Maximum gap length to attempt filling.
        frame_w:        Full-frame width for coordinate clamping.
        frame_h:        Full-frame height for coordinate clamping.

    Returns:
        DataFrame with original rows (is_synthetic=False, box_source unchanged)
        plus any optflow rows (is_synthetic=True, box_source="optflow"),
        sorted by frame_id.  Coordinate columns are float32.

    Raises:
        ValueError: If track_df contains more than one unique track_id.
    """
    # --- Validate single-track contract ---
    unique_tids = track_df["track_id"].unique()
    if len(unique_tids) > 1:
        raise ValueError(
            f"[BackfillOptflow] optflow_fill_track() received {len(unique_tids)} "
            f"unique track_ids ({unique_tids[:5]}); expected exactly 1. "
            "Call run_optflow_backfill() for multi-track DataFrames."
        )

    # Sort by frame_id for correct gap detection
    df_sorted = track_df.sort_values("frame_id").reset_index(drop=True).copy()

    # Annotate all original rows: is_synthetic=False, box_source unchanged
    df_sorted["is_synthetic"] = False

    # If fewer than 2 rows, no gap is possible
    if len(df_sorted) < 2:
        # Cast coordinate columns to float32 for type uniformity
        for col in ("x1", "y1", "x2", "y2", "conf"):
            df_sorted[col] = df_sorted[col].astype("float32")
        return df_sorted

    frame_ids: List[int] = df_sorted["frame_id"].tolist()
    track_id_val = int(df_sorted["track_id"].iloc[0])
    synthetic_rows: List[Dict] = []

    for idx in range(len(frame_ids) - 1):
        f_last = frame_ids[idx]       # last known frame before gap
        f_next = frame_ids[idx + 1]  # first known frame after gap

        gap_len = f_next - f_last - 1  # strictly missing frames in [f_last+1, f_next-1]

        if gap_len <= 0:
            continue  # consecutive frames — no gap to fill

        if gap_len > max_gap_frames:
            # Gap exceeds ceiling — skip (leave unfilled)
            log.debug(
                "[BackfillOptflow] track=%d: gap [%d..%d] len=%d > max=%d — skipped",
                track_id_val, f_last, f_next, gap_len, max_gap_frames,
            )
            continue

        # --- Extract starting box and conf from last_known_frame row ---
        row_last = df_sorted.iloc[idx]
        start_box = np.array([
            float(row_last["x1"]),
            float(row_last["y1"]),
            float(row_last["x2"]),
            float(row_last["y2"]),
        ], dtype=np.float64)

        # conf is held constant for the whole gap (no model score available)
        gap_conf = float(row_last["conf"])

        # --- Incremental warp across the gap ---
        # current_box accumulates the warp step-by-step
        current_box = start_box.copy()

        gap_frames_filled = 0
        gap_aborted = False  # set True if cap.read() fails mid-gap

        for f in range(f_last, f_next - 1):
            # Step: warp current_box from frame f to frame f+1
            # Read frame f (prev) and frame f+1 (curr) in grayscale
            prev_gray = _read_gray_frame(cap, f)
            if prev_gray is None:
                log.debug(
                    "[BackfillOptflow] track=%d: cap.read() failed for prev frame=%d — "
                    "aborting gap [%d..%d] after %d fills",
                    track_id_val, f, f_last, f_next, gap_frames_filled,
                )
                gap_aborted = True
                break

            curr_gray = _read_gray_frame(cap, f + 1)
            if curr_gray is None:
                log.debug(
                    "[BackfillOptflow] track=%d: cap.read() failed for curr frame=%d — "
                    "aborting gap [%d..%d] after %d fills",
                    track_id_val, f + 1, f_last, f_next, gap_frames_filled,
                )
                gap_aborted = True
                break

            # Compute dense optical flow: (H, W, 2), flow[y, x] = (dx, dy)
            # MUST use grayscale inputs — calcOpticalFlowFarneback requires single-channel
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray,
                curr_gray,
                None,
                pyr_scale  = _FARNEBACK_PYR_SCALE,
                levels     = _FARNEBACK_LEVELS,
                winsize    = _FARNEBACK_WINSIZE,
                iterations = _FARNEBACK_ITERATIONS,
                poly_n     = _FARNEBACK_POLY_N,
                poly_sigma = _FARNEBACK_POLY_SIGMA,
                flags      = _FARNEBACK_FLAGS,
            )

            # Sample flow at current warped bbox centre (INCREMENTAL — not start box)
            cxcyarh = xyxy_to_cxcyarh(current_box)
            cx_curr = float(cxcyarh[0])
            cy_curr = float(cxcyarh[1])

            dx, dy = _sample_flow_at_point(flow, cx_curr, cy_curr)

            # Translate bbox by (dx, dy), keep width/height, clamp to frame
            new_box = _translate_and_clamp_box(current_box, dx, dy, frame_w, frame_h)

            # f+1 is the target gap frame (the box that belongs at frame f+1)
            target_frame = f + 1

            # Only insert if target_frame is actually inside the gap
            # (i.e., strictly between f_last and f_next)
            if f_last < target_frame < f_next:
                synthetic_rows.append({
                    "frame_id"    : target_frame,
                    "track_id"    : track_id_val,
                    "x1"          : np.float32(new_box[0]),
                    "y1"          : np.float32(new_box[1]),
                    "x2"          : np.float32(new_box[2]),
                    "y2"          : np.float32(new_box[3]),
                    "conf"        : np.float32(gap_conf),
                    "box_source"  : "optflow",
                    "is_synthetic": True,
                })
                gap_frames_filled += 1

            # Advance current_box for the next iteration step
            current_box = new_box

        if gap_frames_filled > 0 or gap_aborted:
            log.debug(
                "[BackfillOptflow] track=%d: gap [%d..%d] len=%d — "
                "filled=%d frames%s",
                track_id_val, f_last, f_next, gap_len,
                gap_frames_filled,
                " (aborted mid-gap)" if gap_aborted else "",
            )

    # --- Combine originals + synthetic optflow rows ---
    if not synthetic_rows:
        # No optflow rows produced — return annotated originals only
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

def run_optflow_backfill(
    df: pd.DataFrame,
    video_path: str,
    max_gap_frames: int,
) -> Tuple[pd.DataFrame, Dict]:
    """Run optical flow warp backfill across all tracks in a stage_6 DataFrame.

    Opens the video ONCE, queries frame dimensions, then calls
    optflow_fill_track() sequentially for each track (one shared cap handle).
    Closes the cap after all tracks are processed (even on exception).

    No model loading required — pure OpenCV, no YOLO.

    Args:
        df:             Full multi-track DataFrame from stage_6 output.
                        Required columns: frame_id, track_id, x1, y1, x2, y2,
                        conf, box_source.
        video_path:     Absolute path to the source video file.
        max_gap_frames: Maximum gap length to attempt optical flow filling
                        (BACKFILL_MAX_GAP_FRAMES).

    Returns:
        (backfilled_df, stats_dict) where:
          backfilled_df — same schema as df plus is_synthetic column,
                          sorted by (track_id, frame_id).
          stats_dict    — diagnostic counters:
            {
              "n_tracks"        : int,  # unique track_ids processed
              "n_gaps_found"    : int,  # total gaps detected across all tracks
              "n_gaps_filled"   : int,  # gaps with >= 1 optflow frame inserted
              "n_frames_filled" : int,  # total gap frames successfully filled
              "n_synthetic_rows": int,  # total optflow rows inserted (= n_frames_filled)
            }

    Raises:
        ValueError:   If required columns are missing from df.
        RuntimeError: If the video file cannot be opened, or if output rows
                      are fewer than input rows (rows were lost).
    """
    # --- Validate required input columns ---
    required_cols = {"frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"[BackfillOptflow] run_optflow_backfill(): missing columns {missing}. "
            f"Found: {list(df.columns)}"
        )

    n_input_rows = len(df)
    n_tracks = df["track_id"].nunique()

    log.info(
        "[BackfillOptflow] Input: %d rows | %d tracks | max_gap=%d | video=%s",
        n_input_rows, n_tracks, max_gap_frames, video_path,
    )

    # --- Open video ONCE (shared across all track passes) ---
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(
            f"[BackfillOptflow] Cannot open video: {video_path}"
        )

    # Query frame dimensions from the capture handle
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info(
        "[BackfillOptflow] Video opened: %dx%d px | %.1f fps | %.0f total frames",
        frame_w, frame_h,
        cap.get(cv2.CAP_PROP_FPS),
        cap.get(cv2.CAP_PROP_FRAME_COUNT),
    )

    # --- Process each track sequentially ---
    total_gaps_found = 0
    total_gaps_filled = 0
    total_frames_filled = 0
    total_synth_rows = 0

    track_results: List[pd.DataFrame] = []

    try:
        for track_id, grp in df.groupby("track_id", sort=True):
            grp_sorted = grp.sort_values("frame_id").reset_index(drop=True)

            # Pre-count gaps in this track for stats
            frame_ids_arr = grp_sorted["frame_id"].values
            gaps_in_track = 0

            for i in range(len(frame_ids_arr) - 1):
                g = int(frame_ids_arr[i + 1]) - int(frame_ids_arr[i]) - 1
                if g > 0:
                    gaps_in_track += 1

            total_gaps_found += gaps_in_track

            # Apply single-track optical flow fill
            filled_grp = optflow_fill_track(
                grp_sorted, cap, max_gap_frames, frame_w, frame_h,
            )

            # Count synthetic rows added for this track
            n_synth = int(filled_grp["is_synthetic"].sum())
            total_synth_rows += n_synth
            total_frames_filled += n_synth  # each synthetic row = 1 successfully filled frame

            if n_synth > 0:
                total_gaps_filled += 1  # at least one gap in this track got >= 1 fill
                log.info(
                    "[BackfillOptflow] track=%s: gaps=%d optflow_rows=%d",
                    track_id, gaps_in_track, n_synth,
                )

            track_results.append(filled_grp)

    finally:
        # Always release the video capture, even on exception
        cap.release()
        log.debug("[BackfillOptflow] VideoCapture released.")

    # --- Concatenate all tracks ---
    if not track_results:
        raise RuntimeError(
            "[BackfillOptflow] run_optflow_backfill(): no track groups produced "
            "output. Input DataFrame may be empty."
        )

    backfilled_df = pd.concat(track_results, ignore_index=True)
    backfilled_df = backfilled_df.sort_values(
        ["track_id", "frame_id"]
    ).reset_index(drop=True)

    # --- Sanity check: no rows dropped ---
    n_output_rows = len(backfilled_df)
    if n_output_rows < n_input_rows:
        raise RuntimeError(
            f"[BackfillOptflow] CRITICAL: output has {n_output_rows} rows but "
            f"input had {n_input_rows}. Rows were lost — bug!"
        )

    stats: Dict = {
        "n_tracks"        : n_tracks,
        "n_gaps_found"    : total_gaps_found,
        "n_gaps_filled"   : total_gaps_filled,
        "n_frames_filled" : total_frames_filled,
        "n_synthetic_rows": total_synth_rows,
    }

    log.info(
        "[BackfillOptflow] Done: %d tracks | gaps_found=%d | gaps_filled=%d | "
        "frames_filled=%d | optflow_rows=%d | output_rows=%d (was %d)",
        n_tracks, total_gaps_found, total_gaps_filled,
        total_frames_filled, total_synth_rows, n_output_rows, n_input_rows,
    )

    return backfilled_df, stats


# ---------------------------------------------------------------------------
# Verification gate (standalone — run as:
#   python -m src.exp_det_track.postprocess.backfill_optflow)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    """
    Self-contained verification test for backfill_optflow.py.

    Uses a mock VideoCapture so the test runs without a real video file.

    Mock behaviour:
      - cap.read() returns synthetic frames where frame_b = np.roll(frame_a, 5, axis=1).
        This creates an exactly +5 px horizontal shift across the entire image, so
        Farneback will estimate dx ≈ 5, dy ≈ 0 everywhere.
      - cap.set() records the last-requested frame index.

    Test scenario:
      - 1-track DataFrame: frames 10, 14 (3-frame gap: frames 11, 12, 13)
      - last_known_frame = 10, next_known_frame = 14, gap_len = 3
      - max_gap_frames = 60 (gap_len=3 << 60, so gap is eligible)
      - Starting box at frame 10: x1=100, y1=200, x2=150, y2=300

    Expected:
      - 3 optflow synthetic rows (frames 11, 12, 13)
      - Each row: x1/x2 shifted approximately +5 px relative to the previous step
        (within ±2 px tolerance — Farneback is a dense estimator)
      - y1/y2 unchanged (dy = 0 in mock frames, within ±2 px)
      - Box width (50 px) and height (100 px) preserved
      - conf == conf of frame 10 row (= 0.75)
      - is_synthetic=True, box_source="optflow" for all 3 synthetic rows
      - Original rows: is_synthetic=False
      - Total rows = 2 (original) + 3 (optflow) = 5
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

    print("\n=== backfill_optflow.py Verification Gate ===\n")

    # -----------------------------------------------------------------------
    # Build synthetic frames with known +5 px horizontal shift
    # -----------------------------------------------------------------------
    # Use a 640x480 frame large enough to fully contain the test bounding box.
    # A checkerboard (20x20 px squares) gives real spatial structure that
    # Farneback can track: after np.roll(+5, axis=1) the squares shift right
    # by 5 px, and calcOpticalFlowFarneback recovers dx~=5 within tolerance.
    #
    # NOTE: A simple linear ramp (col * k) is NOT suitable because np.roll on
    # it only shifts pixel brightness uniformly — Farneback sees no spatial
    # structure displacement and returns ~0 flow.
    H_FRAME, W_FRAME = 480, 640

    # Build checkerboard: 20x20 px squares alternating 50 and 200 gray
    _base_pattern = np.zeros((H_FRAME, W_FRAME), dtype=np.uint8)
    for r in range(H_FRAME):
        for c in range(W_FRAME):
            _base_pattern[r, c] = 200 if (r // 20 + c // 20) % 2 == 0 else 50

    # frame_b = np.roll(frame_a, +5, axis=1) -> exactly +5 px right shift
    # Farneback on this checkerboard returns dx~=5, dy~=0 everywhere
    _frame_a_gray = _base_pattern
    _frame_b_gray = np.roll(_base_pattern, 5, axis=1)

    # -----------------------------------------------------------------------
    # Mock VideoCapture
    # -----------------------------------------------------------------------
    class MockVideoCapture:
        """Minimal cv2.VideoCapture mock that simulates +5 px/frame motion.

        For frame index f, returns np.roll(_base_pattern, 5*f, axis=1) as BGR.
        This means every consecutive pair (f, f+1) has exactly +5 px of right
        shift in the x direction, giving Farneback dx~=5, dy~=0 everywhere.

        Unlike an even/odd alternation (which would give +5 for even->odd pairs
        but -5 for odd->even pairs), this approach is monotonically increasing
        so ALL three gap steps (10->11, 11->12, 12->13) produce +5 flow.

        cap.set(CAP_PROP_POS_FRAMES, f) stores f.
        cap.read() returns the frame for stored f, then increments.
        """

        def __init__(self):
            self._current_frame_idx: int = 0
            self._is_open: bool = True

        def isOpened(self) -> bool:
            return self._is_open

        def set(self, prop_id: int, value: float) -> None:
            """Record the seeked frame index; ignore other props."""
            if prop_id == cv2.CAP_PROP_POS_FRAMES:
                self._current_frame_idx = int(value)

        def read(self):
            """Return BGR frame for current frame index; advance index."""
            # frame f = np.roll(base, 5*f, axis=1): each frame is shifted +5 px
            # more than the previous, so consecutive reads always differ by +5 px
            shift = (self._current_frame_idx * 5) % W_FRAME
            gray = np.roll(_base_pattern, shift, axis=1)
            # Convert grayscale to BGR to match cv2.VideoCapture.read() contract
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            # Advance so sequential reads without set() also work
            self._current_frame_idx += 1
            return True, bgr.copy()

        def get(self, prop_id: int) -> float:
            """Return sensible dummy values for queried properties."""
            _defaults = {
                cv2.CAP_PROP_FRAME_WIDTH : float(W_FRAME),
                cv2.CAP_PROP_FRAME_HEIGHT: float(H_FRAME),
                cv2.CAP_PROP_FPS         : 25.0,
                cv2.CAP_PROP_FRAME_COUNT : 300.0,
            }
            return _defaults.get(prop_id, 0.0)

        def release(self) -> None:
            self._is_open = False

    # -----------------------------------------------------------------------
    # Build synthetic test DataFrame (1 track, 3-frame gap)
    # -----------------------------------------------------------------------
    # Track 42: frames 10, 14  (gap = frames 11, 12, 13 -- 3 missing)
    TRACK_ID = 42
    FRAME_LAST = 10
    FRAME_NEXT = 14
    GAP_FRAMES = [11, 12, 13]

    # Starting box: width=50, height=100; placed so all coords are well within
    # the 640x480 frame (x1=100, y1=100, x2=150, y2=200).
    BOX_X1 = 100.0
    BOX_Y1 = 100.0
    BOX_X2 = 150.0
    BOX_Y2 = 200.0
    BOX_CONF = np.float32(0.75)

    test_df = pd.DataFrame([
        {
            "frame_id"  : FRAME_LAST,
            "track_id"  : TRACK_ID,
            "x1"        : np.float32(BOX_X1),
            "y1"        : np.float32(BOX_Y1),
            "x2"        : np.float32(BOX_X2),
            "y2"        : np.float32(BOX_Y2),
            "conf"      : BOX_CONF,
            "box_source": "original",
        },
        {
            "frame_id"  : FRAME_NEXT,
            "track_id"  : TRACK_ID,
            "x1"        : np.float32(BOX_X2 + 20.0),  # next known box is further right
            "y1"        : np.float32(BOX_Y1),
            "x2"        : np.float32(BOX_X2 + 70.0),
            "y2"        : np.float32(BOX_Y2),
            "conf"      : np.float32(0.80),
            "box_source": "original",
        },
    ])

    # -----------------------------------------------------------------------
    # Run optflow_fill_track() with mock cap
    # -----------------------------------------------------------------------
    mock_cap = MockVideoCapture()
    MAX_GAP = 60

    print("--- Test 1: optflow_fill_track() ---\n")

    try:
        result_df = optflow_fill_track(
            track_df       = test_df,
            cap            = mock_cap,
            max_gap_frames = MAX_GAP,
            frame_w        = W_FRAME,
            frame_h        = H_FRAME,
        )
        optflow_ok = True
    except Exception as exc:
        print(f"  [FAIL] optflow_fill_track() raised exception: {exc}")
        result_df = pd.DataFrame()
        optflow_ok = False

    check(optflow_ok, "optflow_fill_track() completed without exception")

    if optflow_ok:
        # Basic column existence
        check("is_synthetic" in result_df.columns, "is_synthetic column exists")
        check("box_source" in result_df.columns, "box_source column exists")

        # Row count: 2 original + 3 optflow = 5
        expected_total = 2 + len(GAP_FRAMES)
        check(
            len(result_df) == expected_total,
            f"Row count = {expected_total} (original=2, optflow={len(GAP_FRAMES)}) — got {len(result_df)}",
        )

        # Separate original vs synthetic rows
        orig_rows   = result_df[~result_df["is_synthetic"]]
        synth_rows  = result_df[result_df["is_synthetic"]]

        # Original rows
        check(
            len(orig_rows) == 2,
            f"Original rows = 2 — got {len(orig_rows)}",
        )
        check(
            (orig_rows["box_source"] == "original").all(),
            "Original rows have box_source='original'",
        )
        check(
            (~orig_rows["is_synthetic"]).all(),
            "Original rows have is_synthetic=False",
        )

        # Synthetic rows
        check(
            len(synth_rows) == len(GAP_FRAMES),
            f"Optflow rows = {len(GAP_FRAMES)} — got {len(synth_rows)}",
        )
        check(
            (synth_rows["box_source"] == "optflow").all(),
            "Optflow rows have box_source='optflow'",
        )
        check(
            synth_rows["is_synthetic"].all(),
            "Optflow rows have is_synthetic=True",
        )

        # No NaN values
        check(
            not result_df[["x1", "y1", "x2", "y2", "conf"]].isna().any().any(),
            "No NaN values in coordinate/conf columns",
        )

        # conf of synthetic rows == conf of last_known_frame box (constant)
        if len(synth_rows) > 0:
            check(
                (synth_rows["conf"] == BOX_CONF).all(),
                f"Optflow rows conf == {BOX_CONF} (last_known_frame conf)",
            )

        # Frame IDs of synthetic rows match the gap
        synth_frame_ids = sorted(synth_rows["frame_id"].tolist())
        check(
            synth_frame_ids == GAP_FRAMES,
            f"Synthetic frame_ids == {GAP_FRAMES} — got {synth_frame_ids}",
        )

        # Validate incremental warp: each optflow row should have x1/x2 shifted
        # approximately +5 px relative to the PREVIOUS step (within ±2 px tolerance).
        # Farneback on the np.roll(5) mock produces dx ≈ 5 everywhere.
        SHIFT_TOLERANCE_PX = 2.0
        BOX_WIDTH  = BOX_X2 - BOX_X1   # 50 px
        BOX_HEIGHT = BOX_Y2 - BOX_Y1   # 100 px

        synth_sorted = synth_rows.sort_values("frame_id").reset_index(drop=True)

        # Check first synthetic row relative to start box
        if len(synth_sorted) >= 1:
            row0 = synth_sorted.iloc[0]
            expected_x1_step1 = BOX_X1 + 5.0  # after 1 step of +5 px
            actual_x1_step1   = float(row0["x1"])
            check(
                abs(actual_x1_step1 - expected_x1_step1) <= SHIFT_TOLERANCE_PX,
                f"Frame 11 x1 ~= {expected_x1_step1:.1f} (+/-{SHIFT_TOLERANCE_PX}) - "
                f"got {actual_x1_step1:.2f}",
            )

        # Check that y1 is approximately unchanged (dy ≈ 0)
        if len(synth_sorted) >= 1:
            row0 = synth_sorted.iloc[0]
            actual_y1_step1 = float(row0["y1"])
            check(
                abs(actual_y1_step1 - BOX_Y1) <= SHIFT_TOLERANCE_PX,
                f"Frame 11 y1 ~= {BOX_Y1:.1f} (dy~=0, +/-{SHIFT_TOLERANCE_PX}) - "
                f"got {actual_y1_step1:.2f}",
            )

        # Check box width and height preserved for each synthetic row
        width_ok  = True
        height_ok = True
        for _, row in synth_sorted.iterrows():
            w = float(row["x2"]) - float(row["x1"])
            h = float(row["y2"]) - float(row["y1"])
            if abs(w - BOX_WIDTH) > SHIFT_TOLERANCE_PX:
                width_ok = False
            if abs(h - BOX_HEIGHT) > SHIFT_TOLERANCE_PX:
                height_ok = False

        check(
            width_ok,
            f"Box width preserved ~= {BOX_WIDTH:.1f} px (+/-{SHIFT_TOLERANCE_PX}) in all rows",
        )
        check(
            height_ok,
            f"Box height preserved ~= {BOX_HEIGHT:.1f} px (+/-{SHIFT_TOLERANCE_PX}) in all rows",
        )

        # Consecutive x1 increments ≈ +5 px each step
        if len(synth_sorted) >= 2:
            step_shifts = []
            prev_x1 = BOX_X1
            for _, row in synth_sorted.iterrows():
                shift = float(row["x1"]) - prev_x1
                step_shifts.append(shift)
                prev_x1 = float(row["x1"])

            all_close = all(
                abs(s - 5.0) <= SHIFT_TOLERANCE_PX
                for s in step_shifts
            )
            check(
                all_close,
                f"All per-step x1 shifts ~= +5 px (+/-{SHIFT_TOLERANCE_PX}): "
                f"{[f'{s:.2f}' for s in step_shifts]}",
            )

    # -----------------------------------------------------------------------
    # Test 2: run_optflow_backfill() API and stats_dict
    # -----------------------------------------------------------------------
    print("\n--- Test 2: run_optflow_backfill() stats_dict ---\n")

    # We need to patch cv2.VideoCapture so run_optflow_backfill uses our mock.
    # Use a class-level replace (lightweight, no unittest.mock needed).
    _original_VideoCapture = cv2.VideoCapture

    class _PatchedVideoCapture(MockVideoCapture):
        """Wraps MockVideoCapture to match cv2.VideoCapture constructor signature."""
        def __init__(self, path: str):
            super().__init__()  # ignore path — use mock frames

    cv2.VideoCapture = _PatchedVideoCapture  # type: ignore[misc]

    try:
        backfilled_df2, stats = run_optflow_backfill(
            df             = test_df,
            video_path     = "mock_video.mp4",  # path is irrelevant — mocked
            max_gap_frames = MAX_GAP,
        )
        run_ok = True
    except Exception as exc:
        print(f"  [FAIL] run_optflow_backfill() raised exception: {exc}")
        backfilled_df2 = pd.DataFrame()
        stats = {}
        run_ok = False
    finally:
        cv2.VideoCapture = _original_VideoCapture  # type: ignore[misc]  # restore

    check(run_ok, "run_optflow_backfill() completed without exception")

    if run_ok:
        # Stats dict keys
        required_stat_keys = {
            "n_tracks", "n_gaps_found", "n_gaps_filled",
            "n_frames_filled", "n_synthetic_rows",
        }
        check(
            required_stat_keys.issubset(set(stats.keys())),
            f"stats_dict has all required keys: {sorted(required_stat_keys)}",
        )

        # Stats values
        check(stats.get("n_tracks") == 1,
              f"stats['n_tracks'] == 1 — got {stats.get('n_tracks')}")
        check(stats.get("n_gaps_found") == 1,
              f"stats['n_gaps_found'] == 1 — got {stats.get('n_gaps_found')}")
        check(stats.get("n_gaps_filled") == 1,
              f"stats['n_gaps_filled'] == 1 — got {stats.get('n_gaps_filled')}")
        check(stats.get("n_frames_filled") == len(GAP_FRAMES),
              f"stats['n_frames_filled'] == {len(GAP_FRAMES)} — "
              f"got {stats.get('n_frames_filled')}")
        check(stats.get("n_synthetic_rows") == len(GAP_FRAMES),
              f"stats['n_synthetic_rows'] == {len(GAP_FRAMES)} — "
              f"got {stats.get('n_synthetic_rows')}")

        # Output schema columns present
        required_schema_cols = {
            "frame_id", "track_id", "x1", "y1", "x2", "y2",
            "conf", "box_source", "is_synthetic",
        }
        check(
            required_schema_cols.issubset(set(backfilled_df2.columns)),
            f"run_optflow_backfill() output has all schema columns: "
            f"{sorted(required_schema_cols)}",
        )

        # Output row count = input + synthetic
        expected_out = 2 + len(GAP_FRAMES)
        check(
            len(backfilled_df2) == expected_out,
            f"run_optflow_backfill() output rows = {expected_out} — "
            f"got {len(backfilled_df2)}",
        )

    # -----------------------------------------------------------------------
    # Summary
    # -----------------------------------------------------------------------
    n_pass = sum(1 for ok, _ in results if ok)
    n_fail = sum(1 for ok, _ in results if not ok)
    total  = len(results)

    print(f"\n=== Summary: {n_pass}/{total} PASSED, {n_fail} FAILED ===")

    if n_fail > 0:
        print("\nFailed assertions:")
        for ok, desc in results:
            if not ok:
                print(f"  [FAIL] {desc}")
        sys.exit(1)
    else:
        print("All assertions passed.")
        sys.exit(0)

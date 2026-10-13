"""
Debug script: diagnose WHY BoostTrack++ tracks break in the 10-20 frame range.

Distinguishes three competing hypotheses:
  H1 — Soft-BIoU inflation buffer is fixed, not age-scaled -> drift exceeds
       tolerance once it accumulates past a flat threshold.
  H2 — ROCM's velocity decay causes systematic UNDERSHOOT during occlusion
       for players moving at roughly constant speed/direction (the common
       case in grassroots football), as opposed to overshoot from bad
       extrapolation (the case ROCM is designed to prevent).
  H3 — det_thresh=0.20 filters out the low-confidence re-acquisition
       detection (partial box, motion blur) before it ever reaches the
       matcher, in which case neither Soft-BIoU nor ROCM ever get a chance
       to act and the real fix is on the detection side.

HOW IT WORKS
------------
Part A (run_break_audit): For every track that dies mid-clip, fits a simple
constant-velocity model from its last few observations (a cheap proxy for
what the Kalman filter's position prediction would be) and searches the
RAW pre-threshold detections (Stage 1, not Stage 2) for the best-IoU
candidate in a window after the death frame. Because it deliberately uses
Stage 1 (no conf filtering, no NMS) instead of Stage 2, it can see exactly
what det_thresh is throwing away. This splits H3 (no usable candidate /
candidate exists but fails det_thresh) from H1 (candidate exists, passes
det_thresh, but IoU vs. the Kalman-style prediction is too low).

Part B (velocity_bias_check): For tracks where BoxMOT's own internal
max_age logic already bridged a gap WITHOUT AFLink (i.e. same track_id
before and after a frame-id gap in the raw Stage 3 forward file), measures
whether the predicted position systematically lags the real recovery point
in the direction of travel. Consistent positive bias = undershoot = H2.
Consistent near-zero or mixed-direction error = drift is roughly
unbiased = points back toward H1 (buffer too tight) rather than H2.

ADJUST THE CONFIG BLOCK BELOW to match your actual file paths and column
names before running -- these are inferred from your pipeline doc and may
not match your schema exactly (e.g. if your Stage 1/3 parquet uses
different column names for box coordinates or track id).
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG -- adjust to match your actual file paths / column names
# ---------------------------------------------------------------------------
STAGE1_PATH = "pipeline/stage_1_detections.parquet"       # raw detections, ALL confidences
STAGE3_PATH = "pipeline/stage_3_tracks_forward.parquet"   # forward-pass tracks, pre-merge

FRAME_COL = "frame_id"
TRACK_COL = "track_id"
CONF_COL = "conf"
BOX_COLS = ("x1", "y1", "x2", "y2")

DET_THRESH = 0.20            # your current det_thresh value
LOOKAHEAD_FRAMES = 30         # how far past a track death to search for a candidate
MAX_SEARCH_RADIUS_PX = 250    # generous net around the predicted center
VIDEO_LAST_FRAME = 7499       # exclude the absolute clip-end frame from "deaths"
IOU_FLOOR_FOR_H1 = 0.10        # below this, treat as "drift too large" not "matcher quirk"


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def box_center(row):
    x1, y1, x2, y2 = (row[c] for c in BOX_COLS)
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def constant_velocity_predict(track_df, n_ahead):
    """Cheap proxy for a Kalman position prediction: fit a linear vx, vy from
    the track's last up-to-5 observations and project n_ahead frames out."""
    tail = track_df.sort_values(FRAME_COL).tail(5)
    x1c, y1c, x2c, y2c = BOX_COLS
    if len(tail) < 2:
        last = tail.iloc[-1]
        cx, cy = box_center(last)
        return cx, cy, last[x2c] - last[x1c], last[y2c] - last[y1c]

    cx_series = (tail[x1c] + tail[x2c]) / 2.0
    cy_series = (tail[y1c] + tail[y2c]) / 2.0
    frames = tail[FRAME_COL].values.astype(float)
    vx = np.polyfit(frames, cx_series, 1)[0]
    vy = np.polyfit(frames, cy_series, 1)[0]

    last = tail.iloc[-1]
    last_cx, last_cy = box_center(last)
    pred_cx = last_cx + vx * n_ahead
    pred_cy = last_cy + vy * n_ahead
    w = last[x2c] - last[x1c]
    h = last[y2c] - last[y1c]
    return pred_cx, pred_cy, w, h


def compute_iou(pred_cx, pred_cy, w, h, det_row):
    x1c, y1c, x2c, y2c = BOX_COLS
    px1, py1 = pred_cx - w / 2, pred_cy - h / 2
    px2, py2 = pred_cx + w / 2, pred_cy + h / 2
    ix1, iy1 = max(px1, det_row[x1c]), max(py1, det_row[y1c])
    ix2, iy2 = min(px2, det_row[x2c]), min(py2, det_row[y2c])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    pred_area = max(w * h, 1e-6)
    det_area = max((det_row[x2c] - det_row[x1c]) * (det_row[y2c] - det_row[y1c]), 1e-6)
    return inter / (pred_area + det_area - inter)


# ---------------------------------------------------------------------------
# Part A: does a candidate detection even exist, and does it pass det_thresh?
# ---------------------------------------------------------------------------
def find_track_deaths(tracks_df):
    last_frames = tracks_df.groupby(TRACK_COL)[FRAME_COL].max().reset_index()
    return last_frames[last_frames[FRAME_COL] < VIDEO_LAST_FRAME]


def hunt_for_candidate(raw_by_frame, frame_id, pred_cx, pred_cy, w, h):
    """Search ALL raw detections at this frame (no conf filtering) for the
    closest box to the prediction. Returns its conf, IoU vs. prediction,
    and whether it would have survived det_thresh -- the whole point is to
    see what gets discarded before reaching the tracker."""
    frame_dets = raw_by_frame.get(frame_id)
    if frame_dets is None or frame_dets.empty:
        return None
    x1c, y1c, x2c, y2c = BOX_COLS
    cx = (frame_dets[x1c] + frame_dets[x2c]) / 2.0
    cy = (frame_dets[y1c] + frame_dets[y2c]) / 2.0
    dist = np.sqrt((cx - pred_cx) ** 2 + (cy - pred_cy) ** 2)
    idx = dist.idxmin()
    if dist[idx] > MAX_SEARCH_RADIUS_PX:
        return None
    row = frame_dets.loc[idx]
    iou = compute_iou(pred_cx, pred_cy, w, h, row)
    return {
        "frame_id": frame_id,
        "conf": row[CONF_COL],
        "dist_px": dist[idx],
        "iou_vs_prediction": iou,
        "passed_det_thresh": row[CONF_COL] >= DET_THRESH,
    }


def classify_break(track_df, death_frame, raw_by_frame, lookahead=LOOKAHEAD_FRAMES):
    candidates = []
    for k in range(1, lookahead + 1):
        target_frame = death_frame + k
        pred_cx, pred_cy, w, h = constant_velocity_predict(track_df, k)
        cand = hunt_for_candidate(raw_by_frame, target_frame, pred_cx, pred_cy, w, h)
        if cand:
            candidates.append(cand)

    if not candidates:
        return "H3_NO_CANDIDATE_EVER", None  # not a matcher problem at all -- nothing was nearby

    best = max(candidates, key=lambda r: r["iou_vs_prediction"])
    if not best["passed_det_thresh"]:
        return "H3_FILTERED_BY_DET_THRESH", best
    if best["iou_vs_prediction"] < IOU_FLOOR_FOR_H1:
        return "H1_LOW_IOU_DESPITE_VALID_DETECTION", best  # drift/buffer issue
    return "UNRESOLVED_CHECK_MATCHER_COST_DIRECTLY", best  # candidate looked fine -- inspect cost fn


def run_break_audit(tracks_path=STAGE3_PATH, raw_path=STAGE1_PATH, sample_n=80, seed=0):
    tracks = pd.read_parquet(tracks_path)
    raw = pd.read_parquet(raw_path)

    # Pre-index raw detections by frame for fast repeated lookups -- Stage 1
    # files are large (every raw detection, every frame), so a full-table
    # filter per lookup will be painfully slow without this.
    raw_by_frame = {fid: df for fid, df in raw.groupby(FRAME_COL)}

    deaths = find_track_deaths(tracks)
    if len(deaths) > sample_n:
        deaths = deaths.sample(sample_n, random_state=seed)

    rows = []
    for _, d in deaths.iterrows():
        tid, death_frame = d[TRACK_COL], d[FRAME_COL]
        tdf = tracks[tracks[TRACK_COL] == tid]
        verdict, best = classify_break(tdf, death_frame, raw_by_frame)
        rows.append({
            "track_id": tid,
            "death_frame": death_frame,
            "verdict": verdict,
            "best_candidate_conf": best["conf"] if best else None,
            "best_candidate_iou": best["iou_vs_prediction"] if best else None,
        })

    out = pd.DataFrame(rows)
    print("\n=== Break classification (sample of %d dead tracks) ===" % len(out))
    print(out.verdict.value_counts())
    print("\nIf H3_FILTERED_BY_DET_THRESH dominates -> fix detection-side "
          "re-acquisition, not the tracker's matching cost.")
    print("If H1_LOW_IOU_DESPITE_VALID_DETECTION dominates -> the inflation "
          "buffer is too tight / not age-scaled.")
    print("If H3_NO_CANDIDATE_EVER dominates -> the player is genuinely "
          "fully occluded for longer than your lookahead window; this is "
          "an AFLink/backfill problem, not a per-frame matching problem.")
    return out


# ---------------------------------------------------------------------------
# Part B: does the Kalman-style prediction systematically lag (undershoot)
# the real recovery point in the direction of travel? (ROCM decay check)
# ---------------------------------------------------------------------------
def velocity_bias_check(tracks_path=STAGE3_PATH, min_gap=10, max_gap=40, min_speed_px=1.0):
    tracks = pd.read_parquet(tracks_path).sort_values([TRACK_COL, FRAME_COL])
    x1c, y1c, x2c, y2c = BOX_COLS
    biases = []

    for tid, g in tracks.groupby(TRACK_COL):
        g = g.reset_index(drop=True)
        frames = g[FRAME_COL].values
        gaps = np.diff(frames)
        gap_idxs = np.where((gaps >= min_gap) & (gaps <= max_gap))[0]

        for gi in gap_idxs:
            before = g.iloc[: gi + 1]
            after_row = g.iloc[gi + 1]
            gap_len = int(gaps[gi])

            tail = before.tail(5)
            if len(tail) < 2:
                continue

            cx_series = (tail[x1c] + tail[x2c]) / 2.0
            cy_series = (tail[y1c] + tail[y2c]) / 2.0
            vx = np.polyfit(tail[FRAME_COL], cx_series, 1)[0]
            vy = np.polyfit(tail[FRAME_COL], cy_series, 1)[0]
            speed = np.hypot(vx, vy)
            if speed < min_speed_px:
                continue  # only meaningful for players actually moving

            pred_cx, pred_cy, _, _ = constant_velocity_predict(before, gap_len)
            actual_cx, actual_cy = box_center(after_row)

            err_vec = np.array([actual_cx - pred_cx, actual_cy - pred_cy])
            dir_vec = np.array([vx, vy]) / speed
            along_motion_error = float(np.dot(err_vec, dir_vec))
            # positive = actual position is FURTHER along the motion vector
            # than predicted -> prediction undershot -> consistent with ROCM
            # decaying velocity too aggressively (H2).
            biases.append(along_motion_error)

    biases = np.array(biases)
    if len(biases) == 0:
        print("No qualifying internal gaps found in this gap-length range / speed floor.")
        return biases

    print(f"\n=== Velocity bias check (n={len(biases)} bridged internal gaps) ===")
    print(f"mean along-motion error: {biases.mean():+.2f}px  "
          f"(positive = undershoot, negative = overshoot)")
    print(f"undershoot rate: {(biases > 0).mean():.1%}")
    print(f"median |error|: {np.median(np.abs(biases)):.2f}px")
    print("\nIf undershoot rate is well above 50% with a positive mean -> "
          "supports H2 (ROCM velocity decay too aggressive for constant-"
          "direction runs). If roughly symmetric around zero -> drift is "
          "unbiased, which points back to H1 (buffer too tight) instead.")
    return biases


if __name__ == "__main__":
    print("Part A: candidate-detection audit (splits H3 from H1)")
    audit_df = run_break_audit()
    audit_df.to_csv("break_audit_results.csv", index=False)
    print("\nSaved per-track verdicts to break_audit_results.csv")

    print("\n" + "=" * 70)
    print("Part B: velocity bias audit (tests H2)")
    velocity_bias_check()

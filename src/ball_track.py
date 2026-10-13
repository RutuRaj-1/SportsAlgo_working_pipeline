# src/ball_track.py
import os
import json
import math
from pathlib import Path
import pandas as pd
import cv2

from src.config import (
    FPS_OVERRIDE,
    VIDEO_PATH,
    BALL_DETECTIONS_JSONL,
    BALL_TRACK_PARQUET_PATH,
    BALL_TRACK_DEBUG_DIR,
    BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES,
    BALL_MIN_AREA,
    BALL_MAX_AREA,
    BALL_MAX_JUMP_PX,
    BALL_MAX_GAP_FRAMES,
    BALL_REACQUIRE_AFTER
)

def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 25.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        return 25.0
    return float(fps)

def load_ball_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"Empty ball jsonl: {path}")

    df["frame_id"] = df["frame_id"].astype(int)
    df = df.sort_values("frame_id").reset_index(drop=True)

    # Ensure bbox columns exist
    for c in ["x1", "y1", "x2", "y2"]:
        if c not in df.columns:
            raise ValueError(f"ball detections missing column: {c}")

    # area for filtering
    df["area"] = (df["x2"] - df["x1"]).clip(lower=0) * (df["y2"] - df["y1"]).clip(lower=0)

    # Robust: compute cx/cy if missing
    if "cx" not in df.columns:
        df["cx"] = (df["x1"] + df["x2"]) / 2.0
    if "cy" not in df.columns:
        df["cy"] = (df["y1"] + df["y2"]) / 2.0

    return df

def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def run_ball_tracking():
    assert os.path.exists(BALL_DETECTIONS_JSONL), f"Missing: {BALL_DETECTIONS_JSONL}"

    fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)

    det = load_ball_jsonl(BALL_DETECTIONS_JSONL)

    # 1) Basic area filter
    det = det[(det["area"] >= BALL_MIN_AREA) & (det["area"] <= BALL_MAX_AREA)].copy()
    det = det.sort_values("frame_id").reset_index(drop=True)

    print(f"[INFO] Detections after area filter: {len(det):,}")

    det_by_frame = {int(r.frame_id): r for r in det.itertuples(index=False)}

    start_f = int(det["frame_id"].min())
    end_f = int(det["frame_id"].max())

    track = []
    last_meas = None
    last_meas_frame = None
    vx = 0.0
    vy = 0.0

    for f in range(start_f, end_f + 1):
        r = det_by_frame.get(f, None)

        if r is not None:
            meas = (float(r.cx), float(r.cy))

            if last_meas is None:
                last_meas = meas
                last_meas_frame = f
                vx, vy = 0.0, 0.0
                track.append({
                    "frame_id": f,
                    "timestamp_s": f / fps,
                    "cx": meas[0],
                    "cy": meas[1],
                    "conf": float(r.conf) if hasattr(r, "conf") and r.conf is not None else None,
                    "status": "measured",
                })
                continue

            gap_since_meas = f - last_meas_frame
            dt = max(1, gap_since_meas)

            if gap_since_meas >= BALL_REACQUIRE_AFTER:
                vx, vy = 0.0, 0.0
                last_meas = meas
                last_meas_frame = f
                track.append({
                    "frame_id": f,
                    "timestamp_s": f / fps,
                    "cx": meas[0],
                    "cy": meas[1],
                    "conf": float(r.conf) if hasattr(r, "conf") and r.conf is not None else None,
                    "status": "measured_reacquired",
                })
            else:
                jump = dist(meas, last_meas)
                pred = (last_meas[0] + vx * dt, last_meas[1] + vy * dt)
                pred_jump = dist(meas, pred)

                if jump <= BALL_MAX_JUMP_PX or pred_jump <= BALL_MAX_JUMP_PX:
                    vx = (meas[0] - last_meas[0]) / dt
                    vy = (meas[1] - last_meas[1]) / dt
                    last_meas = meas
                    last_meas_frame = f
                    track.append({
                        "frame_id": f,
                        "timestamp_s": f / fps,
                        "cx": meas[0],
                        "cy": meas[1],
                        "conf": float(r.conf) if hasattr(r, "conf") and r.conf is not None else None,
                        "status": "measured",
                    })
                else:
                    if gap_since_meas <= BALL_MAX_GAP_FRAMES:
                        pred2 = (last_meas[0] + vx * gap_since_meas, last_meas[1] + vy * gap_since_meas)
                        track.append({
                            "frame_id": f,
                            "timestamp_s": f / fps,
                            "cx": pred2[0],
                            "cy": pred2[1],
                            "conf": None,
                            "status": "predicted_reject_meas",
                        })
                    else:
                        track.append({
                            "frame_id": f,
                            "timestamp_s": f / fps,
                            "cx": None,
                            "cy": None,
                            "conf": None,
                            "status": "missing",
                        })
        else:
            if last_meas is None:
                track.append({
                    "frame_id": f,
                    "timestamp_s": f / fps,
                    "cx": None,
                    "cy": None,
                    "conf": None,
                    "status": "missing",
                })
            else:
                gap = f - last_meas_frame
                if gap <= BALL_MAX_GAP_FRAMES:
                    pred = (last_meas[0] + vx * gap, last_meas[1] + vy * gap)
                    track.append({
                        "frame_id": f,
                        "timestamp_s": f / fps,
                        "cx": pred[0],
                        "cy": pred[1],
                        "conf": None,
                        "status": "predicted",
                    })
                else:
                    track.append({
                        "frame_id": f,
                        "timestamp_s": f / fps,
                        "cx": None,
                        "cy": None,
                        "conf": None,
                        "status": "missing",
                    })

    df = pd.DataFrame(track)

    Path(BALL_TRACK_PARQUET_PATH).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(BALL_TRACK_PARQUET_PATH, index=False)
    print(f"[OK] Wrote {len(df):,} rows → {BALL_TRACK_PARQUET_PATH}")
    print(df["status"].value_counts())

if __name__ == "__main__":
    run_ball_tracking()

# # src/ball_track.py
# import os
# import json
# import math
# import pandas as pd

# from src.config import (
#     FPS_OVERRIDE,
#     VIDEO_PATH,
#     BALL_DETECTIONS_JSONL,
#     BALL_TRACK_PARQUET_PATH,
#     BALL_TRACK_DEBUG_DIR,
#     BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES,
#     BALL_MIN_AREA,
#     BALL_MAX_AREA,
#     BALL_MAX_JUMP_PX,
#     BALL_MAX_GAP_FRAMES,
#     BALL_REACQUIRE_AFTER
# )

# import cv2

# def get_video_fps(video_path: str) -> float:
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         return 25.0
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     cap.release()
#     if fps is None or fps <= 0:
#         return 25.0
#     return float(fps)

# def load_ball_jsonl(path: str) -> pd.DataFrame:
#     rows = []
#     with open(path, "r") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             rows.append(json.loads(line))
#     df = pd.DataFrame(rows)
#     df["frame_id"] = df["frame_id"].astype(int)
#     df = df.sort_values("frame_id").reset_index(drop=True)
#     # area for filtering
#     df["area"] = (df["x2"] - df["x1"]).clip(lower=0) * (df["y2"] - df["y1"]).clip(lower=0)
#     return df

# def dist(a, b):
#     return math.hypot(a[0] - b[0], a[1] - b[1])

# def run_ball_tracking():
#     assert os.path.exists(BALL_DETECTIONS_JSONL), f"Missing: {BALL_DETECTIONS_JSONL}"

#     fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)

#     det = load_ball_jsonl(BALL_DETECTIONS_JSONL)

#     # 1) Basic area filter (kills posters)
#     det = det[(det["area"] >= BALL_MIN_AREA) & (det["area"] <= BALL_MAX_AREA)].copy()
#     det = det.sort_values("frame_id").reset_index(drop=True)

#     print(f"[INFO] Detections after area filter: {len(det):,}")

#     # Build a dict: frame_id -> detection row (we assume one per frame in JSONL)
#     det_by_frame = {int(r.frame_id): r for r in det.itertuples(index=False)}

#     # Determine full frame range from video length (optional) or detection bounds
#     # We'll use detection bounds for now (safe).
#     start_f = int(det["frame_id"].min())
#     end_f = int(det["frame_id"].max())
#     total_frames = end_f - start_f + 1

#     track = []
#     last_meas = None
#     last_meas_frame = None
#     vx = 0.0
#     vy = 0.0

#     for f in range(start_f, end_f + 1):
#         r = det_by_frame.get(f, None)

#         if r is not None:
#             # Measurement candidate
#             meas = (float(r.cx), float(r.cy))

#             if last_meas is None:
#                 # First measurement accepted
#                 last_meas = meas
#                 last_meas_frame = f
#                 vx, vy = 0.0, 0.0
#                 track.append({
#                     "frame_id": f,
#                     "timestamp_s": f / fps,
#                     "cx": meas[0],
#                     "cy": meas[1],
#                     "conf": float(r.conf),
#                     "status": "measured",
#                 })
#                 continue

#             # Gate by max jump
#             gap_since_meas = f - last_meas_frame
#             dt = max(1, gap_since_meas)

#             # If we've been missing too long, allow reacquisition
#             if gap_since_meas >= BALL_REACQUIRE_AFTER:
#                 vx, vy = 0.0, 0.0
#                 last_meas = meas
#                 last_meas_frame = f
#                 track.append({
#                     "frame_id": f,
#                     "timestamp_s": f / fps,
#                     "cx": meas[0],
#                     "cy": meas[1],
#                     "conf": float(r.conf),
#                     "status": "measured_reacquired",
#                 })
#             else:
#                 # Normal gating when we are "locked on"
#                 jump = dist(meas, last_meas)
#                 pred = (last_meas[0] + vx * dt, last_meas[1] + vy * dt)
#                 pred_jump = dist(meas, pred)

#                 if jump <= BALL_MAX_JUMP_PX or pred_jump <= BALL_MAX_JUMP_PX:
#                     vx = (meas[0] - last_meas[0]) / dt
#                     vy = (meas[1] - last_meas[1]) / dt
#                     last_meas = meas
#                     last_meas_frame = f
#                     track.append({
#                         "frame_id": f,
#                         "timestamp_s": f / fps,
#                         "cx": meas[0],
#                         "cy": meas[1],
#                         "conf": float(r.conf),
#                         "status": "measured",
#                     })
#                 else:
#                     # Reject this measurement (likely wrong)
#                     if gap_since_meas <= BALL_MAX_GAP_FRAMES:
#                         pred2 = (last_meas[0] + vx * gap_since_meas, last_meas[1] + vy * gap_since_meas)
#                         track.append({
#                             "frame_id": f,
#                             "timestamp_s": f / fps,
#                             "cx": pred2[0],
#                             "cy": pred2[1],
#                             "conf": None,
#                             "status": "predicted_reject_meas",
#                         })
#                     else:
#                         track.append({
#                             "frame_id": f,
#                             "timestamp_s": f / fps,
#                             "cx": None,
#                             "cy": None,
#                             "conf": None,
#                             "status": "missing",
#                         })


#         else:
#             # No measurement this frame → predict short gaps
#             if last_meas is None:
#                 track.append({
#                     "frame_id": f,
#                     "timestamp_s": f / fps,
#                     "cx": None,
#                     "cy": None,
#                     "conf": None,
#                     "status": "missing",
#                 })
#             else:
#                 gap = f - last_meas_frame
#                 if gap <= BALL_MAX_GAP_FRAMES:
#                     pred = (last_meas[0] + vx * gap, last_meas[1] + vy * gap)
#                     track.append({
#                         "frame_id": f,
#                         "timestamp_s": f / fps,
#                         "cx": pred[0],
#                         "cy": pred[1],
#                         "conf": None,
#                         "status": "predicted",
#                     })
#                 else:
#                     track.append({
#                         "frame_id": f,
#                         "timestamp_s": f / fps,
#                         "cx": None,
#                         "cy": None,
#                         "conf": None,
#                         "status": "missing",
#                     })

#     df = pd.DataFrame(track)

#     # Save track parquet
#     os.makedirs(os.path.dirname(BALL_TRACK_PARQUET_PATH), exist_ok=True)
#     df.to_parquet(BALL_TRACK_PARQUET_PATH, index=False)
#     print(f"[OK] Wrote {len(df):,} rows → {BALL_TRACK_PARQUET_PATH}")

#     # Simple stats
#     print(df["status"].value_counts())

# if __name__ == "__main__":
#     run_ball_tracking()


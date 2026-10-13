# src/export.py
import os
import json
import cv2
from pathlib import Path
import pandas as pd
from src.config import (
    VIDEO_PATH,
    TRACKS_JSONL_PATH,
    PLAYERS_PARQUET_PATH,
    FRAMES_PARQUET_PATH,
    FPS_OVERRIDE,
)

def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video to read FPS: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        raise RuntimeError(f"Invalid FPS read from video: {fps}")
    return float(fps)

def load_tracks_jsonl(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Tracks JSONL not found: {path}")

    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        raise RuntimeError(f"No rows found in tracks JSONL: {path}")

    df = pd.DataFrame(rows)
    df["frame_id"] = df["frame_id"].astype(int)
    df["track_id"] = df["track_id"].astype(int)

    required = ["x1", "y1", "x2", "y2"]
    for c in required:
        if c not in df.columns:
            raise RuntimeError(f"Missing column '{c}' in tracks JSONL")

    for c in ["x1", "y1", "x2", "y2"]:
        df[c] = df[c].astype(float)

    if "conf" in df.columns:
        df["conf"] = df["conf"].astype(float)

    return df

def build_players_table(tracks_df: pd.DataFrame, fps: float) -> pd.DataFrame:
    df = tracks_df.copy()

    df["w"] = (df["x2"] - df["x1"]).clip(lower=0)
    df["h"] = (df["y2"] - df["y1"]).clip(lower=0)
    df["cx"] = df["x1"] + df["w"] / 2.0
    df["cy"] = df["y1"] + df["h"] / 2.0
    df["area"] = df["w"] * df["h"]

    df["timestamp_s"] = df["frame_id"] / float(fps)

    df = df.sort_values(["frame_id", "track_id"]).reset_index(drop=True)

    cols = [
        "frame_id",
        "timestamp_s",
        "track_id",
        "x1", "y1", "x2", "y2",
        "cx", "cy", "w", "h", "area",
    ]
    if "conf" in df.columns:
        cols.append("conf")

    return df[cols]

def build_frames_table(players_df: pd.DataFrame) -> pd.DataFrame:
    frames = (
        players_df.groupby("frame_id")
        .agg(
            timestamp_s=("timestamp_s", "first"),
            n_players=("track_id", "nunique"),
            n_detections=("track_id", "size"),
        )
        .reset_index()
        .sort_values("frame_id")
        .reset_index(drop=True)
    )
    return frames

def save_parquet(df: pd.DataFrame, path: str):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"[OK] Wrote {len(df):,} rows → {path}")

def run_export():
    fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
    print(f"[INFO] Using FPS = {fps}")

    tracks_df = load_tracks_jsonl(TRACKS_JSONL_PATH)
    print(f"[INFO] Loaded {len(tracks_df):,} track rows")

    n_before = len(tracks_df)
    tracks_df = tracks_df[tracks_df["track_id"] >= 0].reset_index(drop=True)
    n_after = len(tracks_df)
    print(f"[CLEANUP] Dropped {n_before - n_after} rows with track_id == -1")

    players_df = build_players_table(tracks_df, fps)
    save_parquet(players_df, PLAYERS_PARQUET_PATH)

    frames_df = build_frames_table(players_df)
    save_parquet(frames_df, FRAMES_PARQUET_PATH)

    print("[SANITY] players.parquet unique track_ids:", players_df["track_id"].nunique())
    print("[SANITY] frame range:", players_df["frame_id"].min(), "→", players_df["frame_id"].max())
    print("[SANITY] avg detections/frame:", players_df.groupby("frame_id").size().mean())

if __name__ == "__main__":
    run_export()

# # src/export.py
# import os
# import json
# import cv2
# import pandas as pd
# from src.config import (
#     VIDEO_PATH,
#     TRACKS_JSONL_PATH,
#     PLAYERS_PARQUET_PATH,
#     FRAMES_PARQUET_PATH,
#     FPS_OVERRIDE,
# )

# def get_video_fps(video_path: str) -> float:
#     cap = cv2.VideoCapture(video_path)
#     if not cap.isOpened():
#         raise RuntimeError(f"Could not open video to read FPS: {video_path}")
#     fps = cap.get(cv2.CAP_PROP_FPS)
#     cap.release()
#     if fps is None or fps <= 0:
#         raise RuntimeError(f"Invalid FPS read from video: {fps}")
#     return float(fps)

# def load_tracks_jsonl(path: str) -> pd.DataFrame:
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Tracks JSONL not found: {path}")

#     rows = []
#     with open(path, "r") as f:
#         for line in f:
#             line = line.strip()
#             if not line:
#                 continue
#             rows.append(json.loads(line))

#     if not rows:
#         raise RuntimeError(f"No rows found in tracks JSONL: {path}")

#     df = pd.DataFrame(rows)

#     # Basic type normalization
#     df["frame_id"] = df["frame_id"].astype(int)
#     df["track_id"] = df["track_id"].astype(int)

#     # Ensure bbox columns exist
#     required = ["x1", "y1", "x2", "y2"]
#     for c in required:
#         if c not in df.columns:
#             raise RuntimeError(f"Missing column '{c}' in tracks JSONL")

#     # Float conversion
#     for c in ["x1", "y1", "x2", "y2"]:
#         df[c] = df[c].astype(float)

#     if "conf" in df.columns:
#         df["conf"] = df["conf"].astype(float)

#     return df

# def build_players_table(tracks_df: pd.DataFrame, fps: float) -> pd.DataFrame:
#     df = tracks_df.copy()

#     # Derived geometry
#     df["w"] = (df["x2"] - df["x1"]).clip(lower=0)
#     df["h"] = (df["y2"] - df["y1"]).clip(lower=0)
#     df["cx"] = df["x1"] + df["w"] / 2.0
#     df["cy"] = df["y1"] + df["h"] / 2.0
#     df["area"] = df["w"] * df["h"]

#     # Timestamp in seconds
#     df["timestamp_s"] = df["frame_id"] / float(fps)

#     # Ordering for faster downstream work
#     df = df.sort_values(["frame_id", "track_id"]).reset_index(drop=True)

#     # Column order (nice to keep stable)
#     cols = [
#         "frame_id",
#         "timestamp_s",
#         "track_id",
#         "x1", "y1", "x2", "y2",
#         "cx", "cy", "w", "h", "area",
#     ]
#     if "conf" in df.columns:
#         cols.append("conf")

#     return df[cols]

# def build_frames_table(players_df: pd.DataFrame) -> pd.DataFrame:
#     # One row per frame with count of detections
#     frames = (
#         players_df.groupby("frame_id")
#         .agg(
#             timestamp_s=("timestamp_s", "first"),
#             n_players=("track_id", "nunique"),
#             n_detections=("track_id", "size"),
#         )
#         .reset_index()
#         .sort_values("frame_id")
#         .reset_index(drop=True)
#     )
#     return frames

# def save_parquet(df: pd.DataFrame, path: str):
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     df.to_parquet(path, index=False)
#     print(f"[OK] Wrote {len(df):,} rows → {path}")

# def run_export():
#     fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
#     print(f"[INFO] Using FPS = {fps}")

#     tracks_df = load_tracks_jsonl(TRACKS_JSONL_PATH)
#     print(f"[INFO] Loaded {len(tracks_df):,} track rows")
#     n_before = len(tracks_df)
#     tracks_df = tracks_df[tracks_df["track_id"] >= 0].reset_index(drop=True)
#     n_after = len(tracks_df)

#     print(f"[CLEANUP] Dropped {n_before - n_after} rows with track_id == -1")

#     players_df = build_players_table(tracks_df, fps)
#     save_parquet(players_df, PLAYERS_PARQUET_PATH)

#     frames_df = build_frames_table(players_df)
#     save_parquet(frames_df, FRAMES_PARQUET_PATH)

#     # Quick sanity prints
#     print("[SANITY] players.parquet unique track_ids:", players_df["track_id"].nunique())
#     print("[SANITY] frame range:", players_df["frame_id"].min(), "→", players_df["frame_id"].max())
#     print("[SANITY] avg detections/frame:", players_df.groupby("frame_id").size().mean())

# if __name__ == "__main__":
#     run_export()

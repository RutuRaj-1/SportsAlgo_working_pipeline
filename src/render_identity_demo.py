from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sqlalchemy import create_engine


MATCH_ID = os.getenv("MATCH_ID", "match_001")
VIDEO_PATH = os.getenv("VIDEO_PATH", "data/raw/input.mp4")

PLAYERS_PARQUET_PATH = os.getenv(
    "PLAYERS_PARQUET_PATH",
    os.getenv("PLAYERS_PARQUET", "data/processed/players.parquet"),
)

IDENTITY_OUTPUT_PATH = os.getenv(
    "IDENTITY_OUTPUT_PATH",
    f"data/processed/identity_{MATCH_ID}.parquet",
)

OUTPUT_VIDEO_PATH = os.getenv(
    "IDENTITY_DEMO_VIDEO_PATH",
    f"data/processed/demo_identity_{MATCH_ID}.mp4",
)

DB_URL = os.getenv("DB_URL", "")

# Since you are rendering from a 5-min CLIP made from the full match,
# FRAME_OFFSET should be the original full-match frame where the clip starts.
FRAME_OFFSET = int(os.getenv("FRAME_OFFSET", "0"))

FPS_OVERRIDE = os.getenv("FPS")
DEMO_DURATION_SEC = float(os.getenv("DEMO_DURATION_SEC", "300"))

DRAW_UNMATCHED = os.getenv("DRAW_UNMATCHED", "0") == "1"
SHOW_TRACK_ID = os.getenv("SHOW_TRACK_ID", "0") == "1"
BOX_THICKNESS = int(os.getenv("DEMO_BOX_THICKNESS", "2"))
FONT_SCALE = float(os.getenv("DEMO_FONT_SCALE", "0.7"))


def load_players_boxes(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"players parquet not found: {path}")

    df = pd.read_parquet(path).copy()
    required = {"frame_id", "track_id", "x1", "y1", "x2", "y2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"players parquet missing columns: {missing}")

    df["frame_id"] = df["frame_id"].astype(int)
    df["track_id"] = df["track_id"].astype(int)
    return df


def load_identity_map(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"[WARN] identity parquet not found: {path}")
        return pd.DataFrame(columns=["track_id", "player_id", "score"])

    df = pd.read_parquet(path).copy()
    if df.empty:
        print("[WARN] identity parquet is empty")
        return pd.DataFrame(columns=["track_id", "player_id", "score"])

    required = {"track_id", "player_id"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"identity parquet missing columns: {missing}")

    if "score" not in df.columns:
        df["score"] = np.nan

    df["track_id"] = df["track_id"].astype(int)
    df["player_id"] = df["player_id"].astype(int)
    return df[["track_id", "player_id", "score"]].drop_duplicates("track_id")


def load_player_names_from_postgres(db_url: str) -> pd.DataFrame:
    if not db_url:
        print("[WARN] DB_URL not set. Names will not be loaded from Postgres.")
        return pd.DataFrame(columns=["player_id", "name"])

    engine = create_engine(db_url, pool_pre_ping=True)
    query = """
        SELECT player_id, name
        FROM players
    """
    df = pd.read_sql(query, engine)
    if df.empty:
        print("[WARN] players table returned no rows")
        return pd.DataFrame(columns=["player_id", "name"])

    df["player_id"] = df["player_id"].astype(int)
    if "name" not in df.columns:
        df["name"] = None
    return df[["player_id", "name"]].drop_duplicates("player_id")


def get_video_fps(video_path: str) -> float:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        return 25.0
    return float(fps)


def make_label(name: str | None, track_id: int) -> str:
    if name and str(name).strip():
        return f"{name} | T{track_id}" if SHOW_TRACK_ID else str(name)
    return f"T{track_id}"


def color_for_track(track_id: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(track_id)
    c = rng.integers(64, 255, size=3).tolist()
    return int(c[0]), int(c[1]), int(c[2])


def draw_label_box(frame, x1, y1, text, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, FONT_SCALE, 2)

    y_top = max(0, y1 - th - baseline - 8)
    x_right = min(frame.shape[1] - 1, x1 + tw + 10)

    cv2.rectangle(frame, (x1, y_top), (x_right, y1), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 5, y1 - 6),
        font,
        FONT_SCALE,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
    num_frames = int(round(DEMO_DURATION_SEC * fps))
    clip_start_frame = 0
    clip_end_frame = num_frames - 1

    print(f"[INFO] VIDEO_PATH={VIDEO_PATH}")
    print(f"[INFO] FPS={fps}")
    print(f"[INFO] clip frames = {clip_start_frame} -> {clip_end_frame}")
    print(f"[INFO] FRAME_OFFSET={FRAME_OFFSET}")

    players_df = load_players_boxes(PLAYERS_PARQUET_PATH)
    ident_df = load_identity_map(IDENTITY_OUTPUT_PATH)
    names_df = load_player_names_from_postgres(DB_URL)

    matched = ident_df.merge(names_df, on="player_id", how="left")
    matched_tracks = set(matched["track_id"].astype(int).tolist())

    track_to_name = {
        int(r.track_id): (None if pd.isna(r.name) else str(r.name))
        for r in matched.itertuples(index=False)
    }

    print(f"[INFO] matched tracks count = {len(matched_tracks)}")
    print(f"[INFO] matched tracks = {sorted(matched_tracks)}")

    # Important: the clip frame 0 corresponds to full-match frame FRAME_OFFSET
    orig_start = FRAME_OFFSET
    orig_end = FRAME_OFFSET + clip_end_frame

    debug_df = players_df[
        (players_df["frame_id"] >= orig_start) &
        (players_df["frame_id"] <= orig_end)
    ].copy()

    print(f"[INFO] rows in selected frame range = {len(debug_df):,}")
    if debug_df.empty:
        print("[ERROR] No tracking rows found in the selected frame range. FRAME_OFFSET is wrong.")
        return

    by_frame = {
        int(fid): g.copy()
        for fid, g in debug_df.groupby("frame_id")
    }

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    ok, probe = cap.read()
    if not ok:
        raise RuntimeError("Could not read first frame from clip")
    H, W = probe.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    out_path = Path(OUTPUT_VIDEO_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    clip_frame_id = 0
    written = 0

    while clip_frame_id <= clip_end_frame:
        ok, frame = cap.read()
        if not ok:
            break

        orig_frame_id = clip_frame_id + FRAME_OFFSET
        rows = by_frame.get(orig_frame_id)

        if rows is not None and not rows.empty:
            for r in rows.itertuples(index=False):
                track_id = int(r.track_id)
                x1 = int(round(r.x1))
                y1 = int(round(r.y1))
                x2 = int(round(r.x2))
                y2 = int(round(r.y2))

                if track_id in matched_tracks:
                    name = track_to_name.get(track_id)
                    color = color_for_track(track_id)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, BOX_THICKNESS)
                    draw_label_box(frame, x1, y1, make_label(name, track_id), color)
                elif DRAW_UNMATCHED:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 140, 140), 1)

        writer.write(frame)
        written += 1
        clip_frame_id += 1

        if written % 300 == 0:
            print(f"[INFO] wrote {written} frames")

    cap.release()
    writer.release()

    print(f"[OK] wrote demo video -> {OUTPUT_VIDEO_PATH}")
    print(f"[INFO] total frames written = {written}")


if __name__ == "__main__":
    main()
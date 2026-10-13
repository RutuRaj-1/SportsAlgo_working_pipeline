import os
import json
from pathlib import Path

import cv2
import pandas as pd

from src.config import VIDEO_PATH, TRACKS_OUTPUT_PATH


PLAYER_OVERLAY_OUTPUT_PATH = os.getenv(
    "PLAYER_OVERLAY_OUTPUT_PATH",
    "data/processed/player_track_overlay.mp4"
)

PLAYER_RENDER_SHOW_TRACK_ID = os.getenv("PLAYER_RENDER_SHOW_TRACK_ID", "1") in ["1", "true", "True", "yes", "YES"]
PLAYER_RENDER_BOX_THICKNESS = int(os.getenv("PLAYER_RENDER_BOX_THICKNESS", "2"))
PLAYER_RENDER_FONT_SCALE = float(os.getenv("PLAYER_RENDER_FONT_SCALE", "0.6"))
PLAYER_RENDER_TEXT_THICKNESS = int(os.getenv("PLAYER_RENDER_TEXT_THICKNESS", "2"))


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

    required = ["frame_id", "track_id", "x1", "y1", "x2", "y2"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Tracks JSONL missing columns: {missing}")

    df["frame_id"] = df["frame_id"].astype(int)
    df["track_id"] = df["track_id"].astype(int)
    df["x1"] = df["x1"].astype(float)
    df["y1"] = df["y1"].astype(float)
    df["x2"] = df["x2"].astype(float)
    df["y2"] = df["y2"].astype(float)

    if "conf" in df.columns:
        df["conf"] = pd.to_numeric(df["conf"], errors="coerce")

    return df


def render_player_track():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")

    df = load_tracks_jsonl(TRACKS_OUTPUT_PATH)
    df = df.sort_values(["frame_id", "track_id"]).reset_index(drop=True)

    by_frame = {
        int(frame_id): group.to_dict("records")
        for frame_id, group in df.groupby("frame_id")
    }

    Path(PLAYER_OVERLAY_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        PLAYER_OVERLAY_OUTPUT_PATH,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for: {PLAYER_OVERLAY_OUTPUT_PATH}")

    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rows = by_frame.get(frame_idx, [])

        for r in rows:
            x1 = int(round(r["x1"]))
            y1 = int(round(r["y1"]))
            x2 = int(round(r["x2"]))
            y2 = int(round(r["y2"]))
            track_id = int(r["track_id"])

            # Green for valid track ids, red for unassigned (-1)
            color = (0, 255, 0) if track_id >= 0 else (0, 0, 255)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                PLAYER_RENDER_BOX_THICKNESS
            )

            if PLAYER_RENDER_SHOW_TRACK_ID:
                label = f"id:{track_id}"
                if "conf" in r and r["conf"] is not None and not pd.isna(r["conf"]):
                    label += f" {float(r['conf']):.2f}"

                text_y = y1 - 8
                if text_y < 20:
                    text_y = y1 + 20

                cv2.putText(
                    frame,
                    label,
                    (x1, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    PLAYER_RENDER_FONT_SCALE,
                    color,
                    PLAYER_RENDER_TEXT_THICKNESS,
                    cv2.LINE_AA,
                )

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    print(f"[OK] Wrote player overlay video -> {PLAYER_OVERLAY_OUTPUT_PATH}")


if __name__ == "__main__":
    render_player_track()
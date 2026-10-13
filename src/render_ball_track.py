# src/render_ball_track.py
import os
import cv2
import pandas as pd

from src.config import (
    VIDEO_PATH,
    BALL_TRACK_PARQUET_PATH,
    BALL_TRACK_DEBUG_DIR,
    BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES,
)

def render_ball_track():
    os.makedirs(BALL_TRACK_DEBUG_DIR, exist_ok=True)

    df = pd.read_parquet(BALL_TRACK_PARQUET_PATH)
    df = df.sort_values("frame_id").reset_index(drop=True)

    # Build quick lookup: frame_id -> row
    by_frame = {int(r.frame_id): r for r in df.itertuples(index=False)}

    cap = cv2.VideoCapture(VIDEO_PATH)
    assert cap.isOpened(), f"Video not opening: {VIDEO_PATH}"

    # Optional: write an MP4 video with overlay
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path = os.path.join(BALL_TRACK_DEBUG_DIR, "ball_track_overlay.mp4")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        r = by_frame.get(frame_idx, None)

        # ✅ Only draw if cx, cy are not NaN
        if r is not None and pd.notna(r.cx) and pd.notna(r.cy):
            center = (int(r.cx), int(r.cy))

            # Color by status
            if str(r.status).startswith("measured"):
                color = (0, 255, 0)      # green
            elif str(r.status).startswith("predicted"):
                color = (0, 255, 255)    # yellow
            else:
                color = (0, 0, 255)      # red (should be rare)

            cv2.circle(frame, center, 6, color, -1)
            cv2.putText(
                frame,
                str(r.status)[:3],
                (center[0] + 8, center[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
                cv2.LINE_AA,
            )

        # Save some debug frames as stills too
        if frame_idx % BALL_TRACK_DEBUG_SAVE_EVERY_N_FRAMES == 0:
            img_path = os.path.join(
                BALL_TRACK_DEBUG_DIR, f"frame_{frame_idx:06d}.jpg"
            )
            cv2.imwrite(img_path, frame)

        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()

    print(f"[OK] Wrote overlay video → {out_path}")
    print(f"[OK] Sample frames in → {BALL_TRACK_DEBUG_DIR}")

if __name__ == "__main__":
    render_ball_track()

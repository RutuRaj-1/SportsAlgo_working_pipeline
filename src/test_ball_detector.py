# src/test_ball_detector.py
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from src.config import (
    VIDEO_PATH,
    BALL_MODEL_PATH,
    BALL_CONF,
    BALL_IOU,
    BALL_CLASS_ID,
    IMG_SIZE,
    FPS_OVERRIDE,
)


TEST_BALL_CSV_PATH = os.getenv("TEST_BALL_CSV_PATH", "")
TEST_BALL_SEGMENT_SEC = int(os.getenv("TEST_BALL_SEGMENT_SEC", "300"))


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    if fps is None or fps <= 0:
        return 25.0
    return float(fps)


def main():
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")
    if not os.path.exists(BALL_MODEL_PATH):
        raise FileNotFoundError(f"BALL_MODEL_PATH not found: {BALL_MODEL_PATH}")

    fps = float(FPS_OVERRIDE) if FPS_OVERRIDE else get_video_fps(VIDEO_PATH)
    model = YOLO(BALL_MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Video not opening: {VIDEO_PATH}")

    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[INFO] Video: {VIDEO_PATH}")
    print(f"[INFO] Resolution: {frame_w}x{frame_h} @ {fps} fps")
    print(f"[INFO] Total frames (approx): {total_video_frames:,}")
    print(f"[INFO] Model: {BALL_MODEL_PATH}")
    print(f"[INFO] BALL_CONF={BALL_CONF}, BALL_IOU={BALL_IOU}, IMG_SIZE={IMG_SIZE}")
    if BALL_CLASS_ID is not None:
        print(f"[INFO] Filtering to class_id={BALL_CLASS_ID}")
    print(f"[INFO] Running detector on every frame...")

    all_rows = []
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Run detector
        predict_kwargs = dict(conf=BALL_CONF, iou=BALL_IOU, imgsz=IMG_SIZE, verbose=False)
        if BALL_CLASS_ID is not None:
            predict_kwargs["classes"] = [BALL_CLASS_ID]

        results = model.predict(frame, **predict_kwargs)
        boxes = results[0].boxes

        if boxes is not None and len(boxes) > 0:
            # Pick best conf
            best = max(boxes, key=lambda b: float(b.conf))
            x1, y1, x2, y2 = best.xyxy[0].tolist()
            conf = float(best.conf.item())
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            w = x2 - x1
            h = y2 - y1
            area = max(0, w) * max(0, h)

            # Spatial zone: top 15% likely ads/lights, bottom 10% likely ads
            frac = cy / frame_h
            if frac < 0.15:
                zone = "top_15pct"
            elif frac > 0.90:
                zone = "bot_10pct"
            else:
                zone = "pitch_area"

            all_rows.append({
                "frame_id": frame_idx,
                "detected": True,
                "n_dets": len(boxes),
                "best_conf": conf,
                "best_cx": cx,
                "best_cy": cy,
                "best_area": area,
                "zone": zone,
            })
        else:
            all_rows.append({
                "frame_id": frame_idx,
                "detected": False,
                "n_dets": 0,
                "best_conf": None,
                "best_cx": None,
                "best_cy": None,
                "best_area": None,
                "zone": None,
            })

        frame_idx += 1
        if frame_idx % 5000 == 0:
            print(f"[INFO] Processed {frame_idx:,} frames...")

    cap.release()

    df = pd.DataFrame(all_rows)
    total = len(df)

    if total == 0:
        print("[ERROR] No frames processed.")
        return

    # --- Detection rate ---
    detected = df["detected"].sum()
    det_rate = detected / total

    print()
    print("=" * 50)
    print(f"  DETECTION RATE")
    print(f"  Total frames:     {total:,}")
    print(f"  Frames detected:  {detected:,}")
    print(f"  Detection rate:   {det_rate:.1%}")
    print("=" * 50)

    # --- Confidence stats ---
    confs = df.loc[df["detected"], "best_conf"]
    if len(confs) > 0:
        print()
        print(f"  CONFIDENCE STATS")
        print(f"  Mean={confs.mean():.3f}  Median={confs.median():.3f}  Min={confs.min():.3f}  Max={confs.max():.3f}")
        print(f"  P10={confs.quantile(0.10):.3f}  P25={confs.quantile(0.25):.3f}  P75={confs.quantile(0.75):.3f}  P90={confs.quantile(0.90):.3f}")

    # --- Multi-detection (false positive indicator) ---
    multi = df[df["n_dets"] > 1]
    print()
    print(f"  MULTI-DETECTION")
    print(f"  Frames with >1 det: {len(multi):,} ({100*len(multi)/total:.1f}%)")
    if len(multi) > 0:
        print(f"  Max dets in a frame: {multi['n_dets'].max()}")

    # --- Where are detections landing? ---
    zone_counts = df.loc[df["detected"], "zone"].value_counts()
    print()
    print(f"  SPATIAL ZONES (top_15pct=ads/lights, pitch_area=expected, bot_10pct=ads)")
    for zone, count in zone_counts.items():
        pct = 100 * count / detected if detected > 0 else 0
        print(f"    {zone}: {count:,} ({pct:.1f}%)")

    # --- Temporal continuity (streak analysis) ---
    det_flags = df["detected"].astype(int).values
    streaks_det = []
    streaks_miss = []
    cur_len = 1
    for i in range(1, len(det_flags)):
        if det_flags[i] == det_flags[i - 1]:
            cur_len += 1
        else:
            if det_flags[i - 1] == 1:
                streaks_det.append(cur_len)
            else:
                streaks_miss.append(cur_len)
            cur_len = 1
    # flush last
    if det_flags[-1] == 1:
        streaks_det.append(cur_len)
    else:
        streaks_miss.append(cur_len)

    print()
    print(f"  TEMPORAL CONTINUITY")
    if streaks_det:
        print(f"  Longest detection streak: {max(streaks_det):,} frames ({max(streaks_det)/fps:.1f}s)")
        print(f"  Mean streak: {np.mean(streaks_det):.0f} frames")
    if streaks_miss:
        print(f"  Longest gap: {max(streaks_miss):,} frames ({max(streaks_miss)/fps:.1f}s)")
        print(f"  Mean gap: {np.mean(streaks_miss):.0f} frames")

    # --- Area distribution ---
    areas = df.loc[df["detected"], "best_area"]
    if len(areas) > 0:
        print()
        print(f"  AREA DISTRIBUTION")
        print(f"  Mean={areas.mean():.0f}px  Median={areas.median():.0f}px  Max={areas.max():.0f}px  P90={areas.quantile(0.90):.0f}px")
        large = (areas > 500).sum()
        if large > 0:
            print(f"  [WARN] {large:,} detections with area > 500px (probably not a ball)")

    # --- Per-segment breakdown ---
    segment_frames = int(TEST_BALL_SEGMENT_SEC * fps)
    if segment_frames > 0 and total > segment_frames:
        df["segment"] = df["frame_id"] // segment_frames

        print()
        print(f"  PER-SEGMENT ({TEST_BALL_SEGMENT_SEC}s)")
        print(f"  {'Time':<12} {'Frames':<10} {'Detected':<10} {'Rate':<8} {'AvgConf':<8}")
        for seg, g in df.groupby("segment"):
            seg_total = len(g)
            seg_det = g["detected"].sum()
            seg_rate = seg_det / seg_total if seg_total > 0 else 0
            seg_conf = g.loc[g["detected"], "best_conf"].mean() if seg_det > 0 else 0
            t0 = int(seg * TEST_BALL_SEGMENT_SEC)
            t1 = t0 + TEST_BALL_SEGMENT_SEC
            label = f"{t0//60}:{t0%60:02d}-{t1//60}:{t1%60:02d}"
            print(f"  {label:<12} {seg_total:<10,} {seg_det:<10,} {seg_rate:<8.1%} {seg_conf:<8.3f}")

    # Optional CSV dump
    if TEST_BALL_CSV_PATH:
        Path(TEST_BALL_CSV_PATH).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(TEST_BALL_CSV_PATH, index=False)
        print(f"\n[OK] CSV written → {TEST_BALL_CSV_PATH}")

    print(f"\n[OK] Done. {total:,} frames processed.")


if __name__ == "__main__":
    main()

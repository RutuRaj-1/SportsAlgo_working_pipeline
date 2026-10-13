# src/track.py
"""
Player tracking pipeline \u2014 YOLO26-pose edition.

This module owns:
    - Tracker configuration (ByteTrack/BoTSORT via Ultralytics YAML passthrough)
    - JSONL writing: {frame_id, track_id, x1, y1, x2, y2, conf}  \u2014 [FIXED] contract
    - Keypoints parquet writing: {frame_id, track_id, keypoints}

This module does NOT own:
    - Model loading (see src/detector_adapter.py \u2014 PoseDetector)
    - Keypoint extraction (done inside detector_adapter.track_video())
    - Tracker logic (ByteTrack/BoTSORT; swap via TRACKER_CONFIG env var)

Tracker-swap note (next session):
    To replace ByteTrack/BoTSORT with a new tracker, update track_video() in
    detector_adapter.py only. This file (track.py) will stay untouched because
    it only sees DetectorOutput objects from the adapter.
"""
import os
import json
from pathlib import Path

import pandas as pd

from src.config import (
    VIDEO_PATH,
    PLAYER_MODEL_PATH,
    PLAYER_CONF,
    PLAYER_IOU,
    IMG_SIZE,
    SHOW_WINDOW,
    WINDOW_NAME,
    TRACKER_CONFIG,
    SAVE_TRACK_DEBUG_FRAMES,
    TRACK_DEBUG_DIR,
    TRACK_DEBUG_SAVE_EVERY_N_FRAMES,
    SAVE_TRACKS_JSONL,
    TRACKS_OUTPUT_PATH,
    PLAYER_KEYPOINTS_PATH,     # NEW: parquet destination for keypoints
    DETECT_BATCH_SIZE,         # informational; tracking uses stream=True
    DETECT_PREFETCH_QSIZE,     # informational; track_video uses stream=True
)
from src.detection.detector_adapter import make_detector, track_video


def run_player_tracking():
    """Run YOLO26-pose tracking on the configured video.

    Output files:
        TRACKS_OUTPUT_PATH     \u2014 JSONL with [FIXED] contract per detection
        PLAYER_KEYPOINTS_PATH  \u2014 Parquet with flat 51-float keypoints per detection
    """
    show_window = SHOW_WINDOW

    # --- Setup output directories ---
    if SAVE_TRACK_DEBUG_FRAMES:
        Path(TRACK_DEBUG_DIR).mkdir(parents=True, exist_ok=True)

    if SAVE_TRACKS_JSONL:
        Path(TRACKS_OUTPUT_PATH).parent.mkdir(parents=True, exist_ok=True)

    # Keypoints parquet always written (needed by face pipeline)
    Path(PLAYER_KEYPOINTS_PATH).parent.mkdir(parents=True, exist_ok=True)

    # --- Load detector (YOLO26-pose by default; see src/detector_adapter.py) ---
    detector = make_detector(model_path=PLAYER_MODEL_PATH)

    # --- Storage buffers ---
    track_records = []      # JSONL rows \u2014 [FIXED] contract: no keypoints
    keypoint_records = []   # separate parquet rows: frame_id, track_id, keypoints
    frame_idx = 0

    # --- Main tracking loop ---
    # track_video() is the only tracker-coupling point.
    # It yields (frame_idx, [DetectorOutput, ...]) using Ultralytics model.track().
    # To swap the tracker next session: modify track_video() in detector_adapter.py.
    for frame_idx, detections in track_video(
        detector=detector,
        source=VIDEO_PATH,
        tracker_config=TRACKER_CONFIG,   # \u2190 YAML passthrough; swap here next session
        conf=PLAYER_CONF,
        iou=PLAYER_IOU,
        imgsz=IMG_SIZE,
        classes=[0],  # person class only
    ):
        # --- [FIXED] JSONL contract rows (boxes only) ---
        for det in detections:
            track_records.append(det.to_jsonl_dict())  # {frame_id,track_id,x1,y1,x2,y2,conf}

            # --- Keypoints parquet rows (separate from JSONL contract) ---
            if det.keypoints is not None:
                keypoint_records.append({
                    "frame_id": det.frame_id,
                    "track_id": det.track_id,
                    "keypoints": det.keypoints,  # 51 floats: [x0,y0,c0,...,x16,y16,c16]
                })

        # --- Debug frame saving ---
        if SAVE_TRACK_DEBUG_FRAMES and frame_idx % TRACK_DEBUG_SAVE_EVERY_N_FRAMES == 0:
            # Re-run plot on the last result (detector stores it internally)
            # Use cv2 to write annotated frame if available
            try:
                import cv2
                # Fetch last result's annotated frame from model
                annotated = detector.model.predictor.results[-1].plot() if (
                    hasattr(detector.model, 'predictor') and
                    detector.model.predictor is not None and
                    detector.model.predictor.results
                ) else None
                if annotated is not None:
                    out_path = os.path.join(TRACK_DEBUG_DIR, f"frame_{frame_idx:05d}.jpg")
                    cv2.imwrite(out_path, annotated)
            except Exception:
                pass  # Debug frame saving is best-effort only

        # --- Live window (headless-safe) ---
        if show_window:
            try:
                import cv2
                annotated = detector.model.predictor.results[-1].plot() if (
                    hasattr(detector.model, 'predictor') and
                    detector.model.predictor is not None and
                    detector.model.predictor.results
                ) else None
                if annotated is not None:
                    cv2.imshow(WINDOW_NAME, annotated)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break
            except Exception as e:
                print(f"[INFO] cv2.imshow failed, disabling SHOW_WINDOW: {e}")
                show_window = False

    # --- Write JSONL \u2014 [FIXED] contract ---
    if SAVE_TRACKS_JSONL and track_records:
        with open(TRACKS_OUTPUT_PATH, "w", encoding="utf-8") as f:
            for rec in track_records:
                f.write(json.dumps(rec) + "\n")
        print(f"[INFO] Saved {len(track_records)} track records to {TRACKS_OUTPUT_PATH}")

    # --- Write keypoints parquet ---
    if keypoint_records:
        kp_df = pd.DataFrame(keypoint_records)
        kp_df.to_parquet(PLAYER_KEYPOINTS_PATH, index=False)
        print(
            f"[INFO] Saved {len(kp_df):,} keypoint rows to {PLAYER_KEYPOINTS_PATH}"
            f" (covers {kp_df['track_id'].nunique()} tracks)"
        )
    else:
        print("[WARN] No keypoints extracted \u2014 model may not have pose head")

    print(f"[OK] Tracking complete: {frame_idx} frames, {len(track_records)} detections")


if __name__ == "__main__":
    run_player_tracking()
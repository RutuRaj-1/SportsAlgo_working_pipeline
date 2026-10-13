# src/detection/detect.py
"""
Standalone player detection pipeline — no tracker, no persistent state.

Produces two Parquet files:
    PLAYERS_PARQUET_PATH      — detections: {frame_id, det_idx, x1, y1, x2, y2, conf}
    PLAYER_KEYPOINTS_PATH     — keypoints:  {frame_id, det_idx, keypoints}  (51 floats)

Uses detect_video_batched() from detector_adapter for background-threaded,
batched GPU inference (DETECT_BATCH_SIZE frames per CUDA call).
det_idx is a 0-based counter within each frame — it replaces track_id since
there is no tracker in this stage.

To run:
    python -m src.detection.detect
"""
from __future__ import annotations

import os
import logging
from pathlib import Path

import pandas as pd

from src.config import (
    VIDEO_PATH,
    PLAYER_MODEL_PATH,
    PLAYER_CONF,
    PLAYER_IOU,
    IMG_SIZE,
    DETECT_BATCH_SIZE,
    DETECT_PREFETCH_QSIZE,
    PLAYERS_PARQUET_PATH,    # detections parquet (same path as tracker output)
    SAVE_DEBUG_FRAMES,
    DEBUG_DIR,
    DEBUG_SAVE_EVERY_N_FRAMES,
)
from src.detection.detector_adapter import make_detector, detect_video_batched

logger = logging.getLogger(__name__)


def run_player_detection() -> None:
    """Run YOLO26-pose detection on the configured video and write two Parquets.

    Output files (overwrite tracker outputs if paths are shared):
        PLAYERS_PARQUET_PATH    — {frame_id, det_idx, x1, y1, x2, y2, conf}
        PLAYER_KEYPOINTS_PATH   — {frame_id, det_idx, keypoints}
    """
    # --- Ensure output dirs exist ---
    Path(PLAYERS_PARQUET_PATH).parent.mkdir(parents=True, exist_ok=True)
    if SAVE_DEBUG_FRAMES:
        Path(DEBUG_DIR).mkdir(parents=True, exist_ok=True)

    # --- Load YOLO26-pose detector (CUDA init on main thread) ---
    detector = make_detector(model_path=PLAYER_MODEL_PATH)

    # --- Storage buffers ---
    detect_records: list[dict] = []   # rows for detections parquet
    total_frames = 0

    print(
        f"[INFO] Starting detection: video={VIDEO_PATH} "
        f"batch={DETECT_BATCH_SIZE} conf={PLAYER_CONF}",
        flush=True,
    )

    # --- Main detection loop — batched GPU inference, background decode thread ---
    # detect_video_batched() yields (frame_idx, [DetectorOutput, ...])
    # DetectorOutput.track_id is always -1 here (no tracker).
    # We use det_idx (0-based within each frame) as the local identifier.
    for frame_idx, detections in detect_video_batched(
        detector=detector,
        source=VIDEO_PATH,
        batch_size=DETECT_BATCH_SIZE,
        prefetch_qsize=DETECT_PREFETCH_QSIZE,
        conf=PLAYER_CONF,
        iou=PLAYER_IOU,
        imgsz=IMG_SIZE,
        classes=[0],  # person class only
    ):
        total_frames += 1

        for det_idx, det in enumerate(detections):
            # --- Detections parquet row ---
            detect_records.append({
                "frame_id": frame_idx,
                "det_idx":  det_idx,   # 0-based index within this frame
                "x1":       det.x1,
                "y1":       det.y1,
                "x2":       det.x2,
                "y2":       det.y2,
                "conf":     det.conf,
            })

        # --- Best-effort debug frame save (no cv2 loop dependency) ---
        if SAVE_DEBUG_FRAMES and frame_idx % DEBUG_SAVE_EVERY_N_FRAMES == 0:
            try:
                import cv2
                import numpy as np
                # Re-read that one frame for annotation (cheap: seek by index)
                cap = cv2.VideoCapture(VIDEO_PATH)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                cap.release()
                if ret:
                    annotated = frame.copy()
                    for det_idx_d, det in enumerate(detections):
                        x1, y1 = int(det.x1), int(det.y1)
                        x2, y2 = int(det.x2), int(det.y2)
                        label = f"d{det_idx_d} {det.conf:.2f}"
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 80), 2)
                        cv2.putText(
                            annotated, label, (x1, max(y1 - 5, 0)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 80), 1,
                        )
                    out_path = os.path.join(DEBUG_DIR, f"frame_{frame_idx:05d}.jpg")
                    cv2.imwrite(out_path, annotated)
            except Exception as exc:
                logger.debug("[INFO] Debug frame save skipped for frame %d: %s", frame_idx, exc)

    # --- Write detections parquet ---
    if detect_records:
        det_df = pd.DataFrame(detect_records)
        det_df.to_parquet(PLAYERS_PARQUET_PATH, index=False)
        print(
            f"[INFO] Saved {len(det_df):,} detection rows to {PLAYERS_PARQUET_PATH}",
            flush=True,
        )
    else:
        print("[WARN] No detections found — check conf threshold and VIDEO_PATH", flush=True)

    print(
        f"[OK] Detection complete: {total_frames} frames, {len(detect_records)} detections",
        flush=True,
    )


if __name__ == "__main__":
    run_player_detection()


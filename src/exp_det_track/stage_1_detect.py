# src/exp_det_track/stage_1_detect.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd

# ---------------------------------------------------------------------------
# Path resolution: add repo root to sys.path if running as __main__
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    PLAYER_MODEL_PATH,
    DETECTOR_BACKEND,
    PLAYER_CONF,
    PLAYER_IOU,
    IMG_SIZE,
    DETECT_PREFETCH_QSIZE,
    PIPELINE_FORCE_RERUN,
)
from src.detection.detector_adapter import make_detector, detect_video_batched
from src.exp_det_track.utils import (
    pipeline_logger,
    vram_report,
    estimate_batch_size,
    get_checkpoint_dir,
    validate_schema,
)

_log = pipeline_logger(__name__)

# Fixed output filename for this stage
STAGE_OUTPUT_FILENAME = "stage_1_detections.parquet"




def run(
    video_path: str,
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    on_frame=None,
) -> Path:

    video_path_obj = Path(video_path)
    if not video_path_obj.exists():
        raise FileNotFoundError(f"[Stage 1] Video not found: {video_path}")

    ckpt_dir = get_checkpoint_dir(exp_id)
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 1] Checkpoint found — skipping detection. Delete %s to re-run.", out_path)
        return out_path

    _log.info("[Stage 1] Starting detection. video=%s", video_path)
    _log.info("[Stage 1] Output → %s", out_path)
    t_start = time.perf_counter()

    # --- Load detector (CUDA init happens here) ---
    _log.info("[Stage 1] Loading detector: model=%s backend=%s", PLAYER_MODEL_PATH, DETECTOR_BACKEND)
    detector = make_detector(model_path=PLAYER_MODEL_PATH, backend=DETECTOR_BACKEND)

    # --- VRAM report AFTER model load (captures model's static footprint) ---
    vram_info = vram_report(batch_size=0, img_size=IMG_SIZE)  # batch_size=0 = "not yet known"

    # --- Auto-calculate batch size ---
    batch_size = estimate_batch_size(img_size=IMG_SIZE)
    _log.info("[Stage 1] Using batch_size=%d", batch_size)

    # Log final VRAM report now that batch size is known
    vram_report(batch_size=batch_size, img_size=IMG_SIZE)

    # --- Run batched detection ---
    rows: List[dict] = []
    frame_count = 0
    peak_det_count = 0

    _log.info("[Stage 1] Running detect_video_batched...")
    for frame_id, detections in detect_video_batched(
        detector=detector,
        source=str(video_path_obj),
        batch_size=batch_size,
        prefetch_qsize=DETECT_PREFETCH_QSIZE,
        conf=PLAYER_CONF,
        iou=PLAYER_IOU,        # YOLO's internal NMS threshold (stage_2 does a second-pass NMS)
        imgsz=IMG_SIZE,
        classes=[0],           # person class only
        on_frame=on_frame,
    ):
        frame_count += 1
        n_det = len(detections)
        peak_det_count = max(peak_det_count, n_det)

        for det_idx, d in enumerate(detections):
            rows.append({
                "frame_id": frame_id,
                "det_idx": det_idx,
                "x1": float(d.x1),
                "y1": float(d.y1),
                "x2": float(d.x2),
                "y2": float(d.y2),
                "conf": float(d.conf),
            })

        # log progress every 100 frames
        if frame_count % 100 == 0:
            _log.info(
                "[Stage 1] Progress: frame=%d  dets_this_frame=%d  total_dets=%d",
                frame_id, n_det, len(rows),
            )

    elapsed = time.perf_counter() - t_start
    _log.info(
        "[Stage 1] Detection complete: frames=%d  total_dets=%d  avg_dets/frame=%.2f  "
        "peak_dets/frame=%d  elapsed=%.1fs  fps=%.1f",
        frame_count, len(rows),
        len(rows) / max(frame_count, 1),
        peak_det_count,
        elapsed,
        frame_count / max(elapsed, 1e-6),
    )

    # --- Build DataFrame with correct dtypes ---
    df = pd.DataFrame(rows, columns=["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf"])
    df = df.astype({
        "frame_id": "int64",
        "det_idx":  "int64",
        "x1":       "float32",
        "y1":       "float32",
        "x2":       "float32",
        "y2":       "float32",
        "conf":     "float32",
    })

    # --- Schema validation before writing ---
    validate_schema(df, "stage_1")

    # --- Write Parquet ---
    df.to_parquet(out_path, index=False)
    _log.info("[Stage 1] ✅ Written: %s  (%d rows, %.1f MB)", out_path, len(df), out_path.stat().st_size / 1e6)

    # --- Final VRAM report after full run ---
    vram_report(batch_size=batch_size, img_size=IMG_SIZE)

    return out_path




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 1: YOLO detection → Parquet cache")
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--exp-id", default=None, help="Experiment ID (default: from config)")
    parser.add_argument("--force", action="store_true", help="Force re-run even if checkpoint exists")
    args = parser.parse_args()

    out = run(video_path=args.video, exp_id=args.exp_id, force_rerun=args.force or None)
    print(f"Stage 1 complete -> {out}")

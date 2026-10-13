#!/usr/bin/env python3
"""
run_local_pipeline.py
=====================
Self-contained local runner for the Football Vision pipeline on test_video.mp4.

Does NOT require Redis, Docker, RunPod, or TimescaleDB.
Runs on CPU (no CUDA required; uses GPU automatically if available).
All artefacts saved to ./output/test_run/
Visual tracking overlay saved to ./output/test_run/tracking_overlay.mp4

Stages executed:
  1. YOLO player detection       -> stage_1_detections.parquet
  2. Second-pass NMS             -> stage_2_nms_detections.parquet
  3. Forward BoostTrack++        -> stage_3_tracks_forward.parquet
  4. Backward BoostTrack++       -> stage_4_tracks_backward.parquet
  5. Fwd/Bwd merge               -> stage_5_tracks_merged.parquet
  6. AFLink stitching            -> stage_6_tracks_stitched.parquet
  7. Backfill (interp + kalman)  -> stage_7_tracks_backfilled.parquet
  8. GSI smoothing               -> stage_8_tracks_smoothed.parquet
  9. Final emit                  -> stage_9_final.parquet
  Ball detection                 -> ball_detections.jsonl + ball_track.parquet
  Render overlay                 -> tracking_overlay.mp4
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
VIDEO_PATH = str(REPO_ROOT / "test_video.mp4")
OUTPUT_DIR = REPO_ROOT / "output" / "test_run"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXP_ID = "exp_test_local"
CKPT_DIR = REPO_ROOT / "data" / "experiments" / EXP_ID / "pipeline"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

BALL_JSONL_PATH = str(OUTPUT_DIR / "ball_detections.jsonl")
BALL_TRACK_PARQUET = str(OUTPUT_DIR / "ball_track.parquet")
PLAYERS_PARQUET_OUT = str(OUTPUT_DIR / "players.parquet")
OVERLAY_VIDEO = str(OUTPUT_DIR / "tracking_overlay.mp4")
LOG_FILE = OUTPUT_DIR / "pipeline.log"

# ---------------------------------------------------------------------------
# Model weights
# YOLOv8m for players — auto-downloads ~50 MB from Ultralytics on first run.
# YOLOv8n for ball proxy (COCO class 32 = sports ball).
# If you have ball_best.pt, set BALL_MODEL accordingly.
# ---------------------------------------------------------------------------
PLAYER_MODEL = "yolov8m.pt"
BALL_MODEL = "yolov8n.pt"

# ---------------------------------------------------------------------------
# Environment variables expected by the codebase modules
# ---------------------------------------------------------------------------
_ENV = {
    "MATCH_ID": "test_local",
    "VIDEO_PATH": VIDEO_PATH,
    "EXP_ID": EXP_ID,
    "PIPELINE_EXP_ID": EXP_ID,
    "PLAYER_MODEL_PATH": PLAYER_MODEL,
    "BALL_MODEL_PATH": BALL_MODEL,
    "PLAYER_CONF": "0.3",
    "PLAYER_IOU": "0.5",
    "IMG_SIZE": "1280",
    "DETECT_BATCH_SIZE": "1",
    "DETECT_PREFETCH_QSIZE": "2",
    "TRACKER_N_CHUNKS": "1",
    "CONCURRENT_TRACKER_PASSES": "0",
    "TRACKER_MAX_AGE": "20",
    "TRACKER_MIN_HITS": "2",
    "TRACKER_IOU_THRESH": "0.3",
    "ORB_GMC_ENABLED": "1",
    "ORB_GMC_DOWNSCALE": "4.0",
    "MERGE_IOU_THRESH": "0.25",
    "AFLINK_ENABLED": "1",
    "AFLINK_MAX_GAP_FRAMES": "30",
    "AFLINK_MAX_DIST_PX": "150",
    "AFLINK_SCORE_THRESH": "0.5",
    "BACKFILL_INTERP_ENABLED": "1",
    "BACKFILL_KALMAN_ENABLED": "1",
    "BACKFILL_OPTFLOW_ENABLED": "0",
    "BACKFILL_MAX_GAP_FRAMES": "30",
    "SMOOTHING_METHOD": "gsi",
    "GSI_TAU": "5",
    "REID_EMBED_ENABLED": "0",
    "REID_APP_CONSUMER_ENABLED": "0",   # No stage_2b_embeddings.parquet locally
    "AFLINK_APP_LEAD_ENABLED": "0",     # Disable appearance-lead in AFLink
    "STAGE6_MULTICUT_ENABLED": "0",     # WS-merge multicut also needs embeddings
    "BALL_CONF": "0.15",
    "BALL_IOU": "0.5",
    "BALL_CLASS_ID": "32",
    "BALL_JSONL_PATH": BALL_JSONL_PATH,
    "BALL_DETECTIONS_JSONL": BALL_JSONL_PATH,
    "BALL_TRACK_PARQUET_PATH": BALL_TRACK_PARQUET,
    "BALL_MIN_AREA": "5",
    "BALL_MAX_AREA": "2000",
    "BALL_MAX_JUMP_PX": "300",
    "BALL_MAX_GAP_FRAMES": "25",
    "SAVE_BALL_JSONL": "1",
    "SAVE_BALL_DEBUG_FRAMES": "0",
    "SAVE_TRACK_DEBUG_FRAMES": "0",
    "SHOW_WINDOW": "0",
    "BALL_SHOW_WINDOW": "0",
    "VRAM_CAP_GB": "4",
    "VRAM_SAFETY_MARGIN_GB": "1",
    "DB_DSN": "",
    "DB_URL": "",
}

for k, v in _ENV.items():
    os.environ[k] = v

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------
LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
_log_fh = open(LOG_FILE, "w", encoding="utf-8")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    _log_fh.write(line + "\n")
    _log_fh.flush()


def banner(title: str) -> None:
    log("=" * 60)
    log(f"  {title}")
    log("=" * 60)


def elapsed(t0: float) -> str:
    return f"{time.perf_counter() - t0:.1f}s"


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------

def run_9_stage_tracker() -> dict:
    banner("9-STAGE PLAYER TRACKER")
    from src.exp_det_track.run import run_pipeline
    t0 = time.perf_counter()
    result = run_pipeline(
        exp_id=EXP_ID,
        video_path=VIDEO_PATH,
        model_path=PLAYER_MODEL,
        force_rerun=False,
        run_optflow=False,
        smoothing_method="gsi",
        tau=None,
        stages=None,
    )
    log(f"[TRACKER] Done in {elapsed(t0)}")
    if "stage_9" in result:
        log(f"[TRACKER] Final output: {result['stage_9']}")
    return result


def copy_tracker_outputs(tracker_result: dict) -> None:
    banner("COPYING TRACKER ARTEFACTS TO OUTPUT DIR")
    for key, path in tracker_result.items():
        if hasattr(path, "exists") and path.exists():
            dst = OUTPUT_DIR / path.name
            shutil.copy2(str(path), str(dst))
            log(f"[COPY] {path.name} -> {dst}")


def build_players_parquet() -> None:
    banner("BUILDING players.parquet FROM stage_9_final")
    import pandas as pd
    stage9 = CKPT_DIR / "stage_9_final.parquet"
    if not stage9.exists():
        log("[WARN] stage_9_final.parquet not found, skipping.")
        return
    df = pd.read_parquet(stage9)
    if "cx" not in df.columns:
        df["w"] = (df["x2"] - df["x1"]).clip(lower=0)
        df["h"] = (df["y2"] - df["y1"]).clip(lower=0)
        df["cx"] = df["x1"] + df["w"] / 2.0
        df["cy"] = df["y1"] + df["h"] / 2.0
    df.to_parquet(PLAYERS_PARQUET_OUT, index=False)
    log(f"[EXPORT] players.parquet -> {PLAYERS_PARQUET_OUT}  ({len(df):,} rows)")


def run_ball_detection() -> None:
    banner("BALL DETECTION")
    if Path(BALL_JSONL_PATH).exists():
        log("[BALL] ball_detections.jsonl already exists — skipping detection.")
        return
    import cv2
    from ultralytics import YOLO

    log(f"[BALL] Loading model: {BALL_MODEL}")
    model = YOLO(BALL_MODEL)
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    t0 = time.perf_counter()
    rows = []
    frame_idx = 0
    with open(BALL_JSONL_PATH, "w", encoding="utf-8") as f:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(
                frame, conf=0.15, iou=0.5, imgsz=640, verbose=False, classes=[32]
            )
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                best = max(boxes, key=lambda b: float(b.conf))
                x1, y1, x2, y2 = best.xyxy[0].tolist()
                rec = {
                    "frame_id": frame_idx,
                    "timestamp_s": frame_idx / fps,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": (x1 + x2) / 2.0,
                    "cy": (y1 + y2) / 2.0,
                    "conf": float(best.conf.item()),
                }
                f.write(json.dumps(rec) + "\n")
                rows.append(rec)
            if frame_idx % 100 == 0:
                log(f"[BALL] Frame {frame_idx}/{total}")
            frame_idx += 1
    cap.release()
    log(f"[BALL] Complete: {frame_idx} frames, {len(rows)} detections in {elapsed(t0)}")


def run_ball_tracking() -> None:
    banner("BALL TRAJECTORY SMOOTHING")
    if not Path(BALL_JSONL_PATH).exists():
        log("[WARN] ball_detections.jsonl not found — skipping.")
        return
    from src.ball_track import run_ball_tracking as _run
    _run()
    if Path(BALL_TRACK_PARQUET).exists():
        import pandas as pd
        df = pd.read_parquet(BALL_TRACK_PARQUET)
        log(f"[BALL_TRACK] {len(df):,} rows -> {BALL_TRACK_PARQUET}")


def run_render_overlay() -> None:
    banner("RENDERING TRACKING OVERLAY VIDEO")
    stage9 = CKPT_DIR / "stage_9_final.parquet"
    if not stage9.exists():
        log("[WARN] stage_9_final.parquet not found — skipping overlay render.")
        return
    cmd = [
        sys.executable, "-m", "src.exp_det_track.render_overlay",
        "--exp-id", EXP_ID,
        "--video", VIDEO_PATH,
        "--out", OVERLAY_VIDEO,
        "--scale", "0.75",
    ]
    log(f"[RENDER] {' '.join(cmd)}")
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    if res.returncode == 0:
        log(f"[RENDER] Done in {elapsed(t0)} -> {OVERLAY_VIDEO}")
    else:
        log(f"[RENDER][WARN] Exit {res.returncode}. Stderr:\n{res.stderr[-3000:]}")


def print_summary() -> None:
    banner("OUTPUT SUMMARY")
    import pandas as pd

    stage_files = [
        ("Stage 1  detections", CKPT_DIR / "stage_1_detections.parquet"),
        ("Stage 2  NMS",        CKPT_DIR / "stage_2_nms_detections.parquet"),
        ("Stage 3  Fwd tracks", CKPT_DIR / "stage_3_tracks_forward.parquet"),
        ("Stage 4  Bwd tracks", CKPT_DIR / "stage_4_tracks_backward.parquet"),
        ("Stage 5  Merged",     CKPT_DIR / "stage_5_tracks_merged.parquet"),
        ("Stage 6  Stitched",   CKPT_DIR / "stage_6_tracks_stitched.parquet"),
        ("Stage 7  Backfilled", CKPT_DIR / "stage_7_tracks_backfilled.parquet"),
        ("Stage 8  Smoothed",   CKPT_DIR / "stage_8_tracks_smoothed.parquet"),
        ("Stage 9  Final",      CKPT_DIR / "stage_9_final.parquet"),
    ]
    extra_files = [
        ("Ball detections JSONL",  Path(BALL_JSONL_PATH)),
        ("Ball track parquet",     Path(BALL_TRACK_PARQUET)),
        ("Players parquet",        Path(PLAYERS_PARQUET_OUT)),
        ("Tracking overlay video", Path(OVERLAY_VIDEO)),
        ("Pipeline log",           LOG_FILE),
    ]

    log(f"{'Artefact':<30} {'Rows':>8}  {'Size':>10}  Path")
    log("-" * 90)
    for label, path in stage_files + extra_files:
        if path.exists():
            size_kb = path.stat().st_size / 1024
            try:
                rows_str = f"{len(pd.read_parquet(path)):,}" if path.suffix == ".parquet" else "  -"
            except Exception:
                rows_str = "  ?"
            log(f"{label:<30} {rows_str:>8}  {size_kb:>8.1f}KB  {path}")
        else:
            log(f"{label:<30} {'(not created)':>20}")

    log("")
    log(f"All outputs -> {OUTPUT_DIR}")
    log(f"Checkpoints -> {CKPT_DIR}")
    log(f"Log         -> {LOG_FILE}")
    if Path(OVERLAY_VIDEO).exists():
        log(f"[OK] Overlay -> {OVERLAY_VIDEO}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    t_total = time.perf_counter()
    import torch
    log("Football Vision — Local Pipeline Run")
    log(f"Video        : {VIDEO_PATH}")
    log(f"Output dir   : {OUTPUT_DIR}")
    log(f"Checkpoints  : {CKPT_DIR}")
    log(f"Torch CUDA   : {torch.cuda.is_available()}")
    log(f"Player model : {PLAYER_MODEL}")
    log(f"Ball model   : {BALL_MODEL} (COCO class 32 proxy)")
    log("")

    if not Path(VIDEO_PATH).exists():
        log(f"[ERROR] Video not found: {VIDEO_PATH}")
        sys.exit(1)

    try:
        tracker_result = run_9_stage_tracker()
        copy_tracker_outputs(tracker_result)
        build_players_parquet()
    except Exception as exc:
        log(f"[ERROR] 9-stage tracker failed: {exc}")
        import traceback
        traceback.print_exc()
        log("Continuing with ball detection and render on partial results...")

    try:
        run_ball_detection()
        run_ball_tracking()
    except Exception as exc:
        log(f"[WARN] Ball pipeline failed: {exc}")

    try:
        run_render_overlay()
    except Exception as exc:
        log(f"[WARN] Overlay render failed: {exc}")

    print_summary()
    log(f"Total wall-clock time: {elapsed(t_total)}")
    _log_fh.close()

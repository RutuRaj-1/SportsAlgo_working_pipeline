# scripts/run_c3_experiment.py
"""
Dedicated Experiment Runner for Combination 3:
OC-SORT Online Tracking + Swin6 Offline Tracklet Re-Linking.

Executes controlled variants:
- C3-A: OC-SORT Online Tracking Only (Offline Relinking Disabled)
- C3-B: OC-SORT + Swin6 Offline Re-Linking (Appearance-assisted if available, or preliminary motion-only if missing weights)

Saves outputs and manifests in:
C:\\Users\\bhome\\OneDrive\\Desktop\\SportsAlgo\\experiments\\c3-ocsort-relink\\
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_log = logging.getLogger("c3_experiment")

EXPERIMENTS_DIR = Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink")
BASELINE_RUN_DIR = _REPO_ROOT / "output" / "test_run"
TEST_VIDEO_PATH = _REPO_ROOT / "test_video.mp4"
EXPECTED_VIDEO_SHA256 = "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_trajectory_metrics(df_path: Path) -> Dict[str, Any]:
    import pandas as pd
    if not df_path.exists():
        return {}
    df = pd.read_parquet(df_path)
    if len(df) == 0:
        return {"n_rows": 0, "n_tracks": 0}

    track_lens = df.groupby("track_id")["frame_id"].count()
    n_unique_tracks = int(df["track_id"].nunique())
    total_frames = int(df["frame_id"].nunique())

    # Count fragmentations / gap events per track
    fragmentations = 0
    for tid, grp in df.groupby("track_id"):
        frames = sorted(grp["frame_id"].unique())
        if len(frames) > 1:
            diffs = [frames[k+1] - frames[k] for k in range(len(frames)-1)]
            fragmentations += sum(1 for d in diffs if d > 1)

    return {
        "n_rows": len(df),
        "n_tracks": n_unique_tracks,
        "n_frames": total_frames,
        "track_len_min": int(track_lens.min()),
        "track_len_max": int(track_lens.max()),
        "track_len_mean": float(track_lens.mean()),
        "track_len_median": float(track_lens.median()),
        "fragmentations": fragmentations,
    }


def run_variant(
    variant: str,
    video_path: Path,
    swin6_relink: bool = False,
    force_rerun: bool = False,
) -> Path:
    """Execute a single C3 experiment variant."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = EXPERIMENTS_DIR / f"{variant}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    _log.info("=================================================================")
    _log.info("STARTING EXPERIMENT VARIANT: %s", variant)
    _log.info("Output Directory: %s", run_dir)
    _log.info("=================================================================")

    # 1. Verify Video SHA256
    video_hash = sha256_file(video_path)
    _log.info("Video SHA256: %s", video_hash)
    if video_hash != EXPECTED_VIDEO_SHA256:
        _log.warning("WARNING: Video SHA256 mismatch! Expected %s, got %s", EXPECTED_VIDEO_SHA256, video_hash)

    # 2. Check and copy Stage 1 and Stage 2 detections to ensure detector parity
    s1_src = BASELINE_RUN_DIR / "stage_1_detections.parquet"
    s2_src = BASELINE_RUN_DIR / "stage_2_nms_detections.parquet"
    if not (s1_src.exists() and s2_src.exists()):
        raise FileNotFoundError(
            f"Stage 1/2 baselines not found in {BASELINE_RUN_DIR}. "
            "Please ensure baseline detections are present."
        )

    s1_dest = run_dir / "stage_1_detections.parquet"
    s2_dest = run_dir / "stage_2_nms_detections.parquet"
    shutil.copy2(s1_src, s1_dest)
    shutil.copy2(s2_src, s2_dest)
    _log.info("Copied Stage 1 detections (%s) and Stage 2 NMS detections (%s)", s1_dest.name, s2_dest.name)

    # 3. Check Swin6 Checkpoint and Precomputed Embeddings
    swin6_ckpt = _REPO_ROOT / "models" / "reid" / "swin6_from_test2_390549449.pth.tar"
    s2b_src = BASELINE_RUN_DIR / "stage_2b_embeddings.parquet"
    swin6_available = swin6_ckpt.exists() or s2b_src.exists()

    if swin6_relink and not swin6_available:
        _log.warning(
            "[C3-B NOTICE] Swin6 weights (%s) and precomputed embeddings (%s) are NOT present locally. "
            "Per Phase 2 & 8 rules: Real appearance-assisted re-linking cannot run without real Swin6 weights. "
            "This run will execute as PRELIMINARY_MOTION_ONLY smoke test and will NOT claim appearance verification.",
            swin6_ckpt, s2b_src,
        )
    elif swin6_relink and s2b_src.exists():
        s2b_dest = run_dir / "stage_2b_embeddings.parquet"
        shutil.copy2(s2b_src, s2b_dest)
        _log.info("Copied precomputed Swin6 embeddings (%s)", s2b_dest.name)

    # 4. Set Environment Configuration
    os.environ["EXP_ID"] = str(run_dir.resolve())
    os.environ["PIPELINE_CHECKPOINT_DIR"] = str(run_dir.resolve())
    os.environ["CHECKPOINT_DIR"] = str(run_dir.resolve())
    os.environ["OCSORT_ENABLED"] = "1"
    os.environ["OCSORT_DET_THRESH"] = "0.6"
    os.environ["OCSORT_MAX_AGE"] = "30"
    os.environ["OCSORT_MIN_HITS"] = "3"
    os.environ["OCSORT_IOU_THRESH"] = "0.3"
    os.environ["OCSORT_DELTA_T"] = "3"
    os.environ["OCSORT_INERTIA"] = "0.2"
    os.environ["OCSORT_USE_OCR"] = "1"
    os.environ["OCSORT_OCR_IOU_THRESH"] = "0.3"
    os.environ["OCSORT_ORU_MIN_GAP"] = "2"

    os.environ["SWIN6_RELINK_ENABLED"] = "1" if swin6_relink else "0"
    os.environ["SWIN6_RELINK_MAX_GAP"] = "60"
    os.environ["SWIN6_RELINK_MAX_SPEED"] = "30.0"
    os.environ["SWIN6_RELINK_SIM_THRESH"] = "0.65"
    os.environ["SWIN6_RELINK_MIN_APP_COUNT"] = "3"

    os.environ["AFLINK_ENABLED"] = "0"
    os.environ["REID_INTRACK_VETO_ENABLED"] = "0"
    os.environ["ORB_GMC_ENABLED"] = "0"
    os.environ["CONCURRENT_TRACKER_PASSES"] = "0"  # deterministic sequential
    os.environ["PIPELINE_FORCE_RERUN"] = "1" if force_rerun else "0"

    t0 = time.perf_counter()
    timings = {}

    # Import pipeline stages inside execution with updated config
    import importlib
    import src.config
    importlib.reload(src.config)

    # Set config module attributes directly
    src.config.EXP_ID = str(run_dir.resolve())
    src.config.PIPELINE_CHECKPOINT_DIR = str(run_dir.resolve())
    src.config.OCSORT_ENABLED = True
    src.config.SWIN6_RELINK_ENABLED = bool(swin6_relink)
    src.config.AFLINK_ENABLED = False
    src.config.REID_INTRACK_VETO_ENABLED = False
    src.config.ORB_GMC_ENABLED = False
    src.config.CONCURRENT_TRACKER_PASSES = False

    from src.exp_det_track import (
        stage_3_track_forward as s3,
        stage_4_track_backward as s4,
        stage_5_merge_tracks as s5,
        stage_6_aflink as s6,
        stage_7_backfill as s7,
        stage_8_smooth as s8,
        stage_9_emit as s9,
    )

    exp_id_str = str(run_dir.resolve())

    # Stage 3: Forward Track
    _log.info("Running Stage 3 (Forward Tracking with OC-SORT)...")
    t_stage = time.perf_counter()
    s3_out = s3.run(
        video_path=str(video_path),
        exp_id=exp_id_str,
        force_rerun=True,
        ocsort_enabled=True,
    )
    timings["stage_3_forward"] = time.perf_counter() - t_stage
    _log.info("Stage 3 completed in %.2fs -> %s", timings["stage_3_forward"], s3_out)

    # Stage 4: Backward Track
    _log.info("Running Stage 4 (Backward Tracking with OC-SORT)...")
    t_stage = time.perf_counter()
    s4_out = s4.run(
        video_path=str(video_path),
        exp_id=exp_id_str,
        force_rerun=True,
        ocsort_enabled=True,
    )
    timings["stage_4_backward"] = time.perf_counter() - t_stage
    _log.info("Stage 4 completed in %.2fs -> %s", timings["stage_4_backward"], s4_out)

    # Stage 5: Track Merge
    _log.info("Running Stage 5 (Track Merge)...")
    t_stage = time.perf_counter()
    s5_out = s5.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_5_merge"] = time.perf_counter() - t_stage
    _log.info("Stage 5 completed in %.2fs -> %s", timings["stage_5_merge"], s5_out)

    # Stage 6: Offline Association / Relinking
    _log.info("Running Stage 6 (Offline Association / Swin6 Relinking = %s)...", swin6_relink)
    t_stage = time.perf_counter()
    s6_out = s6.run(
        exp_id=exp_id_str,
        force_rerun=True,
        swin6_relink_enabled=swin6_relink,
        aflink_enabled=False,
    )
    timings["stage_6_relink"] = time.perf_counter() - t_stage
    _log.info("Stage 6 completed in %.2fs -> %s", timings["stage_6_relink"], s6_out)

    # Stage 7: Backfill
    _log.info("Running Stage 7 (Backfill)...")
    t_stage = time.perf_counter()
    s7_out = s7.run(
        exp_id=exp_id_str,
        force_rerun=True,
        video_path=str(video_path),
        enable_interp=True,
        enable_kalman=True,
        enable_optflow=False,
    )
    timings["stage_7_backfill"] = time.perf_counter() - t_stage
    _log.info("Stage 7 completed in %.2fs -> %s", timings["stage_7_backfill"], s7_out)

    # Stage 8: Smoothing
    _log.info("Running Stage 8 (Smoothing)...")
    t_stage = time.perf_counter()
    s8_out = s8.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_8_smooth"] = time.perf_counter() - t_stage
    _log.info("Stage 8 completed in %.2fs -> %s", timings["stage_8_smooth"], s8_out)

    # Stage 9: Final Emit
    _log.info("Running Stage 9 (Final Emit)...")
    t_stage = time.perf_counter()
    s9_out = s9.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_9_emit"] = time.perf_counter() - t_stage
    _log.info("Stage 9 completed in %.2fs -> %s", timings["stage_9_emit"], s9_out)

    total_wall_clock = time.perf_counter() - t0
    timings["total_wall_clock"] = total_wall_clock

    # Compute metrics
    s3_metrics = compute_trajectory_metrics(s3_out)
    s5_metrics = compute_trajectory_metrics(s5_out)
    s6_metrics = compute_trajectory_metrics(s6_out)
    s7_metrics = compute_trajectory_metrics(s7_out)
    s9_metrics = compute_trajectory_metrics(s9_out)

    # Build manifest
    manifest = {
        "variant": variant,
        "timestamp": timestamp,
        "run_dir": str(run_dir.resolve()),
        "video_path": str(video_path),
        "video_sha256": video_hash,
        "swin6_available": swin6_available,
        "swin6_relink_active": swin6_relink,
        "run_classification": "OFFLINE_APPEARANCE_VERIFIED" if (swin6_relink and swin6_available) else (
            "PRELIMINARY_MOTION_ONLY" if swin6_relink else "OCSORT_ONLINE_ONLY"
        ),
        "timings": timings,
        "metrics": {
            "stage_3_forward": s3_metrics,
            "stage_5_merged": s5_metrics,
            "stage_6_relinked": s6_metrics,
            "stage_7_backfilled": s7_metrics,
            "stage_9_final": s9_metrics,
        },
        "config": {
            "OCSORT_ENABLED": True,
            "OCSORT_DET_THRESH": 0.6,
            "OCSORT_MAX_AGE": 30,
            "OCSORT_MIN_HITS": 3,
            "OCSORT_IOU_THRESH": 0.3,
            "OCSORT_DELTA_T": 3,
            "OCSORT_INERTIA": 0.2,
            "OCSORT_USE_OCR": True,
            "SWIN6_RELINK_ENABLED": swin6_relink,
            "SWIN6_RELINK_MAX_GAP": 60,
            "SWIN6_RELINK_MAX_SPEED": 30.0,
            "SWIN6_RELINK_SIM_THRESH": 0.65,
        },
    }

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _log.info("Wrote run manifest to %s", manifest_path)
    _log.info("VARIANT %s COMPLETED SUCCESSFULLY in %.2fs", variant, total_wall_clock)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run Combination 3 Experiments")
    parser.add_argument(
        "--variant",
        choices=["C3-A", "C3-B", "all"],
        default="all",
        help="Which variant to run: C3-A (OC-SORT online only), C3-B (OC-SORT + Swin6 relink), or all",
    )
    parser.add_argument("--video", default=str(TEST_VIDEO_PATH), help="Path to input video")
    parser.add_argument("--force-rerun", action="store_true", help="Force rerun stages")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    runs = {}
    if args.variant in ("C3-A", "all"):
        runs["C3-A"] = run_variant("C3-A", video_path, swin6_relink=False, force_rerun=args.force_rerun)

    if args.variant in ("C3-B", "all"):
        runs["C3-B"] = run_variant("C3-B", video_path, swin6_relink=True, force_rerun=args.force_rerun)

    _log.info("ALL REQUESTED RUNS FINISHED.")
    for k, v in runs.items():
        _log.info("  %s: %s", k, v)


if __name__ == "__main__":
    main()

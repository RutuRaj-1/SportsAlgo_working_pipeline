# scripts/run_c3_experiment.py
"""
Dedicated Experiment Runner for Combination 3:
OC-SORT Online Tracking + Swin6 Offline Tracklet Re-Linking.

Executes controlled variants:
- C3-A: OC-SORT Online Tracking Only (Offline Relinking Disabled)
- C3-B: OC-SORT + Swin6 Offline Re-Linking (Genuine Appearance-assisted or explicit motion-only)

Saves outputs and manifests in unique experiment directories:
C:\\Users\\bhome\\OneDrive\\Desktop\\SportsAlgo\\experiments\\c3-ocsort-relink\\
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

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
DEFAULT_CANDIDATE_EMB = _REPO_ROOT / "data" / "experiments" / "c3_swin6_test1" / "pipeline" / "stage_2b_embeddings.parquet"
DEFAULT_CANDIDATE_CKPT = _REPO_ROOT / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"
TEST_VIDEO_PATH = _REPO_ROOT / "test_video.mp4"
EXPECTED_VIDEO_SHA256 = "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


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
    embeddings_path: Optional[Path] = None,
    candidate_checkpoint: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    render_overlay: bool = False,
    motion_only: bool = False,
) -> Path:
    """Execute a single C3 experiment variant with genuine appearance verification."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if output_dir is not None:
        run_dir = Path(output_dir)
    else:
        suffix = "swin6_" if (swin6_relink and not motion_only) else ""
        run_dir = EXPERIMENTS_DIR / f"{variant}_{suffix}{timestamp}"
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
    s1_hash = sha256_file(s1_dest)
    s2_hash = sha256_file(s2_dest)
    _log.info("Copied Stage 1 detections (%s) and Stage 2 NMS detections (%s)", s1_dest.name, s2_dest.name)

    # 3. Check Swin6 Checkpoint and Precomputed Embeddings
    ckpt_path = candidate_checkpoint or DEFAULT_CANDIDATE_CKPT
    ckpt_exists = ckpt_path.exists()
    ckpt_hash = sha256_file(ckpt_path) if ckpt_exists else None

    # Resolve embeddings
    resolved_emb_path = None
    if embeddings_path is not None:
        resolved_emb_path = Path(embeddings_path)
    elif DEFAULT_CANDIDATE_EMB.exists():
        resolved_emb_path = DEFAULT_CANDIDATE_EMB
    elif (BASELINE_RUN_DIR / "stage_2b_embeddings.parquet").exists():
        resolved_emb_path = BASELINE_RUN_DIR / "stage_2b_embeddings.parquet"

    emb_dest = None
    emb_hash = None
    is_appearance_assisted = False

    if swin6_relink:
        if resolved_emb_path is not None and resolved_emb_path.exists() and not motion_only:
            emb_dest = run_dir / "stage_2b_embeddings.parquet"
            shutil.copy2(resolved_emb_path, emb_dest)
            emb_hash = sha256_file(emb_dest)
            is_appearance_assisted = True
            _log.info(
                "[C3-B] Copied Swin6 embeddings from %s to %s (SHA256: %s)",
                resolved_emb_path, emb_dest.name, emb_hash,
            )
        elif motion_only:
            _log.warning(
                "[C3-B] Explicit --motion-only selected. Offline linking will run WITHOUT appearance features."
            )
            is_appearance_assisted = False
        else:
            raise FileNotFoundError(
                f"[C3-B LOUD-FAIL] Swin6 embeddings not found at {resolved_emb_path}. "
                "Per safety rules: cannot silently fall back to motion-only. "
                "Provide valid embeddings via --embeddings-path or pass --motion-only explicitly."
            )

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
    timings["stage_3_forward"] = round(time.perf_counter() - t_stage, 3)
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
    timings["stage_4_backward"] = round(time.perf_counter() - t_stage, 3)
    _log.info("Stage 4 completed in %.2fs -> %s", timings["stage_4_backward"], s4_out)

    # Stage 5: Track Merge
    _log.info("Running Stage 5 (Track Merge)...")
    t_stage = time.perf_counter()
    s5_out = s5.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_5_merge"] = round(time.perf_counter() - t_stage, 3)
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
    timings["stage_6_relink"] = round(time.perf_counter() - t_stage, 3)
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
    timings["stage_7_backfill"] = round(time.perf_counter() - t_stage, 3)
    _log.info("Stage 7 completed in %.2fs -> %s", timings["stage_7_backfill"], s7_out)

    # Stage 8: Smoothing
    _log.info("Running Stage 8 (Smoothing)...")
    t_stage = time.perf_counter()
    s8_out = s8.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_8_smooth"] = round(time.perf_counter() - t_stage, 3)
    _log.info("Stage 8 completed in %.2fs -> %s", timings["stage_8_smooth"], s8_out)

    # Stage 9: Final Emit
    _log.info("Running Stage 9 (Final Emit)...")
    t_stage = time.perf_counter()
    s9_out = s9.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_9_emit"] = round(time.perf_counter() - t_stage, 3)
    _log.info("Stage 9 completed in %.2fs -> %s", timings["stage_9_emit"], s9_out)

    total_wall_clock = round(time.perf_counter() - t0, 3)
    timings["total_wall_clock"] = total_wall_clock

    # Compute per-stage metrics
    s3_metrics = compute_trajectory_metrics(s3_out)
    s5_metrics = compute_trajectory_metrics(s5_out)
    s6_metrics = compute_trajectory_metrics(s6_out)
    s7_metrics = compute_trajectory_metrics(s7_out)
    s9_metrics = compute_trajectory_metrics(s9_out)

    # Run classification
    if swin6_relink and is_appearance_assisted:
        run_class = "OFFLINE_APPEARANCE_VERIFIED"
    elif swin6_relink:
        run_class = "PRELIMINARY_MOTION_ONLY"
    else:
        run_class = "OCSORT_ONLINE_ONLY"

    # Build manifest
    manifest = {
        "variant": variant,
        "timestamp": timestamp,
        "git_commit": get_git_commit(),
        "run_dir": str(run_dir.resolve()),
        "video_path": str(video_path),
        "video_sha256": video_hash,
        "stage_1_detections_sha256": s1_hash,
        "stage_2_nms_detections_sha256": s2_hash,
        "swin6_checkpoint_path": str(ckpt_path) if ckpt_exists else None,
        "swin6_checkpoint_sha256": ckpt_hash,
        "embeddings_path": str(emb_dest) if emb_dest else None,
        "embeddings_sha256": emb_hash,
        "swin6_relink_active": swin6_relink,
        "appearance_assisted": is_appearance_assisted,
        "run_classification": run_class,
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
            "SWIN6_RELINK_MIN_APP_COUNT": 3,
        },
        "overlay_rendering": {
            "enabled": render_overlay,
            "rendered": False,
            "overlay_path": None,
            "overlay_sha256": None,
            "error": None,
        },
    }

    # Optional automated overlay rendering (Phase 7)
    if render_overlay:
        _log.info("[Phase 7] Rendering tracking overlay video...")
        try:
            from src.exp_det_track.render_overlay import render
            overlay_file = run_dir / "tracking_overlay.mp4"
            render(
                exp_id=str(run_dir.resolve()),
                video_path=str(video_path),
                out_path=str(overlay_file),
            )
            if overlay_file.exists() and overlay_file.stat().st_size > 0:
                manifest["overlay_rendering"]["rendered"] = True
                manifest["overlay_rendering"]["overlay_path"] = str(overlay_file)
                manifest["overlay_rendering"]["overlay_sha256"] = sha256_file(overlay_file)
                _log.info("[Phase 7] Overlay video successfully rendered: %s", overlay_file)
            else:
                manifest["overlay_rendering"]["error"] = "Rendered video file is empty or missing"
        except Exception as exc:
            _log.error("[Phase 7] Overlay rendering failed: %s", exc)
            manifest["overlay_rendering"]["error"] = str(exc)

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
    parser.add_argument("--embeddings-path", default=None, help="Explicit path to stage_2b_embeddings.parquet")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CANDIDATE_CKPT), help="Path to Swin6 candidate checkpoint")
    parser.add_argument("--output-dir", default=None, help="Explicit output directory for run")
    parser.add_argument("--motion-only", action="store_true", help="Run C3-B as motion-only without appearance")
    parser.add_argument("--render-overlay", action="store_true", help="Automatically render output tracking overlay video")
    parser.add_argument("--force-rerun", action="store_true", help="Force rerun stages")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    emb_path = Path(args.embeddings_path) if args.embeddings_path else None
    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    out_dir = Path(args.output_dir) if args.output_dir else None

    runs = {}
    if args.variant in ("C3-A", "all"):
        runs["C3-A"] = run_variant(
            "C3-A",
            video_path,
            swin6_relink=False,
            force_rerun=args.force_rerun,
            output_dir=out_dir if args.variant == "C3-A" else None,
            render_overlay=args.render_overlay,
        )

    if args.variant in ("C3-B", "all"):
        runs["C3-B"] = run_variant(
            "C3-B",
            video_path,
            swin6_relink=True,
            force_rerun=args.force_rerun,
            embeddings_path=emb_path,
            candidate_checkpoint=ckpt_path,
            output_dir=out_dir if args.variant == "C3-B" else None,
            render_overlay=args.render_overlay,
            motion_only=args.motion_only,
        )

    _log.info("ALL REQUESTED RUNS FINISHED.")
    for k, v in runs.items():
        _log.info("  %s: %s", k, v)


if __name__ == "__main__":
    main()

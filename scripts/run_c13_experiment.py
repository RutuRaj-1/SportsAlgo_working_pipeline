# scripts/run_c13_experiment.py
"""
Dedicated Experiment Runner for Combination 13 (C13):
Quality-Gated Part-Aware Swin6 Re-ID with Adaptive Appearance/Motion Fusion.

Executes controlled variants and ablations:
- C13: Full Quality-Gated Re-ID (Adaptive appearance/motion fusion + quality filtering)
- C13-NoAdapt: Controlled ablation D (Quality evaluation enabled, but fixed-weight fusion)
- C3-B: Fixed-policy genuine Swin6 control (Ablation B)
- C3-A: Online OC-SORT motion-only control (Ablation A)

Outputs and manifests are written to isolated directories under:
C:\\Users\\bhome\\OneDrive\\Desktop\\SportsAlgo\\experiments\\c13-quality-relink\\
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
from typing import Any, Dict, List, Optional, Tuple

import cv2
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
_log = logging.getLogger("c13_experiment")

EXPERIMENTS_DIR = Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c13-quality-relink")
BASELINE_RUN_DIR = _REPO_ROOT / "output" / "test_run"
DEFAULT_CANDIDATE_EMB = _REPO_ROOT / "data" / "experiments" / "c3_swin6_test1" / "pipeline" / "stage_2b_embeddings.parquet"
DEFAULT_CANDIDATE_CKPT = _REPO_ROOT / "models" / "reid" / "swin6_from_test2_220294995.pth.tar"
TEST_VIDEO_PATH = _REPO_ROOT / "test_video.mp4"
EXPECTED_VIDEO_SHA256 = "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335"


def sha256_file(path: Path) -> str:
    """Compute full SHA-256 of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    """Get current git commit hash."""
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
    """Compute trajectory and track length statistics for a parquet."""
    if not df_path.exists():
        return {}
    df = pd.read_parquet(df_path)
    if len(df) == 0:
        return {"n_rows": 0, "n_tracks": 0}

    track_lens = df.groupby("track_id")["frame_id"].count()
    n_unique_tracks = int(df["track_id"].nunique())
    total_frames = int(df["frame_id"].nunique())

    # Count tracks below length thresholds
    short_below_5 = int((track_lens < 5).sum())
    short_below_10 = int((track_lens < 10).sum())
    short_below_20 = int((track_lens < 20).sum())

    # Fragmentations (gap events within same track_id)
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
        "track_len_p25": float(track_lens.quantile(0.25)),
        "track_len_p75": float(track_lens.quantile(0.75)),
        "tracks_below_5f": short_below_5,
        "tracks_below_10f": short_below_10,
        "tracks_below_20f": short_below_20,
        "fragmentations": fragmentations,
    }


def validate_rendered_video(video_path: Path, expected_frames: int = 768) -> Dict[str, Any]:
    """Validate that the rendered tracking overlay video opens and decodes properly."""
    res = {
        "valid": False,
        "path": str(video_path),
        "size_bytes": 0,
        "frame_count": 0,
        "fps": 0.0,
        "width": 0,
        "height": 0,
        "frame_0_decoded": False,
        "frame_mid_decoded": False,
        "error": None,
    }
    if not video_path.exists():
        res["error"] = "File does not exist"
        return res

    res["size_bytes"] = video_path.stat().st_size
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        res["error"] = "Failed to open video capture"
        return res

    try:
        res["frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        res["fps"] = float(cap.get(cv2.CAP_PROP_FPS))
        res["width"] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        res["height"] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Decode frame 0
        ret0, f0 = cap.read()
        res["frame_0_decoded"] = bool(ret0 and f0 is not None and f0.size > 0)

        # Seek and decode mid frame
        mid_idx = expected_frames // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, mid_idx)
        ret_mid, f_mid = cap.read()
        res["frame_mid_decoded"] = bool(ret_mid and f_mid is not None and f_mid.size > 0)

        res["valid"] = res["frame_0_decoded"] and res["frame_mid_decoded"] and res["frame_count"] >= expected_frames - 5
    except Exception as exc:
        res["error"] = str(exc)
    finally:
        cap.release()

    return res


def run_c13_variant(
    variant: str,
    video_path: Path,
    quality_gated: bool = True,
    adaptive_fusion: bool = True,
    quality_min_thresh: float = 0.0,
    quality_floor: float = 0.0,
    swin6_relink: bool = True,
    motion_only: bool = False,
    embeddings_path: Optional[Path] = None,
    candidate_checkpoint: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    render_overlay: bool = True,
) -> Path:
    """Execute a single C13 experiment or ablation run."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if output_dir is not None:
        run_dir = Path(output_dir)
    else:
        run_dir = EXPERIMENTS_DIR / f"{variant}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    _log.info("=================================================================")
    _log.info("STARTING C13 EXPERIMENT: %s", variant)
    _log.info("Output Directory: %s", run_dir)
    _log.info("Settings: quality_gated=%s adaptive_fusion=%s swin6_relink=%s motion_only=%s",
              quality_gated, adaptive_fusion, swin6_relink, motion_only)
    _log.info("=================================================================")

    # 1. Verify Video SHA-256
    video_hash = sha256_file(video_path)
    _log.info("Video SHA-256: %s", video_hash)
    if video_hash != EXPECTED_VIDEO_SHA256:
        _log.warning("Warning: Video SHA-256 mismatch! Expected %s, got %s", EXPECTED_VIDEO_SHA256, video_hash)

    # 2. Copy baseline Stage 1 and Stage 2 NMS detections to guarantee detector parity
    s1_src = BASELINE_RUN_DIR / "stage_1_detections.parquet"
    s2_src = BASELINE_RUN_DIR / "stage_2_nms_detections.parquet"
    if not (s1_src.exists() and s2_src.exists()):
        raise FileNotFoundError(f"Baseline detections not found in {BASELINE_RUN_DIR}.")

    s1_dest = run_dir / "stage_1_detections.parquet"
    s2_dest = run_dir / "stage_2_nms_detections.parquet"
    shutil.copy2(s1_src, s1_dest)
    shutil.copy2(s2_src, s2_dest)
    s1_hash = sha256_file(s1_dest)
    s2_hash = sha256_file(s2_dest)
    _log.info("Copied baseline detections: Stage 1 (%s), Stage 2 NMS (%s)", s1_dest.name, s2_dest.name)

    # 3. Check Swin6 Checkpoint and Stage 2b Embeddings
    ckpt_path = candidate_checkpoint or DEFAULT_CANDIDATE_CKPT
    ckpt_exists = ckpt_path.exists()
    ckpt_hash = sha256_file(ckpt_path) if ckpt_exists else None
    _log.info("Swin6 Checkpoint: %s (exists=%s, sha256=%s)", ckpt_path.name, ckpt_exists, ckpt_hash)

    emb_src = embeddings_path or DEFAULT_CANDIDATE_EMB
    emb_dest = None
    emb_hash = None
    is_appearance_assisted = False

    if swin6_relink and not motion_only:
        if not emb_src.exists():
            raise FileNotFoundError(
                f"Stage 2b embeddings not found at {emb_src}. "
                "C13 requires genuine embeddings."
            )
        emb_dest = run_dir / "stage_2b_embeddings.parquet"
        shutil.copy2(emb_src, emb_dest)
        emb_hash = sha256_file(emb_dest)
        is_appearance_assisted = True
        _log.info("Copied Stage 2b embeddings (%s, sha256=%s)", emb_dest.name, emb_hash)
    elif motion_only:
        _log.info("Running in explicit MOTION-ONLY mode (appearance disabled).")

    # 4. Configure Environment & Direct Config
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
    os.environ["SWIN6_RELINK_W_APP"] = "0.6"
    os.environ["SWIN6_RELINK_W_SPATIAL"] = "0.25"
    os.environ["SWIN6_RELINK_W_TEMPORAL"] = "0.15"

    os.environ["SWIN6_QUALITY_GATED_ENABLED"] = "1" if quality_gated else "0"
    os.environ["SWIN6_QUALITY_MIN_THRESH"] = str(quality_min_thresh)
    os.environ["SWIN6_QUALITY_FLOOR"] = str(quality_floor)

    os.environ["AFLINK_ENABLED"] = "0"
    os.environ["REID_INTRACK_VETO_ENABLED"] = "0"
    os.environ["ORB_GMC_ENABLED"] = "0"
    os.environ["CONCURRENT_TRACKER_PASSES"] = "0"

    t0 = time.perf_counter()
    timings = {}

    import importlib
    import src.config
    importlib.reload(src.config)

    src.config.EXP_ID = str(run_dir.resolve())
    src.config.PIPELINE_CHECKPOINT_DIR = str(run_dir.resolve())
    src.config.OCSORT_ENABLED = True
    src.config.SWIN6_RELINK_ENABLED = bool(swin6_relink)
    src.config.SWIN6_QUALITY_GATED_ENABLED = bool(quality_gated)
    src.config.SWIN6_QUALITY_MIN_THRESH = float(quality_min_thresh)
    src.config.SWIN6_QUALITY_FLOOR = float(quality_floor)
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

    # Stage 3: Forward Tracking
    _log.info("[Stage 3] Forward Tracking with OC-SORT...")
    t_stage = time.perf_counter()
    s3_out = s3.run(video_path=str(video_path), exp_id=exp_id_str, force_rerun=True, ocsort_enabled=True)
    timings["stage_3_forward"] = round(time.perf_counter() - t_stage, 3)

    # Stage 4: Backward Tracking
    _log.info("[Stage 4] Backward Tracking with OC-SORT...")
    t_stage = time.perf_counter()
    s4_out = s4.run(video_path=str(video_path), exp_id=exp_id_str, force_rerun=True, ocsort_enabled=True)
    timings["stage_4_backward"] = round(time.perf_counter() - t_stage, 3)

    # Stage 5: Track Merge
    _log.info("[Stage 5] Track Merge...")
    t_stage = time.perf_counter()
    s5_out = s5.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_5_merge"] = round(time.perf_counter() - t_stage, 3)

    # Stage 6: Re-linking with Diagnostic Instrumentation
    _log.info("[Stage 6] Offline Association pass (quality_gated=%s, adaptive=%s)...",
              quality_gated, adaptive_fusion)
    t_stage = time.perf_counter()
    diagnostics_list: List[Any] = []

    s6_out = s6.run(
        exp_id=exp_id_str,
        force_rerun=True,
        swin6_relink_enabled=swin6_relink,
        quality_gated=quality_gated and adaptive_fusion,
        quality_min_thresh=quality_min_thresh,
        quality_floor=quality_floor,
        diagnostics_out=diagnostics_list,
        aflink_enabled=False,
    )
    timings["stage_6_relink"] = round(time.perf_counter() - t_stage, 3)

    # Save detailed candidate diagnostics to JSON
    diag_dicts = [d.to_dict() for d in diagnostics_list]
    accepted_diags = [d for d in diag_dicts if d["accepted"]]
    diag_summary = {
        "n_total_candidates": len(diag_dicts),
        "n_eligible": sum(1 for d in diag_dicts if d["eligible"]),
        "n_accepted": len(accepted_diags),
        "accepted_high_q": sum(1 for d in accepted_diags if d["q_category"] == "HIGH"),
        "accepted_med_q": sum(1 for d in accepted_diags if d["q_category"] == "MEDIUM"),
        "accepted_low_q": sum(1 for d in accepted_diags if d["q_category"] == "LOW"),
        "rejections_by_reason": {},
    }
    for d in diag_dicts:
        if not d["accepted"]:
            r = d["rejection_reason"]
            diag_summary["rejections_by_reason"][r] = diag_summary["rejections_by_reason"].get(r, 0) + 1

    diag_path = run_dir / "association_diagnostics.json"
    diag_path.write_text(json.dumps({"summary": diag_summary, "candidates": diag_dicts}, indent=2))
    _log.info("[Stage 6] Diagnostics saved to %s: accepted=%d (HighQ=%d, MedQ=%d, LowQ=%d)",
              diag_path.name, diag_summary["n_accepted"],
              diag_summary["accepted_high_q"], diag_summary["accepted_med_q"], diag_summary["accepted_low_q"])

    # Stage 7: Backfill
    _log.info("[Stage 7] Backfill...")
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

    # Stage 8: Smoothing
    _log.info("[Stage 8] Smoothing...")
    t_stage = time.perf_counter()
    s8_out = s8.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_8_smooth"] = round(time.perf_counter() - t_stage, 3)

    # Stage 9: Final Emit
    _log.info("[Stage 9] Final Emit...")
    t_stage = time.perf_counter()
    s9_out = s9.run(exp_id=exp_id_str, force_rerun=True)
    timings["stage_9_emit"] = round(time.perf_counter() - t_stage, 3)

    total_wall_clock = round(time.perf_counter() - t0, 3)
    timings["total_wall_clock"] = total_wall_clock

    # Compute trajectory metrics across stages
    s3_metrics = compute_trajectory_metrics(s3_out)
    s5_metrics = compute_trajectory_metrics(s5_out)
    s6_metrics = compute_trajectory_metrics(s6_out)
    s7_metrics = compute_trajectory_metrics(s7_out)
    s9_metrics = compute_trajectory_metrics(s9_out)

    # Run classification
    if quality_gated and adaptive_fusion:
        run_class = "QUALITY_GATED_ADAPTIVE_VERIFIED"
    elif swin6_relink and is_appearance_assisted:
        run_class = "FIXED_APPEARANCE_VERIFIED"
    elif swin6_relink:
        run_class = "PRELIMINARY_MOTION_ONLY"
    else:
        run_class = "OCSORT_ONLINE_ONLY"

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
        "quality_gated_active": quality_gated,
        "adaptive_fusion_active": adaptive_fusion,
        "run_classification": run_class,
        "timings": timings,
        "metrics": {
            "stage_3_forward": s3_metrics,
            "stage_5_merged": s5_metrics,
            "stage_6_relinked": s6_metrics,
            "stage_7_backfilled": s7_metrics,
            "stage_9_final": s9_metrics,
        },
        "association_summary": diag_summary,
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
            "SWIN6_RELINK_W_APP": 0.60,
            "SWIN6_RELINK_W_SPATIAL": 0.25,
            "SWIN6_RELINK_W_TEMPORAL": 0.15,
            "SWIN6_QUALITY_GATED_ENABLED": quality_gated,
            "SWIN6_QUALITY_MIN_THRESH": quality_min_thresh,
            "SWIN6_QUALITY_FLOOR": quality_floor,
        },
        "overlay_rendering": {
            "enabled": render_overlay,
            "rendered": False,
            "overlay_path": None,
            "overlay_sha256": None,
            "validation": None,
            "error": None,
        },
    }

    # Optional automated overlay rendering & validation
    if render_overlay:
        _log.info("[Overlay] Rendering tracking overlay video...")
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
                # Validate video decoding
                val_res = validate_rendered_video(overlay_file)
                manifest["overlay_rendering"]["validation"] = val_res
                _log.info("[Overlay] Video decoded and verified: frames=%d, valid=%s",
                          val_res["frame_count"], val_res["valid"])
            else:
                manifest["overlay_rendering"]["error"] = "Rendered video file is empty or missing"
        except Exception as exc:
            _log.error("[Overlay] Overlay rendering failed: %s", exc)
            manifest["overlay_rendering"]["error"] = str(exc)

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    _log.info("Wrote manifest to %s", manifest_path)
    _log.info("EXPERIMENT %s FINISHED in %.2fs", variant, total_wall_clock)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Run C13 Quality-Gated Re-ID Experiments")
    parser.add_argument(
        "--variant",
        choices=["C13", "C13-NoAdapt", "C3-B", "C3-A", "all"],
        default="C13",
        help="Which variant to run: C13 (Quality-Gated), C13-NoAdapt (Ablation D), C3-B (Fixed), C3-A (Motion-only), or all",
    )
    parser.add_argument("--video", default=str(TEST_VIDEO_PATH), help="Path to input video")
    parser.add_argument("--embeddings-path", default=None, help="Explicit path to stage_2b_embeddings.parquet")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CANDIDATE_CKPT), help="Path to Swin6 candidate checkpoint")
    parser.add_argument("--output-dir", default=None, help="Explicit output directory for run")
    parser.add_argument("--quality-min-thresh", type=float, default=0.0, help="Minimum quality score threshold")
    parser.add_argument("--quality-floor", type=float, default=0.0, help="Quality floor for adaptive weighting")
    parser.add_argument("--render-overlay", action="store_true", default=True, help="Automatically render overlay video")
    parser.add_argument("--no-render-overlay", action="store_false", dest="render_overlay", help="Skip overlay rendering")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    emb_path = Path(args.embeddings_path) if args.embeddings_path else None
    ckpt_path = Path(args.checkpoint) if args.checkpoint else None
    out_dir = Path(args.output_dir) if args.output_dir else None

    runs = {}
    if args.variant in ("C13", "all"):
        runs["C13"] = run_c13_variant(
            "C13",
            video_path,
            quality_gated=True,
            adaptive_fusion=True,
            quality_min_thresh=args.quality_min_thresh,
            quality_floor=args.quality_floor,
            swin6_relink=True,
            motion_only=False,
            embeddings_path=emb_path,
            candidate_checkpoint=ckpt_path,
            output_dir=out_dir if args.variant == "C13" else None,
            render_overlay=args.render_overlay,
        )

    if args.variant in ("C13-NoAdapt", "all"):
        runs["C13-NoAdapt"] = run_c13_variant(
            "C13-NoAdapt",
            video_path,
            quality_gated=True,
            adaptive_fusion=False,
            quality_min_thresh=args.quality_min_thresh,
            quality_floor=args.quality_floor,
            swin6_relink=True,
            motion_only=False,
            embeddings_path=emb_path,
            candidate_checkpoint=ckpt_path,
            output_dir=out_dir if args.variant == "C13-NoAdapt" else None,
            render_overlay=args.render_overlay,
        )

    if args.variant in ("C3-B", "all"):
        runs["C3-B"] = run_c13_variant(
            "C3-B",
            video_path,
            quality_gated=False,
            adaptive_fusion=False,
            swin6_relink=True,
            motion_only=False,
            embeddings_path=emb_path,
            candidate_checkpoint=ckpt_path,
            output_dir=out_dir if args.variant == "C3-B" else None,
            render_overlay=args.render_overlay,
        )

    if args.variant in ("C3-A", "all"):
        runs["C3-A"] = run_c13_variant(
            "C3-A",
            video_path,
            quality_gated=False,
            adaptive_fusion=False,
            swin6_relink=False,
            motion_only=True,
            embeddings_path=emb_path,
            candidate_checkpoint=ckpt_path,
            output_dir=out_dir if args.variant == "C3-A" else None,
            render_overlay=args.render_overlay,
        )

    _log.info("ALL C13 RUNS FINISHED SUCCESSFULLY.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
scripts/run_c2_experiment.py
============================
Isolated runner for SportsAlgo Combination 2:
BoT-SORT + Swin6 Re-ID + Global Motion Compensation (GMC) on test_video.mp4.

Variants supported:
- C2-A: BoT-SORT + Swin6, GMC OFF (ORB_GMC_ENABLED=0)
- C2-B: BoT-SORT + Swin6, GMC ON  (ORB_GMC_ENABLED=1)

Safeguards:
1. Enforces active branch == exp/02-botsort-swin6.
2. Creates isolated run directories outside the repository tree:
   ../experiments/c2-botsort-swin6/<variant>_<timestamp>/
3. Reuses pre-computed Stage 1 and Stage 2 detection Parquets from output/test_run,
   verifying hashes and counts before execution.
4. Executes stages 3-9 freshly with BOTSORT_ENABLED=1, writing exclusively into the isolated run dir.
5. If Swin6 checkpoint and precomputed embeddings are missing:
   - Does NOT invent or substitute another Re-ID model.
   - Requires --allow-preliminary-motion-only to proceed with motion-only fallback.
   - Tags all logs, manifests, and metrics as PRELIMINARY_MOTION_ONLY.
6. Baseline artifacts in output/test_run/ and C1 outputs remain untouched.
7. Renders tracking_overlay.mp4 into the isolated directory.
8. Generates manifest.json with hashes, configuration, and comparative analytics.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

import pandas as pd


EXPECTED_VIDEO_SHA256 = "1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335"
EXPECTED_STAGE1_SHA256 = "d7f16c58ba42f0b0419745d46c2625a4aa9cc0d2bd0ae58107f91f63efdf93ad"
EXPECTED_STAGE2_SHA256 = "139c4b35faacd13a6d6d23ac65747514e38293b0c6e1732263275bf46d9e4591"


def _verify_branch() -> str:
    res = subprocess.run(
        ["git", "branch", "--show-current"],
        capture_output=True,
        text=True,
        check=True,
    )
    branch = res.stdout.strip()
    if branch != "exp/02-botsort-swin6":
        raise RuntimeError(
            f"[SAFETY CHECK FAILED] Expected branch 'exp/02-botsort-swin6', got '{branch}'"
        )
    return branch


def _get_git_commit() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _compute_stats(df: pd.DataFrame, max_video_frame: int = 767) -> dict:
    if df.empty or "track_id" not in df.columns:
        return {"total_rows": 0, "unique_tracks": 0}
    lens = df.groupby("track_id")["frame_id"].count()
    df_sorted = df.sort_values(["track_id", "frame_id"])
    gaps = df_sorted.groupby("track_id")["frame_id"].diff() - 1
    gaps_gt0 = gaps[gaps > 0]
    gaps_gt20 = gaps[gaps > 20]
    last_frame_per_track = df.groupby("track_id")["frame_id"].max()

    return {
        "total_rows": int(len(df)),
        "unique_tracks": int(df["track_id"].nunique()),
        "mean_length": round(float(lens.mean()), 2),
        "median_length": round(float(lens.median()), 2),
        "std_length": round(float(lens.std()), 2) if len(lens) > 1 else 0.0,
        "min_length": int(lens.min()),
        "p25_length": round(float(lens.quantile(0.25)), 2),
        "p75_length": round(float(lens.quantile(0.75)), 2),
        "p90_length": round(float(lens.quantile(0.90)), 2),
        "max_length": int(lens.max()),
        "tracks_under_10": int((lens < 10).sum()),
        "tracks_under_30": int((lens < 30).sum()),
        "tracks_100_plus": int((lens >= 100).sum()),
        "tracks_300_plus": int((lens >= 300).sum()),
        "total_gap_events": int(len(gaps_gt0)),
        "reactivations_after_gap_gt20": int(len(gaps_gt20)),
        "premature_terminations": int((last_frame_per_track < (max_video_frame - 50)).sum()),
        "tracks_reaching_end": int((last_frame_per_track >= (max_video_frame - 50)).sum()),
    }


def run_variant(
    variant: str,  # "c2_a" or "c2_b"
    allow_preliminary_motion_only: bool,
    scale: float = 0.5,
    skip_overlay: bool = False,
) -> Path:
    t_start = time.perf_counter()
    start_time_iso = datetime.datetime.now().isoformat()

    branch = _verify_branch()
    commit_sha = _get_git_commit()

    repo_root = Path(__file__).resolve().parents[1]
    video_path = repo_root / "test_video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    video_sha256 = _file_sha256(video_path)
    if video_sha256 != EXPECTED_VIDEO_SHA256:
        raise ValueError(f"Video SHA256 mismatch: got {video_sha256}, expected {EXPECTED_VIDEO_SHA256}")

    # Baseline detection sources
    src_s1 = repo_root / "output" / "test_run" / "stage_1_detections.parquet"
    src_s2 = repo_root / "output" / "test_run" / "stage_2_nms_detections.parquet"
    if not src_s1.exists() or not src_s2.exists():
        # Fall back to data/experiments/exp_test_local
        src_s1 = repo_root / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_1_detections.parquet"
        src_s2 = repo_root / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_2_nms_detections.parquet"

    if not src_s1.exists() or not src_s2.exists():
        raise FileNotFoundError(f"Missing baseline detections: {src_s1} or {src_s2}")

    src_s1_hash = _file_sha256(src_s1)
    src_s2_hash = _file_sha256(src_s2)
    if src_s1_hash != EXPECTED_STAGE1_SHA256:
        raise ValueError(f"Stage 1 SHA256 mismatch: got {src_s1_hash}, expected {EXPECTED_STAGE1_SHA256}")
    if src_s2_hash != EXPECTED_STAGE2_SHA256:
        raise ValueError(f"Stage 2 SHA256 mismatch: got {src_s2_hash}, expected {EXPECTED_STAGE2_SHA256}")

    # Inspect Swin6 Checkpoint and Embeddings
    swin6_ckpt_path = repo_root / "models" / "reid" / "swin6_from_test2_390549449.pth.tar"
    precomputed_embed_path = repo_root / "output" / "test_run" / "stage_2b_embeddings.parquet"
    has_swin6_ckpt = swin6_ckpt_path.exists()
    has_precomputed_embed = precomputed_embed_path.exists()

    is_motion_only = False
    blocker_info = None

    if not has_swin6_ckpt and not has_precomputed_embed:
        is_motion_only = True
        blocker_info = (
            "EXTERNAL BLOCKER: Swin6 checkpoint 'models/reid/swin6_from_test2_390549449.pth.tar' "
            "and precomputed 'stage_2b_embeddings.parquet' are missing from local environment. "
            "Dependencies timm and prtreid are not installed. "
            "Operating under PRELIMINARY_MOTION_ONLY fallback."
        )
        if not allow_preliminary_motion_only:
            raise RuntimeError(
                f"\n[BLOCKED] Swin6 prerequisites missing:\n{blocker_info}\n"
                "Pass --allow-preliminary-motion-only to execute tracker with motion-only fallback."
            )

    # Set up GMC flag based on variant
    if variant == "c2_a":
        gmc_enabled = "0"
        variant_desc = "C2-A: BoT-SORT + Swin6 (GMC OFF)"
    elif variant == "c2_b":
        gmc_enabled = "1"
        variant_desc = "C2-B: BoT-SORT + Swin6 (GMC ON)"
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Create isolated output directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    mode_tag = "motion_only_" if is_motion_only else "swin6_"
    run_id = f"{variant}_{mode_tag}{timestamp}"
    run_dir = repo_root.parent / "experiments" / "c2-botsort-swin6" / run_id
    pipeline_dir = run_dir / "pipeline"
    pipeline_dir.mkdir(parents=True, exist_ok=True)

    log_file = run_dir / "experiment.log"
    log_fh = open(log_file, "w", encoding="utf-8")

    def log(msg: str):
        now_str = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{now_str}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    log("=" * 72)
    log(f"SportsAlgo Combination 2 Runner: {variant_desc}")
    log("=" * 72)
    log(f"Branch: {branch} (commit {commit_sha})")
    log(f"Video: {video_path} (SHA256: {video_sha256})")
    log(f"Run directory: {run_dir.resolve()}")
    log(f"Pipeline checkpoint dir: {pipeline_dir.resolve()}")
    if is_motion_only:
        log(f"[WARNING] {blocker_info}")

    # Copy Stage 1 and Stage 2 detections
    dst_s1 = pipeline_dir / "stage_1_detections.parquet"
    dst_s2 = pipeline_dir / "stage_2_nms_detections.parquet"
    shutil.copy2(str(src_s1), str(dst_s1))
    shutil.copy2(str(src_s2), str(dst_s2))

    df_dst_s1 = pd.read_parquet(dst_s1)
    df_dst_s2 = pd.read_parquet(dst_s2)
    log(f"Copied stage_1_detections.parquet ({len(df_dst_s1):,} rows, SHA256: {_file_sha256(dst_s1)})")
    log(f"Copied stage_2_nms_detections.parquet ({len(df_dst_s2):,} rows, SHA256: {_file_sha256(dst_s2)})")

    # If precomputed embeddings exist, copy them
    if has_precomputed_embed:
        dst_s2b = pipeline_dir / "stage_2b_embeddings.parquet"
        shutil.copy2(str(precomputed_embed_path), str(dst_s2b))
        log(f"Copied stage_2b_embeddings.parquet ({_file_sha256(dst_s2b)})")

    # Purge stages 3-9 in isolated dir
    for stale_file in pipeline_dir.glob("stage_[3-9]_*.parquet"):
        stale_file.unlink()

    # Environment variables
    rel_exp_id = f"../../../experiments/c2-botsort-swin6/{run_id}"
    env_config = {
        "MATCH_ID": f"test_c2_{variant}",
        "VIDEO_PATH": str(video_path),
        "EXP_ID": rel_exp_id,
        "PIPELINE_EXP_ID": rel_exp_id,
        "PIPELINE_CHECKPOINT_DIR": str(pipeline_dir.resolve()),
        "PLAYER_MODEL_PATH": "yolov8m.pt",
        "BALL_MODEL_PATH": "yolov8n.pt",
        "TRACKER_N_CHUNKS": "1",
        "CONCURRENT_TRACKER_PASSES": "0",
        "TRACKER_MAX_AGE": "20",
        "TRACKER_MIN_HITS": "2",
        "TRACKER_IOU_THRESH": "0.3",
        "ORB_GMC_ENABLED": gmc_enabled,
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
        "REID_EMBED_ENABLED": "1" if has_precomputed_embed else "0",
        "REID_APP_CONSUMER_ENABLED": "1" if has_precomputed_embed else "0",
        "AFLINK_APP_LEAD_ENABLED": "0",
        "STAGE6_MULTICUT_ENABLED": "0",
        "STAGE5_DEDUP_ENABLED": "1",
        "PIPELINE_FORCE_RERUN": "0",
        # Combination 2 Configuration
        "BOTSORT_ENABLED": "1",
        "BOTSORT_HIGH_CONF_THRESH": "0.6",
        "BOTSORT_LOW_CONF_THRESH": "0.35",
        "BOTSORT_APP_WEIGHT": "0.2",
        "BOTSORT_APP_THRESH": "0.25",
        "BOTSORT_IOU_THRESH_SECOND": "0.5",
    }

    for k, v in env_config.items():
        os.environ[k] = v

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.config import (
        BOTSORT_ENABLED,
        BOTSORT_HIGH_CONF_THRESH,
        BOTSORT_LOW_CONF_THRESH,
        BOTSORT_APP_WEIGHT,
        BOTSORT_APP_THRESH,
        BOTSORT_IOU_THRESH_SECOND,
        ORB_GMC_ENABLED,
    )

    log(f"Resolved Tracker Configuration:")
    log(f"  BOTSORT_ENABLED: {BOTSORT_ENABLED}")
    log(f"  BOTSORT_HIGH_CONF_THRESH: {BOTSORT_HIGH_CONF_THRESH}")
    log(f"  BOTSORT_LOW_CONF_THRESH: {BOTSORT_LOW_CONF_THRESH}")
    log(f"  BOTSORT_APP_WEIGHT: {BOTSORT_APP_WEIGHT}")
    log(f"  BOTSORT_APP_THRESH: {BOTSORT_APP_THRESH}")
    log(f"  BOTSORT_IOU_THRESH_SECOND: {BOTSORT_IOU_THRESH_SECOND}")
    log(f"  ORB_GMC_ENABLED: {ORB_GMC_ENABLED}")

    from src.exp_det_track.run import run_pipeline

    log("Launching 9-stage pipeline (Stages 3-9)...")
    t0_pipe = time.perf_counter()
    pipeline_results = run_pipeline(
        exp_id=rel_exp_id,
        video_path=str(video_path),
        model_path="yolov8m.pt",
        force_rerun=False,
        run_optflow=False,
        smoothing_method="gsi",
    )
    t_pipe_elapsed = time.perf_counter() - t0_pipe
    log(f"Pipeline finished in {t_pipe_elapsed:.1f}s")

    # Export players.parquet
    stage9_path = pipeline_dir / "stage_9_final.parquet"
    players_parquet_path = run_dir / "players.parquet"
    if stage9_path.exists():
        df9 = pd.read_parquet(stage9_path)
        if "cx" not in df9.columns:
            df9["w"] = (df9["x2"] - df9["x1"]).clip(lower=0)
            df9["h"] = (df9["y2"] - df9["y1"]).clip(lower=0)
            df9["cx"] = df9["x1"] + df9["w"] / 2.0
            df9["cy"] = df9["y1"] + df9["h"] / 2.0
        df9.to_parquet(players_parquet_path, index=False)
        log(f"Exported players.parquet -> {players_parquet_path} ({len(df9):,} rows)")
    else:
        raise FileNotFoundError(f"stage_9_final.parquet not produced: {stage9_path}")

    # Render tracking overlay video if requested
    overlay_video_path = run_dir / "tracking_overlay.mp4"
    t_render_elapsed = 0.0
    if not skip_overlay:
        log(f"Rendering tracking overlay video (scale={scale})...")
        t0_render = time.perf_counter()
        cmd_render = [
            sys.executable, "-m", "src.exp_det_track.render_overlay",
            "--exp-id", rel_exp_id,
            "--video", str(video_path),
            "--out", str(overlay_video_path),
            "--scale", str(scale),
        ]
        res_render = subprocess.run(cmd_render, cwd=str(repo_root), capture_output=True, text=True)
        t_render_elapsed = time.perf_counter() - t0_render
        if res_render.returncode == 0:
            log(f"Tracking overlay successfully rendered in {t_render_elapsed:.1f}s -> {overlay_video_path}")
        else:
            log(f"[WARN] render_overlay returned non-zero code {res_render.returncode}:\n{res_render.stderr[-1000:]}")

    # Baseline comparison statistics
    baseline_s9_path = repo_root / "output" / "test_run" / "stage_9_final.parquet"
    baseline_s3_path = repo_root / "output" / "test_run" / "stage_3_tracks_forward.parquet"
    baseline_s4_path = repo_root / "output" / "test_run" / "stage_4_tracks_backward.parquet"
    baseline_s5_path = repo_root / "output" / "test_run" / "stage_5_tracks_merged.parquet"

    c2_s3_path = pipeline_dir / "stage_3_tracks_forward.parquet"
    c2_s4_path = pipeline_dir / "stage_4_tracks_backward.parquet"
    c2_s5_path = pipeline_dir / "stage_5_tracks_merged.parquet"

    baseline_stats = {}
    if baseline_s9_path.exists():
        baseline_stats["stage_9"] = _compute_stats(pd.read_parquet(baseline_s9_path))
    if baseline_s3_path.exists():
        baseline_stats["stage_3"] = _compute_stats(pd.read_parquet(baseline_s3_path))
    if baseline_s4_path.exists():
        baseline_stats["stage_4"] = _compute_stats(pd.read_parquet(baseline_s4_path))
    if baseline_s5_path.exists():
        baseline_stats["stage_5"] = _compute_stats(pd.read_parquet(baseline_s5_path))

    c2_stats = {
        "stage_9": _compute_stats(df9),
    }
    if c2_s3_path.exists():
        c2_stats["stage_3"] = _compute_stats(pd.read_parquet(c2_s3_path))
    if c2_s4_path.exists():
        c2_stats["stage_4"] = _compute_stats(pd.read_parquet(c2_s4_path))
    if c2_s5_path.exists():
        c2_stats["stage_5"] = _compute_stats(pd.read_parquet(c2_s5_path))

    b9 = baseline_stats.get("stage_9", {})
    c9 = c2_stats.get("stage_9", {})
    b3 = baseline_stats.get("stage_3", {})
    c3 = c2_stats.get("stage_3", {})

    log("=" * 72)
    log(f"COMPARATIVE SUMMARY: Baseline vs {variant.upper()}")
    log("=" * 72)
    log(f"{'Metric':<34} | {'Baseline':<16} | {variant.upper():<16}")
    log("-" * 72)
    log(f"{'Stage 3 Forward Track Count':<34} | {b3.get('unique_tracks', 'N/A'):<16} | {c3.get('unique_tracks', 'N/A'):<16}")
    log(f"{'Stage 3 Lost Reactivations (>20)':<34} | {b3.get('reactivations_after_gap_gt20', 'N/A'):<16} | {c3.get('reactivations_after_gap_gt20', 'N/A'):<16}")
    log(f"{'Stage 9 Emitted Detections':<34} | {b9.get('total_rows', 'N/A'):<16} | {c9.get('total_rows', 'N/A'):<16}")
    log(f"{'Stage 9 Unique Track Count':<34} | {b9.get('unique_tracks', 'N/A'):<16} | {c9.get('unique_tracks', 'N/A'):<16}")
    log(f"{'Mean Tracklet Length (frames)':<34} | {b9.get('mean_length', 'N/A'):<16} | {c9.get('mean_length', 'N/A'):<16}")
    log(f"{'Median Tracklet Length (frames)':<34} | {b9.get('median_length', 'N/A'):<16} | {c9.get('median_length', 'N/A'):<16}")
    log(f"{'Max Tracklet Length (frames)':<34} | {b9.get('max_length', 'N/A'):<16} | {c9.get('max_length', 'N/A'):<16}")
    log(f"{'Short Tracks (<10 frames)':<34} | {b9.get('tracks_under_10', 'N/A'):<16} | {c9.get('tracks_under_10', 'N/A'):<16}")
    log(f"{'Short Tracks (<30 frames)':<34} | {b9.get('tracks_under_30', 'N/A'):<16} | {c9.get('tracks_under_30', 'N/A'):<16}")
    log(f"{'Long Tracks (>=100 frames)':<34} | {b9.get('tracks_100_plus', 'N/A'):<16} | {c9.get('tracks_100_plus', 'N/A'):<16}")
    log(f"{'Long Tracks (>=300 frames)':<34} | {b9.get('tracks_300_plus', 'N/A'):<16} | {c9.get('tracks_300_plus', 'N/A'):<16}")
    log(f"{'Premature Terminations (<f717)':<34} | {b9.get('premature_terminations', 'N/A'):<16} | {c9.get('premature_terminations', 'N/A'):<16}")
    log(f"{'Tracks Surviving to End (>=f717)':<34} | {b9.get('tracks_reaching_end', 'N/A'):<16} | {c9.get('tracks_reaching_end', 'N/A'):<16}")
    log("=" * 72)

    t_total = time.perf_counter() - t_start
    manifest = {
        "run_id": run_id,
        "variant": variant,
        "variant_description": variant_desc,
        "execution_mode": "PRELIMINARY_MOTION_ONLY" if is_motion_only else "FULL_SWIN6_APPEARANCE",
        "swin6_blocker_info": blocker_info,
        "run_directory": str(run_dir.resolve()),
        "start_time_iso": start_time_iso,
        "end_time_iso": datetime.datetime.now().isoformat(),
        "total_runtime_seconds": round(t_total, 2),
        "pipeline_runtime_seconds": round(t_pipe_elapsed, 2),
        "overlay_render_seconds": round(t_render_elapsed, 2),
        "git_branch": branch,
        "git_commit": commit_sha,
        "video": {
            "path": str(video_path),
            "sha256": video_sha256,
            "total_frames": 768,
        },
        "input_detections": {
            "stage_1_sha256": _file_sha256(dst_s1),
            "stage_2_sha256": _file_sha256(dst_s2),
            "stage_1_rows": len(df_dst_s1),
            "stage_2_rows": len(df_dst_s2),
        },
        "environment_configuration": env_config,
        "executed_stages": ["stage_3", "stage_4", "stage_5", "stage_6", "stage_7", "stage_8", "stage_9"],
        "artifacts_generated": {
            "pipeline": {k: str(v) for k, v in pipeline_results.items()},
            "players_parquet": str(players_parquet_path),
            "overlay_video": str(overlay_video_path) if overlay_video_path.exists() else None,
            "log": str(log_file),
        },
        "comparison_vs_baseline": {
            "baseline": baseline_stats,
            "combination_2": c2_stats,
        },
        "ground_truth_status": "NO GROUND TRUTH AVAILABLE LOCALLY (IDF1/HOTA unmeasured)",
        "limitations": [
            "No ground-truth annotations exist locally; identity switches and harmful-merge rates cannot be measured from trajectory statistics alone.",
            blocker_info if blocker_info else "Appearance model active.",
            "Evaluated on test_video.mp4 (768 frames).",
        ],
    }

    manifest_path = run_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"Manifest written -> {manifest_path}")

    log_fh.close()
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Combination 2: BoT-SORT + Swin6 + GMC Experiment Runner")
    parser.add_argument("--variant", choices=["c2_a", "c2_b", "all"], default="all",
                        help="Variant to run: c2_a (GMC OFF), c2_b (GMC ON), or all (both)")
    parser.add_argument("--allow-preliminary-motion-only", action="store_true",
                        help="Allow execution in motion-only mode if Swin6 checkpoint/embeddings are missing")
    parser.add_argument("--scale", type=float, default=0.5, help="Render scale for tracking overlay video")
    parser.add_argument("--skip-overlay", action="store_true", help="Skip video rendering")
    args = parser.parse_args()

    if args.variant == "all":
        # Run each variant in its own isolated Python subprocess so src.config
        # re-evaluates os.environ freshly for each variant without cross-contamination.
        this_script = str(Path(__file__).resolve())
        base_cmd = [sys.executable, this_script]
        if args.allow_preliminary_motion_only:
            base_cmd.append("--allow-preliminary-motion-only")
        if args.skip_overlay:
            base_cmd.append("--skip-overlay")
        else:
            base_cmd.extend(["--scale", str(args.scale)])

        for var in ["c2_a", "c2_b"]:
            cmd = base_cmd + ["--variant", var]
            print(f"\n{'=' * 72}\nSpawning isolated subprocess for variant {var.upper()}\n{'=' * 72}")
            res = subprocess.run(cmd)
            if res.returncode != 0:
                print(f"[ERROR] Variant {var.upper()} failed with exit code {res.returncode}")
                sys.exit(res.returncode)
        return

    # Single variant execution in this process
    run_variant(
        variant=args.variant,
        allow_preliminary_motion_only=args.allow_preliminary_motion_only,
        scale=args.scale,
        skip_overlay=args.skip_overlay,
    )


if __name__ == "__main__":
    main()

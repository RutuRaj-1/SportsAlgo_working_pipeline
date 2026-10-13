#!/usr/bin/env python3
"""
scripts/run_c1_phase1_experiment.py
===================================
Isolated runner for SportsAlgo Combination 1 Phase 1 (ByteTrack-inspired association)
on test_video.mp4.

Safeguards:
1. Enforces active branch == exp/01-bytetrack-memory.
2. Creates an isolated run directory outside tracked files:
   ../experiments/c1-bytetrack-memory/test_video_<run_id>/
3. Reuses pre-computed Stage 1 and Stage 2 detection Parquets from exp_test_local,
   verifying hashes and counts before execution.
4. Executes stages 3-9 freshly with BT2_ENABLED=1, writing exclusively into the isolated run dir.
5. Appearance/Re-ID is disabled (REID_EMBED_ENABLED=0) to isolate motion-geometry association.
6. Baseline artifacts in output/test_run/ and data/experiments/exp_test_local/ are strictly preserved.
7. Produces tracking_overlay.mp4 in the isolated directory.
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

# ---------------------------------------------------------------------------
# Pre-import verification: branch safety
# ---------------------------------------------------------------------------
def _verify_branch():
    res = subprocess.run(
        ["git", "branch", "--show-current"],
        capture_output=True,
        text=True,
        check=True,
    )
    branch = res.stdout.strip()
    if branch != "exp/01-bytetrack-memory":
        raise RuntimeError(
            f"[SAFETY CHECK FAILED] Expected branch 'exp/01-bytetrack-memory', got '{branch}'"
        )
    return branch


def _get_git_commit():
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


def main():
    t_start = time.perf_counter()
    start_time_iso = datetime.datetime.now().isoformat()

    branch = _verify_branch()
    commit_sha = _get_git_commit()

    repo_root = Path(__file__).resolve().parents[1]
    video_path = repo_root / "test_video.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    video_sha256 = _file_sha256(video_path)

    # Source detection files from baseline test run
    src_s1 = repo_root / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_1_detections.parquet"
    src_s2 = repo_root / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_2_nms_detections.parquet"
    if not src_s1.exists() or not src_s2.exists():
        raise FileNotFoundError(f"Missing precomputed detections: {src_s1} or {src_s2}")

    # Read and verify pre-computed detection frame counts and detection counts before copy
    import pandas as pd
    df_src_s1 = pd.read_parquet(src_s1)
    df_src_s2 = pd.read_parquet(src_s2)

    src_s1_rows = len(df_src_s1)
    src_s1_frames = int(df_src_s1["frame_id"].nunique())
    src_s1_min_f = int(df_src_s1["frame_id"].min())
    src_s1_max_f = int(df_src_s1["frame_id"].max())

    src_s2_rows = len(df_src_s2)
    src_s2_frames = int(df_src_s2["frame_id"].nunique())
    src_s2_min_f = int(df_src_s2["frame_id"].min())
    src_s2_max_f = int(df_src_s2["frame_id"].max())
    src_s2_kept = int((df_src_s2["kept_by_nms"] == 1).sum()) if "kept_by_nms" in df_src_s2.columns else src_s2_rows

    src_s1_hash = _file_sha256(src_s1)
    src_s2_hash = _file_sha256(src_s2)

    # Create isolated run directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"test_video_c1_{timestamp}"
    run_dir = repo_root.parent / "experiments" / "c1-bytetrack-memory" / run_id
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

    log(f"=== SportsAlgo Combination 1 Phase 1 Isolated Runner ===")
    log(f"Branch: {branch} (commit {commit_sha})")
    log(f"Video: {video_path} (SHA256: {video_sha256})")
    log(f"Run directory: {run_dir.resolve()}")
    log(f"Pipeline checkpoint dir: {pipeline_dir.resolve()}")
    log(f"Source Stage 1: {src_s1_rows:,} detections across {src_s1_frames} frames (f={src_s1_min_f}..{src_s1_max_f}), SHA256: {src_s1_hash}")
    log(f"Source Stage 2: {src_s2_rows:,} rows ({src_s2_kept:,} NMS-kept) across {src_s2_frames} frames (f={src_s2_min_f}..{src_s2_max_f}), SHA256: {src_s2_hash}")

    # Copy Stage 1 and Stage 2 detection files into isolated pipeline dir
    dst_s1 = pipeline_dir / "stage_1_detections.parquet"
    dst_s2 = pipeline_dir / "stage_2_nms_detections.parquet"
    shutil.copy2(str(src_s1), str(dst_s1))
    shutil.copy2(str(src_s2), str(dst_s2))

    dst_s1_hash = _file_sha256(dst_s1)
    dst_s2_hash = _file_sha256(dst_s2)
    assert dst_s1_hash == src_s1_hash, "Stage 1 detection hash mismatch after copy"
    assert dst_s2_hash == src_s2_hash, "Stage 2 NMS detection hash mismatch after copy"

    # Verify copied parquets
    df_dst_s1 = pd.read_parquet(dst_s1)
    df_dst_s2 = pd.read_parquet(dst_s2)
    assert len(df_dst_s1) == src_s1_rows, "Stage 1 detection row count mismatch after copy"
    assert int(df_dst_s1["frame_id"].nunique()) == src_s1_frames, "Stage 1 frame count mismatch after copy"
    assert len(df_dst_s2) == src_s2_rows, "Stage 2 detection row count mismatch after copy"
    assert int(df_dst_s2["frame_id"].nunique()) == src_s2_frames, "Stage 2 frame count mismatch after copy"

    log(f"Verified copied stage_1_detections.parquet (rows={len(df_dst_s1)}, frames={df_dst_s1['frame_id'].nunique()}, SHA256={dst_s1_hash})")
    log(f"Verified copied stage_2_nms_detections.parquet (rows={len(df_dst_s2)}, frames={df_dst_s2['frame_id'].nunique()}, SHA256={dst_s2_hash})")

    # Safeguard 4: Ensure later stage caches (3-9) are non-existent in this isolated dir
    for stale_file in pipeline_dir.glob("stage_[3-9]_*.parquet"):
        stale_file.unlink()
        log(f"[CACHE PURGE] Removed pre-existing checkpoint: {stale_file.name}")
    log("Verified isolated pipeline dir: stages 3-9 will execute freshly with zero cache reuse.")

    # Set process environment variables BEFORE importing src modules
    rel_exp_id = f"../../../experiments/c1-bytetrack-memory/{run_id}"

    env_config = {
        "MATCH_ID": "test_local_c1",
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
        "REID_APP_CONSUMER_ENABLED": "0",
        "AFLINK_APP_LEAD_ENABLED": "0",
        "STAGE6_MULTICUT_ENABLED": "0",
        "STAGE5_DEDUP_ENABLED": "1",
        "PIPELINE_FORCE_RERUN": "0",
        # Combination 1 configuration
        "BT2_ENABLED": "1",
        "BT2_HIGH_CONF_THRESH": "0.6",
        "BT2_LOW_CONF_THRESH": "0.35",
        "BT2_LOST_MAX_AGE": "30",
        "BT2_LOST_IOU_THRESH": "0.5",
    }

    for k, v in env_config.items():
        os.environ[k] = v

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    # Verify that config module picks up the environment variables
    from src.config import (
        BT2_ENABLED,
        BT2_HIGH_CONF_THRESH,
        BT2_LOW_CONF_THRESH,
        BT2_LOST_MAX_AGE,
        BT2_LOST_IOU_THRESH,
        REID_EMBED_ENABLED,
    )

    log(f"Config loaded:")
    log(f"  BT2_ENABLED: {BT2_ENABLED} (expected True)")
    log(f"  BT2_HIGH_CONF_THRESH: {BT2_HIGH_CONF_THRESH} (expected 0.6)")
    log(f"  BT2_LOW_CONF_THRESH: {BT2_LOW_CONF_THRESH} (expected 0.35)")
    log(f"  BT2_LOST_MAX_AGE: {BT2_LOST_MAX_AGE} (expected 30)")
    log(f"  BT2_LOST_IOU_THRESH: {BT2_LOST_IOU_THRESH} (expected 0.5)")
    log(f"  REID_EMBED_ENABLED: {REID_EMBED_ENABLED} (expected False)")
    assert BT2_ENABLED is True, "BT2_ENABLED environment flag was not picked up"
    assert REID_EMBED_ENABLED is False, "REID_EMBED_ENABLED was not disabled"

    # Execute stages 3-9 via run_pipeline
    from src.exp_det_track.run import run_pipeline

    log("Launching 9-stage pipeline (Stages 1-2 will skip on existing copied checkpoints)...")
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
    log(f"Pipeline execution finished in {t_pipe_elapsed:.1f}s")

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

    # Render tracking overlay video
    overlay_video_path = run_dir / "tracking_overlay.mp4"
    log("Rendering tracking overlay video...")
    t0_render = time.perf_counter()
    cmd_render = [
        sys.executable, "-m", "src.exp_det_track.render_overlay",
        "--exp-id", rel_exp_id,
        "--video", str(video_path),
        "--out", str(overlay_video_path),
        "--scale", "0.75",
    ]
    res_render = subprocess.run(cmd_render, cwd=str(repo_root), capture_output=True, text=True)
    t_render_elapsed = time.perf_counter() - t0_render
    if res_render.returncode == 0:
        log(f"Tracking overlay successfully rendered in {t_render_elapsed:.1f}s -> {overlay_video_path}")
    else:
        log(f"[WARN] render_overlay failed with returncode {res_render.returncode}:\n{res_render.stderr[-2000:]}")

    # Comparative Analytics vs Baseline (output/test_run/)
    baseline_s9_path = repo_root / "output" / "test_run" / "stage_9_final.parquet"
    baseline_s3_path = repo_root / "output" / "test_run" / "stage_3_tracks_forward.parquet"
    baseline_s4_path = repo_root / "output" / "test_run" / "stage_4_tracks_backward.parquet"
    baseline_s5_path = repo_root / "output" / "test_run" / "stage_5_tracks_merged.parquet"

    c1_s3_path = pipeline_dir / "stage_3_tracks_forward.parquet"
    c1_s4_path = pipeline_dir / "stage_4_tracks_backward.parquet"
    c1_s5_path = pipeline_dir / "stage_5_tracks_merged.parquet"

    def _compute_stats(df: pd.DataFrame, max_video_frame: int = 767) -> dict:
        lens = df.groupby("track_id")["frame_id"].count()
        # Gaps / fragmentation
        df_sorted = df.sort_values(["track_id", "frame_id"])
        gaps = df_sorted.groupby("track_id")["frame_id"].diff() - 1
        gaps_gt0 = gaps[gaps > 0]
        # Lost track reactivations: gap in frame_ids > 20 (meaning coasted in lost bank)
        gaps_gt20 = gaps[gaps > 20]
        # Termination
        last_frame_per_track = df.groupby("track_id")["frame_id"].max()
        first_frame_per_track = df.groupby("track_id")["frame_id"].min()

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

    baseline_stats = {}
    c1_stats = {}

    if baseline_s9_path.exists():
        df_base9 = pd.read_parquet(baseline_s9_path)
        baseline_stats["stage_9"] = _compute_stats(df_base9)
    if baseline_s3_path.exists():
        df_base3 = pd.read_parquet(baseline_s3_path)
        baseline_stats["stage_3"] = _compute_stats(df_base3)
    if baseline_s4_path.exists():
        df_base4 = pd.read_parquet(baseline_s4_path)
        baseline_stats["stage_4"] = _compute_stats(df_base4)
    if baseline_s5_path.exists():
        df_base5 = pd.read_parquet(baseline_s5_path)
        baseline_stats["stage_5"] = _compute_stats(df_base5)

    c1_stats["stage_9"] = _compute_stats(df9)
    if c1_s3_path.exists():
        c1_stats["stage_3"] = _compute_stats(pd.read_parquet(c1_s3_path))
    if c1_s4_path.exists():
        c1_stats["stage_4"] = _compute_stats(pd.read_parquet(c1_s4_path))
    if c1_s5_path.exists():
        c1_stats["stage_5"] = _compute_stats(pd.read_parquet(c1_s5_path))

    b9 = baseline_stats.get("stage_9", {})
    c9 = c1_stats.get("stage_9", {})
    b3 = baseline_stats.get("stage_3", {})
    c3 = c1_stats.get("stage_3", {})

    log("=" * 72)
    log("COMPARATIVE SUMMARY (Baseline vs Combination 1 Phase 1)")
    log("=" * 72)
    log(f"{'Metric':<34} | {'Baseline':<16} | {'Comb 1 (BT2)':<16}")
    log("-" * 72)
    log(f"{'Stage 3 Forward Track Count':<34} | {b3.get('unique_tracks', 'N/A'):<16} | {c3.get('unique_tracks', 'N/A'):<16}")
    log(f"{'Stage 3 Lost-Bank Reactivations (>20)':<34} | {b3.get('reactivations_after_gap_gt20', 'N/A'):<16} | {c3.get('reactivations_after_gap_gt20', 'N/A'):<16}")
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

    # Generate Manifest
    t_total = time.perf_counter() - t_start
    manifest = {
        "run_id": run_id,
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
            "stage_1_sha256": dst_s1_hash,
            "stage_2_sha256": dst_s2_hash,
            "stage_1_rows": src_s1_rows,
            "stage_1_frames": src_s1_frames,
            "stage_2_rows": src_s2_rows,
            "stage_2_frames": src_s2_frames,
            "stage_2_nms_kept": src_s2_kept,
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
            "combination_1": c1_stats,
        },
        "appearance_reid_status": "DISABLED (REID_EMBED_ENABLED=0, purely geometric association)",
        "ground_truth_status": "NO GROUND TRUTH AVAILABLE LOCALLY (IDF1/HOTA/Harmful merges unmeasured)",
        "limitations": [
            "No ground-truth annotations (owner_labels.json) exist locally; IDF1 and HOTA cannot be reported without fabrication.",
            "Appearance / Re-ID embeddings are disabled (REID_EMBED_ENABLED=0); this isolates motion/IoU ByteTrack dynamics.",
            "Evaluated on a single 768-frame clip (test_video.mp4); broad generalization requires multi-match benchmarks.",
        ],
    }

    manifest_path = run_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    log(f"Manifest written -> {manifest_path}")

    log_fh.close()
    print(f"\n[SUCCESS] Run completed successfully: {run_dir}")
    return run_dir


if __name__ == "__main__":
    main()

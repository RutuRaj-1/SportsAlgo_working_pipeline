# scripts/run_exp05_experiment.py
"""
Dedicated Controlled Experiment Runner for Experiment 05:
Deep-EIoU Online Tracking Benchmark vs. BoostTracker Baseline.

Executes controlled comparison between:
  - Baseline B0: Standard BoostTracker (Kalman Filter + CVA + Cascade Matching)
  - Experiment D1: Deep-EIoU Online Tracker Mode A (Pure ExpansionIoU, No Kalman Filter)
  - Evaluation of D2: Deep-EIoU Mode B (OSNet internal appearance — status check)

Operating Constraints:
  1. Identical frozen input: output/test_run/stage_2_nms_detections.parquet (nms_kept=True)
  2. Input video: test_video.mp4
  3. Shared lifecycle parameters: max_age=20, min_hits=3, match_threshold=0.30
  4. Preserves composite key provenance: (sequence_id, frame_id, det_idx)
  5. Strict model separation: Swin6 is downstream (Stages 4-5) and not altered.

Output Destination:
  experiments/exp05-deep-eiou-reid/<experiment_id>_<timestamp>/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.exp_det_track.contracts.schemas import (
    DetectionRecord,
    TrackletObservationRecord,
)
from src.exp_det_track.contracts.config_schema import (
    DeepEIoUTrackerConfig,
    ReIDExperimentConfig,
)
from src.exp_det_track.tracker.deep_eiou import DeepEIoUTracker
from src.exp_det_track.tracker.boosttrack import BoostTracker, Detection

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
)
_log = logging.getLogger("exp05_runner")


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_tracklet_summaries(obs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-tracklet summary metrics from observation table."""
    if obs_df.empty:
        return pd.DataFrame(columns=[
            "tracklet_id", "start_frame", "end_frame", "length_frames",
            "total_observations", "mean_conf", "min_conf", "max_conf"
        ])

    summaries = []
    for trk_id, grp in obs_df.groupby("tracklet_id"):
        start_f = int(grp["frame_id"].min())
        end_f = int(grp["frame_id"].max())
        length_f = end_f - start_f + 1
        n_obs = len(grp)
        conf_col = "detector_confidence" if "detector_confidence" in grp.columns else "conf"
        mean_c = float(grp[conf_col].mean())
        min_c = float(grp[conf_col].min())
        max_c = float(grp[conf_col].max())

        summaries.append({
            "tracklet_id": int(trk_id),
            "start_frame": start_f,
            "end_frame": end_f,
            "length_frames": length_f,
            "total_observations": n_obs,
            "mean_conf": mean_c,
            "min_conf": min_c,
            "max_conf": max_c,
        })

    return pd.DataFrame(summaries).sort_values("tracklet_id").reset_index(drop=True)


def compute_distribution_metrics(summaries_df: pd.DataFrame, total_input_dets: int) -> Dict[str, Any]:
    """Compute tracklet length distributions, fragmentation buckets, and retention."""
    if summaries_df.empty:
        return {}

    lengths = summaries_df["length_frames"].values
    n_tracks = len(lengths)
    total_retained_obs = int(summaries_df["total_observations"].sum())

    short_lt_5 = int(np.sum(lengths < 5))
    short_lt_10 = int(np.sum(lengths < 10))
    short_lt_20 = int(np.sum(lengths < 20))
    long_gte_50 = int(np.sum(lengths >= 50))
    long_gte_100 = int(np.sum(lengths >= 100))

    return {
        "total_tracklets": n_tracks,
        "total_observations": total_retained_obs,
        "detection_retention_pct": round(float(total_retained_obs / max(1, total_input_dets) * 100.0), 2),
        "mean_length_frames": round(float(np.mean(lengths)), 2),
        "median_length_frames": float(np.median(lengths)),
        "std_length_frames": round(float(np.std(lengths)), 2),
        "min_length_frames": int(np.min(lengths)),
        "max_length_frames": int(np.max(lengths)),
        "short_tracklets_lt_5_count": short_lt_5,
        "short_tracklets_lt_5_pct": round(float(short_lt_5 / n_tracks * 100.0), 2),
        "short_tracklets_lt_10_count": short_lt_10,
        "short_tracklets_lt_10_pct": round(float(short_lt_10 / n_tracks * 100.0), 2),
        "short_tracklets_lt_20_count": short_lt_20,
        "short_tracklets_lt_20_pct": round(float(short_lt_20 / n_tracks * 100.0), 2),
        "long_tracklets_gte_50_count": long_gte_50,
        "long_tracklets_gte_50_pct": round(float(long_gte_50 / n_tracks * 100.0), 2),
        "long_tracklets_gte_100_count": long_gte_100,
        "long_tracklets_gte_100_pct": round(float(long_gte_100 / n_tracks * 100.0), 2),
    }


def run_boosttracker_baseline(
    dets_df: pd.DataFrame,
    sequence_id: str = "test_video",
    max_age: int = 20,
    min_hits: int = 3,
    iou_thresh: float = 0.30,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute B0 BoostTracker baseline pass on frozen detections."""
    _log.info("Running B0 Baseline: BoostTracker (max_age=%d, min_hits=%d, iou_thresh=%.2f)...",
              max_age, min_hits, iou_thresh)
    
    tracker = BoostTracker(
        max_age=max_age,
        min_hits=min_hits,
        iou_thresh=iou_thresh,
    )

    frame_groups = {fid: grp for fid, grp in dets_df.groupby("frame_id", sort=True)}
    max_frame = int(dets_df["frame_id"].max())
    
    t0 = time.perf_counter()
    obs_rows = []

    for fid in range(0, max_frame + 1):
        grp = frame_groups.get(fid)
        dets: List[Detection] = []
        if grp is not None:
            for _, row in grp.iterrows():
                tlbr = np.array([row["x1"], row["y1"], row["x2"], row["y2"]], dtype=np.float32)
                dets.append(Detection(tlbr=tlbr, conf=float(row["conf"]), det_idx=int(row["det_idx"])))

        active_tracks = tracker.update(dets)
        for trk in active_tracks:
            if trk.time_since_update == 0:
                tlbr = trk.get_tlbr()
                obs_rows.append({
                    "sequence_id": sequence_id,
                    "frame_id": fid,
                    "det_idx": int(trk.last_det_idx),
                    "tracklet_id": int(trk.track_id),
                    "x1": float(tlbr[0]),
                    "y1": float(tlbr[1]),
                    "x2": float(tlbr[2]),
                    "y2": float(tlbr[3]),
                    "detector_confidence": float(trk.conf),
                    "observation_status": "confirmed",
                    "tracker_name": "boosttrack_baseline",
                })

    elapsed_sec = time.perf_counter() - t0
    total_frames = max_frame + 1
    fps = round(total_frames / max(1e-4, elapsed_sec), 2)
    _log.info("B0 BoostTracker completed in %.3f s (%.1f FPS, %d observations)",
              elapsed_sec, fps, len(obs_rows))

    obs_df = pd.DataFrame(obs_rows)
    summaries_df = compute_tracklet_summaries(obs_df)
    diagnostics = {
        "tracker_name": "boosttrack_baseline",
        "elapsed_seconds": round(elapsed_sec, 3),
        "fps": fps,
        "total_frames": total_frames,
        "total_observations": len(obs_rows),
        "unique_tracklets": int(obs_df["tracklet_id"].nunique()) if not obs_df.empty else 0,
    }
    return obs_df, summaries_df, diagnostics


def run_deepeiou_experiment(
    dets_df: pd.DataFrame,
    sequence_id: str = "test_video",
    video_hash: str = "test_video_hash",
    config: Optional[DeepEIoUTrackerConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Execute D1 Deep-EIoU tracker pass on frozen detections."""
    cfg = config or DeepEIoUTrackerConfig()
    _log.info("Running D1 Deep-EIoU: Iterative Scale-Up EIoU (scales=%s, max_age=%d, min_hits=%d)...",
              getattr(cfg, "scale_list", (1.0, 1.1, 1.2, 1.3)), cfg.max_age, cfg.min_hits)

    tracker = DeepEIoUTracker(config=cfg)

    frame_groups = {fid: grp for fid, grp in dets_df.groupby("frame_id", sort=True)}
    max_frame = int(dets_df["frame_id"].max())

    t0 = time.perf_counter()
    obs_rows = []

    for fid in range(0, max_frame + 1):
        grp = frame_groups.get(fid)
        records: List[DetectionRecord] = []
        if grp is not None:
            for _, row in grp.iterrows():
                records.append(DetectionRecord(
                    sequence_id=sequence_id,
                    frame_id=fid,
                    det_idx=int(row["det_idx"]),
                    x1=float(row["x1"]),
                    y1=float(row["y1"]),
                    x2=float(row["x2"]),
                    y2=float(row["y2"]),
                    detector_confidence=float(row["conf"]),
                    source_video_hash=video_hash,
                    class_id=0,
                    nms_kept=True,
                ))

        active_obs = tracker.update(records, frame_id=fid)
        for obs in active_obs:
            obs_rows.append({
                "sequence_id": obs.sequence_id,
                "frame_id": obs.frame_id,
                "det_idx": obs.det_idx,
                "tracklet_id": obs.tracklet_id,
                "x1": obs.x1,
                "y1": obs.y1,
                "x2": obs.x2,
                "y2": obs.y2,
                "detector_confidence": obs.detector_confidence,
                "observation_status": obs.observation_status,
                "tracker_name": obs.tracker_name,
            })

    elapsed_sec = time.perf_counter() - t0
    total_frames = max_frame + 1
    fps = round(total_frames / max(1e-4, elapsed_sec), 2)
    _log.info("D1 Deep-EIoU completed in %.3f s (%.1f FPS, %d observations)",
              elapsed_sec, fps, len(obs_rows))

    obs_df = pd.DataFrame(obs_rows)
    summaries_df = compute_tracklet_summaries(obs_df)
    tracker_diag = tracker.get_tracker_diagnostics()
    tracker_diag["elapsed_seconds"] = round(elapsed_sec, 3)
    tracker_diag["fps"] = fps
    tracker_diag["unique_tracklets"] = int(obs_df["tracklet_id"].nunique()) if not obs_df.empty else 0
    return obs_df, summaries_df, tracker_diag


def check_mode_b_status() -> Dict[str, Any]:
    """Inspect availability of OSNet internal appearance checkpoint for Mode B."""
    candidate_paths = [
        _REPO_ROOT / "models" / "reid" / "osnet_x1_0.pth",
        _REPO_ROOT / "models" / "reid" / "osnet_ibn_x1_0.pth",
        _REPO_ROOT / "models" / "osnet_x1_0.pth",
    ]
    found_path = None
    for p in candidate_paths:
        if p.exists():
            found_path = str(p)
            break

    if found_path is not None:
        return {
            "mode": "Mode B (D2: Deep-EIoU with OSNet appearance)",
            "status": "AVAILABLE",
            "checkpoint_path": found_path,
        }
    else:
        return {
            "mode": "Mode B (D2: Deep-EIoU with OSNet appearance)",
            "status": "BLOCKED",
            "reason": (
                "OSNet weights not found in models/reid/. Expected sports-trained OSNet checkpoint. "
                "Mode B is cleanly reported as blocked without failing Mode A execution."
            ),
            "checked_paths": [str(p) for p in candidate_paths],
        }


def render_sample_overlay(
    video_path: Path,
    d1_obs_df: pd.DataFrame,
    out_video_path: Path,
    max_frames: int = 150,
) -> Optional[Path]:
    """Render sample visual tracking overlay for visual verification."""
    if not video_path.exists():
        _log.warning("Video file not found for overlay rendering: %s", video_path)
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        _log.warning("Cannot open video for overlay: %s", video_path)
        return None

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))

    obs_by_frame = {fid: grp for fid, grp in d1_obs_df.groupby("frame_id")}
    
    # Generate deterministic color palette for tracklet IDs
    palette = [
        (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
        (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
        (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
        (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
        (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
    ]

    for fid in range(max_frames):
        ret, frame = cap.read()
        if not ret:
            break

        grp = obs_by_frame.get(fid)
        if grp is not None:
            for _, row in grp.iterrows():
                tid = int(row["tracklet_id"])
                color = palette[tid % len(palette)]
                x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID:{tid} ({row['detector_confidence']:.2f})"
                cv2.putText(frame, label, (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

        # Header banner
        banner = f"Deep-EIoU Online Tracking (Mode A) | Frame: {fid} | Tracks: {len(grp) if grp is not None else 0}"
        cv2.putText(frame, banner, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)

    cap.release()
    out.release()
    _log.info("Visual tracking overlay sample rendered to: %s", out_video_path)
    return out_video_path


def run_experiment(
    exp_config: Optional[ReIDExperimentConfig] = None,
    output_dir: Optional[Path] = None,
    render_video: bool = True,
) -> Path:
    """Execute complete controlled benchmark and artifact export."""
    cfg = exp_config or ReIDExperimentConfig()
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    target_dir = output_dir or (_REPO_ROOT / "experiments" / "exp05-deep-eiou-reid" / f"{cfg.experiment_id}_{timestamp}")
    target_dir.mkdir(parents=True, exist_ok=True)

    _log.info("=================================================================")
    _log.info("EXPERIMENT 05 BENCHMARK: BoostTracker (B0) vs. Deep-EIoU (D1)")
    _log.info("Experiment ID: %s", cfg.experiment_id)
    _log.info("Output Dir:    %s", target_dir)
    _log.info("=================================================================")

    # 1. Ingest frozen detection table
    det_path = Path(cfg.frozen_detections_path)
    if not det_path.is_absolute():
        det_path = _REPO_ROOT / det_path

    if not det_path.exists():
        raise FileNotFoundError(f"Frozen detection input not found at '{det_path}'")

    raw_dets = pq.read_table(det_path).to_pandas()
    raw_det_count = len(raw_dets)
    frozen_dets = raw_dets[raw_dets["nms_kept"] == True].copy().reset_index(drop=True)
    nms_kept_count = len(frozen_dets)
    det_hash = sha256_file(det_path)
    _log.info("Loaded frozen detections: %d total rows, %d nms_kept=True rows (SHA-256: %s)",
              raw_det_count, nms_kept_count, det_hash[:16])

    # Video check
    video_path = _REPO_ROOT / "test_video.mp4"
    video_hash = sha256_file(video_path) if video_path.exists() else "unknown"

    # 2. Run B0 Baseline (BoostTracker)
    b0_obs_df, b0_summaries_df, b0_diag = run_boosttracker_baseline(
        dets_df=frozen_dets,
        sequence_id="test_video",
        max_age=cfg.tracker.max_age,
        min_hits=cfg.tracker.min_hits,
        iou_thresh=cfg.tracker.iou_threshold,
    )
    b0_metrics = compute_distribution_metrics(b0_summaries_df, nms_kept_count)

    # Export B0 Parquet and Diagnostics
    b0_obs_path = target_dir / "b0_frame_tracks.parquet"
    b0_sum_path = target_dir / "b0_tracklets.parquet"
    b0_diag_path = target_dir / "b0_diagnostics.json"
    b0_obs_df.to_parquet(b0_obs_path, index=False)
    b0_summaries_df.to_parquet(b0_sum_path, index=False)
    with open(b0_diag_path, "w") as f:
        json.dump({**b0_diag, "metrics": b0_metrics}, f, indent=2)

    # 3. Run D1 Deep-EIoU Tracker
    d1_obs_df, d1_summaries_df, d1_diag = run_deepeiou_experiment(
        dets_df=frozen_dets,
        sequence_id="test_video",
        video_hash=video_hash,
        config=cfg.tracker,
    )
    d1_metrics = compute_distribution_metrics(d1_summaries_df, nms_kept_count)

    # Export D1 Parquet and Diagnostics
    d1_obs_path = target_dir / "d1_frame_tracks.parquet"
    d1_sum_path = target_dir / "d1_tracklets.parquet"
    d1_diag_path = target_dir / "d1_diagnostics.json"
    d1_obs_df.to_parquet(d1_obs_path, index=False)
    d1_summaries_df.to_parquet(d1_sum_path, index=False)
    with open(d1_diag_path, "w") as f:
        json.dump({**d1_diag, "metrics": d1_metrics}, f, indent=2)

    # 4. Check Mode B (D2: OSNet)
    mode_b_status = check_mode_b_status()
    _log.info("Mode B (D2) Status: %s - %s", mode_b_status["status"], mode_b_status.get("reason", "Ready"))

    # 5. Compile Comparative Analysis Table
    comparison_data = [
        {
            "Metric": "Tracker Paradigm",
            "B0_BoostTracker_Baseline": "Kalman Filter + CVA + Cascade IoU",
            "D1_DeepEIoU_ModeA": "Iterative Scale-Up EIoU (No Kalman)",
            "Delta_Absolute": "Eliminates Kalman Overshoot",
            "Unit": "-",
        },
        {
            "Metric": "Total Tracklets Spawned",
            "B0_BoostTracker_Baseline": b0_metrics.get("total_tracklets", 0),
            "D1_DeepEIoU_ModeA": d1_metrics.get("total_tracklets", 0),
            "Delta_Absolute": d1_metrics.get("total_tracklets", 0) - b0_metrics.get("total_tracklets", 0),
            "Unit": "tracklets",
        },
        {
            "Metric": "Retained Observations",
            "B0_BoostTracker_Baseline": b0_metrics.get("total_observations", 0),
            "D1_DeepEIoU_ModeA": d1_metrics.get("total_observations", 0),
            "Delta_Absolute": d1_metrics.get("total_observations", 0) - b0_metrics.get("total_observations", 0),
            "Unit": "detections",
        },
        {
            "Metric": "Detection Retention Rate",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('detection_retention_pct', 0.0)}%",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('detection_retention_pct', 0.0)}%",
            "Delta_Absolute": f"{round(d1_metrics.get('detection_retention_pct', 0.0) - b0_metrics.get('detection_retention_pct', 0.0), 2)}%",
            "Unit": "% of NMS kept",
        },
        {
            "Metric": "Mean Tracklet Length",
            "B0_BoostTracker_Baseline": b0_metrics.get("mean_length_frames", 0.0),
            "D1_DeepEIoU_ModeA": d1_metrics.get("mean_length_frames", 0.0),
            "Delta_Absolute": round(d1_metrics.get("mean_length_frames", 0.0) - b0_metrics.get("mean_length_frames", 0.0), 2),
            "Unit": "frames",
        },
        {
            "Metric": "Median Tracklet Length",
            "B0_BoostTracker_Baseline": b0_metrics.get("median_length_frames", 0.0),
            "D1_DeepEIoU_ModeA": d1_metrics.get("median_length_frames", 0.0),
            "Delta_Absolute": round(d1_metrics.get("median_length_frames", 0.0) - b0_metrics.get("median_length_frames", 0.0), 2),
            "Unit": "frames",
        },
        {
            "Metric": "Max Tracklet Length",
            "B0_BoostTracker_Baseline": b0_metrics.get("max_length_frames", 0),
            "D1_DeepEIoU_ModeA": d1_metrics.get("max_length_frames", 0),
            "Delta_Absolute": d1_metrics.get("max_length_frames", 0) - b0_metrics.get("max_length_frames", 0),
            "Unit": "frames",
        },
        {
            "Metric": "Short Tracklets (< 5 frames)",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('short_tracklets_lt_5_count', 0)} ({b0_metrics.get('short_tracklets_lt_5_pct', 0.0)}%)",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('short_tracklets_lt_5_count', 0)} ({d1_metrics.get('short_tracklets_lt_5_pct', 0.0)}%)",
            "Delta_Absolute": f"{d1_metrics.get('short_tracklets_lt_5_count', 0) - b0_metrics.get('short_tracklets_lt_5_count', 0)} ({round(d1_metrics.get('short_tracklets_lt_5_pct', 0.0) - b0_metrics.get('short_tracklets_lt_5_pct', 0.0), 2)}%)",
            "Unit": "count (%)",
        },
        {
            "Metric": "Short Tracklets (< 10 frames)",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('short_tracklets_lt_10_count', 0)} ({b0_metrics.get('short_tracklets_lt_10_pct', 0.0)}%)",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('short_tracklets_lt_10_count', 0)} ({d1_metrics.get('short_tracklets_lt_10_pct', 0.0)}%)",
            "Delta_Absolute": f"{d1_metrics.get('short_tracklets_lt_10_count', 0) - b0_metrics.get('short_tracklets_lt_10_count', 0)} ({round(d1_metrics.get('short_tracklets_lt_10_pct', 0.0) - b0_metrics.get('short_tracklets_lt_10_pct', 0.0), 2)}%)",
            "Unit": "count (%)",
        },
        {
            "Metric": "Short Tracklets (< 20 frames)",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('short_tracklets_lt_20_count', 0)} ({b0_metrics.get('short_tracklets_lt_20_pct', 0.0)}%)",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('short_tracklets_lt_20_count', 0)} ({d1_metrics.get('short_tracklets_lt_20_pct', 0.0)}%)",
            "Delta_Absolute": f"{d1_metrics.get('short_tracklets_lt_20_count', 0) - b0_metrics.get('short_tracklets_lt_20_count', 0)} ({round(d1_metrics.get('short_tracklets_lt_20_pct', 0.0) - b0_metrics.get('short_tracklets_lt_20_pct', 0.0), 2)}%)",
            "Unit": "count (%)",
        },
        {
            "Metric": "Long Tracklets (>= 50 frames)",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('long_tracklets_gte_50_count', 0)} ({b0_metrics.get('long_tracklets_gte_50_pct', 0.0)}%)",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('long_tracklets_gte_50_count', 0)} ({d1_metrics.get('long_tracklets_gte_50_pct', 0.0)}%)",
            "Delta_Absolute": f"{d1_metrics.get('long_tracklets_gte_50_count', 0) - b0_metrics.get('long_tracklets_gte_50_count', 0)} ({round(d1_metrics.get('long_tracklets_gte_50_pct', 0.0) - b0_metrics.get('long_tracklets_gte_50_pct', 0.0), 2)}%)",
            "Unit": "count (%)",
        },
        {
            "Metric": "Long Tracklets (>= 100 frames)",
            "B0_BoostTracker_Baseline": f"{b0_metrics.get('long_tracklets_gte_100_count', 0)} ({b0_metrics.get('long_tracklets_gte_100_pct', 0.0)}%)",
            "D1_DeepEIoU_ModeA": f"{d1_metrics.get('long_tracklets_gte_100_count', 0)} ({d1_metrics.get('long_tracklets_gte_100_pct', 0.0)}%)",
            "Delta_Absolute": f"{d1_metrics.get('long_tracklets_gte_100_count', 0) - b0_metrics.get('long_tracklets_gte_100_count', 0)} ({round(d1_metrics.get('long_tracklets_gte_100_pct', 0.0) - b0_metrics.get('long_tracklets_gte_100_pct', 0.0), 2)}%)",
            "Unit": "count (%)",
        },
        {
            "Metric": "Throughput / Frame Rate",
            "B0_BoostTracker_Baseline": f"{b0_diag.get('fps', 0.0)} FPS",
            "D1_DeepEIoU_ModeA": f"{d1_diag.get('fps', 0.0)} FPS",
            "Delta_Absolute": f"{round(d1_diag.get('fps', 0.0) - b0_diag.get('fps', 0.0), 2)} FPS",
            "Unit": "FPS",
        },
        {
            "Metric": "Runtime Duration",
            "B0_BoostTracker_Baseline": f"{b0_diag.get('elapsed_seconds', 0.0)} s",
            "D1_DeepEIoU_ModeA": f"{d1_diag.get('elapsed_seconds', 0.0)} s",
            "Delta_Absolute": f"{round(d1_diag.get('elapsed_seconds', 0.0) - b0_diag.get('elapsed_seconds', 0.0), 3)} s",
            "Unit": "seconds",
        },
    ]

    comp_df = pd.DataFrame(comparison_data)
    comp_csv_path = target_dir / "tracker_comparison.csv"
    comp_json_path = target_dir / "tracker_comparison.json"
    comp_df.to_csv(comp_csv_path, index=False)
    with open(comp_json_path, "w") as f:
        json.dump({
            "comparison_table": comparison_data,
            "b0_metrics": b0_metrics,
            "d1_metrics": d1_metrics,
            "d1_scale_step_breakdown": d1_diag.get("scale_step_breakdown", {}),
            "mode_b_status": mode_b_status,
        }, f, indent=2)

    # 6. Render Sample Overlay Video
    if render_video and video_path.exists():
        overlay_path = target_dir / "d1_tracking_overlay_sample.mp4"
        render_sample_overlay(video_path, d1_obs_df, overlay_path, max_frames=150)

    # 7. Run Manifest
    manifest = {
        "experiment_id": cfg.experiment_id,
        "timestamp": timestamp,
        "branch": "exp/05-deep-eiou-reliable-reid",
        "frozen_detections_file": str(det_path),
        "frozen_detections_sha256": det_hash,
        "frozen_detections_rows_total": raw_det_count,
        "frozen_detections_nms_kept": nms_kept_count,
        "video_file": str(video_path),
        "video_sha256": video_hash,
        "artifacts_generated": {
            "b0_frame_tracks_parquet": str(b0_obs_path),
            "b0_tracklets_parquet": str(b0_sum_path),
            "b0_diagnostics_json": str(b0_diag_path),
            "d1_frame_tracks_parquet": str(d1_obs_path),
            "d1_tracklets_parquet": str(d1_sum_path),
            "d1_diagnostics_json": str(d1_diag_path),
            "tracker_comparison_csv": str(comp_csv_path),
            "tracker_comparison_json": str(comp_json_path),
        },
        "mode_b_status": mode_b_status,
    }
    manifest_path = target_dir / "run_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    _log.info("Experiment 05 Benchmark successfully executed!")
    _log.info("Manifest written to: %s", manifest_path)
    return target_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Experiment 05 Deep-EIoU Benchmark")
    parser.add_argument("--exp-id", default="benchmark_prompt3", help="Experiment identifier")
    parser.add_argument("--out-dir", default=None, help="Custom output directory")
    parser.add_argument("--no-video", action="store_true", help="Skip overlay video rendering")
    args = parser.parse_args()

    cfg = ReIDExperimentConfig(experiment_id=args.exp_id)
    out_dir = Path(args.out_dir) if args.out_dir else None
    run_experiment(cfg, output_dir=out_dir, render_video=not args.no_video)

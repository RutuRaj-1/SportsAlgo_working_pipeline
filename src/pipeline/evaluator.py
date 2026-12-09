"""Genuine Parquet-derived CV tracking diagnostics & artifact manifest generator."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.exp_det_track.utils import STAGE_SCHEMAS
from src.exp_det_track.postprocess.lineage import (
    STAGE_5_LINEAGE_FILENAME,
    STAGE_6_LINEAGE_FILENAME,
    check_duplicate_track_frames,
    load_job_lineage,
)
from .model_registry import compute_sha256

EXPECTED_STAGE_FILES: List[Tuple[str, str]] = [
    ("stage_1", "stage_1_detections.parquet"),
    ("stage_2", "stage_2_nms_detections.parquet"),
    ("stage_2b", "stage_2b_embeddings.parquet"),
    ("stage_3", "stage_3_tracks_forward.parquet"),
    ("stage_4", "stage_4_tracks_backward.parquet"),
    ("stage_5", "stage_5_tracks_merged.parquet"),
    ("stage_5c", "stage_5c_tracks_split.parquet"),
    ("stage_6", "stage_6_tracks_stitched.parquet"),
    ("stage_7", "stage_7_tracks_backfilled.parquet"),
    ("stage_8", "stage_8_tracks_smoothed.parquet"),
    ("stage_9", "stage_9_final.parquet"),
]


def _safe_float(val: Any, digits: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except Exception:
        return None


def _compute_track_metrics(
    df: pd.DataFrame,
    *,
    fps_hint: Optional[float] = None,
    overlap_iou_thresh: float = 0.65,
) -> Dict[str, Any]:
    if df is None or df.empty:
        return {
            "row_count": 0,
            "unique_track_count": 0,
            "unique_frames": 0,
            "mean_track_length_frames": 0.0,
            "median_track_length_frames": 0.0,
            "p90_track_length_frames": 0.0,
            "min_track_length_frames": 0,
            "max_track_length_frames": 0,
            "short_tracklets_lt5": 0,
            "short_tracklets_lt5_pct": 0.0,
            "short_tracklets_lt10": 0,
            "short_tracklets_lt10_pct": 0.0,
            "gap_events": 0,
            "gap_frames_total": 0,
            "duplicate_overlap_pairs": 0,
            "duplicate_track_frame_groups": 0,
            "duplicate_track_frame_excess_rows": 0,
            "unique_track_frame_valid": True,
        }

    lengths = df.groupby("track_id")["frame_id"].count()
    spans = df.groupby("track_id")["frame_id"].agg(["min", "max"])
    span_len = (spans["max"] - spans["min"] + 1).clip(lower=1)

    n_tracks = int(len(lengths))
    lt5 = int((lengths < 5).sum())
    lt10 = int((lengths < 10).sum())

    # Gap events inside tracklets
    ordered = df.sort_values(["track_id", "frame_id"])
    diffs = ordered.groupby("track_id")["frame_id"].diff().dropna()
    gap_diffs = diffs[diffs > 1]
    gap_events = int(len(gap_diffs))
    gap_frames_total = int((gap_diffs - 1).sum()) if gap_events > 0 else 0

    # Same-frame duplicate overlap check (IoU >= 0.65 across distinct track_ids)
    dup_pairs = 0
    for _, grp in df.groupby("frame_id"):
        if len(grp) < 2:
            continue
        boxes = grp[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float32)
        tids = grp["track_id"].to_numpy()
        n = len(boxes)
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        for i in range(n):
            for j in range(i + 1, n):
                if tids[i] == tids[j]:
                    continue
                xx1 = max(boxes[i, 0], boxes[j, 0])
                yy1 = max(boxes[i, 1], boxes[j, 1])
                xx2 = min(boxes[i, 2], boxes[j, 2])
                yy2 = min(boxes[i, 3], boxes[j, 3])
                w = max(0.0, float(xx2 - xx1))
                h = max(0.0, float(yy2 - yy1))
                inter = w * h
                if inter <= 0.0:
                    continue
                union = float(areas[i] + areas[j] - inter)
                if union > 0.0 and (inter / union) >= overlap_iou_thresh:
                    dup_pairs += 1

    tf_diag = check_duplicate_track_frames(df)

    res: Dict[str, Any] = {
        "row_count": int(len(df)),
        "unique_track_count": n_tracks,
        "unique_frames": int(df["frame_id"].nunique()),
        "mean_track_length_frames": round(float(lengths.mean()), 2),
        "median_track_length_frames": round(float(lengths.median()), 2),
        "p90_track_length_frames": round(float(np.percentile(lengths.to_numpy(), 90)), 2),
        "min_track_length_frames": int(lengths.min()),
        "max_track_length_frames": int(lengths.max()),
        "mean_track_span_frames": round(float(span_len.mean()), 2),
        "short_tracklets_lt5": lt5,
        "short_tracklets_lt5_pct": round((lt5 / n_tracks) * 100.0, 2) if n_tracks else 0.0,
        "short_tracklets_lt10": lt10,
        "short_tracklets_lt10_pct": round((lt10 / n_tracks) * 100.0, 2) if n_tracks else 0.0,
        "gap_events": gap_events,
        "gap_frames_total": gap_frames_total,
        "duplicate_overlap_pairs": dup_pairs,
        "duplicate_track_frame_groups": int(tf_diag["duplicate_track_frame_groups"]),
        "duplicate_track_frame_excess_rows": int(tf_diag["duplicate_track_frame_excess_rows"]),
        "unique_track_frame_valid": bool(tf_diag["unique_track_frame_valid"]),
    }
    if fps_hint and fps_hint > 0:
        res["mean_track_duration_sec"] = round(float(span_len.mean()) / fps_hint, 3)
        res["median_track_duration_sec"] = round(float(span_len.median()) / fps_hint, 3)
    if "is_synthetic" in df.columns:
        synth = int(df["is_synthetic"].astype(bool).sum())
        res["synthetic_rows"] = synth
        res["synthetic_pct"] = round((synth / len(df)) * 100.0, 2) if len(df) else 0.0
    if "box_source" in df.columns:
        res["box_source_counts"] = {str(k): int(v) for k, v in df["box_source"].value_counts().items()}
    return res


def _compute_detection_metrics(df_s1: Optional[pd.DataFrame], df_s2: Optional[pd.DataFrame]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {}
    if df_s1 is not None and not df_s1.empty:
        per_frame = df_s1.groupby("frame_id")["det_idx"].count()
        confs = df_s1["conf"].to_numpy(dtype=np.float64)
        metrics["stage_1_total_detections"] = int(len(df_s1))
        metrics["stage_1_frames_with_detections"] = int(df_s1["frame_id"].nunique())
        metrics["stage_1_mean_dets_per_frame"] = round(float(per_frame.mean()), 2)
        metrics["stage_1_median_dets_per_frame"] = round(float(per_frame.median()), 2)
        metrics["stage_1_conf_quantiles"] = {
            "min": _safe_float(np.min(confs)),
            "p25": _safe_float(np.percentile(confs, 25)),
            "median": _safe_float(np.median(confs)),
            "p75": _safe_float(np.percentile(confs, 75)),
            "max": _safe_float(np.max(confs)),
        }
    if df_s2 is not None and not df_s2.empty:
        kept_df = df_s2[df_s2["nms_kept"].astype(bool)] if "nms_kept" in df_s2.columns else df_s2
        suppressed = int(len(df_s2) - len(kept_df))
        per_frame_k = kept_df.groupby("frame_id")["det_idx"].count() if not kept_df.empty else pd.Series([], dtype=float)
        metrics["stage_2_total_rows"] = int(len(df_s2))
        metrics["stage_2_nms_kept_detections"] = int(len(kept_df))
        metrics["stage_2_nms_suppressed"] = suppressed
        metrics["stage_2_mean_kept_per_frame"] = round(float(per_frame_k.mean()), 2) if len(per_frame_k) else 0.0
    return metrics


def _compute_reid_metrics(df_2b: Optional[pd.DataFrame], df_s9: Optional[pd.DataFrame]) -> Dict[str, Any]:
    if df_2b is None or df_2b.empty:
        return {"present": False, "row_count": 0, "valid_embeddings": 0, "coverage_pct": 0.0}

    valid_mask = df_2b["embed_valid"].astype(bool) if "embed_valid" in df_2b.columns else pd.Series([False] * len(df_2b))
    total = int(len(df_2b))
    valid_count = int(valid_mask.sum())
    skip_reasons: Dict[str, int] = {}
    if "embed_skip_reason" in df_2b.columns:
        raw_vc = df_2b["embed_skip_reason"].fillna("none").astype(str).value_counts()
        skip_reasons = {k: int(v) for k, v in raw_vc.items()}

    mean_vis_parts: Optional[float] = None
    zero_visibility_rows: int = 0
    if "part_visibility" in df_2b.columns and valid_count > 0:
        try:
            vis_vals = []
            for v in df_2b.loc[valid_mask, "part_visibility"]:
                if v is not None:
                    arr = np.asarray(v, dtype=np.float32)
                    if arr.size > 0:
                        pos = float(np.sum(arr > 0.0))
                        vis_vals.append(pos)
                        if pos == 0.0:
                            zero_visibility_rows += 1
            if vis_vals:
                mean_vis_parts = round(float(np.mean(vis_vals)), 2)
        except Exception:
            mean_vis_parts = None

    starved_tracks = None
    total_final_tracks = None
    if df_s9 is not None and not df_s9.empty and "src_det_idx" in df_s9.columns:
        valid_pairs = set(
            zip(
                df_2b.loc[valid_mask, "frame_id"].astype(int).tolist(),
                df_2b.loc[valid_mask, "det_idx"].astype(int).tolist(),
            )
        )
        starved_count = 0
        tids = df_s9["track_id"].unique()
        total_final_tracks = int(len(tids))
        for tid, grp in df_s9.groupby("track_id"):
            has_emb = False
            for f_id, d_idx in zip(grp["frame_id"].astype(int), grp["src_det_idx"].astype(int)):
                if d_idx >= 0 and (f_id, d_idx) in valid_pairs:
                    has_emb = True
                    break
            if not has_emb:
                starved_count += 1
        starved_tracks = starved_count

    return {
        "present": True,
        "row_count": total,
        "valid_embeddings": valid_count,
        "invalid_or_skipped": total - valid_count,
        "coverage_pct": round((valid_count / total) * 100.0, 2) if total else 0.0,
        "skip_reason_counts": skip_reasons,
        "mean_visible_parts_on_valid": mean_vis_parts,
        "zero_visibility_rows": zero_visibility_rows,
        "part_visibility_all_zero_warning": bool(valid_count > 0 and zero_visibility_rows == valid_count),
        "appearance_starved_final_tracks": starved_tracks,
        "final_track_count_checked": total_final_tracks,
    }


def evaluate_tracking_outputs(
    output_dir: Path,
    *,
    exp_id: str,
    match_id: str,
    job_id: str,
    effective_config: Optional[Dict[str, Any]] = None,
    stage_timings_sec: Optional[Dict[str, float]] = None,
    peak_vram_mb: Optional[float] = None,
    fps_hint: Optional[float] = None,
    extra_artifact_rel_paths: Optional[List[str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Compute real Parquet-derived metrics & pipeline artifact manifest.
    Persists:
      - <output_dir>/diagnostics/tracking_metrics.json
      - <output_dir>/pipeline_manifest.json
    """
    output_dir = Path(output_dir)
    loaded: Dict[str, pd.DataFrame] = {}
    artifacts: List[Dict[str, Any]] = []

    for stage_key, rel_name in EXPECTED_STAGE_FILES:
        fpath = output_dir / rel_name
        if not fpath.is_file():
            continue
        df = pd.read_parquet(fpath)
        loaded[stage_key] = df
        schema_key = stage_key if stage_key in STAGE_SCHEMAS else None
        schema_valid = True
        schema_error: Optional[str] = None
        if schema_key:
            missing = [c for c in STAGE_SCHEMAS[schema_key] if c not in df.columns]
            if missing or len(df) == 0:
                schema_valid = False
                schema_error = f"missing={missing}, rows={len(df)}"
        artifacts.append(
            {
                "artifact_type": "parquet_stage",
                "stage": stage_key,
                "relative_path": rel_name,
                "size_bytes": int(fpath.stat().st_size),
                "sha256": compute_sha256(fpath),
                "row_count": int(len(df)),
                "columns": [str(c) for c in df.columns],
                "schema_valid": schema_valid,
                "schema_error": schema_error,
            }
        )

    for rel_lin, stg_name in ((STAGE_5_LINEAGE_FILENAME, "stage_5"), (STAGE_6_LINEAGE_FILENAME, "stage_6")):
        lp = output_dir / rel_lin
        if lp.is_file():
            artifacts.append(
                {
                    "artifact_type": "lineage_json",
                    "stage": stg_name,
                    "relative_path": rel_lin,
                    "size_bytes": int(lp.stat().st_size),
                    "sha256": compute_sha256(lp),
                    "row_count": None,
                    "columns": None,
                    "schema_valid": True,
                    "schema_error": None,
                }
            )

    lineage_bundle = load_job_lineage(output_dir)
    lineage_available = bool(lineage_bundle.get("lineage_available", False))

    for rel_extra in extra_artifact_rel_paths or []:
        ep = output_dir / rel_extra
        if ep.is_file():
            norm_rel = rel_extra.replace("\\", "/")
            is_overlay_video = norm_rel == "annotated_overlay.mp4"
            artifacts.append(
                {
                    "artifact_type": "annotated_video" if is_overlay_video else "support_artifact",
                    "stage": "render_overlay" if is_overlay_video else "runtime",
                    "relative_path": norm_rel,
                    "size_bytes": int(ep.stat().st_size),
                    "sha256": compute_sha256(ep),
                    "row_count": None,
                    "columns": None,
                    "schema_valid": True,
                    "schema_error": None,
                }
            )

    det_metrics = _compute_detection_metrics(loaded.get("stage_1"), loaded.get("stage_2"))
    reid_metrics = _compute_reid_metrics(loaded.get("stage_2b"), loaded.get("stage_9"))

    stage_track_metrics: Dict[str, Any] = {}
    for sk in ("stage_3", "stage_4", "stage_5", "stage_5c", "stage_6", "stage_7", "stage_8", "stage_9"):
        if sk in loaded:
            stage_track_metrics[sk] = _compute_track_metrics(loaded[sk], fps_hint=fps_hint)

    s3_cnt = stage_track_metrics.get("stage_3", {}).get("unique_track_count")
    s4_cnt = stage_track_metrics.get("stage_4", {}).get("unique_track_count")
    s5_cnt = stage_track_metrics.get("stage_5", {}).get("unique_track_count")
    s6_cnt = stage_track_metrics.get("stage_6", {}).get("unique_track_count")
    s9_cnt = stage_track_metrics.get("stage_9", {}).get("unique_track_count")

    merge_reduction_pct = None
    if s3_cnt is not None and s4_cnt is not None and s5_cnt is not None and max(s3_cnt, s4_cnt) > 0:
        merge_reduction_pct = round(((max(s3_cnt, s4_cnt) - s5_cnt) / max(s3_cnt, s4_cnt)) * 100.0, 2)

    aflink_stitch_reduction_pct = None
    if s5_cnt is not None and s6_cnt is not None and s5_cnt > 0:
        aflink_stitch_reduction_pct = round(((s5_cnt - s6_cnt) / s5_cnt) * 100.0, 2)

    tracking_metrics: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "match_id": match_id,
        "job_id": job_id,
        "exp_id": exp_id,
        "detection": det_metrics,
        "reid_swin6": reid_metrics,
        "stages": stage_track_metrics,
        "summary": {
            "forward_track_count": s3_cnt,
            "backward_track_count": s4_cnt,
            "merged_track_count": s5_cnt,
            "stitched_track_count": s6_cnt,
            "final_track_count": s9_cnt,
            "merge_reduction_vs_max_pass_pct": merge_reduction_pct,
            "aflink_stitch_reduction_pct": aflink_stitch_reduction_pct,
            "final_mean_track_length_frames": stage_track_metrics.get("stage_9", {}).get("mean_track_length_frames"),
            "final_median_track_length_frames": stage_track_metrics.get("stage_9", {}).get("median_track_length_frames"),
            "final_short_tracklets_lt5": stage_track_metrics.get("stage_9", {}).get("short_tracklets_lt5"),
            "final_short_tracklets_lt10": stage_track_metrics.get("stage_9", {}).get("short_tracklets_lt10"),
            "final_gap_events": stage_track_metrics.get("stage_9", {}).get("gap_events"),
            "final_synthetic_backfill_pct": stage_track_metrics.get("stage_9", {}).get("synthetic_pct"),
            "final_duplicate_overlap_pairs": stage_track_metrics.get("stage_9", {}).get("duplicate_overlap_pairs"),
            "stage_6_duplicate_track_frame_groups": stage_track_metrics.get("stage_6", {}).get("duplicate_track_frame_groups"),
            "stage_6_duplicate_track_frame_excess_rows": stage_track_metrics.get("stage_6", {}).get("duplicate_track_frame_excess_rows"),
            "final_duplicate_track_frame_groups": stage_track_metrics.get("stage_9", {}).get("duplicate_track_frame_groups"),
            "final_duplicate_track_frame_excess_rows": stage_track_metrics.get("stage_9", {}).get("duplicate_track_frame_excess_rows"),
            "lineage_available": lineage_available,
        },
        "execution": {
            "stage_timings_sec": {k: round(float(v), 3) for k, v in (stage_timings_sec or {}).items()},
            "total_duration_sec": round(sum(float(v) for v in (stage_timings_sec or {}).values()), 3),
            "peak_vram_mb": round(float(peak_vram_mb), 2) if peak_vram_mb is not None else None,
        },
        "evaluation_integrity": {
            "ground_truth_metrics_available": False,
            "unavailable_metrics": ["IDF1", "HOTA", "AssA", "IDSW", "confirmed_player_identity_accuracy"],
            "disclaimer": (
                "All reported metrics are empirical statistics extracted from real Parquet outputs. "
                "IDF1, HOTA, AssA, IDSW, and roster identity accuracy require annotated ground truth and are omitted."
            ),
        },
    }

    diag_dir = output_dir / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = diag_dir / "tracking_metrics.json"
    metrics_path.write_text(json.dumps(tracking_metrics, indent=2), encoding="utf-8")

    artifacts.append(
        {
            "artifact_type": "diagnostics_json",
            "stage": "evaluation",
            "relative_path": "diagnostics/tracking_metrics.json",
            "size_bytes": int(metrics_path.stat().st_size),
            "sha256": compute_sha256(metrics_path),
            "row_count": None,
            "columns": None,
            "schema_valid": True,
            "schema_error": None,
        }
    )

    context_manifest = output_dir / "context_snapshots" / "manifest.json"
    try:
        if context_manifest.is_file():
            artifacts.append({
                "artifact_type": "context_snapshot_manifest",
                "stage": "stage_1",
                "relative_path": "context_snapshots/manifest.json",
                "size_bytes": context_manifest.stat().st_size,
                "sha256": compute_sha256(context_manifest),
                "row_count": None,
                "columns": None,
                "schema_valid": True,
                "schema_error": None,
            })
    except OSError:
        # Snapshot generation is optional. The worker reports thumbnail write failures.
        pass

    manifest: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "match_id": match_id,
        "job_id": job_id,
        "exp_id": exp_id,
        "pipeline_id": (effective_config or {}).get("pipeline_id"),
        "config_version": (effective_config or {}).get("config_version"),
        "source_video_sha256": (effective_config or {}).get("source_video_sha256"),
        "detector_model_path": (effective_config or {}).get("detector_model_path"),
        "detector_sha256": (effective_config or {}).get("detector_sha256"),
        "reid_backend": (effective_config or {}).get("reid_backend"),
        "reid_model_path": (effective_config or {}).get("reid_model_path"),
        "reid_sha256": (effective_config or {}).get("reid_sha256"),
        "tracker_backend": (effective_config or {}).get("tracker_backend"),
        "identification_profile": (effective_config or {}).get("identification_profile"),
        "hardware_profile": (effective_config or {}).get("hardware_profile"),
        "parameters_snapshot": (effective_config or {}).get("parameters_snapshot"),
        "artifacts": artifacts,
        "summary_metrics": tracking_metrics["summary"],
        "execution": tracking_metrics["execution"],
        "evaluation_integrity": tracking_metrics["evaluation_integrity"],
    }

    manifest_path = output_dir / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return tracking_metrics, manifest

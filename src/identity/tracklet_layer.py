"""Phase B: Parquet-verified tracklet representation & Swin6 appearance aggregation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.exp_det_track.postprocess.reid_appearance import (
    aggregate_track_parts,
    load_embeddings,
)
from src.exp_det_track.utils import STAGE_SCHEMAS
from src.pipeline.model_registry import compute_sha256
from src.storage.local_store import (
    LocalStorageService,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)

TRACKLET_SCHEMA_VERSION = "1.0.0"


def make_tracklet_id(original_track_id: int) -> str:
    return f"trk_{int(original_track_id):04d}"


def _extract_gap_intervals(sorted_frames: List[int]) -> List[Dict[str, int]]:
    gaps: List[Dict[str, int]] = []
    for a, b in zip(sorted_frames, sorted_frames[1:]):
        if b - a > 1:
            gaps.append(
                {
                    "prev_frame": int(a),
                    "next_frame": int(b),
                    "missing_frames": int(b - a - 1),
                }
            )
    return gaps


def build_tracklet_representations(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """
    Build verified tracklet summaries + aggregated Swin6 part descriptors from real Prompt 05 Parquets.
    Joins strictly on (frame_id, src_det_idx) == (frame_id, det_idx) where src_det_idx >= 0.
    Never merges distinct track_ids and never invents embeddings for appearance-starved tracklets.
    """
    st = store or get_local_store()
    job = st.get_job(job_id, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis":
        raise StorageValidationError(f"Job '{job_id}' is an input_analysis job, not a CV pipeline job.")

    out_dir = st.get_job_output_dir(match_id, job_id)
    s9_path = out_dir / "stage_9_final.parquet"
    if not s9_path.is_file():
        raise StorageNotFoundError(
            f"Final CV output stage_9_final.parquet missing for match '{match_id}' job '{job_id}'. "
            "Run Prompt 05 CV pipeline first."
        )

    df_s9 = pd.read_parquet(s9_path)
    missing_cols = [c for c in STAGE_SCHEMAS["stage_9"] if c not in df_s9.columns]
    if missing_cols:
        raise StorageValidationError(f"stage_9_final.parquet missing columns: {missing_cols}")

    video_meta = st.get_video_metadata(match_id)
    fps = float(video_meta.fps) if (video_meta and video_meta.fps and video_meta.fps > 0) else None
    video_sha = video_meta.sha256 if video_meta else None
    manifest = st.get_job_output_manifest(match_id, job_id) or {}
    # Phase 4.2 (D20): first/last/span media times come from the job's single media clock (verified decoder PTS
    # index when present, else an explicitly flagged nominal clock). Observed duration stays a frame count / fps.
    from .media_clock import resolve_media_clock

    clock = resolve_media_clock(st, match_id, job_id, fps)

    s2b_path = out_dir / "stage_2b_embeddings.parquet"
    s2b_df: Optional[pd.DataFrame] = None
    emb_by_key: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    s2b_skip_map: Dict[Tuple[int, int], Tuple[bool, str]] = {}
    if s2b_path.is_file():
        s2b_df = pd.read_parquet(s2b_path)
        s2b_missing = [c for c in STAGE_SCHEMAS["stage_2b"] if c not in s2b_df.columns]
        if s2b_missing:
            raise StorageValidationError(f"stage_2b_embeddings.parquet missing columns: {s2b_missing}")
        emb_by_key = load_embeddings(s2b_df)
        for row in s2b_df.itertuples(index=False):
            key = (int(row.frame_id), int(row.det_idx))
            s2b_skip_map[key] = (bool(row.embed_valid), str(row.embed_skip_reason or ""))

    identity_dir = out_dir / "identity"
    tracklets_root = identity_dir / "tracklets"
    tracklets_root.mkdir(parents=True, exist_ok=True)

    s9_sha = compute_sha256(s9_path)
    s2b_sha = compute_sha256(s2b_path) if s2b_path.is_file() else None
    reid_backend = manifest.get("reid_backend") or (job.get("configuration_snapshot") or {}).get("reid_backend")
    reid_sha = manifest.get("reid_sha256") or (job.get("configuration_snapshot") or {}).get("reid_sha256")

    tracklets_out: List[Dict[str, Any]] = []
    agg_features: Dict[str, np.ndarray] = {}
    agg_visibilities: Dict[str, np.ndarray] = {}

    for orig_tid, grp in df_s9.groupby("track_id", sort=True):
        orig_tid_int = int(orig_tid)
        trk_id = make_tracklet_id(orig_tid_int)
        grp_sorted = grp.sort_values("frame_id")

        unique_frames = sorted({int(f) for f in grp_sorted["frame_id"].tolist()})
        first_f = unique_frames[0]
        last_f = unique_frames[-1]
        span_frames = int(last_f - first_f + 1)

        digits = 6 if clock and clock.verified else 3
        first_s = round(clock.seconds(first_f), digits) if clock else None
        last_s = round(clock.seconds(last_f), digits) if clock else None
        obs_dur_s = round(len(unique_frames) / fps, 3) if fps else None  # frame-count durations (nominal)
        span_s = round(span_frames / fps, 3) if fps else None

        gaps = _extract_gap_intervals(unique_frames)
        total_gap_frames = sum(g["missing_frames"] for g in gaps)

        widths = (grp_sorted["x2"] - grp_sorted["x1"]).astype(float).clip(lower=0.0)
        heights = (grp_sorted["y2"] - grp_sorted["y1"]).astype(float).clip(lower=0.0)
        is_synth = grp_sorted["is_synthetic"].astype(bool)
        genuine_count = int((~is_synth).sum())
        synth_count = int(is_synth.sum())

        # Strict (frame_id, src_det_idx) join into Stage 2b without assuming row order
        valid_embs: List[np.ndarray] = []
        valid_vis: List[np.ndarray] = []
        skip_reasons: Dict[str, int] = {}
        genuine_det_refs: List[Dict[str, int]] = []
        matched_s2b_rows = 0

        for r in grp_sorted.itertuples(index=False):
            src_idx = int(r.src_det_idx)
            f_idx = int(r.frame_id)
            if bool(r.is_synthetic) or src_idx < 0:
                skip_reasons["synthetic_or_no_det"] = skip_reasons.get("synthetic_or_no_det", 0) + 1
                continue
            genuine_det_refs.append({"frame_id": f_idx, "det_idx": src_idx})
            key = (f_idx, src_idx)
            ea = emb_by_key.get(key)
            if ea is not None:
                matched_s2b_rows += 1
                valid_embs.append(ea[0])
                valid_vis.append(ea[1])
            else:
                meta_s2b = s2b_skip_map.get(key)
                reason = (meta_s2b[1] if (meta_s2b and meta_s2b[1]) else "below_gate_or_absent") if s2b_df is not None else "no_stage_2b_file"
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

        obs_count = int(len(grp_sorted))
        valid_emb_count = len(valid_embs)
        emb_cov = round(valid_emb_count / max(genuine_count, 1), 4) if genuine_count > 0 else 0.0

        if valid_emb_count >= 3:
            app_status = "READY"
        elif valid_emb_count >= 1:
            app_status = "LIMITED"
        else:
            app_status = "APPEARANCE_STARVED"

        mean_vis_parts: Optional[List[float]] = None
        if valid_emb_count > 0:
            parts_agg, vis_agg = aggregate_track_parts(
                np.asarray(valid_embs, dtype=np.float32),
                np.asarray(valid_vis, dtype=np.float32),
            )
            agg_features[f"{trk_id}_emb"] = parts_agg
            agg_visibilities[f"{trk_id}_vis"] = vis_agg
            mean_vis_parts = [round(float(v), 4) for v in vis_agg.tolist()]

        sample_det_refs: List[Dict[str, int]] = []
        if genuine_det_refs:
            idxs = sorted({0, len(genuine_det_refs) // 2, len(genuine_det_refs) - 1})
            sample_det_refs = [genuine_det_refs[i] for i in idxs]

        summary = {
            "schema_version": TRACKLET_SCHEMA_VERSION,
            "match_id": match_id,
            "job_id": job_id,
            "tracklet_id": trk_id,
            "original_track_id": orig_tid_int,
            "source_stage": "stage_9",
            "sample_detection_refs": sample_det_refs,
            "first_frame": first_f,
            "last_frame": last_f,
            "first_timestamp_s": first_s,
            "last_timestamp_s": last_s,
            "fps_verified": fps,
            "unique_observed_frames": len(unique_frames),
            "observation_count": obs_count,
            "genuine_observation_count": genuine_count,
            "synthetic_observation_count": synth_count,
            "span_frames": span_frames,
            "observed_duration_s": obs_dur_s,
            "first_to_last_span_s": span_s,
            "internal_gap_count": len(gaps),
            "total_gap_frames": total_gap_frames,
            "gap_intervals": gaps,
            "bbox_stats": {
                "mean_width_px": round(float(widths.mean()), 2),
                "median_width_px": round(float(widths.median()), 2),
                "mean_height_px": round(float(heights.mean()), 2),
                "median_height_px": round(float(heights.median()), 2),
                "min_height_px": round(float(heights.min()), 2),
                "max_height_px": round(float(heights.max()), 2),
            },
            "mean_track_confidence": round(float(grp_sorted["track_confidence"].mean()), 4),
            "embedding_provenance": {
                "stage_2b_present": s2b_df is not None,
                "reid_backend": reid_backend,
                "reid_checkpoint_sha256": reid_sha,
                "valid_embedding_count": valid_emb_count,
                "embedding_coverage_ratio": emb_cov,
                "appearance_status": app_status,
                "mean_part_visibility": mean_vis_parts,
                "skip_reason_counts": skip_reasons,
            },
            "source_artifacts": {
                "stage_9_file": "stage_9_final.parquet",
                "stage_9_sha256": s9_sha,
                "stage_2b_file": "stage_2b_embeddings.parquet" if s2b_path.is_file() else None,
                "stage_2b_sha256": s2b_sha,
                "source_video_sha256": video_sha,
            },
            "crops": [],
            "generated_at": _utc_now(),
        }

        t_dir = tracklets_root / trk_id
        t_dir.mkdir(parents=True, exist_ok=True)
        (t_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tracklets_out.append(summary)

    # Save aggregated descriptor arrays outside JSON manifests
    feat_npz_path = identity_dir / "tracklet_features.npz"
    if agg_features:
        np.savez_compressed(feat_npz_path, **agg_features, **agg_visibilities)
    elif feat_npz_path.exists():
        feat_npz_path.unlink()

    index_payload = {
        "schema_version": TRACKLET_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "generated_at": _utc_now(),
        "fps_verified": fps,
        "media_clock": clock.provenance() if clock else None,
        "source_video_sha256": video_sha,
        "stage_9_sha256": s9_sha,
        "stage_2b_sha256": s2b_sha,
        "tracklet_count": len(tracklets_out),
        "appearance_ready_count": sum(1 for t in tracklets_out if t["embedding_provenance"]["appearance_status"] == "READY"),
        "appearance_limited_count": sum(1 for t in tracklets_out if t["embedding_provenance"]["appearance_status"] == "LIMITED"),
        "appearance_starved_count": sum(1 for t in tracklets_out if t["embedding_provenance"]["appearance_status"] == "APPEARANCE_STARVED"),
        "tracklets": tracklets_out,
    }
    (identity_dir / "tracklets_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return index_payload


def load_tracklet_feature_map(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    st = store or get_local_store()
    out_dir = st.get_job_output_dir(match_id, job_id)
    npz_path = out_dir / "identity" / "tracklet_features.npz"
    if not npz_path.is_file():
        return {}
    feats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    with np.load(npz_path) as data:
        keys = set(data.files)
        for k in keys:
            if k.endswith("_emb"):
                trk_id = k[:-4]
                vis_k = f"{trk_id}_vis"
                emb = np.asarray(data[k], dtype=np.float32)
                vis = np.asarray(data[vis_k], dtype=np.float32) if vis_k in keys else np.zeros(emb.shape[0], dtype=np.float32)
                feats[trk_id] = (emb, vis)
    return feats

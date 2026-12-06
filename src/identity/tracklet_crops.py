"""Phase C: Tracklet representative crop extraction with strict frame & bbox provenance."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from src.exp_det_track.utils import STAGE_SCHEMAS
from src.storage.local_store import (
    LocalStorageService,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)
from .tracklet_layer import make_tracklet_id

CROP_SCHEMA_VERSION = "1.0.0"


def _select_representative_rows(grp_sorted: pd.DataFrame, max_crops: int = 3) -> List[Tuple[str, Any]]:
    """
    Pick up to max_crops temporally spaced observations (early, middle, late),
    preferring genuine non-synthetic boxes and avoiding near-duplicate adjacent frames.
    """
    if grp_sorted.empty:
        return []

    non_synth = grp_sorted[~grp_sorted["is_synthetic"].astype(bool)]
    pool = non_synth if not non_synth.empty else grp_sorted
    n = len(pool)

    if n == 1:
        return [("early", pool.iloc[0])]
    if n == 2:
        return [("early", pool.iloc[0]), ("late", pool.iloc[-1])]

    slots: List[Tuple[str, int]] = [
        ("early", 0),
        ("middle", n // 2),
        ("late", n - 1),
    ]
    if max_crops >= 5 and n >= 10:
        slots = [
            ("early", 0),
            ("quarter", n // 4),
            ("middle", n // 2),
            ("three_quarter", (3 * n) // 4),
            ("late", n - 1),
        ]

    picked: List[Tuple[str, Any]] = []
    seen_frames: set[int] = set()
    for slot_name, idx in slots[:max_crops]:
        row = pool.iloc[idx]
        fid = int(row["frame_id"])
        if fid in seen_frames:
            continue
        seen_frames.add(fid)
        picked.append((slot_name, row))
    return picked


def extract_tracklet_crops(
    match_id: str,
    job_id: str,
    *,
    max_crops_per_track: int = 3,
    preview_max_dim: Optional[int] = None,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """
    Extract representative visual crops per tracklet from the match's uploaded video.
    Clips coordinates to frame boundaries, validates decoded pixels, and preserves job isolation.
    """
    st = store or get_local_store()
    st.get_job(job_id, match_id=match_id)

    out_dir = st.get_job_output_dir(match_id, job_id)
    s9_path = out_dir / "stage_9_final.parquet"
    if not s9_path.is_file():
        raise StorageNotFoundError(
            f"stage_9_final.parquet missing for match '{match_id}' job '{job_id}'."
        )

    video_abs = st.get_match_video_abs_path(match_id)
    if video_abs is None or not video_abs.is_file():
        raise StorageNotFoundError(f"Original uploaded video missing for match '{match_id}'.")

    video_meta = st.get_video_metadata(match_id)
    fps = float(video_meta.fps) if (video_meta and video_meta.fps and video_meta.fps > 0) else None
    video_sha = video_meta.sha256 if video_meta else None

    df_s9 = pd.read_parquet(s9_path)
    missing = [c for c in STAGE_SCHEMAS["stage_9"] if c not in df_s9.columns]
    if missing:
        raise StorageValidationError(f"stage_9_final.parquet missing columns: {missing}")

    # Plan extraction requests indexed by frame_id for single-pass decoding
    requests_by_frame: Dict[int, List[Tuple[str, int, str, Dict[str, float]]]] = {}
    crops_by_tracklet: Dict[str, List[Dict[str, Any]]] = {}

    for orig_tid, grp in df_s9.groupby("track_id", sort=True):
        orig_tid_int = int(orig_tid)
        trk_id = make_tracklet_id(orig_tid_int)
        crops_by_tracklet[trk_id] = []
        grp_sorted = grp.sort_values("frame_id")
        for slot_name, row in _select_representative_rows(grp_sorted, max_crops=max_crops_per_track):
            fid = int(row["frame_id"])
            bbox = {
                "x1": float(row["x1"]),
                "y1": float(row["y1"]),
                "x2": float(row["x2"]),
                "y2": float(row["y2"]),
            }
            requests_by_frame.setdefault(fid, []).append((trk_id, orig_tid_int, slot_name, bbox))

    cap = cv2.VideoCapture(str(video_abs))
    if not cap.isOpened():
        raise StorageValidationError(f"OpenCV failed to open match video for crop extraction: {video_abs.name}")

    identity_dir = out_dir / "identity"
    tracklets_root = identity_dir / "tracklets"
    total_extracted = 0
    total_failed = 0

    try:
        sorted_fids = sorted(requests_by_frame.keys())
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        for target_fid in sorted_fids:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_fid)
            ok, frame = cap.read()
            ts_s = round(target_fid / fps, 3) if fps else None

            for trk_id, orig_tid_int, slot_name, bbox in requests_by_frame[target_fid]:
                crop_dir = tracklets_root / trk_id / "crops"
                crop_dir.mkdir(parents=True, exist_ok=True)
                crop_id = f"crp_{trk_id}_{slot_name}_f{target_fid}"

                if not ok or frame is None or frame.size == 0:
                    total_failed += 1
                    crops_by_tracklet[trk_id].append(
                        {
                            "schema_version": CROP_SCHEMA_VERSION,
                            "crop_id": crop_id,
                            "match_id": match_id,
                            "job_id": job_id,
                            "tracklet_id": trk_id,
                            "original_track_id": orig_tid_int,
                            "slot": slot_name,
                            "frame_id": target_fid,
                            "video_timestamp_s": ts_s,
                            "original_bbox": bbox,
                            "clipped_bbox": None,
                            "crop_width": 0,
                            "crop_height": 0,
                            "relative_path": None,
                            "source_video_sha256": video_sha,
                            "extraction_status": "frame_decode_failed",
                        }
                    )
                    continue

                fh, fw = frame.shape[:2]
                cx1 = max(0, min(fw, int(np.floor(bbox["x1"]))))
                cy1 = max(0, min(fh, int(np.floor(bbox["y1"]))))
                cx2 = max(0, min(fw, int(np.ceil(bbox["x2"]))))
                cy2 = max(0, min(fh, int(np.ceil(bbox["y2"]))))

                if cx2 - cx1 < 2 or cy2 - cy1 < 2:
                    total_failed += 1
                    crops_by_tracklet[trk_id].append(
                        {
                            "schema_version": CROP_SCHEMA_VERSION,
                            "crop_id": crop_id,
                            "match_id": match_id,
                            "job_id": job_id,
                            "tracklet_id": trk_id,
                            "original_track_id": orig_tid_int,
                            "slot": slot_name,
                            "frame_id": target_fid,
                            "video_timestamp_s": ts_s,
                            "original_bbox": bbox,
                            "clipped_bbox": {"x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2},
                            "crop_width": max(0, cx2 - cx1),
                            "crop_height": max(0, cy2 - cy1),
                            "relative_path": None,
                            "source_video_sha256": video_sha,
                            "extraction_status": "invalid_or_empty_bbox",
                        }
                    )
                    continue

                crop_bgr = frame[cy1:cy2, cx1:cx2]
                out_img = crop_bgr
                if preview_max_dim and preview_max_dim > 0:
                    ch, cw = crop_bgr.shape[:2]
                    m_dim = max(ch, cw)
                    if m_dim > preview_max_dim:
                        scale = preview_max_dim / float(m_dim)
                        out_img = cv2.resize(
                            crop_bgr,
                            (max(2, int(round(cw * scale))), max(2, int(round(ch * scale)))),
                            interpolation=cv2.INTER_AREA,
                        )

                filename = f"{slot_name}.jpg"
                dest_path = crop_dir / filename
                cv2.imwrite(str(dest_path), out_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                rel_path = f"tracklets/{trk_id}/crops/{filename}"
                total_extracted += 1
                crops_by_tracklet[trk_id].append(
                    {
                        "schema_version": CROP_SCHEMA_VERSION,
                        "crop_id": crop_id,
                        "match_id": match_id,
                        "job_id": job_id,
                        "tracklet_id": trk_id,
                        "original_track_id": orig_tid_int,
                        "slot": slot_name,
                        "frame_id": target_fid,
                        "video_timestamp_s": ts_s,
                        "original_bbox": bbox,
                        "clipped_bbox": {"x1": cx1, "y1": cy1, "x2": cx2, "y2": cy2},
                        "crop_width": int(crop_bgr.shape[1]),
                        "crop_height": int(crop_bgr.shape[0]),
                        "stored_width": int(out_img.shape[1]),
                        "stored_height": int(out_img.shape[0]),
                        "frame_width": fw or frame_w,
                        "frame_height": fh or frame_h,
                        "relative_path": rel_path,
                        "source_video_sha256": video_sha,
                        "extraction_status": "ok",
                    }
                )
    finally:
        cap.release()

    # Merge crop provenance back into tracklets/<trk_id>/summary.json and tracklets_index.json
    idx_path = identity_dir / "tracklets_index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {"tracklets": []}
    for trk_id, crop_records in crops_by_tracklet.items():
        t_dir = tracklets_root / trk_id
        t_dir.mkdir(parents=True, exist_ok=True)
        (t_dir / "crops" / "manifest.json").write_text(
            json.dumps({"match_id": match_id, "job_id": job_id, "tracklet_id": trk_id, "crops": crop_records}, indent=2),
            encoding="utf-8",
        )
        sum_path = t_dir / "summary.json"
        if sum_path.is_file():
            s_obj = json.loads(sum_path.read_text(encoding="utf-8"))
            s_obj["crops"] = crop_records
            sum_path.write_text(json.dumps(s_obj, indent=2), encoding="utf-8")

    for item in idx_data.get("tracklets", []):
        tid_s = item.get("tracklet_id")
        if tid_s in crops_by_tracklet:
            item["crops"] = crops_by_tracklet[tid_s]
    idx_data["crops_extracted_count"] = total_extracted
    idx_data["crops_failed_count"] = total_failed
    idx_data["crops_updated_at"] = _utc_now()
    idx_path.write_text(json.dumps(idx_data, indent=2), encoding="utf-8")

    return {
        "match_id": match_id,
        "job_id": job_id,
        "tracklets_processed": len(crops_by_tracklet),
        "crops_extracted": total_extracted,
        "crops_failed": total_failed,
    }

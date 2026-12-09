# src/exp_det_track/postprocess/lineage.py
"""Structured Stage 5 & Stage 6 track lineage manifests and duplicate track-frame integrity guards."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import pandas as pd
from pydantic import BaseModel, Field

LINEAGE_SCHEMA_VERSION = "1.0.0"
STAGE_5_LINEAGE_FILENAME = "stage_5_lineage.json"
STAGE_6_LINEAGE_FILENAME = "stage_6_lineage.json"
DUPLICATE_TRACK_FRAME_CONFLICT = "DUPLICATE_TRACK_FRAME_CONFLICT"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest for an artifact on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(target_path: Path, payload: Dict[str, Any]) -> None:
    """Write validated JSON atomically using tempfile + fsync + os.replace."""
    raw = json.dumps(payload, indent=2, ensure_ascii=False)
    json.loads(raw)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".lin_", suffix=".json", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(raw + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(str(tmp_path), str(target_path))
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def resolve_job_id_from_dir(ckpt_dir: Path, fallback_exp_id: Optional[str] = None) -> str:
    """Infer job_id from env or output workspace directory name without fabricating empty strings."""
    env_job = (os.getenv("SPORTSALGO_JOB_ID") or "").strip()
    if env_job:
        return env_job
    if ckpt_dir.name == "pipeline" and ckpt_dir.parent.name:
        return ckpt_dir.parent.name
    if ckpt_dir.name:
        return ckpt_dir.name
    return (fallback_exp_id or "unknown_job").strip() or "unknown_job"


def check_duplicate_track_frames(df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """
    Compute exact UNIQUE(track_id, frame_id) diagnostics without modifying rows.

    Definitions:
      - duplicate_track_frame_groups: count of distinct (track_id, frame_id) keys with > 1 row.
      - duplicate_track_frame_excess_rows: total extra rows beyond 1 per duplicate group.
      - dup_tf: alias equal to duplicate_track_frame_groups (Prompt 01 audit terminology).
    """
    if df is None or df.empty or "track_id" not in df.columns or "frame_id" not in df.columns:
        return {
            "duplicate_track_frame_groups": 0,
            "duplicate_track_frame_excess_rows": 0,
            "dup_tf": 0,
            "unique_track_frame_valid": True,
            "sample_conflicts": [],
        }

    counts = df.groupby(["track_id", "frame_id"], sort=True).size()
    dup_counts = counts[counts > 1]
    n_groups = int(len(dup_counts))
    excess_rows = int((dup_counts - 1).sum()) if n_groups > 0 else 0
    samples = [
        {"track_id": int(tid), "frame_id": int(fid), "row_count": int(cnt)}
        for (tid, fid), cnt in dup_counts.iloc[:10].items()
    ]
    return {
        "duplicate_track_frame_groups": n_groups,
        "duplicate_track_frame_excess_rows": excess_rows,
        "dup_tf": n_groups,
        "unique_track_frame_valid": n_groups == 0 and excess_rows == 0,
        "sample_conflicts": samples,
    }


def assert_unique_track_frame(df: pd.DataFrame, stage_label: str) -> Dict[str, Any]:
    """Fail loudly if UNIQUE(track_id, frame_id) is violated."""
    diag = check_duplicate_track_frames(df)
    if not diag["unique_track_frame_valid"]:
        raise RuntimeError(
            f"[{stage_label}] CRITICAL {DUPLICATE_TRACK_FRAME_CONFLICT}: "
            f"duplicate_track_frame_groups={diag['duplicate_track_frame_groups']}, "
            f"duplicate_track_frame_excess_rows={diag['duplicate_track_frame_excess_rows']}, "
            f"samples={diag['sample_conflicts']}. Rows must NOT be silently deleted."
        )
    return diag


class LineageArtifactRef(BaseModel):
    relative_path: str
    sha256: Optional[str] = None
    row_count: int
    unique_track_count: int


class Stage5SourceTrack(BaseModel):
    stage: Literal["stage_3", "stage_4"]
    track_id: int
    direction: Literal["forward", "backward"]


class Stage5MergeRecord(BaseModel):
    output_track_id: Optional[int] = None
    sources: List[Stage5SourceTrack]
    method: Literal[
        "hungarian_iou",
        "unmatched_forward",
        "unmatched_backward_orphan",
        "hungarian_iou_rejected",
        "stage5_app_veto",
    ]
    accepted: bool
    overlap_frames: int = 0
    overlap_ratio: Optional[float] = None
    mean_iou: Optional[float] = None
    cos_sim: Optional[float] = None
    dedup_dropped_completely: bool = False
    rejection_reason: Optional[str] = None


class Stage5LineageManifest(BaseModel):
    schema_version: str = LINEAGE_SCHEMA_VERSION
    job_id: str
    stage: Literal["stage_5"] = "stage_5"
    created_at: str = Field(default_factory=_utc_now)
    inputs: Dict[str, LineageArtifactRef]
    output: LineageArtifactRef
    merges: List[Stage5MergeRecord]
    source_to_output_map: Dict[str, Optional[int]]
    counts: Dict[str, int] = Field(default_factory=dict)


class Stage6EdgeRecord(BaseModel):
    tail_id: int
    head_id: int
    method: str
    accepted: bool
    gap_frames: Optional[int] = None
    spatial_dist_px: Optional[float] = None
    geom_score: Optional[float] = None
    app_similarity: Optional[float] = None
    app_mode: Optional[str] = None
    rejection_reason: Optional[str] = None


class Stage6ComponentRecord(BaseModel):
    output_track_id: int
    source_stage_5_track_ids: List[int]
    method: str
    is_merged: bool


class Stage6LineageManifest(BaseModel):
    schema_version: str = LINEAGE_SCHEMA_VERSION
    job_id: str
    stage: Literal["stage_6"] = "stage_6"
    created_at: str = Field(default_factory=_utc_now)
    inputs: Dict[str, LineageArtifactRef]
    output: LineageArtifactRef
    methods_applied: List[str]
    appearance_policy: Dict[str, Any] = Field(default_factory=dict)
    edges_accepted: List[Stage6EdgeRecord] = Field(default_factory=list)
    edges_rejected: List[Stage6EdgeRecord] = Field(default_factory=list)
    components: List[Stage6ComponentRecord] = Field(default_factory=list)
    source_to_output_map: Dict[str, int]
    integrity: Dict[str, Any] = Field(default_factory=dict)
    counts: Dict[str, int] = Field(default_factory=dict)


def compose_track_lineage(
    stage5_payload: Dict[str, Any],
    stage6_payload: Dict[str, Any],
    *,
    stage9_track_ids: Optional[Iterable[int]] = None,
) -> Dict[str, Any]:
    """
    Validate and compose Stage 3 / Stage 4 -> Stage 5 -> Stage 6 (-> Stage 9) track lineage.
    Raises ValueError if manifests are malformed or omit source track mappings.
    """
    s5 = Stage5LineageManifest.model_validate(stage5_payload)
    s6 = Stage6LineageManifest.model_validate(stage6_payload)

    s5_sources_by_out: Dict[int, Dict[str, Any]] = {}
    for rec in s5.merges:
        if rec.output_track_id is None:
            continue
        entry = s5_sources_by_out.setdefault(
            int(rec.output_track_id),
            {"stage_3_ids": set(), "stage_4_ids": set(), "methods": set()},
        )
        entry["methods"].add(rec.method)
        for src in rec.sources:
            if src.stage == "stage_3":
                entry["stage_3_ids"].add(int(src.track_id))
            elif src.stage == "stage_4":
                entry["stage_4_ids"].add(int(src.track_id))

    s6_expected_in = s6.inputs.get("stage_5")
    if s6_expected_in and len(s6.source_to_output_map) < s6_expected_in.unique_track_count:
        raise ValueError(
            f"Incomplete Stage 6 source_to_output_map: mapped {len(s6.source_to_output_map)} "
            f"of {s6_expected_in.unique_track_count} input tracks."
        )

    by_final_track: Dict[int, Dict[str, Any]] = {}
    for comp in s6.components:
        out_tid = int(comp.output_track_id)
        s5_ids = sorted(int(x) for x in comp.source_stage_5_track_ids)
        s3_ids: Set[int] = set()
        s4_ids: Set[int] = set()
        s5_methods: Set[str] = set()
        for sid in s5_ids:
            info = s5_sources_by_out.get(sid)
            if not info:
                raise ValueError(f"Stage 6 source track {sid} missing from Stage 5 lineage.")
            s3_ids |= info["stage_3_ids"]
            s4_ids |= info["stage_4_ids"]
            s5_methods |= info["methods"]
        by_final_track[out_tid] = {
            "final_track_id": out_tid,
            "stage_6_method": comp.method,
            "stage_5_track_ids": s5_ids,
            "stage_3_forward_ids": sorted(s3_ids),
            "stage_4_backward_ids": sorted(s4_ids),
            "stage_5_methods": sorted(s5_methods),
        }

    if stage9_track_ids is not None:
        s9_set = {int(t) for t in stage9_track_ids}
        missing = sorted(s9_set - set(by_final_track.keys()))
        if missing:
            raise ValueError(f"Stage 9 track IDs missing from composed Stage 6 lineage: {missing[:10]}")

    return {
        "schema_version": LINEAGE_SCHEMA_VERSION,
        "lineage_available": True,
        "stage_5_job_id": s5.job_id,
        "stage_6_job_id": s6.job_id,
        "tracks": by_final_track,
    }


def load_job_lineage(output_dir: Path) -> Dict[str, Any]:
    """
    Read Stage 5 and Stage 6 lineage manifests cleanly for a job directory.
    Historical jobs without sidecars return lineage_available=False without fabrication.
    """
    s5_path = output_dir / STAGE_5_LINEAGE_FILENAME
    s6_path = output_dir / STAGE_6_LINEAGE_FILENAME
    has_s5 = s5_path.is_file()
    has_s6 = s6_path.is_file()
    if not has_s5 and not has_s6:
        return {
            "lineage_available": False,
            "stage_5_lineage_present": False,
            "stage_6_lineage_present": False,
            "tracks": {},
        }

    s5_raw = json.loads(s5_path.read_text(encoding="utf-8")) if has_s5 else None
    s6_raw = json.loads(s6_path.read_text(encoding="utf-8")) if has_s6 else None

    if s5_raw is not None and s6_raw is not None:
        composed = compose_track_lineage(s5_raw, s6_raw)
        composed["stage_5_lineage_present"] = True
        composed["stage_6_lineage_present"] = True
        composed["stage_5"] = s5_raw
        composed["stage_6"] = s6_raw
        return composed

    return {
        "lineage_available": False,
        "stage_5_lineage_present": has_s5,
        "stage_6_lineage_present": has_s6,
        "stage_5": s5_raw,
        "stage_6": s6_raw,
        "tracks": {},
        "partial_note": "Both stage_5_lineage.json and stage_6_lineage.json are required for full lineage composition.",
    }

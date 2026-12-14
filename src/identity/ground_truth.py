"""SportsAlgo Prompt 07 independent ground-truth annotation storage & blind workflow."""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections import Counter
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from src.pipeline.image_artifacts import atomic_write
from src.pipeline.model_registry import compute_sha256
from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)

from .evidence_access import load_evidence, output_directory
from .evidence_contracts import EVIDENCE_MANIFEST
from .evidence_provenance import artifact_hash, read_job_sources
from .roster_manager import RosterManager
from .tracklet_layer import make_tracklet_id

GT_SCHEMA_VERSION = "1.0.0"
GT_POLICY_VERSION = "prompt07_blind_v1"
GT_IDENTITY_RE = re.compile(r"^GT_PLAYER_[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")


class GroundTruthDatasetStatus(str, Enum):
    DRAFT = "DRAFT"
    FROZEN = "FROZEN"


class GroundTruthDatasetSplit(str, Enum):
    PILOT = "PILOT"
    DEVELOPMENT = "DEVELOPMENT"
    HOLDOUT = "HOLDOUT"


class GroundTruthLabelStatus(str, Enum):
    IDENTIFIED = "IDENTIFIED"
    UNKNOWN = "UNKNOWN"
    AMBIGUOUS = "AMBIGUOUS"
    INSUFFICIENT_VISUAL_EVIDENCE = "INSUFFICIENT_VISUAL_EVIDENCE"
    CONTAMINATED_TRACKLET = "CONTAMINATED_TRACKLET"
    NOT_EVALUABLE = "NOT_EVALUABLE"


class GroundTruthAnnotationConfidence(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class GroundTruthAdjudicationStatus(str, Enum):
    SINGLE_ANNOTATOR = "SINGLE_ANNOTATOR"
    AGREED = "AGREED"
    DISAGREEMENT = "DISAGREEMENT"
    ADJUDICATED = "ADJUDICATED"


class GroundTruthConditionTag(str, Enum):
    DAYLIGHT = "DAYLIGHT"
    NIGHT = "NIGHT"
    POOR_LIGHTING = "POOR_LIGHTING"
    HEAVY_OCCLUSION = "HEAVY_OCCLUSION"
    PARTIAL_BODY_VISIBLE = "PARTIAL_BODY_VISIBLE"
    DISTANT_PLAYER = "DISTANT_PLAYER"
    LOW_RESOLUTION = "LOW_RESOLUTION"
    SIMILAR_KIT_APPEARANCE = "SIMILAR_KIT_APPEARANCE"
    DIFFERENT_VIEWPOINT = "DIFFERENT_VIEWPOINT"
    MOTION_BLUR = "MOTION_BLUR"
    OTHER = "OTHER"


UNRESOLVED_LABEL_STATES = frozenset(
    {
        GroundTruthLabelStatus.UNKNOWN.value,
        GroundTruthLabelStatus.AMBIGUOUS.value,
        GroundTruthLabelStatus.INSUFFICIENT_VISUAL_EVIDENCE.value,
        GroundTruthLabelStatus.CONTAMINATED_TRACKLET.value,
        GroundTruthLabelStatus.NOT_EVALUABLE.value,
    }
)


class GroundTruthIdentity(BaseModel):
    schema_version: str = GT_SCHEMA_VERSION
    gt_identity_key: str
    roster_player_id: Optional[str] = None
    roster_display_label: Optional[str] = None
    jersey_number: Optional[str] = None
    team_id: Optional[str] = None
    team_name: Optional[str] = None
    identity_verification_status: str = "OPERATOR_CREATED"
    supporting_reference_info: Optional[str] = None
    annotation_notes: str = ""
    created_by: str
    created_at: str
    updated_at: str


class GroundTruthTrackletAnnotation(BaseModel):
    schema_version: str = GT_SCHEMA_VERSION
    tracklet_id: str
    source_track_id: int
    match_id: str
    job_id: str
    gt_identity_key: Optional[str] = None
    roster_player_id: Optional[str] = None
    label_status: GroundTruthLabelStatus
    annotation_confidence: GroundTruthAnnotationConfidence = GroundTruthAnnotationConfidence.MEDIUM
    annotator_id: str
    annotated_at: str
    annotation_policy_version: str = GT_POLICY_VERSION
    evidence_refs: List[Dict[str, Any]] = Field(default_factory=list)
    supporting_frame_ids: List[int] = Field(default_factory=list)
    decoder_timestamps_s: List[float] = Field(default_factory=list)
    annotation_note: str = ""
    condition_tags: List[GroundTruthConditionTag] = Field(default_factory=list)
    annotation_revision: int = 1
    last_event_id: str
    supersedes_event_id: Optional[str] = None
    adjudication_status: GroundTruthAdjudicationStatus = GroundTruthAdjudicationStatus.SINGLE_ANNOTATOR
    annotator_submissions: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class GroundTruthAnnotationEvent(BaseModel):
    schema_version: str = GT_SCHEMA_VERSION
    event_id: str
    dataset_id: str
    dataset_revision: int
    match_id: str
    job_id: str
    event_type: str
    tracklet_id: Optional[str] = None
    gt_identity_key: Optional[str] = None
    previous_label: Optional[Dict[str, Any]] = None
    new_label: Optional[Dict[str, Any]] = None
    annotator_id: str
    timestamp: str
    change_reason: str = ""
    evidence_refs: List[Dict[str, Any]] = Field(default_factory=list)
    superseded_annotation_revision: Optional[int] = None


class GroundTruthDatasetManifest(BaseModel):
    schema_version: str = GT_SCHEMA_VERSION
    dataset_id: str
    dataset_family_id: str
    parent_dataset_id: Optional[str] = None
    match_id: str
    job_id: str
    source_video_sha256: str
    created_at: str
    updated_at: str
    annotator_id: str
    annotation_policy_version: str = GT_POLICY_VERSION
    dataset_status: GroundTruthDatasetStatus = GroundTruthDatasetStatus.DRAFT
    dataset_revision: int = 1
    evidence_revision: str
    evidence_available: bool = False
    evidence_stale: bool = False
    tracker_run_reference: str
    model_provenance: Dict[str, Any] = Field(default_factory=dict)
    embedding_space_reference: Dict[str, Any] = Field(default_factory=dict)
    fps: float
    frame_count: int
    duration_seconds: float
    dataset_split: GroundTruthDatasetSplit = GroundTruthDatasetSplit.PILOT
    split_scope: str = "SINGLE_MATCH_PILOT"
    double_annotation_enabled: bool = False
    annotation_completeness: Dict[str, Any] = Field(default_factory=dict)
    frozen_at: Optional[str] = None
    notes: str = ""


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, indent=2, sort_keys=False) + "\n"


def _jsonl_dumps(items: Sequence[Dict[str, Any]]) -> str:
    if not items:
        return ""
    return "".join(json.dumps(item, separators=(",", ":")) + "\n" for item in items)


def _finite_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _normalize_condition_tags(raw: Optional[Sequence[str]]) -> List[GroundTruthConditionTag]:
    out: List[GroundTruthConditionTag] = []
    seen: set[str] = set()
    for item in raw or []:
        key = str(item or "").strip().upper()
        if not key or key in seen:
            continue
        try:
            tag = GroundTruthConditionTag(key)
        except ValueError as exc:
            raise StorageValidationError(f"Unsupported condition_tag '{item}'.") from exc
        out.append(tag)
        seen.add(tag.value)
    return out


def _validate_non_empty_id(value: str, field_name: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned or len(cleaned) > 120:
        raise StorageValidationError(f"Invalid {field_name}: must be 1..120 characters.")
    if any(ch in cleaned for ch in ("/", "\\", "..", "\n", "\r", "\0")):
        raise StorageValidationError(f"Unsafe characters in {field_name}.")
    return cleaned


class GroundTruthAnnotationService:
    """
    Independent tracklet-level ground-truth annotation repository scoped cleanly to (match_id).

    Strictly BLIND: never reads Prompt 05 identity_reconciliation artifacts or Prompt 06
    player_candidates so candidate predictions cannot leak into human annotation views.
    """

    def __init__(self, match_id: str, *, store: Optional[LocalStorageService] = None) -> None:
        self.store = store or get_local_store()
        self.match = self.store.get_match(match_id)
        self.match_id = match_id
        self.root = self.store.safe_resolve(Path("matches") / match_id / "evaluation" / "ground_truth")

    def _dataset_dir(self, dataset_id: str) -> Path:
        self.store.validate_identifier(dataset_id, "dataset_id")
        return self.store.safe_resolve(
            Path("matches") / self.match_id / "evaluation" / "ground_truth" / "datasets" / dataset_id
        )

    def _latest_ptr_path(self, job_id: str) -> Path:
        self.store.validate_identifier(job_id, "job_id")
        return self.store.safe_resolve(
            Path("matches") / self.match_id / "evaluation" / "ground_truth" / "latest_by_job" / f"{job_id}.json"
        )

    @staticmethod
    def _dataset_files(ds_dir: Path) -> Dict[str, Path]:
        return {
            "manifest.json": ds_dir / "manifest.json",
            "identities.json": ds_dir / "identities.json",
            "annotations.json": ds_dir / "annotations.json",
            "annotation_events.jsonl": ds_dir / "annotation_events.jsonl",
        }

    @classmethod
    def _write_dataset_files(
        cls,
        ds_dir: Path,
        *,
        manifest: GroundTruthDatasetManifest,
        identities: List[Dict[str, Any]],
        annotations: Dict[str, Dict[str, Any]],
        events: List[Dict[str, Any]],
    ) -> None:
        ds_dir.mkdir(parents=True, exist_ok=True)
        files_text = {
            "manifest.json": _json_dumps(manifest.model_dump(mode="json")),
            "identities.json": _json_dumps(identities),
            "annotations.json": _json_dumps(annotations),
            "annotation_events.jsonl": _jsonl_dumps(events),
        }
        checksums: Dict[str, str] = {}
        for name, text in files_text.items():
            target = ds_dir / name
            atomic_write(target, text.encode("utf-8"))
            checksums[name] = _sha256_text(text)
        atomic_write(
            ds_dir / "checksums.json",
            _json_dumps(
                {
                    "schema_version": GT_SCHEMA_VERSION,
                    "dataset_id": manifest.dataset_id,
                    "updated_at": manifest.updated_at,
                    "files": checksums,
                }
            ).encode("utf-8"),
        )

    @classmethod
    def _verify_and_load_dataset_bundle(cls, ds_dir: Path) -> Tuple[Dict[str, Any], str]:
        if not ds_dir.is_dir():
            raise StorageNotFoundError(f"Ground-truth dataset directory '{ds_dir.name}' not found.")
        chk_path = ds_dir / "checksums.json"
        if not chk_path.is_file():
            raise StorageConflictError(f"Ground-truth dataset '{ds_dir.name}' is missing checksums.json (CORRUPT).")
        try:
            chk_raw = json.loads(chk_path.read_text(encoding="utf-8"))
            expected_files = chk_raw.get("files") or {}
            files = cls._dataset_files(ds_dir)
            for name, path in files.items():
                if name not in expected_files or not path.is_file():
                    raise StorageConflictError(
                        f"Ground-truth dataset '{ds_dir.name}' is incomplete or missing '{name}' (CORRUPT)."
                    )
                actual = compute_sha256(path)
                if actual != expected_files[name]:
                    raise StorageConflictError(
                        f"Checksum mismatch for ground-truth dataset '{ds_dir.name}/{name}' (CORRUPT)."
                    )
            manifest = json.loads(files["manifest.json"].read_text(encoding="utf-8"))
            identities = json.loads(files["identities.json"].read_text(encoding="utf-8"))
            annotations = json.loads(files["annotations.json"].read_text(encoding="utf-8"))
            events_txt = files["annotation_events.jsonl"].read_text(encoding="utf-8")
            events = [json.loads(line) for line in events_txt.splitlines() if line.strip()]
            return {
                "manifest": manifest,
                "identities": identities,
                "annotations": annotations,
                "events": events,
                "checksums": expected_files,
            }, "VERIFIED"
        except StorageConflictError:
            raise
        except Exception as exc:
            raise StorageConflictError(f"Failed to read ground-truth dataset '{ds_dir.name}': {exc}") from exc

    def _inspect_job_sources_blind(self, job_id: str) -> Dict[str, Any]:
        """Inspect completed CV job provenance & tracklets without touching Prompt 05/06 candidates."""
        self.store.validate_identifier(job_id, "job_id")
        job = self.store.get_job(job_id, match_id=self.match_id)
        if job.get("pipeline_id") == "input_analysis":
            raise StorageValidationError(f"Job '{job_id}' is an input_analysis job, not a CV tracking job.")
        if job.get("status") != "completed":
            raise StorageConflictError(f"CV job '{job_id}' is not completed (status={job.get('status')}).")

        sources = read_job_sources(self.store, self.match_id, job_id, allow_missing_legacy_video=False)
        if sources is None:
            raise StorageConflictError(f"Source video provenance missing for job '{job_id}'.")

        out_dir = output_directory(self.store, self.match_id, job_id)
        vid_meta = self.store.get_video_metadata(self.match_id)
        if vid_meta is None:
            raise StorageNotFoundError(f"Video metadata missing for match '{self.match_id}'.")

        manifest = self.store.get_job_output_manifest(self.match_id, job_id) or {}
        eff_path = out_dir / "effective_config.json"
        eff_cfg = json.loads(eff_path.read_text(encoding="utf-8")) if eff_path.is_file() else {}

        fps = float(vid_meta.fps or eff_cfg.get("fps") or 30.0)
        if fps <= 0 or not math.isfinite(fps):
            fps = 30.0
        frame_count = int(vid_meta.frame_count or 0)
        duration_seconds = float(vid_meta.duration_s or (frame_count / fps if frame_count > 0 else 0.0))

        # Load Prompt 03 evidence manifest if initialized
        evidence_manifest, evidence_stale = load_evidence(self.store, self.match_id, job_id, "samples")
        ev_path = out_dir / EVIDENCE_MANIFEST
        ev_sha = artifact_hash(ev_path) if ev_path.is_file() else None
        idx_path = out_dir / "identity" / "tracklets_index.json"
        idx_sha = artifact_hash(idx_path) if idx_path.is_file() else None
        idx_data = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else None

        ev_by_trk = (
            {t.tracklet_id: t for t in evidence_manifest.tracklets}
            if evidence_manifest is not None
            else {}
        )
        idx_by_trk = {t["tracklet_id"]: t for t in (idx_data or {}).get("tracklets", [])}

        # Always cross-verify tracklets from Stage 9 Parquet + enrich with Prompt 03 evidence when present
        stage9_path = out_dir / "stage_9_final.parquet"
        df = pd.read_parquet(stage9_path)
        has_ts_col = "timestamp_seconds" in df.columns
        has_gen_col = "is_synthetic" in df.columns
        has_valid_emb_col = "has_valid_embedding" in df.columns

        tracklets: List[Dict[str, Any]] = []
        if not df.empty and "track_id" in df.columns:
            for tid, grp in df.groupby("track_id", sort=True):
                tid_int = int(tid)
                trk_id = make_tracklet_id(tid_int)
                frames = grp["frame_id"].astype(int)
                f0 = int(frames.min())
                f1 = int(frames.max())

                ev_trk = ev_by_trk.get(trk_id)
                idx_trk = idx_by_trk.get(trk_id) or {}

                # Extract timestamps from decoder timestamps in evidence samples -> parquet -> fps fallback
                samples_raw = [s.model_dump(mode="json") for s in ev_trk.samples] if ev_trk else []
                sample_ts = [
                    _finite_float(s.get("timestamp_seconds"))
                    for s in samples_raw
                    if _finite_float(s.get("timestamp_seconds")) is not None
                ]
                parquet_ts: List[float] = []
                if has_ts_col:
                    for val in grp["timestamp_seconds"].tolist():
                        fv = _finite_float(val)
                        if fv is not None:
                            parquet_ts.append(fv)

                if parquet_ts:
                    t0 = float(min(parquet_ts))
                    t1 = float(max(parquet_ts))
                    ts_source = "decoder_timestamp"
                elif sample_ts and ev_trk and f0 == int(min(s.get("frame_id", f0) for s in samples_raw)) and f1 == int(max(s.get("frame_id", f1) for s in samples_raw)):
                    t0 = float(min(sample_ts))
                    t1 = float(max(sample_ts))
                    ts_source = str(samples_raw[0].get("timestamp_source") or "decoder_timestamp")
                elif _finite_float(idx_trk.get("first_timestamp_s")) is not None and _finite_float(idx_trk.get("last_timestamp_s")) is not None:
                    t0 = float(idx_trk["first_timestamp_s"])
                    t1 = float(idx_trk["last_timestamp_s"])
                    ts_source = str(idx_trk.get("timestamp_source") or "tracklets_index")
                else:
                    t0 = float(f0) / fps
                    t1 = float(f1) / fps
                    ts_source = "nominal_fps_fallback"

                obs_count = int(len(grp))
                if has_gen_col:
                    syn_count = int(grp["is_synthetic"].astype(bool).sum())
                    gen_count = obs_count - syn_count
                else:
                    syn_count = 0
                    gen_count = obs_count

                emb_valid_count = int(grp["has_valid_embedding"].astype(bool).sum()) if has_valid_emb_col else len(samples_raw)

                sample_vis_values = {str(s.get("visibility_mask_status") or "") for s in samples_raw if s.get("visibility_mask_status")}
                if "AVAILABLE" in sample_vis_values:
                    derived_vis_status = "AVAILABLE"
                elif "ALL_ZERO_UNAVAILABLE" in sample_vis_values:
                    derived_vis_status = "ALL_ZERO_UNAVAILABLE"
                elif "INVALID_UNAVAILABLE" in sample_vis_values:
                    derived_vis_status = "INVALID_UNAVAILABLE"
                else:
                    derived_vis_status = (
                        (idx_trk.get("embedding_provenance") or {}).get("visibility_mask_status")
                        or "UNAVAILABLE"
                    )

                crops_api: List[Dict[str, Any]] = []
                if ev_trk and not evidence_stale:
                    for s in samples_raw:
                        rel = s.get("crop_relative_path")
                        sharp = _finite_float(s.get("sharpness_measure"))
                        qual = _finite_float(s.get("crop_quality_score"))
                        if qual is None and sharp is not None:
                            qual = round(min(1.0, sharp / 200.0), 4)
                        crops_api.append(
                            {
                                "sample_id": s.get("sample_id"),
                                "frame_id": s.get("frame_id"),
                                "src_det_idx": s.get("src_det_idx"),
                                "timestamp_seconds": s.get("timestamp_seconds"),
                                "timestamp_source": s.get("timestamp_source"),
                                "bbox_xyxy": list(s.get("bbox") or s.get("bbox_xyxy") or []),
                                "crop_sha256": s.get("crop_sha256"),
                                "crop_width": s.get("crop_width"),
                                "crop_height": s.get("crop_height"),
                                "detector_confidence": s.get("detector_confidence"),
                                "sharpness_measure": sharp,
                                "crop_quality_score": qual,
                                "embedding_available": bool(s.get("embedding_valid", True)),
                                "visibility_mask_status": s.get("visibility_mask_status"),
                                "sample_eligible": bool(s.get("sample_eligible", True)),
                                "exclusion_reasons": list(s.get("exclusion_reasons") or []),
                                "url": (
                                    f"/api/matches/{self.match_id}/jobs/{job_id}/identity/crop/{rel}"
                                    if rel
                                    else None
                                ),
                            }
                        )
                elif idx_trk and not evidence_stale:
                    for c in idx_trk.get("crops", []):
                        rel = c.get("relative_path")
                        crops_api.append(
                            {
                                "sample_id": c.get("sample_id") or f"{trk_id}_f{c.get('frame_id')}",
                                "frame_id": c.get("frame_id"),
                                "src_det_idx": c.get("src_det_idx"),
                                "timestamp_seconds": c.get("timestamp_seconds"),
                                "timestamp_source": c.get("timestamp_source"),
                                "bbox_xyxy": c.get("bbox_xyxy"),
                                "crop_sha256": c.get("crop_sha256"),
                                "crop_width": c.get("width"),
                                "crop_height": c.get("height"),
                                "crop_quality_score": c.get("quality_score"),
                                "embedding_available": bool(emb_valid_count > 0),
                                "visibility_mask_status": derived_vis_status,
                                "sample_eligible": True,
                                "exclusion_reasons": [],
                                "url": (
                                    f"/api/matches/{self.match_id}/jobs/{job_id}/identity/crop/{rel}"
                                    if rel
                                    else None
                                ),
                            }
                        )

                vis_status = derived_vis_status
                if ev_trk:
                    ev_status = ev_trk.evidence_status
                elif crops_api:
                    ev_status = "READY"
                else:
                    ev_status = "EVIDENCE_NOT_GENERATED"

                mean_qual = None
                q_vals = [_finite_float(c.get("crop_quality_score")) for c in crops_api]
                q_clean = [q for q in q_vals if q is not None]
                if q_clean:
                    mean_qual = round(sum(q_clean) / len(q_clean), 4)

                tracklets.append(
                    {
                        "tracklet_id": trk_id,
                        "source_track_id": tid_int,
                        "match_id": self.match_id,
                        "job_id": job_id,
                        "first_frame": f0,
                        "last_frame": f1,
                        "first_seen_timestamp": round(t0, 6),
                        "last_seen_timestamp": round(t1, 6),
                        "timestamp_source": ts_source,
                        "duration_seconds": round(max(0.0, t1 - t0), 4),
                        "observation_count": obs_count,
                        "genuine_count": gen_count,
                        "synthetic_count": syn_count,
                        "valid_embedding_count": emb_valid_count,
                        "evidence_status": ev_status,
                        "visibility_mask_status": vis_status,
                        "eligible_sample_count": sum(1 for c in crops_api if c.get("sample_eligible")),
                        "evidence_sample_count": len(crops_api),
                        "mean_crop_quality": mean_qual,
                        "crops": crops_api,
                    }
                )

        tracklets.sort(key=lambda t: (t["first_frame"], t["source_track_id"], t["tracklet_id"]))

        evidence_revision = ev_sha or idx_sha or f"stage9:{sources.stage_9_sha256[:16]}"
        reid_backend = str(manifest.get("reid_backend") or eff_cfg.get("reid_backend") or "unknown")
        tracker_ref = f"{job_id}:{sources.stage_9_sha256[:16]}"

        return {
            "job": job,
            "sources": sources,
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": round(duration_seconds, 4),
            "evidence_available": bool(evidence_manifest is not None or idx_data is not None),
            "evidence_stale": bool(evidence_stale),
            "evidence_revision": evidence_revision,
            "tracker_run_reference": tracker_ref,
            "model_provenance": {
                "reid_backend": reid_backend,
                "swin6_checkpoint_sha256": sources.swin6_checkpoint_sha256,
                "stage_2b_sha256": sources.stage_2b_sha256,
                "stage_9_sha256": sources.stage_9_sha256,
                "feature_provenance_status": sources.feature_provenance_status,
            },
            "embedding_space_reference": {
                "backend": reid_backend,
                "checkpoint_sha256": sources.swin6_checkpoint_sha256,
            },
            "tracklets": tracklets,
        }

    @staticmethod
    def _compute_completeness(
        *,
        tracklets: Sequence[Dict[str, Any]],
        identities: Sequence[Dict[str, Any]],
        annotations: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        total = len(tracklets)
        src_ids = {t["tracklet_id"] for t in tracklets}
        counts = Counter()
        adj_counts = Counter()
        for tid in src_ids:
            ann = annotations.get(tid)
            if not ann:
                counts["UNANNOTATED"] += 1
                continue
            counts["ANNOTATED"] += 1
            counts[ann["label_status"]] += 1
            adj_counts[ann.get("adjudication_status", GroundTruthAdjudicationStatus.SINGLE_ANNOTATOR.value)] += 1

        annotated = counts["ANNOTATED"]
        pct = round((annotated / total) * 100.0, 2) if total > 0 else 0.0
        return {
            "total_source_tracklets": total,
            "annotated_count": annotated,
            "unannotated_count": counts["UNANNOTATED"],
            "identified_count": counts[GroundTruthLabelStatus.IDENTIFIED.value],
            "unknown_count": counts[GroundTruthLabelStatus.UNKNOWN.value],
            "ambiguous_count": counts[GroundTruthLabelStatus.AMBIGUOUS.value],
            "insufficient_visual_evidence_count": counts[GroundTruthLabelStatus.INSUFFICIENT_VISUAL_EVIDENCE.value],
            "contaminated_tracklet_count": counts[GroundTruthLabelStatus.CONTAMINATED_TRACKLET.value],
            "not_evaluable_count": counts[GroundTruthLabelStatus.NOT_EVALUABLE.value],
            "distinct_gt_identities": len(identities),
            "disagreement_count": adj_counts[GroundTruthAdjudicationStatus.DISAGREEMENT.value],
            "adjudicated_count": adj_counts[GroundTruthAdjudicationStatus.ADJUDICATED.value],
            "agreed_count": adj_counts[GroundTruthAdjudicationStatus.AGREED.value],
            "evaluable_count": counts[GroundTruthLabelStatus.IDENTIFIED.value],
            "completeness_pct": pct,
        }

    def _validate_dataset_against_job(self, bundle: Dict[str, Any]) -> Dict[str, Any]:
        man = bundle["manifest"]
        job_info = self._inspect_job_sources_blind(man["job_id"])
        if man["source_video_sha256"] != job_info["sources"].source_video_sha256:
            raise StorageConflictError(
                f"Dataset '{man['dataset_id']}' video SHA-256 no longer matches job '{man['job_id']}'."
            )
        if man["model_provenance"].get("stage_9_sha256") != job_info["sources"].stage_9_sha256:
            raise StorageConflictError(
                f"Dataset '{man['dataset_id']}' Stage 9 tracking Parquet changed after dataset creation."
            )
        return job_info

    def create_dataset(
        self,
        job_id: str,
        *,
        annotator_id: str,
        dataset_split: GroundTruthDatasetSplit | str = GroundTruthDatasetSplit.PILOT,
        double_annotation_enabled: bool = False,
        notes: str = "",
    ) -> Dict[str, Any]:
        clean_annotator = _validate_non_empty_id(annotator_id, "annotator_id")
        try:
            split_enum = (
                dataset_split
                if isinstance(dataset_split, GroundTruthDatasetSplit)
                else GroundTruthDatasetSplit(str(dataset_split).strip())
            )
        except ValueError as exc:
            raise StorageValidationError(f"Unsupported dataset_split '{dataset_split}'.") from exc

        with self.store._lock:
            job_info = self._inspect_job_sources_blind(job_id)
            now = _utc_now()
            dataset_id = f"gt_{uuid.uuid4().hex[:12]}"
            family_id = f"gtfam_{uuid.uuid4().hex[:10]}"
            completeness = self._compute_completeness(
                tracklets=job_info["tracklets"],
                identities=[],
                annotations={},
            )
            manifest = GroundTruthDatasetManifest(
                dataset_id=dataset_id,
                dataset_family_id=family_id,
                parent_dataset_id=None,
                match_id=self.match_id,
                job_id=job_id,
                source_video_sha256=job_info["sources"].source_video_sha256,
                created_at=now,
                updated_at=now,
                annotator_id=clean_annotator,
                dataset_status=GroundTruthDatasetStatus.DRAFT,
                dataset_revision=1,
                evidence_revision=job_info["evidence_revision"],
                evidence_available=job_info["evidence_available"],
                evidence_stale=job_info["evidence_stale"],
                tracker_run_reference=job_info["tracker_run_reference"],
                model_provenance=job_info["model_provenance"],
                embedding_space_reference=job_info["embedding_space_reference"],
                fps=job_info["fps"],
                frame_count=job_info["frame_count"],
                duration_seconds=job_info["duration_seconds"],
                dataset_split=split_enum,
                split_scope="SINGLE_MATCH_PILOT",
                double_annotation_enabled=bool(double_annotation_enabled),
                annotation_completeness=completeness,
                frozen_at=None,
                notes=(notes or "").strip(),
            )
            evt = GroundTruthAnnotationEvent(
                event_id=f"gtevt_{uuid.uuid4().hex[:12]}",
                dataset_id=dataset_id,
                dataset_revision=1,
                match_id=self.match_id,
                job_id=job_id,
                event_type="DATASET_CREATED",
                annotator_id=clean_annotator,
                timestamp=now,
                change_reason=f"Created blind DRAFT dataset ({split_enum.value}).",
            )
            self._write_dataset_files(
                self._dataset_dir(dataset_id),
                manifest=manifest,
                identities=[],
                annotations={},
                events=[evt.model_dump(mode="json")],
            )
            atomic_write(
                self._latest_ptr_path(job_id),
                _json_dumps(
                    {
                        "schema_version": GT_SCHEMA_VERSION,
                        "match_id": self.match_id,
                        "job_id": job_id,
                        "dataset_id": dataset_id,
                        "updated_at": now,
                    }
                ).encode("utf-8"),
            )
            return {
                **manifest.model_dump(mode="json"),
                "identities": [],
                "blind_mode": True,
                "predictions_withheld": True,
            }

    def list_datasets(self, *, job_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if job_id is not None:
            self.store.validate_identifier(job_id, "job_id")
        ds_root = self.root / "datasets"
        if not ds_root.is_dir():
            return []
        out: List[Dict[str, Any]] = []
        for entry in sorted(ds_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            try:
                bundle, health = self._verify_and_load_dataset_bundle(entry)
                man = bundle["manifest"]
                if job_id and man.get("job_id") != job_id:
                    continue
                out.append(
                    {
                        **man,
                        "integrity_status": health,
                        "blind_mode": True,
                        "predictions_withheld": True,
                    }
                )
            except StorageConflictError as exc:
                man_path = entry / "manifest.json"
                partial = {}
                if man_path.is_file():
                    try:
                        partial = json.loads(man_path.read_text(encoding="utf-8"))
                    except Exception:
                        partial = {}
                if job_id and partial.get("job_id") != job_id:
                    continue
                out.append(
                    {
                        **partial,
                        "dataset_id": partial.get("dataset_id") or entry.name,
                        "match_id": self.match_id,
                        "integrity_status": "CORRUPT",
                        "integrity_error": str(exc),
                        "blind_mode": True,
                        "predictions_withheld": True,
                    }
                )
        out.sort(key=lambda d: (d.get("updated_at") or "", d.get("dataset_id") or ""), reverse=True)
        return out

    def get_dataset(self, dataset_id: str) -> Dict[str, Any]:
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, health = self._verify_and_load_dataset_bundle(ds_dir)
            man = bundle["manifest"]
            return {
                **man,
                "identities": bundle["identities"],
                "annotations": list(bundle["annotations"].values()),
                "integrity_status": health,
                "checksums": bundle["checksums"],
                "blind_mode": True,
                "predictions_withheld": True,
            }

    def get_annotation_events(self, dataset_id: str) -> List[Dict[str, Any]]:
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, _ = self._verify_and_load_dataset_bundle(ds_dir)
            return list(bundle["events"])

    def get_completeness_summary(self, dataset_id: str) -> Dict[str, Any]:
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, health = self._verify_and_load_dataset_bundle(ds_dir)
            man = bundle["manifest"]
            return {
                "dataset_id": dataset_id,
                "dataset_revision": man["dataset_revision"],
                "dataset_status": man["dataset_status"],
                "dataset_split": man["dataset_split"],
                "split_scope": man["split_scope"],
                "match_id": man["match_id"],
                "job_id": man["job_id"],
                "integrity_status": health,
                "completeness": man["annotation_completeness"],
                "frozen_at": man.get("frozen_at"),
                "evidence_available": man.get("evidence_available", False),
                "evidence_stale": man.get("evidence_stale", False),
            }

    def _allocate_next_identity_key(self, identities: Sequence[Dict[str, Any]]) -> str:
        used = {item["gt_identity_key"] for item in identities}
        idx = 1
        while True:
            key = f"GT_PLAYER_{idx:03d}"
            if key not in used:
                return key
            idx += 1

    def create_identity(
        self,
        dataset_id: str,
        *,
        annotator_id: str,
        gt_identity_key: Optional[str] = None,
        roster_player_id: Optional[str] = None,
        display_label: Optional[str] = None,
        jersey_number: Optional[str] = None,
        team_id: Optional[str] = None,
        supporting_reference_info: Optional[str] = None,
        annotation_notes: str = "",
    ) -> Dict[str, Any]:
        clean_annotator = _validate_non_empty_id(annotator_id, "annotator_id")
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, _ = self._verify_and_load_dataset_bundle(ds_dir)
            man_dict = bundle["manifest"]
            if man_dict["dataset_status"] != GroundTruthDatasetStatus.DRAFT.value:
                raise StorageConflictError(
                    f"Ground-truth dataset '{dataset_id}' rev {man_dict['dataset_revision']} is FROZEN and immutable; "
                    "create a new revision before adding identities."
                )

            identities: List[Dict[str, Any]] = list(bundle["identities"])
            if gt_identity_key:
                key = gt_identity_key.strip().upper()
                if not GT_IDENTITY_RE.match(key):
                    raise StorageValidationError(
                        "gt_identity_key must match GT_PLAYER_<suffix> (e.g. GT_PLAYER_001)."
                    )
                if any(i["gt_identity_key"] == key for i in identities):
                    raise StorageConflictError(f"Ground-truth identity '{key}' already exists in dataset '{dataset_id}'.")
            else:
                key = self._allocate_next_identity_key(identities)

            roster = RosterManager(self.store).read_roster(self.match_id)
            teams_by_id = {t.team_id: t for t in roster.teams}
            players_by_id = {p.player_id: p for p in roster.players}

            clean_roster_pid = (roster_player_id or "").strip() or None
            resolved_team_id = (team_id or "").strip() or None
            resolved_team_name = None
            resolved_label = (display_label or "").strip() or None
            resolved_jersey = (jersey_number or "").strip() or None
            verification_status = "OPERATOR_CREATED"

            if clean_roster_pid:
                plr = players_by_id.get(clean_roster_pid)
                if not plr:
                    raise StorageNotFoundError(
                        f"Roster player '{clean_roster_pid}' not found in match '{self.match_id}' roster."
                    )
                resolved_team_id = resolved_team_id or plr.team_id
                resolved_jersey = resolved_jersey or plr.jersey_number
                resolved_label = resolved_label or plr.player_name
                verification_status = "ROSTER_LINKED_INDEPENDENT"

            if resolved_team_id:
                tm = teams_by_id.get(resolved_team_id)
                if tm:
                    resolved_team_name = tm.team_name

            now = _utc_now()
            ident = GroundTruthIdentity(
                gt_identity_key=key,
                roster_player_id=clean_roster_pid,
                roster_display_label=resolved_label or key,
                jersey_number=resolved_jersey,
                team_id=resolved_team_id,
                team_name=resolved_team_name,
                identity_verification_status=verification_status,
                supporting_reference_info=(supporting_reference_info or "").strip() or None,
                annotation_notes=(annotation_notes or "").strip(),
                created_by=clean_annotator,
                created_at=now,
                updated_at=now,
            ).model_dump(mode="json")
            identities.append(ident)

            job_info = self._validate_dataset_against_job(bundle)
            annotations = dict(bundle["annotations"])
            completeness = self._compute_completeness(
                tracklets=job_info["tracklets"],
                identities=identities,
                annotations=annotations,
            )
            man_dict = {
                **man_dict,
                "updated_at": now,
                "annotation_completeness": completeness,
            }
            manifest = GroundTruthDatasetManifest.model_validate(man_dict)
            evt = GroundTruthAnnotationEvent(
                event_id=f"gtevt_{uuid.uuid4().hex[:12]}",
                dataset_id=dataset_id,
                dataset_revision=manifest.dataset_revision,
                match_id=self.match_id,
                job_id=manifest.job_id,
                event_type="IDENTITY_CREATED",
                gt_identity_key=key,
                new_label=ident,
                annotator_id=clean_annotator,
                timestamp=now,
                change_reason=f"Created ground-truth identity {key}.",
            ).model_dump(mode="json")
            events = list(bundle["events"]) + [evt]
            self._write_dataset_files(
                ds_dir,
                manifest=manifest,
                identities=identities,
                annotations=annotations,
                events=events,
            )
            return ident

    def get_annotation_queue(
        self,
        dataset_id: str,
        *,
        annotation_status: Optional[str] = None,
        gt_identity_key: Optional[str] = None,
        adjudication_status: Optional[str] = None,
        tracklet_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        if limit < 1 or limit > 500:
            raise StorageValidationError("limit must be between 1 and 500.")
        if offset < 0:
            raise StorageValidationError("offset must be >= 0.")

        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, health = self._verify_and_load_dataset_bundle(ds_dir)
            man = bundle["manifest"]
            job_info = self._inspect_job_sources_blind(man["job_id"])
            annotations = bundle["annotations"]
            identities_by_key = {i["gt_identity_key"]: i for i in bundle["identities"]}

            # Strictly deterministic source-tracklet queue — zero Prompt 05/06 predictions!
            filtered: List[Dict[str, Any]] = []
            for trk in job_info["tracklets"]:
                tid = trk["tracklet_id"]
                ann = annotations.get(tid)
                cur_status = ann["label_status"] if ann else "UNANNOTATED"
                cur_adj = ann.get("adjudication_status") if ann else None
                cur_gt_key = ann.get("gt_identity_key") if ann else None

                if annotation_status and cur_status != annotation_status:
                    continue
                if gt_identity_key and cur_gt_key != gt_identity_key:
                    continue
                if adjudication_status and cur_adj != adjudication_status:
                    continue
                if tracklet_id and tracklet_id.lower() not in tid.lower():
                    continue

                gt_obj = identities_by_key.get(cur_gt_key) if cur_gt_key else None
                filtered.append(
                    {
                        "tracklet_id": tid,
                        "source_track_id": trk["source_track_id"],
                        "match_id": self.match_id,
                        "job_id": man["job_id"],
                        "first_frame": trk["first_frame"],
                        "last_frame": trk["last_frame"],
                        "first_seen_timestamp": trk["first_seen_timestamp"],
                        "last_seen_timestamp": trk["last_seen_timestamp"],
                        "timestamp_source": trk["timestamp_source"],
                        "duration_seconds": trk["duration_seconds"],
                        "observation_count": trk["observation_count"],
                        "genuine_count": trk["genuine_count"],
                        "synthetic_count": trk["synthetic_count"],
                        "evidence_status": trk["evidence_status"],
                        "visibility_mask_status": trk["visibility_mask_status"],
                        "evidence_sample_count": trk["evidence_sample_count"],
                        "eligible_sample_count": trk["eligible_sample_count"],
                        "mean_crop_quality": trk["mean_crop_quality"],
                        "preview_crop_url": trk["crops"][0]["url"] if trk["crops"] else None,
                        "annotation_status": cur_status,
                        "gt_identity_key": cur_gt_key,
                        "gt_identity_label": gt_obj.get("roster_display_label") if gt_obj else None,
                        "roster_player_id": ann.get("roster_player_id") if ann else None,
                        "annotation_confidence": ann.get("annotation_confidence") if ann else None,
                        "adjudication_status": cur_adj,
                        "condition_tags": ann.get("condition_tags", []) if ann else [],
                        "annotation_revision": ann.get("annotation_revision", 0) if ann else 0,
                        "annotated_at": ann.get("annotated_at") if ann else None,
                        "annotator_id": ann.get("annotator_id") if ann else None,
                        "annotation_note": ann.get("annotation_note", "") if ann else "",
                    }
                )

            return {
                "dataset_id": dataset_id,
                "dataset_revision": man["dataset_revision"],
                "dataset_status": man["dataset_status"],
                "dataset_split": man["dataset_split"],
                "match_id": self.match_id,
                "job_id": man["job_id"],
                "integrity_status": health,
                "blind_mode": True,
                "predictions_withheld": True,
                "evidence_available": job_info["evidence_available"],
                "evidence_stale": job_info["evidence_stale"],
                "total": len(filtered),
                "limit": limit,
                "offset": offset,
                "tracklets": filtered[offset : offset + limit],
                "completeness": man["annotation_completeness"],
            }

    def get_tracklet_detail_blind(self, dataset_id: str, tracklet_id: str) -> Dict[str, Any]:
        self.store.validate_identifier(tracklet_id, "tracklet_id")
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, health = self._verify_and_load_dataset_bundle(ds_dir)
            man = bundle["manifest"]
            job_info = self._inspect_job_sources_blind(man["job_id"])
            trk = next((t for t in job_info["tracklets"] if t["tracklet_id"] == tracklet_id), None)
            if not trk:
                raise StorageNotFoundError(
                    f"Tracklet '{tracklet_id}' not found in job '{man['job_id']}'."
                )

            ann = bundle["annotations"].get(tracklet_id)
            identities = bundle["identities"]
            events = [e for e in bundle["events"] if e.get("tracklet_id") == tracklet_id]

            # Include static player references for visual lookup, explicitly labeled static non-model assets
            refs_raw = self.store.list_reference_images(self.match_id)
            static_refs = [
                {
                    "asset_id": r.get("asset_id") or r.get("image_id"),
                    "category": r.get("category"),
                    "team_side": r.get("team_side") or r.get("team"),
                    "player_id": r.get("player_id"),
                    "filename": r.get("original_filename") or r.get("file_name") or r.get("filename"),
                    "url": f"/api/reference-images/{r.get('asset_id') or r.get('image_id')}/file",
                    "source_label": "STATIC_REFERENCE_UNVERIFIED_BY_MODEL",
                }
                for r in refs_raw
                if (r.get("asset_id") or r.get("image_id"))
            ]

            return {
                "dataset_id": dataset_id,
                "dataset_revision": man["dataset_revision"],
                "dataset_status": man["dataset_status"],
                "match_id": self.match_id,
                "job_id": man["job_id"],
                "integrity_status": health,
                "blind_mode": True,
                "predictions_withheld": True,
                "tracklet": trk,
                "annotation": ann,
                "annotation_history": events,
                "identities": identities,
                "static_reference_assets": static_refs,
            }

    def annotate_tracklet(
        self,
        dataset_id: str,
        tracklet_id: str,
        *,
        annotator_id: str,
        label_status: GroundTruthLabelStatus | str,
        gt_identity_key: Optional[str] = None,
        roster_player_id: Optional[str] = None,
        annotation_confidence: GroundTruthAnnotationConfidence | str = GroundTruthAnnotationConfidence.MEDIUM,
        annotation_note: str = "",
        condition_tags: Optional[Sequence[str]] = None,
        evidence_refs: Optional[List[Dict[str, Any]]] = None,
        change_reason: str = "",
        adjudicate: bool = False,
    ) -> Dict[str, Any]:
        self.store.validate_identifier(tracklet_id, "tracklet_id")
        clean_annotator = _validate_non_empty_id(annotator_id, "annotator_id")
        try:
            status_enum = (
                label_status
                if isinstance(label_status, GroundTruthLabelStatus)
                else GroundTruthLabelStatus(str(label_status).strip())
            )
        except ValueError as exc:
            raise StorageValidationError(f"Unsupported label_status '{label_status}'.") from exc
        try:
            conf_enum = (
                annotation_confidence
                if isinstance(annotation_confidence, GroundTruthAnnotationConfidence)
                else GroundTruthAnnotationConfidence(str(annotation_confidence).strip())
            )
        except ValueError as exc:
            raise StorageValidationError(f"Unsupported annotation_confidence '{annotation_confidence}'.") from exc
        norm_tags = _normalize_condition_tags(condition_tags)

        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, _ = self._verify_and_load_dataset_bundle(ds_dir)
            man_dict = bundle["manifest"]
            if man_dict["dataset_status"] != GroundTruthDatasetStatus.DRAFT.value:
                raise StorageConflictError(
                    f"Ground-truth dataset '{dataset_id}' rev {man_dict['dataset_revision']} is FROZEN and immutable; "
                    "create a new dataset revision to modify labels."
                )

            job_info = self._validate_dataset_against_job(bundle)
            trk = next((t for t in job_info["tracklets"] if t["tracklet_id"] == tracklet_id), None)
            if not trk:
                raise StorageNotFoundError(
                    f"Tracklet '{tracklet_id}' does not exist in job '{man_dict['job_id']}'."
                )

            identities = list(bundle["identities"])
            identities_by_key = {i["gt_identity_key"]: i for i in identities}

            clean_gt_key = (gt_identity_key or "").strip().upper() or None
            if status_enum == GroundTruthLabelStatus.IDENTIFIED:
                if not clean_gt_key:
                    raise StorageValidationError(
                        "IDENTIFIED annotation requires a valid gt_identity_key (e.g. GT_PLAYER_001)."
                    )
                if clean_gt_key not in identities_by_key:
                    raise StorageNotFoundError(
                        f"Ground-truth identity '{clean_gt_key}' does not exist in dataset '{dataset_id}'."
                    )
            else:
                if clean_gt_key is not None:
                    raise StorageValidationError(
                        f"Unresolved status '{status_enum.value}' cannot assign a gt_identity_key."
                    )

            clean_roster_pid = (roster_player_id or "").strip() or None
            if clean_roster_pid is None and clean_gt_key:
                clean_roster_pid = identities_by_key[clean_gt_key].get("roster_player_id")
            if clean_roster_pid:
                roster = RosterManager(self.store).read_roster(self.match_id)
                if not any(p.player_id == clean_roster_pid for p in roster.players):
                    raise StorageNotFoundError(
                        f"Roster player '{clean_roster_pid}' does not exist in match '{self.match_id}' roster."
                    )

            # Collect evidence refs from request or verified tracklet samples
            if evidence_refs is not None:
                valid_sample_ids = {c.get("sample_id") for c in trk.get("crops", []) if c.get("sample_id")}
                cleaned_refs = []
                for ref in evidence_refs:
                    sid = ref.get("sample_id")
                    if valid_sample_ids and sid and sid not in valid_sample_ids:
                        raise StorageValidationError(
                            f"Evidence sample '{sid}' does not belong to tracklet '{tracklet_id}'."
                        )
                    cleaned_refs.append(dict(ref))
            else:
                cleaned_refs = [
                    {
                        "sample_id": c.get("sample_id"),
                        "frame_id": c.get("frame_id"),
                        "src_det_idx": c.get("src_det_idx"),
                        "timestamp_seconds": c.get("timestamp_seconds"),
                        "crop_sha256": c.get("crop_sha256"),
                    }
                    for c in trk.get("crops", [])
                    if c.get("sample_eligible")
                ]

            if cleaned_refs:
                frame_ids = sorted(
                    {int(r["frame_id"]) for r in cleaned_refs if r.get("frame_id") is not None}
                )
                ts_vals = sorted(
                    {
                        round(float(r["timestamp_seconds"]), 6)
                        for r in cleaned_refs
                        if _finite_float(r.get("timestamp_seconds")) is not None
                    }
                )
            else:
                frame_ids = [int(trk["first_frame"]), int(trk["last_frame"])]
                ts_vals = [float(trk["first_seen_timestamp"]), float(trk["last_seen_timestamp"])]

            annotations: Dict[str, Dict[str, Any]] = dict(bundle["annotations"])
            prev_ann = annotations.get(tracklet_id)
            now = _utc_now()
            event_id = f"gtevt_{uuid.uuid4().hex[:12]}"

            submissions = dict((prev_ann or {}).get("annotator_submissions") or {})
            submissions[clean_annotator] = {
                "annotator_id": clean_annotator,
                "label_status": status_enum.value,
                "gt_identity_key": clean_gt_key,
                "roster_player_id": clean_roster_pid,
                "annotation_confidence": conf_enum.value,
                "annotation_note": (annotation_note or "").strip(),
                "condition_tags": [t.value for t in norm_tags],
                "annotated_at": now,
                "event_id": event_id,
                "adjudication_submission": bool(adjudicate),
            }

            if adjudicate:
                adj_status = GroundTruthAdjudicationStatus.ADJUDICATED
            elif len(submissions) >= 2:
                distinct_labels = {
                    (sub["label_status"], sub.get("gt_identity_key"))
                    for sub in submissions.values()
                }
                adj_status = (
                    GroundTruthAdjudicationStatus.AGREED
                    if len(distinct_labels) == 1
                    else GroundTruthAdjudicationStatus.DISAGREEMENT
                )
            else:
                adj_status = GroundTruthAdjudicationStatus.SINGLE_ANNOTATOR

            ann_revision = int((prev_ann or {}).get("annotation_revision", 0)) + 1
            supersedes_evt = (prev_ann or {}).get("last_event_id")

            # On disagreement without adjudication, clear active gt_identity_key until adjudicated
            active_status = status_enum
            active_gt_key = clean_gt_key
            if adj_status == GroundTruthAdjudicationStatus.DISAGREEMENT:
                active_status = GroundTruthLabelStatus.AMBIGUOUS
                active_gt_key = None

            new_ann = GroundTruthTrackletAnnotation(
                tracklet_id=tracklet_id,
                source_track_id=trk["source_track_id"],
                match_id=self.match_id,
                job_id=man_dict["job_id"],
                gt_identity_key=active_gt_key,
                roster_player_id=clean_roster_pid if active_status == GroundTruthLabelStatus.IDENTIFIED else None,
                label_status=active_status,
                annotation_confidence=conf_enum,
                annotator_id=clean_annotator,
                annotated_at=now,
                annotation_policy_version=GT_POLICY_VERSION,
                evidence_refs=cleaned_refs,
                supporting_frame_ids=frame_ids,
                decoder_timestamps_s=ts_vals,
                annotation_note=(annotation_note or "").strip(),
                condition_tags=norm_tags,
                annotation_revision=ann_revision,
                last_event_id=event_id,
                supersedes_event_id=supersedes_evt,
                adjudication_status=adj_status,
                annotator_submissions=submissions,
            ).model_dump(mode="json")

            annotations[tracklet_id] = new_ann
            completeness = self._compute_completeness(
                tracklets=job_info["tracklets"],
                identities=identities,
                annotations=annotations,
            )
            man_dict = {
                **man_dict,
                "updated_at": now,
                "annotation_completeness": completeness,
            }
            manifest = GroundTruthDatasetManifest.model_validate(man_dict)

            evt_type = (
                "TRACKLET_ADJUDICATED"
                if adjudicate
                else ("TRACKLET_UPDATED" if prev_ann else "TRACKLET_ANNOTATED")
            )
            evt = GroundTruthAnnotationEvent(
                event_id=event_id,
                dataset_id=dataset_id,
                dataset_revision=manifest.dataset_revision,
                match_id=self.match_id,
                job_id=man_dict["job_id"],
                event_type=evt_type,
                tracklet_id=tracklet_id,
                gt_identity_key=active_gt_key,
                previous_label=prev_ann,
                new_label=new_ann,
                annotator_id=clean_annotator,
                timestamp=now,
                change_reason=(change_reason or annotation_note or f"{evt_type}: {active_status.value}").strip(),
                evidence_refs=cleaned_refs,
                superseded_annotation_revision=prev_ann.get("annotation_revision") if prev_ann else None,
            ).model_dump(mode="json")
            events = list(bundle["events"]) + [evt]

            self._write_dataset_files(
                ds_dir,
                manifest=manifest,
                identities=identities,
                annotations=annotations,
                events=events,
            )
            return {
                "annotation": new_ann,
                "event": evt,
                "completeness": completeness,
            }

    def freeze_dataset(
        self,
        dataset_id: str,
        *,
        annotator_id: str,
        freeze_note: str = "",
    ) -> Dict[str, Any]:
        clean_annotator = _validate_non_empty_id(annotator_id, "annotator_id")
        with self.store._lock:
            ds_dir = self._dataset_dir(dataset_id)
            bundle, _ = self._verify_and_load_dataset_bundle(ds_dir)
            man_dict = bundle["manifest"]
            if man_dict["dataset_status"] == GroundTruthDatasetStatus.FROZEN.value:
                raise StorageConflictError(f"Ground-truth dataset '{dataset_id}' is already FROZEN.")

            job_info = self._validate_dataset_against_job(bundle)
            identities = list(bundle["identities"])
            identities_by_key = {i["gt_identity_key"] for i in identities}
            annotations = dict(bundle["annotations"])

            if not annotations:
                raise StorageValidationError(
                    "Cannot freeze an empty ground-truth dataset with zero annotated tracklets."
                )

            disagreements: List[str] = []
            for tid, ann in annotations.items():
                if ann.get("adjudication_status") == GroundTruthAdjudicationStatus.DISAGREEMENT.value:
                    disagreements.append(tid)
                    continue
                if ann["label_status"] == GroundTruthLabelStatus.IDENTIFIED.value:
                    if not ann.get("gt_identity_key") or ann["gt_identity_key"] not in identities_by_key:
                        raise StorageValidationError(
                            f"Annotation for '{tid}' is IDENTIFIED without a valid gt_identity_key."
                        )
                elif ann.get("gt_identity_key") is not None:
                    raise StorageValidationError(
                        f"Unresolved annotation '{tid}' ({ann['label_status']}) unexpectedly carries a gt_identity_key."
                    )

            if disagreements:
                raise StorageConflictError(
                    f"Cannot freeze dataset '{dataset_id}': {len(disagreements)} tracklet(s) have unresolved "
                    f"annotator disagreements ({', '.join(disagreements[:5])})."
                )

            completeness = self._compute_completeness(
                tracklets=job_info["tracklets"],
                identities=identities,
                annotations=annotations,
            )
            now = _utc_now()
            man_dict = {
                **man_dict,
                "dataset_status": GroundTruthDatasetStatus.FROZEN.value,
                "frozen_at": now,
                "updated_at": now,
                "annotation_completeness": completeness,
            }
            manifest = GroundTruthDatasetManifest.model_validate(man_dict)
            evt = GroundTruthAnnotationEvent(
                event_id=f"gtevt_{uuid.uuid4().hex[:12]}",
                dataset_id=dataset_id,
                dataset_revision=manifest.dataset_revision,
                match_id=self.match_id,
                job_id=manifest.job_id,
                event_type="DATASET_FROZEN",
                annotator_id=clean_annotator,
                timestamp=now,
                change_reason=(freeze_note or "Froze immutable ground-truth revision for Re-ID evaluation.").strip(),
            ).model_dump(mode="json")
            events = list(bundle["events"]) + [evt]
            self._write_dataset_files(
                ds_dir,
                manifest=manifest,
                identities=identities,
                annotations=annotations,
                events=events,
            )
            return {
                **manifest.model_dump(mode="json"),
                "identities": identities,
                "blind_mode": True,
                "predictions_withheld": True,
            }

    def create_new_revision(
        self,
        source_dataset_id: str,
        *,
        annotator_id: str,
        reason: str = "",
    ) -> Dict[str, Any]:
        clean_annotator = _validate_non_empty_id(annotator_id, "annotator_id")
        with self.store._lock:
            src_dir = self._dataset_dir(source_dataset_id)
            bundle, _ = self._verify_and_load_dataset_bundle(src_dir)
            src_man = bundle["manifest"]
            job_info = self._validate_dataset_against_job(bundle)

            existing = self.list_datasets(job_id=src_man["job_id"])
            family_revs = [
                int(d.get("dataset_revision", 1))
                for d in existing
                if d.get("dataset_family_id") == src_man.get("dataset_family_id")
            ]
            next_rev = max(family_revs or [int(src_man.get("dataset_revision", 1))]) + 1
            new_dataset_id = f"gt_{uuid.uuid4().hex[:12]}"
            now = _utc_now()

            identities = list(bundle["identities"])
            annotations = dict(bundle["annotations"])
            completeness = self._compute_completeness(
                tracklets=job_info["tracklets"],
                identities=identities,
                annotations=annotations,
            )
            manifest = GroundTruthDatasetManifest(
                dataset_id=new_dataset_id,
                dataset_family_id=src_man["dataset_family_id"],
                parent_dataset_id=source_dataset_id,
                match_id=self.match_id,
                job_id=src_man["job_id"],
                source_video_sha256=src_man["source_video_sha256"],
                created_at=now,
                updated_at=now,
                annotator_id=clean_annotator,
                dataset_status=GroundTruthDatasetStatus.DRAFT,
                dataset_revision=next_rev,
                evidence_revision=job_info["evidence_revision"],
                evidence_available=job_info["evidence_available"],
                evidence_stale=job_info["evidence_stale"],
                tracker_run_reference=job_info["tracker_run_reference"],
                model_provenance=job_info["model_provenance"],
                embedding_space_reference=job_info["embedding_space_reference"],
                fps=job_info["fps"],
                frame_count=job_info["frame_count"],
                duration_seconds=job_info["duration_seconds"],
                dataset_split=GroundTruthDatasetSplit(src_man["dataset_split"]),
                split_scope=src_man.get("split_scope", "SINGLE_MATCH_PILOT"),
                double_annotation_enabled=bool(src_man.get("double_annotation_enabled", False)),
                annotation_completeness=completeness,
                frozen_at=None,
                notes=src_man.get("notes", ""),
            )
            evt = GroundTruthAnnotationEvent(
                event_id=f"gtevt_{uuid.uuid4().hex[:12]}",
                dataset_id=new_dataset_id,
                dataset_revision=next_rev,
                match_id=self.match_id,
                job_id=src_man["job_id"],
                event_type="REVISION_CREATED",
                annotator_id=clean_annotator,
                timestamp=now,
                change_reason=(reason or f"Cloned DRAFT revision {next_rev} from {source_dataset_id}.").strip(),
            ).model_dump(mode="json")
            events = list(bundle["events"]) + [evt]
            self._write_dataset_files(
                self._dataset_dir(new_dataset_id),
                manifest=manifest,
                identities=identities,
                annotations=annotations,
                events=events,
            )
            atomic_write(
                self._latest_ptr_path(src_man["job_id"]),
                _json_dumps(
                    {
                        "schema_version": GT_SCHEMA_VERSION,
                        "match_id": self.match_id,
                        "job_id": src_man["job_id"],
                        "dataset_id": new_dataset_id,
                        "updated_at": now,
                    }
                ).encode("utf-8"),
            )
            return {
                **manifest.model_dump(mode="json"),
                "identities": identities,
                "blind_mode": True,
                "predictions_withheld": True,
            }

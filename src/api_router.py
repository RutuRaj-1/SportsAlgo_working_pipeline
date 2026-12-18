# src/api_router.py
"""
SportsAlgo Modern Match Analysis API Router.
Bridges frontend requests for matches, reference images, operator knowledge,
processing job queues, tracklets analysis, and human identity review to the
centralized local-first filesystem storage service (LocalStorageService).

No SQLite or external database server is required for the local workflow.
Core product principle:
  AI proposes. Evidence supports. Humans verify. The system records.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import logging
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, Body, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, ValidationError

from src.pipeline import (
    PipelineBusyError,
    build_effective_job_config,
    detect_hardware_profile,
    enumerate_detector_checkpoints,
    enumerate_reid_checkpoints,
    get_pipeline_runner,
    resolve_verified_detector,
    resolve_verified_reid,
)

from src.storage import (
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    StorageSecurityError,
    StorageValidationError,
    get_local_store,
)
from src.storage.schemas import JobStatus

logger = logging.getLogger("sportsalgo.api")

router = APIRouter(prefix="/api", tags=["SportsAlgo Match Analysis"])
_identity_generation_lock = Lock()
_annotated_video_lock = Lock()

REPO_ROOT = Path(__file__).resolve().parents[1]

# Initialize local storage root at module import
try:
    get_local_store()
except Exception as exc:
    logger.error(f"Local storage initialization failed: {exc}")


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------
class MatchCreateRequest(BaseModel):
    name: str = Field(..., min_length=2)
    match_date: Optional[str] = None
    venue: Optional[str] = None
    team_a: str = Field(..., min_length=1)
    team_b: str = Field(..., min_length=1)
    competition_format: str = Field(
        ...,
        description="Casual, Friendly, Training, League, or Tournament",
    )
    player_identification_conditions: str = Field(
        ...,
        description="Standard Jerseys, Training Bibs, Mixed Equipment, No Standard Kit, or Unknown",
    )
    jersey_number_visibility: Optional[str] = Field(
        None,
        description="Visible, Partially Visible, or Not Visible",
    )
    roster_available: bool = False
    has_reference_images: bool = False


class OperatorKnowledgeUpdateRequest(BaseModel):
    operator_notes: Optional[str] = None
    roster: Optional[List[Dict[str, Any]]] = None


class ProcessMatchRequest(BaseModel):
    pipeline_id: str = "deep_eiou_swin6"
    parameters: Optional[Dict[str, Any]] = None
    acknowledge_warnings: bool = False


class InputAnalysisRequest(BaseModel):
    max_sampled_frames: int = Field(8, ge=1, le=24)
    max_preview_width: int = Field(480, ge=160, le=1280)
    sync: bool = False


class TeamCreateRequest(BaseModel):
    team_name: str = Field(..., min_length=1)
    side: Optional[str] = None
    kit_info: Optional[str] = None
    reference_asset_ids: List[str] = Field(default_factory=list)


class TeamUpdateRequest(BaseModel):
    team_name: Optional[str] = None
    side: Optional[str] = None
    kit_info: Optional[str] = None
    reference_asset_ids: Optional[List[str]] = None


class PlayerCreateRequest(BaseModel):
    team_id: str
    player_name: str = Field(..., min_length=1)
    jersey_number: Optional[str] = None
    position: Optional[str] = None
    reference_asset_ids: List[str] = Field(default_factory=list)
    notes: Optional[str] = None


class PlayerUpdateRequest(BaseModel):
    team_id: Optional[str] = None
    player_name: Optional[str] = None
    jersey_number: Optional[str] = None
    position: Optional[str] = None
    reference_asset_ids: Optional[List[str]] = None
    notes: Optional[str] = None
    status: Optional[str] = None


class PlayerReferenceAssocRequest(BaseModel):
    asset_id: str


class IdentityGenerateRequest(BaseModel):
    job_id: Optional[str] = None
    extract_crops: bool = True
    max_crops_per_track: int = Field(5, ge=1, le=5)
    min_appearance_similarity: float = Field(-1.0, ge=-1.0, le=1.0)
    # Task 3.1: default is an asynchronous, persistent background job (HTTP 202). ``sync`` keeps the legacy
    # in-request execution for tests and internal callers (same convention as input-analysis ``sync``).
    sync: bool = False


class ReconciliationRunRequest(BaseModel):
    reconciliation_mode: str = Field("CAUSAL", description="CAUSAL or RETROSPECTIVE (shadow mode only)")
    as_of_timestamp: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    max_short_window_seconds: Optional[float] = Field(None, gt=0.0, le=600.0, allow_inf_nan=False)
    top_k: int = Field(5, ge=1, le=25)
    tracklet_id: Optional[str] = None
    force_rebuild: bool = False
    # Phase 3C: default is a persistent background job (HTTP 202). ``ensure_prerequisites`` opts in to the
    # combined workflow (evidence generation dependency + memory refresh). ``sync`` keeps the legacy in-request
    # execution for tests and internal callers.
    ensure_prerequisites: bool = False
    sync: bool = False


class HumanReviewRequest(BaseModel):
    track_id: int
    action: str = Field(..., description="confirm, reject, manual_assign, mark_unknown, unresolved, defer, reassign")
    job_id: Optional[str] = None
    candidate_id: Optional[str] = None
    assigned_player_id: Optional[str] = None
    assigned_player_name: Optional[str] = None
    confidence: float = 1.0
    notes: Optional[str] = None
    reviewer: str = "Analyst"
    acknowledge_overlap: bool = False
    idempotency_key: Optional[str] = Field(None, min_length=1, max_length=128)


class GroundTruthDatasetCreateRequest(BaseModel):
    annotator_id: str = Field(..., min_length=1, max_length=120)
    dataset_split: str = Field("PILOT", description="PILOT, DEVELOPMENT, or HOLDOUT")
    double_annotation_enabled: bool = False
    notes: str = ""


class GroundTruthIdentityCreateRequest(BaseModel):
    annotator_id: str = Field(..., min_length=1, max_length=120)
    gt_identity_key: Optional[str] = None
    roster_player_id: Optional[str] = None
    display_label: Optional[str] = None
    jersey_number: Optional[str] = None
    team_id: Optional[str] = None
    supporting_reference_info: Optional[str] = None
    annotation_notes: str = ""


class GroundTruthAnnotateRequest(BaseModel):
    annotator_id: str = Field(..., min_length=1, max_length=120)
    label_status: str = Field(
        ...,
        description="IDENTIFIED, UNKNOWN, AMBIGUOUS, INSUFFICIENT_VISUAL_EVIDENCE, CONTAMINATED_TRACKLET, NOT_EVALUABLE",
    )
    gt_identity_key: Optional[str] = None
    roster_player_id: Optional[str] = None
    annotation_confidence: str = Field("MEDIUM", description="HIGH, MEDIUM, or LOW")
    annotation_note: str = ""
    condition_tags: List[str] = Field(default_factory=list)
    evidence_refs: Optional[List[Dict[str, Any]]] = None
    change_reason: str = ""
    adjudicate: bool = False


class GroundTruthFreezeRequest(BaseModel):
    annotator_id: str = Field(..., min_length=1, max_length=120)
    freeze_note: str = ""


class GroundTruthNewRevisionRequest(BaseModel):
    annotator_id: str = Field(..., min_length=1, max_length=120)
    reason: str = ""


class ReIDEvaluationRunRequest(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=80)
    reconciliation_run_id: str = Field(..., min_length=1, max_length=80)
    job_id: Optional[str] = None
    force_rebuild: bool = False
    notes: str = ""


class AnnotatedVideoRenderRequest(BaseModel):
    force: bool = False
    scale: float = Field(1.0, ge=0.25, le=1.0)


def _handle_storage_error(exc: Exception) -> HTTPException:
    from src.identity.identity_transactions import IdentityTransactionError

    if isinstance(exc, IdentityTransactionError):
        # Phase 6: refused identity mutations carry a machine-readable code; nothing was committed.
        return HTTPException(status_code=exc.http_status, detail=exc.as_detail())
    if isinstance(exc, StorageNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, StorageSecurityError):
        return HTTPException(status_code=403, detail=str(exc))
    if isinstance(exc, StorageConflictError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, StorageValidationError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# Pipeline & Runtime Capability Inspection (Read-Only)
# ---------------------------------------------------------------------------
def _check_pkg(mod_name: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(mod_name) is not None


def _inspect_system_capabilities() -> Dict[str, Any]:
    """
    Read-only inspection of local GPU/CPU hardware, Python CV packages,
    configured default checkpoints (without substituting them), confirmed local
    weights, and local filesystem storage readiness.
    """
    cuda_available = False
    device_name = "CPU Only"
    vram_total_gb = 0.0
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            vram_total_gb = round(
                torch.cuda.get_device_properties(0).total_memory / (1024**3), 2
            )
    except Exception:
        pass

    from src import config as cv_cfg

    configured_detector_path = Path(cv_cfg.PLAYER_MODEL_PATH)
    detector_resolved = (
        configured_detector_path
        if configured_detector_path.is_absolute()
        else (REPO_ROOT / configured_detector_path)
    )

    reid_reg = cv_cfg.REID_WEIGHT_REGISTRY.get(
        cv_cfg.REID_BACKEND_WEIGHT.get(cv_cfg.REID_BACKEND, ""), {}
    )
    configured_reid_rel = reid_reg.get("path", cv_cfg.REID_MODEL_PATH)
    configured_reid_path = Path(configured_reid_rel)
    reid_resolved = (
        configured_reid_path
        if configured_reid_path.is_absolute()
        else (REPO_ROOT / configured_reid_path)
    )

    candidate_weight_globs = [
        ("detector", REPO_ROOT / "models"),
        ("detector", REPO_ROOT),
        ("detector", REPO_ROOT / "Video Testing (Yolo Versions)" / "Models"),
        ("reid", REPO_ROOT / "models" / "reid"),
    ]
    seen_paths = set()
    confirmed_weights: List[Dict[str, Any]] = []
    for kind, base in candidate_weight_globs:
        if not base.exists():
            continue
        patterns = ("*.pt",) if kind == "detector" else ("*.pth.tar", "*.pth")
        for pat in patterns:
            files = base.glob(pat) if base == REPO_ROOT else base.rglob(pat)
            for p in files:
                if not p.is_file():
                    continue
                rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
                if rel in seen_paths:
                    continue
                seen_paths.add(rel)
                confirmed_weights.append(
                    {
                        "kind": kind,
                        "filename": p.name,
                        "relative_path": rel,
                        "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                        "exists": True,
                    }
                )

    confirmed_weights.sort(key=lambda x: (x["kind"], x["relative_path"]))
    verified_detectors = enumerate_detector_checkpoints(include_sha256=True)
    verified_reid = enumerate_reid_checkpoints(include_sha256=True)
    hw_profile = detect_hardware_profile().model_dump(mode="json")
    storage_health = get_local_store().get_health_info()

    eff_det = None
    det_error = None
    try:
        eff_det = resolve_verified_detector(None)
    except FileNotFoundError as exc:
        det_error = str(exc)

    eff_reid = None
    reid_error = None
    try:
        eff_reid = resolve_verified_reid(None)
    except FileNotFoundError as exc:
        reid_error = str(exc)

    vram_warning = bool(
        cuda_available and vram_total_gb > 0 and cv_cfg.VRAM_CAP_GB > vram_total_gb
    )
    eff_cap_gb = hw_profile.get("vram_cap_gb")
    vram_warning_message = (
        f"Static CLI default VRAM_CAP_GB ({cv_cfg.VRAM_CAP_GB} GB) exceeds physical {vram_total_gb} GB VRAM, "
        f"but web jobs automatically apply '{hw_profile.get('profile_label')}' "
        f"(VRAM_CAP_GB={eff_cap_gb} GB, margin={hw_profile.get('vram_safety_margin_gb')} GB, "
        f"detect_batch={hw_profile.get('detect_batch_size')}, reid_batch={hw_profile.get('reid_batch_size')}, "
        f"reid_fp16={hw_profile.get('reid_use_fp16')})."
        if vram_warning
        else None
    )

    return {
        "hardware": {
            "cuda_available": cuda_available,
            "device_name": device_name,
            "vram_total_gb": vram_total_gb,
            "configured_vram_cap_gb": cv_cfg.VRAM_CAP_GB,
            "configured_vram_safety_margin_gb": cv_cfg.VRAM_SAFETY_MARGIN_GB,
            "effective_vram_cap_gb": eff_cap_gb,
            "effective_vram_safety_margin_gb": hw_profile.get("vram_safety_margin_gb"),
            "profile_label": hw_profile.get("profile_label"),
            "vram_warning": vram_warning,
            "vram_warning_message": vram_warning_message,
        },
        "hardware_profile": hw_profile,
        "configured_defaults": {
            "detector_backend": cv_cfg.DETECTOR_BACKEND,
            "player_model_path": cv_cfg.PLAYER_MODEL_PATH,
            "player_model_exists": detector_resolved.is_file(),
            "tracker_backend": cv_cfg.TRACKER_BACKEND,
            "reid_backend": cv_cfg.REID_BACKEND,
            "reid_model_path": str(configured_reid_rel),
            "reid_model_exists": reid_resolved.is_file(),
            "img_size": cv_cfg.IMG_SIZE,
            "player_conf": cv_cfg.PLAYER_CONF,
            "nms_iou_thresh": cv_cfg.NMS_IOU_THRESH,
            "nms_conf_thresh": cv_cfg.NMS_CONF_THRESH,
            "active_for_web_jobs": False,
            "note": (
                "Legacy CLI defaults in src/config.py are inactive for web processing jobs unless present on disk "
                "and explicitly selected; web runs use effective_runtime + hardware_profile."
            ),
        },
        "effective_runtime": {
            "detector_backend": eff_det["backend"] if eff_det else None,
            "detector_model_path": eff_det["relative_path"] if eff_det else None,
            "detector_sha256": eff_det.get("sha256") if eff_det else None,
            "detector_selection_note": eff_det.get("selection_note") if eff_det else det_error,
            "reid_backend": eff_reid["backend"] if eff_reid else None,
            "reid_model_path": eff_reid["relative_path"] if eff_reid else None,
            "reid_sha256": eff_reid.get("sha256") if eff_reid else None,
            "reid_backbone": eff_reid.get("backbone") if eff_reid else None,
            "reid_selection_note": eff_reid.get("selection_note") if eff_reid else reid_error,
            "hardware_profile_label": hw_profile.get("profile_label"),
            "effective_vram_cap_gb": eff_cap_gb,
            "effective_vram_safety_margin_gb": hw_profile.get("vram_safety_margin_gb"),
            "detect_batch_size": hw_profile.get("detect_batch_size"),
            "reid_batch_size": hw_profile.get("reid_batch_size"),
            "reid_use_fp16": hw_profile.get("reid_use_fp16"),
            "concurrent_tracker_passes": hw_profile.get("concurrent_tracker_passes"),
            "legacy_cli_40gb_cap_active_in_web": False,
        },
        "pipeline_selections": [
            {
                "pipeline_id": "deep_eiou_swin6",
                "detector_model_path": eff_det["relative_path"] if eff_det else None,
                "detector_sha256": eff_det.get("sha256") if eff_det else None,
                "reid_backend": eff_reid["backend"] if eff_reid else None,
                "reid_model_path": eff_reid["relative_path"] if eff_reid else None,
                "reid_sha256": eff_reid.get("sha256") if eff_reid else None,
                "runtime_ready": bool(eff_det and eff_reid),
            },
            {
                "pipeline_id": "yolo_boosttrack",
                "detector_model_path": eff_det["relative_path"] if eff_det else None,
                "detector_sha256": eff_det.get("sha256") if eff_det else None,
                "reid_backend": None,
                "reid_model_path": None,
                "reid_sha256": None,
                "runtime_ready": bool(eff_det),
            },
        ],
        "verified_detectors": verified_detectors,
        "verified_reid": verified_reid,
        "confirmed_local_weights": confirmed_weights,
        "dependencies": {
            "torch": _check_pkg("torch"),
            "ultralytics": _check_pkg("ultralytics"),
            "timm": _check_pkg("timm"),
            "prtreid": _check_pkg("prtreid"),
            "cv2": _check_pkg("cv2"),
            "pandas": _check_pkg("pandas"),
            "scipy": _check_pkg("scipy"),
            "boto3": _check_pkg("boto3"),
            "redis": _check_pkg("redis"),
        },
        "storage": storage_health,
        "execution_status": {
            "api_job_execution_connected": True,
            "cli_pipeline_implemented": (REPO_ROOT / "src" / "exp_det_track" / "run.py").is_file(),
            "worker_queue_mode": "single_gpu_bounded_subprocess",
            "note": (
                "POST /api/matches/{id}/process validates Input Analysis readiness, builds a strict "
                "per-job configuration snapshot, and executes the 9-stage CV pipeline on a bounded single-GPU subprocess."
            ),
        },
    }


def _build_dynamic_pipelines() -> List[Dict[str, Any]]:
    caps = _inspect_system_capabilities()
    defs = caps["configured_defaults"]
    deps = caps["dependencies"]
    verified_detectors = [d for d in caps.get("verified_detectors", []) if d.get("valid_nonzero")]
    verified_reid = [r for r in caps.get("verified_reid", []) if r.get("integrity_match")]
    default_det = next((d for d in verified_detectors if d.get("recommended")), verified_detectors[0] if verified_detectors else None)
    default_reid = next((r for r in verified_reid if r.get("backend") == defs["reid_backend"]), verified_reid[0] if verified_reid else None)

    deep_eiou_missing: List[str] = []
    deep_eiou_notes: List[str] = []
    if not verified_detectors:
        deep_eiou_missing.append("No verified YOLO .pt detector checkpoint found locally.")
    elif not defs["player_model_exists"] and default_det:
        deep_eiou_notes.append(
            f"Configured default {defs['player_model_path']} absent; using verified checkpoint {default_det['relative_path']}."
        )
    if not verified_reid:
        deep_eiou_missing.append("No verified Swin6/BPBReID checkpoint found locally (Stage 2b disabled).")
    elif not defs["reid_model_exists"] and default_reid:
        deep_eiou_notes.append(
            f"Configured default {defs['reid_backend']} absent; using verified checkpoint {default_reid['backend']}."
        )
    if not deps["ultralytics"]:
        deep_eiou_missing.append("Missing Python package: ultralytics")
    if not (deps["timm"] and deps["prtreid"]):
        deep_eiou_missing.append("Missing ReID dependencies: timm / prtreid")

    boosttrack_missing: List[str] = []
    if not verified_detectors:
        boosttrack_missing.append("No verified YOLO .pt detector checkpoint found locally.")
    if not deps["ultralytics"]:
        boosttrack_missing.append("Missing Python package: ultralytics")

    arcface_missing = [
        "Not integrated with /api local pipeline",
        "Missing insightface / enrolled face DB",
    ]
    if not _check_pkg("insightface"):
        arcface_missing.append("Missing Python package: insightface")

    return [
        {
            "pipeline_id": "deep_eiou_swin6",
            "name": "SportsAlgo Deep-EIoU + Swin6 BPBReID",
            "version": "2.4.0",
            "status": "Verified Local Runtime" if len(deep_eiou_missing) == 0 else "Unavailable",
            "verified": len(deep_eiou_missing) == 0,
            "implemented_in_code": (REPO_ROOT / "src" / "exp_det_track" / "run.py").is_file(),
            "execution_connected": True,
            "runtime_ready": len(deep_eiou_missing) == 0,
            "missing_requirements": deep_eiou_missing,
            "runtime_notes": deep_eiou_notes,
            "available_detectors": verified_detectors,
            "available_reid_backends": verified_reid,
            "description": (
                "9-stage bi-directional Deep-EIoU tracking pipeline with Swin6 appearance "
                "embeddings (3072-dim), crop height gate (>=96px), AFLink stitching, and GSI smoothing."
            ),
            "supported_conditions": ["Standard Jerseys", "Training Bibs", "Mixed Equipment", "No Standard Kit", "Unknown"],
            "competition_formats": ["Casual", "Friendly", "Training", "League", "Tournament"],
            "recommended_for": "Primary 9-stage tracker connected to live bounded single-GPU execution.",
            "input_requirements": ["Validated Match Video", "Completed Input Analysis", "Verified YOLO Detector (.pt)", "Verified Swin6 Checkpoint (.pth.tar)"],
            "output_capabilities": [
                "Stage 1-9 Parquet checkpoints (stage_9_final.parquet)",
                "Swin6 3072-dim appearance embeddings (stage_2b_embeddings.parquet)",
                "AFLink global temporal stitching & profile-gated linking",
                "GSI trajectory smoothing",
                "Parquet diagnostics & SHA-256 pipeline_manifest.json",
                "Auto-rendered annotated tracking overlay MP4 (annotated_overlay.mp4)",
            ],
            "default_parameters": {
                "detector_model_path": default_det["relative_path"] if default_det else defs["player_model_path"],
                "reid_backend": default_reid["backend"] if default_reid else defs["reid_backend"],
                "conf_threshold": 0.35,
                "player_conf": 0.35,
                "nms_iou": 0.50,
                "min_crop_height": 96,
                "tracker_iou": 0.30,
                "deep_eiou_track_thresh": 0.60,
                "deep_eiou_tentative_max_misses": 0,
                "aflink_gap": 60,
                "gsi_tau": 10,
                "smoothing_method": "gsi",
                "render_annotated_video": True,
            },
            "is_default": True,
        },
        {
            "pipeline_id": "yolo_boosttrack",
            "name": "BoostTrack++ Motion Baseline",
            "version": "1.8.0",
            "status": "Verified Local Baseline" if len(boosttrack_missing) == 0 else "Unavailable",
            "verified": len(boosttrack_missing) == 0,
            "implemented_in_code": (
                REPO_ROOT / "src" / "exp_det_track" / "tracker" / "boosttrack.py"
            ).is_file(),
            "execution_connected": True,
            "runtime_ready": len(boosttrack_missing) == 0,
            "missing_requirements": boosttrack_missing,
            "runtime_notes": deep_eiou_notes[:1],
            "available_detectors": verified_detectors,
            "available_reid_backends": [],
            "description": "Kalman-based kinematic tracker with ORB-GMC camera compensation and bidirectional matching baseline.",
            "supported_conditions": ["Standard Jerseys", "Training Bibs", "Mixed Equipment", "No Standard Kit", "Unknown"],
            "competition_formats": ["Casual", "Friendly", "Training", "League", "Tournament"],
            "recommended_for": "Controlled motion-only comparison baseline connected to bounded GPU worker.",
            "input_requirements": ["Validated Match Video", "Completed Input Analysis", "Verified YOLO Detector (.pt)"],
            "output_capabilities": [
                "Player tracklets (stage_3/4/5/9 Parquets)",
                "ORB-GMC camera compensation (BoostTrack path only)",
                "Parquet diagnostics & SHA-256 pipeline_manifest.json",
                "Auto-rendered annotated tracking overlay MP4 (annotated_overlay.mp4)",
            ],
            "default_parameters": {
                "detector_model_path": default_det["relative_path"] if default_det else defs["player_model_path"],
                "conf_threshold": 0.35,
                "player_conf": 0.35,
                "nms_iou": 0.50,
                "tracker_iou": 0.30,
                "max_age": 20,
                "aflink_gap": 60,
                "gsi_tau": 10,
                "smoothing_method": "gsi",
                "render_annotated_video": True,
            },
            "is_default": False,
        },
        {
            "pipeline_id": "face_arcface_pipeline",
            "name": "InsightFace ArcFace Biometric Pipeline",
            "version": "1.2.0",
            "status": "Unavailable" if not _check_pkg("insightface") else "Planned",
            "verified": False,
            "implemented_in_code": (REPO_ROOT / "src" / "face_extraction" / "extract.py").is_file(),
            "execution_connected": False,
            "runtime_ready": False,
            "missing_requirements": arcface_missing,
            "description": "Legacy face extraction pipeline for close-range broadcast footage.",
            "supported_conditions": ["Standard Jerseys", "Training Bibs", "Mixed Equipment"],
            "competition_formats": ["League", "Tournament"],
            "recommended_for": "Legacy isolated pipeline only; not connected to local /api workflow.",
            "input_requirements": ["InsightFace runtime"],
            "output_capabilities": [
                "512-d ArcFace facial embeddings (track_face_embeddings_*.parquet)",
                "Player enrollment table matching",
            ],
            "default_parameters": {
                "min_det_score": 0.55,
                "min_face_size": 60,
                "sim_threshold": 0.65,
            },
            "is_default": False,
        },
    ]


PIPELINE_REGISTRY = _build_dynamic_pipelines()


# ---------------------------------------------------------------------------
# API Endpoints (Local Filesystem Storage Only)
# ---------------------------------------------------------------------------

@router.get("/health")
def api_health():
    store = get_local_store()
    storage_info = store.get_health_info()
    pipelines = _build_dynamic_pipelines()
    return {
        "status": "healthy" if storage_info.get("storage_ready") else "degraded",
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "storage_backend": "local_filesystem",
        "database": "local_fs_ready" if storage_info.get("storage_ready") else "local_fs_error",
        "storage": storage_info,
        "registered_pipelines": len(pipelines),
    }


@router.get("/system/capabilities")
def get_system_capabilities():
    return _inspect_system_capabilities()


@router.get("/dashboard/stats")
def get_dashboard_stats():
    try:
        return get_local_store().get_dashboard_stats()
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/pipelines")
def list_pipelines():
    return _build_dynamic_pipelines()


# ---------------------------------------------------------------------------
# Match Endpoints
# ---------------------------------------------------------------------------

@router.get("/matches")
def list_matches(
    competition_format: Optional[str] = Query(None),
    identification_conditions: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
):
    try:
        return get_local_store().list_matches(
            competition_format=competition_format,
            identification_conditions=identification_conditions,
            status=status,
            search=search,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches")
def create_match(payload: MatchCreateRequest):
    try:
        manifest = get_local_store().create_match(
            name=payload.name,
            match_date=payload.match_date,
            venue=payload.venue,
            team_a=payload.team_a,
            team_b=payload.team_b,
            competition_format=payload.competition_format,
            player_identification_conditions=payload.player_identification_conditions,
            jersey_number_visibility=payload.jersey_number_visibility,
            roster_available=payload.roster_available,
            has_reference_images=payload.has_reference_images,
        )
        return {
            "ok": True,
            "match_id": manifest.match_id,
            "message": "Match workspace created successfully.",
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}")
def get_match(match_id: str):
    try:
        return get_local_store().get_match_enriched(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.delete("/matches/{match_id}")
def delete_match(match_id: str):
    try:
        archived_to = get_local_store().archive_match(match_id)
        return {
            "ok": True,
            "match_id": match_id,
            "archived_to": archived_to,
            "message": f"Match {match_id} moved to recoverable .trash archive.",
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Reference Images Endpoints
# ---------------------------------------------------------------------------
REFERENCE_CATEGORIES = [
    "Team group photographs",
    "Jersey front photographs",
    "Jersey back photographs",
    "Shorts and kit photographs",
    "Training bib references",
    "Individual player photographs",
    "Face close-ups",
    "Other match references",
]


@router.get("/reference-categories")
def get_reference_categories():
    return REFERENCE_CATEGORIES


@router.get("/matches/{match_id}/reference-images")
def list_reference_images(
    match_id: str,
    category: Optional[str] = Query(None),
    team: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
):
    try:
        return get_local_store().list_reference_images(
            match_id, category=category, team=team, search=search
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/reference-images")
async def upload_reference_image(
    match_id: str,
    team: Optional[str] = Form(None),
    category: str = Form(...),
    player_name: Optional[str] = Form(None),
    jersey_number: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    tags: Optional[str] = Form(None),
    file: UploadFile = File(...),
):
    store = get_local_store()
    content = await file.read()
    try:
        asset = store.save_reference_image(
            match_id,
            content=content,
            original_filename=file.filename or "reference.jpg",
            category=category,
            team=team,
            player_name=player_name,
            jersey_number=jersey_number,
            description=description,
            tags=tags,
            mime_type=file.content_type,
        )
        return {
            "ok": True,
            "image_id": asset.asset_id,
            "asset_id": asset.asset_id,
            "file_name": asset.original_filename,
            "category": asset.category,
            "team": asset.team or "Unassigned",
            "sha256": asset.sha256,
            "message": "Reference image uploaded and indexed.",
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.delete("/reference-images/{image_id}")
@router.delete("/matches/{match_id}/reference-images/{image_id}")
def delete_reference_image(image_id: str, match_id: Optional[str] = None):
    try:
        return get_local_store().delete_reference_image(image_id, match_id=match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/reference-images/{image_id}/file")
def get_reference_image_file(image_id: str):
    try:
        asset, resolved_path = get_local_store().get_reference_image(image_id)
        if not resolved_path.is_file():
            raise HTTPException(
                status_code=404, detail="Reference image file missing from storage"
            )
        return FileResponse(
            str(resolved_path), media_type=asset.mime_type or "image/jpeg"
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/teams/{team_name}/reference-images")
def get_team_reference_images(team_name: str):
    try:
        return get_local_store().list_team_reference_images(team_name)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Operator Knowledge Endpoints
# ---------------------------------------------------------------------------

@router.get("/matches/{match_id}/knowledge")
def get_match_knowledge(match_id: str):
    try:
        return get_local_store().get_operator_knowledge(match_id).model_dump(mode="json")
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.put("/matches/{match_id}/knowledge")
def update_match_knowledge(match_id: str, payload: OperatorKnowledgeUpdateRequest):
    try:
        updated = get_local_store().save_operator_knowledge(
            match_id,
            operator_notes=payload.operator_notes,
            roster=payload.roster,
        )
        return updated.model_dump(mode="json")
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Video Upload & Job Recording Endpoints (No CV Execution in Prompt 03)
# ---------------------------------------------------------------------------

@router.post("/matches/{match_id}/video")
@router.post("/matches/{match_id}/upload-video")
def upload_match_video(match_id: str, video: UploadFile = File(...)):
    store = get_local_store()
    try:
        video.file.seek(0)
        meta = store.save_uploaded_video_stream(
            match_id,
            stream=video.file,
            original_filename=video.filename or "input.mp4",
            mime_type=video.content_type,
        )
        return {
            "ok": True,
            "match_id": match_id,
            "video_path": meta.relative_path,
            "video_filename": meta.original_filename,
            "stored_filename": meta.stored_filename,
            "file_size_mb": round(meta.file_size_bytes / (1024 * 1024), 2),
            "duration_s": meta.duration_s,
            "fps": meta.fps,
            "frames": meta.frame_count,
            "width": meta.width,
            "height": meta.height,
            "sha256": meta.sha256,
            "probing_status": meta.probing_status,
            "message": "Match video uploaded and verified.",
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/video-metadata")
def get_match_video_metadata(match_id: str):
    store = get_local_store()
    try:
        store.get_match(match_id)
        meta = store.get_video_metadata(match_id)
        if not meta:
            raise HTTPException(
                status_code=404, detail=f"No uploaded video recorded for match {match_id}"
            )
        return meta.model_dump(mode="json")
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/process")
def process_match(match_id: str, payload: ProcessMatchRequest):
    try:
        return _submit_cv_processing(get_local_store(), match_id, payload)
    except StorageError as exc:
        raise _handle_storage_error(exc)


def _workflow_cv_submitter(store, match_id: str, settings) -> str:
    """Phase 8B: the workflow CV stage uses exactly the /process submission logic (readiness gate, verified detector,
    bounded single-GPU runner)."""
    params = dict(settings.parameters or {})
    if settings.detector_model_path:
        params["detector_model_path"] = settings.detector_model_path
    try:
        body = _submit_cv_processing(store, match_id, ProcessMatchRequest(
            pipeline_id=settings.pipeline_id, parameters=params or None,
            acknowledge_warnings=settings.acknowledge_warnings))
    except HTTPException as exc:
        raise StorageConflictError(f"CV submission refused: {exc.detail}") from None
    return body["job_id"]


def _submit_cv_processing(store, match_id: str, payload: ProcessMatchRequest) -> Dict[str, Any]:
    if True:  # body kept verbatim from the original /process route (shared by /process and workflows)
        match = store.get_match(match_id)
        video_abs = store.get_match_video_abs_path(match_id)
        video_meta = store.get_video_metadata(match_id)
        if not match.video_uploaded or video_abs is None or video_meta is None:
            raise HTTPException(
                status_code=400,
                detail="Match video must be uploaded and readable before CV pipeline execution.",
            )

        # Enforce Prompt 04 Input Intelligence Readiness Gate
        latest_ptr = store.get_latest_preprocessing_summary(match_id)
        if not latest_ptr or not latest_ptr.get("latest_analysis_id"):
            raise HTTPException(
                status_code=400,
                detail="Input Analysis has not been run for this match yet. Run Input Analysis before starting CV processing.",
            )

        analysis_id = str(latest_ptr["latest_analysis_id"])
        analysis = store.get_preprocessing_run(match_id, analysis_id)
        if analysis.get("is_stale"):
            reasons = "; ".join(analysis.get("stale_reasons") or ["Match inputs modified after last analysis."])
            raise HTTPException(
                status_code=409,
                detail=f"Latest Input Analysis ({analysis_id}) is STALE: {reasons}. Re-run Input Analysis first.",
            )

        readiness = analysis.get("readiness") or {}
        readiness_state = str(readiness.get("state") or "BLOCKED")

        def _fmt_findings(items: Any, default_msg: str) -> str:
            if not items:
                return default_msg
            parts = []
            for it in items:
                if isinstance(it, dict):
                    parts.append(str(it.get("message") or it.get("code") or it))
                else:
                    parts.append(str(it))
            return "; ".join(parts)

        if readiness_state == "BLOCKED" or not readiness.get("video_ready", False):
            issues = _fmt_findings(readiness.get("blocking_issues"), "Video/input blocked for CV processing.")
            raise HTTPException(
                status_code=400,
                detail=f"Match inputs are BLOCKED ({issues}). Resolve blocking issues and re-run Input Analysis.",
            )

        if readiness_state == "NEEDS_OPERATOR_REVIEW" and not payload.acknowledge_warnings:
            warnings = _fmt_findings(readiness.get("warnings"), "Input warnings require operator confirmation.")
            raise HTTPException(
                status_code=400,
                detail=f"Input Analysis status is NEEDS_OPERATOR_REVIEW ({warnings}). Acknowledge warnings to proceed.",
            )

        pipelines = _build_dynamic_pipelines()
        pipeline_info = next(
            (p for p in pipelines if p["pipeline_id"] == payload.pipeline_id), None
        )
        if not pipeline_info:
            raise HTTPException(
                status_code=400, detail=f"Unknown pipeline: {payload.pipeline_id}"
            )
        if not pipeline_info.get("execution_connected"):
            raise HTTPException(
                status_code=400,
                detail=f"Pipeline '{payload.pipeline_id}' is not connected to local execution.",
            )

        try:
            effective_cfg = build_effective_job_config(
                pipeline_id=payload.pipeline_id,
                match_id=match_id,
                identification_condition=match.player_identification_conditions,
                input_analysis_id=analysis_id,
                active_video_relative_path=video_meta.relative_path,
                source_video_sha256=video_meta.sha256,
                output_dir_abs="",
                raw_parameters=payload.parameters,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=400, detail=f"Invalid pipeline parameters: {exc.errors()}") from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        runner = get_pipeline_runner()
        try:
            job_dict = runner.submit_cv_job(
                store=store,
                match_id=match_id,
                pipeline_id=pipeline_info["pipeline_id"],
                pipeline_name=pipeline_info["name"],
                effective_config=effective_cfg,
                video_abs_path=video_abs,
                acknowledge_warnings=payload.acknowledge_warnings,
                input_analysis_status=readiness_state,
            )
        except PipelineBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "ok": True,
            "job_id": job_dict["job_id"],
            "match_id": match_id,
            "pipeline": pipeline_info["name"],
            "pipeline_id": pipeline_info["pipeline_id"],
            "status": job_dict["status"],
            "current_stage": job_dict["current_stage"],
            "input_analysis_id": analysis_id,
            "readiness_state": readiness_state,
            "effective_configuration": effective_cfg.parameters_snapshot,
            "identification_profile": effective_cfg.identification_profile.model_dump(mode="json"),
            "hardware_profile": effective_cfg.hardware_profile.model_dump(mode="json"),
            "message": f"Processing job {job_dict['job_id']} queued on bounded single-GPU worker.",
        }


_RENDER_PROVENANCE_KEYS = (
    "provenance_schema", "canonical_revision", "reconciliation_memory_revision", "reconciliation_run_health",
    "overlay_map_sha256", "render_config", "output_sha256", "output_bytes", "dependency_schema",
)


def _build_annotated_video_info(
    match_id: str,
    job_id: Optional[str],
    output_dir: Optional[Path],
) -> Dict[str, Any]:
    if not job_id or output_dir is None:
        return {
            "available": False,
            "job_id": job_id,
            "filename": "annotated_overlay.mp4",
            "relative_path": None,
            "size_bytes": 0,
            "codec": "mp4v",
            "stream_url": None,
            "download_url": None,
            "is_outdated": False,
            "outdated_reason": None,
            "generated_at": None,
            "reconciliation_run_id": None,
            "identity_mapping_revision": None,
            "current_identity_mapping_revision": None,
            "verified_tracklets_count": 0,
            "verified_players_count": 0,
        }
    overlay_path = output_dir / "annotated_overlay.mp4"
    exists = overlay_path.is_file() and overlay_path.stat().st_size > 0
    size_bytes = int(overlay_path.stat().st_size) if exists else 0

    meta_path = output_dir / "annotated_overlay_meta.json"
    overlay_meta: Dict[str, Any] = {}
    if meta_path.is_file():
        try:
            overlay_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            overlay_meta = {}

    current_rev = None
    current_rec_run = None
    current_source_video = None
    current_verified_trks = 0
    current_verified_plrs = 0
    try:
        from src.identity import resolve_overlay_identity_map

        cur = resolve_overlay_identity_map(match_id, job_id, store=get_local_store())
        current_rev = cur.get("identity_mapping_revision")
        current_rec_run = cur.get("reconciliation_run_id")
        current_source_video = cur.get("source_video_sha256")
        current_verified_trks = int(cur.get("verified_tracklets_count") or 0)
        current_verified_plrs = int(cur.get("verified_players_count") or 0)
    except Exception:
        pass

    is_outdated = False
    outdated_reason: Optional[str] = None
    if exists:
        if not overlay_meta:
            if current_verified_trks > 0 or current_rec_run:
                is_outdated = True
                outdated_reason = (
                    "Existing annotated_overlay.mp4 predates canonical identity overlay metadata; regenerate to bake canonical IDs."
                )
        else:
            if current_rev and overlay_meta.get("identity_mapping_revision") != current_rev:
                is_outdated = True
                outdated_reason = (
                    f"Canonical identity mapping changed (video rev {overlay_meta.get('identity_mapping_revision')} != current {current_rev})."
                )
            elif current_rec_run and overlay_meta.get("reconciliation_run_id") != current_rec_run:
                is_outdated = True
                outdated_reason = (
                    f"Reconciliation run updated ({overlay_meta.get('reconciliation_run_id')} -> {current_rec_run})."
                )
            # D21: the recorded render provenance must still describe the file and the source it was made from.
            elif overlay_meta.get("output_bytes") is not None and int(overlay_meta["output_bytes"]) != size_bytes:
                is_outdated = True
                outdated_reason = "annotated_overlay.mp4 changed after it was rendered (size differs from its provenance)."
            elif (current_source_video and overlay_meta.get("source_video_sha256")
                  and overlay_meta["source_video_sha256"] != current_source_video):
                is_outdated = True
                outdated_reason = "Source video changed since the overlay was rendered."

    return {
        "available": exists,
        "job_id": job_id,
        "filename": "annotated_overlay.mp4",
        "relative_path": f"matches/{match_id}/outputs/{job_id}/annotated_overlay.mp4",
        "size_bytes": size_bytes,
        "codec": "mp4v",
        "stream_url": f"/api/media/matches/{match_id}/outputs/{job_id}/annotated_overlay.mp4" if exists else None,
        "download_url": f"/api/matches/{match_id}/jobs/{job_id}/annotated-video/download" if exists else None,
        "generated_at": overlay_meta.get("generated_at"),
        "source_video_sha256": overlay_meta.get("source_video_sha256"),
        "reconciliation_run_id": overlay_meta.get("reconciliation_run_id"),
        "identity_mapping_revision": overlay_meta.get("identity_mapping_revision"),
        "current_reconciliation_run_id": current_rec_run,
        "current_identity_mapping_revision": current_rev,
        "verified_tracklets_count": overlay_meta.get("verified_tracklets_count", 0),
        "verified_players_count": overlay_meta.get("verified_players_count", 0),
        "current_verified_tracklets_count": current_verified_trks,
        "current_verified_players_count": current_verified_plrs,
        "is_outdated": is_outdated,
        "outdated_reason": outdated_reason,
        # D21 render provenance (absent for videos rendered before D21).
        "render_provenance": {key: overlay_meta.get(key) for key in _RENDER_PROVENANCE_KEYS if key in overlay_meta}
        or None,
    }


@router.get("/matches/{match_id}/jobs/{job_id}/manifest")
def get_job_manifest_and_metrics(match_id: str, job_id: str):
    store = get_local_store()
    try:
        job = store.get_job(job_id, match_id=match_id)
        manifest = store.get_job_output_manifest(match_id, job_id)
        metrics = store.get_job_tracking_metrics(match_id, job_id)
        out_dir = store.get_job_output_dir(match_id, job_id)
        return {
            "match_id": match_id,
            "job_id": job_id,
            "job": job,
            "manifest": manifest,
            "tracking_metrics": metrics,
            "annotated_video": _build_annotated_video_info(match_id, job_id, out_dir),
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/jobs/{job_id}/annotated-video")
def generate_job_annotated_video(
    match_id: str,
    job_id: str,
    payload: Optional[AnnotatedVideoRenderRequest] = None,
):
    from src.exp_det_track.render_overlay import render as render_annotated_overlay
    from src.identity import resolve_overlay_identity_map
    from src.identity.dependency_fingerprints import PIPELINE_MANIFEST_DEPENDENCY_KEY
    from src.pipeline.image_artifacts import atomic_write
    from src.pipeline.model_registry import compute_sha256
    from src.storage.local_store import _utc_now

    req = payload or AnnotatedVideoRenderRequest()
    store = get_local_store()
    try:
        store.get_match(match_id)
        store.get_job(job_id, match_id=match_id)
        out_dir = store.get_job_output_dir(match_id, job_id)
        video_abs = store.get_match_video_abs_path(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)

    parquet_candidates = [out_dir / "pipeline" / "stage_9_final.parquet", out_dir / "stage_9_final.parquet"]
    if not any(p.is_file() for p in parquet_candidates):
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id} does not have stage_9_final.parquet yet. Run CV processing first.",
        )

    if video_abs is None or not video_abs.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Source video file for match {match_id} is not available on disk.",
        )

    overlay_path = out_dir / "annotated_overlay.mp4"
    with _annotated_video_lock:
        pre_info = _build_annotated_video_info(match_id, job_id, out_dir)
        if pre_info["available"] and not req.force and not pre_info.get("is_outdated"):
            return {
                "ok": True,
                "generated": False,
                "match_id": match_id,
                "job_id": job_id,
                "message": "Annotated overlay video is already up to date with current canonical identity mappings.",
                "annotated_video": pre_info,
            }

        try:
            overlay_identity = resolve_overlay_identity_map(match_id, job_id, store=store)
            render_annotated_overlay(
                exp_id=str(out_dir),
                video_path=str(video_abs),
                out_path=str(overlay_path),
                scale=req.scale,
                identity_overlay=overlay_identity,
            )
            # D21: the metadata describes the exact inputs used (the overlay map computed *before* rendering), so a
            # canonical or reconciliation change committed during the render makes the video read as outdated.
            snapshot = overlay_identity.get("memory_snapshot") or {}
            projection = overlay_identity.get("canonical_projection") or {}
            meta_payload = {
                "schema_version": "1.0.0",
                "match_id": match_id,
                "job_id": job_id,
                "source_video_sha256": overlay_identity.get("source_video_sha256"),
                "reconciliation_run_id": overlay_identity.get("reconciliation_run_id"),
                "identity_mapping_revision": overlay_identity.get("identity_mapping_revision"),
                "verified_tracklets_count": overlay_identity.get("verified_tracklets_count", 0),
                "verified_players_count": overlay_identity.get("verified_players_count", 0),
                "generated_at": _utc_now(),
                "provenance_schema": "annotated_overlay_provenance_v1",
                "canonical_revision": snapshot.get("overlay_canonical_revision") or projection.get("projection_revision"),
                "reconciliation_memory_revision": overlay_identity.get("reconciliation_memory_revision"),
                "reconciliation_run_health": overlay_identity.get("reconciliation_run_health"),
                "overlay_map_sha256": hashlib.sha256(
                    json.dumps(overlay_identity, sort_keys=True, default=str).encode("utf-8")).hexdigest(),
                "render_config": {"renderer": "src.exp_det_track.render_overlay", "codec": "mp4v",
                                  "scale": req.scale, "label_draw_order": "identity_last_v1"},
                "output_sha256": compute_sha256(overlay_path),
                "output_bytes": int(overlay_path.stat().st_size),
                "dependency_schema": PIPELINE_MANIFEST_DEPENDENCY_KEY,
            }
            atomic_write(out_dir / "annotated_overlay_meta.json", json.dumps(meta_payload, indent=2).encode("utf-8"))
        except Exception as exc:
            logger.exception("Failed rendering annotated overlay video for %s/%s", match_id, job_id)
            raise HTTPException(
                status_code=500,
                detail=f"Failed rendering annotated overlay video: {exc}",
            )

        manifest_path = out_dir / "pipeline_manifest.json"
        if manifest_path.is_file() and overlay_path.is_file():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
                arts = [
                    a
                    for a in manifest_data.get("artifacts", [])
                    if a.get("relative_path") != "annotated_overlay.mp4"
                ]
                arts.append(
                    {
                        "artifact_type": "annotated_video",
                        "stage": "render_overlay",
                        "relative_path": "annotated_overlay.mp4",
                        "size_bytes": int(overlay_path.stat().st_size),
                        "sha256": compute_sha256(overlay_path),
                        "row_count": None,
                        "columns": None,
                        "schema_valid": True,
                        "schema_error": None,
                    }
                )
                manifest_data["artifacts"] = arts
                # Atomic: identity code fingerprints this file (D21 semantic digest) and must never read a torn copy.
                atomic_write(manifest_path, json.dumps(manifest_data, indent=2).encode("utf-8"))
            except Exception as exc:
                logger.warning("Failed updating pipeline_manifest.json with annotated_overlay.mp4: %s", exc)

    return {
        "ok": True,
        "generated": True,
        "match_id": match_id,
        "job_id": job_id,
        "message": "Generated annotated_overlay.mp4 with canonical identity mappings.",
        "annotated_video": _build_annotated_video_info(match_id, job_id, out_dir),
    }


@router.get("/matches/{match_id}/jobs/{job_id}/annotated-video/download")
def download_job_annotated_video(match_id: str, job_id: str):
    store = get_local_store()
    try:
        store.get_match(match_id)
        store.get_job(job_id, match_id=match_id)
        out_dir = store.get_job_output_dir(match_id, job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)

    overlay_path = out_dir / "annotated_overlay.mp4"
    if not overlay_path.is_file() or overlay_path.stat().st_size == 0:
        raise HTTPException(
            status_code=404,
            detail=f"Annotated overlay video has not been generated for job {job_id}.",
        )
    return FileResponse(
        str(overlay_path),
        media_type="video/mp4",
        filename=f"{match_id}_{job_id}_annotated_overlay.mp4",
    )


@router.get("/matches/{match_id}/outputs")
def list_match_outputs(match_id: str):
    store = get_local_store()
    try:
        store.get_match(match_id)
        jobs = [j for j in store.list_match_jobs(match_id) if j.get("pipeline_id") != "input_analysis"]
        items: List[Dict[str, Any]] = []
        for j in jobs:
            j_id = j["job_id"]
            manifest = store.get_job_output_manifest(match_id, j_id)
            metrics = store.get_job_tracking_metrics(match_id, j_id)
            out_dir = store.get_job_output_dir(match_id, j_id)
            video_info = _build_annotated_video_info(match_id, j_id, out_dir)
            items.append(
                {
                    "job_id": j_id,
                    "pipeline_id": j.get("pipeline_id"),
                    "pipeline_name": j.get("pipeline_name"),
                    "status": j.get("status"),
                    "created_at": j.get("created_at"),
                    "completed_at": j.get("completed_at"),
                    "has_manifest": manifest is not None,
                    "has_tracking_metrics": metrics is not None,
                    "has_annotated_video": video_info["available"],
                    "annotated_video": video_info,
                    "artifact_count": len((manifest or {}).get("artifacts", [])),
                    "summary": (metrics or {}).get("summary"),
                    "execution": (metrics or {}).get("execution"),
                }
            )
        return {"match_id": match_id, "outputs": items}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs")
def get_match_jobs(match_id: str):
    try:
        return get_local_store().list_match_jobs(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/jobs/{job_id}")
def get_job_detail(job_id: str):
    try:
        return get_local_store().get_job(job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/events")
def get_job_events(match_id: str, job_id: str):
    try:
        return get_local_store().get_job_events(match_id, job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Match Input Intelligence & Pre-Processing Endpoints (Prompt 04)
# ---------------------------------------------------------------------------

@router.post("/matches/{match_id}/input-analysis")
def trigger_match_input_analysis(
    match_id: str, payload: Optional[InputAnalysisRequest] = None
):
    from src.preprocessing import SamplingConfig, get_input_runner

    req = payload or InputAnalysisRequest()
    cfg = SamplingConfig(
        max_sampled_frames=req.max_sampled_frames,
        max_preview_width=req.max_preview_width,
    )
    runner = get_input_runner()
    try:
        if req.sync:
            res = runner.submit_and_wait(match_id, sampling_config=cfg)
            return {
                **res["submission"],
                "analysis": res["analysis"],
            }
        submission, _fut = runner.submit_analysis(match_id, sampling_config=cfg)
        return submission
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/input-analysis")
def get_match_input_analysis_overview(match_id: str):
    store = get_local_store()
    try:
        store.get_match(match_id)
        latest_ptr = store.get_latest_preprocessing_summary(match_id)
        latest_bundle = None
        if latest_ptr and latest_ptr.get("latest_analysis_id"):
            latest_bundle = store.get_preprocessing_run(
                match_id, latest_ptr["latest_analysis_id"]
            )
        runs = store.list_preprocessing_runs(match_id)
        all_jobs = store.list_match_jobs(match_id)
        input_jobs = [
            j
            for j in all_jobs
            if j.get("pipeline_id") == "input_analysis"
        ]
        for j in input_jobs:
            try:
                j["events"] = store.get_job_events(match_id, j["job_id"])
            except Exception:
                j["events"] = []
        return {
            "match_id": match_id,
            "latest": latest_bundle,
            "runs": runs,
            "jobs": input_jobs,
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/input-analysis/{analysis_id}")
def get_match_input_analysis_run(match_id: str, analysis_id: str):
    try:
        return get_local_store().get_preprocessing_run(match_id, analysis_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/input-analysis/{analysis_id}/asset/{asset_path:path}")
def get_match_input_analysis_asset(match_id: str, analysis_id: str, asset_path: str):
    try:
        resolved = get_local_store().get_preprocessing_asset_path(
            match_id, analysis_id, asset_path
        )
        if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            raise HTTPException(
                status_code=403,
                detail="Only preview image artifacts can be streamed here.",
            )
        return FileResponse(str(resolved), media_type="image/jpeg")
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Analysis Workspace & Tracklets Endpoints (Honest Empty / Unavailable State)
# ---------------------------------------------------------------------------

def _locate_match_outputs(match_id: str) -> tuple[Optional[Path], Optional[Path]]:
    store = get_local_store()
    outputs_root = store.safe_resolve(Path("matches") / match_id / "outputs")
    if not outputs_root.is_dir():
        return None, None
    # Check flat outputs root or job subdirectories
    candidates = [outputs_root] + sorted(
        [d for d in outputs_root.iterdir() if d.is_dir()],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    tracks_jsonl = None
    players_parquet = None
    for d in candidates:
        tj = d / "player_tracks.jsonl"
        pp = d / "players.parquet"
        pq = d / "stage_9_final.parquet"
        if tracks_jsonl is None and tj.is_file():
            tracks_jsonl = tj
        if players_parquet is None and pp.is_file():
            players_parquet = pp
        elif players_parquet is None and pq.is_file():
            players_parquet = pq
    return tracks_jsonl, players_parquet


@router.get("/matches/{match_id}/analysis")
def get_match_analysis(match_id: str, job_id: Optional[str] = Query(None)):
    store = get_local_store()
    try:
        match_data = store.get_match_enriched(match_id)
        jobs = store.list_match_jobs(match_id)
        reviews = store.list_reviews(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)

    completed_job = None
    if job_id:
        completed_job = next(
            (j for j in jobs if j.get("job_id") == job_id),
            None,
        )
        if completed_job is None:
            raise HTTPException(
                status_code=404,
                detail=f"Job {job_id} not found for match {match_id}.",
            )
    else:
        completed_job = next(
            (
                j
                for j in jobs
                if j.get("status") == "completed" and j.get("pipeline_id") != "input_analysis"
            ),
            None,
        )
    tracks_jsonl, players_parquet = _locate_match_outputs(match_id)
    if completed_job:
        j_out = store.get_job_output_dir(match_id, completed_job["job_id"])
        cand_s9 = j_out / "stage_9_final.parquet"
        if cand_s9.is_file():
            players_parquet = cand_s9

    if not completed_job and not tracks_jsonl and not players_parquet:
        raise HTTPException(
            status_code=404,
            detail=f"No analysis results are available for match {match_id}. Run CV processing first.",
        )

    tracking_metrics = (
        store.get_job_tracking_metrics(match_id, completed_job["job_id"])
        if completed_job
        else None
    )
    manifest = (
        store.get_job_output_manifest(match_id, completed_job["job_id"])
        if completed_job
        else None
    )

    total_detections = 0
    persistent_tracks = 0
    valid_embeddings = 0
    skipped_distant = 0
    mean_length_fr = 0.0

    if tracking_metrics:
        det_m = tracking_metrics.get("detection") or {}
        reid_m = tracking_metrics.get("reid_swin6") or {}
        sum_m = tracking_metrics.get("summary") or {}
        total_detections = int(det_m.get("stage_2_nms_kept_detections") or det_m.get("stage_1_total_detections") or 0)
        persistent_tracks = int(sum_m.get("final_track_count") or 0)
        valid_embeddings = int(reid_m.get("valid_embeddings") or 0)
        skipped_distant = int(reid_m.get("invalid_or_skipped") or 0)
        mean_length_fr = float(sum_m.get("final_mean_track_length_frames") or 0.0)
    elif players_parquet and players_parquet.is_file():
        try:
            df = pd.read_parquet(players_parquet)
            total_detections = len(df)
            persistent_tracks = int(df["track_id"].nunique()) if "track_id" in df else 0
            if "embedding_quality" in df:
                valid_embeddings = int((df["embedding_quality"] == "HIGH").sum())
                skipped_distant = int((df["embedding_quality"] == "LOW").sum())
            if "track_id" in df:
                lengths = df.groupby("track_id").size()
                mean_length_fr = float(lengths.mean()) if len(lengths) > 0 else 0.0
        except Exception as exc:
            logger.warning(f"Failed parsing parquet metrics: {exc}")

    confirmed_count = sum(1 for r in reviews if r.get("action") in {"confirm", "manual_assign"})
    fps_val = match_data.get("video_fps") or 30.0
    valid_pct = (
        (tracking_metrics.get("reid_swin6") or {}).get("coverage_pct")
        if tracking_metrics
        else (round(valid_embeddings / max(total_detections, 1) * 100, 2) if total_detections > 0 else 0.0)
    )

    completed_job_out_dir = (
        store.get_job_output_dir(match_id, completed_job["job_id"])
        if completed_job
        else None
    )
    identity_initialized = bool(
        completed_job_out_dir is not None
        and (completed_job_out_dir / "identity" / "tracklets_index.json").is_file()
    )
    lineage_available = False
    if completed_job_out_dir is not None:
        from src.exp_det_track.postprocess.lineage import load_job_lineage
        lineage_available = bool(load_job_lineage(completed_job_out_dir).get("lineage_available", False))

    canonical_summary: Dict[str, Any] = {
        "total_tracklets": persistent_tracks,
        "eligible_tracklets": persistent_tracks,
        "verified_mapped_tracklets": 0,
        "unassigned_tracklets": persistent_tracks,
        "pending_identity_review_tracklets": persistent_tracks,
        "candidate_available_tracklets": 0,
        "rejected_tracklets": 0,
        "deferred_tracklets": 0,
        "unknown_tracklets": 0,
        "reassigned_tracklets": 0,
        "unresolved_tracklets": persistent_tracks,
        "unique_verified_canonical_players": 0,
        "verified_tracklet_coverage": 0.0,
        "verified_tracklet_coverage_pct": 0.0,
        "tracklets_per_canonical_player": 0.0,
    }
    if completed_job and identity_initialized:
        from src.identity import build_canonical_player_mapping_workspace, get_job_decision_state_map

        canonical_ws = build_canonical_player_mapping_workspace(
            match_id, completed_job["job_id"], store=store
        )
        canonical_summary = canonical_ws["summary"]
        confirmed_count = int(canonical_summary.get("verified_mapped_tracklets") or 0)
        dec_map = get_job_decision_state_map(match_id, completed_job["job_id"], store=store)
        lifecycle_completed_count = sum(
            1
            for d in dec_map.values()
            if d.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED", "UNKNOWN", "REJECTED"}
        )
    else:
        lifecycle_completed_count = confirmed_count

    runtime_checkpoints: Optional[Dict[str, Any]] = None
    if completed_job_out_dir is not None:
        eff_cfg_path = completed_job_out_dir / "effective_config.json"
        eff_cfg_data: Dict[str, Any] = {}
        if eff_cfg_path.is_file():
            try:
                eff_cfg_data = json.loads(eff_cfg_path.read_text(encoding="utf-8"))
            except Exception:
                eff_cfg_data = {}
        src_meta = eff_cfg_data if eff_cfg_data else (manifest or {})
        if src_meta:
            runtime_checkpoints = {
                "detector_backend": eff_cfg_data.get("detector_backend"),
                "detector_model_path": src_meta.get("detector_model_path"),
                "detector_sha256": src_meta.get("detector_sha256"),
                "reid_backend": src_meta.get("reid_backend"),
                "reid_model_path": src_meta.get("reid_model_path"),
                "reid_sha256": src_meta.get("reid_sha256"),
                "tracker_backend": src_meta.get("tracker_backend"),
                "hardware_profile": src_meta.get("hardware_profile"),
            }

    return {
        "match_id": match_id,
        "job_id": completed_job["job_id"] if completed_job else None,
        "pipeline_used": completed_job["pipeline_name"] if completed_job else "SportsAlgo CV Pipeline",
        "identity_initialized": identity_initialized,
        "lineage_available": lineage_available,
        "runtime_checkpoints": runtime_checkpoints,
        "total_detections": total_detections,
        "total_frames": match_data.get("video_frames") or 0,
        "fps": fps_val,
        "total_tracklets": persistent_tracks,
        "persistent_tracks_count": persistent_tracks,
        "valid_embeddings_count": valid_embeddings,
        "skipped_low_res_crops_count": skipped_distant,
        "valid_embeddings_pct": valid_pct or 0.0,
        "mean_track_length_frames": round(mean_length_fr, 1),
        "mean_track_length_seconds": round(mean_length_fr / max(float(fps_val), 1.0), 2),
        "team_a_name": match_data["team_a"],
        "team_b_name": match_data["team_b"],
        "reviews": {
            "confirmed": confirmed_count,
            "pending": max(0, persistent_tracks - confirmed_count),
            "lifecycle_completed": lifecycle_completed_count,
        },
        "canonical_summary": canonical_summary,
        "tracking_metrics": tracking_metrics,
        "manifest": manifest,
        "annotated_video": _build_annotated_video_info(
            match_id,
            completed_job["job_id"] if completed_job else None,
            completed_job_out_dir,
        ),
        "scientific_integrity": {
            "ground_truth_labels_available": False,
            "accuracy_metrics": "NOT_COMPUTED (BLOCKED_NO_VERIFIED_GROUND_TRUTH)",
            "hallucination_prevention_mode": "STRICT_ZERO_HALLUCINATION",
            "global_reconciliation_mode": "SHADOW_MODE",
        },
    }


@router.get("/matches/{match_id}/tracklets")
def list_match_tracklets(
    match_id: str,
    job_id: Optional[str] = Query(None),
    team: Optional[str] = Query(None),
    lifecycle_state: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    assigned_status: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    from src.identity import list_enriched_tracklets_for_job, resolve_latest_cv_job

    store = get_local_store()
    try:
        store.get_match(match_id)
        reviews = store.list_reviews(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)

    target_job_id = job_id
    if not target_job_id:
        latest_cv = resolve_latest_cv_job(match_id, store=store)
        target_job_id = latest_cv["job_id"] if latest_cv else None

    if target_job_id:
        try:
            store.get_job(target_job_id, match_id=match_id)
        except StorageError as exc:
            raise _handle_storage_error(exc)
        enriched = list_enriched_tracklets_for_job(match_id, target_job_id, store=store)
        if enriched.get("initialized"):
            items = enriched.get("tracklets", [])
            filtered = []
            for t in items:
                t_team = t.get("confirmed_team_name") or t.get("candidate_team")
                if team and team not in {"ALL", "All", "all"} and t_team != team:
                    continue
                if lifecycle_state and lifecycle_state not in {"ALL", "All", "all"}:
                    if t.get("lifecycle_state") != lifecycle_state:
                        continue
                if review_status and review_status not in {"ALL", "All", "all"}:
                    hr = t.get("human_review_status")
                    lc = t.get("lifecycle_state")
                    # Support exact action match, lifecycle fallback, or mark_unknown<->unresolved alias
                    alias_ok = (
                        (review_status in {"mark_unknown", "unresolved"} and hr in {"mark_unknown", "unresolved"})
                        or (hr == review_status)
                        or (lc == review_status)
                    )
                    if not alias_ok:
                        continue
                if assigned_status and assigned_status not in {"ALL", "All", "all"}:
                    is_assigned = t.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED"} and bool(
                        t.get("assigned_player_id") or t.get("canonical_player_id")
                    )
                    if assigned_status == "unassigned" and is_assigned:
                        continue
                    if assigned_status == "assigned" and not is_assigned:
                        continue
                filtered.append(t)
            return {
                "match_id": match_id,
                "job_id": target_job_id,
                "initialized": True,
                "lineage_available": bool(enriched.get("lineage_available", False)),
                "evidence_available": bool(enriched.get("evidence_available", False)),
                "evidence_status": enriched.get("evidence_status", "NOT_INITIALIZED"),
                "evidence_error": enriched.get("evidence_error"),
                "identity_manifest_available": bool(enriched.get("identity_manifest_available", False)),
                "staleness": enriched.get("staleness"),
                "manifest": enriched.get("manifest"),
                "audit_history": enriched.get("audit_history", []),
                "total": len(filtered),
                "limit": limit,
                "offset": offset,
                "tracklets": filtered[offset : offset + limit],
            }
        # CV job exists cleanly, but identity artifacts have not been generated yet
        return {
            "match_id": match_id,
            "job_id": target_job_id,
            "initialized": False,
            "lineage_available": bool(enriched.get("lineage_available", False)),
            "evidence_available": False,
            "evidence_status": enriched.get("evidence_status", "NOT_INITIALIZED"),
            "evidence_error": enriched.get("evidence_error"),
            "identity_manifest_available": False,
            "staleness": None,
            "manifest": None,
            "audit_history": [],
            "total": 0,
            "limit": limit,
            "offset": offset,
            "tracklets": [],
        }

    # D4: a job-scoped review record only applies to its own job; unscoped (pre-Phase 6) records keep the old behaviour.
    reviews_map = {}
    for r in sorted(reviews, key=lambda r: r.get("job_id") is not None):
        if r.get("job_id") in (None, target_job_id):
            reviews_map[r["track_id"]] = r
    tracks_jsonl, _ = _locate_match_outputs(match_id)

    tracklets: List[Dict[str, Any]] = []
    if tracks_jsonl and tracks_jsonl.is_file():
        try:
            with open(tracks_jsonl, "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        t_data = json.loads(line)
                        t_id = t_data.get("track_id")
                        rev = reviews_map.get(t_id)
                        t_data["match_id"] = match_id
                        t_data["human_review_status"] = rev["action"] if rev else "pending"
                        t_data["review_status"] = rev["action"] if rev else "pending"
                        t_data["confirmed_player_name"] = rev["assigned_player_name"] if rev else None
                        t_data["reviewer_notes"] = rev["notes"] if rev else None
                        tracklets.append(t_data)
        except Exception as exc:
            logger.warning(f"Error parsing tracklets {tracks_jsonl}: {exc}")

    filtered = []
    for t in tracklets:
        if team and team not in {"ALL", "All", "all"} and t.get("candidate_team") != team and t.get("team_candidate") != team:
            continue
        if review_status and review_status not in {"ALL", "All", "all"} and t.get("review_status") != review_status:
            continue
        filtered.append(t)

    return {
        "match_id": match_id,
        "job_id": target_job_id,
        "initialized": False,
        "lineage_available": False,
        "staleness": None,
        "manifest": None,
        "audit_history": [],
        "total": len(filtered),
        "limit": limit,
        "offset": offset,
        "tracklets": filtered[offset : offset + limit],
    }


@router.get("/matches/{match_id}/tracklets/{track_id}")
def get_tracklet_detail(match_id: str, track_id: int, job_id: Optional[str] = Query(None)):
    from src.identity import list_enriched_tracklets_for_job, resolve_latest_cv_job

    store = get_local_store()
    try:
        store.get_match(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)

    target_job_id = job_id
    if not target_job_id:
        latest_cv = resolve_latest_cv_job(match_id, store=store)
        target_job_id = latest_cv["job_id"] if latest_cv else None

    if target_job_id:
        try:
            store.get_job(target_job_id, match_id=match_id)
        except StorageError as exc:
            raise _handle_storage_error(exc)
        enriched = list_enriched_tracklets_for_job(match_id, target_job_id, store=store)
        if enriched.get("initialized"):
            item = next((t for t in enriched.get("tracklets", []) if t.get("track_id") == track_id), None)
            if not item:
                raise HTTPException(
                    status_code=404,
                    detail=f"Tracklet #{track_id} not found in match {match_id} job {target_job_id}",
                )
            return item

    tracks_resp = list_match_tracklets(match_id, job_id=job_id, limit=500)
    item = next((t for t in tracks_resp["tracklets"] if t.get("track_id") == track_id), None)
    if not item:
        raise HTTPException(
            status_code=404,
            detail=f"Tracklet #{track_id} not found in match {match_id}",
        )
    return item


@router.get("/matches/{match_id}/jobs/{job_id}/lineage")
def get_job_lineage(match_id: str, job_id: str):
    from src.exp_det_track.postprocess.lineage import load_job_lineage

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        out_dir = store.get_job_output_dir(match_id, job_id)
        return {
            "match_id": match_id,
            "job_id": job_id,
            **load_job_lineage(out_dir),
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Prompt 06: Roster Management, Reference Index, Candidate Generation & Analytics
# ---------------------------------------------------------------------------

@router.get("/matches/{match_id}/roster")
def get_match_roster(match_id: str):
    """Read-only roster (D18, Phase 8C): never creates team records, roster.json or operator knowledge and never marks
    preprocessing stale. Default Team A / Team B are returned in memory until ``POST /roster/initialize`` (or any
    roster write) persists them; ``initialized`` tells clients which."""
    from src.identity import RosterManager

    store = get_local_store()
    try:
        manifest = RosterManager(store).read_roster(match_id)
        teams_dir = store.safe_resolve(Path("matches") / store.validate_identifier(match_id, "match_id") / "roster"
                                       / "teams")
        initialized = teams_dir.is_dir() and any(teams_dir.glob("*.json"))
        return {**manifest.model_dump(mode="json"), "initialized": initialized, "read_only": True}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/roster/initialize")
def initialize_match_roster(match_id: str):
    """Explicit roster initialisation (D18): persists the default Team A / Team B records if none exist and syncs
    roster.json / operator knowledge. Idempotent; the only roster route besides team/player writes that writes."""
    from src.identity import RosterManager

    try:
        return {**RosterManager(get_local_store()).ensure_default_teams(match_id).model_dump(mode="json"),
                "initialized": True}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/teams")
def list_match_teams(match_id: str):
    """Read-only (D18): uses ``read_roster``."""
    from src.identity import RosterManager

    try:
        return [t.model_dump(mode="json") for t in RosterManager(get_local_store()).read_roster(match_id).teams]
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/teams")
def create_match_team(match_id: str, payload: TeamCreateRequest):
    from src.identity import RosterManager

    try:
        rec = RosterManager(get_local_store()).create_team(
            match_id,
            team_name=payload.team_name,
            side=payload.side,
            kit_info=payload.kit_info,
            reference_asset_ids=payload.reference_asset_ids,
        )
        return rec.model_dump(mode="json")
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.put("/matches/{match_id}/teams/{team_id}")
def update_match_team(match_id: str, team_id: str, payload: TeamUpdateRequest):
    from src.identity import RosterManager

    try:
        rec = RosterManager(get_local_store()).update_team(
            match_id,
            team_id,
            team_name=payload.team_name,
            side=payload.side,
            kit_info=payload.kit_info,
            reference_asset_ids=payload.reference_asset_ids,
        )
        return rec.model_dump(mode="json")
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/players")
def list_match_players(
    match_id: str,
    team_id: Optional[str] = Query(None),
    include_archived: bool = Query(False),
):
    from src.identity import RosterManager

    try:
        players = RosterManager(get_local_store()).read_roster(match_id).players   # read-only (D18)
        if team_id:
            players = [p for p in players if p.team_id == team_id]
        if not include_archived:
            players = [p for p in players if p.status == "active"]
        return [p.model_dump(mode="json") for p in players]
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/players")
def create_match_player(match_id: str, payload: PlayerCreateRequest):
    from src.identity import RosterManager

    try:
        return RosterManager(get_local_store()).create_player(
            match_id,
            team_id=payload.team_id,
            player_name=payload.player_name,
            jersey_number=payload.jersey_number,
            position=payload.position,
            reference_asset_ids=payload.reference_asset_ids,
            notes=payload.notes,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.put("/matches/{match_id}/players/{player_id}")
def update_match_player(match_id: str, player_id: str, payload: PlayerUpdateRequest):
    from src.identity import RosterManager

    try:
        return RosterManager(get_local_store()).update_player(
            match_id,
            player_id,
            team_id=payload.team_id,
            player_name=payload.player_name,
            jersey_number=payload.jersey_number,
            position=payload.position,
            reference_asset_ids=payload.reference_asset_ids,
            notes=payload.notes,
            status=payload.status,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/players/{player_id}/references")
def associate_player_reference(match_id: str, player_id: str, payload: PlayerReferenceAssocRequest):
    from src.identity import RosterManager

    try:
        return RosterManager(get_local_store()).associate_reference(
            match_id, player_id, payload.asset_id
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.delete("/matches/{match_id}/players/{player_id}")
def archive_match_player(match_id: str, player_id: str):
    from src.identity import RosterManager

    try:
        return RosterManager(get_local_store()).archive_player(match_id, player_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


SYNC_IDENTITY_ENV = "SPORTSALGO_ALLOW_SYNC_IDENTITY"


def _require_sync_identity_allowed() -> None:
    """Phase 3D: ``sync: true`` runs identity work inside the request; production must use background jobs.
    Honoured only when SPORTSALGO_ALLOW_SYNC_IDENTITY=1 (development / tests; enabled by tests/conftest.py)."""
    if os.environ.get(SYNC_IDENTITY_ENV, "").strip().lower() not in {"1", "true", "yes"}:
        raise HTTPException(
            status_code=403,
            detail=(f"Synchronous identity execution is disabled; it requires {SYNC_IDENTITY_ENV}=1 "
                    "(development/testing). Submit without 'sync' to run it as a background job."),
        )


@router.post("/matches/{match_id}/identity/generate")
def generate_match_identity(match_id: str, payload: Optional[IdentityGenerateRequest] = None):
    """Submit identity evidence generation.

    Default: validate cheaply, persist an ``identity_generation`` job and return HTTP 202 with its ID and
    ``status_url``; a background worker process does the work (identical requests reuse the active job; an
    identical completed job returns 200). ``sync: true`` runs the legacy synchronous path and returns its result.
    """
    store = get_local_store()
    req = payload or IdentityGenerateRequest()
    if not req.sync:
        from src.identity import generation_jobs

        try:
            code, body = generation_jobs.submit(
                store, match_id,
                generation_jobs.IdentityGenerationConfig(**req.model_dump(exclude={"sync"})),
                enqueue=generation_jobs.get_identity_generation_runner().enqueue,
            )
        except StorageError as exc:
            raise _handle_storage_error(exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse(status_code=code, content=body)
    _require_sync_identity_allowed()
    return _generate_match_identity_sync(match_id, store, req)


@router.get("/matches/{match_id}/identity/jobs")
def list_identity_generation_jobs(match_id: str):
    """Read-only list of persistent identity-generation jobs for a match."""
    from src.identity import generation_jobs

    store = get_local_store()
    try:
        store.get_match(match_id)
        return {"match_id": match_id, "jobs": generation_jobs.list_jobs(store, match_id)}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/jobs/{identity_job_id}")
def get_identity_generation_job(match_id: str, identity_job_id: str):
    """Read-only status, progress events, execution/attempt info and (when completed) the result summary."""
    from src.identity import generation_jobs

    store = get_local_store()
    try:
        store.get_match(match_id)
        return generation_jobs.job_status(store, match_id, identity_job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


def _generate_match_identity_sync(match_id: str, store, req: "IdentityGenerateRequest"):
    from src.identity import resolve_latest_cv_job, run_identity_generation

    try:
        store.get_match(match_id)
        target_job_id = req.job_id
        if not target_job_id:
            latest = resolve_latest_cv_job(match_id, store=store)
            if not latest:
                raise HTTPException(
                    status_code=400,
                    detail="No completed CV job with stage_9_final.parquet found for this match. Run CV processing first.",
                )
            target_job_id = latest["job_id"]
        if not _identity_generation_lock.acquire(blocking=False):
            raise HTTPException(status_code=409, detail="Identity generation is already running.")
        try:
            return run_identity_generation(
                match_id,
                target_job_id,
                store=store,
                extract_crops=req.extract_crops,
                max_crops_per_track=req.max_crops_per_track,
                min_appearance_similarity=req.min_appearance_similarity,
            )
        finally:
            _identity_generation_lock.release()
    except StorageError as exc:
        raise _handle_storage_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/matches/{match_id}/jobs/{job_id}/identity")
def get_job_identity_overview(match_id: str, job_id: str):
    from src.identity import list_enriched_tracklets_for_job

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        out_dir = store.get_job_output_dir(match_id, job_id)
        ref_man_path = out_dir / "identity" / "reference_index" / "manifest.json"
        cand_sum_path = out_dir / "identity" / "player_candidates" / "candidates_summary.json"
        enriched = list_enriched_tracklets_for_job(match_id, job_id, store=store)
        return {
            **enriched,
            "reference_index": json.loads(ref_man_path.read_text(encoding="utf-8")) if ref_man_path.is_file() else None,
            "candidates_summary": json.loads(cand_sum_path.read_text(encoding="utf-8")) if cand_sum_path.is_file() else None,
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/context-snapshots")
def get_context_snapshots(match_id: str, job_id: str):
    from src.identity.evidence_access import load_evidence

    try:
        manifest, stale = load_evidence(get_local_store(), match_id, job_id, "context")
        response = {"match_id": match_id, "job_id": job_id, "initialized": manifest is not None, "is_stale": stale}
        if manifest is None:
            return {**response, "total": 0, "snapshots": []}
        data = manifest.model_dump(mode="json")
        for item in data["snapshots"]:
            path = item["relative_path"]
            item["url"] = f"/api/media/matches/{match_id}/outputs/{job_id}/{path}" if path and not stale else None
        return {**response, **data, "total": manifest.successful_snapshots}
    except StorageError as exc:
        raise _handle_storage_error(exc)


def _paged_evidence(match_id, job_id, kind, offset, limit, tracklet_id: Optional[str] = None):
    from src.identity.evidence_access import load_evidence

    store = get_local_store()
    track_filter = tracklet_id if isinstance(tracklet_id, str) and tracklet_id else None
    try:
        if track_filter:
            store.validate_identifier(track_filter, "tracklet_id")
        manifest, stale = load_evidence(store, match_id, job_id, kind)
        response = {"match_id": match_id, "job_id": job_id, "initialized": manifest is not None,
                    "is_stale": stale, "offset": offset, "limit": limit}
        key = "tracklets" if kind == "samples" else "pages"
        if manifest is None:
            return {**response, "total": 0, key: []}
        items = getattr(manifest, key)
        if track_filter and kind == "samples":
            items = [entry for entry in items if entry.tracklet_id == track_filter]
        result = []
        for entry in items[offset:offset + limit]:
            item = entry.model_dump(mode="json")
            prefix = f"/api/matches/{match_id}/jobs/{job_id}/identity/crop/"
            if kind == "samples":
                for sample in item["samples"]:
                    sample["url"] = prefix + sample["crop_relative_path"] if not stale else None
            else:
                item["url"] = prefix + item["relative_path"] if not stale else None
            result.append(item)
        return {**response, **manifest.model_dump(mode="json", exclude={key}), "total": len(items), key: result}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/evidence-samples")
def get_evidence_samples(
    match_id: str,
    job_id: str,
    offset: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    tracklet_id: Optional[str] = Query(None),
):
    return _paged_evidence(match_id, job_id, "samples", offset, limit, tracklet_id=tracklet_id)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/evidence-contact-sheets")
def get_evidence_contact_sheets(match_id: str, job_id: str, offset: int = Query(0, ge=0),
                                limit: int = Query(20, ge=1, le=100)):
    return _paged_evidence(match_id, job_id, "contacts", offset, limit)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/crop/{crop_rel_path:path}")
def serve_tracklet_crop(match_id: str, job_id: str, crop_rel_path: str):
    from src.identity.evidence_access import managed_image, managed_image_kind, validate_image_path

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        validate_image_path(crop_rel_path)
        relative = f"identity/{crop_rel_path}"
        kind = managed_image_kind(relative)
        if kind:
            resolved = managed_image(store, match_id, job_id, kind, relative)
        else:
            resolved = store.resolve_job_output_artifact(match_id, job_id, relative)
            if not resolved.is_relative_to(store.get_job_output_dir(match_id, job_id).resolve() / "identity"):
                raise StorageValidationError("Crop escapes the identity output directory.")
        return FileResponse(str(resolved))
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity-memory")
def get_identity_memory(match_id: str):
    from src.identity.player_memory import PlayerIdentityMemory

    try:
        return PlayerIdentityMemory(match_id, store=get_local_store()).get_memory_summary()
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity-memory/players/{player_id}")
def get_player_identity_memory(match_id: str, player_id: str):
    from src.identity.player_memory import PlayerIdentityMemory

    try:
        return PlayerIdentityMemory(match_id, store=get_local_store()).get_memory_summary(player_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/jobs/{job_id}/identity/reconciliation")
def run_job_shadow_reconciliation(
    match_id: str,
    job_id: str,
    payload: Optional[ReconciliationRunRequest] = None,
):
    from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService

    """Submit shadow reconciliation (both POST routes; the ``/run`` alias delegates here).

    Default: cheap validation + structural prerequisite checks, persist an ``irj_`` reconciliation job, return
    HTTP 202 with ``reconciliation_job_id`` and ``status_url`` (identical active job reused; identical completed job
    with a still-present run returns 200). Missing or unusable prerequisites -> 409 with an explicit code.
    ``sync: true`` runs the legacy synchronous path and returns its body.
    """
    req = payload or ReconciliationRunRequest()
    if req.reconciliation_mode not in {"CAUSAL", "RETROSPECTIVE"}:
        raise HTTPException(
            status_code=400,
            detail="reconciliation_mode must be 'CAUSAL' or 'RETROSPECTIVE'. Automatic reconciliation cannot be enabled via API.",
        )

    store = get_local_store()
    if not req.sync:
        from src.identity import generation_jobs, reconciliation_jobs

        try:
            code, body = reconciliation_jobs.submit(
                store, match_id, job_id,
                reconciliation_jobs.ReconciliationJobRequest(**req.model_dump(exclude={"sync"})),
                enqueue=generation_jobs.get_identity_generation_runner().enqueue,
            )
        except StorageError as exc:
            raise _handle_storage_error(exc)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return JSONResponse(status_code=code, content=body)
    _require_sync_identity_allowed()
    try:
        target_ids = None
        if req.tracklet_id:
            store.validate_identifier(req.tracklet_id, "tracklet_id")
            target_ids = [req.tracklet_id]
        cfg = ReconciliationConfig(
            reconciliation_mode=req.reconciliation_mode,  # type: ignore[arg-type]
            as_of_timestamp=req.as_of_timestamp,
            max_short_window_seconds=req.max_short_window_seconds,
            top_k=req.top_k,
            target_tracklet_ids=target_ids,
            force_rebuild=req.force_rebuild,
        )
        res = ShadowReconciliationService(match_id, store=store).generate_tracklet_candidates(job_id, config=cfg)
        return {
            "ok": True,
            "idempotent_reuse": res["idempotent_reuse"],
            "manifest": res["manifest"],
            "run_metrics": res["run_metrics"],
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


class GroupingProposalRequest(BaseModel):
    mode: str = "UNASSISTED"
    profile: str = "CONSERVATIVE"
    configuration: Optional[Dict[str, Any]] = None
    reconciliation_run_id: Optional[str] = None
    sync: bool = False
    # Phase 8A (additive; defaults = appearance-only baseline)
    cue_profile: str = "LEGACY_APPEARANCE_ONLY"
    cue_weights: Optional[Dict[str, Any]] = None
    historical_retrieval: Optional[Dict[str, Any]] = None


@router.post("/matches/{match_id}/jobs/{job_id}/identity/grouping-proposals")
def submit_grouping_proposals(match_id: str, job_id: str, payload: Optional[GroupingProposalRequest] = None):
    """Phase 7B: submit a shadow-mode automatic grouping proposal job (``ipg_``, CPU lane).

    202 with ``grouping_job_id`` / ``status_url`` (poll ``GET /identity/jobs/{id}``); 200 when an identical completed
    job's run is still CURRENT. Proposals are machine suggestions only: nothing here writes review history, canonical
    identities, memory or galleries. ``sync: true`` (development/tests only) computes and publishes in the request.
    """
    from src.identity import generation_jobs, grouping_jobs
    from src.identity.grouping import GroupingConfig, GroupingProposalService

    req = payload or GroupingProposalRequest()
    try:
        job_req = grouping_jobs.GroupingJobRequest(
            mode=req.mode, profile=req.profile, reconciliation_run_id=req.reconciliation_run_id,
            configuration=GroupingConfig(**req.configuration) if req.configuration else None,
            cue_profile=req.cue_profile, cue_weights=req.cue_weights, historical_retrieval=req.historical_retrieval)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    store = get_local_store()
    try:
        if not req.sync:
            code, body = grouping_jobs.submit(store, match_id, job_id, job_req,
                                              enqueue=generation_jobs.get_identity_generation_runner().enqueue)
            return JSONResponse(status_code=code, content=body)
        _require_sync_identity_allowed()
        result = GroupingProposalService(match_id, store=store).generate(
            job_id, mode=job_req.mode, config=job_req.config(), reconciliation_run_id=job_req.reconciliation_run_id)
        return {"ok": True, **result}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/grouping-proposals/runs")
def list_grouping_proposal_runs(match_id: str, job_id: str):
    """Read-only: every persisted proposal run of the job with integrity and freshness (CURRENT / STALE)."""
    from src.identity.grouping import GroupingProposalService

    try:
        return {"match_id": match_id, "job_id": job_id,
                "runs": GroupingProposalService(match_id, store=get_local_store()).list_runs(job_id)}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}")
def get_grouping_proposal_run(match_id: str, proposal_run_id: str):
    """Read-only: run provenance, configuration, summary, unresolved-tracklet counts and freshness."""
    from src.identity.grouping import GroupingProposalService

    try:
        return GroupingProposalService(match_id, store=get_local_store()).get_run(proposal_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}/groups")
def list_grouping_proposal_groups(match_id: str, proposal_run_id: str, status: Optional[str] = Query(None),
                                  limit: int = Query(200, ge=1, le=2000), offset: int = Query(0, ge=0)):
    """Read-only: proposed groups (machine suggestions; ``effective_status`` is STALE when the run is stale)."""
    from src.identity.grouping import GroupingProposalService

    try:
        return GroupingProposalService(match_id, store=get_local_store()).list_groups(
            proposal_run_id, status=status, limit=limit, offset=offset)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}/relationships")
def list_grouping_proposal_relationships(match_id: str, proposal_run_id: str, tracklet_id: Optional[str] = Query(None),
                                         decision: Optional[str] = Query(None),
                                         retrieval_path: Optional[str] = Query(None),
                                         limit: int = Query(200, ge=1, le=5000), offset: int = Query(0, ge=0)):
    """Read-only (Phase 8A): relationship decisions, reasons, competitors and, in multi-cue / historical runs, the
    cue-level breakdown (availability, reliability, missing reasons, fusion terms) and RECENT/HISTORICAL path."""
    from src.identity.grouping import GroupingProposalService

    try:
        return GroupingProposalService(match_id, store=get_local_store()).list_relationships(
            proposal_run_id, tracklet_id=tracklet_id, decision=decision, retrieval_path=retrieval_path,
            limit=limit, offset=offset)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/tracklet-quality")
def get_tracklet_quality_diagnostics(match_id: str, job_id: str, status: Optional[str] = Query(None)):
    """Read-only (Phase 8A): non-destructive tracklet quality diagnostics (UNCALIBRATED_HEURISTIC flags; an appearance
    change is never declared an identity switch). Computed on request; nothing is written."""
    from src.identity.grouping import compute_tracklet_quality

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        result = compute_tracklet_quality(store, match_id, job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    rows = result["tracklets"]
    counts: Dict[str, int] = {}
    for q in rows.values():
        counts[q["status"]] = counts.get(q["status"], 0) + 1
    if status:
        rows = {k: v for k, v in rows.items() if v["status"] == status}
    return {"match_id": match_id, "job_id": job_id, "parameter_status": "UNCALIBRATED_HEURISTIC",
            "status_counts": dict(sorted(counts.items())), "evidence_problem": result["evidence_problem"],
            "tracklets": rows}


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}/groups/{group_id}")
def get_grouping_proposal_group(match_id: str, proposal_run_id: str, group_id: str):
    """Read-only: one group with ordered members, gaps, supporting and competing relationships and warnings."""
    from src.identity.grouping import GroupingProposalService

    try:
        return GroupingProposalService(match_id, store=get_local_store()).get_group(proposal_run_id, group_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Phase 8B: automated match-processing workflows and RAW / PROPOSED / CANONICAL video outputs
# ---------------------------------------------------------------------------
def _workflow_error(exc: Exception) -> HTTPException:
    from src.identity.workflows import WorkflowPreflightError

    if isinstance(exc, WorkflowPreflightError):
        return HTTPException(status_code=409, detail={"code": "WORKFLOW_PREFLIGHT_BLOCKED", "preflight": exc.report})
    return _handle_storage_error(exc)


@router.get("/matches/{match_id}/workflows/preflight")
def workflow_preflight(match_id: str, source_job_id: Optional[str] = Query(None),
                       processing_profile: str = Query("APPEARANCE_ONLY"),
                       detector_model_path: Optional[str] = Query(None)):
    """Read-only readiness diagnostics (source video, models, storage, encoder, source-job compatibility)."""
    from src.identity.workflows import CvSettings, WorkflowRequest, preflight

    try:
        req = WorkflowRequest(source_job_id=source_job_id, processing_profile=processing_profile,
                              cv=CvSettings(detector_model_path=detector_model_path))
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        return preflight(get_local_store(), match_id, req)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/workflows")
def start_match_workflow(match_id: str, payload: Dict[str, Any] = Body(default={})):
    """Start (or reuse) an automated workflow: fresh CV from the uploaded video when ``source_job_id`` is omitted, or
    downstream identity processing from that completed CV job. 202 CREATED/DEDUPLICATED/RESUMED, 200
    REUSED_COMPLETED, 409 with the preflight report when blocked. Never creates identity events."""
    from src.identity.workflows import WorkflowRequest, submit_workflow

    try:
        req = WorkflowRequest.model_validate(payload or {})
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        code, body = submit_workflow(get_local_store(), match_id, req)
    except StorageError as exc:
        raise _workflow_error(exc)
    return JSONResponse(status_code=code, content=body)


@router.get("/matches/{match_id}/workflows")
def list_match_workflows(match_id: str):
    from src.identity.workflows import list_workflows, status_view

    store = get_local_store()
    try:
        store.get_match(match_id)
        return {"match_id": match_id, "workflows": [status_view(store, w) for w in list_workflows(store, match_id)]}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/workflows/{workflow_id}")
def get_match_workflow(match_id: str, workflow_id: str):
    """Read-only: stages, child jobs and their progress, durations, failure and retry eligibility, outputs."""
    from src.identity.workflows import read_workflow, status_view

    store = get_local_store()
    try:
        return status_view(store, read_workflow(store, match_id, workflow_id))
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/workflows/{workflow_id}/retry")
def retry_match_workflow(match_id: str, workflow_id: str):
    from src.identity.workflows import retry_workflow

    try:
        return retry_workflow(get_local_store(), match_id, workflow_id)
    except StorageError as exc:
        raise _workflow_error(exc)


@router.post("/matches/{match_id}/workflows/{workflow_id}/cancel")
def cancel_match_workflow(match_id: str, workflow_id: str):
    from src.identity.workflows import cancel_workflow

    try:
        return cancel_workflow(get_local_store(), match_id, workflow_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/videos")
def list_job_video_outputs(match_id: str, job_id: str):
    """Read-only: RAW / PROPOSED / CANONICAL outputs of a CV job with provenance summary and freshness."""
    from src.identity.video_outputs import encoder_status, list_outputs

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        return {"match_id": match_id, "job_id": job_id, "encoder": encoder_status(),
                "videos": list_outputs(store, match_id, job_id)}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/jobs/{job_id}/videos")
def request_job_video_output(match_id: str, job_id: str, payload: Dict[str, Any] = Body(...)):
    """Submit a background render (``irv_`` job, render lane) for RAW, PROPOSED (needs proposal_run_id) or CANONICAL."""
    from src.identity import generation_jobs
    from src.identity.video_outputs import RenderRequest, submit

    try:
        req = RenderRequest.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    try:
        code, body = submit(get_local_store(), match_id, job_id, req,
                            enqueue=generation_jobs.get_identity_generation_runner().enqueue)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return JSONResponse(status_code=code, content=body)


@router.get("/matches/{match_id}/jobs/{job_id}/videos/{render_id}")
def get_job_video_output(match_id: str, job_id: str, render_id: str):
    from src.identity.video_outputs import load_render, render_freshness

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        provenance = load_render(store, match_id, job_id, render_id)
        return {**provenance, "freshness": render_freshness(store, match_id, job_id, provenance),
                "download_url": f"/api/matches/{match_id}/jobs/{job_id}/videos/{render_id}/download"}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.api_route("/matches/{match_id}/jobs/{job_id}/videos/{render_id}/download", methods=["GET", "HEAD"])
def download_job_video_output(match_id: str, job_id: str, render_id: str):
    """Streams a published, checksum-verified output by ID only (no client-supplied paths)."""
    from src.identity.video_outputs import video_path

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        path = video_path(store, match_id, job_id, render_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return FileResponse(str(path), media_type="video/mp4", filename=f"{match_id}_{job_id}_{render_id}.mp4")


@router.get("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/status")
def get_job_reconciliation_status(
    match_id: str,
    job_id: str,
    run_id: Optional[str] = Query(None),
):
    from src.identity.reconciliation import ShadowReconciliationService

    try:
        return ShadowReconciliationService(match_id, store=get_local_store()).get_reconciliation_status(
            job_id, run_id=run_id
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/candidates")
def list_job_reconciliation_candidates(
    match_id: str,
    job_id: str,
    run_id: Optional[str] = Query(None),
    tracklet_id: Optional[str] = Query(None),
    candidate_type: Optional[str] = Query(None),
    review_status: Optional[str] = Query(None),
    eligible_only: Optional[bool] = Query(None),
    has_conflict: Optional[bool] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    from src.identity.reconciliation import ShadowReconciliationService

    store = get_local_store()
    try:
        if tracklet_id:
            store.validate_identifier(tracklet_id, "tracklet_id")
        return ShadowReconciliationService(match_id, store=store).get_reconciliation_candidates(
            job_id,
            run_id=run_id,
            tracklet_id=tracklet_id,
            candidate_type=candidate_type,
            review_status=review_status,
            eligible_only=eligible_only,
            has_conflict=has_conflict,
            limit=limit,
            offset=offset,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/candidates/{candidate_id}")
def get_job_reconciliation_candidate_detail(
    match_id: str,
    job_id: str,
    candidate_id: str,
    run_id: Optional[str] = Query(None),
):
    from src.identity.reconciliation import ShadowReconciliationService

    try:
        return ShadowReconciliationService(match_id, store=get_local_store()).get_reconciliation_candidate_detail(
            job_id, candidate_id, run_id=run_id
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/runs")
def list_job_reconciliation_runs(match_id: str, job_id: str):
    from src.identity.reconciliation import ShadowReconciliationService

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        svc = ShadowReconciliationService(match_id, store=store)
        runs_dir = svc.root / "runs"
        runs: List[Dict[str, Any]] = []
        if runs_dir.is_dir():
            for entry in sorted(runs_dir.iterdir(), key=lambda p: p.name, reverse=True):
                if not entry.is_dir():
                    continue
                man_path = entry / "manifest.json"
                if not man_path.is_file():
                    continue
                try:
                    man = json.loads(man_path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if man.get("job_id") != job_id:
                    continue
                try:
                    st = svc.get_reconciliation_status(job_id, run_id=man["reconciliation_run_id"])
                    runs.append(st)
                except StorageError:
                    runs.append(man)
        return {"match_id": match_id, "job_id": job_id, "runs": runs}
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Prompt 07: Independent Blind Ground-Truth Annotation Endpoints
# (Strictly isolated from Prompt 05/06 candidate predictions)
# ---------------------------------------------------------------------------


@router.post("/matches/{match_id}/jobs/{job_id}/ground-truth/datasets")
def create_ground_truth_dataset(match_id: str, job_id: str, req: GroundTruthDatasetCreateRequest):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).create_dataset(
            job_id,
            annotator_id=req.annotator_id,
            dataset_split=req.dataset_split,
            double_annotation_enabled=req.double_annotation_enabled,
            notes=req.notes,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets")
def list_ground_truth_datasets(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity.ground_truth import GroundTruthAnnotationService

    clean_job = job_id if isinstance(job_id, str) and job_id.strip() else None
    try:
        datasets = GroundTruthAnnotationService(match_id, store=get_local_store()).list_datasets(job_id=clean_job)
        return {"match_id": match_id, "job_id": clean_job, "datasets": datasets}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets/{dataset_id}")
def get_ground_truth_dataset(match_id: str, dataset_id: str):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).get_dataset(dataset_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/ground-truth/datasets/{dataset_id}/identities")
def create_ground_truth_identity(match_id: str, dataset_id: str, req: GroundTruthIdentityCreateRequest):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).create_identity(
            dataset_id,
            annotator_id=req.annotator_id,
            gt_identity_key=req.gt_identity_key,
            roster_player_id=req.roster_player_id,
            display_label=req.display_label,
            jersey_number=req.jersey_number,
            team_id=req.team_id,
            supporting_reference_info=req.supporting_reference_info,
            annotation_notes=req.annotation_notes,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets/{dataset_id}/tracklets")
def list_ground_truth_tracklets(
    match_id: str,
    dataset_id: str,
    annotation_status: Optional[str] = Query(None),
    gt_identity_key: Optional[str] = Query(None),
    adjudication_status: Optional[str] = Query(None),
    tracklet_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    from src.identity.ground_truth import GroundTruthAnnotationService

    clean_ann = annotation_status if isinstance(annotation_status, str) and annotation_status.strip() else None
    clean_gt = gt_identity_key if isinstance(gt_identity_key, str) and gt_identity_key.strip() else None
    clean_adj = adjudication_status if isinstance(adjudication_status, str) and adjudication_status.strip() else None
    clean_trk = tracklet_id if isinstance(tracklet_id, str) and tracklet_id.strip() else None
    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).get_annotation_queue(
            dataset_id,
            annotation_status=clean_ann,
            gt_identity_key=clean_gt,
            adjudication_status=clean_adj,
            tracklet_id=clean_trk,
            limit=limit,
            offset=offset,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets/{dataset_id}/tracklets/{tracklet_id}")
def get_ground_truth_tracklet_detail(match_id: str, dataset_id: str, tracklet_id: str):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).get_tracklet_detail_blind(
            dataset_id, tracklet_id
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/ground-truth/datasets/{dataset_id}/tracklets/{tracklet_id}/annotate")
def annotate_ground_truth_tracklet(
    match_id: str, dataset_id: str, tracklet_id: str, req: GroundTruthAnnotateRequest
):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).annotate_tracklet(
            dataset_id,
            tracklet_id,
            annotator_id=req.annotator_id,
            label_status=req.label_status,
            gt_identity_key=req.gt_identity_key,
            roster_player_id=req.roster_player_id,
            annotation_confidence=req.annotation_confidence,
            annotation_note=req.annotation_note,
            condition_tags=req.condition_tags,
            evidence_refs=req.evidence_refs,
            change_reason=req.change_reason,
            adjudicate=req.adjudicate,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets/{dataset_id}/events")
def list_ground_truth_events(match_id: str, dataset_id: str):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        events = GroundTruthAnnotationService(match_id, store=get_local_store()).get_annotation_events(dataset_id)
        return {"match_id": match_id, "dataset_id": dataset_id, "events": events}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/ground-truth/datasets/{dataset_id}/completeness")
def get_ground_truth_completeness(match_id: str, dataset_id: str):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).get_completeness_summary(dataset_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/ground-truth/datasets/{dataset_id}/freeze")
def freeze_ground_truth_dataset(match_id: str, dataset_id: str, req: GroundTruthFreezeRequest):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).freeze_dataset(
            dataset_id,
            annotator_id=req.annotator_id,
            freeze_note=req.freeze_note,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/ground-truth/datasets/{dataset_id}/new-revision")
def create_ground_truth_revision(match_id: str, dataset_id: str, req: GroundTruthNewRevisionRequest):
    from src.identity.ground_truth import GroundTruthAnnotationService

    try:
        return GroundTruthAnnotationService(match_id, store=get_local_store()).create_new_revision(
            dataset_id,
            annotator_id=req.annotator_id,
            reason=req.reason,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Prompt 07: Quantitative Player Re-ID Evaluation Endpoints
# ---------------------------------------------------------------------------


@router.post("/matches/{match_id}/evaluation/runs")
def run_reid_evaluation(match_id: str, req: ReIDEvaluationRunRequest):
    from src.identity.evaluation import ReIDEvaluationService

    try:
        return ReIDEvaluationService(match_id, store=get_local_store()).run_evaluation(
            dataset_id=req.dataset_id,
            reconciliation_run_id=req.reconciliation_run_id,
            job_id=req.job_id,
            force_rebuild=req.force_rebuild,
            notes=req.notes,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/evaluation/runs")
def list_reid_evaluations(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity.evaluation import ReIDEvaluationService

    clean_job = job_id if isinstance(job_id, str) and job_id.strip() else None
    try:
        runs = ReIDEvaluationService(match_id, store=get_local_store()).list_evaluations(job_id=clean_job)
        return {"match_id": match_id, "job_id": clean_job, "runs": runs}
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/evaluation/runs/{eval_run_id}")
def get_reid_evaluation(match_id: str, eval_run_id: str):
    from src.identity.evaluation import ReIDEvaluationService

    try:
        return ReIDEvaluationService(match_id, store=get_local_store()).get_evaluation(eval_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/evaluation/runs/{eval_run_id}/queries")
def list_reid_evaluation_queries(
    match_id: str,
    eval_run_id: str,
    gap_bucket: Optional[str] = Query(None),
    verdict: Optional[str] = Query(None),
    tracklet_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    from src.identity.evaluation import ReIDEvaluationService

    clean_bucket = gap_bucket if isinstance(gap_bucket, str) and gap_bucket.strip() else None
    clean_verdict = verdict if isinstance(verdict, str) and verdict.strip() else None
    clean_trk = tracklet_id if isinstance(tracklet_id, str) and tracklet_id.strip() else None
    try:
        return ReIDEvaluationService(match_id, store=get_local_store()).get_evaluation_queries(
            eval_run_id,
            gap_bucket=clean_bucket,
            verdict=clean_verdict,
            tracklet_id=clean_trk,
            limit=limit,
            offset=offset,
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/evaluation/runs/{eval_run_id}/export")
def export_reid_evaluation_report(
    match_id: str,
    eval_run_id: str,
    format: str = Query("json"),
):
    from src.identity.evaluation import ReIDEvaluationService

    clean_fmt = format if isinstance(format, str) and format.strip() else "json"
    try:
        res = ReIDEvaluationService(match_id, store=get_local_store()).export_evaluation_report(
            eval_run_id, export_format=clean_fmt
        )
        if res["format"] == "json":
            return res["data"]
        return Response(
            content=res["content"],
            media_type=res["content_type"],
            headers={"Content-Disposition": f'attachment; filename="{res["filename"]}"'},
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/reviews/history")
def get_review_audit_history(
    match_id: str,
    job_id: Optional[str] = Query(None),
    track_id: Optional[int] = Query(None),
):
    from src.identity import list_review_audit_history

    try:
        return list_review_audit_history(
            match_id, job_id=job_id, track_id=track_id, store=get_local_store()
        )
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/summary")
def get_match_identity_summary(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity import build_identity_workspace_summary

    try:
        return build_identity_workspace_summary(match_id, job_id=job_id, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/canonical-players")
def get_match_canonical_players(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity import build_canonical_player_mapping_workspace, resolve_latest_cv_job

    store = get_local_store()
    try:
        store.get_match(match_id)
        target_job_id = job_id
        if not target_job_id:
            latest = resolve_latest_cv_job(match_id, store=store)
            target_job_id = latest["job_id"] if latest else None
        return build_canonical_player_mapping_workspace(match_id, target_job_id, store=store)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/canonical-players")
def get_job_canonical_players(match_id: str, job_id: str):
    from src.identity import build_canonical_player_mapping_workspace

    try:
        return build_canonical_player_mapping_workspace(match_id, job_id, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/tracklet-associations")
def list_job_tracklet_associations(match_id: str, job_id: str):
    from src.identity import list_tracklet_associations_for_job

    try:
        return list_tracklet_associations_for_job(match_id, job_id, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/unassigned-tracklets")
def list_job_unassigned_tracklets(
    match_id: str,
    job_id: str,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    return list_match_tracklets(
        match_id,
        assigned_status="unassigned",
        job_id=job_id,
        limit=limit,
        offset=offset,
    )


@router.post("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/run", deprecated=True,
             description="Deprecated alias (D9) of POST /matches/{match_id}/jobs/{job_id}/identity/reconciliation.")
def run_job_shadow_reconciliation_alias(
    match_id: str,
    job_id: str,
    payload: Optional[ReconciliationRunRequest] = None,
):
    return run_job_shadow_reconciliation(match_id, job_id, payload=payload)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/reconciliation/runs/{run_id}")
def get_job_reconciliation_run_detail(match_id: str, job_id: str, run_id: str):
    from src.identity.reconciliation import ShadowReconciliationService

    try:
        svc = ShadowReconciliationService(match_id, store=get_local_store())
        status_doc = svc.get_reconciliation_status(job_id, run_id=run_id)
        cands_doc = svc.get_reconciliation_candidates(job_id, run_id=run_id, limit=200, offset=0)
        return {
            **status_doc,
            "candidates_total": cands_doc.get("total", 0),
            "exclusions_total": len(cands_doc.get("exclusions") or []),
            "candidates_preview": cands_doc.get("candidates", [])[:25],
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/player/{player_id}")
def get_job_canonical_player_detail(match_id: str, job_id: str, player_id: str):
    from src.identity import get_canonical_player_detail

    try:
        return get_canonical_player_detail(match_id, job_id, player_id, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/identity/player/{player_id}/reappearances")
def get_job_canonical_player_reappearances(match_id: str, job_id: str, player_id: str):
    from src.identity import get_canonical_player_detail

    try:
        detail = get_canonical_player_detail(match_id, job_id, player_id, store=get_local_store())
        card = detail["player"]
        reapps = detail["reappearances"]
        gaps_15_20s = [
            g
            for g in reapps
            if not g.get("overlaps") and g.get("gap_seconds") is not None and 15.0 <= float(g["gap_seconds"]) <= 20.0
        ]
        return {
            "match_id": match_id,
            "job_id": job_id,
            "player_id": player_id,
            "player_name": card["player_name"],
            "associated_tracklets": card["associated_tracklets"],
            "reappearances": reapps,
            "gaps_15_20s": gaps_15_20s,
            "reconciliation_run_id": (detail.get("reconciliation_summary") or {}).get("reconciliation_run_id"),
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/players/associations")
def get_match_player_associations(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity import get_player_tracklet_associations, resolve_latest_cv_job

    store = get_local_store()
    try:
        store.get_match(match_id)
        target_job_id = job_id
        if not target_job_id:
            latest = resolve_latest_cv_job(match_id, store=store)
            target_job_id = latest["job_id"] if latest else None
        if not target_job_id:
            return {"match_id": match_id, "job_id": None, "associations": {}}
        return {
            "match_id": match_id,
            "job_id": target_job_id,
            "associations": get_player_tracklet_associations(match_id, target_job_id, store=store),
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/player-analytics")
def get_match_player_analytics(match_id: str, job_id: Optional[str] = Query(None)):
    from src.identity import compute_player_analytics, resolve_latest_cv_job

    store = get_local_store()
    try:
        store.get_match(match_id)
        target_job_id = job_id
        if not target_job_id:
            latest = resolve_latest_cv_job(match_id, store=store)
            target_job_id = latest["job_id"] if latest else None
        if not target_job_id:
            raise HTTPException(
                status_code=404,
                detail=f"No completed CV job found for match '{match_id}'.",
            )
        return compute_player_analytics(match_id, target_job_id, store=store)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Human Identity Review Endpoints
# ---------------------------------------------------------------------------

@router.get("/matches/{match_id}/reviews")
def list_human_reviews(match_id: str):
    try:
        return get_local_store().list_reviews(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


def _review_eligible_jobs(store, match_id: str) -> List[str]:
    """Completed CV jobs of the match with an initialised tracklet index (targets of identity reviews)."""
    out = []
    for job in store.list_match_jobs(match_id):
        if job.get("status") != "completed" or job.get("pipeline_id") == "input_analysis":
            continue
        if (store.get_job_output_dir(match_id, job["job_id"]) / "identity" / "tracklets_index.json").is_file():
            out.append(job["job_id"])
    return sorted(out)


@router.post("/matches/{match_id}/reviews")
def record_human_review(match_id: str, payload: HumanReviewRequest):
    """Legacy per-tracklet review (Phase 6: same event-first write path as /identity/events).

    D8 compatibility policy when ``job_id`` is omitted: exactly one eligible CV job -> that job, with the warning
    ``JOB_ID_INFERRED_SINGLE_ELIGIBLE_JOB``; several eligible jobs -> HTTP 422 ``JOB_ID_REQUIRED`` (never an arbitrary
    or "latest" job); no eligible job -> the pre-CV match-level record only, flagged ``identity_decision_recorded:
    false`` with the warning ``JOB_ID_OMITTED_NO_CV_JOB``.
    """
    from src.identity import submit_identity_decision

    store = get_local_store()
    warnings: List[str] = []
    try:
        store.get_match(match_id)
        target_job_id = payload.job_id
        if not target_job_id:
            eligible = _review_eligible_jobs(store, match_id)
            if len(eligible) == 1:
                target_job_id = eligible[0]
                warnings.append("JOB_ID_INFERRED_SINGLE_ELIGIBLE_JOB")
            elif len(eligible) > 1:
                raise HTTPException(status_code=422, detail={
                    "code": "JOB_ID_REQUIRED", "committed": False, "eligible_job_ids": eligible,
                    "message": "This match has several CV jobs with tracklets; job_id is required (D8)."})
            else:
                warnings.append("JOB_ID_OMITTED_NO_CV_JOB")

        if target_job_id:
            decision = submit_identity_decision(
                match_id,
                job_id=target_job_id,
                track_id=payload.track_id,
                action=payload.action,
                player_id=payload.assigned_player_id,
                candidate_id=payload.candidate_id,
                reviewer=payload.reviewer,
                notes=payload.notes,
                acknowledge_overlap=payload.acknowledge_overlap,
                idempotency_key=payload.idempotency_key,
                store=store,
            )
            return {
                "ok": True,
                "review_id": decision["review_id"],
                "job_id": target_job_id,
                "track_id": decision["track_id"],
                "tracklet_id": decision["tracklet_id"],
                "action": decision["action"],
                "lifecycle_state": decision["lifecycle_state"],
                "decision": decision["lifecycle_state"],
                "assigned_player_id": decision.get("assigned_player_id"),
                "assigned_player": decision.get("assigned_player_name"),
                "identity_memory": decision.get("identity_memory"),
                "previous_decision_id": decision.get("previous_decision_id"),
                "message": f"Recorded {decision['lifecycle_state']} for {decision['tracklet_id']}.",
                # Phase 6 additive fields
                "identity_decision_recorded": True,
                "warnings": warnings,
                "commit_status": decision.get("commit_status"),
                "idempotent_replay": decision.get("idempotent_replay"),
                "canonical_identity": decision.get("canonical_identity"),
                "canonical_validation": decision.get("canonical_validation"),
                "projection_status": decision.get("projection_status"),
                "projection_recovery_required": decision.get("projection_recovery_required"),
                "projections": decision.get("projections"),
                "projection_errors": decision.get("projection_errors"),
            }

        # Pre-CV review API compatibility (Prompt 03): a match-level record only. It names no CV job or tracklet, so
        # it is not an identity decision and is not written to the identity audit (D8: never guess a job).
        rec = store.save_review(
            match_id,
            track_id=payload.track_id,
            action=payload.action,
            candidate_id=payload.candidate_id,
            assigned_player_id=payload.assigned_player_id,
            assigned_player_name=payload.assigned_player_name,
            confidence=payload.confidence,
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
        return {
            "ok": True,
            "review_id": rec.review_id,
            "track_id": rec.track_id,
            "action": rec.action,
            "decision": rec.action,
            "assigned_player": rec.assigned_player_name,
            "message": f"Review action '{rec.action}' recorded for tracklet #{rec.track_id}.",
            "identity_decision_recorded": False,
            "warnings": warnings,
        }
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Phase 6: Canonical identity events (event-first) and side-effect-free canonical reads
# ---------------------------------------------------------------------------
class IdentityRecoveryRequest(BaseModel):
    action: str = Field(..., description="rebuild_projections or quarantine_torn_audit_tail")
    reviewer: str = Field(..., min_length=1, max_length=120)
    expected_audit_sha256: Optional[str] = Field(None, min_length=64, max_length=64)


@router.post("/matches/{match_id}/identity/events")
def submit_canonical_identity_event(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Append one authoritative identity event (link_tracklets, cannot_link_tracklets, assign_identity_to_roster,
    merge_identities, split_identity, revoke) and publish the derived projections.

    201: committed now. 200: idempotent replay of an already committed event (same idempotency key and payload).
    4xx: refused, nothing committed (``detail.code``). ``projection_status=RECOVERY_REQUIRED`` in a 2xx response means
    the event IS committed and a derived projection still has to be rebuilt (retry or POST /identity/recovery).
    """
    from src.identity.identity_transactions import IdentityEventSubmission, submit_identity_event

    try:
        submission = IdentityEventSubmission.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "INVALID_REQUEST", "committed": False, "message": "Invalid identity event request.",
            "errors": json.loads(exc.json(include_url=False))})
    try:
        code, body = submit_identity_event(match_id, submission, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return JSONResponse(status_code=code, content=body)


def _canonical_projection_payload(projection: Dict[str, Any]) -> Dict[str, Any]:
    content = projection.get("content") or {}
    return {"status": projection.get("status"), "source": projection.get("source"),
            "persisted_status": projection.get("persisted_status"), "revision": projection.get("revision"),
            "initialized": projection.get("persisted_status") == "READY",
            "last_event_id": content.get("last_event_id"), "event_count": content.get("event_count"),
            "history_status": content.get("history_status"),
            "event_log_sha256": (content.get("dependencies") or {}).get("event_log_sha256")}


def _identity_list_row(record: Dict[str, Any], players: Dict[str, Any]) -> Dict[str, Any]:
    from src.identity.canonical_store import display_label

    player = players.get(record.get("roster_player_id"))
    return {
        "canonical_identity_id": record["canonical_identity_id"],
        "display_player_number": record["display_player_number"],
        "state": record["state"], "trusted": record.get("trusted"),
        "display_label": display_label(record["state"], record["display_player_number"],
                                       player_name=player.player_name if player else None,
                                       jersey_number=player.jersey_number if player else None),
        "roster_player_id": record.get("roster_player_id"),
        "roster_player_name": player.player_name if player else None,
        "member_count": len(record["members"]),
        "members": [{k: m[k] for k in ("job_id", "tracklet_id", "source_track_id")} for m in record["members"]],
        "source_job_ids": sorted({m["job_id"] for m in record["members"]}),
        "conflict_count": len(record["conflicts"]),
        "conflict_types": sorted({c["type"] for c in record["conflicts"]}),
        "aliases": record.get("aliases", []),
        "allocating_event_id": record.get("allocating_event_id"),
    }


def _canonical_read(match_id: str):
    from src.identity.canonical_store import CanonicalIdentityStore
    from src.identity.roster_manager import RosterManager

    store = get_local_store()
    projection = CanonicalIdentityStore(match_id, store=store).current()
    players = {p.player_id: p for p in RosterManager(store).read_roster(match_id).players}
    return store, projection, players


@router.get("/matches/{match_id}/canonical-identities")
def list_canonical_identities(
    match_id: str,
    state: Optional[str] = Query(None, description="PROVISIONAL, VERIFIED, AMBIGUOUS, or RETIRED/SUPERSEDED for "
                                                   "inactive allocations; comma-separated"),
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    """Persistent canonical identities of the match (side-effect free: never builds, migrates or writes)."""
    try:
        _, projection, players = _canonical_read(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    content = projection["content"]
    wanted = {s.strip().upper() for s in state.split(",")} if state else None
    allowed = {"PROVISIONAL", "VERIFIED", "AMBIGUOUS", "RETIRED", "SUPERSEDED"}
    if wanted and not wanted <= allowed:
        raise HTTPException(status_code=422, detail={"code": "INVALID_STATE_FILTER", "allowed": sorted(allowed)})
    rows = [_identity_list_row(r, players) for r in content["identities"] if not wanted or r["state"] in wanted]
    if wanted and wanted & {"RETIRED", "SUPERSEDED"}:
        rows.extend({"canonical_identity_id": a["canonical_identity_id"],
                     "display_player_number": a["display_player_number"], "state": a["status"], "trusted": False,
                     "superseded_by_canonical_identity_id": a["superseded_by_canonical_identity_id"],
                     "retired_by_event_id": a["retired_by_event_id"], "allocating_event_id": a["allocating_event_id"],
                     "member_count": 0, "members": []}
                    for a in content["allocations"] if a["status"] in wanted)
        rows.sort(key=lambda r: r["display_player_number"])
    return {
        "match_id": match_id, "projection": _canonical_projection_payload(projection),
        "state_filter": sorted(wanted) if wanted else None,
        "total": len(rows), "limit": limit, "offset": offset, "identities": rows[offset: offset + limit],
        "summary": content["summary"], "unresolved_tracklets": content["summary"]["unresolved_tracklets"],
    }


@router.get("/matches/{match_id}/canonical-identities/{canonical_identity_id}")
def get_canonical_identity(match_id: str, canonical_identity_id: str):
    """One canonical identity with members, genuine gaps, supporting events and conflicts. An absorbed (merged)
    identity resolves to its survivor (``resolved_from_alias``); a retired one is reported, never reused."""
    from src.identity.identity_events import read_identity_events

    try:
        store, projection, players = _canonical_read(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    content = projection["content"]
    allocations = {a["canonical_identity_id"]: a for a in content["allocations"]}
    if canonical_identity_id not in allocations:
        raise HTTPException(status_code=404, detail={"code": "CANONICAL_IDENTITY_NOT_FOUND",
                                                     "canonical_identity_id": canonical_identity_id})
    chain = [canonical_identity_id]
    while allocations[chain[-1]]["status"] == "SUPERSEDED":
        chain.append(allocations[chain[-1]]["superseded_by_canonical_identity_id"])
    by_cid = {r["canonical_identity_id"]: r for r in content["identities"]}
    record = by_cid.get(chain[-1])
    base = {"match_id": match_id, "requested_canonical_identity_id": canonical_identity_id,
            "resolved_canonical_identity_id": chain[-1] if record else None,
            "resolved_from_alias": len(chain) > 1, "alias_chain": chain,
            "allocation": allocations[canonical_identity_id],
            "projection": _canonical_projection_payload(projection)}
    if record is None:
        return {**base, "allocation_status": allocations[chain[-1]]["status"], "identity": None}
    event_ids = set(record["supporting_event_ids"]) | {record.get("allocating_event_id")}
    for conflict in record["conflicts"]:
        event_ids |= set(conflict.get("conflicting_event_ids") or []) | set(conflict.get("supporting_event_ids") or [])
    events = [e.model_dump(mode="json") for e in read_identity_events(store, match_id).events if e.event_id in event_ids]
    player = players.get(record.get("roster_player_id"))
    return {
        **base, "allocation_status": "ACTIVE",
        "identity": {**_identity_list_row(record, players), "members": record["members"],
                     "member_details": record["member_details"], "segment_gaps": record["segment_gaps"],
                     "conflicts": record["conflicts"], "warnings": record["warnings"],
                     "temporal_validation_status": record["temporal_validation_status"],
                     "relationships": record["relationships"], "supporting_event_ids": record["supporting_event_ids"],
                     "bound_roster_player_ids": record["bound_roster_player_ids"], "history": record["history"],
                     "roster_binding": ({"player_id": player.player_id, "player_name": player.player_name,
                                         "jersey_number": player.jersey_number, "team_id": player.team_id}
                                        if player else None)},
        "events": events,
    }


@router.get("/matches/{match_id}/jobs/{job_id}/tracklets/{tracklet_id}/canonical")
def get_tracklet_canonical_identity(match_id: str, job_id: str, tracklet_id: str):
    """Canonical identity of one job-scoped tracklet (``trk_0015`` or ``15``), or its explicit unresolved state."""
    from src.identity.canonical_store import display_label
    from src.identity.tracklet_layer import make_tracklet_id

    try:
        store, projection, players = _canonical_read(match_id)
        store.get_job(job_id, match_id=match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    tid = make_tracklet_id(int(tracklet_id)) if tracklet_id.isdigit() else tracklet_id
    content = projection["content"]
    row = next((r for r in (content["tracklets"].get(job_id) or []) if r["tracklet_id"] == tid), None)
    if row is None:
        raise HTTPException(status_code=404, detail={"code": "TRACKLET_NOT_FOUND", "job_id": job_id,
                                                     "tracklet_id": tid})
    record = next((r for r in content["identities"] if r["canonical_identity_id"] == row["canonical_identity_id"]),
                  None) if row.get("canonical_identity_id") else None
    player = players.get(row.get("roster_player_id"))
    return {
        "match_id": match_id, "job_id": job_id, "tracklet_id": tid, "source_track_id": row["source_track_id"],
        "state": row["state"], "canonical_identity_id": row.get("canonical_identity_id"),
        "display_player_number": row.get("display_player_number"), "roster_player_id": row.get("roster_player_id"),
        "display_label": display_label(row["state"], row.get("display_player_number"),
                                       player_name=player.player_name if player else None,
                                       jersey_number=player.jersey_number if player else None,
                                       track_id=row["source_track_id"]),
        "review_lifecycle_state": row.get("review_lifecycle_state"),
        "identity": _identity_list_row(record, players) if record else None,
        "projection": _canonical_projection_payload(projection),
    }


@router.get("/matches/{match_id}/identity/projection-status")
def get_identity_projection_status(match_id: str, include_memory: bool = Query(True)):
    """Read-only: authoritative log integrity and whether each derived projection includes its whole history."""
    from src.identity.identity_transactions import identity_projection_status

    try:
        return identity_projection_status(get_local_store(), match_id, include_memory=include_memory)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/identity/recovery")
def recover_identity_state(match_id: str, payload: IdentityRecoveryRequest):
    """Explicit recovery: ``rebuild_projections`` (also initialises the canonical projection of a match) or
    ``quarantine_torn_audit_tail`` (preserve and remove an incomplete, never-committed final record)."""
    from src.identity.identity_transactions import recover_match_identity

    try:
        return recover_match_identity(get_local_store(), match_id, action=payload.action, reviewer=payload.reviewer,
                                      expected_audit_sha256=payload.expected_audit_sha256)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/verified-references")
def get_verified_references(match_id: str):
    try:
        return get_local_store().list_verified_references(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------
# Safe Media File Retrieval Endpoint (Restricted to Configured Local Store)
# ---------------------------------------------------------------------------

@router.get("/media/{file_path:path}")
def serve_media_file(file_path: str):
    from src.identity.evidence_access import managed_image, managed_image_kind

    store = get_local_store()
    try:
        resolved = store.safe_resolve(file_path)
        canonical = resolved.relative_to(store.root.resolve()).parts
        for parts in (tuple(file_path.replace("\\", "/").split("/")), canonical):
            if len(parts) >= 6 and parts[0] == "matches" and parts[2] == "outputs":
                relative = "/".join(parts[4:])
                kind = managed_image_kind(relative)
                if kind:
                    resolved = managed_image(store, parts[1], parts[3], kind, relative)
                    break
    except StorageError as exc:
        raise _handle_storage_error(exc)

    if not resolved.exists() or not resolved.is_file():
        raise HTTPException(status_code=404, detail="Media file not found")

    if resolved.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise HTTPException(status_code=403, detail="Only media files may be streamed via /media.")

    return FileResponse(str(resolved))


# ---------------------------------------------------------------------------
# Phase 8C: match overview, video discovery, group-level Human Review, timelines and evidence views
# ---------------------------------------------------------------------------
def _validation_errors(exc: Exception) -> Any:
    if isinstance(exc, ValidationError):
        return json.loads(exc.json(include_url=False))
    return str(exc)[:2000]


@router.get("/matches/{match_id}/overview")
def get_match_overview(match_id: str, job_id: Optional[str] = Query(None),
                       proposal_run_id: Optional[str] = Query(None),
                       include_video_freshness: bool = Query(True)):
    """Read-only match identity dashboard: workflow, tracklets, machine proposals (non-authoritative), canonical
    identities (human-authorised), review progress, projection consistency, videos and evaluation status."""
    from src.identity.match_overview import match_overview

    try:
        return match_overview(get_local_store(), match_id, job_id=job_id, proposal_run_id=proposal_run_id,
                              include_video_freshness=include_video_freshness)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/videos")
def get_match_videos(match_id: str, job_id: Optional[str] = Query(None), include_freshness: bool = Query(True)):
    """Read-only: source video plus every registered RAW / PROPOSED / CANONICAL output with current vs historical."""
    from src.identity.match_overview import match_videos

    try:
        return match_videos(get_local_store(), match_id, job_id=job_id, with_freshness=include_freshness)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.api_route("/matches/{match_id}/source-video", methods=["GET", "HEAD"])
def stream_source_video(match_id: str):
    """The match's registered source video only (no client paths). Supports HTTP byte ranges (206 / 416) and streams
    from disk without loading the file into memory."""
    store = get_local_store()
    try:
        store.get_match(match_id)
        meta = store.get_video_metadata(match_id)
        path = store.get_match_video_abs_path(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    if meta is None or path is None:
        raise HTTPException(status_code=404, detail={"code": "SOURCE_VIDEO_NOT_FOUND", "match_id": match_id})
    return FileResponse(str(path), media_type=meta.mime_type or "video/mp4")


@router.post("/matches/{match_id}/identity/review/plan")
def preview_group_review_plan(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Side-effect-free review plan: exact operations, whole-component validation, disconnected components,
    conflicts and the relationships that stay unresolved. Never writes."""
    from src.identity.group_review import GroupReviewRequest, build_review_plan, public_plan

    try:
        req = GroupReviewRequest.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_REVIEW_REQUEST", "committed": False,
                                                     "errors": _validation_errors(exc)})
    try:
        return public_plan(build_review_plan(get_local_store(), match_id, req))
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/identity/review/batches")
def commit_group_review_batch(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Commit one group review decision as a durable, resumable batch of event-first identity events (not atomic).

    201 COMMITTED; 200 ALREADY_COMMITTED (exact retry) or NOTHING_TO_COMMIT; 409 REFUSED, STALE_REVIEW_PLAN or
    PARTIALLY_COMMITTED (retry the same idempotency_key to resume). The body always carries ``batch_status``."""
    from src.identity.group_review import GroupReviewCommit, GroupReviewOutcome, commit_group_review

    try:
        req = GroupReviewCommit.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_REVIEW_REQUEST", "committed": False,
                                                     "errors": _validation_errors(exc)})
    try:
        code, body = commit_group_review(get_local_store(), match_id, req)
    except GroupReviewOutcome as outcome:
        return JSONResponse(status_code=outcome.http_status, content=outcome.body)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return JSONResponse(status_code=code, content=body)


@router.get("/matches/{match_id}/identity/review/batches")
def list_group_review_batches(match_id: str, job_id: Optional[str] = Query(None),
                              proposal_run_id: Optional[str] = Query(None)):
    from src.identity.group_review import list_batches

    try:
        rows = list_batches(get_local_store(), match_id, proposal_run_id=proposal_run_id, job_id=job_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return {"match_id": match_id, "total": len(rows),
            "batches": [{k: r.get(k) for k in ("batch_id", "batch_status", "job_id", "reviewer", "created_at",
                                               "updated_at", "stop_reason")}
                        | {"source": (r.get("plan") or {}).get("source"),
                           "operation_count": len(r.get("operations", [])),
                           "committed_event_ids": [o["event_id"] for o in r.get("operations", [])
                                                   if o.get("status") in ("COMMITTED", "ALREADY_COMMITTED")]}
                        for r in rows]}


@router.get("/matches/{match_id}/identity/review/batches/{batch_id}")
def get_group_review_batch(match_id: str, batch_id: str):
    """Read-only batch journal reconciled with the audit (an interrupted batch reports PARTIALLY_COMMITTED)."""
    from src.identity.group_review import batch_status_view

    try:
        return batch_status_view(get_local_store(), match_id, batch_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/identity/review/dispositions")
def record_group_review_disposition(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Non-authoritative review state: EXCLUDE_MEMBER / RESTORE_MEMBER, REJECT_ / DEFER_ / RESTORE_RELATIONSHIP,
    REJECT_ / DEFER_ / REOPEN_PROPOSAL. Never creates negative identity evidence (use different-person for that)."""
    from src.identity.group_review import DispositionRequest, record_disposition

    try:
        req = DispositionRequest.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_DISPOSITION", "committed": False,
                                                     "errors": _validation_errors(exc)})
    try:
        code, body = record_disposition(get_local_store(), match_id, req)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return JSONResponse(status_code=code, content=body)


@router.get("/matches/{match_id}/identity/review/dispositions")
def list_group_review_dispositions(match_id: str, proposal_run_id: Optional[str] = Query(None),
                                   proposal_group_id: Optional[str] = Query(None),
                                   limit: int = Query(200, ge=1, le=2000), offset: int = Query(0, ge=0)):
    from src.identity.group_review import read_dispositions

    store = get_local_store()
    try:
        store.get_match(match_id)
        journal = read_dispositions(store, match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    rows = [r for r in journal["records"] if (not proposal_run_id or r.get("proposal_run_id") == proposal_run_id)
            and (not proposal_group_id or proposal_group_id in (r.get("proposal_group_id"), r.get("proposal_label")))]
    return {"match_id": match_id, "journal_status": journal["status"], "authoritative": False, "total": len(rows),
            "limit": limit, "offset": offset, "dispositions": rows[offset: offset + limit]}


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}/review-queue")
def get_group_review_queue(match_id: str, proposal_run_id: str):
    """Read-only: every group of the run with its review state (pending groups survive restarts)."""
    from src.identity.group_review import review_queue

    try:
        return review_queue(get_local_store(), match_id, proposal_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.post("/matches/{match_id}/identity/review/different-person")
def record_group_review_different_person(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Explicit DIFFERENT_PERSON: an authoritative cannot_link_tracklets event through the event-first transaction
    service, plus a non-authoritative review-queue pointer when a proposal group is given."""
    from src.identity.group_review import DifferentPersonRequest, record_different_person

    try:
        req = DifferentPersonRequest.model_validate(payload)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "INVALID_REVIEW_REQUEST", "committed": False,
                                                     "errors": _validation_errors(exc)})
    try:
        code, body = record_different_person(get_local_store(), match_id, req)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return JSONResponse(status_code=code, content=body)


@router.post("/matches/{match_id}/identity/events/validate")
def validate_identity_event_route(match_id: str, payload: Dict[str, Any] = Body(...)):
    """Dry run of POST /identity/events (any supported event type): same validation and coded refusals; nothing is
    appended and the simulated result is not authoritative."""
    from src.identity.identity_transactions import IdentityEventSubmission, validate_identity_event

    try:
        submission = IdentityEventSubmission.model_validate(payload)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail={
            "code": "INVALID_REQUEST", "committed": False, "message": "Invalid identity event request.",
            "errors": json.loads(exc.json(include_url=False))})
    try:
        return validate_identity_event(match_id, submission, store=get_local_store())
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/canonical-identities/{canonical_identity_id}/timeline")
def get_canonical_identity_timeline(match_id: str, canonical_identity_id: str,
                                    max_intervals: int = Query(200, ge=0, le=5000)):
    """Authoritative player timeline: appearances (full extent vs genuine), genuine intervals on the media clock,
    gaps (tracklet boundary vs not observed), metrics, evidence, supporting events, conflicts and roster binding."""
    from src.identity.identity_timelines import canonical_timeline

    try:
        return canonical_timeline(get_local_store(), match_id, canonical_identity_id, max_intervals=max_intervals)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/canonical-identities/{canonical_identity_id}/observations")
def get_canonical_identity_observations(match_id: str, canonical_identity_id: str,
                                        limit: int = Query(500, ge=1, le=5000), offset: int = Query(0, ge=0),
                                        include_synthetic: bool = Query(False), stride: int = Query(1, ge=1, le=300)):
    """Paged image-space observations (bounding-box trajectory) of one identity's member tracklets."""
    from src.identity.identity_timelines import canonical_observations

    try:
        return canonical_observations(get_local_store(), match_id, canonical_identity_id, limit=limit, offset=offset,
                                      include_synthetic=include_synthetic, stride=stride)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/player-metrics")
def get_identity_player_metrics(match_id: str, limit: int = Query(100, ge=1, le=500), offset: int = Query(0, ge=0)):
    """Observation metrics of every canonical identity (camera-visible, image space; no physical metrics)."""
    from src.identity.identity_timelines import identity_metrics_summary

    try:
        return identity_metrics_summary(get_local_store(), match_id, limit=limit, offset=offset)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/identity/grouping-proposals/runs/{proposal_run_id}/groups/{group_id}/timeline")
def get_proposal_group_timeline(match_id: str, proposal_run_id: str, group_id: str,
                                max_intervals: int = Query(200, ge=0, le=5000)):
    """Machine proposal timeline (never authoritative): members, genuine intervals, gaps, evidence, supporting and
    competing relationships with cue explanations, quality, review state and freshness."""
    from src.identity.identity_timelines import proposal_timeline

    try:
        return proposal_timeline(get_local_store(), match_id, proposal_run_id, group_id, max_intervals=max_intervals)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/tracklets/{tracklet_id}/evidence")
def get_tracklet_evidence_view(match_id: str, job_id: str, tracklet_id: str):
    """Read-only evidence view of one tracklet: extents, genuine intervals, verified crops (none are generated),
    canonical state, media clock and a source-video playback window."""
    from src.identity.identity_timelines import tracklet_evidence_view

    store = get_local_store()
    try:
        store.get_job(job_id, match_id=match_id)
        return tracklet_evidence_view(store, match_id, job_id, tracklet_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


# ---------------------------------------------------------------------------------------------------------------
# Phase 9B: analytics, tracklet inspection, revision-pinned exports and run diagnostics (all read-only)
# ---------------------------------------------------------------------------------------------------------------
@router.get("/matches/{match_id}/analytics")
def get_match_analytics(match_id: str, job_id: Optional[str] = Query(None),
                        proposal_run_id: Optional[str] = Query(None)):
    """Distributions, coverage with denominators, consolidation (potential vs reviewed) and reappearance series."""
    from src.identity.match_analytics import match_analytics

    try:
        return match_analytics(get_local_store(), match_id, job_id=job_id, proposal_run_id=proposal_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/tracklets/{tracklet_id}/inspect")
def inspect_tracklet_identity(match_id: str, job_id: str, tracklet_id: str,
                              proposal_run_id: Optional[str] = Query(None)):
    """Trace one tracklet: local ID, lineage, evidence, proposal group or unresolved reason, relationships,
    canonical identity, roster binding, review events, dispositions and backend reason codes."""
    from src.identity.match_analytics import inspect_tracklet

    try:
        return inspect_tracklet(get_local_store(), match_id, job_id, tracklet_id, proposal_run_id=proposal_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/exports")
def get_export_catalog(match_id: str):
    from src.identity.match_analytics import export_catalog

    try:
        get_local_store().get_match(match_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    return {"match_id": match_id, **export_catalog()}


@router.get("/matches/{match_id}/exports/{dataset}")
def get_export_page(match_id: str, dataset: str, job_id: Optional[str] = Query(None),
                    proposal_run_id: Optional[str] = Query(None),
                    limit: int = Query(1000, ge=1, le=5000), offset: int = Query(0, ge=0),
                    canonical_identity_id: Optional[List[str]] = Query(None),
                    start_seconds: Optional[float] = Query(None), end_seconds: Optional[float] = Query(None)):
    """One page of a structured export with full provenance. Every page carries provenance.source_fingerprint;
    clients must abort a multi-page export if it changes (never mix revisions)."""
    from src.identity.match_analytics import export_dataset

    try:
        return export_dataset(get_local_store(), match_id, dataset, job_id=job_id, proposal_run_id=proposal_run_id,
                              limit=limit, offset=offset, canonical_identity_ids=canonical_identity_id,
                              start_seconds=start_seconds, end_seconds=end_seconds)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/diagnostics")
def get_run_diagnostics(match_id: str, job_id: str, proposal_run_id: Optional[str] = Query(None)):
    """Phase 10 benchmark snapshot from existing measurements (unrecorded values are NOT_MEASURED)."""
    from src.identity.match_analytics import run_diagnostics

    try:
        return run_diagnostics(get_local_store(), match_id, job_id, proposal_run_id=proposal_run_id)
    except StorageError as exc:
        raise _handle_storage_error(exc)


@router.get("/matches/{match_id}/jobs/{job_id}/tracklets/{tracklet_id}/observations")
def get_tracklet_observations(match_id: str, job_id: str, tracklet_id: str,
                              limit: int = Query(500, ge=1, le=5000), offset: int = Query(0, ge=0),
                              include_synthetic: bool = Query(False), stride: int = Query(1, ge=1, le=300)):
    from src.identity.identity_timelines import observation_page
    from src.identity.tracklet_layer import make_tracklet_id

    store = get_local_store()
    tid = make_tracklet_id(int(tracklet_id)) if tracklet_id.isdigit() else tracklet_id
    try:
        store.get_job(job_id, match_id=match_id)
        store.validate_identifier(tid, "tracklet_id")
        page = observation_page(store, match_id, [(job_id, tid)], limit=limit, offset=offset,
                                include_synthetic=include_synthetic, stride=stride)
    except StorageError as exc:
        raise _handle_storage_error(exc)
    if page["total"] == 0 and not include_synthetic:
        from src.identity.canonical_store import load_job_observations

        if tid not in load_job_observations(store, match_id, job_id).tracklets:
            raise HTTPException(status_code=404, detail={"code": "TRACKLET_NOT_FOUND", "job_id": job_id,
                                                         "tracklet_id": tid})
    return {"match_id": match_id, "job_id": job_id, "tracklet_id": tid, **page}


def _register_workflow_ports() -> None:
    from src.identity.workflows import register_cv_submitter

    register_cv_submitter(_workflow_cv_submitter)


_register_workflow_ports()

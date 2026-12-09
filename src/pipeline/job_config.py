"""Strict Pydantic per-job CV configuration with parameter provenance & 8GB GPU sizing."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src import config as cv_cfg
from .model_registry import resolve_verified_detector, resolve_verified_reid
from .profile_resolver import IdentificationProfile, resolve_identification_profile

PIPELINE_CONFIG_VERSION = "1.0.0"


class ConfigEntry(BaseModel):
    key: str
    value: Any
    source: Literal["default", "operator_override", "identification_profile", "hardware_profile"]
    stage: str
    config_version: str = PIPELINE_CONFIG_VERSION


class HardwareProfile(BaseModel):
    cuda_available: bool
    device_name: str
    vram_total_gb: float
    vram_cap_gb: float
    vram_safety_margin_gb: float
    detect_batch_size: int
    reid_batch_size: int
    reid_use_fp16: bool
    concurrent_tracker_passes: bool
    profile_label: str


class PipelineParametersInput(BaseModel):
    """
    Strictly validated per-job operator overrides.
    Unknown configuration keys are rejected loudly (extra='forbid').
    """

    model_config = ConfigDict(extra="forbid")
    context_snapshot_interval_seconds: float = Field(20.0, ge=1.0, le=3600.0)
    identity_memory_short_window_seconds: Optional[float] = Field(None, gt=0, le=600, allow_inf_nan=False)

    # Model selection (explicit paths or registry keys)
    detector_model_path: Optional[str] = None
    reid_backend: Optional[str] = None
    reid_embed_enabled: Optional[bool] = None

    # Detection & NMS
    conf_threshold: Optional[float] = Field(None, ge=0.05, le=0.95)
    player_conf: Optional[float] = Field(None, ge=0.05, le=0.95)
    nms_iou: Optional[float] = Field(None, ge=0.10, le=0.95)
    img_size: Optional[int] = Field(None, ge=320, le=2560)

    # Online Tracker (Deep-EIoU / BoostTrack++)
    tracker_iou: Optional[float] = Field(None, ge=0.05, le=0.95)
    max_age: Optional[int] = Field(None, ge=1, le=240)
    min_hits: Optional[int] = Field(None, ge=1, le=20)
    deep_eiou_track_thresh: Optional[float] = Field(None, ge=0.10, le=0.95)
    deep_eiou_low_thresh: Optional[float] = Field(None, ge=0.05, le=0.90)
    deep_eiou_tentative_max_misses: Optional[int] = Field(None, ge=0, le=5)

    # Swin6 Re-ID
    min_crop_height: Optional[int] = Field(None, ge=32, le=256)
    reid_batch_size: Optional[int] = Field(None, ge=1, le=128)
    detect_batch_size: Optional[int] = Field(None, ge=1, le=32)

    # Association & Post-processing
    aflink_enabled: Optional[bool] = None
    aflink_gap: Optional[int] = Field(None, ge=5, le=240)
    aflink_max_dist_px: Optional[int] = Field(None, ge=20, le=1000)
    aflink_score_thresh: Optional[float] = Field(None, ge=0.05, le=0.95)
    stage5_dedup_enabled: Optional[bool] = None
    backfill_max_gap_frames: Optional[int] = Field(None, ge=0, le=240)
    gsi_tau: Optional[int] = Field(None, ge=1, le=60)
    smoothing_method: Literal["gsi"] = "gsi"
    render_annotated_video: Optional[bool] = None

    @field_validator("img_size")
    @classmethod
    def check_img_size_multiple(cls, v: Optional[int]) -> Optional[int]:
        if v is not None and v % 32 != 0:
            raise ValueError("img_size must be a multiple of 32 for YOLO stride alignment.")
        return v


class EffectiveJobConfig(BaseModel):
    config_version: str = PIPELINE_CONFIG_VERSION
    pipeline_id: str
    match_id: str
    input_analysis_id: str
    active_video_relative_path: str
    source_video_sha256: Optional[str] = None
    context_snapshot_interval_seconds: float = Field(20.0, ge=1.0, le=3600.0)
    detector_backend: str
    detector_model_path: str
    detector_sha256: str
    reid_backend: Optional[str] = None
    reid_model_path: Optional[str] = None
    reid_sha256: Optional[str] = None
    tracker_backend: str
    hardware_profile: HardwareProfile
    identification_profile: IdentificationProfile
    env_overrides: Dict[str, str]
    parameters_snapshot: Dict[str, Any]
    provenance: List[ConfigEntry]


def detect_hardware_profile() -> HardwareProfile:
    cuda_available = False
    device_name = "CPU Only"
    vram_total_gb = 0.0
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            vram_total_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    except Exception:
        pass

    if cuda_available and vram_total_gb <= 8.5:
        return HardwareProfile(
            cuda_available=True,
            device_name=device_name,
            vram_total_gb=vram_total_gb,
            vram_cap_gb=max(4.0, round(vram_total_gb - 0.5, 2)),
            vram_safety_margin_gb=0.75,
            detect_batch_size=4,
            reid_batch_size=16,
            reid_use_fp16=True,
            concurrent_tracker_passes=False,  # Avoid dual spawn overhead on Windows 8GB laptop
            profile_label="local_8gb_cuda",
        )
    if cuda_available:
        return HardwareProfile(
            cuda_available=True,
            device_name=device_name,
            vram_total_gb=vram_total_gb,
            vram_cap_gb=float(cv_cfg.VRAM_CAP_GB),
            vram_safety_margin_gb=min(4.0, float(cv_cfg.VRAM_SAFETY_MARGIN_GB)),
            detect_batch_size=int(cv_cfg.DETECT_BATCH_SIZE),
            reid_batch_size=int(cv_cfg.REID_BATCH_SIZE),
            reid_use_fp16=bool(cv_cfg.REID_USE_FP16),
            concurrent_tracker_passes=bool(cv_cfg.CONCURRENT_TRACKER_PASSES),
            profile_label="cuda_workstation",
        )
    return HardwareProfile(
        cuda_available=False,
        device_name="CPU Only",
        vram_total_gb=0.0,
        vram_cap_gb=4.0,
        vram_safety_margin_gb=0.5,
        detect_batch_size=1,
        reid_batch_size=8,
        reid_use_fp16=False,
        concurrent_tracker_passes=False,
        profile_label="cpu_fallback",
    )


def build_effective_job_config(
    *,
    pipeline_id: str,
    match_id: str,
    identification_condition: str,
    input_analysis_id: str,
    active_video_relative_path: str,
    source_video_sha256: Optional[str],
    output_dir_abs: str,
    raw_parameters: Optional[Dict[str, Any]] = None,
) -> EffectiveJobConfig:
    if pipeline_id not in {"deep_eiou_swin6", "yolo_boosttrack"}:
        raise ValueError(
            f"Pipeline '{pipeline_id}' is unavailable for local CV execution. "
            "Supported pipelines: ['deep_eiou_swin6', 'yolo_boosttrack']."
        )

    params = PipelineParametersInput.model_validate(raw_parameters or {})
    hw = detect_hardware_profile()
    det_info = resolve_verified_detector(params.detector_model_path)

    # Determine Swin6 checkpoint availability before resolving profile
    reid_info: Optional[Dict[str, Any]] = None
    if pipeline_id == "deep_eiou_swin6":
        reid_info = resolve_verified_reid(params.reid_backend)

    profile = resolve_identification_profile(
        identification_condition,
        has_verified_swin6=reid_info is not None,
        pipeline_id=pipeline_id,
    )

    tracker_backend = "deep_eiou" if pipeline_id == "deep_eiou_swin6" else "boosttrack"

    entries: List[ConfigEntry] = []

    def pick(key: str, override_val: Any, fallback_val: Any, source_when_fallback: Any, stage: str) -> Any:
        if override_val is not None:
            entries.append(ConfigEntry(key=key, value=override_val, source="operator_override", stage=stage))
            return override_val
        entries.append(ConfigEntry(key=key, value=fallback_val, source=source_when_fallback, stage=stage))
        return fallback_val

    eff_player_conf = pick(
        "PLAYER_CONF",
        params.player_conf if params.player_conf is not None else params.conf_threshold,
        float(cv_cfg.PLAYER_CONF),
        "default",
        "stage_1_detect",
    )
    eff_nms_conf = pick(
        "NMS_CONF_THRESH",
        params.conf_threshold,
        float(cv_cfg.NMS_CONF_THRESH),
        "default",
        "stage_2_nms",
    )
    eff_nms_iou = pick("NMS_IOU_THRESH", params.nms_iou, float(cv_cfg.NMS_IOU_THRESH), "default", "stage_2_nms")
    eff_img_size = pick("IMG_SIZE", params.img_size, int(cv_cfg.IMG_SIZE), "default", "stage_1_detect")
    eff_det_batch = pick("DETECT_BATCH_SIZE", params.detect_batch_size, hw.detect_batch_size, "hardware_profile", "stage_1_detect")

    eff_reid_enabled = pick(
        "REID_EMBED_ENABLED",
        params.reid_embed_enabled if reid_info is not None else False,
        profile.reid_embed_recommended and (reid_info is not None),
        "identification_profile",
        "stage_2b_embed",
    )
    eff_min_crop_h = pick("REID_MIN_BBOX_H", params.min_crop_height, int(cv_cfg.REID_MIN_BBOX_H), "default", "stage_2b_embed")
    eff_reid_batch = pick("REID_BATCH_SIZE", params.reid_batch_size, hw.reid_batch_size, "hardware_profile", "stage_2b_embed")

    eff_tracker_iou = pick("TRACKER_IOU_THRESH", params.tracker_iou, float(cv_cfg.TRACKER_IOU_THRESH), "default", "stage_3_4_track")
    eff_max_age = pick("TRACKER_MAX_AGE", params.max_age, int(cv_cfg.TRACKER_MAX_AGE), "default", "stage_3_4_track")
    eff_min_hits = pick("TRACKER_MIN_HITS", params.min_hits, int(cv_cfg.TRACKER_MIN_HITS), "default", "stage_3_4_track")
    eff_eiou_high = pick("DEEP_EIOU_TRACK_THRESH", params.deep_eiou_track_thresh, float(cv_cfg.DEEP_EIOU_TRACK_THRESH), "default", "stage_3_4_track")
    eff_eiou_low = pick("DEEP_EIOU_LOW_THRESH", params.deep_eiou_low_thresh, float(cv_cfg.DEEP_EIOU_LOW_THRESH), "default", "stage_3_4_track")
    eff_tent_misses = pick(
        "DEEP_EIOU_TENTATIVE_MAX_MISSES",
        params.deep_eiou_tentative_max_misses,
        int(cv_cfg.DEEP_EIOU_TENTATIVE_MAX_MISSES),
        "default",
        "stage_3_4_track",
    )

    eff_dedup = pick("STAGE5_DEDUP_ENABLED", params.stage5_dedup_enabled, profile.stage5_dedup_enabled, "identification_profile", "stage_5_merge")
    eff_aflink_enabled = pick("AFLINK_ENABLED", params.aflink_enabled, True, "default", "stage_6_aflink")
    eff_aflink_gap = pick("AFLINK_MAX_GAP_FRAMES", params.aflink_gap, int(cv_cfg.AFLINK_MAX_GAP_FRAMES), "default", "stage_6_aflink")
    eff_aflink_dist = pick("AFLINK_MAX_DIST_PX", params.aflink_max_dist_px, int(cv_cfg.AFLINK_MAX_DIST_PX), "default", "stage_6_aflink")
    eff_aflink_score = pick("AFLINK_SCORE_THRESH", params.aflink_score_thresh, float(cv_cfg.AFLINK_SCORE_THRESH), "default", "stage_6_aflink")
    eff_backfill_gap = pick("BACKFILL_MAX_GAP_FRAMES", params.backfill_max_gap_frames, int(cv_cfg.BACKFILL_MAX_GAP_FRAMES), "default", "stage_7_backfill")
    eff_gsi_tau = pick("GSI_TAU", params.gsi_tau, int(cv_cfg.GSI_TAU), "default", "stage_8_smooth")
    eff_render_overlay = pick("RENDER_ANNOTATED_VIDEO", params.render_annotated_video, True, "default", "render_overlay")

    entries.extend([
        ConfigEntry(key="JERSEY_MODE", value=profile.jersey_mode, source="identification_profile", stage="stage_5_6"),
        ConfigEntry(key="REID_APP_CONSUMER_ENABLED", value=profile.reid_app_consumer_enabled, source="identification_profile", stage="stage_6_aflink"),
        ConfigEntry(key="AFLINK_APP_LEAD_ENABLED", value=profile.aflink_app_lead_enabled, source="identification_profile", stage="stage_6_aflink"),
        ConfigEntry(key="STAGE6_MULTICUT_ENABLED", value=profile.stage6_multicut_enabled, source="identification_profile", stage="stage_6_aflink"),
        ConfigEntry(key="VRAM_CAP_GB", value=hw.vram_cap_gb, source="hardware_profile", stage="gpu_budget"),
        ConfigEntry(key="VRAM_SAFETY_MARGIN_GB", value=hw.vram_safety_margin_gb, source="hardware_profile", stage="gpu_budget"),
    ])

    env_overrides: Dict[str, str] = {
        "PIPELINE_CHECKPOINT_DIR": output_dir_abs,
        "PIPELINE_FORCE_RERUN": "1",
        "DETECTOR_BACKEND": str(det_info["backend"]),
        "PLAYER_MODEL_PATH": str(det_info["relative_path"]),
        "PLAYER_CONF": str(eff_player_conf),
        "IMG_SIZE": str(eff_img_size),
        "DETECT_BATCH_SIZE": str(eff_det_batch),
        "NMS_IOU_THRESH": str(eff_nms_iou),
        "NMS_CONF_THRESH": str(eff_nms_conf),
        "TRACKER_BACKEND": tracker_backend,
        "CONCURRENT_TRACKER_PASSES": "1" if hw.concurrent_tracker_passes else "0",
        "TRACKER_N_CHUNKS": "1",
        "TRACKER_IOU_THRESH": str(eff_tracker_iou),
        "TRACKER_MAX_AGE": str(eff_max_age),
        "TRACKER_MIN_HITS": str(eff_min_hits),
        "DEEP_EIOU_TRACK_THRESH": str(eff_eiou_high),
        "DEEP_EIOU_LOW_THRESH": str(eff_eiou_low),
        "DEEP_EIOU_SCALES": str(cv_cfg.DEEP_EIOU_SCALES),
        "DEEP_EIOU_TENTATIVE_MAX_MISSES": str(eff_tent_misses),
        "REID_EMBED_ENABLED": "1" if eff_reid_enabled else "0",
        "REID_EMBED_MODE": "all",
        "REID_BACKEND": str(reid_info["backend"]) if reid_info else "bpbreid_swin6_candidate",
        "REID_MIN_BBOX_H": str(eff_min_crop_h),
        "REID_BATCH_SIZE": str(eff_reid_batch),
        "REID_USE_FP16": "1" if hw.reid_use_fp16 else "0",
        "VRAM_CAP_GB": str(hw.vram_cap_gb),
        "VRAM_SAFETY_MARGIN_GB": str(hw.vram_safety_margin_gb),
        "JERSEY_MODE": "1" if profile.jersey_mode else "0",
        "REID_APP_CONSUMER_ENABLED": "1" if profile.reid_app_consumer_enabled else "0",
        "REID_APP_UNMASKED_FALLBACK": "1" if profile.reid_app_unmasked_fallback else "0",
        "AFLINK_APP_LEAD_ENABLED": "1" if profile.aflink_app_lead_enabled else "0",
        "STAGE6_MULTICUT_ENABLED": "1" if profile.stage6_multicut_enabled else "0",
        "STAGE5_DEDUP_ENABLED": "1" if eff_dedup else "0",
        "AFLINK_ENABLED": "1" if eff_aflink_enabled else "0",
        "AFLINK_MAX_GAP_FRAMES": str(eff_aflink_gap),
        "AFLINK_MAX_DIST_PX": str(eff_aflink_dist),
        "AFLINK_SCORE_THRESH": str(eff_aflink_score),
        "BACKFILL_MAX_GAP_FRAMES": str(eff_backfill_gap),
        "SMOOTHING_METHOD": params.smoothing_method,
        "GSI_TAU": str(eff_gsi_tau),
        "RENDER_ANNOTATED_VIDEO": "1" if eff_render_overlay else "0",
        "SAVE_DEBUG_FRAMES": "0",
    }

    snapshot = {
        "context_snapshot_interval_seconds": params.context_snapshot_interval_seconds,
        "identity_memory_short_window_seconds": params.identity_memory_short_window_seconds,
        "conf_threshold": eff_nms_conf,
        "player_conf": eff_player_conf,
        "nms_iou": eff_nms_iou,
        "img_size": eff_img_size,
        "detect_batch_size": eff_det_batch,
        "detector_model_path": det_info["relative_path"],
        "min_crop_height": eff_min_crop_h,
        "reid_embed_enabled": eff_reid_enabled,
        "reid_backend": reid_info["backend"] if reid_info else None,
        "reid_batch_size": eff_reid_batch,
        "tracker_backend": tracker_backend,
        "tracker_iou": eff_tracker_iou,
        "max_age": eff_max_age,
        "min_hits": eff_min_hits,
        "deep_eiou_track_thresh": eff_eiou_high,
        "deep_eiou_low_thresh": eff_eiou_low,
        "deep_eiou_tentative_max_misses": eff_tent_misses,
        "stage5_dedup_enabled": eff_dedup,
        "aflink_enabled": eff_aflink_enabled,
        "aflink_gap": eff_aflink_gap,
        "aflink_max_dist_px": eff_aflink_dist,
        "aflink_score_thresh": eff_aflink_score,
        "backfill_max_gap_frames": eff_backfill_gap,
        "gsi_tau": eff_gsi_tau,
        "smoothing_method": params.smoothing_method,
        "render_annotated_video": bool(eff_render_overlay),
        "jersey_mode": profile.jersey_mode,
        "appearance_association_enabled": profile.appearance_association_enabled,
    }

    return EffectiveJobConfig(
        pipeline_id=pipeline_id,
        match_id=match_id,
        input_analysis_id=input_analysis_id,
        active_video_relative_path=active_video_relative_path,
        source_video_sha256=source_video_sha256,
        context_snapshot_interval_seconds=params.context_snapshot_interval_seconds,
        detector_backend=str(det_info["backend"]),
        detector_model_path=str(det_info["relative_path"]),
        detector_sha256=str(det_info["sha256"]),
        reid_backend=str(reid_info["backend"]) if reid_info else None,
        reid_model_path=str(reid_info["relative_path"]) if reid_info else None,
        reid_sha256=str(reid_info["sha256"]) if reid_info else None,
        tracker_backend=tracker_backend,
        hardware_profile=hw,
        identification_profile=profile,
        env_overrides=env_overrides,
        parameters_snapshot=snapshot,
        provenance=entries,
    )

"""Prompt 05 real CV pipeline orchestration, model registry, and evaluation helpers."""

from .cv_runner import PipelineBusyError, PipelineRunner, get_pipeline_runner, reset_pipeline_runner_for_tests
from .evaluator import evaluate_tracking_outputs
from .job_config import (
    PIPELINE_CONFIG_VERSION,
    ConfigEntry,
    EffectiveJobConfig,
    HardwareProfile,
    PipelineParametersInput,
    build_effective_job_config,
    detect_hardware_profile,
)
from .model_registry import (
    enumerate_detector_checkpoints,
    enumerate_reid_checkpoints,
    resolve_verified_detector,
    resolve_verified_reid,
)
from .profile_resolver import IdentificationProfile, resolve_identification_profile

__all__ = [
    "PIPELINE_CONFIG_VERSION",
    "ConfigEntry",
    "EffectiveJobConfig",
    "HardwareProfile",
    "IdentificationProfile",
    "PipelineBusyError",
    "PipelineParametersInput",
    "PipelineRunner",
    "build_effective_job_config",
    "detect_hardware_profile",
    "enumerate_detector_checkpoints",
    "enumerate_reid_checkpoints",
    "evaluate_tracking_outputs",
    "get_pipeline_runner",
    "reset_pipeline_runner_for_tests",
    "resolve_identification_profile",
    "resolve_verified_detector",
    "resolve_verified_reid",
]

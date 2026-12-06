"""Versioned Pydantic schemas for Prompt 04 Match Input Intelligence & Pre-Processing."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

INPUT_ANALYSIS_SCHEMA_VERSION = "1.0.0"
INPUT_ANALYZER_VERSION = "0.4.0"


class ReadinessState(str, Enum):
    """Deterministic pre-processing input readiness states."""

    READY = "READY"
    PARTIALLY_READY = "PARTIALLY_READY"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    BLOCKED = "BLOCKED"
    NEEDS_OPERATOR_REVIEW = "NEEDS_OPERATOR_REVIEW"


class FindingSeverity(str, Enum):
    BLOCKING = "blocking"
    WARNING = "warning"
    INFO = "info"


class ValidationFinding(BaseModel):
    code: str
    severity: FindingSeverity
    category: str
    message: str
    blocks_video_processing: bool = False
    blocks_reference_workflows: bool = False
    asset_id: Optional[str] = None
    recommended_action: Optional[str] = None


class ConditionProfileSummary(BaseModel):
    selected_condition: str
    profile_title: str
    summary: str
    expected_reference_categories: List[str] = Field(default_factory=list)
    present_reference_categories: List[str] = Field(default_factory=list)
    missing_recommended_categories: List[str] = Field(default_factory=list)
    guidance_notes: List[str] = Field(default_factory=list)


class ContextAnalysisResult(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    match_id: str
    match_name: str
    team_a: str
    team_b: str
    competition_format: str
    identification_conditions: str
    jersey_number_visibility: Optional[str] = None
    roster_available: bool = False
    operator_notes_available: bool = False
    operator_notes_length: int = 0
    team_references_count: int = 0
    player_references_count: int = 0
    jersey_number_entries_count: int = 0
    missing_optional_information: List[str] = Field(default_factory=list)
    condition_profile: ConditionProfileSummary
    findings: List[ValidationFinding] = Field(default_factory=list)


class AssetIntegrityIssue(BaseModel):
    issue_type: str
    severity: FindingSeverity
    asset_kind: str
    asset_id: Optional[str] = None
    relative_path: Optional[str] = None
    message: str


class DuplicateGroup(BaseModel):
    sha256: str
    asset_ids: List[str] = Field(default_factory=list)
    original_filenames: List[str] = Field(default_factory=list)
    note: str = "Identical file bytes detected across multiple reference records; originals preserved."


class AssetIntegrityReport(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    checked_at: str
    video_ok: bool
    total_reference_assets: int
    valid_reference_assets: int
    missing_files_count: int = 0
    corrupt_or_invalid_count: int = 0
    duplicate_groups: List[DuplicateGroup] = Field(default_factory=list)
    issues: List[AssetIntegrityIssue] = Field(default_factory=list)


class ReferenceItemInspection(BaseModel):
    asset_id: str
    original_filename: str
    relative_path: str
    preview_relative_path: Optional[str] = None
    category: str
    bucket: str
    normalized_group: str
    team: Optional[str] = None
    player_name: Optional[str] = None
    jersey_number: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[str] = None
    file_exists: bool
    readable: bool
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    image_format: Optional[str] = None
    mime_type: Optional[str] = None
    file_size_bytes: int = 0
    sha256: Optional[str] = None
    mean_brightness: Optional[float] = None
    contrast_std: Optional[float] = None
    sharpness_laplacian_var: Optional[float] = None
    exposure_flag: Optional[str] = None
    sharpness_flag: Optional[str] = None
    image_level_rgb_mean: Optional[List[int]] = None
    image_level_color_note: str = (
        "Image-level RGB average across entire photograph; NOT isolated or verified kit/jersey color."
    )
    duplicate_of_asset_ids: List[str] = Field(default_factory=list)
    metadata_warnings: List[str] = Field(default_factory=list)
    quality_warnings: List[str] = Field(default_factory=list)
    integrity_status: str = "valid"


class ReferenceAnalysisResult(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    match_id: str
    total_references: int = 0
    readable_references: int = 0
    invalid_or_missing_references: int = 0
    counts_by_group: Dict[str, int] = Field(default_factory=dict)
    counts_by_category: Dict[str, int] = Field(default_factory=dict)
    counts_by_team: Dict[str, int] = Field(default_factory=dict)
    duplicate_groups: List[DuplicateGroup] = Field(default_factory=list)
    items: List[ReferenceItemInspection] = Field(default_factory=list)
    findings: List[ValidationFinding] = Field(default_factory=list)


class SamplingConfig(BaseModel):
    max_sampled_frames: int = 8
    sampling_strategy: str = "evenly_distributed_endpoints"
    max_preview_width: int = 480
    jpeg_quality: int = 85


class SampledFrameInspection(BaseModel):
    frame_index: int
    timestamp_s: Optional[float] = None
    width: int
    height: int
    sharpness_laplacian_var: float
    mean_brightness: float
    exposure_warning: Optional[str] = None
    blur_warning: Optional[str] = None
    decode_status: str
    preview_relative_path: Optional[str] = None


class VideoAnalysisResult(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    match_id: str
    video_present: bool = False
    file_exists: bool = False
    readable: bool = False
    original_filename: Optional[str] = None
    stored_filename: Optional[str] = None
    relative_path: Optional[str] = None
    container_format: Optional[str] = None
    codec_fourcc: Optional[str] = None
    file_size_bytes: Optional[int] = None
    sha256: Optional[str] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    duration_s: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    probing_status: str = "not_available"
    probing_error: Optional[str] = None
    decode_verified_count: int = 0
    sampled_frame_count: int = 0
    sampling_config: SamplingConfig = Field(default_factory=SamplingConfig)
    sampled_frames: List[SampledFrameInspection] = Field(default_factory=list)
    contact_sheet_relative_path: Optional[str] = None
    quality_warnings: List[str] = Field(default_factory=list)
    findings: List[ValidationFinding] = Field(default_factory=list)


class ConsistencyRelationship(BaseModel):
    relation_type: str
    subject_id: Optional[str] = None
    target_label: Optional[str] = None
    description: str
    provenance: str = "operator_supplied"


class ConsistencyReport(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    match_id: str
    relationships: List[ConsistencyRelationship] = Field(default_factory=list)
    contradictions: List[ValidationFinding] = Field(default_factory=list)
    warnings: List[ValidationFinding] = Field(default_factory=list)
    provenance_note: str = (
        "All evidence links reflect operator-supplied metadata and local file integrity checks; "
        "no automated visual player or team recognition has been performed."
    )


class ReadinessAssessment(BaseModel):
    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    state: ReadinessState
    rule_id: str
    rule_explanation: str
    video_ready: bool
    reference_ready: bool
    context_completeness: str
    blocking_issues: List[ValidationFinding] = Field(default_factory=list)
    warnings: List[ValidationFinding] = Field(default_factory=list)
    missing_optional_information: List[str] = Field(default_factory=list)
    recommended_actions: List[str] = Field(default_factory=list)
    supporting_evidence: List[str] = Field(default_factory=list)


class InputAnalysisManifest(BaseModel):
    """matches/<MATCH_ID>/preprocessing/runs/<ANALYSIS_ID>/input_analysis.json"""

    schema_version: str = INPUT_ANALYSIS_SCHEMA_VERSION
    analyzer_version: str = INPUT_ANALYZER_VERSION
    analysis_id: str
    job_id: Optional[str] = None
    match_id: str
    created_at: str
    source_video_sha256: Optional[str] = None
    source_video_relative_path: Optional[str] = None
    reference_checksums: Dict[str, Optional[str]] = Field(default_factory=dict)
    match_context_snapshot: Dict[str, Any] = Field(default_factory=dict)
    operator_knowledge_snapshot: Dict[str, Any] = Field(default_factory=dict)
    sampling_config: SamplingConfig = Field(default_factory=SamplingConfig)
    readiness: ReadinessAssessment
    context_analysis_ref: str = "context_analysis.json"
    reference_analysis_ref: str = "reference_analysis.json"
    video_analysis_ref: str = "video_analysis.json"
    consistency_report_ref: str = "consistency_report.json"
    contact_sheet_ref: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)
    is_stale: bool = False
    stale_reasons: List[str] = Field(default_factory=list)
    stale_marked_at: Optional[str] = None

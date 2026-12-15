"""Versioned Pydantic JSON manifest schemas for SportsAlgo local storage."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

SCHEMA_VERSION = "1.0.0"
STORAGE_FORMAT_ID = "sportsalgo_local_fs_v1"


class JobStatus(str, Enum):
    """Supported pipeline processing job statuses."""

    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StoreManifest(BaseModel):
    """Top-level store_manifest.json schema."""

    schema_version: str = SCHEMA_VERSION
    storage_format: str = STORAGE_FORMAT_ID
    created_at: str
    updated_at: str
    locking_model: str = "single_process_threading_rlock"
    notes: Optional[str] = (
        "Authoritative match workspaces reside under matches/<match_id>/. "
        "Deleted items are moved to .trash/."
    )


class MatchManifest(BaseModel):
    """Per-match authoritative match.json manifest."""

    schema_version: str = SCHEMA_VERSION
    match_id: str
    name: str
    match_date: Optional[str] = None
    venue: Optional[str] = None
    team_a: str
    team_b: str
    competition_format: str
    player_identification_conditions: str
    jersey_number_visibility: Optional[str] = None
    roster_available: bool = False
    has_reference_images: bool = False
    status: str = "created"
    current_pipeline: Optional[str] = None
    video_uploaded: bool = False
    video_filename: Optional[str] = None
    video_metadata_ref: str = "input/video/video_metadata.json"
    reference_manifest_ref: str = "references/manifest.json"
    knowledge_ref: str = "knowledge/operator_knowledge.json"
    created_at: str
    updated_at: str


class VideoUploadEntry(BaseModel):
    """Historical or active uploaded video record inside a match."""

    original_filename: str
    stored_filename: str
    relative_path: str
    mime_type: Optional[str] = None
    file_size_bytes: int
    sha256: str
    uploaded_at: str


class VideoMetadata(BaseModel):
    """input/video/video_metadata.json schema (strictly probeable/observed fields only)."""

    schema_version: str = SCHEMA_VERSION
    match_id: str
    original_filename: str
    stored_filename: str
    relative_path: str
    mime_type: Optional[str] = None
    file_size_bytes: int
    sha256: str
    duration_s: Optional[float] = None
    frame_count: Optional[int] = None
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    uploaded_at: str
    probing_status: str = "not_probed"
    probing_error: Optional[str] = None
    previous_uploads: List[VideoUploadEntry] = Field(default_factory=list)


class ReferenceAssetRecord(BaseModel):
    """Single optional reference asset stored in references/manifest.json."""

    schema_version: str = SCHEMA_VERSION
    asset_id: str
    match_id: str
    original_filename: str
    stored_filename: str
    relative_path: str
    category: str
    bucket: str = "other"
    team: Optional[str] = None
    player_name: Optional[str] = None
    jersey_number: Optional[str] = None
    description: Optional[str] = None
    tags: Optional[str] = None
    mime_type: Optional[str] = None
    file_size_bytes: int
    sha256: Optional[str] = None
    uploaded_at: str


class ReferenceManifest(BaseModel):
    """references/manifest.json schema."""

    schema_version: str = SCHEMA_VERSION
    match_id: str
    updated_at: str
    assets: List[ReferenceAssetRecord] = Field(default_factory=list)


class OperatorKnowledge(BaseModel):
    """knowledge/operator_knowledge.json schema (operator-entered facts only, no AI inference)."""

    schema_version: str = SCHEMA_VERSION
    match_id: str
    updated_at: str
    identification_conditions: str = "Unknown"
    jersey_number_visibility: Optional[str] = None
    roster_available: bool = False
    teams: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    kit_references: List[Dict[str, Any]] = Field(default_factory=list)
    bib_references: List[Dict[str, Any]] = Field(default_factory=list)
    players: List[Dict[str, Any]] = Field(default_factory=list)
    jersey_numbers: Dict[str, Any] = Field(default_factory=dict)
    roster: Optional[List[Dict[str, Any]]] = None
    operator_notes: Optional[str] = None


class JobEvent(BaseModel):
    """Single append-only entry in jobs/<job_id>/events.jsonl."""

    timestamp: str
    event_type: str
    status: JobStatus
    message: str
    details: Optional[Dict[str, Any]] = None


class JobManifest(BaseModel):
    """jobs/<job_id>/job.json schema."""

    schema_version: str = SCHEMA_VERSION
    job_id: str
    match_id: str
    created_at: str
    updated_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    job_type: str = "cv_pipeline"
    pipeline_id: str
    pipeline_name: str
    configuration: Dict[str, Any] = Field(default_factory=dict)
    input_assets: Dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = JobStatus.QUEUED
    progress_pct: Optional[int] = 0
    current_stage: str = "Queued for Worker Execution"
    error_message: Optional[str] = None
    output_dir_rel: str


class HumanReviewRecord(BaseModel):
    """reviews/<review_id>.json schema preserving existing review contract."""

    schema_version: str = SCHEMA_VERSION
    review_id: str
    match_id: str
    track_id: int
    action: str
    candidate_id: Optional[str] = None
    assigned_player_id: Optional[str] = None
    assigned_player_name: Optional[str] = None
    confidence: float = 1.0
    reviewer: str = "Analyst"
    notes: Optional[str] = None
    created_at: str
    updated_at: str
    # Phase 6 (D4): source-job scope. Records written before Phase 6 have no job_id; they are kept as-is (their job
    # cannot be attributed) and only superseded by another unscoped record of the same track_id.
    job_id: Optional[str] = None
    tracklet_id: Optional[str] = None

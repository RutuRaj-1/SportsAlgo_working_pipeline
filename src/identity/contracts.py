"""Formal Prompt 02 Identity Data Contracts bridging Detection, Tracklet, Lineage, and Canonical Player IDs."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

IDENTITY_CONTRACT_SCHEMA_VERSION = "1.0.0"


class DetectionRef(BaseModel):
    """Stable composite detection identity grounded in Stage 1 and Stage 2b."""

    job_id: str
    frame_id: int
    det_idx: int


class TrackletLineageSummary(BaseModel):
    """Non-destructive source-stage provenance for a single Stage 9 tracklet."""

    lineage_available: bool = False
    stage_6_method: Optional[str] = None
    stage_5_track_ids: List[int] = Field(default_factory=list)
    stage_3_forward_ids: List[int] = Field(default_factory=list)
    stage_4_backward_ids: List[int] = Field(default_factory=list)
    stage_5_methods: List[str] = Field(default_factory=list)


class TrackletRef(BaseModel):
    """Job-scoped stable tracklet identity preserving source numeric track_id."""

    job_id: str
    tracklet_id: str
    source_stage: str = "stage_9"
    source_track_id: int
    lineage: TrackletLineageSummary = Field(default_factory=TrackletLineageSummary)


class CanonicalPlayerRef(BaseModel):
    """Canonical roster-backed player reference; null unless human-verified."""

    match_id: str
    player_id: Optional[str] = None
    team_id: Optional[str] = None


class IdentityAssociationContract(BaseModel):
    """
    Versioned non-destructive contract connecting TrackletRef -> CanonicalPlayerRef
    for downstream human verification and future Prompt 04/05 memory modules.
    """

    schema_version: str = IDENTITY_CONTRACT_SCHEMA_VERSION
    match_id: str
    job_id: str
    tracklet_ref: TrackletRef
    canonical_player_id: Optional[str] = None
    canonical_player_ref: CanonicalPlayerRef
    lifecycle_state: str
    human_review_action: Optional[str] = None
    confirmed: bool = False
    rejected_candidate_ids: List[str] = Field(default_factory=list)
    detection_ref_count: int = 0
    sample_detection_refs: List[DetectionRef] = Field(default_factory=list)
    decision_id: Optional[str] = None
    reviewed_at: Optional[str] = None


def build_tracklet_contract(
    *,
    match_id: str,
    job_id: str,
    tracklet_id: str,
    original_track_id: int,
    lifecycle_state: str,
    assigned_player_id: Optional[str],
    assigned_team_id: Optional[str],
    human_review_action: Optional[str],
    rejected_candidate_ids: List[str],
    lineage_info: Optional[Dict[str, Any]],
    decision_id: Optional[str] = None,
    reviewed_at: Optional[str] = None,
    genuine_detection_count: int = 0,
    sample_detection_refs: Optional[List[Dict[str, int]]] = None,
) -> IdentityAssociationContract:
    """Assemble validated identity contract while keeping unverified canonical_player_id strictly null."""
    is_confirmed_or_manual = lifecycle_state in {"CONFIRMED", "MANUALLY_ASSIGNED"} and bool(assigned_player_id)
    canon_pid = assigned_player_id if is_confirmed_or_manual else None

    if lineage_info:
        lin_summary = TrackletLineageSummary(
            lineage_available=True,
            stage_6_method=lineage_info.get("stage_6_method"),
            stage_5_track_ids=list(lineage_info.get("stage_5_track_ids", [])),
            stage_3_forward_ids=list(lineage_info.get("stage_3_forward_ids", [])),
            stage_4_backward_ids=list(lineage_info.get("stage_4_backward_ids", [])),
            stage_5_methods=list(lineage_info.get("stage_5_methods", [])),
        )
    else:
        lin_summary = TrackletLineageSummary(lineage_available=False)

    det_refs = [
        DetectionRef(job_id=job_id, frame_id=int(d["frame_id"]), det_idx=int(d["det_idx"]))
        for d in (sample_detection_refs or [])
        if int(d.get("det_idx", -1)) >= 0
    ]

    return IdentityAssociationContract(
        match_id=match_id,
        job_id=job_id,
        tracklet_ref=TrackletRef(
            job_id=job_id,
            tracklet_id=tracklet_id,
            source_stage="stage_9",
            source_track_id=int(original_track_id),
            lineage=lin_summary,
        ),
        canonical_player_id=canon_pid,
        canonical_player_ref=CanonicalPlayerRef(
            match_id=match_id,
            player_id=canon_pid,
            team_id=assigned_team_id if canon_pid else None,
        ),
        lifecycle_state=lifecycle_state,
        human_review_action=human_review_action,
        confirmed=is_confirmed_or_manual,
        rejected_candidate_ids=list(rejected_candidate_ids),
        detection_ref_count=int(genuine_detection_count),
        sample_detection_refs=det_refs,
        decision_id=decision_id,
        reviewed_at=reviewed_at,
    )

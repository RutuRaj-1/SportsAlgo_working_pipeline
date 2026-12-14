"""Formal Prompt 02 Identity Data Contracts bridging Detection, Tracklet, Lineage, and Canonical Player IDs.

Phase 1 adds the match-scoped canonical identity contracts (CanonicalIdentityState, CanonicalIdentity,
TrackletIdentityResolution). A canonical identity is a persistent, event-allocated identity for one
real-world person within a match. It is independent of its optional roster binding: canonical_identity_id
and display_player_number never change when members are added, removed or a roster player is bound.
Allocation semantics live in src/identity/identity_events.py (CanonicalIdentityLedger).
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator

IDENTITY_CONTRACT_SCHEMA_VERSION = "1.0.0"
CANONICAL_IDENTITY_SCHEMA_VERSION = "1.0.0"
CANONICAL_IDENTITY_ID_PREFIX = "cid_"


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


# ---------------------------------------------------------------------------
# Phase 1: match-scoped canonical identity contracts
# ---------------------------------------------------------------------------
class CanonicalIdentityState(str, Enum):
    """State of a tracklet's identity resolution or of a persistent canonical identity.

    UNKNOWN      No human evidence links the tracklet to any identity. Only valid for a
                 TrackletIdentityResolution; persistent CanonicalIdentity records are never UNKNOWN.
    PROVISIONAL  Human-linked membership (same real-world person) without a roster binding.
    VERIFIED     Human-bound to an active roster player.
    AMBIGUOUS    Membership violates a cannot-link or temporal-overlap constraint; needs human review.
    """

    UNKNOWN = "UNKNOWN"
    PROVISIONAL = "PROVISIONAL"
    VERIFIED = "VERIFIED"
    AMBIGUOUS = "AMBIGUOUS"


def allocate_canonical_identity_id(match_id: str, allocated_by_event_id: str) -> str:
    """Immutable canonical identity ID derived from the event that allocated the identity.

    Never derived from the member set, so adding or removing tracklets cannot change it. Event IDs are
    unique and immutable in the append-only identity event log, so a rebuild reproduces the same ID.
    """
    if not match_id or not allocated_by_event_id:
        raise ValueError("match_id and allocated_by_event_id are required to allocate a canonical identity ID.")
    digest = hashlib.sha256(f"canonical_identity:v1:{match_id}:{allocated_by_event_id}".encode("utf-8")).hexdigest()
    return CANONICAL_IDENTITY_ID_PREFIX + digest[:24]


class CanonicalIdentity(BaseModel):
    """Persistent match-scoped canonical identity (one real-world person). Never written into Stage 1–9."""

    schema_version: str = CANONICAL_IDENTITY_SCHEMA_VERSION
    canonical_identity_id: str
    match_id: str
    display_player_number: int = Field(..., ge=1)
    state: CanonicalIdentityState
    roster_player_id: Optional[str] = None
    members: List[TrackletRef] = Field(default_factory=list)
    allocated_by_event_id: str
    supporting_event_ids: List[str] = Field(default_factory=list)
    conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    superseded_by_canonical_identity_id: Optional[str] = None
    superseded_by_event_id: Optional[str] = None
    projection_revision: str

    @model_validator(mode="after")
    def _validate_identity(self) -> "CanonicalIdentity":
        if self.canonical_identity_id != allocate_canonical_identity_id(self.match_id, self.allocated_by_event_id):
            raise ValueError("canonical_identity_id must be allocated from (match_id, allocated_by_event_id).")
        if self.state == CanonicalIdentityState.UNKNOWN:
            raise ValueError("Persistent canonical identities cannot be UNKNOWN; use TrackletIdentityResolution.")
        if self.state == CanonicalIdentityState.VERIFIED and not self.roster_player_id:
            raise ValueError("VERIFIED canonical identities require a roster_player_id.")
        if self.state == CanonicalIdentityState.PROVISIONAL and self.roster_player_id:
            raise ValueError("A roster binding makes an identity VERIFIED, not PROVISIONAL.")
        if self.state == CanonicalIdentityState.AMBIGUOUS and not self.conflicts:
            raise ValueError("AMBIGUOUS canonical identities must explain their conflicts.")
        keys = [(m.job_id, m.tracklet_id) for m in self.members]
        if len(keys) != len(set(keys)):
            raise ValueError("Canonical identity members must be unique (job_id, tracklet_id) pairs.")
        if (self.superseded_by_canonical_identity_id is None) != (self.superseded_by_event_id is None):
            raise ValueError("superseded_by_canonical_identity_id and superseded_by_event_id go together.")
        if self.superseded_by_canonical_identity_id is None and not self.members:
            raise ValueError("An active canonical identity must have at least one member tracklet.")
        if self.superseded_by_canonical_identity_id == self.canonical_identity_id:
            raise ValueError("A canonical identity cannot supersede itself.")
        return self


class TrackletIdentityResolution(BaseModel):
    """How one job-scoped tracklet resolves to a canonical identity (or UNKNOWN when none)."""

    schema_version: str = CANONICAL_IDENTITY_SCHEMA_VERSION
    match_id: str
    tracklet: TrackletRef
    state: CanonicalIdentityState
    canonical_identity_id: Optional[str] = None
    display_player_number: Optional[int] = Field(None, ge=1)
    roster_player_id: Optional[str] = None
    projection_revision: Optional[str] = None

    @model_validator(mode="after")
    def _validate_resolution(self) -> "TrackletIdentityResolution":
        unknown = self.state == CanonicalIdentityState.UNKNOWN
        if unknown != (self.canonical_identity_id is None):
            raise ValueError("UNKNOWN resolutions have no canonical_identity_id; all other states require one.")
        if unknown and (self.display_player_number is not None or self.roster_player_id is not None):
            raise ValueError("UNKNOWN resolutions carry no display number or roster binding.")
        if self.state == CanonicalIdentityState.VERIFIED and not self.roster_player_id:
            raise ValueError("VERIFIED resolutions require a roster_player_id.")
        if self.state == CanonicalIdentityState.PROVISIONAL and self.roster_player_id:
            raise ValueError("PROVISIONAL resolutions carry no roster binding.")
        return self

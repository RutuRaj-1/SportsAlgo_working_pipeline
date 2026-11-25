# src/exp_det_track/contracts/annotation_schemas.py
"""
Data contracts, schema definitions, and validation rules for human ground-truth
annotations, cannot-link adjudication, and master pair inventory (Prompt 9).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from enum import Enum
from typing import Optional, Dict, Any, List, Tuple


class IdentityLabel(str, Enum):
    """Allowed identity labels for pairwise tracklet association."""
    SAME_IDENTITY = "SAME_IDENTITY"              # Sufficiently convincing visual/contextual evidence of same physical player
    DIFFERENT_IDENTITY = "DIFFERENT_IDENTITY"    # Sufficient evidence that tracklets represent different physical players
    UNKNOWN = "UNKNOWN"                          # Ambiguous, low-res, occluded, or insufficient evidence


class AnnotationConfidence(str, Enum):
    """Confidence level assigned by human annotator."""
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AnnotationReviewStatus(str, Enum):
    """Lifecycle and consensus status for identity-pair annotations."""
    UNREVIEWED = "UNREVIEWED"
    SINGLE_REVIEW = "SINGLE_REVIEW"
    AGREED = "AGREED"
    DISAGREED = "DISAGREED"
    ADJUDICATED = "ADJUDICATED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class CoPresenceLabel(str, Enum):
    """Labels for simultaneous co-presence review (1,329 pairs)."""
    DISTINCT_SIMULTANEOUS_PLAYERS = "DISTINCT_SIMULTANEOUS_PLAYERS"  # Clearly different physical players simultaneously on field
    POSSIBLE_DUPLICATE_DETECTION = "POSSIBLE_DUPLICATE_DETECTION"    # Suspected detector bounding box split on same player
    OVERLAPPING_PLAYER_BOXES = "OVERLAPPING_PLAYER_BOXES"            # Physical collision/crossing contact between players
    SAME_PLAYER_SPLIT_TRACK = "SAME_PLAYER_SPLIT_TRACK"              # Tracker split same player into two tracklets at same frame
    UNKNOWN = "UNKNOWN"                                              # Ambiguous, severe occlusion, cannot distinguish


class CoPresenceReviewStatus(str, Enum):
    """Adjudication status for co-presence records."""
    UNREVIEWED = "UNREVIEWED"
    SINGLE_REVIEW_PENDING_VERIFICATION = "SINGLE_REVIEW_PENDING_VERIFICATION"
    AGREED_VERIFIED_DISTINCT = "AGREED_VERIFIED_DISTINCT"
    DISAGREEMENT_REQUIRES_ADJUDICATION = "DISAGREEMENT_REQUIRES_ADJUDICATION"
    ADJUDICATED_VERIFIED_DISTINCT = "ADJUDICATED_VERIFIED_DISTINCT"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class AnnotationEvidenceType(str, Enum):
    """Type of primary visual/contextual evidence observed by annotator."""
    JERSEY_NUMBER = "JERSEY_NUMBER"
    BODY_BUILD_POSE = "BODY_BUILD_POSE"
    EQUIPMENT_BOOTS = "EQUIPMENT_BOOTS"
    PLAY_CONTEXT_MOTION = "PLAY_CONTEXT_MOTION"
    FACIAL_HAIR = "FACIAL_HAIR"
    UNIFORM_KIT = "UNIFORM_KIT"
    SPATIAL_CONTINUITY = "SPATIAL_CONTINUITY"
    OTHER = "OTHER"


class AnnotationPriority(str, Enum):
    """Review priority tier."""
    PRIORITY_1_CRITICAL = "PRIORITY_1_CRITICAL"  # Baseline eligible candidates & ambiguous conflicts
    PRIORITY_2_HIGH = "PRIORITY_2_HIGH"          # Speed-review candidates & co-presence boundary cases
    PRIORITY_3_MEDIUM = "PRIORITY_3_MEDIUM"      # Appearance-starved candidates & stratified long-gap sample
    PRIORITY_4_LOW = "PRIORITY_4_LOW"            # Remaining un-sampled long-gap pairs


class MasterPairCategory(str, Enum):
    """Category in master unordered pair inventory."""
    BATCH_1_BASELINE_ELIGIBLE = "BATCH_1_BASELINE_ELIGIBLE"    # 834 forward eligible candidates
    BATCH_2_SPEED_REVIEW = "BATCH_2_SPEED_REVIEW"              # 240 forward speed-review candidates
    BATCH_3_LONG_GAP_REVIEW = "BATCH_3_LONG_GAP_REVIEW"        # 1,690 long-gap forward candidates (dt > 150)
    BATCH_4_INTERVAL_OVERLAP = "BATCH_4_INTERVAL_OVERLAP"      # 2 span overlap pairs with 0 shared frames
    CO_PRESENCE_RECORD = "CO_PRESENCE_RECORD"                  # 1,329 genuine simultaneous detection pairs


@dataclass
class IdentityPairAnnotationRecord:
    """Immutable single human annotation record for a candidate tracklet pair."""
    annotation_id: str
    pair_id: str
    sequence_id: str
    tracklet_a_key: str
    tracklet_b_key: str
    annotator_id: str
    annotation_timestamp: str
    identity_label: IdentityLabel
    confidence_level: AnnotationConfidence
    evidence_type: AnnotationEvidenceType
    evidence_reference: str
    notes: str
    review_status: AnnotationReviewStatus = AnnotationReviewStatus.SINGLE_REVIEW
    schema_version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["identity_label"] = self.identity_label.value
        d["confidence_level"] = self.confidence_level.value
        d["evidence_type"] = self.evidence_type.value
        d["review_status"] = self.review_status.value
        return d


@dataclass
class CannotLinkAnnotationRecord:
    """Immutable human review/adjudication record for a simultaneous co-presence pair."""
    annotation_id: str
    conflict_id: str
    sequence_id: str
    tracklet_a_key: str
    tracklet_b_key: str
    annotator_id: str
    annotation_timestamp: str
    co_presence_label: CoPresenceLabel
    confidence_level: AnnotationConfidence
    notes: str
    review_status: CoPresenceReviewStatus = CoPresenceReviewStatus.SINGLE_REVIEW_PENDING_VERIFICATION
    is_verified_hard_cannot_link: bool = False
    schema_version: str = "1.0.0"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["co_presence_label"] = self.co_presence_label.value
        d["confidence_level"] = self.confidence_level.value
        d["review_status"] = self.review_status.value
        return d


@dataclass
class MasterPairRecord:
    """Comprehensive representation of an unordered tracklet pair in the master inventory."""
    pair_id: str
    sequence_id: str
    tracklet_id_a: int
    tracklet_id_b: int
    tracklet_key_a: str
    tracklet_key_b: str
    temporal_relationship: str
    forward_source_id: Optional[int]
    forward_target_id: Optional[int]
    temporal_gap_frames: int
    candidate_category: MasterPairCategory
    gallery_status_a: str
    gallery_status_b: str
    gallery_status_combination: str
    appearance_available: bool
    spatial_motion_available: bool
    disposition: str
    existing_co_presence_evidence: Optional[str]
    annotation_priority: AnnotationPriority
    ground_truth_annotation_status: str = "UNREVIEWED"
    inclusion_probability: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["candidate_category"] = self.candidate_category.value
        d["annotation_priority"] = self.annotation_priority.value
        return d


def validate_identity_annotation(record: IdentityPairAnnotationRecord) -> Tuple[bool, Optional[str]]:
    """Validate data integrity and non-fabrication constraints on identity annotations."""
    if not record.annotation_id or not record.pair_id:
        return False, "annotation_id and pair_id are required"
    if not record.annotator_id or record.annotator_id.strip() == "":
        return False, "annotator_id must be a genuine non-empty identifier"
    if record.tracklet_a_key == record.tracklet_b_key:
        return False, "Self-pair annotation forbidden"
    if not isinstance(record.identity_label, IdentityLabel):
        return False, f"Invalid identity_label {record.identity_label}"
    if not isinstance(record.confidence_level, AnnotationConfidence):
        return False, f"Invalid confidence_level {record.confidence_level}"
    return True, None


def validate_cannot_link_annotation(record: CannotLinkAnnotationRecord) -> Tuple[bool, Optional[str]]:
    """Validate data integrity and strict verification rules on cannot-link annotations."""
    if not record.annotation_id or not record.conflict_id:
        return False, "annotation_id and conflict_id are required"
    if not record.annotator_id or record.annotator_id.strip() == "":
        return False, "annotator_id must be a genuine non-empty identifier"
    if record.tracklet_a_key == record.tracklet_b_key:
        return False, "Self-conflict annotation forbidden"
    # Strict promotion rule: is_verified_hard_cannot_link can be True ONLY if review_status is AGREED or ADJUDICATED
    if record.is_verified_hard_cannot_link:
        if record.review_status not in (
            CoPresenceReviewStatus.AGREED_VERIFIED_DISTINCT,
            CoPresenceReviewStatus.ADJUDICATED_VERIFIED_DISTINCT,
        ):
            return False, f"Cannot promote to hard cannot-link with status {record.review_status}; requires AGREED or ADJUDICATED"
        if record.co_presence_label != CoPresenceLabel.DISTINCT_SIMULTANEOUS_PLAYERS:
            return False, f"Cannot promote to hard cannot-link with label {record.co_presence_label}"
    return True, None


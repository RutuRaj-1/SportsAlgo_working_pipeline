# src/exp_det_track/contracts/schemas.py
"""
Data Contracts and Schema Specifications for Deep-EIoU Reliable Re-ID.

Defines typed, versioned data contracts for all entities moving through the
two-level tracking and Re-ID pipeline:
  A. DetectionRecord (exact composite key: sequence_id, frame_id, det_idx)
  B. EmbeddingRecord (multi-part appearance descriptor metadata & vectors)
  C. TrackletObservationRecord (frame-level tracker output & provenance)
  D. TrackletSummaryRecord (temporally aggregated tracklet metadata)
  E. IdentityExemplarRecord (multi-exemplar gallery entry, K <= 5)
  F. CandidatePairRecord (directed candidate edge with multi-cue features)
  G. AssociationDecisionRecord (calibrated probability & link/reject/abstain)
  H. CanonicalIdentityRecord (globally reconciled canonical player identity)

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 7, 8, 9, 13
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


# ---------------------------------------------------------------------------
# Composite Key Helpers
# ---------------------------------------------------------------------------

def make_detection_key(sequence_id: str, frame_id: int, det_idx: int) -> str:
    """Generate canonical composite key string for a detection."""
    return f"{sequence_id}:{int(frame_id):06d}:{int(det_idx):04d}"


def parse_detection_key(key: str) -> Tuple[str, int, int]:
    """Parse canonical composite key string back to (sequence_id, frame_id, det_idx)."""
    parts = key.split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid detection composite key format: '{key}'. Expected 'seq:frame:det'.")
    return parts[0], int(parts[1]), int(parts[2])


def make_tracklet_key(sequence_id: str, tracklet_id: int) -> str:
    """Generate unique tracklet key across sequences."""
    return f"{sequence_id}:trk_{int(tracklet_id)}"


def make_candidate_id(source_key: str, target_key: str) -> str:
    """Generate directed candidate edge ID."""
    return f"{source_key}__to__{target_key}"


# ---------------------------------------------------------------------------
# A. Detection Contract
# ---------------------------------------------------------------------------

@dataclass
class DetectionRecord:
    """
    Standardized per-frame detection observation contract.
    Preserves exact provenance from upstream detector / NMS stages.
    """
    sequence_id: str
    frame_id: int
    det_idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    detector_confidence: float
    source_video_hash: str
    class_id: int = 0  # 0 = player / person
    nms_kept: bool = True

    @property
    def conf(self) -> float:
        return self.detector_confidence

    @property
    def composite_key(self) -> str:
        return make_detection_key(self.sequence_id, self.frame_id, self.det_idx)

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))

    @property
    def width(self) -> float:
        return max(0.0, float(self.x2) - float(self.x1))

    @property
    def height(self) -> float:
        return max(0.0, float(self.y2) - float(self.y1))

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x1 + self.width / 2.0, self.y1 + self.height / 2.0)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# B. Embedding Contract
# ---------------------------------------------------------------------------

@dataclass
class EmbeddingRecord:
    """
    Appearance descriptor contract for a single detection crop.
    Explicitly distinguishes valid embeddings from unavailable/skipped descriptors.
    """
    sequence_id: str
    frame_id: int
    det_idx: int
    embedding_backend: str
    checkpoint_hash: str
    embedding_dimension: int          # D per part (e.g. 512)
    part_count: int                   # K parts (e.g. 6)
    part_ids: List[int]
    embedding: Optional[List[float]] = None  # flattened (K * D) or None if unavailable
    part_visibility: Optional[List[float]] = None  # length K in [0, 1]
    embed_valid: bool = False
    appearance_quality: float = 0.0
    crop_height: float = 0.0
    crop_width: float = 0.0
    preprocessing_version: str = "torchreid_imagenet_v1"
    embed_skip_reason: str = ""       # e.g. "below_min_height", "crop_oob", "model_nan"

    # Optional quality telemetry attributes from crop_gate
    crop_flagged: bool = False
    crop_badness: float = 0.0
    crop_multi_person: bool = False
    crop_blur_var: float = 0.0
    crop_trunc_frac: float = 0.0

    @property
    def composite_key(self) -> str:
        return make_detection_key(self.sequence_id, self.frame_id, self.det_idx)

    def is_usable_descriptor(self) -> bool:
        """True only if descriptor is explicitly valid, present, and numerically sound."""
        if not self.embed_valid or self.embedding is None:
            return False
        if len(self.embedding) != (self.part_count * self.embedding_dimension):
            return False
        # Fast non-finite & zero-norm check
        arr = np.asarray(self.embedding, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            return False
        norm = float(np.linalg.norm(arr))
        return norm > 1e-6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# C. Tracklet Observation Contract
# ---------------------------------------------------------------------------

@dataclass
class TrackletObservationRecord:
    """
    Frame-level association record emitted by an online tracker.
    Distinguishes genuine detector observations from synthetic/backfilled rows.
    """
    sequence_id: str
    tracker_name: str                  # e.g. "deep_eiou", "boosttrack"
    tracker_version: str               # e.g. "1.0.0"
    tracker_run_id: str
    tracklet_id: int
    frame_id: int
    det_idx: int                       # -1 if synthetic / backfilled
    x1: float
    y1: float
    x2: float
    y2: float
    detector_confidence: float
    observation_status: str            # "confirmed", "tentative", "lost"
    is_synthetic: bool = False         # True for interpolated or backfilled boxes
    box_source: str = "original"       # "original", "kalman", "interp", "optflow"
    source_detection_key: Optional[str] = None

    @property
    def conf(self) -> float:
        return self.detector_confidence

    @property
    def tracklet_key(self) -> str:
        return make_tracklet_key(self.sequence_id, self.tracklet_id)

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# D. Tracklet Summary Contract
# ---------------------------------------------------------------------------

@dataclass
class TrackletSummaryRecord:
    """
    Aggregated trajectory and observation summary of an online tracklet.
    Forms the baseline node representation for long-term Re-ID association.
    """
    sequence_id: str
    tracklet_id: int
    start_frame: int
    end_frame: int
    observation_count: int             # total observations
    original_det_count: int            # count excluding synthetic rows
    source_detection_keys: List[str]   # ordered list of detection keys
    duration_frames: int
    first_box: Tuple[float, float, float, float]
    last_box: Tuple[float, float, float, float]
    first_center: Tuple[float, float]
    last_center: Tuple[float, float]
    trajectory_summary: Dict[str, Any] # mean speed, displacement, direction vector
    motion_reliability: float          # in [0, 1] based on gaps and continuity
    appearance_quality_summary: Dict[str, Any]  # valid crop count, mean q, mean h
    tracker_config_hash: str
    creation_reason: str = "birth"
    termination_reason: str = "max_age_exceeded"

    @property
    def conf(self) -> float:
        return self.detector_confidence

    @property
    def tracklet_key(self) -> str:
        return make_tracklet_key(self.sequence_id, self.tracklet_id)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# E. Identity Exemplar Contract
# ---------------------------------------------------------------------------

@dataclass
class IdentityExemplarRecord:
    """
    A single high-quality appearance exemplar stored in the multi-exemplar gallery.
    Maintains provenance and selection criteria; never uses unverified EMA pooling.
    """
    identity_or_tracklet_key: str
    exemplar_id: int                   # 0 to K-1 (K <= 5)
    source_detection_key: str
    frame_id: int
    part_count: int
    embedding_dimension: int
    embedding: List[float]             # flattened (K * D) L2-normalized parts
    part_visibility: List[float]       # per-part visibility in [0, 1]
    crop_dimensions: Tuple[int, int]   # (height, width)
    appearance_quality: float          # q in [0, 1]
    detector_confidence: float
    blur_var: float
    truncation_frac: float
    is_multi_person: bool
    selection_reason: str              # e.g. "initial_high_q", "temporal_diversity"
    gallery_update_provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# F. Candidate Pair Contract
# ---------------------------------------------------------------------------

@dataclass
class CandidatePairRecord:
    """
    A directed candidate edge between an earlier tracklet (src) and a later tracklet (dst).
    Carries engineered multi-cue feature evidence and reliability weights.
    """
    candidate_id: str
    sequence_id: str
    source_tracklet_key: str
    target_tracklet_key: str
    source_tracklet_id: int
    target_tracklet_id: int
    gap_frames: int                    # dst.start_frame - src.end_frame
    gap_seconds: float
    candidate_generation_reason: str   # e.g. "temporal_spatial_window"
    
    # Appearance cue evidence
    appearance_available: bool
    appearance_features: Dict[str, float]      # cos_sim, masked_cos, unmasked_cos, part_agreement
    
    # Motion cue evidence
    motion_features: Dict[str, float]          # velocity_consistency, endpoint_displacement, speed
    
    # Spatial cue evidence
    spatial_features: Dict[str, float]         # pixel_distance, scale_ratio, pitch_distance_m
    
    # Temporal cue evidence
    temporal_features: Dict[str, float]        # normalized_gap, gap_category
    
    # Quality and context features
    observation_quality_features: Dict[str, float]  # src_q, dst_q, joint_q, mean_crop_h
    
    # Cue reliabilities in [0, 1]
    cue_reliabilities: Dict[str, float]        # r_app, r_motion, r_spatial, r_temporal
    missing_cue_mask: Dict[str, bool]          # flags indicating unobserved/missing cues
    
    # Hard constraints
    cannot_link: bool                          # True if co-present or forbidden
    cannot_link_reason: Optional[str] = None   # "co_present_overlap", "forbidden_pair", etc.
    eligible: bool = True                      # False if hard-gated out
    exclusion_reason: Optional[str] = None     # Reason if not eligible

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# G. Association Decision Contract
# ---------------------------------------------------------------------------

@dataclass
class AssociationDecisionRecord:
    """
    The auditable association decision record for a candidate pair.
    Contains raw and calibrated probabilities, thresholds, and exact reason codes.
    """
    decision_id: str
    candidate_id: str
    source_tracklet_id: int
    target_tracklet_id: int
    raw_score: float                   # logit or raw linear score
    raw_probability: float             # sigmoid(raw_score)
    calibrated_probability: float      # P(same player | evidence) in [0, 1]
    auto_link_threshold: float         # default 0.98
    review_threshold: float            # default 0.80
    ambiguity_margin: float            # margin required between top-1 and top-2
    cue_reliabilities: Dict[str, float]
    hard_gate_outcomes: Dict[str, bool]
    assignment_result: str             # "assigned", "unassigned", "competing_better_match"
    decision: str                      # "LINK", "REJECT", "ABSTAIN"
    reason_codes: List[str]            # e.g. ["CONFIRMED_HIGH_PROB"], ["BELOW_AUTO_LINK_THRESHOLD"]
    model_checkpoint_sha256: str
    config_hash: str
    review_status: str = "unreviewed"  # "unreviewed", "confirmed", "corrected"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# H. Canonical Identity Contract
# ---------------------------------------------------------------------------

@dataclass
class CanonicalIdentityRecord:
    """
    Final canonical player identity post-reconciliation.
    Maintains a strictly reversible lineage to original online tracklet IDs.
    """
    sequence_id: str
    canonical_identity_id: int
    original_tracklet_ids: List[int]
    accepted_merge_edges: List[Tuple[int, int]]   # list of (src_id, dst_id)
    merge_lineage: List[Dict[str, Any]]           # detailed transition history
    identity_group_validation_status: str         # "VALID_ACYCLIC", "VALID_SOLITARY"
    cannot_link_violation_count: int = 0
    mean_match_probability: float = 1.0
    canonical_confidence_summary: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# src/exp_det_track/contracts/validators.py
"""
Shared Schema Validators and Integrity Guards for Deep-EIoU Reliable Re-ID.

Implements strict validation rules across all 15 integrity areas specified in
SportsAlgo_ReID_PRD_Final.docx:
  1. Duplicate composite keys
  2. Missing / unexpected detection references
  3. Invalid bounding box coordinates
  4. Invalid frame IDs and time ordering
  5. Invalid embedding dimensions
  6. Non-finite embeddings
  7. Zero-norm embeddings
  8. Invalid part-visibility vectors
  9. Invalid probability ranges
  10. Invalid cue-reliability ranges
  11. Incorrect tracker / experiment identifiers
  12. Synthetic detection misuse
  13. Invalid canonical identity mappings
  14. Invalid decision states
  15. Missing required provenance

All failures produce structured ValidationError objects indicating entity, rule,
message, and severity (FATAL vs RECOVERABLE). Critical identity mismatches fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .schemas import (
    DetectionRecord,
    EmbeddingRecord,
    TrackletObservationRecord,
    TrackletSummaryRecord,
    IdentityExemplarRecord,
    CandidatePairRecord,
    AssociationDecisionRecord,
    CanonicalIdentityRecord,
)


class Severity(str, Enum):
    FATAL = "FATAL"
    RECOVERABLE = "RECOVERABLE"
    WARNING = "WARNING"


@dataclass(frozen=True)
class ValidationError:
    rule_id: str
    entity_key: str
    message: str
    severity: Severity = Severity.FATAL

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "entity_key": self.entity_key,
            "message": self.message,
            "severity": self.severity.value,
        }


class ValidationException(Exception):
    def __init__(self, errors: Sequence[ValidationError]):
        self.errors = list(errors)
        fatals = [e for e in errors if e.severity == Severity.FATAL]
        msg = f"Validation failed with {len(fatals)} FATAL and {len(errors) - len(fatals)} other errors:\n"
        msg += "\n".join(f"  [{e.severity.value}] {e.rule_id} ({e.entity_key}): {e.message}" for e in errors[:10])
        if len(errors) > 10:
            msg += f"\n  ... and {len(errors) - 10} more errors."
        super().__init__(msg)


def validate_detection_record(
    det: DetectionRecord,
    seen_keys: Optional[Set[str]] = None,
    frame_width: Optional[int] = None,
    frame_height: Optional[int] = None,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    key = det.composite_key

    # Rule 1: Duplicate composite key detection
    if seen_keys is not None:
        if key in seen_keys:
            errors.append(ValidationError(
                rule_id="RULE-01-DUP-KEY",
                entity_key=key,
                message=f"Duplicate detection key: '{key}'.",
                severity=Severity.FATAL,
            ))
        else:
            seen_keys.add(key)

    # Rule 3: Bounding box validity
    if det.x2 <= det.x1:
        errors.append(ValidationError(
            rule_id="RULE-03-BBOX-COORDS",
            entity_key=key,
            message=f"Degenerate horizontal extent: x2 ({det.x2}) <= x1 ({det.x1}).",
            severity=Severity.FATAL,
        ))
    if det.y2 <= det.y1:
        errors.append(ValidationError(
            rule_id="RULE-03-BBOX-COORDS",
            entity_key=key,
            message=f"Degenerate vertical extent: y2 ({det.y2}) <= y1 ({det.y1}).",
            severity=Severity.FATAL,
        ))

    coords = [det.x1, det.y1, det.x2, det.y2]
    if not all(np.isfinite(c) for c in coords):
        errors.append(ValidationError(
            rule_id="RULE-03-BBOX-COORDS",
            entity_key=key,
            message=f"Non-finite coordinates: {[c for c in coords if not np.isfinite(c)]}.",
            severity=Severity.FATAL,
        ))

    # Bounded coordinates if frame dimensions provided
    if frame_width is not None and frame_height is not None:
        margin = 50.0
        if det.x1 < -margin or det.y1 < -margin or det.x2 > frame_width + margin or det.y2 > frame_height + margin:
            errors.append(ValidationError(
                rule_id="RULE-03-BBOX-COORDS",
                entity_key=key,
                message=f"Bbox ({det.x1}, {det.y1}, {det.x2}, {det.y2}) out of frame ({frame_width}x{frame_height}) + margin.",
                severity=Severity.FATAL,
            ))

    # Confidence range
    if not np.isfinite(det.detector_confidence) or det.detector_confidence < 0.0 or det.detector_confidence > 1.0:
        errors.append(ValidationError(
            rule_id="RULE-03-BBOX-COORDS",
            entity_key=key,
            message=f"detector_confidence {det.detector_confidence} outside [0.0, 1.0].",
            severity=Severity.FATAL,
        ))

    # Rule 4: Frame and det_idx non-negativity
    if det.frame_id < 0 or det.det_idx < 0:
        errors.append(ValidationError(
            rule_id="RULE-04-FRAME-ORDER",
            entity_key=key,
            message=f"Negative frame_id ({det.frame_id}) or det_idx ({det.det_idx}).",
            severity=Severity.FATAL,
        ))

    # Rule 15: Required provenance
    if not det.sequence_id or not det.source_video_hash:
        errors.append(ValidationError(
            rule_id="RULE-15-PROVENANCE",
            entity_key=key,
            message="Detection missing sequence_id or source_video_hash provenance.",
            severity=Severity.FATAL,
        ))

    return errors


def validate_embedding_record(
    emb: EmbeddingRecord,
    expected_dim: Optional[int] = None,
    expected_parts: Optional[int] = None,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    key = emb.composite_key

    # Skip deep tensor inspection if descriptor is explicitly marked unavailable
    if not emb.embed_valid:
        if not emb.embed_skip_reason:
            errors.append(ValidationError(
                rule_id="RULE-15-PROVENANCE",
                entity_key=key,
                message="Embedding marked invalid (embed_valid=False) but embed_skip_reason is empty.",
                severity=Severity.RECOVERABLE,
            ))
        return errors

    if emb.embedding is None:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=key,
            message="embed_valid=True but embedding vector is None.",
            severity=Severity.FATAL,
        ))
        return errors

    # Rule 5: Embedding dimensions discovery & validation
    actual_len = len(emb.embedding)
    exp_len = emb.part_count * emb.embedding_dimension
    if actual_len != exp_len:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=key,
            message=f"Embedding length mismatch: len={actual_len} != {emb.part_count} * {emb.embedding_dimension} ({exp_len}).",
            severity=Severity.FATAL,
        ))

    if expected_dim is not None and emb.embedding_dimension != expected_dim:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=key,
            message=f"Dimension mismatch vs verified checkpoint: {emb.embedding_dimension} != {expected_dim}.",
            severity=Severity.FATAL,
        ))

    if expected_parts is not None and emb.part_count != expected_parts:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=key,
            message=f"Part count mismatch vs verified checkpoint: {emb.part_count} != {expected_parts}.",
            severity=Severity.FATAL,
        ))

    # Rule 6: Non-finite values
    arr = np.asarray(emb.embedding, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        errors.append(ValidationError(
            rule_id="RULE-06-NON-FINITE-EMB",
            entity_key=key,
            message="Embedding vector contains NaN or Inf values.",
            severity=Severity.FATAL,
        ))

    # Rule 7: Zero-norm embedding
    if float(np.linalg.norm(arr)) < 1e-6:
        errors.append(ValidationError(
            rule_id="RULE-07-ZERO-NORM-EMB",
            entity_key=key,
            message="Embedding vector has near-zero L2 norm (< 1e-6); uninformative descriptor.",
            severity=Severity.FATAL,
        ))

    # Rule 8: Part-visibility bounds
    if emb.part_visibility is not None:
        if len(emb.part_visibility) != emb.part_count:
            errors.append(ValidationError(
                rule_id="RULE-08-PART-VIS",
                entity_key=key,
                message=f"Part visibility length ({len(emb.part_visibility)}) != part_count ({emb.part_count}).",
                severity=Severity.FATAL,
            ))
        else:
            vis_arr = np.asarray(emb.part_visibility, dtype=np.float32)
            if not np.all(np.isfinite(vis_arr)) or np.any(vis_arr < -1e-4) or np.any(vis_arr > 1.0001):
                errors.append(ValidationError(
                    rule_id="RULE-08-PART-VIS",
                    entity_key=key,
                    message=f"Part visibility contains out-of-bound or non-finite values (min={vis_arr.min():.2f}, max={vis_arr.max():.2f}).",
                    severity=Severity.FATAL,
                ))

    # Rule 15: Checkpoint hash provenance
    if not emb.checkpoint_hash:
        errors.append(ValidationError(
            rule_id="RULE-15-PROVENANCE",
            entity_key=key,
            message="Embedding record missing checkpoint_hash provenance.",
            severity=Severity.FATAL,
        ))

    return errors


def validate_tracklet_observation(
    obs: TrackletObservationRecord,
    valid_detection_keys: Optional[Set[str]] = None,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    obs_key = f"{obs.tracklet_key}:f{obs.frame_id}"

    # Rule 11: Tracker identification
    if not obs.tracker_name or not obs.tracker_version or not obs.tracker_run_id:
        errors.append(ValidationError(
            rule_id="RULE-11-TRACKER-ID",
            entity_key=obs_key,
            message="Tracklet observation missing tracker_name, tracker_version, or tracker_run_id.",
            severity=Severity.FATAL,
        ))

    # Rule 12: Synthetic detection misuse
    if obs.is_synthetic:
        if obs.box_source == "original":
            errors.append(ValidationError(
                rule_id="RULE-12-SYNTHETIC-MISUSE",
                entity_key=obs_key,
                message="Observation has is_synthetic=True but box_source is 'original'.",
                severity=Severity.FATAL,
            ))
        if obs.det_idx != -1:
            errors.append(ValidationError(
                rule_id="RULE-12-SYNTHETIC-MISUSE",
                entity_key=obs_key,
                message=f"Synthetic observation has valid det_idx={obs.det_idx}; must be -1.",
                severity=Severity.RECOVERABLE,
            ))
    else:
        # Rule 2: Non-synthetic observation must match upstream detection key
        if obs.source_detection_key and valid_detection_keys is not None:
            if obs.source_detection_key not in valid_detection_keys:
                errors.append(ValidationError(
                    rule_id="RULE-02-DET-KEY-MISMATCH",
                    entity_key=obs_key,
                    message=f"Source detection key '{obs.source_detection_key}' not found in frozen detection universe.",
                    severity=Severity.FATAL,
                ))

    return errors


def validate_candidate_pair(
    pair: CandidatePairRecord,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    cid = pair.candidate_id

    # Rule 4: Temporal ordering
    if pair.gap_frames < 0:
        errors.append(ValidationError(
            rule_id="RULE-04-FRAME-ORDER",
            entity_key=cid,
            message=f"Candidate pair violates temporal direction: gap_frames={pair.gap_frames} <= 0.",
            severity=Severity.FATAL,
        ))

    # Rule 10: Cue reliabilities in [0, 1]
    for cue_name, r_val in pair.cue_reliabilities.items():
        if not np.isfinite(r_val) or r_val < 0.0 or r_val > 1.0:
            errors.append(ValidationError(
                rule_id="RULE-10-CUE-RELIABILITY",
                entity_key=cid,
                message=f"Cue reliability '{cue_name}' = {r_val} outside [0.0, 1.0].",
                severity=Severity.FATAL,
            ))

    return errors


def validate_association_decision(
    dec: AssociationDecisionRecord,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    did = dec.decision_id

    # Rule 9: Probability range
    if (
        not np.isfinite(dec.calibrated_probability) or
        dec.calibrated_probability < 0.0 or
        dec.calibrated_probability > 1.0
    ):
        errors.append(ValidationError(
            rule_id="RULE-09-PROB-RANGE",
            entity_key=did,
            message=f"calibrated_probability {dec.calibrated_probability} is out of bounds [0.0, 1.0].",
            severity=Severity.FATAL,
        ))

    # Rule 14: Valid decision states
    valid_decisions = {"LINK", "REJECT", "ABSTAIN"}
    if dec.decision not in valid_decisions:
        errors.append(ValidationError(
            rule_id="RULE-14-DECISION-STATE",
            entity_key=did,
            message=f"Invalid decision '{dec.decision}'. Must be one of {valid_decisions}.",
            severity=Severity.FATAL,
        ))

    if not dec.reason_codes:
        errors.append(ValidationError(
            rule_id="RULE-14-DECISION-STATE",
            entity_key=did,
            message="Decision record has no reason_codes explaining outcome.",
            severity=Severity.RECOVERABLE,
        ))

    # Rule 15: Provenance
    if not dec.model_checkpoint_sha256 or not dec.config_hash:
        errors.append(ValidationError(
            rule_id="RULE-15-PROVENANCE",
            entity_key=did,
            message="Decision record missing checkpoint SHA-256 or config hash provenance.",
            severity=Severity.FATAL,
        ))

    return errors


def validate_canonical_identity(
    cid_rec: CanonicalIdentityRecord,
    tracklet_copresence_map: Optional[Dict[Tuple[int, int], bool]] = None,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    cid = f"{cid_rec.sequence_id}:canon_{cid_rec.canonical_identity_id}"

    # Rule 13: Canonical identity mapping consistency
    if len(cid_rec.original_tracklet_ids) == 0:
        errors.append(ValidationError(
            rule_id="RULE-13-CANONICAL-MAP",
            entity_key=cid,
            message="Canonical identity has zero associated original tracklet IDs.",
            severity=Severity.FATAL,
        ))

    # Check for duplicate tracklet assignments in same canonical identity
    if len(cid_rec.original_tracklet_ids) != len(set(cid_rec.original_tracklet_ids)):
        errors.append(ValidationError(
            rule_id="RULE-13-CANONICAL-MAP",
            entity_key=cid,
            message="Canonical identity contains duplicate tracklet IDs in its member set.",
            severity=Severity.FATAL,
        ))

    # Cannot-link validation across all member pairs
    if tracklet_copresence_map is not None and len(cid_rec.original_tracklet_ids) > 1:
        members = sorted(cid_rec.original_tracklet_ids)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pair = (members[i], members[j])
                if tracklet_copresence_map.get(pair, False):
                    errors.append(ValidationError(
                        rule_id="RULE-13-CANONICAL-MAP",
                        entity_key=cid,
                        message=f"CRITICAL: Cannot-link violation in canonical identity group! Tracklets {pair[0]} and {pair[1]} co-exist in same frame.",
                        severity=Severity.FATAL,
                    ))

    return errors


def validate_identity_exemplar(
    ex: IdentityExemplarRecord,
    max_exemplars: int = 5,
    expected_dim: Optional[int] = None,
    expected_parts: Optional[int] = None,
) -> List[ValidationError]:
    errors: List[ValidationError] = []
    ex_key = f"{ex.identity_or_tracklet_key}:ex_{ex.exemplar_id}"

    # Capacity bound
    if ex.exemplar_id < 0 or ex.exemplar_id >= max_exemplars:
        errors.append(ValidationError(
            rule_id="RULE-16-EXEMPLAR-CAPACITY",
            entity_key=ex_key,
            message=f"exemplar_id {ex.exemplar_id} exceeds gallery capacity [0, {max_exemplars - 1}].",
            severity=Severity.FATAL,
        ))

    # Appearance quality range
    if not np.isfinite(ex.appearance_quality) or ex.appearance_quality < 0.0 or ex.appearance_quality > 1.0:
        errors.append(ValidationError(
            rule_id="RULE-10-QUALITY-RANGE",
            entity_key=ex_key,
            message=f"appearance_quality {ex.appearance_quality} outside [0.0, 1.0].",
            severity=Severity.FATAL,
        ))

    # Embedding dimension
    actual_len = len(ex.embedding)
    exp_len = ex.part_count * ex.embedding_dimension
    if actual_len != exp_len:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=ex_key,
            message=f"Exemplar embedding length mismatch: {actual_len} != {ex.part_count} * {ex.embedding_dimension}.",
            severity=Severity.FATAL,
        ))

    if expected_dim is not None and ex.embedding_dimension != expected_dim:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=ex_key,
            message=f"Exemplar embedding_dimension {ex.embedding_dimension} != expected {expected_dim}.",
            severity=Severity.FATAL,
        ))

    if expected_parts is not None and ex.part_count != expected_parts:
        errors.append(ValidationError(
            rule_id="RULE-05-EMB-DIMS",
            entity_key=ex_key,
            message=f"Exemplar part_count {ex.part_count} != expected {expected_parts}.",
            severity=Severity.FATAL,
        ))

    # Numerical finiteness and non-zero norm
    arr = np.asarray(ex.embedding, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        errors.append(ValidationError(
            rule_id="RULE-06-NON-FINITE-EMB",
            entity_key=ex_key,
            message="Exemplar embedding contains NaN or Inf values.",
            severity=Severity.FATAL,
        ))
    elif float(np.linalg.norm(arr)) < 1e-6:
        errors.append(ValidationError(
            rule_id="RULE-07-ZERO-NORM-EMB",
            entity_key=ex_key,
            message="Exemplar embedding has near-zero L2 norm (< 1e-6).",
            severity=Severity.FATAL,
        ))

    # Source detection key provenance
    if not ex.source_detection_key:
        errors.append(ValidationError(
            rule_id="RULE-15-PROVENANCE",
            entity_key=ex_key,
            message="Exemplar missing source_detection_key provenance.",
            severity=Severity.FATAL,
        ))

    return errors


def validate_tracklet_gallery(
    gallery_id: str,
    exemplars: Sequence[IdentityExemplarRecord],
    max_exemplars: int = 5,
) -> List[ValidationError]:
    errors: List[ValidationError] = []

    if len(exemplars) > max_exemplars:
        errors.append(ValidationError(
            rule_id="RULE-16-EXEMPLAR-CAPACITY",
            entity_key=gallery_id,
            message=f"Gallery {gallery_id} contains {len(exemplars)} exemplars; exceeds maximum {max_exemplars}.",
            severity=Severity.FATAL,
        ))

    # Check for duplicate source detection keys in gallery
    det_keys = [ex.source_detection_key for ex in exemplars]
    if len(det_keys) != len(set(det_keys)):
        errors.append(ValidationError(
            rule_id="RULE-01-DUP-KEYS",
            entity_key=gallery_id,
            message=f"Gallery {gallery_id} contains duplicate source detection keys.",
            severity=Severity.FATAL,
        ))

    # Check exemplar IDs are unique
    ex_ids = [ex.exemplar_id for ex in exemplars]
    if len(ex_ids) != len(set(ex_ids)):
        errors.append(ValidationError(
            rule_id="RULE-16-EXEMPLAR-CAPACITY",
            entity_key=gallery_id,
            message=f"Gallery {gallery_id} contains duplicate exemplar_id assignments.",
            severity=Severity.FATAL,
        ))

    return errors


# ---------------------------------------------------------------------------
# Batch Validator Wrapper
# ---------------------------------------------------------------------------

def validate_all_or_raise(
    errors: Sequence[ValidationError],
    fail_on_fatal: bool = True,
) -> None:
    fatals = [e for e in errors if e.severity == Severity.FATAL]
    if fatals and fail_on_fatal:
        raise ValidationException(errors)

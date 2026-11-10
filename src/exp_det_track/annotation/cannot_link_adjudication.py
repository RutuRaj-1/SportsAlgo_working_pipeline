# src/exp_det_track/annotation/cannot_link_adjudication.py
"""
Co-Presence Evidence and Cannot-Link Adjudication Workflow (Prompt 9).

Corrects the Prompt 8 cannot-link classification, establishes strict multi-reviewer
consensus rules, prevents automatic hard cannot-link promotion, and generates
prioritized human annotation templates and status audits.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd

from src.exp_det_track.contracts.annotation_schemas import (
    CoPresenceLabel,
    CoPresenceReviewStatus,
    CannotLinkAnnotationRecord,
    validate_cannot_link_annotation,
)
from src.exp_det_track.identity_reconciliation import CannotLinkCategory

_logger = logging.getLogger("sportsalgo.cannot_link_adjudication")


@dataclass
class CoPresenceAdjudicationConfig:
    """Configuration for co-presence adjudication workflow."""
    require_double_review: bool = True
    sequence_id: str = "test_run"


class CannotLinkAdjudicator:
    """
    Manages co-presence record lifecycle, Prompt 8 classification correction,
    multi-annotator consensus, and verified hard cannot-link promotion.
    """

    def __init__(
        self,
        config: Optional[CoPresenceAdjudicationConfig] = None,
    ) -> None:
        self.config = config or CoPresenceAdjudicationConfig()
        self.annotations: Dict[str, List[CannotLinkAnnotationRecord]] = {}

    def build_correction_audit(
        self,
        df_prompt8_co_presence: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Audit and correct Prompt 8 co-presence records:
        - 124 ambiguous conflicts (48 POTENTIAL + 76 OVERLAPPING) -> NOT_HARD_CANNOT_LINK / PENDING_REVIEW.
        - 1,205 zero-overlap records -> GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION (is_hard = False).
        - Total hard cannot-links = 0 until verified by human review.
        """
        rows: List[Dict[str, Any]] = []

        for _, r in df_prompt8_co_presence.iterrows():
            cid = str(r["conflict_id"])
            p8_cat = str(r["category"])
            p8_hard = bool(r["is_hard_cannot_link"])
            max_iou = float(r["max_iou"])
            min_dist = float(r["min_distance_px"])
            common_frames = int(r["common_frames_count"])

            corrected_cat: str
            corrected_hard: bool = False
            priority_tier: str
            review_reason: str

            if p8_cat == "POTENTIAL_CO_PRESENCE_CONFLICT" or (0.0 < max_iou <= 0.10):
                corrected_cat = CannotLinkCategory.POTENTIAL_CO_PRESENCE_CONFLICT.value
                priority_tier = "PRIORITY_1_CRITICAL"
                review_reason = "Boundary contact crossing; review-only to rule out bounding box split"

            elif p8_cat == "OVERLAPPING_BOXES_AMBIGUOUS" or (0.10 < max_iou <= 0.50):
                corrected_cat = CannotLinkCategory.OVERLAPPING_BOXES_AMBIGUOUS.value
                priority_tier = "PRIORITY_1_CRITICAL"
                review_reason = "Occlusion/collision overlap; review-only to rule out identity confusion"

            elif max_iou > 0.50:
                corrected_cat = CannotLinkCategory.DUPLICATE_DETECTION_SUSPECTED.value
                priority_tier = "PRIORITY_1_CRITICAL"
                review_reason = "High bounding box overlap; potential duplicate detection"

            else:
                # max_iou == 0.0
                corrected_cat = CannotLinkCategory.GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION.value
                priority_tier = "PRIORITY_2_HIGH"
                review_reason = "Zero bounding box overlap; geometrically supported pending independent human verification"

            rows.append({
                "conflict_id": cid,
                "tracklet_id_a": int(r["tracklet_id_a"]),
                "tracklet_id_b": int(r["tracklet_id_b"]),
                "tracklet_key_a": str(r["tracklet_key_a"]),
                "tracklet_key_b": str(r["tracklet_key_b"]),
                "common_frames_count": common_frames,
                "max_iou": max_iou,
                "min_distance_px": min_dist,
                "prompt8_reported_category": p8_cat,
                "prompt8_reported_is_hard": p8_hard,
                "corrected_category": corrected_cat,
                "corrected_is_hard": corrected_hard,
                "annotation_priority": priority_tier,
                "correction_explanation": review_reason,
                "verification_status": "UNREVIEWED",
            })

        df_corrected = pd.DataFrame(rows)
        # Sort so that Priority 1 (ambiguous cases) appear first
        prio_order = {"PRIORITY_1_CRITICAL": 0, "PRIORITY_2_HIGH": 1}
        df_corrected["_sort"] = df_corrected["annotation_priority"].map(prio_order)
        df_corrected = df_corrected.sort_values(by=["_sort", "max_iou", "min_distance_px"], ascending=[True, False, True]).drop(columns=["_sort"])
        return df_corrected

    def export_cannot_link_template(
        self,
        df_corrected_audit: pd.DataFrame,
        output_csv_path: Path,
    ) -> pd.DataFrame:
        """
        Export human review template CSV for co-presence records.
        """
        rows = []
        for _, r in df_corrected_audit.iterrows():
            rows.append({
                "conflict_id": r["conflict_id"],
                "tracklet_id_a": r["tracklet_id_a"],
                "tracklet_id_b": r["tracklet_id_b"],
                "tracklet_key_a": r["tracklet_key_a"],
                "tracklet_key_b": r["tracklet_key_b"],
                "common_frames_count": r["common_frames_count"],
                "max_iou": r["max_iou"],
                "min_distance_px": r["min_distance_px"],
                "corrected_category": r["corrected_category"],
                "annotation_priority": r["annotation_priority"],
                # Human review fields (initially blank)
                "annotator_id_1": "",
                "co_presence_label_1": "",     # DISTINCT_SIMULTANEOUS_PLAYERS | POSSIBLE_DUPLICATE_DETECTION | OVERLAPPING_PLAYER_BOXES | SAME_PLAYER_SPLIT_TRACK | UNKNOWN
                "confidence_1": "",            # HIGH | MEDIUM | LOW
                "notes_1": "",
                "annotator_id_2": "",
                "co_presence_label_2": "",
                "confidence_2": "",
                "notes_2": "",
                "adjudicator_id": "",
                "adjudicated_label": "",
                "adjudication_notes": "",
                "consensus_status": "UNREVIEWED",  # UNREVIEWED | SINGLE_REVIEW | AGREED | DISAGREED | ADJUDICATED
                "is_verified_hard_cannot_link": False,
            })

        df = pd.DataFrame(rows)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv_path, index=False)
        _logger.info("Exported cannot-link annotation template: %s (%d rows)", output_csv_path, len(df))
        return df

    def evaluate_consensus(
        self,
        label_1: Optional[str],
        label_2: Optional[str],
        adjudicated_label: Optional[str] = None,
    ) -> Tuple[CoPresenceReviewStatus, bool]:
        """
        Evaluate multi-annotator consensus under strict Prompt 9 promotion rule:
        - 0 reviews -> UNREVIEWED, is_hard = False
        - 1 review -> SINGLE_REVIEW_PENDING_VERIFICATION, is_hard = False
        - 2 reviews in agreement on DISTINCT_SIMULTANEOUS_PLAYERS -> AGREED_VERIFIED_DISTINCT, is_hard = True
        - 2 reviews in disagreement -> DISAGREEMENT_REQUIRES_ADJUDICATION, is_hard = False
        - Adjudicated distinct -> ADJUDICATED_VERIFIED_DISTINCT, is_hard = True
        - Other labels (UNKNOWN, DUPLICATE) -> INSUFFICIENT_EVIDENCE / review-only, is_hard = False
        """
        l1 = label_1.strip() if label_1 else None
        l2 = label_2.strip() if label_2 else None
        adj = adjudicated_label.strip() if adjudicated_label else None

        if adj:
            if adj == CoPresenceLabel.DISTINCT_SIMULTANEOUS_PLAYERS.value:
                return CoPresenceReviewStatus.ADJUDICATED_VERIFIED_DISTINCT, True
            else:
                return CoPresenceReviewStatus.INSUFFICIENT_EVIDENCE, False

        if not l1 and not l2:
            return CoPresenceReviewStatus.UNREVIEWED, False

        if (l1 and not l2) or (l2 and not l1):
            return CoPresenceReviewStatus.SINGLE_REVIEW_PENDING_VERIFICATION, False

        if l1 == l2:
            if l1 == CoPresenceLabel.DISTINCT_SIMULTANEOUS_PLAYERS.value:
                return CoPresenceReviewStatus.AGREED_VERIFIED_DISTINCT, True
            else:
                return CoPresenceReviewStatus.INSUFFICIENT_EVIDENCE, False
        else:
            return CoPresenceReviewStatus.DISAGREEMENT_REQUIRES_ADJUDICATION, False


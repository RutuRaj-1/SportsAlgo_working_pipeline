# src/exp_det_track/annotation/candidate_workflow.py
"""
Candidate Identity Annotation Workflow and Master Pair Inventory Builder (Prompt 9).

Reconciles the complete 91-tracklet unordered pairwise space (4,095 pairs),
partitions candidate batches, performs stratified rejected-pair sampling,
and exports reproducible annotation templates and inventories.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd

from src.exp_det_track.contracts.annotation_schemas import (
    IdentityLabel,
    AnnotationConfidence,
    AnnotationReviewStatus,
    AnnotationPriority,
    MasterPairCategory,
    MasterPairRecord,
)
from src.exp_det_track.contracts.schemas import make_tracklet_key

_logger = logging.getLogger("sportsalgo.candidate_workflow")


@dataclass
class StratifiedSamplerConfig:
    """Configuration for stratified sampling of long-gap rejected pairs (Batch 3)."""
    target_sample_size: int = 150
    random_seed: int = 42
    gap_bins: Tuple[Tuple[int, int], ...] = (
        (151, 250),
        (251, 400),
        (401, 768),
    )


class CandidateAnnotationWorkflow:
    """
    Constructs the master unordered pair inventory (4,095 pairs) and prepares
    standardized annotation batches for human identity review.
    """

    def __init__(
        self,
        sampler_config: Optional[StratifiedSamplerConfig] = None,
        sequence_id: str = "test_run",
    ) -> None:
        self.sampler_config = sampler_config or StratifiedSamplerConfig()
        self.sequence_id = sequence_id

    def build_master_pair_inventory(
        self,
        df_semantics: pd.DataFrame,
        df_gallery_summary: pd.DataFrame,
        df_features: Optional[pd.DataFrame] = None,
    ) -> List[MasterPairRecord]:
        """
        Build exhaustive 4,095-row unordered pair inventory across 91 tracklets.

        Parameters:
            df_semantics: Prompt 7 candidate_semantics_audit.parquet (8,190 directed pairs).
            df_gallery_summary: Prompt 5 tracklet_gallery_summary.parquet (91 tracklets).
            df_features: Optional Prompt 6 candidate_pair_features.parquet (8,190 rows).

        Returns:
            List of 4,095 MasterPairRecord instances.
        """
        # Map gallery status
        gallery_map: Dict[int, str] = {}
        for _, r in df_gallery_summary.iterrows():
            tid = int(r["tracklet_id"])
            st = str(r["gallery_status"])
            gallery_map[tid] = st

        # Group directed semantics by unordered pair (min_id, max_id)
        unordered_directed: Dict[Tuple[int, int], List[Dict[str, Any]]] = {}
        for _, r in df_semantics.iterrows():
            s_id = int(r["source_tracklet_id"])
            t_id = int(r["target_tracklet_id"])
            pair_key = (min(s_id, t_id), max(s_id, t_id))
            if pair_key not in unordered_directed:
                unordered_directed[pair_key] = []
            unordered_directed[pair_key].append(r.to_dict())

        if len(unordered_directed) != 4095:
            raise ValueError(f"Expected exactly 4,095 unordered pairs, got {len(unordered_directed)}")

        # Build feature lookup if provided
        feat_map: Dict[Tuple[int, int], Dict[str, Any]] = {}
        if df_features is not None:
            for _, r in df_features.iterrows():
                s_id = int(r["source_tracklet_id"])
                t_id = int(r["target_tracklet_id"])
                feat_map[(s_id, t_id)] = r.to_dict()

        master_records: List[MasterPairRecord] = []

        for (id_a, id_b), directed_records in sorted(unordered_directed.items()):
            pair_id = f"pair_{id_a:04d}_{id_b:04d}"
            key_a = make_tracklet_key(self.sequence_id, id_a)
            key_b = make_tracklet_key(self.sequence_id, id_b)

            stat_a = gallery_map.get(id_a, "APPEARANCE_STARVED")
            stat_b = gallery_map.get(id_b, "APPEARANCE_STARVED")

            # Determine gallery combination string
            pair_stats = sorted([stat_a, stat_b])
            if pair_stats == ["CONFIRMED_DIVERSE", "CONFIRMED_DIVERSE"] or pair_stats == ["READY", "READY"]:
                combo = "READY_READY"
            elif "CONFIRMED_DIVERSE" in pair_stats or "READY" in pair_stats:
                if "LIMITED" in pair_stats:
                    combo = "READY_LIMITED"
                else:
                    combo = "READY_STARVED"
            elif pair_stats == ["LIMITED", "LIMITED"]:
                combo = "LIMITED_LIMITED"
            elif "LIMITED" in pair_stats:
                combo = "LIMITED_STARVED"
            else:
                combo = "STARVED_STARVED"

            app_avail = (stat_a != "APPEARANCE_STARVED") and (stat_b != "APPEARANCE_STARVED")

            # Dispositions present in the two directed records
            disps = set(d["disposition"] for d in directed_records)

            forward_src: Optional[int] = None
            forward_dst: Optional[int] = None
            gap_frames: int = 0
            rel: str = "UNKNOWN"
            cat: MasterPairCategory
            prio: AnnotationPriority
            disp_str: str = ""
            existing_cl: Optional[str] = None

            if "VALID_FORWARD_ORIENTATION" in disps:
                cat = MasterPairCategory.BATCH_1_BASELINE_ELIGIBLE
                prio = AnnotationPriority.PRIORITY_1_CRITICAL
                rel = "SEQUENTIAL_FORWARD_VALID"
                fwd = next(d for d in directed_records if d["disposition"] == "VALID_FORWARD_ORIENTATION")
                forward_src = int(fwd["source_tracklet_id"])
                forward_dst = int(fwd["target_tracklet_id"])
                gap_frames = int(fwd.get("gap_frames", 0))
                disp_str = "VALID_FORWARD_ORIENTATION"

            elif "IMAGE_PLANE_SPEED_REVIEW" in disps:
                cat = MasterPairCategory.BATCH_2_SPEED_REVIEW
                prio = AnnotationPriority.PRIORITY_2_HIGH
                rel = "SEQUENTIAL_FORWARD_SPEED_REVIEW"
                fwd = next(d for d in directed_records if d["disposition"] == "IMAGE_PLANE_SPEED_REVIEW")
                forward_src = int(fwd["source_tracklet_id"])
                forward_dst = int(fwd["target_tracklet_id"])
                gap_frames = int(fwd.get("gap_frames", 0))
                disp_str = "IMAGE_PLANE_SPEED_REVIEW"

            elif "GAP_EXCEEDED" in disps:
                cat = MasterPairCategory.BATCH_3_LONG_GAP_REVIEW
                prio = AnnotationPriority.PRIORITY_4_LOW  # Updated later if sampled
                rel = "SEQUENTIAL_FORWARD_GAP_EXCEEDED"
                fwd = next(d for d in directed_records if d["disposition"] == "GAP_EXCEEDED")
                forward_src = int(fwd["source_tracklet_id"])
                forward_dst = int(fwd["target_tracklet_id"])
                gap_frames = int(fwd.get("gap_frames", 0))
                disp_str = "GAP_EXCEEDED"

            elif "TRUE_OBSERVED_CO_PRESENCE" in disps:
                cat = MasterPairCategory.CO_PRESENCE_RECORD
                rel = "TRUE_OBSERVED_CO_PRESENCE"
                fwd = directed_records[0]
                gap_frames = 0
                disp_str = "TRUE_OBSERVED_CO_PRESENCE"
                existing_cl = "GENUINE_COMMON_DETECTION_FRAMES"
                prio = AnnotationPriority.PRIORITY_2_HIGH

            elif "INTERVAL_OVERLAP_WITHOUT_CONFIRMED_CO_PRESENCE" in disps:
                cat = MasterPairCategory.BATCH_4_INTERVAL_OVERLAP
                prio = AnnotationPriority.PRIORITY_1_CRITICAL
                rel = "INTERVAL_OVERLAP_UNCONFIRMED"
                gap_frames = 0
                disp_str = "INTERVAL_OVERLAP_WITHOUT_CONFIRMED_CO_PRESENCE"
                existing_cl = "SPAN_OVERLAP_ZERO_COMMON_FRAMES"

            else:
                raise ValueError(f"Unrecognized dispositions for pair ({id_a}, {id_b}): {disps}")

            rec = MasterPairRecord(
                pair_id=pair_id,
                sequence_id=self.sequence_id,
                tracklet_id_a=id_a,
                tracklet_id_b=id_b,
                tracklet_key_a=key_a,
                tracklet_key_b=key_b,
                temporal_relationship=rel,
                forward_source_id=forward_src,
                forward_target_id=forward_dst,
                temporal_gap_frames=gap_frames,
                candidate_category=cat,
                gallery_status_a=stat_a,
                gallery_status_b=stat_b,
                gallery_status_combination=combo,
                appearance_available=app_avail,
                spatial_motion_available=True,
                disposition=disp_str,
                existing_co_presence_evidence=existing_cl,
                annotation_priority=prio,
                ground_truth_annotation_status="UNREVIEWED",
                inclusion_probability=1.0,
            )
            master_records.append(rec)

        # Execute stratified sampling on Batch 3
        self._apply_stratified_sampling_on_batch_3(master_records)

        return master_records

    def _apply_stratified_sampling_on_batch_3(
        self,
        master_records: List[MasterPairRecord],
    ) -> None:
        """
        Perform reproducible stratified sampling on Batch 3 (1,690 long-gap pairs)
        and record inclusion probabilities.
        """
        batch_3_indices = [
            i for i, r in enumerate(master_records)
            if r.candidate_category == MasterPairCategory.BATCH_3_LONG_GAP_REVIEW
        ]
        if not batch_3_indices:
            return

        # Define stratum keys
        def _get_stratum(r: MasterPairRecord) -> str:
            gap = r.temporal_gap_frames
            gap_bin = "gap_>400"
            for (low, high) in self.sampler_config.gap_bins:
                if low <= gap <= high:
                    gap_bin = f"gap_{low}_{high}"
                    break
            g_tier = "STARVED" if "STARVED" in r.gallery_status_combination else r.gallery_status_combination
            return f"{gap_bin}__{g_tier}"

        strata_map: Dict[str, List[int]] = {}
        for idx in batch_3_indices:
            st = _get_stratum(master_records[idx])
            strata_map.setdefault(st, []).append(idx)

        total_b3 = len(batch_3_indices)
        target_n = min(self.sampler_config.target_sample_size, total_b3)

        rng = np.random.default_rng(self.sampler_config.random_seed)

        # Allocate sample quotas proportionally across strata
        allocated: Dict[str, int] = {}
        for st, idxs in strata_map.items():
            prop = len(idxs) / total_b3
            quota = max(1, int(round(prop * target_n)))
            allocated[st] = min(quota, len(idxs))

        # Sample and assign inclusion probabilities
        for st, idxs in strata_map.items():
            q = allocated[st]
            sampled_idxs = set(rng.choice(idxs, size=q, replace=False).tolist())
            prob = q / len(idxs)
            for idx in idxs:
                rec = master_records[idx]
                rec.inclusion_probability = float(round(prob, 4))
                if idx in sampled_idxs:
                    rec.annotation_priority = AnnotationPriority.PRIORITY_3_MEDIUM
                else:
                    rec.annotation_priority = AnnotationPriority.PRIORITY_4_LOW

        _logger.info("Stratified sampling on Batch 3 completed: %d sampled out of %d", sum(allocated.values()), total_b3)

    def export_annotation_template(
        self,
        master_records: List[MasterPairRecord],
        output_csv_path: Path,
        include_priorities: Optional[List[AnnotationPriority]] = None,
    ) -> pd.DataFrame:
        """
        Export human-review template CSV for candidate identity pairs.
        By default includes Priority 1, 2, and 3 pairs (all eligible, speed review,
        interval overlap, and sampled long-gap pairs).
        """
        priors = include_priorities or [
            AnnotationPriority.PRIORITY_1_CRITICAL,
            AnnotationPriority.PRIORITY_2_HIGH,
            AnnotationPriority.PRIORITY_3_MEDIUM,
        ]

        rows = []
        for r in master_records:
            if r.candidate_category == MasterPairCategory.CO_PRESENCE_RECORD:
                continue  # Co-presence handled in dedicated workflow
            if r.annotation_priority in priors:
                rows.append({
                    "pair_id": r.pair_id,
                    "sequence_id": r.sequence_id,
                    "forward_source_id": r.forward_source_id,
                    "forward_target_id": r.forward_target_id,
                    "tracklet_key_a": r.tracklet_key_a,
                    "tracklet_key_b": r.tracklet_key_b,
                    "temporal_gap_frames": r.temporal_gap_frames,
                    "candidate_category": r.candidate_category.value,
                    "gallery_combination": r.gallery_status_combination,
                    "annotation_priority": r.annotation_priority.value,
                    "inclusion_probability": r.inclusion_probability,
                    # Review columns for human annotator (initially blank)
                    "annotator_id": "",
                    "identity_label": "",          # SAME_IDENTITY | DIFFERENT_IDENTITY | UNKNOWN
                    "confidence_level": "",       # HIGH | MEDIUM | LOW
                    "evidence_type": "",          # JERSEY_NUMBER | BODY_BUILD_POSE | etc.
                    "evidence_reference": "",     # e.g. "Frame 45 jersey #7 visible"
                    "notes": "",
                    "review_status": "UNREVIEWED",
                })

        df = pd.DataFrame(rows)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv_path, index=False)
        _logger.info("Exported identity pair annotation template: %s (%d rows)", output_csv_path, len(df))
        return df


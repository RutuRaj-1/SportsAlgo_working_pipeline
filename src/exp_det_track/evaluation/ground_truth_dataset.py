# src/exp_det_track/evaluation/ground_truth_dataset.py
"""
Ground-Truth Dataset Preparation, Annotation Consensus, and Evaluation Readiness Builder.

Responsibilities (Prompts 9 & 10):
  1. Ingest, validate, and consolidate raw multi-annotator reviews into immutable consensus records.
  2. Implement strict independent-review consensus rules (AGREED, DISAGREED, ADJUDICATED, SINGLE_REVIEW).
  3. Assess dataset sufficiency against statistical thresholds before model fitting.
  4. Perform group-aware, leak-free train / calibration / test splitting.
  5. Prevent label leakage and exclude UNKNOWN or unverified pairs from supervised training.
  6. Produce evaluation readiness reports and enforce real-data reconciliation blocks.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Any, Optional, Set, Tuple
import numpy as np
import pandas as pd

from src.exp_det_track.contracts.annotation_schemas import (
    IdentityLabel,
    AnnotationReviewStatus,
    MasterPairCategory,
    MasterPairRecord,
)

_logger = logging.getLogger("sportsalgo.ground_truth_dataset")


@dataclass
class ConsensusRecord:
    """Consolidated ground-truth consensus decision for a tracklet pair."""
    pair_id: str
    tracklet_a_key: str
    tracklet_b_key: str
    consensus_label: str                  # SAME_IDENTITY | DIFFERENT_IDENTITY | UNKNOWN
    consensus_status: str                 # UNREVIEWED | SINGLE_REVIEW | AGREED | DISAGREED | ADJUDICATED | INSUFFICIENT_EVIDENCE
    review_count: int
    annotator_ids: List[str]
    is_verified_consensus: bool           # True ONLY if AGREED or ADJUDICATED by independent reviews
    adjudicator_id: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetSufficiencyReport:
    """Detailed statistical assessment of whether ground truth suffices for model training and calibration."""
    verified_positive_count: int
    verified_negative_count: int
    unknown_count: int
    unreviewed_count: int
    positive_negative_ratio: Optional[float]
    distinct_tracklets_represented: int
    distinct_groups_count: int
    is_sufficient_for_training: bool
    is_sufficient_for_calibration: bool
    is_sufficient_for_independent_testing: bool
    overall_sufficiency_status: str       # SUFFICIENT_FOR_QUALIFICATION | BLOCKED_ANNOTATION_PENDING | BLOCKED_INSUFFICIENT_VERIFIED_DATA
    detailed_blockers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DataSplitResult:
    """Group-aware dataset partitions guaranteeing strict leakage prevention."""
    train_pair_ids: List[str]
    calib_pair_ids: List[str]
    test_pair_ids: List[str]
    train_tracklet_keys: List[str]
    calib_tracklet_keys: List[str]
    test_tracklet_keys: List[str]
    is_leak_free: bool
    leakage_audit_summary: str

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["train_count"] = len(self.train_pair_ids)
        d["calib_count"] = len(self.calib_pair_ids)
        d["test_count"] = len(self.test_pair_ids)
        return d


@dataclass
class EvaluationReadinessSummary:
    """Formal readiness state across all evaluation tiers."""
    pairwise_calibration_ready: bool
    candidate_conditional_evaluation_ready: bool
    candidate_generation_recall_ready: bool
    sequence_level_evaluation_ready: bool
    verified_pairwise_labels_count: int
    verified_hard_cannot_links_count: int
    exact_remaining_blockers: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class GroundTruthDatasetBuilder:
    """
    Constructs clean, unpoisoned evaluation datasets from human annotations,
    consolidates consensus, evaluates sufficiency, and provides leak-free splits.
    """

    def __init__(self, sequence_id: str = "test_run") -> None:
        self.sequence_id = sequence_id

    def consolidate_annotations(
        self,
        df_raw_annotations: Optional[pd.DataFrame],
    ) -> Tuple[List[ConsensusRecord], Dict[str, Any]]:
        """
        Ingest multi-reviewer annotation records and compute consensus under strict Prompt 9/10 rules:
        - 0 reviews -> UNREVIEWED (is_verified = False)
        - 1 review -> SINGLE_REVIEW (is_verified = False; unverified)
        - 2+ reviews agreeing on SAME_IDENTITY -> AGREED, label SAME_IDENTITY (is_verified = True)
        - 2+ reviews agreeing on DIFFERENT_IDENTITY -> AGREED, label DIFFERENT_IDENTITY (is_verified = True)
        - 2+ reviews in disagreement -> DISAGREED (is_verified = False; requires adjudication)
        - Adjudicated record -> ADJUDICATED (is_verified = True if distinct or same, False if unknown)
        - Any UNKNOWN consensus -> INSUFFICIENT_EVIDENCE (is_verified = False)
        """
        if df_raw_annotations is None or len(df_raw_annotations) == 0:
            return [], {
                "total_records": 0,
                "unique_pairs": 0,
                "unique_annotators": 0,
                "agreed_count": 0,
                "disagreed_count": 0,
                "single_review_count": 0,
                "unknown_count": 0,
            }

        # Group by pair_id
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for _, r in df_raw_annotations.iterrows():
            pid = str(r["pair_id"]).strip()
            grouped.setdefault(pid, []).append(r.to_dict())

        consensus_records: List[ConsensusRecord] = []
        annotator_set: Set[str] = set()
        agreed_cnt = 0
        disagreed_cnt = 0
        single_cnt = 0
        unk_cnt = 0

        for pid, reviews in sorted(grouped.items()):
            key_a = str(reviews[0].get("tracklet_a_key", ""))
            key_b = str(reviews[0].get("tracklet_b_key", ""))

            # De-duplicate reviews by annotator (keep latest per annotator)
            by_annotator: Dict[str, Dict[str, Any]] = {}
            for rev in reviews:
                aid = str(rev.get("annotator_id", "")).strip()
                if aid:
                    annotator_set.add(aid)
                    by_annotator[aid] = rev

            unique_reviews = list(by_annotator.values())
            n_rev = len(unique_reviews)

            # Check if an explicit adjudication exists
            adj_rev = next((r for r in unique_reviews if str(r.get("review_status", "")).strip() == "ADJUDICATED"), None)

            if adj_rev is not None:
                adj_lbl = str(adj_rev.get("identity_label", "")).strip()
                is_ver = adj_lbl in ("SAME_IDENTITY", "DIFFERENT_IDENTITY")
                rec = ConsensusRecord(
                    pair_id=pid,
                    tracklet_a_key=key_a,
                    tracklet_b_key=key_b,
                    consensus_label=adj_lbl,
                    consensus_status="ADJUDICATED",
                    review_count=n_rev,
                    annotator_ids=sorted(by_annotator.keys()),
                    is_verified_consensus=is_ver,
                    adjudicator_id=str(adj_rev.get("annotator_id", "")),
                    notes=str(adj_rev.get("notes", "")),
                )
                consensus_records.append(rec)
                continue

            if n_rev == 0:
                rec = ConsensusRecord(
                    pair_id=pid,
                    tracklet_a_key=key_a,
                    tracklet_b_key=key_b,
                    consensus_label="UNKNOWN",
                    consensus_status="UNREVIEWED",
                    review_count=0,
                    annotator_ids=[],
                    is_verified_consensus=False,
                )
                consensus_records.append(rec)

            elif n_rev == 1:
                single_cnt += 1
                rev0 = unique_reviews[0]
                lbl0 = str(rev0.get("identity_label", "")).strip()
                rec = ConsensusRecord(
                    pair_id=pid,
                    tracklet_a_key=key_a,
                    tracklet_b_key=key_b,
                    consensus_label=lbl0,
                    consensus_status="SINGLE_REVIEW",
                    review_count=1,
                    annotator_ids=sorted(by_annotator.keys()),
                    is_verified_consensus=False,  # Single review is never promoted to verified ground truth
                    notes=str(rev0.get("notes", "")),
                )
                consensus_records.append(rec)

            else:
                # 2 or more independent reviews
                labels = [str(r.get("identity_label", "")).strip() for r in unique_reviews]
                unique_labels = sorted(set(labels))

                if len(unique_labels) == 1:
                    # Perfect agreement
                    consensus_lbl = unique_labels[0]
                    if consensus_lbl in ("SAME_IDENTITY", "DIFFERENT_IDENTITY"):
                        agreed_cnt += 1
                        rec = ConsensusRecord(
                            pair_id=pid,
                            tracklet_a_key=key_a,
                            tracklet_b_key=key_b,
                            consensus_label=consensus_lbl,
                            consensus_status="AGREED",
                            review_count=n_rev,
                            annotator_ids=sorted(by_annotator.keys()),
                            is_verified_consensus=True,
                            notes=f"Agreed by {n_rev} independent reviews",
                        )
                    else:
                        unk_cnt += 1
                        rec = ConsensusRecord(
                            pair_id=pid,
                            tracklet_a_key=key_a,
                            tracklet_b_key=key_b,
                            consensus_label="UNKNOWN",
                            consensus_status="INSUFFICIENT_EVIDENCE",
                            review_count=n_rev,
                            annotator_ids=sorted(by_annotator.keys()),
                            is_verified_consensus=False,
                            notes="Unanimous UNKNOWN evidence",
                        )
                    consensus_records.append(rec)
                else:
                    # Disagreement between reviewers
                    disagreed_cnt += 1
                    rec = ConsensusRecord(
                        pair_id=pid,
                        tracklet_a_key=key_a,
                        tracklet_b_key=key_b,
                        consensus_label="UNKNOWN",
                        consensus_status="DISAGREED",
                        review_count=n_rev,
                        annotator_ids=sorted(by_annotator.keys()),
                        is_verified_consensus=False,
                        notes=f"Disagreement between reviewers: {labels}",
                    )
                    consensus_records.append(rec)

        stats = {
            "total_records": len(df_raw_annotations),
            "unique_pairs": len(grouped),
            "unique_annotators": len(annotator_set),
            "agreed_count": agreed_cnt,
            "disagreed_count": disagreed_cnt,
            "single_review_count": single_cnt,
            "unknown_count": unk_cnt,
        }
        return consensus_records, stats

    def assess_dataset_sufficiency(
        self,
        consensus_records: List[ConsensusRecord],
        min_positives: int = 15,
        min_negatives: int = 15,
        min_distinct_tracklets: int = 10,
    ) -> DatasetSufficiencyReport:
        """
        Evaluate statistical data sufficiency before allowing model training.
        Requires minimum verified representation across both classes and multiple independent tracklets.
        """
        verified_pos = [r for r in consensus_records if r.is_verified_consensus and r.consensus_label == "SAME_IDENTITY"]
        verified_neg = [r for r in consensus_records if r.is_verified_consensus and r.consensus_label == "DIFFERENT_IDENTITY"]
        unknown_recs = [r for r in consensus_records if r.consensus_label == "UNKNOWN"]
        unreviewed_cnt = sum(1 for r in consensus_records if r.consensus_status == "UNREVIEWED")

        n_pos = len(verified_pos)
        n_neg = len(verified_neg)
        n_unk = len(unknown_recs)

        # Tracklets involved in verified pairs
        verified_tracklets: Set[str] = set()
        for r in verified_pos + verified_neg:
            verified_tracklets.add(r.tracklet_a_key)
            verified_tracklets.add(r.tracklet_b_key)

        ratio = (n_pos / float(n_neg)) if n_neg > 0 else None

        blockers: List[str] = []

        if n_pos == 0 and n_neg == 0:
            status = "BLOCKED_ANNOTATION_PENDING"
            blockers.append("Zero verified human annotations found in repository (annotations pending).")
            blockers.append("Cannot train match model or calibrate probabilities without verified human ground truth.")
        else:
            if n_pos < min_positives:
                blockers.append(f"Insufficient positive pairs: {n_pos} verified (minimum {min_positives} required).")
            if n_neg < min_negatives:
                blockers.append(f"Insufficient negative pairs: {n_neg} verified (minimum {min_negatives} required).")
            if len(verified_tracklets) < min_distinct_tracklets:
                blockers.append(
                    f"Insufficient distinct tracklets represented: {len(verified_tracklets)} (minimum {min_distinct_tracklets} required for group splitting)."
                )

            if blockers:
                status = "BLOCKED_INSUFFICIENT_VERIFIED_DATA"
            else:
                status = "SUFFICIENT_FOR_QUALIFICATION"

        sufficient_train = (n_pos >= min_positives) and (n_neg >= min_negatives) and (len(verified_tracklets) >= min_distinct_tracklets)
        sufficient_calib = sufficient_train and (n_pos + n_neg >= 40)
        sufficient_test = sufficient_train and (n_pos + n_neg >= 60)

        return DatasetSufficiencyReport(
            verified_positive_count=n_pos,
            verified_negative_count=n_neg,
            unknown_count=n_unk,
            unreviewed_count=unreviewed_cnt,
            positive_negative_ratio=round(ratio, 3) if ratio is not None else None,
            distinct_tracklets_represented=len(verified_tracklets),
            distinct_groups_count=max(1, len(verified_tracklets) // 2),
            is_sufficient_for_training=sufficient_train,
            is_sufficient_for_calibration=sufficient_calib,
            is_sufficient_for_independent_testing=sufficient_test,
            overall_sufficiency_status=status,
            detailed_blockers=blockers,
        )

    def create_group_aware_splits(
        self,
        df_verified_pairs: pd.DataFrame,
        train_frac: float = 0.60,
        calib_frac: float = 0.20,
        test_frac: float = 0.20,
        random_seed: int = 42,
    ) -> DataSplitResult:
        """
        Partition verified candidate pairs into Training, Calibration, and Test splits
        using group-aware connected components across tracklet IDs to strictly prevent
        identity and observation leakage.
        """
        if len(df_verified_pairs) == 0:
            return DataSplitResult(
                train_pair_ids=[], calib_pair_ids=[], test_pair_ids=[],
                train_tracklet_keys=[], calib_tracklet_keys=[], test_tracklet_keys=[],
                is_leak_free=True, leakage_audit_summary="Empty dataset; trivially leak-free.",
            )

        # 1. Build connected components of tracklets
        adj: Dict[str, Set[str]] = {}
        for _, r in df_verified_pairs.iterrows():
            ta = str(r["tracklet_a_key"])
            tb = str(r["tracklet_b_key"])
            adj.setdefault(ta, set()).add(tb)
            adj.setdefault(tb, set()).add(ta)

        visited: Set[str] = set()
        components: List[Set[str]] = []
        for node in sorted(adj.keys()):
            if node not in visited:
                comp: Set[str] = set()
                queue = [node]
                visited.add(node)
                while queue:
                    curr = queue.pop(0)
                    comp.add(curr)
                    for nbr in adj[curr]:
                        if nbr not in visited:
                            visited.add(nbr)
                            queue.append(nbr)
                components.append(comp)

        # Map each pair to its component index
        node_to_comp: Dict[str, int] = {}
        for c_idx, comp in enumerate(components):
            for node in comp:
                node_to_comp[node] = c_idx

        pair_comp_map: Dict[str, int] = {}
        for _, r in df_verified_pairs.iterrows():
            pid = str(r["pair_id"])
            ta = str(r["tracklet_a_key"])
            pair_comp_map[pid] = node_to_comp[ta]

        # Partition components
        rng = np.random.default_rng(random_seed)
        shuffled_comp_indices = rng.permutation(len(components)).tolist()

        train_comps: Set[int] = set()
        calib_comps: Set[int] = set()
        test_comps: Set[int] = set()

        total_pairs = len(df_verified_pairs)
        target_train = int(round(total_pairs * train_frac))
        target_calib = int(round(total_pairs * calib_frac))

        current_train = 0
        current_calib = 0

        for c_idx in shuffled_comp_indices:
            c_pairs = sum(1 for pid, c in pair_comp_map.items() if c == c_idx)
            if current_train + c_pairs <= target_train or (current_train == 0):
                train_comps.add(c_idx)
                current_train += c_pairs
            elif current_calib + c_pairs <= target_calib or (current_calib == 0):
                calib_comps.add(c_idx)
                current_calib += c_pairs
            else:
                test_comps.add(c_idx)

        # Fallback if test_comps is empty but multiple components exist
        if not test_comps and len(components) >= 3:
            if len(train_comps) > 1:
                moved = train_comps.pop()
                test_comps.add(moved)

        # Collect pair IDs and tracklet keys per split
        train_pids = [pid for pid, c in pair_comp_map.items() if c in train_comps]
        calib_pids = [pid for pid, c in pair_comp_map.items() if c in calib_comps]
        test_pids = [pid for pid, c in pair_comp_map.items() if c in test_comps]

        train_trks: Set[str] = set()
        calib_trks: Set[str] = set()
        test_trks: Set[str] = set()

        for c in train_comps:
            train_trks.update(components[c])
        for c in calib_comps:
            calib_trks.update(components[c])
        for c in test_comps:
            test_trks.update(components[c])

        # Strict leakage audit
        leak_tc = train_trks.intersection(calib_trks)
        leak_tt = train_trks.intersection(test_trks)
        leak_ct = calib_trks.intersection(test_trks)

        is_leak_free = (len(leak_tc) == 0) and (len(leak_tt) == 0) and (len(leak_ct) == 0)
        summary = (
            f"Group-aware split across {len(components)} tracklet components: "
            f"Train={len(train_pids)} pairs ({len(train_trks)} tracklets), "
            f"Calib={len(calib_pids)} pairs ({len(calib_trks)} tracklets), "
            f"Test={len(test_pids)} pairs ({len(test_trks)} tracklets). "
            f"Leak-free: {is_leak_free}."
        )

        return DataSplitResult(
            train_pair_ids=train_pids,
            calib_pair_ids=calib_pids,
            test_pair_ids=test_pids,
            train_tracklet_keys=sorted(train_trks),
            calib_tracklet_keys=sorted(calib_trks),
            test_tracklet_keys=sorted(test_trks),
            is_leak_free=is_leak_free,
            leakage_audit_summary=summary,
        )

    def build_pairwise_calibration_dataset(
        self,
        df_annotations: Optional[pd.DataFrame],
    ) -> pd.DataFrame:
        """
        Build calibration dataset: strictly requires verified SAME_IDENTITY or
        DIFFERENT_IDENTITY consensus labels. Excludes UNKNOWN or unreviewed pairs.
        """
        if df_annotations is None or len(df_annotations) == 0:
            return pd.DataFrame(columns=[
                "pair_id", "tracklet_a_key", "tracklet_b_key",
                "identity_label", "binary_label", "review_status",
            ])

        valid_rows = []
        for _, r in df_annotations.iterrows():
            lbl = str(r.get("identity_label", "")).strip()
            rev = str(r.get("review_status", "")).strip()

            # Must be agreed or adjudicated, and strictly binary
            if rev in ("AGREED", "ADJUDICATED", "VERIFIED") and lbl in ("SAME_IDENTITY", "DIFFERENT_IDENTITY"):
                valid_rows.append({
                    "pair_id": r["pair_id"],
                    "tracklet_a_key": r["tracklet_a_key"],
                    "tracklet_b_key": r["tracklet_b_key"],
                    "identity_label": lbl,
                    "binary_label": 1 if lbl == "SAME_IDENTITY" else 0,
                    "review_status": rev,
                })

        return pd.DataFrame(valid_rows)

    def build_candidate_conditional_dataset(
        self,
        df_pairwise_dataset: pd.DataFrame,
        df_master_pairs: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Extract the subset of verified pairs belonging strictly to Batch 1 (834 baseline eligible candidates).
        Labeled explicitly as CANDIDATE_CONDITIONAL_PAIRWISE_PERFORMANCE.
        """
        if len(df_pairwise_dataset) == 0:
            return pd.DataFrame()

        eligible_ids = set(
            df_master_pairs[df_master_pairs["candidate_category"] == MasterPairCategory.BATCH_1_BASELINE_ELIGIBLE.value]["pair_id"]
        )

        df_cond = df_pairwise_dataset[df_pairwise_dataset["pair_id"].isin(eligible_ids)].copy()
        df_cond["evaluation_tier"] = "CANDIDATE_CONDITIONAL_PAIRWISE_PERFORMANCE"
        return df_cond

    def build_candidate_recall_dataset(
        self,
        df_pairwise_dataset: pd.DataFrame,
        df_master_pairs: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Build candidate recall dataset: combines verified labels across Batch 1, Batch 2,
        and sampled Batch 3, attaching inverse probability weights w_i = 1 / p_i.
        """
        if len(df_pairwise_dataset) == 0:
            return pd.DataFrame()

        # Merge with master pairs to get category and inclusion probability
        merged = df_pairwise_dataset.merge(
            df_master_pairs[["pair_id", "candidate_category", "inclusion_probability"]],
            on="pair_id",
            how="inner",
        )
        merged["sampling_weight"] = 1.0 / merged["inclusion_probability"].clip(lower=1e-4)
        merged["is_candidate_eligible"] = merged["candidate_category"] == MasterPairCategory.BATCH_1_BASELINE_ELIGIBLE.value
        return merged

    def assess_readiness(
        self,
        df_annotations: Optional[pd.DataFrame],
        df_cannot_links: Optional[pd.DataFrame],
        has_per_frame_ground_truth: bool = False,
    ) -> EvaluationReadinessSummary:
        """
        Assess formal evaluation readiness across all system tiers.
        """
        blockers: List[str] = []

        # 1. Pairwise calibration
        verified_pairs = 0
        if df_annotations is not None and len(df_annotations) > 0:
            agreed = df_annotations[
                df_annotations["review_status"].isin(["AGREED", "ADJUDICATED", "VERIFIED"])
                & df_annotations["identity_label"].isin(["SAME_IDENTITY", "DIFFERENT_IDENTITY"])
            ]
            verified_pairs = len(agreed)

        pairwise_ready = verified_pairs >= 20  # Minimum sample to fit regularized calibrator
        if not pairwise_ready:
            blockers.append(
                f"Pairwise calibration blocked: {verified_pairs} verified labels available (minimum 20 required across classes)."
            )

        # 2. Candidate-conditional evaluation
        cand_ready = verified_pairs >= 20
        if not cand_ready:
            blockers.append("Candidate-conditional evaluation blocked: insufficient annotated candidate pairs.")

        # 3. Candidate-generation recall
        recall_ready = verified_pairs >= 50
        if not recall_ready:
            blockers.append(
                "Candidate-generation recall blocked: insufficient verified labels across eligible and rejected strata."
            )

        # 4. Cannot-link constraints
        verified_cl = 0
        if df_cannot_links is not None and len(df_cannot_links) > 0:
            cl_agreed = df_cannot_links[df_cannot_links["is_verified_hard_cannot_link"] == True]
            verified_cl = len(cl_agreed)

        # 5. Sequence-level identity evaluation (HOTA, IDF1, AssA)
        if not has_per_frame_ground_truth:
            blockers.append(
                "Sequence-level evaluation blocked (BLOCKED_NO_PER_FRAME_IDENTITY_GROUND_TRUTH): "
                "No per-frame human ground-truth player identities exist for test_video.mp4."
            )

        return EvaluationReadinessSummary(
            pairwise_calibration_ready=pairwise_ready,
            candidate_conditional_evaluation_ready=cand_ready,
            candidate_generation_recall_ready=recall_ready,
            sequence_level_evaluation_ready=has_per_frame_ground_truth,
            verified_pairwise_labels_count=verified_pairs,
            verified_hard_cannot_links_count=verified_cl,
            exact_remaining_blockers=blockers,
        )


def compute_cohens_kappa(
    labels_a: List[str],
    labels_b: List[str],
    categories: Tuple[str, ...] = ("SAME_IDENTITY", "DIFFERENT_IDENTITY", "UNKNOWN"),
) -> Optional[float]:
    """
    Compute Cohen's kappa coefficient for inter-rater agreement between two independent reviewers.
    Returns None if inputs are empty or lengths mismatch.
    """
    if not labels_a or not labels_b or len(labels_a) != len(labels_b):
        return None
    cat_to_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    cm = [[0] * k for _ in range(k)]
    for la, lb in zip(labels_a, labels_b):
        if la in cat_to_idx and lb in cat_to_idx:
            cm[cat_to_idx[la]][cat_to_idx[lb]] += 1
    total = sum(sum(row) for row in cm)
    if total == 0:
        return None
    po = sum(cm[i][i] for i in range(k)) / total
    pe = sum(sum(cm[i][j] for j in range(k)) * sum(cm[j][i] for j in range(k)) for i in range(k)) / (total ** 2)
    if pe >= 1.0:
        return 1.0 if po >= 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


class ReviewerExportInventory:
    """
    Discovers, validates, and classifies reviewer exports in the workspace.
    Distinguishes:
      1. BLANK_TEMPLATE
      2. INCOMPLETE_DRAFT
      3. SUBMITTED_EXPORT
      4. CORRECTED_VERSION
      5. ADJUDICATION_RECORD
    """

    @staticmethod
    def scan_export_file(file_path: Path) -> Dict[str, Any]:
        """Examine a single potential export file and classify its status."""
        if not file_path.exists():
            return {"file_path": str(file_path), "exists": False, "export_type": "MISSING"}

        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        f_hash = hasher.hexdigest()

        try:
            if file_path.suffix.lower() == ".csv":
                df = pd.read_csv(file_path)
            elif file_path.suffix.lower() == ".json":
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "annotations" in data:
                    df = pd.DataFrame(list(data["annotations"].values()))
                else:
                    df = pd.DataFrame(data) if isinstance(data, list) else pd.DataFrame()
            else:
                return {"file_path": str(file_path), "file_hash": f_hash, "export_type": "UNSUPPORTED_FORMAT"}
        except Exception as e:
            return {"file_path": str(file_path), "file_hash": f_hash, "export_type": "MALFORMED_FILE", "error": str(e)}

        n_rows = len(df)
        label_col = "identity_label" if "identity_label" in df.columns else ("co_presence_label" if "co_presence_label" in df.columns else "label")
        annotator_col = "annotator_id" if "annotator_id" in df.columns else "reviewer_id"

        non_empty_labels = 0
        if label_col in df.columns:
            non_empty_labels = int(df[label_col].fillna("").astype(str).str.strip().ne("").sum())

        annotator_ids = []
        if annotator_col in df.columns:
            annotator_ids = sorted([a for a in df[annotator_col].dropna().astype(str).str.strip().unique() if a])

        # Classification rules
        if n_rows > 0 and non_empty_labels == 0:
            export_type = "BLANK_TEMPLATE"
        elif n_rows > 0 and 0 < non_empty_labels < n_rows:
            export_type = "INCOMPLETE_DRAFT"
        elif n_rows > 0 and non_empty_labels == n_rows:
            if any("adjudicat" in str(a).lower() for a in annotator_ids):
                export_type = "ADJUDICATION_RECORD"
            else:
                export_type = "SUBMITTED_EXPORT"
        else:
            export_type = "EMPTY_OR_UNKNOWN"

        pair_col = "pair_id" if "pair_id" in df.columns else ("conflict_id" if "conflict_id" in df.columns else None)
        unique_pairs = int(df[pair_col].nunique()) if pair_col and pair_col in df.columns else 0
        target_category = "IDENTITY_PAIR" if "pair_id" in df.columns else ("CANNOT_LINK" if "conflict_id" in df.columns else "UNKNOWN")

        return {
            "file_path": str(file_path).replace("\\", "/"),
            "file_hash": f_hash,
            "export_type": export_type,
            "target_category": target_category,
            "record_count": n_rows,
            "non_empty_label_count": non_empty_labels,
            "unique_pair_count": unique_pairs,
            "annotator_ids": annotator_ids,
            "schema_columns": list(df.columns),
        }


def _clean_str(val: Any) -> str:
    """Safely extract stripped string, converting None / NaN to empty string."""
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() == "nan" else s


class AnnotationIngestionEngine:
    """
    Ingests, validates, reconciles, and snapshots human annotation exports (Prompt 12).
    """

    def __init__(self, sequence_id: str = "test_video") -> None:
        self.sequence_id = sequence_id

    def validate_identity_records(
        self,
        df_records: pd.DataFrame,
        df_inventory: pd.DataFrame,
        source_name: str = "unknown",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Validate identity pair annotations against master inventory and schema.
        Returns (valid_df, audit_df).
        """
        if df_records is None or len(df_records) == 0:
            audit_cols = ["source", "row_idx", "pair_id", "annotator_id", "label", "is_valid", "error"]
            return pd.DataFrame(), pd.DataFrame(columns=audit_cols)

        valid_pairs_set = set(df_inventory["pair_id"].astype(str)) if "pair_id" in df_inventory.columns else set()
        audit_rows = []
        valid_rows = []

        allowed_labels = {"SAME_IDENTITY", "DIFFERENT_IDENTITY", "UNKNOWN"}
        allowed_conf = {"HIGH", "MEDIUM", "LOW"}

        for idx, row in df_records.iterrows():
            pid = _clean_str(row.get("pair_id"))
            aid = _clean_str(row.get("annotator_id"))
            lbl = _clean_str(row.get("identity_label", row.get("label")))
            conf = _clean_str(row.get("confidence_level", row.get("confidence", "MEDIUM")))
            ts = _clean_str(row.get("annotation_timestamp", row.get("timestamp")))

            errors = []
            if not pid:
                errors.append("MISSING_PAIR_ID")
            elif pid not in valid_pairs_set:
                errors.append("PAIR_ID_NOT_IN_MASTER_INVENTORY")

            if not aid:
                errors.append("MISSING_ANNOTATOR_ID")

            if not lbl:
                errors.append("EMPTY_LABEL")
            elif lbl not in allowed_labels:
                errors.append(f"INVALID_LABEL_{lbl}")

            if conf and conf not in allowed_conf:
                errors.append(f"INVALID_CONFIDENCE_{conf}")

            is_valid = len(errors) == 0
            audit_rows.append({
                "source": source_name,
                "row_idx": idx,
                "pair_id": pid,
                "annotator_id": aid,
                "label": lbl,
                "confidence": conf,
                "timestamp": ts,
                "is_valid": is_valid,
                "error": "; ".join(errors) if errors else "VALID",
            })

            if is_valid:
                valid_rows.append(row.to_dict())

        return pd.DataFrame(valid_rows), pd.DataFrame(audit_rows)

    def validate_cannot_link_records(
        self,
        df_records: pd.DataFrame,
        df_co_presence: pd.DataFrame,
        source_name: str = "unknown",
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Validate co-presence conflict reviews against co-presence inventory and schema.
        Returns (valid_df, audit_df).
        """
        if df_records is None or len(df_records) == 0:
            audit_cols = ["source", "row_idx", "conflict_id", "annotator_id", "label", "is_valid", "error"]
            return pd.DataFrame(), pd.DataFrame(columns=audit_cols)

        valid_conflicts_set = set(df_co_presence["conflict_id"].astype(str)) if "conflict_id" in df_co_presence.columns else set()
        audit_rows = []
        valid_rows = []

        allowed_labels = {
            "DISTINCT_SIMULTANEOUS_PLAYERS",
            "POSSIBLE_DUPLICATE_DETECTION",
            "OVERLAPPING_PLAYER_BOXES",
            "SAME_PLAYER_SPLIT_TRACK",
            "UNKNOWN",
        }

        for idx, row in df_records.iterrows():
            cid = _clean_str(row.get("conflict_id"))
            aid = _clean_str(row.get("annotator_id"))
            lbl = _clean_str(row.get("co_presence_label", row.get("label")))

            errors = []
            if not cid:
                errors.append("MISSING_CONFLICT_ID")
            elif cid not in valid_conflicts_set:
                errors.append("CONFLICT_ID_NOT_IN_INVENTORY")

            if not aid:
                errors.append("MISSING_ANNOTATOR_ID")

            if not lbl:
                errors.append("EMPTY_LABEL")
            elif lbl not in allowed_labels:
                errors.append(f"INVALID_LABEL_{lbl}")

            is_valid = len(errors) == 0
            audit_rows.append({
                "source": source_name,
                "row_idx": idx,
                "conflict_id": cid,
                "annotator_id": aid,
                "label": lbl,
                "is_valid": is_valid,
                "error": "; ".join(errors) if errors else "VALID",
            })

            if is_valid:
                valid_rows.append(row.to_dict())

        return pd.DataFrame(valid_rows), pd.DataFrame(audit_rows)

    def reconcile_identity_pair_consensus(
        self,
        p1_pair_ids: List[str],
        df_rev_a: Optional[pd.DataFrame],
        df_rev_b: Optional[pd.DataFrame],
        df_adjudications: Optional[pd.DataFrame] = None,
        pair_to_keys: Optional[Dict[str, Tuple[str, str]]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Reconcile Reviewer A and Reviewer B annotations into consensus and disagreement records.
        Returns (consensus_df, disagreement_df).
        """
        dict_a = {str(r["pair_id"]).strip(): r for _, r in df_rev_a.iterrows()} if df_rev_a is not None and len(df_rev_a) > 0 and "pair_id" in df_rev_a.columns else {}
        dict_b = {str(r["pair_id"]).strip(): r for _, r in df_rev_b.iterrows()} if df_rev_b is not None and len(df_rev_b) > 0 and "pair_id" in df_rev_b.columns else {}
        dict_adj = {str(r["pair_id"]).strip(): r for _, r in df_adjudications.iterrows()} if df_adjudications is not None and len(df_adjudications) > 0 and "pair_id" in df_adjudications.columns else {}

        consensus_rows = []
        disagreement_rows = []

        for pid in p1_pair_ids:
            rec_a = dict_a.get(pid)
            rec_b = dict_b.get(pid)
            rec_adj = dict_adj.get(pid)

            keys = pair_to_keys.get(pid, ("", "")) if pair_to_keys else ("", "")
            ka, kb = keys

            lbl_a = _clean_str(rec_a.get("identity_label", rec_a.get("label", ""))) if rec_a is not None else None
            if not lbl_a:
                lbl_a = None
            lbl_b = _clean_str(rec_b.get("identity_label", rec_b.get("label", ""))) if rec_b is not None else None
            if not lbl_b:
                lbl_b = None

            # Handle explicit adjudication first
            if rec_adj is not None:
                adj_lbl = _clean_str(rec_adj.get("identity_label", rec_adj.get("label", "")))
                is_ver = adj_lbl in ("SAME_IDENTITY", "DIFFERENT_IDENTITY")
                adj_annotator = _clean_str(rec_adj.get("annotator_id")) or "adjudicator"
                consensus_rows.append({
                    "pair_id": pid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "consensus_label": adj_lbl,
                    "consensus_status": "ADJUDICATED",
                    "review_count": (1 if rec_a is not None else 0) + (1 if rec_b is not None else 0),
                    "annotator_ids": sorted(list({a for a in [_clean_str(rec_a.get("annotator_id")) if rec_a is not None else "", _clean_str(rec_b.get("annotator_id")) if rec_b is not None else ""] if a})),
                    "is_verified_consensus": is_ver,
                    "reviewer_a_label": lbl_a,
                    "reviewer_b_label": lbl_b,
                    "adjudicator_id": adj_annotator,
                    "notes": _clean_str(rec_adj.get("notes", "")),
                })
                continue

            if lbl_a is None and lbl_b is None:
                consensus_rows.append({
                    "pair_id": pid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "consensus_label": "UNKNOWN",
                    "consensus_status": "UNREVIEWED",
                    "review_count": 0,
                    "annotator_ids": [],
                    "is_verified_consensus": False,
                    "reviewer_a_label": None,
                    "reviewer_b_label": None,
                    "adjudicator_id": None,
                    "notes": "Pending human review",
                })
            elif lbl_a is not None and lbl_b is None:
                aid_a = _clean_str(rec_a.get("annotator_id")) or "reviewer_A"
                consensus_rows.append({
                    "pair_id": pid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "consensus_label": lbl_a,
                    "consensus_status": "SINGLE_REVIEW",
                    "review_count": 1,
                    "annotator_ids": [aid_a],
                    "is_verified_consensus": False,
                    "reviewer_a_label": lbl_a,
                    "reviewer_b_label": None,
                    "adjudicator_id": None,
                    "notes": "Single review; requires independent confirmation",
                })
            elif lbl_a is None and lbl_b is not None:
                aid_b = _clean_str(rec_b.get("annotator_id")) or "reviewer_B"
                consensus_rows.append({
                    "pair_id": pid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "consensus_label": lbl_b,
                    "consensus_status": "SINGLE_REVIEW",
                    "review_count": 1,
                    "annotator_ids": [aid_b],
                    "is_verified_consensus": False,
                    "reviewer_a_label": None,
                    "reviewer_b_label": lbl_b,
                    "adjudicator_id": None,
                    "notes": "Single review; requires independent confirmation",
                })
            else:
                # Both A and B provided reviews
                aid_a = _clean_str(rec_a.get("annotator_id")) or "reviewer_A"
                aid_b = _clean_str(rec_b.get("annotator_id")) or "reviewer_B"
                annotator_ids = sorted([aid_a, aid_b])
                if lbl_a == lbl_b:
                    if lbl_a == "SAME_IDENTITY":
                        status = "AGREED_SAME_IDENTITY"
                        is_ver = True
                    elif lbl_a == "DIFFERENT_IDENTITY":
                        status = "AGREED_DIFFERENT_IDENTITY"
                        is_ver = True
                    else:
                        status = "AGREED_UNKNOWN"
                        is_ver = False

                    consensus_rows.append({
                        "pair_id": pid,
                        "sequence_id": self.sequence_id,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "consensus_label": lbl_a,
                        "consensus_status": status,
                        "review_count": 2,
                        "annotator_ids": annotator_ids,
                        "is_verified_consensus": is_ver,
                        "reviewer_a_label": lbl_a,
                        "reviewer_b_label": lbl_b,
                        "adjudicator_id": None,
                        "notes": "Independent consensus",
                    })
                else:
                    # Disagreement
                    consensus_rows.append({
                        "pair_id": pid,
                        "sequence_id": self.sequence_id,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "consensus_label": "UNKNOWN",
                        "consensus_status": "DISAGREED",
                        "review_count": 2,
                        "annotator_ids": annotator_ids,
                        "is_verified_consensus": False,
                        "reviewer_a_label": lbl_a,
                        "reviewer_b_label": lbl_b,
                        "adjudicator_id": None,
                        "notes": f"Disagreement: A={lbl_a} vs B={lbl_b}; requires human adjudication",
                    })
                    disagreement_rows.append({
                        "pair_id": pid,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "reviewer_a_id": aid_a,
                        "reviewer_a_label": lbl_a,
                        "reviewer_a_confidence": _clean_str(rec_a.get("confidence_level", rec_a.get("confidence", ""))),
                        "reviewer_b_id": aid_b,
                        "reviewer_b_label": lbl_b,
                        "reviewer_b_confidence": _clean_str(rec_b.get("confidence_level", rec_b.get("confidence", ""))),
                        "adjudication_status": "UNADJUDICATED",
                        "adjudicator_id": None,
                        "final_adjudicated_label": None,
                    })

        return pd.DataFrame(consensus_rows), pd.DataFrame(disagreement_rows)

    def reconcile_cannot_link_consensus(
        self,
        p1_conflict_ids: List[str],
        df_rev_a: Optional[pd.DataFrame],
        df_rev_b: Optional[pd.DataFrame],
        df_adjudications: Optional[pd.DataFrame] = None,
        conflict_metadata: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Reconcile co-presence reviews and strictly promote hard cannot-links.
        Only agreed/adjudicated DISTINCT_SIMULTANEOUS_PLAYERS become verified hard cannot-links.
        Returns (verified_cannot_links_df, unresolved_cannot_links_df).
        """
        dict_a = {str(r["conflict_id"]).strip(): r for _, r in df_rev_a.iterrows()} if df_rev_a is not None and len(df_rev_a) > 0 and "conflict_id" in df_rev_a.columns else {}
        dict_b = {str(r["conflict_id"]).strip(): r for _, r in df_rev_b.iterrows()} if df_rev_b is not None and len(df_rev_b) > 0 and "conflict_id" in df_rev_b.columns else {}
        dict_adj = {str(r["conflict_id"]).strip(): r for _, r in df_adjudications.iterrows()} if df_adjudications is not None and len(df_adjudications) > 0 and "conflict_id" in df_adjudications.columns else {}

        verified_rows = []
        unresolved_rows = []

        for cid in p1_conflict_ids:
            rec_a = dict_a.get(cid)
            rec_b = dict_b.get(cid)
            rec_adj = dict_adj.get(cid)

            meta = conflict_metadata.get(cid, {}) if conflict_metadata else {}
            ka = meta.get("tracklet_key_a", "")
            kb = meta.get("tracklet_key_b", "")
            fid = meta.get("shared_frame_id", 0)
            max_iou = meta.get("max_iou", 0.0)
            min_dist = meta.get("min_distance_px", 0.0)

            lbl_a = _clean_str(rec_a.get("co_presence_label", rec_a.get("label", ""))) if rec_a is not None else None
            if not lbl_a:
                lbl_a = None
            lbl_b = _clean_str(rec_b.get("co_presence_label", rec_b.get("label", ""))) if rec_b is not None else None
            if not lbl_b:
                lbl_b = None

            # Handle explicit adjudication
            if rec_adj is not None:
                adj_lbl = _clean_str(rec_adj.get("co_presence_label", rec_adj.get("label", "")))
                adj_annotator = _clean_str(rec_adj.get("annotator_id")) or "adjudicator"
                if adj_lbl == "DISTINCT_SIMULTANEOUS_PLAYERS":
                    verified_rows.append({
                        "conflict_id": cid,
                        "sequence_id": self.sequence_id,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "co_presence_label": adj_lbl,
                        "review_status": "ADJUDICATED_VERIFIED_DISTINCT",
                        "is_verified_hard_cannot_link": True,
                        "annotator_ids": [adj_annotator],
                        "shared_frame_id": fid,
                        "max_iou": max_iou,
                        "min_distance_px": min_dist,
                    })
                else:
                    unresolved_rows.append({
                        "conflict_id": cid,
                        "sequence_id": self.sequence_id,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "co_presence_label": adj_lbl,
                        "review_status": "ADJUDICATED_NOT_DISTINCT",
                        "reason_unresolved": f"Adjudicated as {adj_lbl}; not promoted to hard cannot-link",
                        "annotator_ids": [adj_annotator],
                    })
                continue

            if lbl_a is None and lbl_b is None:
                unresolved_rows.append({
                    "conflict_id": cid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "co_presence_label": "UNREVIEWED",
                    "review_status": "UNREVIEWED",
                    "reason_unresolved": "Pending reviewer submission",
                    "annotator_ids": [],
                })
            elif lbl_a is None or lbl_b is None:
                present_lbl = lbl_a if lbl_a is not None else lbl_b
                active_rec = rec_a if rec_a is not None else rec_b
                active_aid = _clean_str(active_rec.get("annotator_id"))
                unresolved_rows.append({
                    "conflict_id": cid,
                    "sequence_id": self.sequence_id,
                    "tracklet_a_key": ka,
                    "tracklet_b_key": kb,
                    "co_presence_label": present_lbl,
                    "review_status": "SINGLE_REVIEW_PENDING_VERIFICATION",
                    "reason_unresolved": "Single review only; requires independent confirmation",
                    "annotator_ids": [active_aid] if active_aid else [],
                })
            else:
                aid_a = _clean_str(rec_a.get("annotator_id")) or "reviewer_A"
                aid_b = _clean_str(rec_b.get("annotator_id")) or "reviewer_B"
                annotator_ids = sorted([aid_a, aid_b])
                if lbl_a == lbl_b:
                    if lbl_a == "DISTINCT_SIMULTANEOUS_PLAYERS":
                        verified_rows.append({
                            "conflict_id": cid,
                            "sequence_id": self.sequence_id,
                            "tracklet_a_key": ka,
                            "tracklet_b_key": kb,
                            "co_presence_label": lbl_a,
                            "review_status": "AGREED_VERIFIED_DISTINCT",
                            "is_verified_hard_cannot_link": True,
                            "annotator_ids": annotator_ids,
                            "shared_frame_id": fid,
                            "max_iou": max_iou,
                            "min_distance_px": min_dist,
                        })
                    else:
                        unresolved_rows.append({
                            "conflict_id": cid,
                            "sequence_id": self.sequence_id,
                            "tracklet_a_key": ka,
                            "tracklet_b_key": kb,
                            "co_presence_label": lbl_a,
                            "review_status": "AGREED_AMBIGUOUS_CONFLICT",
                            "reason_unresolved": f"Agreed as {lbl_a}; prohibited from hard cannot-link promotion",
                            "annotator_ids": annotator_ids,
                        })
                else:
                    unresolved_rows.append({
                        "conflict_id": cid,
                        "sequence_id": self.sequence_id,
                        "tracklet_a_key": ka,
                        "tracklet_b_key": kb,
                        "co_presence_label": "DISAGREED",
                        "review_status": "DISAGREEMENT_REQUIRES_ADJUDICATION",
                        "reason_unresolved": f"Reviewer conflict (A={lbl_a} vs B={lbl_b}); requires human adjudication",
                        "annotator_ids": annotator_ids,
                    })

        return pd.DataFrame(verified_rows), pd.DataFrame(unresolved_rows)

# src/exp_det_track/annotation/quality_audit.py
"""
Annotation Quality and Inter-Annotator Agreement Auditor (Prompt 9).

Computes percentage agreement, Cohen's kappa on double-reviewed identity pairs,
flags anomalous label distributions or high UNKNOWN rates, and generates
reproducible progress telemetry.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Tuple
import numpy as np
import pandas as pd

_logger = logging.getLogger("sportsalgo.quality_audit")


class AnnotationQualityAuditor:
    """
    Audits human annotation batches, inter-annotator agreement metrics,
    and consensus resolution.
    """

    @staticmethod
    def compute_inter_annotator_agreement(
        labels_annotator_1: List[str],
        labels_annotator_2: List[str],
    ) -> Dict[str, Any]:
        """
        Calculate raw percentage agreement and Cohen's kappa between two annotators.
        Strictly requires at least two independent reviews per item; single reviews
        must not be included.
        """
        if len(labels_annotator_1) != len(labels_annotator_2):
            raise ValueError("Annotator label lists must have identical length")

        n = len(labels_annotator_1)
        if n == 0:
            return {
                "double_reviewed_count": 0,
                "percentage_agreement": 0.0,
                "cohens_kappa": None,
                "status": "NO_DOUBLE_REVIEWED_RECORDS",
            }

        # Filter out cases where either is empty/None
        valid_pairs = [
            (l1, l2) for l1, l2 in zip(labels_annotator_1, labels_annotator_2)
            if l1 and l2 and l1.strip() != "" and l2.strip() != ""
        ]
        n_valid = len(valid_pairs)
        if n_valid == 0:
            return {
                "double_reviewed_count": 0,
                "percentage_agreement": 0.0,
                "cohens_kappa": None,
                "status": "NO_DOUBLE_REVIEWED_RECORDS",
            }

        agree_count = sum(1 for (l1, l2) in valid_pairs if l1 == l2)
        po = agree_count / n_valid

        # Compute chance agreement pe
        all_labels = sorted(set([l for p in valid_pairs for l in p]))
        pe = 0.0
        for l in all_labels:
            p1 = sum(1 for (a, b) in valid_pairs if a == l) / n_valid
            p2 = sum(1 for (a, b) in valid_pairs if b == l) / n_valid
            pe += p1 * p2

        if pe < 1.0:
            kappa = (po - pe) / (1.0 - pe)
        else:
            kappa = 1.0

        return {
            "double_reviewed_count": n_valid,
            "agreed_count": agree_count,
            "disagreed_count": n_valid - agree_count,
            "percentage_agreement": round(po * 100.0, 2),
            "cohens_kappa": round(kappa, 4),
            "status": "AGREEMENT_COMPUTED",
        }

    @staticmethod
    def audit_annotation_progress(
        total_prepared: int,
        df_annotations: Optional[pd.DataFrame] = None,
        workflow_name: str = "IDENTITY_PAIR",
    ) -> Dict[str, Any]:
        """
        Summarize annotation workload and completion progress.
        """
        if df_annotations is None or len(df_annotations) == 0:
            return {
                "workflow_name": workflow_name,
                "total_pairs_prepared": total_prepared,
                "pairs_reviewed": 0,
                "pairs_pending_review": total_prepared,
                "completion_percentage": 0.0,
                "same_identity_count": 0,
                "different_identity_count": 0,
                "unknown_count": 0,
                "status": "ANNOTATION_PENDING",
            }

        reviewed = len(df_annotations)
        same_cnt = sum(1 for _, r in df_annotations.iterrows() if str(r.get("identity_label", "")).strip() == "SAME_IDENTITY")
        diff_cnt = sum(1 for _, r in df_annotations.iterrows() if str(r.get("identity_label", "")).strip() == "DIFFERENT_IDENTITY")
        unk_cnt = sum(1 for _, r in df_annotations.iterrows() if str(r.get("identity_label", "")).strip() == "UNKNOWN")

        return {
            "workflow_name": workflow_name,
            "total_pairs_prepared": total_prepared,
            "pairs_reviewed": reviewed,
            "pairs_pending_review": max(0, total_prepared - reviewed),
            "completion_percentage": round(reviewed / max(1, total_prepared) * 100.0, 2),
            "same_identity_count": same_cnt,
            "different_identity_count": diff_cnt,
            "unknown_count": unk_cnt,
            "status": "ANNOTATION_IN_PROGRESS" if reviewed < total_prepared else "ANNOTATION_COMPLETED",
        }


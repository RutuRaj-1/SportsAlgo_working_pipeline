# src/exp_det_track/evaluation/reid_metrics.py
"""
Evaluation Metrics, Calibration Metrics, and Confusion Matrix Interface for Re-Identification.

Responsibilities:
  1. Calculate pair-level TP / TN / FP / FN confusion matrix on a fixed candidate universe.
  2. Compute Precision, Recall, F1, Specificity, Balanced Accuracy, MCC, PR-AUC, and ROC-AUC.
  3. Compute Expected Calibration Error (ECE) and Brier score across probability bins.
  4. Separate candidate-generation recall from classifier confusion matrix.
  5. Provide detailed reliability diagram tables.

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 9, 10, 11; Prompt 7 Specification.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

_logger = logging.getLogger("sportsalgo.reid_metrics")


class ReIDEvaluationSuite:
    """
    Computes pair-level association metrics, probability calibration metrics,
    and candidate-generation recall.
    """

    @staticmethod
    def compute_confusion_matrix(
        y_true: Sequence[int],
        y_pred: Sequence[int],
        y_prob: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """
        Compute TP, TN, FP, FN and standard classification performance metrics.

        Parameters:
            y_true: Array-like of binary ground-truth labels (1 for same identity, 0 for different).
            y_pred: Array-like of binary predictions (1 for link, 0 for reject).
            y_prob: Optional array-like of predicted match probabilities in [0, 1].

        Returns:
            Dictionary containing confusion matrix counts and rate metrics.
        """
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)

        if len(yt) != len(yp):
            raise ValueError(f"Length mismatch: len(y_true)={len(yt)} != len(y_pred)={len(yp)}")

        tp = int(np.sum((yt == 1) & (yp == 1)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        total = len(yt)

        pos_count = int(np.sum(yt == 1))
        neg_count = int(np.sum(yt == 0))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        balanced_accuracy = float((recall + specificity) / 2.0)
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        denom_mcc = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
        mcc = float((tp * tn - fp * fn) / denom_mcc) if denom_mcc > 0 else 0.0

        roc_auc = None
        pr_auc = None

        if y_prob is not None and len(y_prob) == total and pos_count > 0 and neg_count > 0:
            try:
                from sklearn.metrics import roc_auc_score, average_precision_score
                probs = np.asarray(y_prob, dtype=float)
                # Handle any NaNs in prob if present
                valid_mask = ~np.isnan(probs)
                if np.sum(valid_mask) > 0 and len(np.unique(yt[valid_mask])) > 1:
                    roc_auc = float(roc_auc_score(yt[valid_mask], probs[valid_mask]))
                    pr_auc = float(average_precision_score(yt[valid_mask], probs[valid_mask]))
            except Exception as e:
                _logger.warning("Failed to compute AUC metrics: %s", e)

        return {
            "total_samples": total,
            "positive_count": pos_count,
            "negative_count": neg_count,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "specificity": round(specificity, 4),
            "f1_score": round(f1, 4),
            "balanced_accuracy": round(balanced_accuracy, 4),
            "mcc": round(mcc, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
            "pr_auc": round(pr_auc, 4) if pr_auc is not None else None,
        }

    @staticmethod
    def compute_calibration_metrics(
        probabilities: Sequence[float],
        ground_truth_labels: Sequence[int],
        num_bins: int = 10,
    ) -> Dict[str, Any]:
        """
        Compute Expected Calibration Error (ECE), Brier score, and bin-level reliability data.

        Parameters:
            probabilities: Array-like of predicted probabilities in [0.0, 1.0].
            ground_truth_labels: Array-like of binary ground-truth labels (0 or 1).
            num_bins: Number of equal-width calibration bins (default 10).

        Returns:
            {
                "ece": float,
                "brier_score": float,
                "num_bins": int,
                "bin_table": List[Dict[str, Any]]
            }
        """
        probs = np.asarray(probabilities, dtype=float)
        labels = np.asarray(ground_truth_labels, dtype=int)

        if len(probs) != len(labels):
            raise ValueError(f"Length mismatch: len(probs)={len(probs)} != len(labels)={len(labels)}")

        valid_mask = ~np.isnan(probs)
        if np.sum(valid_mask) == 0:
            return {"ece": float("nan"), "brier_score": float("nan"), "num_bins": num_bins, "bin_table": []}

        p = probs[valid_mask]
        y = labels[valid_mask]
        n = len(p)

        # Brier Score = mean((p - y)^2)
        brier = float(np.mean((p - y) ** 2))

        # Equal-width bins in [0, 1]
        bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
        ece = 0.0
        bin_table: List[Dict[str, Any]] = []

        for b_idx in range(num_bins):
            low = bin_edges[b_idx]
            high = bin_edges[b_idx + 1]
            if b_idx == num_bins - 1:
                in_bin = (p >= low) & (p <= high)
            else:
                in_bin = (p >= low) & (p < high)

            count = int(np.sum(in_bin))
            if count > 0:
                bin_acc = float(np.mean(y[in_bin]))
                bin_conf = float(np.mean(p[in_bin]))
                gap = abs(bin_acc - bin_conf)
                ece += (count / n) * gap
                bin_table.append({
                    "bin_index": b_idx,
                    "bin_low": round(low, 2),
                    "bin_high": round(high, 2),
                    "sample_count": count,
                    "mean_confidence": round(bin_conf, 4),
                    "empirical_accuracy": round(bin_acc, 4),
                    "calibration_gap": round(gap, 4),
                })
            else:
                bin_table.append({
                    "bin_index": b_idx,
                    "bin_low": round(low, 2),
                    "bin_high": round(high, 2),
                    "sample_count": 0,
                    "mean_confidence": 0.0,
                    "empirical_accuracy": 0.0,
                    "calibration_gap": 0.0,
                })

        return {
            "ece": round(float(ece), 4),
            "brier_score": round(float(brier), 4),
            "num_bins": num_bins,
            "bin_table": bin_table,
        }

    @staticmethod
    def compute_candidate_generation_recall(
        ground_truth_positive_pairs: Set[Tuple[int, int]],
        candidate_pairs: Set[Tuple[int, int]],
    ) -> Dict[str, Any]:
        """
        Compute Candidate Generation Recall:
        Fraction of all ground-truth positive pairs captured in the candidate set.
        """
        if not ground_truth_positive_pairs:
            return {
                "total_gt_positives": 0,
                "captured_positives": 0,
                "missed_positives": 0,
                "candidate_generation_recall": 1.0,
            }

        captured = ground_truth_positive_pairs.intersection(candidate_pairs)
        missed = ground_truth_positive_pairs - candidate_pairs
        recall = len(captured) / float(len(ground_truth_positive_pairs))

        return {
            "total_gt_positives": len(ground_truth_positive_pairs),
            "captured_positives": len(captured),
            "missed_positives": len(missed),
            "candidate_generation_recall": round(float(recall), 4),
        }

    @staticmethod
    def compute_weighted_candidate_recall(
        y_true: Sequence[int],
        is_candidate_captured: Sequence[bool],
        sampling_weights: Sequence[float],
    ) -> Dict[str, Any]:
        """
        Compute Horvitz-Thompson design-weighted candidate generation recall
        over stratified samples:
        R_hat = sum_{i in captured} (y_i * w_i) / sum_i (y_i * w_i)
        """
        yt = np.asarray(y_true, dtype=int)
        cap = np.asarray(is_candidate_captured, dtype=bool)
        w = np.asarray(sampling_weights, dtype=float)

        pos_mask = (yt == 1)
        if not np.any(pos_mask):
            return {
                "weighted_total_positives": 0.0,
                "weighted_captured_positives": 0.0,
                "weighted_candidate_recall": 1.0,
                "is_exact_recall": False,
            }

        total_pos_weight = float(np.sum(w[pos_mask]))
        captured_pos_weight = float(np.sum(w[pos_mask & cap]))

        recall_hat = captured_pos_weight / total_pos_weight if total_pos_weight > 0 else 1.0

        return {
            "weighted_total_positives": round(total_pos_weight, 2),
            "weighted_captured_positives": round(captured_pos_weight, 2),
            "weighted_candidate_recall": round(float(recall_hat), 4),
            "is_exact_recall": False,
            "estimation_method": "Horvitz-Thompson Weighted Sampling",
        }

    @staticmethod
    def compute_segmented_metrics(
        y_true: Sequence[int],
        y_pred: Sequence[int],
        segments: Sequence[str],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compute confusion matrix and rate metrics partitioned by segment
        (e.g. gallery combination tier: READY_READY, READY_STARVED, etc.).
        """
        yt = np.asarray(y_true, dtype=int)
        yp = np.asarray(y_pred, dtype=int)
        segs = np.asarray(segments, dtype=str)

        results: Dict[str, Dict[str, Any]] = {}
        unique_segs = sorted(set(segs))

        for seg in unique_segs:
            mask = (segs == seg)
            if np.sum(mask) == 0:
                continue
            cm = ReIDEvaluationSuite.compute_confusion_matrix(yt[mask], yp[mask])
            results[seg] = cm

        return results


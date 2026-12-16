"""Phase 7B evaluation contract: score a grouping proposal run against an independent FROZEN ground-truth dataset.

Only tracklets labelled IDENTIFIED with a ``gt_identity_key`` are evaluable; every other label (UNKNOWN, AMBIGUOUS,
CONTAMINATED_TRACKLET, ...) is excluded and counted. Abstention is part of the score: an unresolved tracklet is a
singleton in the predicted partition, so its true same-player pairs count as false splits (never hidden by
evaluating only proposed links). Denominators are reported with every rate. Without a FROZEN dataset the result is
``NOT_MEASURED``; candidate-assisted review decisions (such as the Phase 7A pack) are never a substitute.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, Mapping, Optional, Tuple

from src.storage import LocalStorageService

from .evaluation import classify_gap_bucket


def _rate(num: int, den: int) -> Dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "numerator": num, "denominator": den}


def pairwise_grouping_metrics(predicted: Mapping[str, Optional[str]], truth: Mapping[str, str],
                              gaps: Optional[Mapping[Tuple[str, str], float]] = None) -> Dict[str, Any]:
    """``predicted``: tracklet -> proposal group (None = unresolved); ``truth``: evaluable tracklet -> identity."""
    keys = sorted(truth)
    tp = fp = fn = 0
    by_bucket: Dict[str, Dict[str, int]] = {}
    for a, b in combinations(keys, 2):
        same_true = truth[a] == truth[b]
        same_pred = predicted.get(a) is not None and predicted.get(a) == predicted.get(b)
        if same_true and same_pred:
            tp += 1
        elif same_pred:
            fp += 1
        elif same_true:
            fn += 1
        if same_true and gaps is not None:
            bucket = classify_gap_bucket(gaps.get((a, b)) or gaps.get((b, a))) or "UNKNOWN_GAP"
            row = by_bucket.setdefault(bucket, {"true_pairs": 0, "recovered": 0})
            row["true_pairs"] += 1
            row["recovered"] += int(same_pred)
    groups: Dict[str, list] = {}
    for k in keys:
        if predicted.get(k) is not None:
            groups.setdefault(predicted[k], []).append(k)
    pure = sum(max(sum(1 for m in members if truth[m] == t) for t in {truth[m] for m in members})
               for members in groups.values())
    in_groups = sum(len(m) for m in groups.values())
    identities: Dict[str, int] = {}
    for k in keys:
        identities[truth[k]] = identities.get(truth[k], 0) + 1
    precision, recall = _rate(tp, tp + fp), _rate(tp, tp + fn)
    p, r = precision["value"], recall["value"]
    return {
        "evaluable_tracklets": len(keys),
        "pairwise_precision": precision, "pairwise_recall": recall,
        "pairwise_f1": {"value": round(2 * p * r / (p + r), 4) if p and r else (0.0 if p is not None and r is not None else None)},
        "false_merge_pairs": fp, "false_split_pairs": fn, "true_positive_pairs": tp,
        "group_purity": _rate(pure, in_groups),
        "association_coverage": _rate(in_groups, len(keys)),
        "unresolved_coverage": _rate(len(keys) - in_groups, len(keys)),
        "multi_appearance_identities": sum(1 for v in identities.values() if v > 1),
        "true_pairs_by_gap_bucket": dict(sorted(by_bucket.items())),
    }


def evaluate_proposal_run(store: LocalStorageService, match_id: str, proposal_run_id: str,
                          dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Read-only. NOT_MEASURED unless a FROZEN dataset for the run's job exists and has same-identity pairs."""
    from .ground_truth import GroundTruthAnnotationService, GroundTruthDatasetStatus
    from .grouping import GroupingProposalService

    run = GroupingProposalService(match_id, store=store).load_run(proposal_run_id)["content"]
    gt = GroundTruthAnnotationService(match_id, store=store)
    candidates = [d for d in gt.list_datasets(job_id=run["job_id"])
                  if d.get("dataset_status") == GroundTruthDatasetStatus.FROZEN.value
                  and d.get("integrity_status") != "CORRUPT"
                  and (dataset_id is None or d.get("dataset_id") == dataset_id)]
    base = {"proposal_run_id": proposal_run_id, "mode": run["mode"], "match_id": match_id, "job_id": run["job_id"]}
    if not candidates:
        return {**base, "status": "NOT_MEASURED", "reason": "NO_FROZEN_GROUND_TRUTH_DATASET",
                "real_match_reid_accuracy_status": "NOT_MEASURED"}
    dataset = gt.get_dataset(candidates[0]["dataset_id"])   # listing is newest first
    truth, excluded = {}, {}
    for ann in dataset["annotations"]:
        if ann.get("label_status") == "IDENTIFIED" and ann.get("gt_identity_key"):
            truth[ann["tracklet_id"]] = ann["gt_identity_key"]
        else:
            excluded[ann.get("label_status") or "UNLABELLED"] = excluded.get(ann.get("label_status") or "UNLABELLED", 0) + 1
    predicted = {m["tracklet_id"]: g["proposal_group_id"] for g in run["groups"] for m in g["members"]}
    metrics = pairwise_grouping_metrics(predicted, truth)
    status = "MEASURED_ON_FROZEN_DATASET" if metrics["true_positive_pairs"] + metrics["false_split_pairs"] else \
        "INSUFFICIENT_GROUND_TRUTH"
    return {**base, "status": status, "dataset_id": dataset["dataset_id"], "dataset_split": dataset.get("dataset_split"),
            "excluded_annotations": excluded, "metrics": metrics,
            "real_match_reid_accuracy_status": "NOT_MEASURED" if status != "MEASURED_ON_FROZEN_DATASET"
            else "MEASURED_ON_FROZEN_DATASET"}


__all__ = ["evaluate_proposal_run", "pairwise_grouping_metrics"]

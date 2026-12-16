"""Phase 7B/7C evaluation contract: score a grouping proposal run against an independent FROZEN ground-truth dataset.

Only tracklets labelled IDENTIFIED with a ``gt_identity_key`` are evaluable; every other label (UNKNOWN, AMBIGUOUS,
INSUFFICIENT_VISUAL_EVIDENCE, CONTAMINATED_TRACKLET, NOT_EVALUABLE) and every unannotated tracklet is excluded and
counted, never scored as wrong. Predicted groups are scored by *implied membership* (a predicted A-B-C group implies
A-C), and abstention is part of the score: an unresolved tracklet is a singleton, so its true same-player pairs count
as false splits. Every rate carries its numerator and denominator; an empty denominator yields ``None`` (undefined),
never 0 or 100 %. Without a FROZEN dataset the result is ``NOT_MEASURED``. Candidate-assisted review decisions (the
Phase 7A pack) are never a substitute, and a baseline must have UNASSISTED provenance (Phase 7C).

Failure attribution (Phase 7C) explains every missed *consecutive* same-identity appearance pair (what a chain must
recover) by the first applicable stage, using only stored reason codes; anything else is ``UNATTRIBUTED``.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from src.storage import LocalStorageService

from .evaluation import classify_gap_bucket

EVALUABLE_STATUS = "IDENTIFIED"
FAILURE_STAGES = (
    "GT_LABELS_GENUINELY_CO_PRESENT", "NO_ELIGIBLE_APPEARANCE", "OUTSIDE_SHORT_WINDOW", "CORRECT_CANDIDATE_NOT_RETRIEVED",
    "SIMILARITY_BELOW_THRESHOLD", "AMBIGUOUS_COMPETITOR", "CORRECT_CANDIDATE_RANKED_TOO_LOW", "ASSIGNMENT_CONFLICT",
    "COMPONENT_CONFLICT", "UNATTRIBUTED",
)


def _rate(num: int, den: int) -> Dict[str, Any]:
    return {"value": round(num / den, 4) if den else None, "numerator": num, "denominator": den}


def pairwise_grouping_metrics(predicted: Mapping[str, Optional[str]], truth: Mapping[str, str],
                              gaps: Optional[Mapping[Tuple[str, str], float]] = None,
                              universe: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """``predicted``: tracklet -> proposal group (None/absent = unresolved); ``truth``: evaluable tracklet -> identity;
    ``universe``: every source tracklet (for exclusion accounting)."""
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
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else round(2 * p * r / (p + r), 4))
    all_groups: Dict[str, int] = {}
    for g in (v for v in predicted.values() if v is not None):
        all_groups[g] = all_groups.get(g, 0) + 1
    size_dist: Dict[str, int] = {}
    for size in all_groups.values():
        size_dist[str(size)] = size_dist.get(str(size), 0) + 1
    universe_keys = sorted(set(universe) if universe is not None else set(keys) | set(predicted))
    n_universe, n_eval = len(universe_keys), len(keys)
    return {
        "evaluable_tracklets": n_eval, "universe_tracklets": n_universe,
        "excluded_tracklets": n_universe - n_eval,
        "evaluated_pairs": n_eval * (n_eval - 1) // 2,
        "excluded_pairs": n_universe * (n_universe - 1) // 2 - n_eval * (n_eval - 1) // 2,
        "pairwise_precision": precision, "pairwise_recall": recall, "pairwise_f1": {"value": f1},
        "true_positive_pairs": tp, "false_positive_pairs": fp, "false_negative_pairs": fn,
        "false_merge_pairs": fp, "false_split_pairs": fn,
        "group_purity": _rate(pure, in_groups),
        "association_coverage": _rate(in_groups, n_eval),
        "unresolved_coverage": _rate(n_eval - in_groups, n_eval),
        "multi_appearance_identities": sum(1 for v in identities.values() if v > 1),
        "true_identities": len(identities),
        "predicted_group_size_distribution": dict(sorted(size_dist.items(), key=lambda kv: int(kv[0]))),
        "true_pairs_by_gap_bucket": dict(sorted(by_bucket.items())),
    }


def unassisted_provenance(run_content: Mapping[str, Any]) -> Dict[str, Any]:
    """A baseline is genuinely unassisted when the run is UNASSISTED and its reconciliation run had an empty decision
    state (no review, cannot-link or link). Human-assisted runs are evaluated separately, never as the baseline."""
    from .grouping import EMPTY_DECISION_STATE_REVISION

    rec = run_content.get("reconciliation") or {}
    checks = {"mode_unassisted": run_content.get("mode") == "UNASSISTED",
              "review_free_reconciliation": rec.get("decision_state_revision") == EMPTY_DECISION_STATE_REVISION,
              "no_authoritative_context": not run_content.get("authoritative_context"),
              "no_review_issues_consumed": not run_content.get("review_issues_considered")}
    return {"verified": all(checks.values()), "checks": checks}


def _relationship_index(run_content: Mapping[str, Any]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    return {(r["earlier"].split("/", 1)[1], r["later"].split("/", 1)[1]): r for r in run_content["relationships"]}


def attribute_failures(run_content: Mapping[str, Any], truth: Mapping[str, str],
                       appearances: Mapping[str, Mapping[str, Any]],
                       reconciliation_exclusions: Sequence[Mapping[str, Any]] = (),
                       contaminated: Iterable[str] = ()) -> Dict[str, Any]:
    """First failure stage for every missed consecutive same-identity pair, plus false-link diagnostics.

    ``appearances``: tracklet -> {first_genuine_frame, last_genuine_frame, first_genuine_seconds,
    last_genuine_seconds, evidence_eligible}. Uses only stored decisions / reason codes of the frozen run."""
    group_of = {m["tracklet_id"]: g["proposal_group_id"] for g in run_content["groups"] for m in g["members"]}
    rels = _relationship_index(run_content)
    window = (run_content.get("reconciliation") or {}).get("max_short_window_seconds")
    excl = {(e.get("source_tracklet_id"), e.get("target_id")): e.get("exclusion_reason")
            for e in reconciliation_exclusions if e.get("target_id")}
    by_identity: Dict[str, List[str]] = {}
    for tid, key in truth.items():
        if tid in appearances:
            by_identity.setdefault(key, []).append(tid)
    rows, counts = [], {stage: 0 for stage in FAILURE_STAGES}
    recovered = 0
    for key, tids in sorted(by_identity.items()):
        ordered = sorted(tids, key=lambda t: (appearances[t]["first_genuine_frame"], t))
        for prev, nxt in zip(ordered, ordered[1:]):
            a, b = appearances[prev], appearances[nxt]
            if group_of.get(prev) is not None and group_of.get(prev) == group_of.get(nxt):
                recovered += 1
                continue
            gap = None
            if a.get("last_genuine_seconds") is not None and b.get("first_genuine_seconds") is not None:
                gap = round(b["first_genuine_seconds"] - a["last_genuine_seconds"], 3)
            rel = rels.get((prev, nxt))
            detail: Dict[str, Any] = {"decision": rel["decision"] if rel else None,
                                      "reasons": rel["reasons"] if rel else None,
                                      "appearance_similarity": rel["appearance_similarity"] if rel else None,
                                      "candidate_rank": rel["candidate_rank"] if rel else None,
                                      "margin": rel["margin"] if rel else None}
            if b["first_genuine_frame"] <= a["last_genuine_frame"]:
                stage = "GT_LABELS_GENUINELY_CO_PRESENT"
            elif not (a.get("evidence_eligible") and b.get("evidence_eligible")):
                stage = "NO_ELIGIBLE_APPEARANCE"
            elif window is not None and gap is not None and gap > float(window):
                stage = "OUTSIDE_SHORT_WINDOW"
            elif rel is None:
                stage = "CORRECT_CANDIDATE_NOT_RETRIEVED"
                detail["reconciliation_exclusion"] = excl.get((nxt, prev)) or "NOT_IN_TOP_K"
            else:
                stage = {
                    "BELOW_MIN_SIMILARITY": "SIMILARITY_BELOW_THRESHOLD",
                    "ABSTAINED_LOW_MARGIN": "AMBIGUOUS_COMPETITOR",
                    "ABSTAINED_RECONCILIATION_AMBIGUITY": "AMBIGUOUS_COMPETITOR",
                    "REJECTED_COMPONENT_CONFLICT": "COMPONENT_CONFLICT",
                }.get(rel["decision"])
                if rel["decision"] == "NOT_SELECTED_BY_ASSIGNMENT":
                    stage = "CORRECT_CANDIDATE_RANKED_TOO_LOW" if (rel["candidate_rank"] or 1) > 1 else "ASSIGNMENT_CONFLICT"
                if rel["decision"] == "FILTERED":
                    reasons = set(rel["reasons"] or [])
                    stage = ("NO_ELIGIBLE_APPEARANCE" if reasons & {"INELIGIBLE_EVIDENCE", "INSUFFICIENT_VALID_SAMPLES"}
                             else "GT_LABELS_GENUINELY_CO_PRESENT" if "NOT_CHRONOLOGICALLY_SEPARABLE" in reasons
                             else "UNATTRIBUTED")
                stage = stage or "UNATTRIBUTED"
            counts[stage] += 1
            rows.append({"gt_identity_key": key, "earlier": prev, "later": nxt, "genuine_gap_seconds": gap,
                         "gap_bucket": classify_gap_bucket(gap), "failure_stage": stage, **detail})
    false_links = []
    contaminated = set(contaminated)
    for r in run_content["relationships"]:
        if r["decision"] != "SELECTED":
            continue
        e, l = r["earlier"].split("/", 1)[1], r["later"].split("/", 1)[1]
        if e in truth and l in truth and truth[e] != truth[l]:
            kind = "LINK_BETWEEN_DIFFERENT_IDENTITIES"
        elif e in contaminated or l in contaminated:
            kind = "LINK_THROUGH_CONTAMINATED_TRACKLET"
        else:
            continue
        false_links.append({"earlier": e, "later": l, "kind": kind, "appearance_similarity": r["appearance_similarity"],
                            "margin": r["margin"], "candidate_rank": r["candidate_rank"],
                            "genuine_gap_seconds": r["genuine_gap_seconds"]})
    total = recovered + len(rows)
    return {"consecutive_same_identity_pairs": total, "recovered": _rate(recovered, total),
            "missed": len(rows), "missed_by_first_failure_stage": counts,
            "missed_by_gap_bucket": _bucket_counts(rows), "missed_pairs": rows,
            "false_links": false_links, "false_link_count": len(false_links)}


def _bucket_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    for r in rows:
        bucket = r["gap_bucket"] or "UNKNOWN_GAP"
        out.setdefault(bucket, {})
        out[bucket][r["failure_stage"]] = out[bucket].get(r["failure_stage"], 0) + 1
    return dict(sorted(out.items()))


def _appearances(store: LocalStorageService, match_id: str, run_content: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    from .canonical_store import load_job_observations

    obs = load_job_observations(store, match_id, run_content["job_id"])
    eligible = {u["tracklet_id"]: u["evidence_eligible"] for u in run_content["unresolved"]}
    for g in run_content["groups"]:
        for m in g["members"]:
            eligible[m["tracklet_id"]] = True
    out = {}
    for tid, o in obs.tracklets.items():
        if o.genuine_frames is None or not o.genuine_frames.size:
            continue
        f, l = int(o.genuine_frames[0]), int(o.genuine_frames[-1])
        out[tid] = {"first_genuine_frame": f, "last_genuine_frame": l,
                    "first_genuine_seconds": obs.clock.seconds(f) if obs.clock else None,
                    "last_genuine_seconds": obs.clock.seconds(l) if obs.clock else None,
                    "evidence_eligible": eligible.get(tid, False)}
    return out


def evaluate_proposal_run(store: LocalStorageService, match_id: str, proposal_run_id: str,
                          dataset_id: Optional[str] = None) -> Dict[str, Any]:
    """Read-only. NOT_MEASURED unless a FROZEN dataset for the run's job exists and has same-identity pairs."""
    from .ground_truth import GroundTruthAnnotationService, GroundTruthDatasetStatus
    from .grouping import GroupingProposalService
    from .reconciliation import ShadowReconciliationService

    run = GroupingProposalService(match_id, store=store).load_run(proposal_run_id)["content"]
    gt = GroundTruthAnnotationService(match_id, store=store)
    candidates = [d for d in gt.list_datasets(job_id=run["job_id"])
                  if d.get("dataset_status") == GroundTruthDatasetStatus.FROZEN.value
                  and d.get("integrity_status") != "CORRUPT"
                  and (dataset_id is None or d.get("dataset_id") == dataset_id)]
    provenance = unassisted_provenance(run)
    base = {"proposal_run_id": proposal_run_id, "mode": run["mode"], "match_id": match_id, "job_id": run["job_id"],
            "profile": run["config"]["profile"], "unassisted_provenance": provenance,
            "evaluation_role": "UNASSISTED_BASELINE" if provenance["verified"] else "ASSISTED_OR_UNVERIFIED (not a baseline)"}
    if not candidates:
        return {**base, "status": "NOT_MEASURED", "reason": "NO_FROZEN_GROUND_TRUTH_DATASET",
                "real_match_reid_accuracy_status": "NOT_MEASURED"}
    dataset = gt.get_dataset(candidates[0]["dataset_id"])   # listing is newest first
    run_video = run["dependencies"].get("source_video_sha256")
    if dataset.get("source_video_sha256") and run_video and dataset["source_video_sha256"] != run_video:
        return {**base, "status": "NOT_MEASURED", "reason": "DATASET_SOURCE_VIDEO_MISMATCH",
                "real_match_reid_accuracy_status": "NOT_MEASURED"}
    truth, excluded, contaminated = {}, {}, []
    for ann in dataset["annotations"]:
        status = ann.get("label_status") or "UNLABELLED"
        if status == EVALUABLE_STATUS and ann.get("gt_identity_key"):
            truth[ann["tracklet_id"]] = ann["gt_identity_key"]
        else:
            excluded[status] = excluded.get(status, 0) + 1
            if status == "CONTAMINATED_TRACKLET":
                contaminated.append(ann["tracklet_id"])
    appearances = _appearances(store, match_id, run)
    unannotated = sorted(set(appearances) - {a["tracklet_id"] for a in dataset["annotations"]})
    if unannotated:
        excluded["UNANNOTATED"] = len(unannotated)
    predicted = {m["tracklet_id"]: g["proposal_group_id"] for g in run["groups"] for m in g["members"]}
    metrics = pairwise_grouping_metrics(predicted, truth, universe=appearances.keys())
    exclusions = ShadowReconciliationService(match_id, store=store)._load_run_bundle(
        run["dependencies"]["reconciliation_run_id"])["exclusions"]
    attribution = attribute_failures(run, truth, appearances, exclusions, contaminated)
    status = "MEASURED_ON_FROZEN_DATASET" if metrics["true_positive_pairs"] + metrics["false_split_pairs"] else \
        "INSUFFICIENT_GROUND_TRUTH"
    return {**base, "status": status, "dataset_id": dataset["dataset_id"], "dataset_split": dataset.get("dataset_split"),
            "annotation_coverage": _rate(len(dataset["annotations"]), len(appearances)),
            "excluded_annotations": dict(sorted(excluded.items())), "contaminated_tracklets": sorted(contaminated),
            "metrics": metrics, "failure_attribution": attribution,
            "real_match_reid_accuracy_status": "NOT_MEASURED" if status != "MEASURED_ON_FROZEN_DATASET"
            else "MEASURED_ON_FROZEN_DATASET"}


__all__ = ["FAILURE_STAGES", "attribute_failures", "evaluate_proposal_run", "pairwise_grouping_metrics",
           "unassisted_provenance"]

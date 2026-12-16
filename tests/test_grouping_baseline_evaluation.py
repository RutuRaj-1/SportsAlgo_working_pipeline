"""Phase 7C: grouping-baseline evaluation correctness, failure attribution and blind-annotation ingestion.

All labels here are synthetic test fixtures in temporary stores; they are never ground truth for a real match.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.identity.grouping_evaluation import (attribute_failures, evaluate_proposal_run, pairwise_grouping_metrics,
                                              unassisted_provenance)

TRUTH = {"a": "P1", "b": "P1", "c": "P1", "d": "P2", "e": "P2", "f": "P3"}


def test_perfect_grouping():
    m = pairwise_grouping_metrics({"a": "g1", "b": "g1", "c": "g1", "d": "g2", "e": "g2"}, TRUTH)
    assert m["pairwise_precision"]["value"] == m["pairwise_recall"]["value"] == m["pairwise_f1"]["value"] == 1.0
    assert (m["false_merge_pairs"], m["false_split_pairs"]) == (0, 0) and m["group_purity"]["value"] == 1.0
    assert m["unresolved_coverage"] == {"value": round(1 / 6, 4), "numerator": 1, "denominator": 6}   # f is alone


def test_fragmented_and_all_abstaining_predictions_have_undefined_precision():
    for predicted in ({}, {k: None for k in TRUTH}):
        m = pairwise_grouping_metrics(predicted, TRUTH)
        assert m["pairwise_precision"] == {"value": None, "numerator": 0, "denominator": 0}   # undefined, not 0/100 %
        assert m["pairwise_recall"] == {"value": 0.0, "numerator": 0, "denominator": 4}
        assert m["pairwise_f1"]["value"] is None and m["false_split_pairs"] == 4
        assert m["group_purity"]["value"] is None and m["association_coverage"]["value"] == 0.0


def test_incorrect_merge_split_and_transitive_implied_pairs():
    m = pairwise_grouping_metrics({"a": "g1", "b": "g1", "d": "g1"}, TRUTH)   # one A-B-D chain: implies A-D, B-D
    assert (m["true_positive_pairs"], m["false_merge_pairs"], m["false_split_pairs"]) == (1, 2, 3)
    assert m["group_purity"] == {"value": round(2 / 3, 4), "numerator": 2, "denominator": 3}
    split = pairwise_grouping_metrics({"a": "g1", "b": "g2", "c": "g2"}, {"a": "P1", "b": "P1", "c": "P1"})
    assert (split["true_positive_pairs"], split["false_split_pairs"]) == (1, 2)


def test_unknown_contaminated_and_unannotated_tracklets_are_excluded_not_wrong():
    truth = {"a": "P1", "b": "P1"}                    # x (UNKNOWN), y (CONTAMINATED), z (unannotated) not evaluable
    m = pairwise_grouping_metrics({"a": "g1", "b": "g1", "x": "g1", "y": "g1"}, truth, universe=["a", "b", "x", "y", "z"])
    assert (m["true_positive_pairs"], m["false_merge_pairs"]) == (1, 0)
    assert (m["evaluable_tracklets"], m["excluded_tracklets"], m["evaluated_pairs"], m["excluded_pairs"]) == (2, 3, 1, 9)
    assert m["predicted_group_size_distribution"] == {"4": 1}


def test_scoring_is_deterministic():
    predicted = {"a": "g1", "b": "g1", "d": "g2", "f": "g2"}
    assert json.dumps(pairwise_grouping_metrics(predicted, TRUTH), sort_keys=True) == \
        json.dumps(pairwise_grouping_metrics(dict(reversed(list(predicted.items()))), dict(reversed(list(TRUTH.items())))),
                   sort_keys=True)


def _rel(earlier, later, decision, sim=0.85, rank=1, margin=0.1, reasons=None):
    return {"earlier": f"j/{earlier}", "later": f"j/{later}", "decision": decision, "reasons": reasons or [],
            "appearance_similarity": sim, "candidate_rank": rank, "margin": margin, "genuine_gap_seconds": 5.0}


def test_failure_attribution_uses_stored_reason_codes():
    apps = {t: {"first_genuine_frame": f, "last_genuine_frame": f + 50, "first_genuine_seconds": f / 30,
                "last_genuine_seconds": (f + 50) / 30, "evidence_eligible": t != "q"}
            for t, f in {"a": 0, "b": 300, "c": 600, "d": 900, "e": 1200, "f": 1500, "g": 1800, "h": 2100,
                         "q": 2400, "r": 2700, "s": 3800 * 30 // 30 * 1}.items()}
    apps["s"].update(first_genuine_frame=2751 + 31 * 30, first_genuine_seconds=(2751 + 31 * 30) / 30)
    truth = {k: "P1" for k in ("a", "b", "c", "d", "e", "f", "g", "h", "q", "r", "s")}
    run = {"reconciliation": {"max_short_window_seconds": 30.0},
           "groups": [{"proposal_group_id": "g1", "members": [{"tracklet_id": "a"}, {"tracklet_id": "b"}]}],
           "relationships": [_rel("a", "b", "SELECTED"), _rel("b", "c", "BELOW_MIN_SIMILARITY", sim=0.7),
                             _rel("c", "d", "ABSTAINED_LOW_MARGIN", margin=0.01),
                             _rel("d", "e", "NOT_SELECTED_BY_ASSIGNMENT", rank=3),
                             _rel("e", "f", "NOT_SELECTED_BY_ASSIGNMENT", rank=1),
                             _rel("f", "g", "REJECTED_COMPONENT_CONFLICT"),
                             _rel("x", "y", "SELECTED")]}                      # h<-g: no candidate at all
    out = attribute_failures(run, truth, apps, reconciliation_exclusions=[
        {"source_tracklet_id": "h", "target_id": "g", "exclusion_reason": "TEMPORAL_OVERLAP_CONFLICT"}])
    stages = {(r["earlier"], r["later"]): r["failure_stage"] for r in out["missed_pairs"]}
    assert stages == {("b", "c"): "SIMILARITY_BELOW_THRESHOLD", ("c", "d"): "AMBIGUOUS_COMPETITOR",
                      ("d", "e"): "CORRECT_CANDIDATE_RANKED_TOO_LOW", ("e", "f"): "ASSIGNMENT_CONFLICT",
                      ("f", "g"): "COMPONENT_CONFLICT", ("g", "h"): "CORRECT_CANDIDATE_NOT_RETRIEVED",
                      ("h", "q"): "NO_ELIGIBLE_APPEARANCE", ("q", "r"): "NO_ELIGIBLE_APPEARANCE",
                      ("r", "s"): "OUTSIDE_SHORT_WINDOW"}
    assert next(r for r in out["missed_pairs"] if r["earlier"] == "g")["reconciliation_exclusion"] == "TEMPORAL_OVERLAP_CONFLICT"
    assert out["recovered"] == {"value": 0.1, "numerator": 1, "denominator": 10}
    run["relationships"].append(_rel("b", "m", "SELECTED"))
    links = attribute_failures(run, {**truth, "m": "P2"}, {**apps, "m": {**apps["b"]}})["false_links"]
    assert [(l["earlier"], l["later"], l["kind"]) for l in links] == [("b", "m", "LINK_BETWEEN_DIFFERENT_IDENTITIES")]


def test_unassisted_provenance_detects_assisted_runs():
    from src.identity.grouping import EMPTY_DECISION_STATE_REVISION

    clean = {"mode": "UNASSISTED", "reconciliation": {"decision_state_revision": EMPTY_DECISION_STATE_REVISION},
             "authoritative_context": None, "review_issues_considered": None}
    assert unassisted_provenance(clean)["verified"] is True
    assisted = {**clean, "mode": "ASSISTED", "authoritative_context": [{"canonical_identity_id": "cid"}]}
    assert unassisted_provenance(assisted)["verified"] is False
    reviewed = {**clean, "reconciliation": {"decision_state_revision": "f" * 64}}
    assert unassisted_provenance(reviewed)["checks"]["review_free_reconciliation"] is False


# ---------------------------------------------------------------------------------------------------------------
# Store: blind export ingestion -> DRAFT -> freeze -> evaluation (synthetic fixture labels only)
# ---------------------------------------------------------------------------------------------------------------
def _hashes(root: Path, sub: str) -> dict:
    base = root / sub
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(base.rglob("*")) if p.is_file()} if base.exists() else {}


def test_ingest_freeze_and_evaluate_without_touching_predictions(tmp_path, monkeypatch):
    from src.identity.annotation_ingest import EXPORT_SCHEMA, ingest_export, validate_export
    from src.identity.ground_truth import GroundTruthAnnotationService
    from src.identity.grouping import GroupingConfig, GroupingProposalService
    from tests.test_overlay_memory_snapshot import _workspace

    st, mid, jid = _workspace(tmp_path, monkeypatch)
    config = GroupingConfig(profile="CUSTOM", min_similarity=0.5, min_margin=0.0, abstain_on_reconciliation_ambiguity=False)
    run_id = GroupingProposalService(mid, store=st).generate(jid, mode="UNASSISTED", config=config)["proposal_run_id"]
    assert evaluate_proposal_run(st, mid, run_id)["status"] == "NOT_MEASURED"
    task_map = {"T001": "trk_0104", "T002": "trk_0218", "T003": "trk_0250"}
    export = {"schema": EXPORT_SCHEMA, "pack_id": "fixture_pack", "match_id": mid, "job_id": jid,
              "annotator_id": "Fixture Annotator", "prediction_exposure": "NONE",
              "labels": [{"task_id": "T001", "tracklet_id": "trk_0104", "label_status": "IDENTIFIED",
                          "gt_identity_key": "GT_PLAYER_001", "confidence": "HIGH"},
                         {"task_id": "T002", "tracklet_id": "trk_0218", "label_status": "IDENTIFIED",
                          "gt_identity_key": "GT_PLAYER_001", "confidence": "MEDIUM"},
                         {"task_id": "T003", "tracklet_id": "trk_0250", "label_status": "CONTAMINATED_TRACKLET",
                          "note": "two players ", "confidence": "LOW"}]}   # trailing space: stored stripped
    for bad in ({**export, "annotator_id": "[YOUR NAME]"},
                {**export, "labels": [{**export["labels"][0], "task_id": "T009"}]},
                {**export, "labels": [{**export["labels"][2], "gt_identity_key": "GT_PLAYER_002"}]},
                {**export, "labels": export["labels"] + [export["labels"][0]]}):
        with pytest.raises(Exception):
            validate_export(bad, task_map)
    before = {**_hashes(st.root, f"matches/{mid}/identity_proposals"), **_hashes(st.root, f"matches/{mid}/reviews"),
              **_hashes(st.root, f"matches/{mid}/identity_canonical")}
    first = ingest_export(st, export, task_map)
    again = ingest_export(st, export, task_map, dataset_id=first["dataset_id"])
    assert first["annotations_applied"] == 3 and again["annotations_unchanged"] == 3 and again["annotations_applied"] == 0
    gt = GroundTruthAnnotationService(mid, store=st)
    assert evaluate_proposal_run(st, mid, run_id)["status"] == "NOT_MEASURED"      # DRAFT is never evaluated
    gt.freeze_dataset(first["dataset_id"], annotator_id="Fixture Annotator", freeze_note="fixture")
    result = evaluate_proposal_run(st, mid, run_id)
    assert result["status"] == "MEASURED_ON_FROZEN_DATASET" and result["evaluation_role"] == "UNASSISTED_BASELINE"
    assert result["contaminated_tracklets"] == ["trk_0250"] and result["excluded_annotations"]["CONTAMINATED_TRACKLET"] == 1
    assert result["metrics"]["evaluable_tracklets"] == 2
    assert result["failure_attribution"]["consecutive_same_identity_pairs"] == 1
    assert json.dumps(evaluate_proposal_run(st, mid, run_id), sort_keys=True) == json.dumps(result, sort_keys=True)
    after = {**_hashes(st.root, f"matches/{mid}/identity_proposals"), **_hashes(st.root, f"matches/{mid}/reviews"),
             **_hashes(st.root, f"matches/{mid}/identity_canonical")}
    assert after == before                       # evaluation and ingestion never touch predictions or identity history
    with pytest.raises(Exception):               # frozen datasets are never edited in place
        ingest_export(st, export, task_map, dataset_id=first["dataset_id"])

"""Phase 7B: shadow-mode automatic identity group proposals (controlled engine inputs + temporary stores only)."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from src.identity import generation_jobs as gj
from src.identity import grouping as grp
from src.identity import grouping_jobs as gpj
from src.identity.grouping import EdgeData, GroupingConfig, GroupingProposalService, NodeData, Seed, propose_groups

CFG = GroupingConfig.for_profile("CONSERVATIVE")


def N(tid, first, last, *, eligible=True, genuine=None, job="job_x"):
    frames = np.arange(first, last + 1) if genuine is None else np.asarray(sorted(genuine))
    return NodeData(key=f"{job}/{tid}", job_id=job, tracklet_id=tid, source_track_id=int(tid.split("_")[1]),
                    first_frame=first, last_frame=last, first_genuine_frame=int(frames[0]),
                    last_genuine_frame=int(frames[-1]), genuine_frames=frames, first_genuine_seconds=frames[0] / 30.0,
                    last_genuine_seconds=frames[-1] / 30.0, evidence_eligible=eligible,
                    outcome="UNRESOLVED_IDENTITY" if eligible else "INELIGIBLE_EVIDENCE")


def E(later, earlier, sim, *, job="job_x", ambiguous=False, samples=3, cid=None):
    return EdgeData(a=f"{job}/{later}", b=f"{job}/{earlier}", similarity=sim, rank=1, ambiguity_flag=ambiguous,
                    candidate_id=cid or f"rc_{later}_{earlier}", valid_sample_count=samples, prototype_count=3,
                    used_unmasked_fallback=True, visibility_mask_status="ALL_ZERO_UNAVAILABLE")


def nodes(*items):
    return {n.key: n for n in items}


def members(result):
    return [[m["tracklet_id"] for m in g["members"]] for g in result["groups"]]


def decision(result, earlier, later):
    rid = grp._edge_id(f"job_x/{earlier}", f"job_x/{later}")
    return next(r for r in result["relationships"] if r["relationship_id"] == rid)


# ---------------------------------------------------------------------------------------------------------------
# Engine (A-I) and negative controls
# ---------------------------------------------------------------------------------------------------------------
def test_a_three_separated_appearances_form_one_group():
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0003", 900, 1000))
    result = propose_groups(ns, [E("trk_0002", "trk_0001", 0.92), E("trk_0003", "trk_0002", 0.91)], config=CFG)
    assert members(result) == [["trk_0001", "trk_0002", "trk_0003"]]
    group = result["groups"][0]
    assert group["kind"] == "MACHINE_GROUP" and group["proposal_label"] == "G001"
    assert [g["genuine_gap_seconds"] for g in group["genuine_gaps"]] == [10.0, 13.333]
    assert len(group["supporting_relationships"]) == 2 and result["summary"]["unresolved_tracklets"] == 0


def _chain_with_cannot_link():
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0003", 900, 1000))
    edges = [E("trk_0002", "trk_0001", 0.95), E("trk_0003", "trk_0002", 0.90)]
    return ns, edges, [("job_x/trk_0001", "job_x/trk_0003")]


def test_b_transitive_cannot_link_prevents_invalid_group():
    ns, edges, cannot = _chain_with_cannot_link()
    result = propose_groups(ns, edges, config=CFG, mode="ASSISTED", cannot_links=cannot)
    assert members(result) == [["trk_0001", "trk_0002"]]                     # A-B accepted, B-C refused
    rejected = decision(result, "trk_0002", "trk_0003")
    assert rejected["decision"] == "REJECTED_COMPONENT_CONFLICT" and rejected["reasons"] == ["TRANSITIVE_CANNOT_LINK"]
    assert result["summary"]["active_cannot_link_violations"] == 0


def test_b_negative_control_without_component_validation(monkeypatch):
    ns, edges, cannot = _chain_with_cannot_link()
    monkeypatch.setattr(grp.ComponentConflictValidator, "validate_merge", staticmethod(lambda a, b, p: (True, None, None)))
    result = propose_groups(ns, edges, config=CFG, mode="ASSISTED", cannot_links=cannot)
    assert members(result) == [["trk_0001", "trk_0002", "trk_0003"]]       # pairwise-only checks accept A-B-C
    assert result["summary"]["active_cannot_link_violations"] == 1          # ... violating the A/C cannot-link


def test_c_simultaneous_genuine_observations_prevent_grouping():
    ns = nodes(N("trk_0001", 0, 300), N("trk_0002", 250, 600))          # 51 genuinely co-present frames
    result = propose_groups(ns, [E("trk_0002", "trk_0001", 0.99)], config=CFG)
    assert result["groups"] == []
    assert decision(result, "trk_0001", "trk_0002")["reasons"] == ["NOT_CHRONOLOGICALLY_SEPARABLE"]
    # Synthetic-only overlap is not co-presence: genuine frames end before the next tracklet's genuine frames start.
    ns2 = nodes(N("trk_0001", 0, 300, genuine=range(0, 200)), N("trk_0002", 250, 600))
    assert members(propose_groups(ns2, [E("trk_0002", "trk_0001", 0.99)], config=CFG)) == [["trk_0001", "trk_0002"]]
    # Defence in depth: the component check itself refuses genuinely co-present members.
    assert propose_groups(ns, [E("trk_0002", "trk_0001", 0.99)], config=CFG)["summary"]["invalid_co_present_group_memberships"] == 0


def _competition(sim_b1, sim_b2, margin=0.04):
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0003", 410, 520))
    edges = [E("trk_0002", "trk_0001", sim_b1), E("trk_0003", "trk_0001", sim_b2)]
    return ns, edges, CFG.model_copy(update={"min_margin": margin, "profile": "CUSTOM"})


def test_d_competing_successors_resolved_deterministically():
    ns, edges, cfg = _competition(0.95, 0.85)
    result = propose_groups(ns, edges, config=cfg)
    assert members(result) == [["trk_0001", "trk_0002"]]
    assert decision(result, "trk_0001", "trk_0003")["decision"] == "NOT_SELECTED_BY_ASSIGNMENT"
    selected = decision(result, "trk_0001", "trk_0002")
    assert selected["margin"] == 0.1 and selected["competitors"][0]["later"] == "job_x/trk_0003"
    # Exact tie with zero margin: deterministic choice, identical over repeated and shuffled runs.
    ns, edges, cfg = _competition(0.9, 0.9, margin=0.0)
    outcomes = set()
    for seed in range(6):
        shuffled = edges[:]
        random.Random(seed).shuffle(shuffled)
        outcomes.add(json.dumps(propose_groups(dict(reversed(list(ns.items()))), shuffled, config=cfg), sort_keys=True))
    assert len(outcomes) == 1


def test_d_negative_control_without_one_to_one_assignment(monkeypatch):
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0003", 600, 700))
    edges = [E("trk_0002", "trk_0001", 0.95), E("trk_0003", "trk_0001", 0.95)]   # equal: margin stage cannot help
    cfg = CFG.model_copy(update={"min_margin": 0.0, "profile": "CUSTOM"})
    grouped = members(propose_groups(ns, edges, config=cfg))
    assert len(grouped) == 1 and len(grouped[0]) == 2 and grouped[0][0] == "trk_0001"   # one successor only

    def select_everything(self, node_ids, candidate_edges, forbidden_pairs=None):
        return [(s, d, c) for (s, d), c in candidate_edges.items()], [], []

    monkeypatch.setattr(grp.BipartiteAssignmentSolver, "solve_assignment", select_everything)
    branched = propose_groups(ns, edges, config=cfg)
    assert members(branched) == [["trk_0001", "trk_0002", "trk_0003"]]   # trk_0001 would get two successors


def test_e_unmatched_tracklet_remains_unresolved():
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0009", 2000, 2100))
    result = propose_groups(ns, [E("trk_0002", "trk_0001", 0.93)], config=CFG)
    unresolved = {u["tracklet_id"]: u["reason"] for u in result["unresolved"]}
    assert unresolved == {"trk_0009": "NO_CANDIDATE_RELATIONSHIP"}


def test_f_low_margin_or_flagged_relationship_abstains():
    ns, edges, cfg = _competition(0.90, 0.88)                      # margin 0.02 < 0.04
    result = propose_groups(ns, edges, config=cfg)
    assert result["groups"] == []
    assert decision(result, "trk_0001", "trk_0002")["decision"] == "ABSTAINED_LOW_MARGIN"
    assert {u["reason"] for u in result["unresolved"]} == {"ABSTAINED_AMBIGUOUS", "NO_ACCEPTED_RELATIONSHIP"}
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500))
    flagged = [E("trk_0002", "trk_0001", 0.95, ambiguous=True)]
    assert propose_groups(ns, flagged, config=CFG)["groups"] == []                          # conservative abstains
    explore = propose_groups(ns, flagged, config=GroupingConfig.for_profile("EXPLORATORY"))
    assert explore["groups"][0]["status"] == "REVIEW_REQUIRED"                               # exploratory flags
    assert "RECONCILIATION_AMBIGUITY_FLAG" in explore["groups"][0]["review_flags"]


def test_g_ineligible_tracklets_get_no_fabricated_scores():
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500, eligible=False))
    edge = E("trk_0002", "trk_0001", None)
    result = propose_groups(ns, [edge], config=CFG)
    rel = decision(result, "trk_0001", "trk_0002")
    assert rel["decision"] == "FILTERED" and "INELIGIBLE_EVIDENCE" in rel["reasons"]
    assert rel["appearance_similarity"] is None and result["groups"] == []
    assert {u["tracklet_id"]: u["reason"] for u in result["unresolved"]}["trk_0002"] == "INELIGIBLE_EVIDENCE"
    assert result["summary"]["evidence_eligible_nodes"] == 1 and result["summary"]["source_tracklets"] == 2


def test_h_i_identical_and_reordered_inputs_give_identical_content():
    ns = nodes(*(N(f"trk_{i:04d}", 300 * i, 300 * i + 100) for i in range(1, 9)))
    edges = [E(f"trk_{i + 1:04d}", f"trk_{i:04d}", 0.81 + 0.01 * i) for i in range(1, 8)]
    edges += [E(f"trk_{i + 2:04d}", f"trk_{i:04d}", 0.7 + 0.01 * i) for i in range(1, 7)]
    reference = json.dumps(propose_groups(ns, edges, config=CFG), sort_keys=True)
    assert json.dumps(propose_groups(ns, list(edges), config=CFG), sort_keys=True) == reference
    for seed in range(5):
        e2, keys = edges[:], list(ns)
        random.Random(seed).shuffle(e2)
        random.Random(seed).shuffle(keys)
        assert json.dumps(propose_groups({k: ns[k] for k in keys}, e2, config=CFG), sort_keys=True) == reference


def test_assisted_respects_authoritative_identities_and_marks_new_members():
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500), N("trk_0003", 900, 1000), N("trk_0004", 1400, 1500))
    seeds = [Seed("cid_a", ["job_x/trk_0001", "job_x/trk_0002"], "PROVISIONAL"),
             Seed("cid_b", ["job_x/trk_0004"], "PROVISIONAL")]
    edges = [E("trk_0002", "trk_0001", 0.6), E("trk_0003", "trk_0002", 0.93), E("trk_0004", "trk_0003", 0.92)]
    result = propose_groups(ns, edges, config=CFG, mode="ASSISTED", seeds=seeds,
                            node_warnings={"job_x/trk_0003": [{"issue_id": "RI9", "kind": "POSSIBLE_CONTAMINATION",
                                                               "status": "OPEN"}]})
    group = result["groups"][0]
    assert group["kind"] == "EXTENDS_AUTHORITATIVE_IDENTITY" and group["authoritative_identity_ids"] == ["cid_a"]
    roles = {m["tracklet_id"]: m["role"] for m in group["members"]}
    assert roles == {"trk_0001": "AUTHORITATIVE_MEMBER", "trk_0002": "AUTHORITATIVE_MEMBER", "trk_0003": "MACHINE_PROPOSED"}
    assert decision(result, "trk_0001", "trk_0002")["decision"] == "HUMAN_ESTABLISHED"     # similarity 0.6 irrelevant
    assert decision(result, "trk_0003", "trk_0004")["reasons"] == ["WOULD_MERGE_AUTHORITATIVE_IDENTITIES"]
    assert group["status"] == "REVIEW_REQUIRED" and "TRACKLET_REVIEW_ISSUE" in group["review_flags"]
    with pytest.raises(Exception):
        propose_groups(ns, edges, config=CFG, mode="UNASSISTED", seeds=seeds)


# ---------------------------------------------------------------------------------------------------------------
# Store, jobs and API (J-R)
# ---------------------------------------------------------------------------------------------------------------
def _ws(tmp_path, monkeypatch):
    from tests.test_overlay_memory_snapshot import _workspace
    return _workspace(tmp_path, monkeypatch)


OPEN = GroupingConfig(profile="CUSTOM", min_similarity=0.5, min_margin=0.0, abstain_on_reconciliation_ambiguity=False)


def _files(root: Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "locks" not in p.parts}


def _identity_state(st, mid):
    from src.identity.canonical_store import CanonicalIdentityStore
    from src.identity.player_memory import PlayerIdentityMemory

    audit = st.safe_resolve(Path("matches") / mid / "reviews" / "audit_history.jsonl")
    memory = PlayerIdentityMemory(mid, store=st).get_memory_summary()
    cstore = CanonicalIdentityStore(mid, store=st)
    memory_dir = st.safe_resolve(Path("matches") / mid / "identity_memory")
    return {"audit": audit.read_bytes() if audit.is_file() else None,
            "canonical_revision": cstore.revision_of(cstore.dependencies()),
            "memory": (memory["memory_health"], memory["memory_revision"]),
            "memory_files": _files(memory_dir)}


def test_store_generation_is_deterministic_non_authoritative_and_read_only(tmp_path, monkeypatch):
    st, mid, jid = _ws(tmp_path, monkeypatch)
    out = st.get_job_output_dir(mid, jid)
    stage_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.parquet")}
    before = _identity_state(st, mid)
    svc = GroupingProposalService(mid, store=st)
    first = svc.generate(jid, mode="UNASSISTED", config=OPEN)
    again = GroupingProposalService(mid, store=st).generate(jid, mode="UNASSISTED", config=OPEN)
    assert again["proposal_run_id"] == first["proposal_run_id"] and again["idempotent_reuse"] is True   # H
    recomputed = svc.compute(jid, "UNASSISTED", OPEN, first["manifest"]["reconciliation_run_id"])
    assert recomputed["content"] == svc.load_run(first["proposal_run_id"])["content"]                 # H
    assert _identity_state(st, mid) == before                                                          # P, Q
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob("*.parquet")} == stage_hashes  # R

    run_id = first["proposal_run_id"]
    snapshot = _files(st.root)
    run = svc.get_run(run_id)
    groups = svc.list_groups(run_id)
    for g in groups["groups"]:
        svc.get_group(run_id, g["proposal_group_id"])
    svc.list_runs(jid)
    assert _files(st.root) == snapshot                                                                  # N
    assert run["freshness"]["status"] == "CURRENT" and run["authoritative"] is False
    assert run["summary"]["source_tracklets"] >= 3


def test_j_authoritative_change_stales_assisted_run_k_unassisted_never_reads_humans(tmp_path, monkeypatch):
    from src.identity.identity_transactions import IdentityEventSubmission, submit_identity_event
    from src.identity.reconciliation import ReconciliationConfig, ShadowReconciliationService

    st, mid, jid = _ws(tmp_path, monkeypatch)
    svc = GroupingProposalService(mid, store=st)
    assisted = svc.generate(jid, mode="ASSISTED", config=OPEN)
    with monkeypatch.context() as patch:                            # K: unassisted touches no human information
        def forbidden(*a, **k):
            raise AssertionError("UNASSISTED mode read human review information")
        patch.setattr(grp, "_assisted_inputs", forbidden)
        patch.setattr(grp, "_review_issues", forbidden)
        clean = svc.generate(jid, mode="UNASSISTED", config=OPEN)
    clean_run = clean["manifest"]["reconciliation_run_id"]
    code, _ = submit_identity_event(mid, IdentityEventSubmission(
        event_type="link_tracklets", job_id=jid, idempotency_key="grouping-j-0001", reviewer="QA",
        subject={"source_track_id": 104}, object={"source_track_id": 218}), store=st)
    assert code == 201
    fresh = svc.freshness(assisted["proposal_run_id"])
    assert fresh["status"] == "STALE" and "canonical_revision" in fresh["changed_dependencies"]          # J
    assert svc.freshness(clean["proposal_run_id"])["status"] == "CURRENT"     # unassisted never depended on reviews
    ShadowReconciliationService(mid, store=st).generate_tracklet_candidates(
        jid, config=ReconciliationConfig(reconciliation_mode="RETROSPECTIVE", force_rebuild=True))
    with pytest.raises(Exception, match="UNASSISTED_REQUIRES_REVIEW_FREE_RUN"):
        svc.generate(jid, mode="UNASSISTED", config=OPEN)                  # current run now carries human decisions
    with pytest.raises(Exception, match="UNASSISTED_REQUIRES_REVIEW_FREE_RUN"):     # refused before a job is created
        gpj.submit(st, mid, jid, gpj.GroupingJobRequest(mode="UNASSISTED"))
    jobs = gj.jobs_root(st, mid)
    assert not jobs.exists() or not any(p.name.startswith("ipg_") for p in jobs.iterdir())
    assert svc.generate(jid, mode="UNASSISTED", config=OPEN, reconciliation_run_id=clean_run)["idempotent_reuse"]


def test_o_source_change_during_computation_prevents_publication(tmp_path, monkeypatch):
    st, mid, jid = _ws(tmp_path, monkeypatch)
    stage9 = st.get_job_output_dir(mid, jid) / "stage_9_final.parquet"
    real = grp.propose_groups

    def mutate_then_compute(*args, **kwargs):
        stage9.write_bytes(stage9.read_bytes() + b"\0")
        return real(*args, **kwargs)

    monkeypatch.setattr(grp, "propose_groups", mutate_then_compute)
    with pytest.raises(Exception, match="changed while grouping proposals were computed"):
        GroupingProposalService(mid, store=st).generate(jid, mode="UNASSISTED", config=OPEN)
    assert not (st.root / "matches" / mid / "identity_proposals" / "runs").exists()


def test_l_duplicate_submissions_m_interrupted_job_recovers(tmp_path, monkeypatch):
    from src.identity import generation_worker

    st, mid, jid = _ws(tmp_path, monkeypatch)
    request = gpj.GroupingJobRequest(mode="UNASSISTED", profile="CONSERVATIVE")
    code1, first = gpj.submit(st, mid, jid, request)
    code2, second = gpj.submit(st, mid, jid, request)
    assert (code1, code2) == (202, 202) and second["outcome"] == "DEDUPLICATED"                       # L
    assert first["grouping_job_id"] == second["grouping_job_id"] and first["grouping_job_id"].startswith("ipg_")
    assert len([p for p in gj.jobs_root(st, mid).iterdir() if p.name.startswith("ipg_")]) == 1
    job_id = first["grouping_job_id"]

    with monkeypatch.context() as patch:                                                                # M
        def crash(*a, **k):
            raise RuntimeError("worker interrupted")
        patch.setattr(GroupingProposalService, "compute", crash)
        generation_worker.run_job(st.root, mid, job_id)
    failed = gj.job_status(st, mid, job_id)
    assert failed["status"] == "failed" and not (st.root / "matches" / mid / "identity_proposals" / "runs").exists()
    code3, resumed = gpj.submit(st, mid, jid, request)
    assert resumed["outcome"] == "RESUMED" and resumed["grouping_job_id"] == job_id
    generation_worker.run_job(st.root, mid, job_id)
    done = gj.job_status(st, mid, job_id)
    assert done["status"] == "completed" and done["result"]["proposal_run_id"].startswith("gpr_")
    code4, reused = gpj.submit(st, mid, jid, request)
    assert code4 == 200 and reused["outcome"] == "REUSED_COMPLETED"
    assert GroupingProposalService(mid, store=st).load_run(done["result"]["proposal_run_id"])


def test_api_contract_and_read_only_gets(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.server import app

    st, mid, jid = _ws(tmp_path, monkeypatch)
    client = TestClient(app)
    response = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/grouping-proposals",
                           json={"mode": "UNASSISTED", "profile": "CUSTOM", "sync": True,
                                 "configuration": OPEN.model_dump()})
    assert response.status_code == 200, response.text
    run_id = response.json()["proposal_run_id"]
    snapshot = _files(st.root)
    runs = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/grouping-proposals/runs").json()["runs"]
    assert [r["proposal_run_id"] for r in runs] == [run_id] and runs[0]["freshness"]["status"] == "CURRENT"
    run = client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/{run_id}").json()
    assert run["mode"] == "UNASSISTED" and run["parameter_status"] == "UNCALIBRATED_HEURISTIC"
    groups = client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/{run_id}/groups").json()
    for g in groups["groups"]:
        detail = client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/{run_id}/groups/"
                            f"{g['proposal_group_id']}").json()
        assert detail["authoritative"] is False and detail["supporting_relationships"]
    assert client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/gpr_missing0000000000000").status_code == 404
    assert _files(st.root) == snapshot
    bad = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/grouping-proposals", json={"mode": "AUTOMATIC"})
    assert bad.status_code == 422


# ---------------------------------------------------------------------------------------------------------------
# Evaluation contract
# ---------------------------------------------------------------------------------------------------------------
def test_pairwise_metrics_include_abstention_and_report_denominators():
    from src.identity.grouping_evaluation import pairwise_grouping_metrics

    truth = {"a": "P1", "b": "P1", "c": "P1", "d": "P2", "e": "P2", "f": "P3"}
    predicted = {"a": "g1", "b": "g1", "c": None, "d": "g2", "e": None, "f": "g2"}   # c, e abstained; f falsely merged
    m = pairwise_grouping_metrics(predicted, truth)
    assert (m["true_positive_pairs"], m["false_merge_pairs"], m["false_split_pairs"]) == (1, 1, 3)
    assert m["pairwise_precision"] == {"value": 0.5, "numerator": 1, "denominator": 2}
    assert m["pairwise_recall"] == {"value": 0.25, "numerator": 1, "denominator": 4}
    assert m["group_purity"] == {"value": 0.75, "numerator": 3, "denominator": 4}
    assert m["unresolved_coverage"]["numerator"] == 2 and m["association_coverage"]["denominator"] == 6


def test_evaluation_is_not_measured_without_frozen_ground_truth(tmp_path, monkeypatch):
    from src.identity.grouping_evaluation import evaluate_proposal_run

    st, mid, jid = _ws(tmp_path, monkeypatch)
    run = GroupingProposalService(mid, store=st).generate(jid, mode="UNASSISTED", config=OPEN)
    result = evaluate_proposal_run(st, mid, run["proposal_run_id"])
    assert result["status"] == "NOT_MEASURED" and result["real_match_reid_accuracy_status"] == "NOT_MEASURED"

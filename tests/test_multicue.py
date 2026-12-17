"""Phase 8A: reliability-aware multi-cue features, tracklet quality, bounded historical retrieval, grouping integration.
Controlled inputs and temporary stores only; every parameter is UNCALIBRATED_HEURISTIC."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from src.identity import grouping as grp
from src.identity.grouping import EdgeData, GroupingConfig, GroupingProposalService, Seed, propose_groups
from src.identity.memory_sources import normalize_feature
from src.identity.multicue import (CueWeights, HistoricalRetrievalConfig, SpatialScales, TrackObservations,
                                   end_summary, fuse, historical_candidates, relationship_features, tracklet_quality)
from tests.test_identity_grouping import E, N, members, nodes

FROZEN = {"CONSERVATIVE": "fdd8e567bf9f11cd4023be53e8bab6ae3b00624257ae8b55d179310bdd095aed",
          "EXPLORATORY": "573501be6ac30f21d204a6e7c891e017db4675bb612c367e66f637437eaac6dc"}
SCALES = SpatialScales()


# ---------------------------------------------------------------------------------------------------------------
# Legacy equivalence
# ---------------------------------------------------------------------------------------------------------------
def test_legacy_profiles_keep_frozen_fingerprints_and_semantics():
    for profile, fingerprint in FROZEN.items():
        cfg = GroupingConfig.for_profile(profile)
        assert cfg.fingerprint() == fingerprint and not cfg.extended
        assert set(cfg.semantic_dump()) == {"profile", "min_similarity", "min_margin",
                                            "abstain_on_reconciliation_ambiguity", "min_valid_samples", "parameter_status"}
        experimental = cfg.with_multicue(historical=True)
        assert experimental.extended and experimental.fingerprint() != fingerprint
        assert GroupingConfig(**experimental.semantic_dump()) == experimental      # round-trips through provenance


def test_multicue_with_zero_extra_weights_reproduces_the_appearance_baseline():
    ns = nodes(*(N(f"trk_{i:04d}", 300 * i, 300 * i + 100) for i in range(1, 9)))
    edges = [E(f"trk_{i + 1:04d}", f"trk_{i:04d}", 0.81 + 0.01 * i) for i in range(1, 8)]
    edges += [E(f"trk_{i + 2:04d}", f"trk_{i:04d}", 0.78 + 0.012 * i) for i in range(1, 7)]
    legacy = propose_groups(ns, edges, config=GroupingConfig.for_profile("CONSERVATIVE"))
    zero = CueWeights(temporal=0, spatial_continuity=0, motion_direction=0, boundary_reentry=0, scale_consistency=0)
    scored = []
    for e in edges:
        feats = {"cues": {"appearance": {"available": True, "similarity": e.similarity},
                          **{c: {"available": True, "score": 1.0, "reliability": 1.0}
                             for c in ("temporal", "spatial_continuity", "motion_direction", "boundary_reentry",
                                       "scale_consistency")},
                          "team": {"available": False}, "jersey": {"available": False}}}
        fusion = fuse(feats, zero)
        assert fusion["ranking_score"] == e.similarity and fusion["terms"] == {}
        scored.append(EdgeData(**{**e.__dict__, "score": fusion["ranking_score"]}))
    extended = propose_groups(ns, scored, config=GroupingConfig.for_profile("CONSERVATIVE"), extended=True)
    assert members(extended) == members(legacy)
    assert [(r["relationship_id"], r["decision"], r["margin"]) for r in extended["relationships"]] == \
        [(r["relationship_id"], r["decision"], r["margin"]) for r in legacy["relationships"]]
    # LEGACY runs never carry Phase 8A fields (byte-identical content).
    assert "ranking_score" not in legacy["relationships"][0] and "ranking_score" in extended["relationships"][0]


# ---------------------------------------------------------------------------------------------------------------
# Features: missing cues, media time, camera dependence, determinism
# ---------------------------------------------------------------------------------------------------------------
def _obs(frames, seconds, boxes):
    return TrackObservations(np.asarray(frames), np.asarray(seconds, float), np.asarray(boxes, float))


def _span(tid, first, last):
    return {"tracklet_id": tid, "first_genuine_seconds": first, "last_genuine_seconds": last,
            "first_frame_seconds": first, "last_frame_seconds": last}


def test_missing_cues_stay_unavailable_and_are_never_invented():
    feats = relationship_features(appearance={"appearance_similarity": 0.9, "valid_sample_count": 1,
                                              "prototype_count": 1},
                                  earlier=_span("trk_0001", 0, 5), later=_span("trk_0002", 8, 12),
                                  tail={"available": False, "missing_reason": "NO_GENUINE_OBSERVATIONS"},
                                  head={"available": False, "missing_reason": "NO_GENUINE_OBSERVATIONS"},
                                  clock_verified=True, retrieval_path="RECENT", scales=SCALES)
    cues = feats["cues"]
    for name in ("spatial_continuity", "motion_direction", "boundary_reentry", "scale_consistency", "camera_motion",
                 "team", "jersey"):
        assert cues[name]["available"] is False and cues[name]["score"] is None and cues[name]["missing_reason"]
    assert cues["camera_motion"]["missing_reason"].startswith("NO_CAMERA_MOTION")
    assert cues["appearance"]["reliability_level"] == "LOW"
    fusion = fuse(feats, CueWeights())
    assert set(fusion["terms"]) == {"temporal"} and "spatial_continuity" in fusion["missing"]
    no_appearance = relationship_features(appearance={"appearance_similarity": None}, earlier=_span("a", 0, 1),
                                          later=_span("b", 3, 4), tail={"available": False}, head={"available": False},
                                          clock_verified=True, retrieval_path="RECENT", scales=SCALES)
    assert fuse(no_appearance, CueWeights())["ranking_score"] is None


def test_velocity_uses_media_time_and_extraction_is_deterministic():
    frames = np.arange(10)
    boxes = [[100 + 10 * i, 100, 140 + 10 * i, 200] for i in range(10)]
    uniform = end_summary(_obs(frames, frames * 0.1, boxes), "tail", (1920, 1080), SCALES)
    assert uniform["velocity"] == [100.0, 0.0] and uniform["velocity_reliability"] == "MEDIUM"
    # Same frames, different media timestamps (variable frame rate): velocity follows real time, not frame index.
    vfr = end_summary(_obs(frames, frames * 0.05, boxes), "tail", (1920, 1080), SCALES)
    assert vfr["velocity"] == [200.0, 0.0]
    assert end_summary(_obs(frames, frames * 0.1, boxes), "tail", (1920, 1080), SCALES) == uniform
    few = end_summary(_obs([0, 1], [0.0, 0.1], boxes[:2]), "head", (1920, 1080), SCALES)
    assert few["velocity"] is None and few["velocity_missing_reason"] == "TOO_FEW_OBSERVATIONS"
    unknown = end_summary(_obs(frames, frames * 0.1, boxes), "tail", (0, 0), SCALES)
    assert unknown["boundary_available"] is False and unknown["boundary_sides"] == []


def test_motion_and_spatial_cues_are_camera_dependent_soft_evidence():
    frames = np.arange(10)
    tail = end_summary(_obs(frames, frames * 0.1, [[1880 + i, 400, 1919, 600] for i in range(10)]), "tail",
                       (1920, 1080), SCALES)
    head = end_summary(_obs(frames + 100, (frames + 100) * 0.1, [[1880, 400, 1919, 600]] * 10), "head",
                       (1920, 1080), SCALES)
    feats = relationship_features(appearance={"appearance_similarity": 0.85, "valid_sample_count": 3,
                                              "prototype_count": 3}, earlier=_span("a", 0, 0.9),
                                  later=_span("b", 10.0, 10.9), tail=tail, head=head, clock_verified=True,
                                  retrieval_path="RECENT", scales=SCALES)
    for name in ("spatial_continuity", "boundary_reentry", "scale_consistency"):
        cue = feats["cues"][name]
        assert cue["available"] and "CAMERA_DEPENDENT" in cue["flags"] and cue["reliability"] <= 0.5
    assert feats["cues"]["boundary_reentry"]["score"] == 1.0          # left on the right, re-entered on the right
    assert feats["cues"]["camera_motion"]["available"] is False
    assert abs(fuse(feats, CueWeights())["ranking_score"] - 0.85) < 0.05   # soft: cannot dominate appearance


# ---------------------------------------------------------------------------------------------------------------
# Grouping integration: ordering, co-presence, floors, cannot-link, quality, determinism
# ---------------------------------------------------------------------------------------------------------------
def _scored(edge, score, path="RECENT"):
    return EdgeData(**{**edge.__dict__, "score": score, "retrieval_path": path})


def test_temporal_ordering_copresence_and_appearance_floor_hold_for_any_score():
    cfg = GroupingConfig.for_profile("CONSERVATIVE").with_multicue()
    overlapping = nodes(N("trk_0001", 0, 300), N("trk_0002", 250, 600))
    out = propose_groups(overlapping, [_scored(E("trk_0002", "trk_0001", 0.99), 1.5)], config=cfg, extended=True)
    assert out["groups"] == [] and out["relationships"][0]["reasons"] == ["NOT_CHRONOLOGICALLY_SEPARABLE"]
    separate = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500))
    weak = propose_groups(separate, [_scored(E("trk_0002", "trk_0001", 0.70), 0.95)], config=cfg, extended=True)
    assert weak["groups"] == [] and "APPEARANCE_BELOW_FLOOR" in weak["relationships"][0]["reasons"]


def test_transitive_cannot_link_blocks_historical_chains_with_negative_control(monkeypatch):
    cfg = GroupingConfig.for_profile("CONSERVATIVE").with_multicue(historical=True)
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 2000, 2100), N("trk_0003", 4000, 4100))
    edges = [_scored(E("trk_0002", "trk_0001", 0.95), 0.96, "HISTORICAL"),
             _scored(E("trk_0003", "trk_0002", 0.93), 0.94, "HISTORICAL")]
    cannot = [("job_x/trk_0001", "job_x/trk_0003")]
    out = propose_groups(ns, edges, config=cfg, mode="ASSISTED", cannot_links=cannot, extended=True)
    assert members(out) == [["trk_0001", "trk_0002"]] and "HISTORICAL_LONG_GAP_LINK" in out["groups"][0]["review_flags"]
    monkeypatch.setattr(grp.ComponentConflictValidator, "validate_merge", staticmethod(lambda a, b, p: (True, None, None)))
    broken = propose_groups(ns, edges, config=cfg, mode="ASSISTED", cannot_links=cannot, extended=True)
    assert broken["summary"]["active_cannot_link_violations"] == 1        # the validator is what prevents it


def test_quality_and_contamination_warnings_propagate_without_changing_membership():
    cfg = GroupingConfig.for_profile("CONSERVATIVE").with_multicue()
    ns = nodes(N("trk_0001", 0, 100), N("trk_0002", 400, 500))
    edges = [_scored(E("trk_0002", "trk_0001", 0.93), 0.94)]
    quality = {"job_x/trk_0002": {"status": "REVIEW_REQUIRED", "review_flags": ["MOTION_DISCONTINUITY"]}}
    out = propose_groups(ns, edges, config=cfg, extended=True, tracklet_quality=quality)
    group = out["groups"][0]
    assert members(out) == [["trk_0001", "trk_0002"]] and group["status"] == "REVIEW_REQUIRED"
    assert "TRACKLET_QUALITY_WARNING" in group["review_flags"] and group["tracklet_quality_review_required"] == ["trk_0002"]
    # Diagnostics themselves: discontinuity, scale jump, inconsistent samples, human issue; never an identity verdict.
    frames = np.arange(12)
    boxes = [[100, 100, 140, 200]] * 6 + [[900, 100, 1000, 400]] * 6
    q = tracklet_quality(_obs(frames, frames / 30, boxes),
                         [normalize_feature(np.ones(3072), np.zeros(6)), normalize_feature(-np.ones(3072), np.zeros(6))],
                         True, human_issues=[{"issue_id": "RI1"}])
    assert q["status"] == "REVIEW_REQUIRED"
    assert {"MOTION_DISCONTINUITY", "ABRUPT_SCALE_CHANGE", "INCONSISTENT_APPEARANCE_SAMPLES",
            "HUMAN_REVIEW_ISSUE"} <= set(q["flags"])
    assert "IDENTITY_SWITCH" not in json.dumps(q)


def test_extended_ranking_is_deterministic_under_input_reordering():
    cfg = GroupingConfig.for_profile("EXPLORATORY").with_multicue(historical=True)
    ns = nodes(*(N(f"trk_{i:04d}", 300 * i, 300 * i + 100) for i in range(1, 9)))
    edges = [_scored(E(f"trk_{i + 1:04d}", f"trk_{i:04d}", 0.8 + 0.01 * i), 0.8 + 0.011 * i) for i in range(1, 8)]
    edges += [_scored(E(f"trk_{i + 3:04d}", f"trk_{i:04d}", 0.82), 0.83, "HISTORICAL") for i in range(1, 6)]
    reference = json.dumps(propose_groups(ns, edges, config=cfg, extended=True), sort_keys=True)
    for seed in range(4):
        shuffled = edges[:]
        random.Random(seed).shuffle(shuffled)
        assert json.dumps(propose_groups(dict(reversed(list(ns.items()))), shuffled, config=cfg, extended=True),
                          sort_keys=True) == reference


# ---------------------------------------------------------------------------------------------------------------
# Historical retrieval: long gaps, bounds, leakage, feature space, disabled
# ---------------------------------------------------------------------------------------------------------------
def _samples(vec_seed, t0, n=3, checkpoint="ck"):
    rng = np.random.default_rng(vec_seed)
    base = rng.normal(size=3072)
    out = []
    for i in range(n):
        feat = normalize_feature(base + rng.normal(scale=0.05, size=3072), np.zeros(6))
        out.append(({"sample_id": f"s{vec_seed}_{i}", "timestamp_seconds": t0 + i, "checkpoint_sha256": checkpoint,
                     "visibility_mask_status": "ALL_ZERO_UNAVAILABLE"}, feat))
    return out


def test_historical_retrieval_finds_long_gaps_within_bounds_without_future_leakage():
    samples = {"A": _samples(1, 0), "B": _samples(1, 60), "C": _samples(1, 400), "D": _samples(2, 70),
               "R": _samples(1, 20)}
    spans = {"A": (0.0, 5.0), "B": (60.0, 65.0), "C": (400.0, 405.0), "D": (70.0, 72.0), "R": (20.0, 22.0)}
    cfg = HistoricalRetrievalConfig(enabled=True, horizon_seconds=300.0)
    out = historical_candidates(samples, spans, cfg)
    pairs = {(c["source_tracklet_id"], c["target_tracklet_id"]) for c in out["candidates"]}
    assert ("B", "A") in pairs                                     # 55 s gap, same player
    assert ("C", "B") not in pairs and ("C", "A") not in pairs     # beyond the 300 s horizon
    assert ("B", "R") in pairs                                     # 38 s gap (> 30 s window), same appearance
    assert all(c["retrieval_path"] == "HISTORICAL" and c["genuine_temporal_gap_seconds"] > 30.0 for c in out["candidates"])
    assert not any(spans[t][1] >= spans[q][0] for q, t in pairs)   # targets always end before the query starts
    assert ("D", "A") not in pairs                                 # different appearance: below the floor
    # Existing (recent) pairs are not duplicated; top_k and per-query caps bound the work.
    assert historical_candidates(samples, spans, cfg, existing_pairs=[("B", "A")])["stats"]["candidates"] == \
        out["stats"]["candidates"] - 1
    capped = historical_candidates(samples, spans, HistoricalRetrievalConfig(enabled=True, max_targets_per_query=1))
    assert capped["stats"]["capped_queries"] >= 1 and capped["stats"]["comparisons"] <= capped["stats"]["queries"]
    # CAUSAL: nothing after as_of is used as a query or as query evidence.
    causal = historical_candidates(samples, spans, HistoricalRetrievalConfig(enabled=True, mode="CAUSAL",
                                                                             as_of_timestamp=30.0))
    assert causal["candidates"] == [] and causal["stats"]["queries"] <= 2
    assert historical_candidates(samples, spans, HistoricalRetrievalConfig(enabled=True, mode="CAUSAL"))["stats"][
        "disabled_reason"] == "CAUSAL_REQUIRES_AS_OF_TIMESTAMP"


def test_historical_retrieval_refuses_incompatible_feature_spaces_and_is_off_by_default():
    samples = {"A": _samples(1, 0, checkpoint="ck1"), "B": _samples(1, 60, checkpoint="ck2")}
    spans = {"A": (0.0, 5.0), "B": (60.0, 65.0)}
    mixed = historical_candidates(samples, spans, HistoricalRetrievalConfig(enabled=True))
    assert mixed["candidates"] == [] and mixed["stats"]["disabled_reason"] == "FEATURE_SPACE_INCOMPATIBLE"
    same = {"A": _samples(1, 0), "B": _samples(1, 60)}
    wrong = historical_candidates(same, spans, HistoricalRetrievalConfig(enabled=True), expected_checkpoint="other")
    assert wrong["stats"]["feature_space"] == "INCOMPATIBLE"
    off = historical_candidates(same, spans, HistoricalRetrievalConfig())
    assert off["candidates"] == [] and off["stats"]["disabled_reason"] == "DISABLED_BY_CONFIGURATION"


# ---------------------------------------------------------------------------------------------------------------
# Store: provenance, staleness, no authoritative effects, API explainability
# ---------------------------------------------------------------------------------------------------------------
def test_store_multicue_run_is_deterministic_non_authoritative_and_stales_on_embeddings(tmp_path, monkeypatch):
    from tests.test_identity_grouping import _files, _identity_state, _ws

    st, mid, jid = _ws(tmp_path, monkeypatch)
    before = _identity_state(st, mid)
    svc = GroupingProposalService(mid, store=st)
    open_cfg = GroupingConfig(profile="CUSTOM", min_similarity=0.5, min_margin=0.0,
                              abstain_on_reconciliation_ambiguity=False)
    legacy = svc.generate(jid, mode="UNASSISTED", config=open_cfg)
    cfg = open_cfg.with_multicue(historical=True)
    first = svc.generate(jid, mode="UNASSISTED", config=cfg)
    assert first["proposal_run_id"] != legacy["proposal_run_id"]
    assert svc.generate(jid, mode="UNASSISTED", config=cfg)["idempotent_reuse"] is True
    content = svc.load_run(first["proposal_run_id"])["content"]
    assert svc.compute(jid, "UNASSISTED", cfg, first["manifest"]["reconciliation_run_id"])["content"] == content
    assert content["multicue"]["camera_motion"]["available"] is False and content["multicue"]["historical"]["enabled"]
    assert all("features" in r and "retrieval_path" in r for r in content["relationships"])
    assert "multicue" not in svc.load_run(legacy["proposal_run_id"])["content"]
    assert _identity_state(st, mid) == before                    # no events, canonical, memory or gallery change
    snapshot = _files(st.root)
    rel = svc.list_relationships(first["proposal_run_id"])
    svc.list_relationships(first["proposal_run_id"], retrieval_path="HISTORICAL")
    assert rel["extended"] and _files(st.root) == snapshot       # reads are side-effect free
    stage2b = st.get_job_output_dir(mid, jid) / "stage_2b_embeddings.parquet"
    stage2b.write_bytes(stage2b.read_bytes() + b"\0")
    fresh = svc.freshness(first["proposal_run_id"])
    assert fresh["status"] == "STALE" and "stage_2b_sha256" in fresh["changed_dependencies"]
    assert "stage_2b_sha256" not in svc.load_run(legacy["proposal_run_id"])["manifest"]["dependencies"]


def test_api_selects_profiles_and_exposes_read_only_explanations(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from src.server import app
    from tests.test_identity_grouping import _files, _ws

    st, mid, jid = _ws(tmp_path, monkeypatch)
    client = TestClient(app)
    body = {"mode": "UNASSISTED", "profile": "EXPLORATORY", "sync": True, "cue_profile": "MULTICUE_EXPERIMENTAL_V1",
            "historical_retrieval": {"enabled": True, "horizon_seconds": 120}}
    response = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/grouping-proposals", json=body)
    assert response.status_code == 200, response.text
    run_id = response.json()["proposal_run_id"]
    snapshot = _files(st.root)
    rel = client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/{run_id}/relationships").json()
    assert rel["extended"] and rel["relationships"][0]["features"]["cues"]["team"]["available"] is False
    quality = client.get(f"/api/matches/{mid}/jobs/{jid}/identity/tracklet-quality").json()
    assert quality["parameter_status"] == "UNCALIBRATED_HEURISTIC" and quality["tracklets"]
    run = client.get(f"/api/matches/{mid}/identity/grouping-proposals/runs/{run_id}").json()
    assert run["config"]["cue_profile"] == "MULTICUE_EXPERIMENTAL_V1" and run["multicue"]["historical"]["enabled"]
    assert _files(st.root) == snapshot
    legacy = client.post(f"/api/matches/{mid}/jobs/{jid}/identity/grouping-proposals",
                         json={"mode": "UNASSISTED", "profile": "EXPLORATORY", "sync": True}).json()
    assert legacy["proposal_run_id"] != run_id

"""Phase 7B: shadow-mode automatic player identity group proposals.

Machine proposals are a separate layer. They never write to the review audit log, never allocate canonical identity
IDs or display numbers, never enter trusted galleries, and only become authoritative through human Phase 6 events
(``POST /identity/events``). The five levels stay distinct:

    source tracklet -> reconciliation candidate -> GROUP PROPOSAL (this module) -> canonical identity -> roster player

Algorithm ``constrained_chain_assignment`` (parameters are UNCALIBRATED_HEURISTIC; similarity is not a probability):

1. Units. Every Stage 9 tracklet of the job is a node. In ASSISTED mode each authoritative canonical identity is
   collapsed into one fixed unit (its membership is never changed); in UNASSISTED mode every tracklet is its own unit
   and no human information is read.
2. Edges. Reconciliation candidates of one explicitly selected run (query = later tracklet, target = earlier) are
   normalised to chronological (earlier -> later) unit pairs; reversed/duplicate representations collapse to one edge
   (highest similarity, then candidate ID). Explicit filters: ineligible evidence, cross-job, interior insertion into
   an authoritative identity's gap, AMBIGUOUS authoritative identity, human cannot-link, minimum similarity.
3. Assignment. ``BipartiteAssignmentSolver`` (Hungarian with dummy nodes, so nothing is forced to link) selects at
   most one predecessor and one successor per unit, maximising total similarity of the passing edges.
4. Abstention. A selected edge abstains when any competing relationship of either endpoint is within the
   configured margin, or (conservative profile) when the reconciliation run flagged it ambiguous.
5. Global validation. Accepted edges are added in a fixed order (similarity desc, then IDs); each merge validates the
   *whole* resulting component: transitive cannot-links (``ComponentConflictValidator``), genuine co-presence of any
   two members, two different roster bindings, two different authoritative identities. A failing edge is rejected
   with its reason; nothing human is ever discarded to make room.

Every considered relationship is recorded with its decision and reasons; unresolved tracklets are reported with why.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
from pydantic import BaseModel, Field

from src.exp_det_track.identity_reconciliation import BipartiteAssignmentSolver, ComponentConflictValidator
from src.storage import LocalStorageService, StorageError, get_local_store
from src.storage.local_store import (StorageConflictError, StorageNotFoundError, StorageValidationError, _utc_now)
from src.storage.process_lock import interprocess_lock

from .evidence_contracts import EVIDENCE_MANIFEST
from .evidence_provenance import STAGE2B, STAGE9, artifact_hash
from .identity_lock import identity_lock_path
from .media_clock import MEDIA_TIMESTAMPS
from .multicue import CueWeights, HistoricalRetrievalConfig, SpatialScales
from .rolling_memory import json_bytes

GROUPING_ALGORITHM = "constrained_chain_assignment"
GROUPING_ALGORITHM_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0.0"
PROPOSALS_DIR = "identity_proposals"
REVIEW_ISSUES_FILE = "identity_review_issues.json"   # matches/<m>/identity_review_issues.json (operator-maintained)
PARAMETER_STATUS = "UNCALIBRATED_HEURISTIC"
MODES = ("UNASSISTED", "ASSISTED")

# Effective decision state of a reconciliation run built without any review (decision_state_revision of an empty
# decision projection). UNASSISTED proposals require it, so no human decision can leak in through the run.
EMPTY_DECISION_STATE_REVISION = hashlib.sha256(
    json_bytes({"cannot_link": [], "tracklet_links": [], "decision_conflicts": []})).hexdigest()


class GroupingConfig(BaseModel):
    """Explicit, versioned heuristic parameters. Chosen a priori (not tuned on any reviewed decisions)."""
    profile: Literal["CONSERVATIVE", "EXPLORATORY", "CUSTOM"] = "CONSERVATIVE"
    min_similarity: float = Field(0.80, ge=0.0, le=1.0)
    min_margin: float = Field(0.04, ge=0.0, le=1.0)
    abstain_on_reconciliation_ambiguity: bool = True
    min_valid_samples: int = Field(1, ge=1)
    parameter_status: Literal["UNCALIBRATED_HEURISTIC"] = PARAMETER_STATUS
    # Phase 8A (additive; at their defaults these are omitted from the semantic dump, so LEGACY fingerprints and run
    # IDs are unchanged). MULTICUE ranks by the reliability-weighted multi-cue score; historical adds bounded
    # long-gap candidates; min_appearance_similarity keeps appearance mandatory when other cues add evidence.
    cue_profile: Literal["LEGACY_APPEARANCE_ONLY", "MULTICUE_EXPERIMENTAL_V1"] = "LEGACY_APPEARANCE_ONLY"
    cue_weights: Optional[CueWeights] = None
    historical: Optional[HistoricalRetrievalConfig] = None
    spatial_scales: Optional[SpatialScales] = None
    min_appearance_similarity: Optional[float] = Field(None, ge=0.0, le=1.0)

    @classmethod
    def for_profile(cls, profile: str) -> "GroupingConfig":
        if profile == "CONSERVATIVE":
            # min_margin reuses the reconciliation run's own ambiguity margin (0.04).
            return cls(profile="CONSERVATIVE", min_similarity=0.80, min_margin=0.04,
                       abstain_on_reconciliation_ambiguity=True)
        if profile == "EXPLORATORY":
            return cls(profile="EXPLORATORY", min_similarity=0.70, min_margin=0.02,
                       abstain_on_reconciliation_ambiguity=False)
        raise StorageValidationError("profile must be CONSERVATIVE or EXPLORATORY (or pass a CUSTOM configuration).")

    @property
    def extended(self) -> bool:
        """True when any Phase 8A capability is active (multi-cue ranking or historical retrieval)."""
        return self.cue_profile != "LEGACY_APPEARANCE_ONLY" or bool(self.historical and self.historical.enabled)

    def semantic_dump(self) -> Dict[str, Any]:
        data = self.model_dump(mode="json")
        for key, default in (("cue_profile", "LEGACY_APPEARANCE_ONLY"), ("cue_weights", None), ("historical", None),
                             ("spatial_scales", None), ("min_appearance_similarity", None)):
            if data.get(key) == default:
                data.pop(key, None)
        return data

    def with_multicue(self, *, historical: bool = False, cue_profile: str = "MULTICUE_EXPERIMENTAL_V1",
                      weights: Optional[CueWeights] = None,
                      historical_config: Optional[HistoricalRetrievalConfig] = None) -> "GroupingConfig":
        """The experimental variant of a profile (explicit opt-in; never the default)."""
        multicue = cue_profile == "MULTICUE_EXPERIMENTAL_V1"
        return self.model_copy(update={
            "cue_profile": cue_profile, "cue_weights": (weights or CueWeights()) if multicue else None,
            "spatial_scales": SpatialScales() if multicue else None,
            "min_appearance_similarity": (self.min_similarity - 0.05) if multicue else None,
            "historical": (historical_config or HistoricalRetrievalConfig(enabled=True)) if historical else None})

    def fingerprint(self) -> str:
        return hashlib.sha256(json_bytes(self.semantic_dump())).hexdigest()


def node_key(job_id: str, tracklet_id: str) -> str:
    return f"{job_id}/{tracklet_id}"


# ---------------------------------------------------------------------------------------------------------------
# Pure engine
# ---------------------------------------------------------------------------------------------------------------
@dataclass
class NodeData:
    key: str
    job_id: str
    tracklet_id: str
    source_track_id: int
    first_frame: int
    last_frame: int
    first_genuine_frame: Optional[int]
    last_genuine_frame: Optional[int]
    genuine_frames: Optional[np.ndarray]
    first_genuine_seconds: Optional[float] = None
    last_genuine_seconds: Optional[float] = None
    evidence_eligible: bool = False
    outcome: Optional[str] = None


@dataclass
class EdgeData:
    """One candidate relationship as recorded by the reconciliation run (any direction)."""
    a: str
    b: str
    similarity: Optional[float]
    rank: Optional[int] = None
    candidate_id: Optional[str] = None
    ambiguity_flag: bool = False
    genuine_gap_seconds: Optional[float] = None
    full_gap_seconds: Optional[float] = None
    valid_sample_count: Optional[int] = None
    prototype_count: Optional[int] = None
    used_unmasked_fallback: bool = False
    visibility_mask_status: Optional[str] = None
    cannot_link_blocked: bool = False
    pair_decision_state: Optional[str] = None
    eligible: bool = True
    warnings: List[str] = field(default_factory=list)
    # Phase 8A (extended runs only)
    score: Optional[float] = None                 # multi-cue ranking score; None = rank by appearance similarity
    retrieval_path: str = "RECENT"                # RECENT (reconciliation run) | HISTORICAL (bounded long-gap path)
    features: Optional[Dict[str, Any]] = None     # relationship_features_v1 + fusion breakdown
    appearance_detail: Optional[Dict[str, Any]] = None   # extra appearance diagnostics (extended runs only)


@dataclass
class Seed:
    """An authoritative canonical identity (ASSISTED mode only)."""
    canonical_identity_id: str
    members: List[str]
    state: str
    roster_player_id: Optional[str] = None


@dataclass
class _Unit:
    index: int
    key: str
    members: List[str]
    first_genuine: int
    last_genuine: int
    genuine: Optional[np.ndarray]
    seed: Optional[Seed] = None


def _unit_span(nodes: Dict[str, NodeData], members: Sequence[str]) -> Tuple[int, int, Optional[np.ndarray]]:
    firsts = [nodes[m].first_genuine_frame for m in members if nodes[m].first_genuine_frame is not None]
    lasts = [nodes[m].last_genuine_frame for m in members if nodes[m].last_genuine_frame is not None]
    arrays = [nodes[m].genuine_frames for m in members]
    genuine = None if any(a is None for a in arrays) else (np.unique(np.concatenate(arrays)) if arrays else None)
    first = min(firsts) if firsts else min(nodes[m].first_frame for m in members)
    last = max(lasts) if lasts else max(nodes[m].last_frame for m in members)
    return int(first), int(last), genuine


def _edge_id(a: str, b: str) -> str:
    return "pe_" + hashlib.sha256(f"{a}->{b}".encode()).hexdigest()[:16]


def _round(value: Optional[float], digits: int = 6) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def _ranking(rec: Dict[str, Any]) -> Optional[float]:
    """Score used to compare competitors: the multi-cue ranking score in extended runs, else appearance."""
    return rec["ranking_score"] if "ranking_score" in rec else rec["appearance_similarity"]


def propose_groups(nodes: Dict[str, NodeData], edges: Iterable[EdgeData], *, config: GroupingConfig,
                   mode: str = "UNASSISTED", cannot_links: Iterable[Tuple[str, str]] = (),
                   seeds: Sequence[Seed] = (), node_warnings: Optional[Dict[str, List[Dict[str, Any]]]] = None,
                   extended: bool = False, tracklet_quality: Optional[Dict[str, Dict[str, Any]]] = None
                   ) -> Dict[str, Any]:
    """Deterministic constrained grouping. Input order never matters (everything is sorted first)."""
    if mode not in MODES:
        raise StorageValidationError(f"mode must be one of {MODES}.")
    if mode == "UNASSISTED" and (seeds or cannot_links or node_warnings):
        raise StorageValidationError("UNASSISTED mode does not accept human seeds, constraints or warnings.")
    node_warnings = node_warnings or {}
    keys = sorted(nodes)

    # 1. Units --------------------------------------------------------------------------------------------------
    units: List[_Unit] = []
    unit_of: Dict[str, int] = {}
    seeded: Set[str] = set()
    for seed in sorted(seeds, key=lambda s: s.canonical_identity_id):
        members = sorted(m for m in seed.members if m in nodes)
        if not members:
            continue
        first, last, genuine = _unit_span(nodes, members)
        units.append(_Unit(len(units), "C|" + seed.canonical_identity_id, members, first, last, genuine, seed))
        for m in members:
            unit_of[m] = units[-1].index
            seeded.add(m)
    for key in keys:
        if key in seeded:
            continue
        first, last, genuine = _unit_span(nodes, [key])
        units.append(_Unit(len(units), "T|" + key, [key], first, last, genuine))
        unit_of[key] = units[-1].index
    # Stable unit order: chronological then key (indices are re-assigned so solver input is order-independent).
    units.sort(key=lambda u: (u.first_genuine, u.key))
    for i, unit in enumerate(units):
        unit.index = i
        for m in unit.members:
            unit_of[m] = i

    hard_pairs: Set[Tuple[str, str]] = {tuple(sorted(pair)) for pair in cannot_links}
    node_index = {key: i for i, key in enumerate(keys)}
    hard_int = {tuple(sorted((node_index[a], node_index[b]))) for a, b in hard_pairs if a in node_index and b in node_index}

    # 2. Edges: normalise, de-duplicate, filter -------------------------------------------------------------------
    relationships: Dict[str, Dict[str, Any]] = {}
    unit_edges: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def record(earlier: str, later: str, edge: EdgeData, decision: str, reasons: List[str], **extra: Any) -> Dict:
        rid = _edge_id(earlier, later)
        rec = {
            "relationship_id": rid, "earlier": earlier, "later": later,
            "candidate_id": edge.candidate_id, "duplicate_candidate_ids": [],
            "appearance_similarity": _round(edge.similarity, 4), "candidate_rank": edge.rank,
            "genuine_gap_seconds": _round(edge.genuine_gap_seconds),
            "full_extent_gap_seconds": _round(edge.full_gap_seconds),
            "evidence_available": nodes[earlier].evidence_eligible and nodes[later].evidence_eligible,
            "feature_space_compatible": True,
            "visibility_mask_status": edge.visibility_mask_status,
            "used_unmasked_fallback": edge.used_unmasked_fallback,
            "reconciliation_ambiguity_flag": edge.ambiguity_flag,
            "valid_sample_count": edge.valid_sample_count, "prototype_count": edge.prototype_count,
            "human_constraint": "CANNOT_LINK" if edge.cannot_link_blocked or tuple(sorted((earlier, later))) in hard_pairs
            else None,
            "decision": decision, "reasons": reasons, "margin": None, "competitors": [], **extra,
        }
        if extended:   # Phase 8A explainability (absent from LEGACY runs, which stay byte-identical)
            rec["retrieval_path"] = edge.retrieval_path
            rec["ranking_score"] = _round(edge.score if edge.score is not None else edge.similarity, 4)
            rec["features"] = edge.features
        relationships[rid] = rec
        return rec

    ordered_edges = sorted(edges, key=lambda e: (e.a, e.b, -(e.similarity or 0.0), e.candidate_id or ""))
    for edge in ordered_edges:
        if edge.a not in nodes or edge.b not in nodes or edge.a == edge.b:
            continue
        na, nb = nodes[edge.a], nodes[edge.b]
        fa = na.first_genuine_frame if na.first_genuine_frame is not None else na.first_frame
        fb = nb.first_genuine_frame if nb.first_genuine_frame is not None else nb.first_frame
        earlier, later = (edge.a, edge.b) if (fa, edge.a) <= (fb, edge.b) else (edge.b, edge.a)
        existing = relationships.get(_edge_id(earlier, later))
        if existing is not None:   # reversed / duplicate representation of an already recorded relationship
            existing["duplicate_candidate_ids"] = sorted(set(existing["duplicate_candidate_ids"]) | {edge.candidate_id or ""})
            continue
        ue, ul = unit_of[earlier], unit_of[later]
        if ue == ul:
            if units[ue].seed is not None:
                record(earlier, later, edge, "HUMAN_ESTABLISHED", ["Both tracklets belong to authoritative identity "
                                                                   f"{units[ue].seed.canonical_identity_id}."])
            continue
        reasons: List[str] = []
        if not (na.evidence_eligible and nb.evidence_eligible) or not edge.eligible or edge.similarity is None:
            reasons.append("INELIGIBLE_EVIDENCE")
        if na.job_id != nb.job_id:
            reasons.append("CROSS_JOB_UNSUPPORTED")
        u_e, u_l = units[ue], units[ul]
        if not u_e.last_genuine < u_l.first_genuine:
            reasons.append("NOT_CHRONOLOGICALLY_SEPARABLE" if u_e.seed is None and u_l.seed is None
                           else "INTERIOR_INSERTION_INTO_AUTHORITATIVE_IDENTITY_UNSUPPORTED")
        for unit in (u_e, u_l):
            if unit.seed is not None and unit.seed.state == "AMBIGUOUS":
                reasons.append("AUTHORITATIVE_IDENTITY_AMBIGUOUS")
        if edge.cannot_link_blocked or tuple(sorted((earlier, later))) in hard_pairs:
            reasons.append("HUMAN_CANNOT_LINK")
        if edge.valid_sample_count is not None and edge.valid_sample_count < config.min_valid_samples:
            reasons.append("INSUFFICIENT_VALID_SAMPLES")
        if (config.min_appearance_similarity is not None and edge.similarity is not None
                and edge.similarity < config.min_appearance_similarity):
            reasons.append("APPEARANCE_BELOW_FLOOR")   # other cues may never substitute for appearance
        if reasons:
            record(earlier, later, edge, "FILTERED", sorted(set(reasons)))
            continue
        rec = record(earlier, later, edge, "CANDIDATE", [])
        rec["_units"] = (ue, ul)
        rec["_sim"] = float(edge.score if edge.score is not None else edge.similarity)
        key = (ue, ul)
        best = unit_edges.get(key)
        stronger = best is None or rec["_sim"] > best["_sim"] or (
            rec["_sim"] == best["_sim"] and rec["relationship_id"] < best["relationship_id"])
        if stronger:
            if best is not None:   # several member-level edges between the same two units (ASSISTED)
                best["decision"], best["reasons"] = "SUPERSEDED_BY_STRONGER_UNIT_EDGE", [rec["relationship_id"]]
            unit_edges[key] = rec
        else:
            rec["decision"], rec["reasons"] = "SUPERSEDED_BY_STRONGER_UNIT_EDGE", [best["relationship_id"]]

    passing = {k: r for k, r in unit_edges.items() if r["_sim"] >= config.min_similarity}
    for k, r in unit_edges.items():
        if k not in passing:
            r["decision"], r["reasons"] = "BELOW_MIN_SIMILARITY", [f"similarity {r['_sim']:.4f} < {config.min_similarity}"]

    # 3. Assignment (one predecessor / successor per unit; unmatched allowed) -----------------------------------
    solver = BipartiteAssignmentSolver(unmatched_cost=1.0 - config.min_similarity + 1e-9)
    costs = {k: round(1.0 - r["_sim"], 9) for k, r in passing.items()}
    assigned, _, _ = solver.solve_assignment(list(range(len(units))), costs) if costs else ([], [], [])
    selected = {(int(s), int(d)) for s, d, _ in assigned if (int(s), int(d)) in passing}
    for k, r in passing.items():
        if k not in selected:
            r["decision"], r["reasons"] = "NOT_SELECTED_BY_ASSIGNMENT", ["A stronger total assignment uses an endpoint."]

    # 4. Margins and abstention -----------------------------------------------------------------------------------
    competitors_out: Dict[int, List[Dict]] = {}
    competitors_in: Dict[int, List[Dict]] = {}
    for (ue, ul), rec in unit_edges.items():   # every filter-passing unit relationship competes (any similarity)
        competitors_out.setdefault(ue, []).append(rec)
        competitors_in.setdefault(ul, []).append(rec)
    accepted: List[Dict] = []
    for key in sorted(selected):
        rec = passing[key]
        ue, ul = key
        rivals = {r["relationship_id"]: r for r in competitors_out.get(ue, []) + competitors_in.get(ul, [])
                  if r["relationship_id"] != rec["relationship_id"]}
        rival_list = sorted(rivals.values(), key=lambda r: (-(_ranking(r) or 0), r["relationship_id"]))
        rec["competitors"] = [{"relationship_id": r["relationship_id"], "earlier": r["earlier"], "later": r["later"],
                               "appearance_similarity": r["appearance_similarity"], "decision": r["decision"],
                               **({"ranking_score": r["ranking_score"], "retrieval_path": r["retrieval_path"]}
                                  if extended else {})}
                              for r in rival_list]
        best_rival = max((_ranking(r) for r in rival_list), default=None)
        rec["margin"] = None if best_rival is None else _round(rec["_sim"] - best_rival, 4)
        if best_rival is not None and rec["_sim"] - best_rival < config.min_margin:
            rec["decision"], rec["reasons"] = "ABSTAINED_LOW_MARGIN", [
                f"competing relationship within margin {config.min_margin} (margin {rec['margin']})"]
            continue
        if rec["reconciliation_ambiguity_flag"] and config.abstain_on_reconciliation_ambiguity:
            rec["decision"], rec["reasons"] = "ABSTAINED_RECONCILIATION_AMBIGUITY", [
                "The reconciliation run flagged this candidate as ambiguous."]
            continue
        accepted.append(rec)

    # 5. Global component validation --------------------------------------------------------------------------------
    parent = list(range(len(units)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    comp_members: Dict[int, List[str]] = {u.index: list(u.members) for u in units}
    comp_seeds: Dict[int, Set[str]] = {u.index: ({u.seed.canonical_identity_id} if u.seed else set()) for u in units}
    comp_roster: Dict[int, Set[str]] = {u.index: ({u.seed.roster_player_id} if u.seed and u.seed.roster_player_id
                                                  else set()) for u in units}

    def conflicts(ra: int, rb: int) -> List[Dict[str, Any]]:
        found: List[Dict[str, Any]] = []
        ok, pair, _ = ComponentConflictValidator.validate_merge(
            [node_index[m] for m in comp_members[ra]], [node_index[m] for m in comp_members[rb]], hard_int)
        if not ok:
            found.append({"type": "TRANSITIVE_CANNOT_LINK", "tracklets": [keys[pair[0]], keys[pair[1]]]})
        for ma in comp_members[ra]:
            for mb in comp_members[rb]:
                ga, gb = nodes[ma].genuine_frames, nodes[mb].genuine_frames
                if ga is None or gb is None:
                    if max(nodes[ma].first_frame, nodes[mb].first_frame) <= min(nodes[ma].last_frame, nodes[mb].last_frame):
                        found.append({"type": "FULL_EXTENT_OVERLAP_GENUINE_UNVERIFIED", "tracklets": sorted([ma, mb])})
                    continue
                common = np.intersect1d(ga, gb, assume_unique=True)
                if common.size:
                    found.append({"type": "GENUINE_CO_PRESENCE", "tracklets": sorted([ma, mb]),
                                  "co_present_frame_count": int(common.size)})
        if comp_seeds[ra] and comp_seeds[rb] and comp_seeds[ra] != comp_seeds[rb]:
            found.append({"type": "WOULD_MERGE_AUTHORITATIVE_IDENTITIES",
                          "canonical_identity_ids": sorted(comp_seeds[ra] | comp_seeds[rb])})
        if len(comp_roster[ra] | comp_roster[rb]) > 1:
            found.append({"type": "CONFLICTING_ROSTER_BINDINGS", "roster_player_ids": sorted(comp_roster[ra] | comp_roster[rb])})
        return found

    for rec in sorted(accepted, key=lambda r: (-r["_sim"], r["relationship_id"])):
        ue, ul = rec["_units"]
        ra, rb = find(ue), find(ul)
        found = conflicts(ra, rb)
        if found:
            rec["decision"], rec["reasons"] = "REJECTED_COMPONENT_CONFLICT", sorted({c["type"] for c in found})
            rec["component_conflicts"] = found
            continue
        parent[rb] = ra
        comp_members[ra] += comp_members.pop(rb)
        comp_seeds[ra] |= comp_seeds.pop(rb)
        comp_roster[ra] |= comp_roster.pop(rb)
        rec["decision"], rec["reasons"] = "SELECTED", ["mutual one-to-one assignment, margin and component checks passed"]

    # 6. Groups --------------------------------------------------------------------------------------------------
    by_root: Dict[int, List[int]] = {}
    for u in units:
        by_root.setdefault(find(u.index), []).append(u.index)
    selected_recs = [r for r in relationships.values() if r["decision"] == "SELECTED"]
    groups: List[Dict[str, Any]] = []
    grouped: Set[str] = set()
    for root, unit_ids in by_root.items():
        members = sorted((m for i in unit_ids for m in units[i].members),
                         key=lambda m: (nodes[m].first_genuine_frame if nodes[m].first_genuine_frame is not None
                                        else nodes[m].first_frame, m))
        seeds_here = [units[i].seed for i in unit_ids if units[i].seed is not None]
        machine_added = [m for i in unit_ids if units[i].seed is None for m in units[i].members]
        if len(members) < 2 or (seeds_here and not machine_added):
            continue
        member_set = set(members)
        group_edges = sorted((r for r in selected_recs if r["earlier"] in member_set and r["later"] in member_set),
                             key=lambda r: (r["earlier"], r["later"]))
        human_edges = sorted((r for r in relationships.values() if r["decision"] == "HUMAN_ESTABLISHED"
                              and r["earlier"] in member_set), key=lambda r: (r["earlier"], r["later"]))
        flags: Set[str] = set()
        for r in group_edges:
            if r["reconciliation_ambiguity_flag"]:
                flags.add("RECONCILIATION_AMBIGUITY_FLAG")
            if r["margin"] is not None and r["margin"] < 2 * config.min_margin:
                flags.add("SMALL_SIMILARITY_MARGIN")
            if (r["valid_sample_count"] or 0) < 2 or (r["prototype_count"] or 0) < 2:
                flags.add("LIMITED_REPRESENTATIVE_OBSERVATIONS")
        warnings = [w for m in members for w in node_warnings.get(m, [])]
        if warnings:
            flags.add("TRACKLET_REVIEW_ISSUE")
        quality_members = sorted(m.split("/", 1)[1] for m in members
                                 if (tracklet_quality or {}).get(m, {}).get("status") == "REVIEW_REQUIRED")
        if extended and quality_members:
            flags.add("TRACKLET_QUALITY_WARNING")
        if extended and any(r.get("retrieval_path") == "HISTORICAL" for r in group_edges):
            flags.add("HISTORICAL_LONG_GAP_LINK")
        reliability = sorted({"UNMASKED_APPEARANCE_SIMILARITY" if any(r["used_unmasked_fallback"] for r in group_edges)
                              else "MASKED_APPEARANCE_SIMILARITY",
                              "VISIBILITY_UNAVAILABLE" if any(r["visibility_mask_status"] == "ALL_ZERO_UNAVAILABLE"
                                                              for r in group_edges) else "VISIBILITY_AVAILABLE",
                              "NO_CONTEXTUAL_CUES"} | flags)
        member_rows = []
        for m in members:
            n = nodes[m]
            seed = units[unit_of[m]].seed
            member_rows.append({
                "job_id": n.job_id, "tracklet_id": n.tracklet_id, "source_track_id": n.source_track_id,
                "role": "AUTHORITATIVE_MEMBER" if seed else "MACHINE_PROPOSED",
                "canonical_identity_id": seed.canonical_identity_id if seed else None,
                "first_genuine_frame": n.first_genuine_frame, "last_genuine_frame": n.last_genuine_frame,
                "first_genuine_seconds": _round(n.first_genuine_seconds, 3),
                "last_genuine_seconds": _round(n.last_genuine_seconds, 3),
                "review_issues": node_warnings.get(m, []),
            })
        gaps = []
        for prev, nxt in zip(member_rows, member_rows[1:]):
            gap = None
            if prev["last_genuine_seconds"] is not None and nxt["first_genuine_seconds"] is not None:
                gap = round(nxt["first_genuine_seconds"] - prev["last_genuine_seconds"], 3)
            gaps.append({"from": prev["tracklet_id"], "to": nxt["tracklet_id"], "genuine_gap_seconds": gap})
        group_id = "pg_" + hashlib.sha256(json_bytes([mode, members])).hexdigest()[:16]
        groups.append({
            "proposal_group_id": group_id,
            "kind": "EXTENDS_AUTHORITATIVE_IDENTITY" if seeds_here else "MACHINE_GROUP",
            "status": "REVIEW_REQUIRED" if flags else "PROPOSED",
            "review_flags": sorted(flags), "reliability_dependencies": reliability,
            "authoritative_identity_ids": sorted(s.canonical_identity_id for s in seeds_here),
            "member_count": len(members), "machine_proposed_member_count": len(machine_added),
            "members": member_rows, "genuine_gaps": gaps,
            "supporting_relationships": [_public(r) for r in group_edges],
            "human_established_relationships": [_public(r) for r in human_edges],
            "competing_relationships": sorted({c["relationship_id"]: c for r in group_edges for c in r["competitors"]}
                                              .values(), key=lambda c: c["relationship_id"]),
            "review_issues": warnings,
            **({"retrieval_paths": sorted({r.get("retrieval_path", "RECENT") for r in group_edges}),
                "historical_links": sum(1 for r in group_edges if r.get("retrieval_path") == "HISTORICAL"),
                "tracklet_quality_review_required": quality_members} if extended else {}),
        })
        grouped |= member_set
    groups.sort(key=lambda g: (g["members"][0]["first_genuine_frame"] or 0, g["proposal_group_id"]))
    for i, g in enumerate(groups, 1):
        g["proposal_label"] = f"G{i:03d}"

    # 7. Unresolved tracklets with reasons ----------------------------------------------------------------------
    touching: Dict[str, List[Dict]] = {}
    for r in relationships.values():
        touching.setdefault(r["earlier"], []).append(r)
        touching.setdefault(r["later"], []).append(r)
    unresolved = []
    for key in keys:
        if key in grouped or key in seeded:
            continue
        n = nodes[key]
        decisions = sorted({r["decision"] for r in touching.get(key, [])})
        if not n.evidence_eligible:
            reason = "INELIGIBLE_EVIDENCE"
        elif not decisions:
            reason = "NO_CANDIDATE_RELATIONSHIP"
        elif any(d.startswith("ABSTAINED") for d in decisions):
            reason = "ABSTAINED_AMBIGUOUS"
        elif "REJECTED_COMPONENT_CONFLICT" in decisions:
            reason = "CONFLICT_REJECTED"
        else:
            reason = "NO_ACCEPTED_RELATIONSHIP"
        unresolved.append({"job_id": n.job_id, "tracklet_id": n.tracklet_id, "reason": reason,
                           "evidence_eligible": n.evidence_eligible, "relationship_decisions": decisions})

    rel_rows = [_public(r) for r in sorted(relationships.values(), key=lambda r: r["relationship_id"])]
    counts: Dict[str, int] = {}
    for r in rel_rows:
        counts[r["decision"]] = counts.get(r["decision"], 0) + 1
    sizes: Dict[str, int] = {}
    for g in groups:
        sizes[str(g["member_count"])] = sizes.get(str(g["member_count"]), 0) + 1
    selected_gaps = sorted(r["genuine_gap_seconds"] for r in rel_rows
                           if r["decision"] == "SELECTED" and r["genuine_gap_seconds"] is not None)
    summary = {
        "source_tracklets": len(keys),
        "evidence_eligible_nodes": sum(1 for n in nodes.values() if n.evidence_eligible),
        "authoritative_identities_seeded": len({s.canonical_identity_id for s in seeds}),
        "candidate_relationships": len(rel_rows),
        "relationship_decisions": dict(sorted(counts.items())),
        "selected_relationships": counts.get("SELECTED", 0),
        "abstained_relationships": sum(v for k, v in counts.items() if k.startswith("ABSTAINED")),
        "rejected_conflict_relationships": counts.get("REJECTED_COMPONENT_CONFLICT", 0),
        "proposal_groups": len(groups),
        "groups_by_status": {s: sum(1 for g in groups if g["status"] == s) for s in ("PROPOSED", "REVIEW_REQUIRED")},
        "groups_by_kind": {k: sum(1 for g in groups if g["kind"] == k)
                           for k in ("MACHINE_GROUP", "EXTENDS_AUTHORITATIVE_IDENTITY")},
        "group_size_distribution": dict(sorted(sizes.items(), key=lambda kv: int(kv[0]))),
        "largest_group_size": max((g["member_count"] for g in groups), default=0),
        "associated_tracklets": len(grouped),
        "machine_associated_tracklets": sum(g["machine_proposed_member_count"] for g in groups),
        "unresolved_tracklets": len(unresolved),
        "unresolved_by_reason": _count(u["reason"] for u in unresolved),
        "selected_genuine_gap_seconds": _distribution(selected_gaps),
        "invalid_co_present_group_memberships": _invalid_copresence(groups, nodes),
        "active_cannot_link_violations": _cannot_link_violations(groups, hard_pairs),
        **(_extended_summary(rel_rows, groups) if extended else {}),
    }
    return {"groups": groups, "relationships": rel_rows, "unresolved": unresolved, "summary": summary}


def _extended_summary(rel_rows: List[Dict[str, Any]], groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    paths: Dict[str, Dict[str, int]] = {}
    availability: Dict[str, int] = {}
    for r in rel_rows:
        row = paths.setdefault(r.get("retrieval_path", "RECENT"), {"relationships": 0, "selected": 0})
        row["relationships"] += 1
        row["selected"] += int(r["decision"] == "SELECTED")
        for name, cue in ((r.get("features") or {}).get("cues") or {}).items():
            availability[name] = availability.get(name, 0) + int(cue["available"])
    return {"relationships_by_retrieval_path": dict(sorted(paths.items())),
            "cue_available_relationships": dict(sorted(availability.items())),
            "groups_with_historical_links": sum(1 for g in groups if g.get("historical_links")),
            "groups_with_tracklet_quality_warnings": sum(1 for g in groups if g.get("tracklet_quality_review_required"))}


def _public(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def _count(values: Iterable[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def _distribution(values: Sequence[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=float)
    buckets = {"0-2": 0, "2-5": 0, "5-10": 0, "10-15": 0, "15-20": 0, "20-30": 0, ">30": 0}
    for v in values:
        b = "0-2" if v < 2 else "2-5" if v < 5 else "5-10" if v < 10 else "10-15" if v < 15 else \
            "15-20" if v < 20 else "20-30" if v < 30 else ">30"
        buckets[b] += 1
    return {"count": len(values), "min": round(float(arr.min()), 3), "median": round(float(np.median(arr)), 3),
            "max": round(float(arr.max()), 3), "buckets_seconds": buckets}


def _invalid_copresence(groups: List[Dict], nodes: Dict[str, NodeData]) -> int:
    bad = 0
    for g in groups:
        keys = [node_key(m["job_id"], m["tracklet_id"]) for m in g["members"]]
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                ga, gb = nodes[a].genuine_frames, nodes[b].genuine_frames
                if ga is not None and gb is not None and np.intersect1d(ga, gb).size:
                    bad += 1
    return bad


def _cannot_link_violations(groups: List[Dict], hard_pairs: Set[Tuple[str, str]]) -> int:
    bad = 0
    for g in groups:
        keys = sorted(node_key(m["job_id"], m["tracklet_id"]) for m in g["members"])
        bad += sum(1 for i, a in enumerate(keys) for b in keys[i + 1:] if (a, b) in hard_pairs)
    return bad


# ---------------------------------------------------------------------------------------------------------------
# Inputs from the store (read-only)
# ---------------------------------------------------------------------------------------------------------------
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_inputs(store: LocalStorageService, match_id: str, job_id: str, mode: str, run_id: str
                 ) -> Tuple[Dict[str, NodeData], List[EdgeData], Dict[str, Any], Dict[str, Any]]:
    """Nodes, edges and the raw reconciliation manifest for one job. Read-only."""
    from .canonical_store import load_job_observations
    from .reconciliation import ShadowReconciliationService

    bundle = ShadowReconciliationService(match_id, store=store)._load_run_bundle(run_id)   # checksum-verified
    manifest = bundle["manifest"]
    if manifest.get("job_id") != job_id:
        raise StorageValidationError(f"Reconciliation run {run_id} belongs to job {manifest.get('job_id')}, not {job_id}.")
    if mode == "UNASSISTED":
        dirty = [c["candidate_id"] for c in bundle["candidates"]
                 if c.get("pair_decision_state") not in (None, "UNREVIEWED") or c.get("cannot_link_blocked")
                 or c.get("pair_decision_event_ids")]
        if manifest.get("decision_state_revision") != EMPTY_DECISION_STATE_REVISION or dirty:
            raise StorageValidationError(
                "UNASSISTED_REQUIRES_REVIEW_FREE_RUN: the selected reconciliation run was built with human decisions "
                "(decision state is not empty). Select a review-free run or use ASSISTED mode.")
    obs = load_job_observations(store, match_id, job_id)
    if obs.stage_9_sha256 is None:
        raise StorageValidationError("Stage 9 tracking output is unavailable for this job.")
    outcomes = manifest.get("tracklet_outcomes") or {}
    clock = obs.clock
    nodes: Dict[str, NodeData] = {}
    for tid, o in sorted(obs.tracklets.items()):
        genuine = o.genuine_frames
        fg = int(genuine[0]) if genuine is not None and genuine.size else None
        lg = int(genuine[-1]) if genuine is not None and genuine.size else None
        outcome = outcomes.get(tid)
        nodes[node_key(job_id, tid)] = NodeData(
            key=node_key(job_id, tid), job_id=job_id, tracklet_id=tid, source_track_id=o.source_track_id,
            first_frame=o.first_frame, last_frame=o.last_frame, first_genuine_frame=fg, last_genuine_frame=lg,
            genuine_frames=genuine,
            first_genuine_seconds=clock.seconds(fg) if clock is not None and fg is not None else None,
            last_genuine_seconds=clock.seconds(lg) if clock is not None and lg is not None else None,
            evidence_eligible=outcome is not None and outcome != "INELIGIBLE_EVIDENCE", outcome=outcome)
    edges: List[EdgeData] = []
    for c in bundle["candidates"]:
        if c.get("candidate_type") != "TRACKLET_REAPPEARANCE_CANDIDATE" or not c.get("target_tracklet_id"):
            continue
        edges.append(EdgeData(
            a=node_key(c.get("source_job_id") or job_id, c["source_tracklet_id"]),
            b=node_key(job_id, c["target_tracklet_id"]), similarity=c.get("appearance_similarity"),
            rank=c.get("candidate_rank"), candidate_id=c.get("candidate_id"), ambiguity_flag=bool(c.get("ambiguity_flag")),
            genuine_gap_seconds=c.get("genuine_temporal_gap_seconds"), full_gap_seconds=c.get("temporal_gap_seconds"),
            valid_sample_count=c.get("valid_sample_count"), prototype_count=c.get("prototype_count"),
            used_unmasked_fallback=bool(c.get("used_unmasked_fallback")),
            visibility_mask_status=c.get("visibility_mask_status"), cannot_link_blocked=bool(c.get("cannot_link_blocked")),
            pair_decision_state=c.get("pair_decision_state"), eligible=bool(c.get("eligible", True)),
            warnings=list(c.get("warnings") or []),
            appearance_detail={k: c.get(k) for k in ("best_exemplar_similarity", "median_pair_similarity",
                                                     "medoid_similarity", "comparison_method")}))
    provenance = {
        "observation_status": obs.status, "has_synthetic_flag": obs.has_synthetic_flag,
        "media_clock": obs.clock_provenance,
    }
    return nodes, edges, manifest, provenance


def _review_issues(store: LocalStorageService, match_id: str) -> Tuple[Dict[str, List[Dict[str, Any]]], Optional[str]]:
    path = store.safe_resolve(Path("matches") / match_id / REVIEW_ISSUES_FILE)
    if not path.is_file():
        return {}, None
    raw = path.read_bytes()
    out: Dict[str, List[Dict[str, Any]]] = {}
    for issue in (json.loads(raw).get("issues") or []):
        if issue.get("status", "OPEN") in ("OPEN", "UNDER_REVIEW"):
            out.setdefault(node_key(issue["job_id"], issue["tracklet_id"]), []).append(
                {k: issue.get(k) for k in ("issue_id", "kind", "status", "note", "confirmed")})
    return out, _sha(raw)


def _assisted_inputs(store: LocalStorageService, match_id: str, job_id: str):
    from .canonical_store import CanonicalIdentityStore

    cstore = CanonicalIdentityStore(match_id, store=store)
    deps = cstore.dependencies()
    projection = cstore.current()   # read-only (persisted when READY, otherwise ephemeral)
    content = projection["content"]
    seeds = []
    for ident in content.get("identities", []):
        members = [node_key(m["job_id"], m["tracklet_id"]) for m in ident.get("members", []) if m["job_id"] == job_id]
        if members:
            seeds.append(Seed(ident["canonical_identity_id"], members, ident.get("state", ""), ident.get("roster_player_id")))
    cannot = []
    for cl in content.get("active_cannot_links", []):
        a, b = cl["tracklets"]
        cannot.append((node_key(a["job_id"], a["tracklet_id"]), node_key(b["job_id"], b["tracklet_id"])))
    return seeds, cannot, {"canonical_revision": CanonicalIdentityStore.revision_of(deps),
                           "event_log_sha256": deps["event_log_sha256"], "roster_sha256": deps["roster_sha256"]}


def _current_run(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    from .read_snapshot import memoized

    return dict(memoized(("current_run", str(store.root), match_id, job_id),
                         lambda: _current_run_uncached(store, match_id, job_id)))


def _current_run_uncached(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    from .reconciliation import ShadowReconciliationService

    status = ShadowReconciliationService(match_id, store=store).get_reconciliation_status(job_id)
    return {"reconciliation_run_id": status.get("reconciliation_run_id"), "run_health": status.get("run_health")}


# ---------------------------------------------------------------------------------------------------------------
# Phase 8A: multi-cue features, tracklet quality and historical retrieval (extended runs only; read-only)
# ---------------------------------------------------------------------------------------------------------------
def _track_observations(store: LocalStorageService, match_id: str, job_id: str):
    import pandas as pd

    from .canonical_store import load_job_observations
    from .multicue import TrackObservations

    obs = load_job_observations(store, match_id, job_id)
    out = store.get_job_output_dir(match_id, job_id)
    df = pd.read_parquet(out / STAGE9, columns=["frame_id", "track_id", "x1", "y1", "x2", "y2", "is_synthetic"])
    df = df[~df["is_synthetic"].astype(bool)].sort_values(["track_id", "frame_id"])
    tracks = {}
    for tid, grp in df.groupby("track_id", sort=True):
        frames = grp["frame_id"].to_numpy(dtype=np.int64)
        seconds = np.asarray([obs.clock.seconds(int(f)) for f in frames], dtype=float) if obs.clock is not None \
            else frames.astype(float) / 30.0
        tracks[f"trk_{int(tid):04d}"] = TrackObservations(frames, seconds, grp[["x1", "y1", "x2", "y2"]].to_numpy(float))
    meta = store.get_video_metadata(match_id)
    frame_size = (int(getattr(meta, "width", 0) or 0), int(getattr(meta, "height", 0) or 0)) if meta else (0, 0)
    clock_verified = (obs.clock_provenance or {}).get("status") == "DECODER_PTS_VERIFIED"
    return obs, tracks, frame_size, clock_verified


def _evidence_samples(store: LocalStorageService, match_id: str, job_id: str) -> Tuple[Dict[str, list], Optional[str]]:
    from .evidence_access import load_evidence, output_directory
    from .memory_sources import load_tracklet_evidence

    evidence, stale = load_evidence(store, match_id, job_id, "samples")
    if evidence is None:
        return {}, "EVIDENCE_NOT_INITIALIZED"
    if stale:
        return {}, "EVIDENCE_STALE"
    loaded, _ = load_tracklet_evidence(output_directory(store, match_id, job_id), evidence,
                                       {t.tracklet_id for t in evidence.tracklets}, {})
    samples: Dict[str, list] = {}
    for item, feat in loaded:
        if feat is not None:
            samples.setdefault(item["tracklet_id"], []).append((item, feat))
    for rows in samples.values():
        rows.sort(key=lambda r: (r[0].get("timestamp_seconds", 0.0), r[0].get("sample_id", "")))
    return samples, None


def compute_tracklet_quality(store: LocalStorageService, match_id: str, job_id: str,
                             human_issues: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Read-only, non-destructive tracklet quality diagnostics for every Stage 9 tracklet of a job."""
    from .multicue import tracklet_quality

    obs, tracks, _, _ = _track_observations(store, match_id, job_id)
    samples, evidence_problem = _evidence_samples(store, match_id, job_id)
    eligible = set(samples)
    out = {}
    for tid in sorted(obs.tracklets):
        if tid not in tracks:
            continue
        out[tid] = tracklet_quality(tracks[tid], [f for _, f in samples.get(tid, [])], tid in eligible,
                                    human_issues=(human_issues or {}).get(node_key(job_id, tid), []))
    return {"tracklets": out, "evidence_problem": evidence_problem}


def _extended_inputs(store: LocalStorageService, match_id: str, job_id: str, nodes: Dict[str, NodeData],
                     edges: List[EdgeData], rec_manifest: Dict[str, Any], config: GroupingConfig,
                     human_issues: Dict[str, List[Dict[str, Any]]]):
    from .multicue import (CAMERA_UNAVAILABLE_REASON, HISTORICAL_RETRIEVAL_VERSION, MULTICUE_ALGORITHM_VERSION,
                           RELATIONSHIP_FEATURES_SCHEMA, SpatialScales, end_summary, fuse, historical_candidates,
                           relationship_features, tracklet_quality)

    started = time.perf_counter()
    obs, tracks, frame_size, clock_verified = _track_observations(store, match_id, job_id)
    samples, evidence_problem = _evidence_samples(store, match_id, job_id)
    if evidence_problem:
        # Extended cues and historical retrieval read verified evidence samples. Publishing without them would yield a
        # silently degraded run whose run ID (dependencies) is identical to the healthy one and would be reused later.
        raise StorageConflictError(f"{evidence_problem}: verified evidence samples are unavailable (e.g. the source "
                                   "video is missing or evidence is stale); extended grouping was not published.")
    scales = config.spatial_scales or SpatialScales()
    quality = {key: tracklet_quality(tracks[n.tracklet_id], [f for _, f in samples.get(n.tracklet_id, [])],
                                     n.evidence_eligible, human_issues=human_issues.get(key, []))
               for key, n in nodes.items() if n.tracklet_id in tracks}
    hist_stats = {"enabled": False, "disabled_reason": "DISABLED_BY_CONFIGURATION"}
    edges = list(edges)
    if config.historical and config.historical.enabled:
        spans = {n.tracklet_id: (n.first_genuine_seconds, n.last_genuine_seconds) for n in nodes.values()
                 if n.evidence_eligible and n.first_genuine_seconds is not None and n.tracklet_id in samples}
        existing = {(e.a.split("/", 1)[1], e.b.split("/", 1)[1]) for e in edges}
        hist = historical_candidates(samples, spans, config.historical, existing_pairs=existing,
                                     expected_checkpoint=rec_manifest.get("swin6_checkpoint_sha256"))
        hist_stats = hist["stats"]
        for c in hist["candidates"]:
            edges.append(EdgeData(
                a=node_key(job_id, c["source_tracklet_id"]), b=node_key(job_id, c["target_tracklet_id"]),
                similarity=c["appearance_similarity"], rank=c["candidate_rank"], candidate_id=c["candidate_id"],
                ambiguity_flag=bool(c["ambiguity_flag"]), genuine_gap_seconds=c["genuine_temporal_gap_seconds"],
                valid_sample_count=c["valid_sample_count"], prototype_count=c["prototype_count"],
                used_unmasked_fallback=bool(c["used_unmasked_fallback"]),
                visibility_mask_status=c["visibility_mask_status"], retrieval_path="HISTORICAL",
                appearance_detail={k: c.get(k) for k in ("best_exemplar_similarity", "median_pair_similarity",
                                                         "medoid_similarity", "comparison_method")}))
    ends: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def end(tid: str, which: str) -> Dict[str, Any]:
        if (tid, which) not in ends:
            ends[(tid, which)] = end_summary(tracks[tid], which, frame_size, scales) if tid in tracks else \
                {"available": False, "missing_reason": "NO_GENUINE_OBSERVATIONS"}
        return ends[(tid, which)]

    def describe(n: NodeData) -> Dict[str, Any]:
        clock = obs.clock
        return {"tracklet_id": n.tracklet_id, "first_genuine_seconds": n.first_genuine_seconds,
                "last_genuine_seconds": n.last_genuine_seconds,
                "first_frame_seconds": clock.seconds(n.first_frame) if clock is not None else None,
                "last_frame_seconds": clock.seconds(n.last_frame) if clock is not None else None}

    quality_by_tid = {k.split("/", 1)[1]: v for k, v in quality.items()}
    multicue = config.cue_profile == "MULTICUE_EXPERIMENTAL_V1"
    for e in edges:
        if e.a not in nodes or e.b not in nodes or e.similarity is None:
            continue
        na, nb = nodes[e.a], nodes[e.b]
        if na.first_genuine_seconds is None or nb.first_genuine_seconds is None:
            continue
        early, late = (na, nb) if (na.first_genuine_frame, na.key) <= (nb.first_genuine_frame, nb.key) else (nb, na)
        appearance = {"appearance_similarity": e.similarity, "valid_sample_count": e.valid_sample_count,
                      "prototype_count": e.prototype_count, "used_unmasked_fallback": e.used_unmasked_fallback,
                      "visibility_mask_status": e.visibility_mask_status, "ambiguity_flag": e.ambiguity_flag,
                      **(e.appearance_detail or {})}
        feats = relationship_features(appearance=appearance, earlier=describe(early), later=describe(late),
                                      tail=end(early.tracklet_id, "tail"), head=end(late.tracklet_id, "head"),
                                      clock_verified=clock_verified, retrieval_path=e.retrieval_path, scales=scales,
                                      quality=quality_by_tid)
        if multicue:
            fusion = fuse(feats, config.cue_weights)
            feats["fusion"] = fusion
            e.score = fusion["ranking_score"]
        else:
            feats["fusion"] = None
        e.features = feats
    statuses: Dict[str, int] = {}
    for q in quality.values():
        statuses[q["status"]] = statuses.get(q["status"], 0) + 1
    block = {"schema": RELATIONSHIP_FEATURES_SCHEMA, "algorithm_version": MULTICUE_ALGORITHM_VERSION,
             "historical_version": HISTORICAL_RETRIEVAL_VERSION, "cue_profile": config.cue_profile,
             "parameter_status": "UNCALIBRATED_HEURISTIC", "calibration_status": "NOT_CALIBRATED",
             "clock_verified": clock_verified, "frame_size": list(frame_size),
             "camera_motion": {"available": False, "reason": CAMERA_UNAVAILABLE_REASON},
             "team": {"available": False, "reason": "NO_TRUSTED_TRACKLET_TEAM_LABELS"},
             "jersey": {"available": False, "reason": "NO_JERSEY_NUMBER_RECOGNITION"},
             "evidence_problem": evidence_problem,
             "evidence_tracklets_with_features": len(samples), "historical": hist_stats,
             "tracklet_quality_status_counts": dict(sorted(statuses.items())),
             "tracklet_quality_review_required": sorted(k.split("/", 1)[1] for k, q in quality.items()
                                                        if q["status"] == "REVIEW_REQUIRED"),
             "feature_seconds": round(time.perf_counter() - started, 3)}
    return edges, quality, block


# ---------------------------------------------------------------------------------------------------------------
# Persistent proposal store
# ---------------------------------------------------------------------------------------------------------------
class GroupingProposalService:
    """Persisted, checksummed, immutable proposal runs under ``matches/<m>/identity_proposals/``. Reads never write."""

    def __init__(self, match_id: str, *, store: Optional[LocalStorageService] = None):
        self.store = store or get_local_store()
        self.store.get_match(match_id)
        self.match_id = self.store.validate_identifier(match_id, "match_id")
        self.root = self.store.safe_resolve(Path("matches") / self.match_id / PROPOSALS_DIR)

    # -- dependencies --------------------------------------------------------------------------------------------
    def dependencies(self, job_id: str, mode: str, config: GroupingConfig, run_id: str) -> Dict[str, Any]:
        """Semantic inputs of a proposal run (no timings). Cheap: checksums are cached by file stat."""
        from .canonical_store import _job_source_video

        out = self.store.get_job_output_dir(self.match_id, job_id)
        run_dir = self.store.safe_resolve(Path("matches") / self.match_id / "identity_reconciliation" / "runs" / run_id)
        deps: Dict[str, Any] = {
            "schema_version": SCHEMA_VERSION, "algorithm": GROUPING_ALGORITHM,
            "algorithm_version": GROUPING_ALGORITHM_VERSION, "match_id": self.match_id, "job_id": job_id,
            "mode": mode, "config": config.semantic_dump(), "config_fingerprint": config.fingerprint(),
            "reconciliation_run_id": run_id,
            "reconciliation_manifest_sha256": artifact_hash(run_dir / "manifest.json"),
            "stage_9_sha256": artifact_hash(out / STAGE9),
            "evidence_manifest_sha256": artifact_hash(out / EVIDENCE_MANIFEST),
            "media_timestamps_sha256": artifact_hash(out / MEDIA_TIMESTAMPS),
            "source_video_sha256": _job_source_video(self.store, self.match_id, job_id),
        }
        if config.extended:   # Phase 8A: features read Stage 2b embeddings and versioned multi-cue semantics
            from .multicue import HISTORICAL_RETRIEVAL_VERSION, MULTICUE_ALGORITHM_VERSION, RELATIONSHIP_FEATURES_SCHEMA

            deps["stage_2b_sha256"] = artifact_hash(out / STAGE2B)
            deps["multicue"] = {"schema": RELATIONSHIP_FEATURES_SCHEMA, "algorithm_version": MULTICUE_ALGORITHM_VERSION,
                                "historical_version": HISTORICAL_RETRIEVAL_VERSION}
        if mode == "ASSISTED":
            _, _, canonical = _assisted_inputs(self.store, self.match_id, job_id)
            deps.update(canonical)
            deps["review_issues_sha256"] = _review_issues(self.store, self.match_id)[1]
            deps["current_reconciliation"] = _current_run(self.store, self.match_id, job_id)
        return deps

    @staticmethod
    def run_id_of(deps: Dict[str, Any]) -> str:
        return "gpr_" + _sha(json_bytes(deps))[:20]

    def _run_dir(self, run_id: str) -> Path:
        clean = self.store.validate_identifier(run_id, "proposal_run_id")
        if not clean.startswith("gpr_"):
            raise StorageValidationError("Proposal run IDs start with 'gpr_'.")
        return self.root / "runs" / clean

    def resolve_run(self, job_id: str, mode: str, requested: Optional[str]) -> str:
        if requested:
            return requested
        current = _current_run(self.store, self.match_id, job_id)
        if not current["reconciliation_run_id"]:
            raise StorageConflictError("RECONCILIATION_NOT_INITIALIZED: run reconciliation for this job first.")
        if mode == "ASSISTED" and current["run_health"] != "HEALTHY":
            raise StorageConflictError(f"RECONCILIATION_NOT_CURRENT: run health is {current['run_health']}; refresh "
                                       "reconciliation before generating assisted proposals.")
        return current["reconciliation_run_id"]

    # -- compute + publish --------------------------------------------------------------------------------------
    def compute(self, job_id: str, mode: str, config: GroupingConfig, run_id: str) -> Dict[str, Any]:
        """Pure computation for the current inputs (no writes). Raises if inputs change meanwhile."""
        if mode not in MODES:
            raise StorageValidationError(f"mode must be one of {MODES}.")
        if mode == "ASSISTED":
            current = _current_run(self.store, self.match_id, job_id)
            if current["reconciliation_run_id"] != run_id or current["run_health"] != "HEALTHY":
                raise StorageConflictError("RECONCILIATION_NOT_CURRENT: assisted proposals need the job's current "
                                           f"HEALTHY run (current {current}).")
        before = self.dependencies(job_id, mode, config, run_id)
        started = time.perf_counter()
        nodes, edges, rec_manifest, provenance = _load_inputs(self.store, self.match_id, job_id, mode, run_id)
        seeds, cannot, warnings = [], [], {}
        if mode == "ASSISTED":
            seeds, cannot, _ = _assisted_inputs(self.store, self.match_id, job_id)
            warnings, _ = _review_issues(self.store, self.match_id)
        quality, multicue_block = None, None
        if config.extended:
            edges, quality, multicue_block = _extended_inputs(self.store, self.match_id, job_id, nodes, edges,
                                                              rec_manifest, config, warnings)
            multicue_block.pop("feature_seconds", None)   # timings never enter semantic content
        result = propose_groups(nodes, edges, config=config, mode=mode, cannot_links=cannot, seeds=seeds,
                                node_warnings=warnings, extended=config.extended, tracklet_quality=quality)
        compute_seconds = time.perf_counter() - started
        after = self.dependencies(job_id, mode, config, run_id)
        if after != before:
            changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
            raise StorageConflictError("Proposal inputs changed while grouping proposals were computed "
                                       f"({', '.join(changed)}); nothing was published.")
        run_id_out = self.run_id_of(before)
        content = {
            "schema_version": SCHEMA_VERSION, "proposal_run_id": run_id_out, "match_id": self.match_id,
            "job_id": job_id, "mode": mode, "algorithm": GROUPING_ALGORITHM,
            "algorithm_version": GROUPING_ALGORITHM_VERSION, "config": config.semantic_dump(),
            "parameter_status": PARAMETER_STATUS, "calibration_status": "NOT_CALIBRATED", "shadow_mode": True,
            "authoritative": False, "auto_confirm_enabled": False,
            "dependencies": before,
            "reconciliation": {k: rec_manifest.get(k) for k in (
                "reconciliation_run_id", "reconciliation_algorithm_version", "reconciliation_mode", "memory_revision",
                "decision_state_revision", "evidence_manifest_sha256", "max_short_window_seconds", "ambiguity_margin",
                "swin6_checkpoint_sha256")},
            "source_provenance": provenance,
            **({"multicue": multicue_block,
                "tracklet_quality": {k.split("/", 1)[1]: v for k, v in sorted(quality.items())}} if config.extended else {}),
            # ASSISTED: the authoritative identities that were respected (never modified) and open review issues
            # on their members, so a known warning stays visible even when no machine member is proposed.
            "authoritative_context": [
                {"canonical_identity_id": s.canonical_identity_id, "state": s.state,
                 "roster_player_id": s.roster_player_id, "members": [m.split("/", 1)[1] for m in s.members],
                 "review_issues": {m.split("/", 1)[1]: warnings[m] for m in s.members if m in warnings}}
                for s in sorted(seeds, key=lambda s: s.canonical_identity_id)] if mode == "ASSISTED" else None,
            "review_issues_considered": ({k.split("/", 1)[1]: v for k, v in sorted(warnings.items())}
                                         if mode == "ASSISTED" else None),
            **result,
        }
        return {"content": content, "compute_seconds": compute_seconds, "dependencies": before}

    def generate(self, job_id: str, *, mode: str = "UNASSISTED", config: Optional[GroupingConfig] = None,
                 reconciliation_run_id: Optional[str] = None,
                 progress: Optional[Callable[[str, int, int, Optional[Dict[str, Any]]], None]] = None) -> Dict[str, Any]:
        config = config or GroupingConfig.for_profile("CONSERVATIVE")
        run_id = self.resolve_run(job_id, mode, reconciliation_run_id)
        if progress:
            progress("inputs", 0, 1, {"reconciliation_run_id": run_id, "mode": mode})
        deps = self.dependencies(job_id, mode, config, run_id)
        proposal_run_id = self.run_id_of(deps)
        existing = self._try_load(proposal_run_id)
        if existing is not None:
            return {"proposal_run_id": proposal_run_id, "idempotent_reuse": True, "manifest": existing["manifest"]}
        computed = self.compute(job_id, mode, config, run_id)
        if progress:
            progress("grouping", 1, 1, computed["content"]["summary"])
        content = computed["content"]
        if content["proposal_run_id"] != proposal_run_id:
            raise StorageConflictError("Proposal inputs changed before publication; nothing was published.")
        return self._publish(content, computed["compute_seconds"])

    def _publish(self, content: Dict[str, Any], compute_seconds: float) -> Dict[str, Any]:
        run_id = content["proposal_run_id"]
        body = json_bytes(content)
        content_sha = _sha(body)
        lock = identity_lock_path(self.store, self.match_id, "identity_proposals")
        with interprocess_lock(lock, timeout=30.0, label=f"identity proposals ({self.match_id})"):
            existing = self._try_load(run_id)
            if existing is not None:
                return {"proposal_run_id": run_id, "idempotent_reuse": True, "manifest": existing["manifest"]}
            # Stale-publication protection: revalidate the inputs under the publication lock.
            deps = content["dependencies"]
            if self.dependencies(deps["job_id"], deps["mode"], GroupingConfig(**deps["config"]),
                                 deps["reconciliation_run_id"]) != deps:
                raise StorageConflictError("Proposal inputs changed before publication; nothing was published.")
            directory = self._run_dir(run_id)
            directory.mkdir(parents=True, exist_ok=True)
            from src.pipeline.image_artifacts import atomic_write

            atomic_write(directory / "proposals.json", body)
            manifest = {
                "schema_version": SCHEMA_VERSION, "proposal_run_id": run_id, "match_id": self.match_id,
                "job_id": content["job_id"], "mode": content["mode"], "algorithm": GROUPING_ALGORITHM,
                "algorithm_version": GROUPING_ALGORITHM_VERSION, "config": content["config"],
                "config_fingerprint": content["dependencies"]["config_fingerprint"],
                "reconciliation_run_id": content["dependencies"]["reconciliation_run_id"],
                "content_sha256": content_sha, "content_bytes": len(body), "summary": content["summary"],
                "dependencies": content["dependencies"], "authoritative": False, "shadow_mode": True,
                "parameter_status": PARAMETER_STATUS, "created_at": _utc_now(),
                "metrics": {"compute_seconds": round(compute_seconds, 3)},   # operational; outside the run ID
            }
            atomic_write(directory / "manifest.json", json_bytes(manifest))
            return {"proposal_run_id": run_id, "idempotent_reuse": False, "manifest": manifest}

    # -- read path (side-effect free) ---------------------------------------------------------------------------
    def _try_load(self, run_id: str) -> Optional[Dict[str, Any]]:
        try:
            return self.load_run(run_id)
        except (StorageNotFoundError, StorageConflictError):
            return None

    def load_run(self, run_id: str) -> Dict[str, Any]:
        from .read_snapshot import memoized

        directory = self._run_dir(run_id)
        return memoized(("proposal_run", str(self.store.root), self.match_id, directory.name),
                        lambda: self._load_run_uncached(directory, run_id))

    def _load_run_uncached(self, directory: Path, run_id: str) -> Dict[str, Any]:
        manifest_path = directory / "manifest.json"
        if not manifest_path.is_file():
            raise StorageNotFoundError(f"Proposal run '{run_id}' not found.")
        try:
            manifest = json.loads(manifest_path.read_bytes())
            body = (directory / "proposals.json").read_bytes()
        except (OSError, ValueError) as exc:
            raise StorageConflictError(f"Proposal run '{run_id}' is unreadable: {exc}") from None
        if manifest.get("proposal_run_id") != run_id or manifest.get("match_id") != self.match_id:
            raise StorageConflictError("Proposal run manifest scope mismatch.")
        if _sha(body) != manifest.get("content_sha256"):
            raise StorageConflictError("Proposal run content checksum verification failed.")
        return {"manifest": manifest, "content": json.loads(body)}

    def freshness(self, run_id: str, manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        from .read_snapshot import memoized

        return dict(memoized(("proposal_freshness", str(self.store.root), self.match_id, run_id),
                             lambda: self._freshness_uncached(run_id, manifest)))

    def _freshness_uncached(self, run_id: str, manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        manifest = manifest or self.load_run(run_id)["manifest"]
        deps = manifest["dependencies"]
        try:
            current = self.dependencies(deps["job_id"], deps["mode"], GroupingConfig(**deps["config"]),
                                        deps["reconciliation_run_id"])
        except (StorageError, OSError, ValueError) as exc:
            return {"status": "STALE", "changed_dependencies": ["UNREADABLE"], "error": f"{type(exc).__name__}: {exc}"}
        changed = sorted(k for k in set(deps) | set(current) if deps.get(k) != current.get(k))
        if not changed:
            from .reconciliation import ShadowReconciliationService
            try:
                ShadowReconciliationService(self.match_id, store=self.store)._load_run_bundle(deps["reconciliation_run_id"])
            except (StorageError, OSError, ValueError):
                changed = ["reconciliation_run_bundle"]
        return {"status": "STALE" if changed else "CURRENT", "changed_dependencies": changed}

    def list_runs(self, job_id: Optional[str] = None) -> List[Dict[str, Any]]:
        runs_root = self.root / "runs"
        if not runs_root.is_dir():
            return []
        rows = []
        for folder in sorted(runs_root.iterdir()):
            try:
                manifest = self.load_run(folder.name)["manifest"]
            except (StorageError, OSError, ValueError):
                rows.append({"proposal_run_id": folder.name, "integrity_status": "CORRUPT"})
                continue
            if job_id and manifest["job_id"] != job_id:
                continue
            rows.append({k: manifest[k] for k in ("proposal_run_id", "job_id", "mode", "config", "reconciliation_run_id",
                                                  "summary", "created_at", "algorithm_version")}
                        | {"integrity_status": "VERIFIED", "freshness": self.freshness(folder.name, manifest)})
        rows.sort(key=lambda r: (r.get("created_at") or "", r["proposal_run_id"]))
        return rows

    def get_run(self, run_id: str) -> Dict[str, Any]:
        loaded = self.load_run(run_id)
        content = loaded["content"]
        return {**{k: v for k, v in content.items() if k not in ("groups", "relationships", "unresolved")},
                "metrics": loaded["manifest"].get("metrics"), "created_at": loaded["manifest"].get("created_at"),
                "freshness": self.freshness(run_id, loaded["manifest"])}

    def list_groups(self, run_id: str, *, status: Optional[str] = None, limit: int = 200, offset: int = 0
                    ) -> Dict[str, Any]:
        loaded = self.load_run(run_id)
        freshness = self.freshness(run_id, loaded["manifest"])
        groups = loaded["content"]["groups"]
        if status:
            groups = [g for g in groups if g["status"] == status]
        page = groups[offset: offset + limit]
        stale = freshness["status"] == "STALE"
        return {"proposal_run_id": run_id, "freshness": freshness, "total": len(groups), "limit": limit, "offset": offset,
                "groups": [{**{k: g[k] for k in ("proposal_group_id", "proposal_label", "kind", "status", "review_flags",
                                                  "member_count", "machine_proposed_member_count",
                                                  "authoritative_identity_ids", "genuine_gaps")},
                            "effective_status": "STALE" if stale else g["status"],
                            "tracklet_ids": [m["tracklet_id"] for m in g["members"]]} for g in page],
                "unresolved_tracklets": len(loaded["content"]["unresolved"])}

    def list_relationships(self, run_id: str, *, tracklet_id: Optional[str] = None, decision: Optional[str] = None,
                           retrieval_path: Optional[str] = None, limit: int = 200, offset: int = 0) -> Dict[str, Any]:
        """Read-only explainability: every considered relationship with its decision, reasons, competitors and (in
        extended runs) cue breakdown, fusion terms and retrieval path."""
        loaded = self.load_run(run_id)
        rows = loaded["content"]["relationships"]
        if tracklet_id:
            rows = [r for r in rows if r["earlier"].endswith("/" + tracklet_id) or r["later"].endswith("/" + tracklet_id)]
        if decision:
            rows = [r for r in rows if r["decision"] == decision]
        if retrieval_path:
            rows = [r for r in rows if r.get("retrieval_path", "RECENT") == retrieval_path]
        return {"proposal_run_id": run_id, "freshness": self.freshness(run_id, loaded["manifest"]),
                "extended": "multicue" in loaded["content"], "total": len(rows), "limit": limit, "offset": offset,
                "relationships": rows[offset: offset + limit]}

    def get_group(self, run_id: str, group_id: str) -> Dict[str, Any]:
        loaded = self.load_run(run_id)
        for g in loaded["content"]["groups"]:
            if g["proposal_group_id"] == group_id or g["proposal_label"] == group_id:
                freshness = self.freshness(run_id, loaded["manifest"])
                return {**g, "proposal_run_id": run_id, "mode": loaded["content"]["mode"], "freshness": freshness,
                        "effective_status": "STALE" if freshness["status"] == "STALE" else g["status"],
                        "authoritative": False,
                        "acceptance_path": "Submit human link_tracklets events via POST /api/matches/{match_id}/identity/events"}
        raise StorageNotFoundError(f"Proposal group '{group_id}' not found in run '{run_id}'.")


__all__ = ["EMPTY_DECISION_STATE_REVISION", "EdgeData", "GROUPING_ALGORITHM", "GROUPING_ALGORITHM_VERSION",
           "GroupingConfig", "GroupingProposalService", "MODES", "NodeData", "PARAMETER_STATUS", "Seed",
           "node_key", "propose_groups"]

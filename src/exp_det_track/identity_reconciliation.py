# src/exp_det_track/identity_reconciliation.py
"""
Constrained Global Identity Reconciliation & Graph Optimization for Long-Term Tracking.

Responsibilities:
  1. Build a typed tracklet candidate graph preserving provenance, temporal causality, and edge categories.
  2. Implement an auditable cannot-link evidence hierarchy (distinguishing verified co-presence from ambiguous overlap).
  3. Formulate one-to-one predecessor/successor assignment via Hungarian matching with dummy unmatched nodes.
  4. Enforce global cannot-link constraint closure across connected components before any proposed merge.
  5. Enforce calibration-gated execution modes (SHADOW_MODE for real uncalibrated data; TEST_SOLVER_MODE for synthetic fixtures).
  6. Prevent premature identity merges or canonical player ID generation in shadow mode.

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 7, 8.6, 13; Prompt 8 Specification.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import scipy.optimize

from src.exp_det_track.contracts.schemas import (
    CandidatePairRecord,
    AssociationDecisionRecord,
    CanonicalIdentityRecord,
    TrackletSummaryRecord,
    make_tracklet_key,
)
from src.exp_det_track.contracts.config_schema import (
    AssociationPolicyConfig,
    GlobalReconciliationConfig,
)

_logger = logging.getLogger("sportsalgo.identity_reconciliation")


class ReconciliationMode(str, Enum):
    """Operational execution modes for identity reconciliation."""
    SHADOW_MODE = "SHADOW_MODE"              # Real uncalibrated dataset: diagnostic graph analysis only
    TEST_SOLVER_MODE = "TEST_SOLVER_MODE"    # Controlled synthetic fixtures for solver verification
    CALIBRATED_MODE = "CALIBRATED_MODE"      # Production mode requiring verified ground-truth calibration


class EdgeCategory(str, Enum):
    """Classification of directed tracklet pair edges."""
    CANDIDATE_ELIGIBLE = "CANDIDATE_ELIGIBLE"
    CANDIDATE_SPEED_REVIEW = "CANDIDATE_SPEED_REVIEW"
    CANDIDATE_REJECTED_BY_TEMPORAL_HORIZON = "CANDIDATE_REJECTED_BY_TEMPORAL_HORIZON"
    REVERSE_ORIENTATION = "REVERSE_ORIENTATION"


class CannotLinkCategory(str, Enum):
    """Classification of simultaneous co-presence evidence."""
    GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION = "GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION"  # max_IoU == 0, unverified
    VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS = "VERIFIED_DISTINCT_SIMULTANEOUS_PLAYERS"              # Legacy alias
    VERIFIED_HARD_CANNOT_LINK = "VERIFIED_HARD_CANNOT_LINK"                                        # Human verified (double-reviewed / adjudicated)
    POTENTIAL_CO_PRESENCE_CONFLICT = "POTENTIAL_CO_PRESENCE_CONFLICT"                              # 0 < IoU <= 0.10
    OVERLAPPING_BOXES_AMBIGUOUS = "OVERLAPPING_BOXES_AMBIGUOUS"                                    # 0.10 < IoU <= 0.50
    DUPLICATE_DETECTION_SUSPECTED = "DUPLICATE_DETECTION_SUSPECTED"                                # IoU > 0.50
    INTERVAL_OVERLAP_AMBIGUOUS = "INTERVAL_OVERLAP_AMBIGUOUS"                                      # Span overlap, 0 shared frames
    PENDING_HUMAN_REVIEW = "PENDING_HUMAN_REVIEW"                                                  # Explicit review-only status

    @classmethod
    def from_iou(cls, max_iou: float) -> Tuple[CannotLinkCategory, bool]:
        """
        Classify co-presence based on max intersection-over-union across common frames.
        Under the strict verification policy (Prompt 9), automatic geometric calculation
        NEVER silently promotes a record to a hard cannot-link; is_hard is always False
        until independent human verification / adjudication is completed.
        """
        if max_iou == 0.0:
            return cls.GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION, False
        elif max_iou <= 0.10:
            return cls.POTENTIAL_CO_PRESENCE_CONFLICT, False
        elif max_iou <= 0.50:
            return cls.OVERLAPPING_BOXES_AMBIGUOUS, False
        else:
            return cls.DUPLICATE_DETECTION_SUSPECTED, False


@dataclass
class ReconciliationGraphNode:
    """Node representation for a tracklet in the global reconciliation graph."""
    sequence_id: str
    tracker_run_id: str
    tracker_name: str
    tracklet_id: int
    tracklet_key: str
    start_frame: int
    end_frame: int
    duration_frames: int
    observation_count: int
    gallery_status: str
    num_exemplars: int
    anchor_quality: float
    mean_appearance_quality: float
    first_center: Tuple[float, float]
    last_center: Tuple[float, float]
    speed_px_per_frame: float
    motion_reliable: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ReconciliationCandidateEdge:
    """Directed candidate edge representing potential forward identity association."""
    edge_id: str
    source_tracklet_key: str
    target_tracklet_key: str
    source_tracklet_id: int
    target_tracklet_id: int
    edge_category: EdgeCategory
    gap_frames: int
    gap_seconds: float
    raw_distance_px: float
    required_speed_px_per_frame: float
    is_eligible: bool
    score: Optional[float] = None
    cost: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["edge_category"] = self.edge_category.value
        return d


@dataclass
class CannotLinkEvidenceRecord:
    """Co-presence evidence record representing mutual exclusion or collision."""
    conflict_id: str
    tracklet_key_a: str
    tracklet_key_b: str
    tracklet_id_a: int
    tracklet_id_b: int
    category: CannotLinkCategory
    common_frames_count: int
    max_iou: float
    mean_iou: float
    min_distance_px: float
    mean_distance_px: float
    is_hard_cannot_link: bool
    review_status: str = "UNREVIEWED"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["category"] = self.category.value
        return d


class TrackletReconciliationGraph:
    """
    In-memory graph storing nodes (tracklets), directed candidate edges,
    and undirected cannot-link conflict constraints.
    """

    def __init__(self, sequence_id: str = "test_run", tracker_run_id: str = "run_d1_prompt3") -> None:
        self.sequence_id = sequence_id
        self.tracker_run_id = tracker_run_id
        self.nodes: Dict[int, ReconciliationGraphNode] = {}
        self.candidate_edges: Dict[Tuple[int, int], ReconciliationCandidateEdge] = {}
        self.review_edges: Dict[Tuple[int, int], ReconciliationCandidateEdge] = {}
        self.cannot_link_records: Dict[Tuple[int, int], CannotLinkEvidenceRecord] = {}
        self.hard_cannot_link_pairs: Set[Tuple[int, int]] = set()

    def add_node(self, node: ReconciliationGraphNode) -> None:
        """Add a tracklet node with sequence/run validation."""
        if node.sequence_id != self.sequence_id or node.tracker_run_id != self.tracker_run_id:
            raise ValueError(
                f"Node {node.tracklet_key} sequence/run mismatch: "
                f"expected ({self.sequence_id}, {self.tracker_run_id}), got ({node.sequence_id}, {node.tracker_run_id})"
            )
        if node.tracklet_id in self.nodes:
            raise ValueError(f"Duplicate node tracklet_id {node.tracklet_id}")
        self.nodes[node.tracklet_id] = node

    def add_candidate_edge(self, edge: ReconciliationCandidateEdge) -> None:
        """Add a directed candidate edge with causality verification."""
        if edge.source_tracklet_id not in self.nodes or edge.target_tracklet_id not in self.nodes:
            raise ValueError(f"Edge endpoints not found in graph nodes: {edge.edge_id}")
        if edge.source_tracklet_id == edge.target_tracklet_id:
            raise ValueError(f"Self-loop edge rejected: {edge.edge_id}")

        src_node = self.nodes[edge.source_tracklet_id]
        dst_node = self.nodes[edge.target_tracklet_id]

        # Enforce temporal direction
        if dst_node.start_frame <= src_node.end_frame:
            raise ValueError(f"Temporal direction violated on forward edge {edge.edge_id}: dt={edge.gap_frames} <= 0")

        pair_key = (edge.source_tracklet_id, edge.target_tracklet_id)
        if edge.is_eligible:
            self.candidate_edges[pair_key] = edge
        else:
            self.review_edges[pair_key] = edge

    def add_cannot_link_record(self, record: CannotLinkEvidenceRecord) -> None:
        """
        Add an undirected co-presence or cannot-link evidence record.
        Strict verification rule (Prompt 9):
        Only records that have been verified by human consensus/adjudication
        (or explicitly designated as VERIFIED_HARD_CANNOT_LINK) are admitted into
        self.hard_cannot_link_pairs. All unverified or ambiguous geometric records
        remain review-only and cannot block candidate edges or component mergers.
        """
        t1, t2 = sorted([record.tracklet_id_a, record.tracklet_id_b])
        pair_key = (t1, t2)
        self.cannot_link_records[pair_key] = record

        is_verified = (
            record.category == CannotLinkCategory.VERIFIED_HARD_CANNOT_LINK
            or record.review_status in ("AGREED", "ADJUDICATED", "VERIFIED_HARD_CANNOT_LINK")
        )
        if record.is_hard_cannot_link and is_verified:
            self.hard_cannot_link_pairs.add(pair_key)

    def is_hard_cannot_link(self, id_a: int, id_b: int) -> bool:
        """Check if two tracklet IDs have a verified hard cannot-link constraint."""
        t1, t2 = sorted([id_a, id_b])
        return (t1, t2) in self.hard_cannot_link_pairs

    def find_candidate_graph_components(self) -> List[List[int]]:
        """
        Compute weakly connected components of the eligible candidate graph.
        These represent topological candidate clusters, NOT merged player identities.
        """
        adj: Dict[int, Set[int]] = {t: set() for t in self.nodes.keys()}
        for (u, v) in self.candidate_edges.keys():
            adj[u].add(v)
            adj[v].add(u)

        visited: Set[int] = set()
        components: List[List[int]] = []

        for node_id in sorted(self.nodes.keys()):
            if node_id not in visited:
                comp: List[int] = []
                queue = [node_id]
                visited.add(node_id)
                while queue:
                    curr = queue.pop(0)
                    comp.append(curr)
                    for nbr in sorted(adj[curr]):
                        if nbr not in visited:
                            visited.add(nbr)
                            queue.append(nbr)
                components.append(sorted(comp))

        # Sort components by size descending, then first tracklet ID
        components.sort(key=lambda c: (-len(c), c[0]))
        return components

    def compute_connectivity_stats(self) -> Dict[str, Any]:
        """Compute degree distribution and connectivity diagnostics."""
        in_deg: Dict[int, int] = {t: 0 for t in self.nodes.keys()}
        out_deg: Dict[int, int] = {t: 0 for t in self.nodes.keys()}

        for (u, v) in self.candidate_edges.keys():
            out_deg[u] += 1
            in_deg[v] += 1

        isolated_count = sum(1 for t in self.nodes.keys() if in_deg[t] == 0 and out_deg[t] == 0)
        source_only = sum(1 for t in self.nodes.keys() if in_deg[t] == 0 and out_deg[t] > 0)
        sink_only = sum(1 for t in self.nodes.keys() if in_deg[t] > 0 and out_deg[t] == 0)
        interior = sum(1 for t in self.nodes.keys() if in_deg[t] > 0 and out_deg[t] > 0)

        comps = self.find_candidate_graph_components()

        return {
            "total_nodes": len(self.nodes),
            "eligible_candidate_edges": len(self.candidate_edges),
            "speed_review_edges": len(self.review_edges),
            "total_cannot_link_records": len(self.cannot_link_records),
            "verified_hard_cannot_links": len(self.hard_cannot_link_pairs),
            "isolated_tracklets_count": isolated_count,
            "source_only_tracklets": source_only,
            "sink_only_tracklets": sink_only,
            "interior_tracklets": interior,
            "candidate_graph_components_count": len(comps),
            "max_component_size": len(comps[0]) if comps else 0,
        }


class ComponentConflictValidator:
    """
    Validates proposed component mergers against global hard cannot-link constraints.
    Enforces transitive conflict checking before committing any association.
    """

    @staticmethod
    def validate_merge(
        component_a: Sequence[int],
        component_b: Sequence[int],
        hard_cannot_link_pairs: Set[Tuple[int, int]],
    ) -> Tuple[bool, Optional[Tuple[int, int]], Optional[str]]:
        """
        Check if any tracklet in component_a has a hard cannot-link to any tracklet in component_b.

        Returns:
            (is_valid, conflict_pair_or_none, rejection_reason_or_none)
        """
        for u in component_a:
            for v in component_b:
                t1, t2 = sorted([u, v])
                if (t1, t2) in hard_cannot_link_pairs:
                    return False, (t1, t2), f"Hard cannot-link conflict between tracklets {t1} and {t2}"
        return True, None, None


class BipartiteAssignmentSolver:
    """
    Formulates and solves one-to-one tracklet predecessor/successor assignment
    via Hungarian matching with dummy unmatched nodes.
    """

    def __init__(self, unmatched_cost: float = 0.50) -> None:
        self.unmatched_cost = unmatched_cost

    def solve_assignment(
        self,
        node_ids: Sequence[int],
        candidate_edges: Dict[Tuple[int, int], float],  # (src, dst) -> cost (lower is better)
        forbidden_pairs: Optional[Set[Tuple[int, int]]] = None,
    ) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
        """
        Solve constrained one-to-one predecessor/successor assignment.

        Parameters:
            node_ids: Sorted list of tracklet IDs.
            candidate_edges: Mapping from (src_id, dst_id) to assignment cost.
            forbidden_pairs: Set of (u, v) pairs that are barred from association.

        Returns:
            (assigned_pairs, unmatched_sources, unmatched_targets)
            - assigned_pairs: List of (src_id, dst_id, cost)
            - unmatched_sources: Tracklets with no assigned successor
            - unmatched_targets: Tracklets with no assigned predecessor
        """
        forbidden = forbidden_pairs or set()
        nodes = sorted(node_ids)
        n = len(nodes)
        node_to_idx = {nid: i for i, nid in enumerate(nodes)}

        # Construct 2N x 2N cost matrix
        # Top-left: real src -> real dst
        # Top-right: real src -> dummy dst (unmatched successor)
        # Bottom-left: dummy src -> real dst (unmatched predecessor)
        # Bottom-right: dummy src -> dummy dst (free flow)
        inf_cost = 1e6
        cost_matrix = np.full((2 * n, 2 * n), inf_cost, dtype=np.float64)

        # 1. Fill real-to-real candidate edges
        for (src, dst), c_val in candidate_edges.items():
            if src in node_to_idx and dst in node_to_idx:
                s_idx = node_to_idx[src]
                d_idx = node_to_idx[dst]
                t1, t2 = sorted([src, dst])
                if (t1, t2) not in forbidden and (src, dst) not in forbidden:
                    cost_matrix[s_idx, d_idx] = float(c_val)

        # 2. Fill dummy unmatched transitions
        for i in range(n):
            # src_i -> dummy_dst_i: cost of leaving src_i with no successor
            cost_matrix[i, n + i] = float(self.unmatched_cost)
            # dummy_src_i -> real_dst_i: cost of leaving dst_i with no predecessor
            cost_matrix[n + i, i] = float(self.unmatched_cost)

        # 3. Fill dummy-to-dummy transitions (cost = 0)
        for i in range(n):
            for j in range(n):
                cost_matrix[n + i, n + j] = 0.0

        # Solve linear sum assignment (Hungarian algorithm)
        row_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_matrix)

        assigned_pairs: List[Tuple[int, int, float]] = []
        unmatched_sources: List[int] = []
        unmatched_targets: List[int] = []

        for r, c in zip(row_ind, col_ind):
            cost_val = cost_matrix[r, c]
            if r < n and c < n:
                # Real source r matched to real target c
                if cost_val < inf_cost:
                    assigned_pairs.append((nodes[r], nodes[c], cost_val))
                else:
                    unmatched_sources.append(nodes[r])
            elif r < n and c >= n:
                # Real source r matched to dummy target (unmatched successor)
                unmatched_sources.append(nodes[r])
            elif r >= n and c < n:
                # Dummy source matched to real target c (unmatched predecessor)
                unmatched_targets.append(nodes[c])

        return assigned_pairs, sorted(unmatched_sources), sorted(unmatched_targets)


class IdentityReconciliationEngine:
    """
    Constrained Global Reconciliation Engine supporting SHADOW_MODE diagnostics,
    synthetic TEST_SOLVER_MODE validation, and future CALIBRATED_MODE.
    """

    def __init__(
        self,
        mode: ReconciliationMode = ReconciliationMode.SHADOW_MODE,
        policy_config: Optional[AssociationPolicyConfig] = None,
        reconcile_config: Optional[GlobalReconciliationConfig] = None,
        unmatched_cost: float = 0.50,
    ) -> None:
        self.mode = mode
        self.policy_config = policy_config or AssociationPolicyConfig()
        self.reconcile_config = reconcile_config or GlobalReconciliationConfig()
        self.unmatched_cost = unmatched_cost
        self.validator = ComponentConflictValidator()
        self.solver = BipartiteAssignmentSolver(unmatched_cost=unmatched_cost)

    def execute_shadow_mode(
        self,
        graph: TrackletReconciliationGraph,
    ) -> Dict[str, Any]:
        """
        Execute SHADOW_MODE reconciliation on real uncalibrated tracklets.
        Emits graph topology, cannot-link classification, and diagnostic components
        without performing automatic identity merging or canonical player assignment.
        """
        if self.mode != ReconciliationMode.SHADOW_MODE:
            raise RuntimeError(f"execute_shadow_mode requires SHADOW_MODE, got {self.mode}")

        stats = graph.compute_connectivity_stats()
        diagnostic_components = graph.find_candidate_graph_components()

        component_records = []
        for c_idx, member_ids in enumerate(diagnostic_components, start=1):
            for t_id in member_ids:
                node = graph.nodes[t_id]
                component_records.append({
                    "component_id": f"CANDIDATE_GRAPH_COMPONENT_{c_idx:03d}",
                    "component_size": len(member_ids),
                    "tracklet_id": t_id,
                    "tracklet_key": node.tracklet_key,
                    "gallery_status": node.gallery_status,
                    "start_frame": node.start_frame,
                    "end_frame": node.end_frame,
                    "duration_frames": node.duration_frames,
                    "anchor_quality": node.anchor_quality,
                    "is_merged_identity": False,
                    "reconciliation_mode": self.mode.value,
                })

        _logger.info("SHADOW_MODE executed cleanly: %d candidate graph components formed. No identities merged.", len(diagnostic_components))
        return {
            "mode": self.mode.value,
            "connectivity_stats": stats,
            "diagnostic_components": diagnostic_components,
            "component_records": component_records,
            "merges_performed": 0,
            "canonical_identities_assigned": 0,
        }

    def execute_calibrated_mode(self) -> None:
        """CALIBRATED_MODE guard: strictly blocked until verified ground truth exists."""
        raise RuntimeError(
            "CALIBRATED_MODE is disabled for this dataset: BLOCKED_NO_VERIFIED_GROUND_TRUTH. "
            "Model training and calibration must be validated against verified player labels before activation."
        )

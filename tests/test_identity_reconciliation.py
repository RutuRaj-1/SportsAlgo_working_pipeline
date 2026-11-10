# tests/test_identity_reconciliation.py
"""
Unit and Integration Tests for Constrained Global Identity Reconciliation & Graph Optimization (Prompt 8).

Covers:
  - ReconciliationGraphNode creation, attributes, and frame sequence validation.
  - ReconciliationCandidateEdge creation, forward orientation, and category assignment.
  - CannotLinkCategory classification (verified distinct, crossing, occlusion, duplicate detection).
  - TrackletReconciliationGraph node/edge indexing, cannot-link matrix, and connected components.
  - ComponentConflictValidator transitive cannot-link closure across multi-node paths.
  - BipartiteAssignmentSolver (Hungarian bipartite matching with dummy nodes):
      * Linear chain reconstruction (T1 -> T2 -> T3).
      * One-to-one constraint enforcement (competitive predecessor resolution).
      * Dummy unmatched assignments for high-cost candidate links.
      * Hard cannot-link blocking via infinite assignment penalty.
  - IdentityReconciliationEngine operational safety modes:
      * SHADOW_MODE: diagnostic components, zero real tracklet merges, zero canonical IDs.
      * CALIBRATED_MODE: strictly raises RuntimeError when uncalibrated.
  - Re-export verification from src.exp_det_track.postprocess.identity_reconciliation.
"""
from __future__ import annotations

import pytest
import numpy as np

from src.exp_det_track.identity_reconciliation import (
    ReconciliationMode,
    EdgeCategory,
    CannotLinkCategory,
    ReconciliationGraphNode,
    ReconciliationCandidateEdge,
    CannotLinkEvidenceRecord,
    TrackletReconciliationGraph,
    ComponentConflictValidator,
    BipartiteAssignmentSolver,
    IdentityReconciliationEngine,
)
from src.exp_det_track.postprocess.identity_reconciliation import (
    TrackletReconciliationGraph as PostprocessGraph,
    BipartiteAssignmentSolver as PostprocessSolver,
    IdentityReconciliationEngine as PostprocessEngine,
)


def _make_dummy_node(
    tracklet_id: int,
    start_frame: int,
    end_frame: int,
    sequence_id: str = "test_run",
    tracker_run_id: str = "run_d1_prompt3",
) -> ReconciliationGraphNode:
    """Helper to instantiate ReconciliationGraphNode with sensible defaults."""
    dur = end_frame - start_frame + 1
    return ReconciliationGraphNode(
        sequence_id=sequence_id,
        tracker_run_id=tracker_run_id,
        tracker_name="Deep-EIoU",
        tracklet_id=tracklet_id,
        tracklet_key=f"{sequence_id}:trk_{tracklet_id:04d}",
        start_frame=start_frame,
        end_frame=end_frame,
        duration_frames=dur,
        observation_count=dur,
        gallery_status="CONFIRMED_DIVERSE",
        num_exemplars=3,
        anchor_quality=0.85,
        mean_appearance_quality=0.80,
        first_center=(100.0, 100.0),
        last_center=(120.0, 100.0),
        speed_px_per_frame=2.0,
        motion_reliable=True,
    )


def _make_dummy_edge(
    src_id: int,
    dst_id: int,
    gap_frames: int = 5,
    is_eligible: bool = True,
    edge_category: EdgeCategory = EdgeCategory.CANDIDATE_ELIGIBLE,
    sequence_id: str = "test_run",
) -> ReconciliationCandidateEdge:
    """Helper to instantiate ReconciliationCandidateEdge with sensible defaults."""
    return ReconciliationCandidateEdge(
        edge_id=f"cand_{src_id:04d}_{dst_id:04d}",
        source_tracklet_key=f"{sequence_id}:trk_{src_id:04d}",
        target_tracklet_key=f"{sequence_id}:trk_{dst_id:04d}",
        source_tracklet_id=src_id,
        target_tracklet_id=dst_id,
        edge_category=edge_category,
        gap_frames=gap_frames,
        gap_seconds=round(gap_frames / 29.8922, 3),
        raw_distance_px=20.0,
        required_speed_px_per_frame=4.0,
        is_eligible=is_eligible,
    )


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_nodes() -> list[ReconciliationGraphNode]:
    """Provide a small collection of non-overlapping sequential tracklet nodes."""
    return [
        _make_dummy_node(tracklet_id=1, start_frame=1, end_frame=10),
        _make_dummy_node(tracklet_id=2, start_frame=15, end_frame=30),
        _make_dummy_node(tracklet_id=3, start_frame=35, end_frame=50),
        _make_dummy_node(tracklet_id=4, start_frame=1, end_frame=30),
    ]


# ---------------------------------------------------------------------------
# TESTS: DATA CONTRACTS & VALIDATION
# ---------------------------------------------------------------------------

def test_graph_node_fields():
    """Verify ReconciliationGraphNode fields and dictionary conversion."""
    node = _make_dummy_node(tracklet_id=10, start_frame=5, end_frame=25)
    assert node.duration_frames == 21
    assert node.tracklet_id == 10
    d = node.to_dict()
    assert d["tracklet_id"] == 10
    assert d["gallery_status"] == "CONFIRMED_DIVERSE"


def test_candidate_edge_fields():
    """Verify ReconciliationCandidateEdge attributes and dictionary conversion."""
    edge = _make_dummy_edge(src_id=1, dst_id=2, gap_frames=5)
    assert edge.source_tracklet_id == 1
    assert edge.target_tracklet_id == 2
    assert edge.gap_frames == 5
    d = edge.to_dict()
    assert d["edge_category"] == "CANDIDATE_ELIGIBLE"


def test_cannot_link_category_classification():
    """Verify IoU and distance classification logic for co-presence records under Prompt 9 verification rule."""
    # Under Prompt 9, all automatic geometric classifications are unverified (is_hard is False)
    # 1. No overlap -> GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION
    cat1, is_hard1 = CannotLinkCategory.from_iou(max_iou=0.0)
    assert cat1 == CannotLinkCategory.GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION
    assert is_hard1 is False

    # 2. Minimal contact (0 < IoU <= 0.10) -> POTENTIAL_CO_PRESENCE_CONFLICT
    cat2, is_hard2 = CannotLinkCategory.from_iou(max_iou=0.05)
    assert cat2 == CannotLinkCategory.POTENTIAL_CO_PRESENCE_CONFLICT
    assert is_hard2 is False

    # 3. Crossing / occlusion (0.10 < IoU <= 0.50) -> OVERLAPPING_BOXES_AMBIGUOUS
    cat3, is_hard3 = CannotLinkCategory.from_iou(max_iou=0.35)
    assert cat3 == CannotLinkCategory.OVERLAPPING_BOXES_AMBIGUOUS
    assert is_hard3 is False

    # 4. Dense duplicate (IoU > 0.50) -> DUPLICATE_DETECTION_SUSPECTED (review only, not hard)
    cat4, is_hard4 = CannotLinkCategory.from_iou(max_iou=0.75)
    assert cat4 == CannotLinkCategory.DUPLICATE_DETECTION_SUSPECTED
    assert is_hard4 is False


# ---------------------------------------------------------------------------
# TESTS: GRAPH CONSTRUCTION & TOPOLOGY
# ---------------------------------------------------------------------------

def test_tracklet_reconciliation_graph_assembly(sample_nodes):
    """Verify TrackletReconciliationGraph construction, edge filtering, and degree stats."""
    graph = TrackletReconciliationGraph(sequence_id="test_run", tracker_run_id="run_d1_prompt3")
    for node in sample_nodes:
        graph.add_node(node)

    assert len(graph.nodes) == 4

    # Duplicate node addition must raise ValueError
    with pytest.raises(ValueError, match="Duplicate node tracklet_id"):
        graph.add_node(sample_nodes[0])

    # Add eligible candidate edge: 1 -> 2
    edge12 = _make_dummy_edge(src_id=1, dst_id=2, gap_frames=5, is_eligible=True)
    graph.add_candidate_edge(edge12)

    # Add eligible candidate edge: 2 -> 3
    edge23 = _make_dummy_edge(src_id=2, dst_id=3, gap_frames=5, is_eligible=True)
    graph.add_candidate_edge(edge23)

    # Add speed review edge: 1 -> 3
    edge13 = _make_dummy_edge(
        src_id=1, dst_id=3, gap_frames=25, is_eligible=False,
        edge_category=EdgeCategory.CANDIDATE_SPEED_REVIEW,
    )
    graph.add_candidate_edge(edge13)

    # Add cannot-link between 1 and 4 (both active in frames 1-10)
    cl_record = CannotLinkEvidenceRecord(
        conflict_id="cl_0001_0004",
        tracklet_key_a="test_run:trk_0001",
        tracklet_key_b="test_run:trk_0004",
        tracklet_id_a=1,
        tracklet_id_b=4,
        category=CannotLinkCategory.VERIFIED_HARD_CANNOT_LINK,
        common_frames_count=10,
        max_iou=0.0,
        mean_iou=0.0,
        min_distance_px=350.0,
        mean_distance_px=360.0,
        is_hard_cannot_link=True,
        review_status="AGREED",
    )
    graph.add_cannot_link_record(cl_record)

    assert len(graph.candidate_edges) == 2  # Only eligible edges counted in active graph
    assert len(graph.review_edges) == 1
    assert len(graph.cannot_link_records) == 1
    assert (1, 4) in graph.hard_cannot_link_pairs
    assert (4, 1) not in graph.hard_cannot_link_pairs  # Stored canonical as (min, max)
    assert graph.is_hard_cannot_link(1, 4) is True
    assert graph.is_hard_cannot_link(4, 1) is True
    assert graph.is_hard_cannot_link(1, 2) is False

    # Also verify that an unverified geometric record remains review-only
    unverified_cl = CannotLinkEvidenceRecord(
        conflict_id="cl_0002_0003_unverified",
        tracklet_key_a="test_run:trk_0002",
        tracklet_key_b="test_run:trk_0003",
        tracklet_id_a=2,
        tracklet_id_b=3,
        category=CannotLinkCategory.GEOMETRICALLY_SUPPORTED_PENDING_VERIFICATION,
        common_frames_count=5,
        max_iou=0.0,
        mean_iou=0.0,
        min_distance_px=200.0,
        mean_distance_px=210.0,
        is_hard_cannot_link=False,
        review_status="UNREVIEWED",
    )
    graph.add_cannot_link_record(unverified_cl)
    assert len(graph.cannot_link_records) == 2
    # Must NOT enter hard_cannot_link_pairs
    assert (2, 3) not in graph.hard_cannot_link_pairs
    assert graph.is_hard_cannot_link(2, 3) is False

    stats = graph.compute_connectivity_stats()
    assert stats["total_nodes"] == 4
    assert stats["eligible_candidate_edges"] == 2
    assert stats["speed_review_edges"] == 1
    assert stats["isolated_tracklets_count"] == 1  # Tracklet 4 has no candidate edges


def test_weakly_connected_components(sample_nodes):
    """Verify weakly connected components extraction from candidate edges."""
    graph = TrackletReconciliationGraph(sequence_id="test_run", tracker_run_id="run_d1_prompt3")
    for node in sample_nodes:
        graph.add_node(node)

    # Connect 1 -> 2, leave 3 and 4 disconnected
    edge12 = _make_dummy_edge(src_id=1, dst_id=2, gap_frames=5, is_eligible=True)
    graph.add_candidate_edge(edge12)

    components = graph.find_candidate_graph_components()
    assert len(components) == 3  # {1, 2}, {3}, {4}

    sizes = sorted([len(c) for c in components])
    assert sizes == [1, 1, 2]


# ---------------------------------------------------------------------------
# TESTS: TRANSITIVE CANNOT-LINK CLOSURE VALIDATOR
# ---------------------------------------------------------------------------

def test_component_conflict_validator():
    """Verify transitive cannot-link closure prevents merging conflicting components."""
    hard_cannot_links = {(1, 3)}

    # Merging component {1, 2} and component {3, 4} must fail (1 and 3 are cannot-link)
    is_valid, pair, reason = ComponentConflictValidator.validate_merge(
        component_a=[1, 2],
        component_b=[3, 4],
        hard_cannot_link_pairs=hard_cannot_links,
    )
    assert is_valid is False
    assert pair == (1, 3)
    assert "Hard cannot-link conflict" in reason

    # Merging component {2} with component {4} should succeed (neither has a conflict)
    is_valid_clean, pair_clean, reason_clean = ComponentConflictValidator.validate_merge(
        component_a=[2],
        component_b=[4],
        hard_cannot_link_pairs=hard_cannot_links,
    )
    assert is_valid_clean is True
    assert pair_clean is None
    assert reason_clean is None


# ---------------------------------------------------------------------------
# TESTS: BIPARTITE ASSIGNMENT SOLVER (HUNGARIAN WITH DUMMY NODES)
# ---------------------------------------------------------------------------

def test_bipartite_solver_linear_chain():
    """Verify Hungarian solver cleanly chains sequential non-conflicting tracklets."""
    node_ids = [1, 2, 3]
    candidate_edges = {
        (1, 2): 0.05,  # strong match
        (2, 3): 0.10,  # strong match
    }

    solver = BipartiteAssignmentSolver(unmatched_cost=0.50)
    assigned_pairs, unmatched_sources, unmatched_targets = solver.solve_assignment(
        node_ids=node_ids,
        candidate_edges=candidate_edges,
    )

    # 1 -> 2 and 2 -> 3 assigned
    assigned_links = [(src, dst) for src, dst, cost in assigned_pairs]
    assert (1, 2) in assigned_links
    assert (2, 3) in assigned_links

    # Tracklet 3 has no successor -> in unmatched_sources
    assert 3 in unmatched_sources
    # Tracklet 1 has no predecessor -> in unmatched_targets
    assert 1 in unmatched_targets


def test_bipartite_solver_one_to_one_enforcement():
    """Verify that competitive incoming edges are strictly resolved one-to-one."""
    node_ids = [1, 2, 3]
    candidate_edges = {
        (1, 3): 0.30,
        (2, 3): 0.05,  # Better match
    }

    solver = BipartiteAssignmentSolver(unmatched_cost=0.50)
    assigned_pairs, unmatched_sources, unmatched_targets = solver.solve_assignment(
        node_ids=node_ids,
        candidate_edges=candidate_edges,
    )

    # 3 can only have ONE predecessor; 2 -> 3 wins
    assert len(assigned_pairs) == 1
    assert assigned_pairs[0][0] == 2
    assert assigned_pairs[0][1] == 3
    assert 1 in unmatched_sources


def test_bipartite_solver_dummy_unmatched_high_cost():
    """Verify that candidate link above total dummy penalty stays unmatched."""
    node_ids = [1, 2]
    candidate_edges = {
        (1, 2): 1.50,  # Worse than 2 * unmatched_cost (2 * 0.50 = 1.00)
    }

    solver = BipartiteAssignmentSolver(unmatched_cost=0.50)
    assigned_pairs, unmatched_sources, unmatched_targets = solver.solve_assignment(
        node_ids=node_ids,
        candidate_edges=candidate_edges,
    )

    # Both nodes route to dummy unmatched
    assert len(assigned_pairs) == 0
    assert 1 in unmatched_sources
    assert 2 in unmatched_targets


def test_bipartite_solver_cannot_link_blocking():
    """Verify that a candidate edge between nodes in forbidden_pairs is blocked."""
    node_ids = [1, 2]
    candidate_edges = {
        (1, 2): 0.05,  # Very strong match
    }
    forbidden = {(1, 2)}  # Cannot-link constraint

    solver = BipartiteAssignmentSolver(unmatched_cost=0.50)
    assigned_pairs, unmatched_sources, unmatched_targets = solver.solve_assignment(
        node_ids=node_ids,
        candidate_edges=candidate_edges,
        forbidden_pairs=forbidden,
    )

    # Edge must be blocked -> 0 assignments
    assert len(assigned_pairs) == 0
    assert 1 in unmatched_sources
    assert 2 in unmatched_targets


# ---------------------------------------------------------------------------
# TESTS: OPERATIONAL MODES & SAFETY GUARDS
# ---------------------------------------------------------------------------

def test_shadow_mode_safety(sample_nodes):
    """Verify SHADOW_MODE guarantees zero real merges and labels candidate clusters."""
    graph = TrackletReconciliationGraph(sequence_id="test_run", tracker_run_id="run_d1_prompt3")
    for node in sample_nodes:
        graph.add_node(node)

    # Add edge 1 -> 2
    edge12 = _make_dummy_edge(src_id=1, dst_id=2, gap_frames=5, is_eligible=True)
    graph.add_candidate_edge(edge12)

    engine = IdentityReconciliationEngine(mode=ReconciliationMode.SHADOW_MODE)
    result = engine.execute_shadow_mode(graph)

    # Zero committed assignments
    assert result["merges_performed"] == 0
    assert result["canonical_identities_assigned"] == 0
    assert result["mode"] == "SHADOW_MODE"

    # Candidate components labeled properly
    assert len(result["component_records"]) > 0
    for comp in result["component_records"]:
        assert comp["component_id"].startswith("CANDIDATE_GRAPH_COMPONENT_")
        assert comp["is_merged_identity"] is False


def test_calibrated_mode_blocked_guard():
    """Verify CALIBRATED_MODE raises RuntimeError when ground truth / calibrator is unverified."""
    engine = IdentityReconciliationEngine(mode=ReconciliationMode.CALIBRATED_MODE)

    with pytest.raises(RuntimeError, match="BLOCKED_NO_VERIFIED_GROUND_TRUTH"):
        engine.execute_calibrated_mode()


def test_postprocess_reexport():
    """Verify public symbols re-exported identically from postprocess package."""
    assert PostprocessGraph is TrackletReconciliationGraph
    assert PostprocessSolver is BipartiteAssignmentSolver
    assert PostprocessEngine is IdentityReconciliationEngine

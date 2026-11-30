# src/exp_det_track/postprocess/identity_reconciliation.py
"""
Global Tracklet Reconciliation and Constrained Assignment Interface.
Re-exports the core reconciliation classes from src.exp_det_track.identity_reconciliation.
"""
from __future__ import annotations

from src.exp_det_track.identity_reconciliation import (
    IdentityReconciliationEngine,
    ReconciliationMode,
    TrackletReconciliationGraph,
    ReconciliationGraphNode,
    ReconciliationCandidateEdge,
    CannotLinkEvidenceRecord,
    BipartiteAssignmentSolver,
    ComponentConflictValidator,
    EdgeCategory,
    CannotLinkCategory,
)

__all__ = [
    "IdentityReconciliationEngine",
    "ReconciliationMode",
    "TrackletReconciliationGraph",
    "ReconciliationGraphNode",
    "ReconciliationCandidateEdge",
    "CannotLinkEvidenceRecord",
    "BipartiteAssignmentSolver",
    "ComponentConflictValidator",
    "EdgeCategory",
    "CannotLinkCategory",
]

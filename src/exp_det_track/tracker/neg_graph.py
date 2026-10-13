# src/exp_det_track/tracker/neg_graph.py
"""
Negative graph — ONE shared mutual-exclusion structure for identity assignment.

Two confirmed tracks that co-exist (share more than ``min_overlap`` frames)
cannot be the same identity. Consumers treat an edge as a HARD infeasibility
(cost = inf). Intended consumers: §3 in-tracker re-acq (single forward pass)
and §4 AFLink stitch (post-merge tracklet namespace). NOT for the Stage-5
fwd×bwd merge — see docs/REID_S5_NEG_GRAPH_WRITEOFF.md.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Iterable, List, Mapping, Set, Tuple


class NegativeGraph:
    """A set of unordered track-id pairs that cannot share an identity."""

    def __init__(self) -> None:
        self._cannot_be_same: Set[FrozenSet[int]] = set()

    def add_exclusion(self, a: int, b: int) -> None:
        if a == b:
            return
        self._cannot_be_same.add(frozenset((int(a), int(b))))

    def is_mutually_exclusive(self, a: int, b: int) -> bool:
        return frozenset((int(a), int(b))) in self._cannot_be_same

    def to_pairs(self) -> List[Tuple[int, int]]:
        return sorted(tuple(sorted(p)) for p in self._cannot_be_same)

    @classmethod
    def from_pairs(cls, pairs: Iterable[Tuple[int, int]]) -> "NegativeGraph":
        g = cls()
        for a, b in pairs:
            g.add_exclusion(a, b)
        return g

    def __len__(self) -> int:
        return len(self._cannot_be_same)


def build_negative_graph(
    track_frames: Mapping[int, Iterable[int]],
    min_overlap: int,
) -> NegativeGraph:
    """Edge when ``|frames_a ∩ frames_b| > min_overlap`` (single namespace)."""
    frame_sets: Dict[int, Set[int]] = {
        int(tid): set(int(f) for f in frames) for tid, frames in track_frames.items()
    }
    graph = NegativeGraph()
    tids = sorted(frame_sets.keys())
    for i in range(len(tids)):
        a = tids[i]
        fa = frame_sets[a]
        if not fa:
            continue
        for j in range(i + 1, len(tids)):
            b = tids[j]
            if len(fa & frame_sets[b]) > min_overlap:
                graph.add_exclusion(a, b)
    return graph

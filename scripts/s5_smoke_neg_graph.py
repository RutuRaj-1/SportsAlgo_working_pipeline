"""
§5 negative-graph smoke (CPU-only — no GPU/model load).

Unit test of the salvaged primitive (docs/REID_S5_NEG_GRAPH_WRITEOFF.md §5).
The neg-graph has NO live consumer yet (Session-20 DECISION A: §4 AFLink wires it
when §4 is built); this asserts the primitive in isolation.

Fixture (min_overlap = config.NEG_GRAPH_MIN_OVERLAP, default 3 → edge when shared
frames strictly > 3):

  track | frames   | vs 1            | vs 2              | edge?
  1     | 0..9     | —               | shares {5..9}=5   | 1-2 yes
  2     | 5..14    | 5               | —                 |
  3     | 100..103 | 0               | 0                 | none
  4     | 8..11    | {8,9}=2 (not>3) | {8,9,10,11}=4     | 2-4 yes, 1-4 no

Verifies: edges == [(1,2),(2,4)] · order-independence · self-pair never excluded
· from_pairs(to_pairs()) round-trip. Prints PASS/FAIL per case; exit 1 on any fail.

Run:  python scripts/s5_smoke_neg_graph.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src import config
from src.exp_det_track.tracker.neg_graph import NegativeGraph, build_negative_graph


def _check(name: str, ok: bool) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def main() -> int:
    min_overlap = config.NEG_GRAPH_MIN_OVERLAP

    track_frames = {
        1: range(0, 10),     # 0..9
        2: range(5, 15),     # 5..14
        3: range(100, 104),  # 100..103
        4: range(8, 12),     # 8..11
    }
    graph = build_negative_graph(track_frames, min_overlap=min_overlap)

    results = []

    # 1. Exact edge set from the fixture.
    expected_edges = [(1, 2), (2, 4)]
    results.append(_check(
        f"edges == {expected_edges} (got {graph.to_pairs()})",
        graph.to_pairs() == expected_edges,
    ))

    # 2. Order-independence of membership queries (1-2 is a real edge).
    results.append(_check(
        "is_mutually_exclusive(2,1) == is_mutually_exclusive(1,2)",
        graph.is_mutually_exclusive(2, 1) is True
        and graph.is_mutually_exclusive(1, 2) is True,
    ))

    # 3. Self-pair is never an exclusion.
    self_ok = all(not graph.is_mutually_exclusive(t, t) for t in track_frames)
    results.append(_check("self-pair never excluded", self_ok))

    # 4. Serialize round-trip preserves the edge set.
    round_trip = NegativeGraph.from_pairs(graph.to_pairs())
    results.append(_check(
        "from_pairs(to_pairs()) round-trip",
        round_trip.to_pairs() == graph.to_pairs(),
    ))

    # 5. Boundary: track 4 shares exactly 2 frames with track 1 (not > 3) → no edge.
    results.append(_check(
        "boundary: 1-4 share 2 frames (not >3) -> no edge",
        not graph.is_mutually_exclusive(1, 4),
    ))

    passed = all(results)
    print(f"\n{'ALL PASS' if passed else 'FAILED'} ({sum(results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

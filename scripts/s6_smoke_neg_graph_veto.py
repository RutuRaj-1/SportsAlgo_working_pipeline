"""
§4a AFLink neg-graph veto smoke (CPU-only — no GPU/model load).

Exercises the negative-graph veto wired into the AFLink `score_pair` caller
(`_find_candidates`) and the `run_aflink` gate (`NEG_GRAPH_ENABLED`).

Structural note (load-bearing): the *geometric* AFLink scorer only ever
considers temporally-DISJOINT tracklets (gap = B.start − A.end > 0), whereas a
neg-graph edge requires temporally-OVERLAPPING tracklets (> min_overlap shared
frames). The two sets never intersect, so on real geometric data the veto count
is 0 and `NEG_GRAPH_ENABLED=True` is byte-identical to False. The veto is
forward-insurance for §4b (appearance can propose overlapping stitches).

To exercise the veto *mechanism* itself, Test 1 injects an exclusion edge for an
otherwise-valid disjoint candidate pair and confirms it is suppressed + counted.
Test 2 confirms the end-to-end `run_aflink` gate is additive: flag on vs off
produces identical stitching on geometric data.

Run:  python scripts/s6_smoke_neg_graph_veto.py
"""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd

from src import config
from src.exp_det_track.tracker.neg_graph import NegativeGraph
from src.exp_det_track.postprocess.aflink import (
    TrackletSummary,
    _find_candidates,
    run_aflink,
)


def _check(name: str, ok: bool) -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    return ok


def _box_rows(track_id, frames, cx, cy, half=15):
    """One row per frame for a tracklet centred at (cx, cy), 30x30 box."""
    return [
        {
            "frame_id": int(f), "track_id": int(track_id),
            "x1": float(cx - half), "y1": float(cy - half),
            "x2": float(cx + half), "y2": float(cy + half),
            "conf": 0.9, "box_source": "original", "src_det_idx": 0,
        }
        for f in frames
    ]


def main() -> int:
    max_gap   = config.AFLINK_MAX_GAP_FRAMES
    max_dist  = float(config.AFLINK_MAX_DIST_PX)
    score_thr = config.AFLINK_SCORE_THRESH
    results = []

    # --- Test 1: veto mechanism in _find_candidates ---------------------------
    # Two temporally-disjoint, spatially-close, equal-size tracklets → a valid
    # geometric stitch candidate (A=1 ends at 10, B=2 starts at 15, gap=5).
    a = TrackletSummary(
        track_id=1, start_frame=0, end_frame=10,
        first_cx=100, first_cy=100, last_cx=100, last_cy=100,
        first_area=900.0, last_area=900.0,
    )
    b = TrackletSummary(
        track_id=2, start_frame=15, end_frame=25,
        first_cx=105, first_cy=100, last_cx=105, last_cy=100,
        first_area=900.0, last_area=900.0,
    )

    cands_off, vetoed_off = _find_candidates(
        [a, b], max_gap, max_dist, score_thr, neg_graph=None
    )
    results.append(_check(
        "control (no graph): pair is a candidate, 0 vetoed",
        len(cands_off) == 1 and len(vetoed_off) == 0,
    ))

    graph = NegativeGraph.from_pairs([(1, 2)])
    cands_on, vetoed_on = _find_candidates(
        [a, b], max_gap, max_dist, score_thr, neg_graph=graph
    )
    results.append(_check(
        "veto (edge 1-2): candidate suppressed, 1 vetoed",
        len(cands_on) == 0 and vetoed_on == [(1, 2)],
    ))

    # --- Test 2: run_aflink gate is additive on geometric data ----------------
    # Stitchable disjoint pair (10,11) + a co-present pair (20,21) that the
    # graph edges but the geometric scorer never proposes as a candidate.
    rows = []
    rows += _box_rows(10, range(0, 11),  cx=200, cy=200)   # ends @10
    rows += _box_rows(11, range(15, 26), cx=205, cy=200)   # starts @15 → stitch to 10
    rows += _box_rows(20, range(0, 11),  cx=400, cy=400)   # co-present with 21
    rows += _box_rows(21, range(0, 11),  cx=600, cy=600)   # co-present with 20
    df = pd.DataFrame(rows)

    _, stats_off = run_aflink(
        df, max_gap, max_dist, score_thr,
        neg_graph_enabled=False, neg_graph_min_overlap=config.NEG_GRAPH_MIN_OVERLAP,
    )
    _, stats_on = run_aflink(
        df, max_gap, max_dist, score_thr,
        neg_graph_enabled=True, neg_graph_min_overlap=config.NEG_GRAPH_MIN_OVERLAP,
    )

    results.append(_check(
        "flag-off stitches the disjoint pair (n_accepted=1)",
        stats_off["n_accepted"] == 1 and stats_off["n_vetoed"] == 0,
    ))
    results.append(_check(
        "flag-on additive: identical stitching, 0 geometric vetoes",
        stats_on["n_accepted"] == stats_off["n_accepted"]
        and stats_on["n_tracks_after"] == stats_off["n_tracks_after"]
        and stats_on["n_vetoed"] == 0,
    ))

    passed = all(results)
    print(f"\n{'ALL PASS' if passed else 'FAILED'} ({sum(results)}/{len(results)})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())

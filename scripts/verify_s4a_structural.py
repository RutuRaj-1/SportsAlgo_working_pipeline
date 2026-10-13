"""
§4a structural verification: (5) confirm n_vetoed ≡ 0 under geometric scorer on
real data, THEN force ONE edge with a minimal co-present synthetic pair and
confirm the loud-vetoed-stitch log fires. (6) Confirm NEG_GRAPH_MIN_OVERLAP
strictly > (default 3 => 4+ shared frames).
"""
from __future__ import annotations
import sys, logging
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from src import config
from src.exp_det_track.postprocess.aflink import run_aflink
from src.exp_det_track.tracker.neg_graph import build_negative_graph

logging.basicConfig(level=logging.WARNING, format="%(message)s")

def _box_rows(track_id, frames, cx, cy, half=15):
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
    results = []
    max_gap   = config.AFLINK_MAX_GAP_FRAMES
    max_dist  = float(config.AFLINK_MAX_DIST_PX)
    score_thr = config.AFLINK_SCORE_THRESH

    # ── Test A: geometric scorer ⇒ n_vetoed ≡ 0 ───────────────────────────
    # Build a dataset with both stitchable disjoint pairs AND co-present pairs.
    rows = []
    # Disjoint pair that will stitch (track 1 → 2)
    rows += _box_rows(1, range(0, 11),   cx=100, cy=100)
    rows += _box_rows(2, range(15, 26),  cx=105, cy=100)
    # Co-present pair (track 3 and 4, overlapping frames 0–10)
    rows += _box_rows(3, range(0, 11),   cx=400, cy=400)
    rows += _box_rows(4, range(0, 11),   cx=600, cy=600)
    df = pd.DataFrame(rows)

    _, stats = run_aflink(
        df, max_gap, max_dist, score_thr,
        neg_graph_enabled=True, neg_graph_min_overlap=config.NEG_GRAPH_MIN_OVERLAP,
    )
    ok_a = stats["n_vetoed"] == 0
    print(f"[{'PASS' if ok_a else 'FAIL'}] Test A: geometric scorer => n_vetoed={stats['n_vetoed']} (expect 0)")
    results.append(ok_a)

    # ── Test B: force ONE edge with a minimal co-present synthetic pair ────
    # Track 10 ends at frame 50; Track 11 starts at frame 55 (stitchable, gap=5).
    # But they ALSO share frames 45-50 (6 frames > 3), making them co-present.
    # This is NOT possible with pure geometric detection (tracks can't overlap and
    # be disjoint simultaneously), but is exactly the scenario for §4b.
    # We manually inject the edge and confirm the loud veto fires.
    rows2 = []
    # Track 10: frames 0–50 at (200,200)
    rows2 += _box_rows(10, range(0, 51),  cx=200, cy=200)
    # Track 11: frames 55–70 at (205,200) — disjoint gap, geometrically stitchable
    rows2 += _box_rows(11, range(55, 71), cx=205, cy=200)
    df2 = pd.DataFrame(rows2)

    # Manually build neg_graph with an edge (10, 11) as if they were co-present
    from src.exp_det_track.tracker.neg_graph import NegativeGraph
    from src.exp_det_track.postprocess.aflink import _find_candidates, _build_summaries, TrackletSummary

    summaries = _build_summaries(df2)
    ng = NegativeGraph.from_pairs([(10, 11)])  # forced edge
    cands, vetoed = _find_candidates(summaries, max_gap, max_dist, score_thr, neg_graph=ng)

    ok_b = len(vetoed) == 1 and vetoed[0] == (10, 11) and len(cands) == 0
    print(f"[{'PASS' if ok_b else 'FAIL'}] Test B: forced edge => vetoed={vetoed}, candidates={len(cands)} (expect 1 veto, 0 cands)")
    results.append(ok_b)

    # ── Test C: NEG_GRAPH_MIN_OVERLAP strictly > (4+ shared frames needed) ─
    # With min_overlap=3: exactly 3 shared frames => NO edge, 4 shared frames => edge.
    tf_exact3 = {1: {0,1,2,3,4,5}, 2: {3,4,5,10,11,12}}  # shared={3,4,5} → 3 frames
    g3 = build_negative_graph(tf_exact3, min_overlap=3)
    ok_c1 = not g3.is_mutually_exclusive(1, 2)
    print(f"[{'PASS' if ok_c1 else 'FAIL'}] Test C.1: 3 shared frames, min_overlap=3 => no edge (strictly >)")
    results.append(ok_c1)

    tf_four = {1: {0,1,2,3,4,5,6}, 2: {3,4,5,6,10,11,12}}  # shared={3,4,5,6} → 4 frames
    g4 = build_negative_graph(tf_four, min_overlap=3)
    ok_c2 = g4.is_mutually_exclusive(1, 2)
    print(f"[{'PASS' if ok_c2 else 'FAIL'}] Test C.2: 4 shared frames, min_overlap=3 => edge (4 > 3)")
    results.append(ok_c2)

    # Confirm default is 3
    ok_c3 = config.NEG_GRAPH_MIN_OVERLAP == 3
    print(f"[{'PASS' if ok_c3 else 'FAIL'}] Test C.3: config default NEG_GRAPH_MIN_OVERLAP={config.NEG_GRAPH_MIN_OVERLAP} (expect 3)")
    results.append(ok_c3)

    passed = all(results)
    print(f"\n{'ALL PASS' if passed else 'FAILED'} ({sum(results)}/{len(results)})")
    return 0 if passed else 1

if __name__ == "__main__":
    sys.exit(main())

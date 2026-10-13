#!/usr/bin/env python
"""Phase-0 I0-2 — Stage-5 tracklet purity + source attribution (swin6).

DISPATCH: docs/data/changes/2026-07-11_session30_DISPATCH_phase0_investigation.md  §I0-2
Substrate: data/experiments/run_swin6_appearance_ON/pipeline. swin6 per-det embeddings (K=6, D=512).

Re-measures Phase-B B1 ("zero mid-track swaps", weak 1-part model) with swin6 — which CAN see impurity
the 1-part model could not. Per Stage-5 tracklet, using swin6 per-DET embeddings, compute an
intra-tracklet appearance-discontinuity and flag tracklets that contain >=2 identities. Then attribute
each impurity to a STAGE and count how many trip a co-present (neg-graph) veto ("hallucinated overlaps").

Impurity criterion (uses the PRODUCTION metric so "different player" means what Stage-6 means):
  * per-det descriptor = L2-normed 6-part swin6 vector + part visibility (a TrackAppearance).
  * best temporal 2-split: for every split point, aggregate the left/right dets with the shipped
    aggregate_track_parts and score with masked_mean_cosine; take the DEEPEST seam (min cosine) whose
    two sides each have >= MIN_SIDE dets. A tracklet is IMPURE when that seam cosine < REID_APP_SIM_FLOOR
    (the same floor that declares two tracklets "different players").
  * secondary diagnostic: min masked cosine between temporally-consecutive dets (single-frame drop).

Attribution (src_det_idx chain -> Stage-3 forward pass track_id):
  * Stage-5 merge : the two seam sides are dominated by DIFFERENT forward-pass track_ids
                    (the merge united two pre-merge tracklets).
  * Stage-3/4 swap: both sides share ONE forward-pass track_id (the forward tracker held a single id
                    across a real appearance break = mid-track detection reassignment).

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/phase0_i02_purity.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import REID_APP_SIM_FLOOR, NEG_GRAPH_MIN_OVERLAP
from src.exp_det_track.postprocess.reid_appearance import (
    aggregate_track_parts, masked_mean_cosine, load_embeddings,
)
from src.exp_det_track.tracker.neg_graph import build_negative_graph

PIPE  = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5    = PIPE / "stage_5_tracks_merged.parquet"
S2B   = PIPE / "stage_2b_embeddings.parquet"
S3    = PIPE / "stage_3_tracks_forward.parquet"
OUT_DIR = _REPO / "data/experiments/phase0_2026-07-11"
FLOOR = REID_APP_SIM_FLOOR

MIN_SIDE = 5     # each seam side must carry >= this many dets for a 2-split to be trustworthy
MIN_DETS = 12    # only test tracklets with enough dets to have a meaningful internal seam


def _per_det_app(emb, vis):
    """Build a single-det TrackAppearance (parts[K,D] L2-normed, vis[K]) for masked_mean_cosine."""
    K = len(vis)
    parts = emb.reshape(K, -1).astype(np.float32).copy()
    n = np.linalg.norm(parts, axis=1, keepdims=True)
    parts = np.where(n > 1e-9, parts / n, parts)
    return (parts, np.clip(vis, 0, 1).astype(np.float32))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("PHASE-0 I0-2 — Stage-5 tracklet purity + attribution (swin6)")
    print("floor=%.4f (== 'different player') | MIN_SIDE=%d | MIN_DETS=%d | neg_min_overlap=%d"
          % (FLOOR, MIN_SIDE, MIN_DETS, NEG_GRAPH_MIN_OVERLAP))
    print("=" * 96)

    s5 = pd.read_parquet(S5)
    emb_by_key = load_embeddings(pd.read_parquet(S2B))
    s3 = pd.read_parquet(S3)
    fwd_by_key = {(int(r.frame_id), int(r.src_det_idx)): int(r.track_id)
                  for r in s3.itertuples(index=False)}

    orig = s5[s5["box_source"] == "original"]
    # neg-graph over Stage-5 co-presence (built regardless of NEG_GRAPH_ENABLED — this is the diagnostic
    # the dispatch asks for: which vetoes an impurity WOULD hallucinate).
    track_frames = {int(t): set(int(f) for f in g["frame_id"]) for t, g in orig.groupby("track_id")}
    neg = build_negative_graph(track_frames, NEG_GRAPH_MIN_OVERLAP)
    neg_degree = Counter()
    for a, b in neg.to_pairs():
        neg_degree[a] += 1; neg_degree[b] += 1

    rows = []
    n_tested = 0
    for tid, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        dets = []   # (frame_id, src_det_idx, app)
        for r in g.itertuples(index=False):
            key = (int(r.frame_id), int(r.src_det_idx))
            ea = emb_by_key.get(key)
            if ea is None:
                continue
            dets.append((int(r.frame_id), int(r.src_det_idx), _per_det_app(ea[0], ea[1])))
        n_emb = len(dets)
        if n_emb < MIN_DETS:
            rows.append(dict(track_id=int(tid), n_dets=int(len(g)), n_emb=n_emb, testable=False,
                             seam_cos=None, consec_min=None, impure=False, attribution=None,
                             n_fwd_ids=None, neg_degree=int(neg_degree.get(int(tid), 0))))
            continue
        n_tested += 1

        apps = [d[2] for d in dets]
        # secondary diagnostic: min masked cosine between temporally-consecutive dets
        consec = [masked_mean_cosine(apps[i], apps[i + 1]) for i in range(len(apps) - 1)]
        consec = [c for c in consec if not np.isnan(c)]
        consec_min = float(min(consec)) if consec else float("nan")

        # primary: deepest temporal 2-split via the shipped aggregate + masked metric
        best_cos = np.inf; best_k = None
        for k in range(MIN_SIDE, n_emb - MIN_SIDE + 1):
            left = apps[:k]; right = apps[k:]
            la = aggregate_track_parts(np.asarray([a[0] for a in left]),
                                       np.asarray([a[1] for a in left]))
            ra = aggregate_track_parts(np.asarray([a[0] for a in right]),
                                       np.asarray([a[1] for a in right]))
            cos = masked_mean_cosine(la, ra)
            if not np.isnan(cos) and cos < best_cos:
                best_cos = cos; best_k = k
        if best_k is None:
            rows.append(dict(track_id=int(tid), n_dets=int(len(g)), n_emb=n_emb, testable=True,
                             seam_cos=None, consec_min=round(consec_min, 4), impure=False,
                             attribution=None, n_fwd_ids=None,
                             neg_degree=int(neg_degree.get(int(tid), 0))))
            continue

        impure = bool(best_cos < FLOOR)
        # attribution: forward-pass ids on each side of the seam
        left_fwd = Counter(fwd_by_key.get((dets[i][0], dets[i][1]), -1) for i in range(best_k))
        right_fwd = Counter(fwd_by_key.get((dets[i][0], dets[i][1]), -1) for i in range(best_k, n_emb))
        all_fwd = set(k for k in (set(left_fwd) | set(right_fwd)) if k >= 0)
        dom_left = left_fwd.most_common(1)[0][0] if left_fwd else -1
        dom_right = right_fwd.most_common(1)[0][0] if right_fwd else -1
        if impure:
            attribution = "stage5_merge" if dom_left != dom_right else "stage3_4_swap"
        else:
            attribution = None
        rows.append(dict(
            track_id=int(tid), n_dets=int(len(g)), n_emb=n_emb, testable=True,
            seam_cos=round(float(best_cos), 4), seam_k=int(best_k),
            consec_min=round(consec_min, 4), impure=impure, attribution=attribution,
            n_fwd_ids=len(all_fwd), dom_left_fwd=int(dom_left), dom_right_fwd=int(dom_right),
            neg_degree=int(neg_degree.get(int(tid), 0)),
        ))

    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "i02_tracklet_purity.parquet", index=False)

    imp = df[df.impure]
    n_s5 = int((imp.attribution == "stage5_merge").sum())
    n_s34 = int((imp.attribution == "stage3_4_swap").sum())
    hallu = imp[imp.neg_degree > 0]
    print("\ntracklets: total=%d  testable(n_emb>=%d)=%d  IMPURE(seam_cos<floor)=%d"
          % (len(df), MIN_DETS, n_tested, len(imp)))
    print("  attribution: Stage-5 merge (united 2 fwd ids) = %d | Stage-3/4 swap (1 fwd id) = %d"
          % (n_s5, n_s34))
    print("  impure tracklets tripping a co-present neg-graph veto (HALLUCINATED OVERLAPS) = %d"
          % len(hallu))

    print("\n--- seam-cosine distribution over testable tracklets (lower => deeper identity seam) ---")
    tst = df[df.testable & df.seam_cos.notna()]
    if len(tst):
        q = tst.seam_cos.quantile([0.0, 0.1, 0.25, 0.5, 0.75]).round(4).to_dict()
        print("  seam_cos: min=%.4f p10=%.4f p25=%.4f p50=%.4f p75=%.4f (floor=%.4f)"
              % (q[0.0], q[0.1], q[0.25], q[0.5], q[0.75], FLOOR))
        print("  count seam_cos<floor=%d  |  <0.85=%d  |  <0.80=%d"
              % (int((tst.seam_cos < FLOOR).sum()), int((tst.seam_cos < 0.85).sum()),
                 int((tst.seam_cos < 0.80).sum())))

    def _examples(sub, n=5):
        return sub.sort_values("seam_cos").head(n)[
            ["track_id", "n_emb", "seam_cos", "consec_min", "n_fwd_ids",
             "dom_left_fwd", "dom_right_fwd", "neg_degree"]].to_dict("records")

    print("\n--- example IMPURE tracklets — Stage-5 merge (attribute to merge uniting 2 fwd ids) ---")
    for e in _examples(imp[imp.attribution == "stage5_merge"]):
        print("   ", e)
    print("--- example IMPURE tracklets — Stage-3/4 mid-track swap (1 fwd id across the seam) ---")
    for e in _examples(imp[imp.attribution == "stage3_4_swap"]):
        print("   ", e)
    print("--- example HALLUCINATED-OVERLAP tracklets (impure AND neg-graph degree>0) ---")
    for e in _examples(hallu):
        print("   ", e)

    summary = {
        "substrate": "run_swin6_appearance_ON", "floor": FLOOR,
        "min_side": MIN_SIDE, "min_dets": MIN_DETS,
        "n_tracklets": int(len(df)), "n_testable": int(n_tested),
        "n_impure": int(len(imp)),
        "n_impure_stage5_merge": n_s5, "n_impure_stage3_4_swap": n_s34,
        "n_hallucinated_overlap_tracklets": int(len(hallu)),
        "seam_cos_p50_testable": (float(tst.seam_cos.median()) if len(tst) else None),
        "example_stage5_merge": [int(x) for x in imp[imp.attribution == "stage5_merge"]
                                 .sort_values("seam_cos").track_id.head(5)],
        "example_stage3_4_swap": [int(x) for x in imp[imp.attribution == "stage3_4_swap"]
                                  .sort_values("seam_cos").track_id.head(5)],
        "example_hallucinated": [int(x) for x in hallu.sort_values("seam_cos").track_id.head(5)],
    }
    (OUT_DIR / "i02_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[i02] wrote i02_tracklet_purity.parquet , i02_summary.json")
    print("=" * 96)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""P2 — DECOMPOSE THE 57: for every pair of FINAL clusters, name the ONE gate that blocks their merge.

WHY: the whole Phase-2 campaign fired levers at 4.071 with NO decomposition of what composes it. Every
lever was a GUESS at a cause (and the guesses predate Job 0); 5 of 6 were duds. This measures WHY the
partition is 57 and not 14, so the next (expensive) step -- CAMELTrack / #8 retrain / F1 world-coords --
is chosen by evidence instead of intuition.

NO GROUND TRUTH IS USED OR NEEDED. The owner labels are bound to the run_test1_base partition, not this
run, so they cannot label these clusters. Instead this is a STRUCTURAL audit of the shipped gates: for
each cluster pair it reports which gate stands between them, using the SHIPPED metric + neg-graph
(imported, never re-implemented). It says "here is what blocks each merge", NOT "these two are the same
player" -- that distinction is the point, and every bucket below is a BLOCKER, not a verdict.

BUCKETS (evaluated in the order the pipeline itself applies them; first hit wins):
  CO_PRESENT     -- overlap > NEG_GRAPH_MIN_OVERLAP => HARD cannot-link. Different players by
                    construction. NOT fragmentation; this is the partition being CORRECT.
  NO_DESCRIPTOR  -- appearance abstains (no descriptor one/both sides). The class Part-A/Lever-2 exist
                    for. Job 0: 44.8% of endpoint boxes are below h=96, so this is expected to be large.
  BELOW_FLOOR    -- cos < REID_APP_SIM_FLOOR. Appearance says NOT the same player. If these are truly
                    different players, they are NOT fragments and 57 is closer to correct than it looks.
  MARGINAL_BAND  -- REID_APP_SIM_FLOOR <= cos < MULTICUT_FLOOR. Fragments we CHOOSE not to merge: the 4
                    owner-labelled DIFF pairs live at 0.92-0.94, which is exactly why MULTICUT_FLOOR is
                    0.95. **Un-fixable by any lever at AUC 0.9645 -- only the #8 retrain separates these.**
  MERGEABLE      -- cos >= MULTICUT_FLOOR, not co-present, and STILL not merged => a real connector MISS
                    (the multicut should have taken it). Any count here is a live bug/lever.
"""
from __future__ import annotations
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path.cwd())); sys.stdout.reconfigure(encoding="utf-8")
from src.config import (REID_APP_SIM_FLOOR, MULTICUT_FLOOR, NEG_GRAPH_MIN_OVERLAP,
                        AFLINK_MAX_GAP_FRAMES, REID_APP_UNMASKED_FLOOR)
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_cosine_with_unmasked_fallback)

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/experiments/recon_4071/pipeline")
TP = 14

s9 = pd.read_parquet(RUN / "stage_9_final.parquet")
emb = load_embeddings(pd.read_parquet(RUN / "stage_2b_embeddings.parquet"))
orig = s9[s9.box_source == "original"]
app, _ = build_track_appearance(orig, emb, log=None)

frames = {int(t): set(int(f) for f in g.frame_id) for t, g in orig.groupby("track_id")}
ids = sorted(frames)
print(f"\nDECOMPOSE THE {len(ids)}  ({RUN})   frags={len(ids)/TP:.3f}")
print(f"gates: sim_floor={REID_APP_SIM_FLOOR}  multicut_floor={MULTICUT_FLOOR}  "
      f"copresent_overlap>{NEG_GRAPH_MIN_OVERLAP}  n_with_app={sum(1 for i in ids if app.get(i) is not None)}/{len(ids)}")

rows, buckets = [], Counter()
for a, b in combinations(ids, 2):
    fa, fb = frames[a], frames[b]
    ov = len(fa & fb)
    cos, mode = masked_cosine_with_unmasked_fallback(app.get(a), app.get(b))
    if ov > NEG_GRAPH_MIN_OVERLAP:      bucket = "CO_PRESENT"
    elif mode == "abstain":             bucket = "NO_DESCRIPTOR"
    elif cos < REID_APP_SIM_FLOOR:      bucket = "BELOW_FLOOR"
    elif cos < MULTICUT_FLOOR:          bucket = "MARGINAL_BAND"
    else:                               bucket = "MERGEABLE"
    buckets[bucket] += 1
    gap = 0 if ov else (max(min(fb) - max(fa), min(fa) - max(fb), 0))
    rows.append(dict(a=a, b=b, bucket=bucket, cos=cos, mode=mode, overlap=ov, gap=gap))

d = pd.DataFrame(rows)
tot = len(d)
print(f"\nALL {tot} cluster PAIRS by blocking gate:")
print("%-16s %7s %8s   %s" % ("bucket", "pairs", "%", "meaning"))
print("-" * 78)
mean = {"CO_PRESENT": "hard cannot-link -> CORRECTLY separate (not fragmentation)",
        "NO_DESCRIPTOR": "appearance abstains -> Part-A/Lever-2 class",
        "BELOW_FLOOR": "appearance says DIFFERENT -> likely correctly separate",
        "MARGINAL_BAND": "0.92-0.94 -> FENCED BY CHOICE; needs #8 retrain",
        "MERGEABLE": "cos>=floor, not co-present -> CONNECTOR MISS (a live bug)"}
for k in ["CO_PRESENT", "NO_DESCRIPTOR", "BELOW_FLOOR", "MARGINAL_BAND", "MERGEABLE"]:
    print("%-16s %7d %7.1f%%   %s" % (k, buckets[k], 100 * buckets[k] / tot, mean[k]))

# The pairs that MATTER are the plausible-same ones: not co-present, and appearance does not reject.
cand = d[d.bucket.isin(["MARGINAL_BAND", "MERGEABLE", "NO_DESCRIPTOR"])]
print(f"\nPLAUSIBLE-SAME pairs (not co-present, appearance does not reject): {len(cand)}")
for k in ["MERGEABLE", "MARGINAL_BAND", "NO_DESCRIPTOR"]:
    sub = cand[cand.bucket == k]
    ing = sub[sub.gap <= AFLINK_MAX_GAP_FRAMES]
    print(f"  {k:14s} {len(sub):4d}   of which gap<={AFLINK_MAX_GAP_FRAMES}f: {len(ing)}")

print("\nMERGEABLE pairs (cos >= %.2f, not co-present, NOT merged) — each is a live connector miss:" % MULTICUT_FLOOR)
m = d[d.bucket == "MERGEABLE"].sort_values("cos", ascending=False)
if m.empty:
    print("  NONE — the connector took every high-confidence merge available. The remaining 57 are NOT")
    print("  reachable by better connecting: they are co-present, descriptor-less, or below the floor.")
else:
    for r in m.head(15).itertuples(index=False):
        print(f"  ({r.a:>6},{r.b:>6})  cos={r.cos:.4f} [{r.mode}]  overlap={r.overlap}  gap={r.gap}")

print("\nHOW TO READ THIS — it routes the next (expensive) step:")
print("  MERGEABLE > 0            -> a live connector bug/lever. Cheapest possible win. Fix first.")
print("  MARGINAL_BAND dominates  -> the AUC 0.9645 ceiling. NO lever can fix it; #8 retrain is the ONLY path.")
print("  NO_DESCRIPTOR dominates  -> an availability problem, NOT a quality one (Job 1 already showed")
print("                              lowering MIN_BBOX_H does NOT recover it) -> CAMELTrack / F1 world-coords.")
print("  CO_PRESENT/BELOW_FLOOR   -> those clusters are CORRECTLY separate; 4.071 is closer to right than")
print("                              it looks, and the true addressable ceiling is well under 57.")
d.to_csv("decompose_57_pairs.csv", index=False)
print(f"\nwrote decompose_57_pairs.csv ({tot} pairs)")

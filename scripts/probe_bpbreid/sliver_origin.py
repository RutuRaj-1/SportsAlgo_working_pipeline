#!/usr/bin/env python
"""Per-sliver ORIGIN diagnostic: at each sliver's BIRTH, what was next to it? Read-only, torch-free.

WHY THIS AND NOT THE PAIRWISE AUDIT: the pairwise version asked "which cluster PAIRS are near each other"
and answered a question nobody had -- the genuine death->respawn pairs have ALREADY been merged by AFLink,
so only far-apart leftovers survive to be counted. This asks the OWNER'S question directly, per sliver:
**at the frame this sliver was born, what was around it?** That maps 1:1 onto the observed classes.

For each sliver (an ORIGINAL-box track shorter than MIN_LEN), at its FIRST frame f0:
  A) NEAREST ALIVE track -- a track holding a box at f0. Close => the sliver is a DUPLICATE/SPLIT of a
     player who is ALREADY being tracked (NMS miss, or an occlusion split that spawned a second id).
     These are NOT absorbable by a connector: the parent never died, so there is no stitch to make --
     the fix is upstream (NMS / tracker lifecycle).
  B) NEAREST RECENTLY-DEAD track -- last seen in [f0-LOOKBACK, f0-1]. Close => a genuine RESPAWN
     (occlusion-death / pan-death -> new id). **These ARE the absorbable ones.**
  Neither close => ORPHAN/GHOST (detector FP or an edge-truncated box with no parent at all).

Distances are raw pixels at f0. Cross-check drift with `drift_at_gap` = 33px*(gap/60) -- the measured
ORB-GMC drift. Drift only explains a refusal when dist is of ORDER the drift, NOT merely above the gate.
NO VERDICT IS PRINTED -- read the table.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path.cwd())); sys.stdout.reconfigure(encoding="utf-8")
from src.config import AFLINK_MAX_DIST_PX, AFLINK_MAX_GAP_FRAMES

RUN      = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/experiments/recon_4071/pipeline")
MIN_LEN  = int(sys.argv[2]) if len(sys.argv) > 2 else 60
LOOKBACK = AFLINK_MAX_GAP_FRAMES
DRIFT60  = 33.0

s9 = pd.read_parquet(RUN / "stage_9_final.parquet")
orig = s9[s9.box_source == "original"]
cent, first, last, frames = {}, {}, {}, {}
for t, g in orig.groupby("track_id"):
    g = g.sort_values("frame_id"); t = int(t)
    first[t], last[t] = int(g.frame_id.iloc[0]), int(g.frame_id.iloc[-1])
    frames[t] = set(int(f) for f in g.frame_id)
    for r in g.itertuples(index=False):
        cent[(t, int(r.frame_id))] = np.array([(r.x1+r.x2)/2.0, (r.y1+r.y2)/2.0])

lens = {t: len(f) for t, f in frames.items()}
slivers = sorted([t for t, L in lens.items() if L < MIN_LEN], key=lambda t: first[t])
rows = []
for s in slivers:
    f0, c0 = first[s], cent[(s, first[s])]
    alive = [(float(np.linalg.norm(c0 - cent[(t, f0)])), t)
             for t in frames if t != s and f0 in frames[t]]
    dead = [(float(np.linalg.norm(c0 - cent[(t, last[t])])), t, f0 - last[t])
            for t in frames if t != s and f0 - LOOKBACK <= last[t] < f0]
    a = min(alive) if alive else (np.nan, -1)
    dmin = min(dead) if dead else (np.nan, -1, -1)
    rows.append(dict(sliver=s, length=lens[s], birth=f0,
                     alive_d=a[0], alive_id=a[1],
                     dead_d=dmin[0], dead_id=dmin[1], dead_gap=dmin[2],
                     n_alive=len(alive)))
d = pd.DataFrame(rows)
d["drift_at_gap"] = DRIFT60 * (d.dead_gap.clip(lower=0) / 60.0)

print(f"\nPER-SLIVER ORIGIN   ({RUN})   slivers <{MIN_LEN}f: {len(d)}   gate={AFLINK_MAX_DIST_PX}px  lookback={LOOKBACK}f\n")
print("%7s %6s %6s | %9s %7s | %8s %6s %6s %9s" % (
    "sliver","len","birth","alive_d","n_alive","dead_d","d_gap","dead_id","drift@gap"))
print("-"*82)
for r in d.itertuples(index=False):
    f = lambda v: "     -" if (isinstance(v,float) and np.isnan(v)) else (f"{v:6.0f}" if isinstance(v,float) else f"{v:6d}")
    print("%7d %6d %6d | %9s %7d | %8s %6s %6s %9s" % (
        r.sliver, r.length, r.birth, f(r.alive_d), r.n_alive,
        f(r.dead_d), f(float(r.dead_gap)) if r.dead_gap>=0 else "     -",
        f(float(r.dead_id)) if r.dead_id>=0 else "     -", f(r.drift_at_gap)))

print("\nSUMMARY")
near_alive = d[d.alive_d <= 50]
near_dead  = d[d.dead_d <= AFLINK_MAX_DIST_PX]
orphan     = d[(~(d.alive_d <= 50)) & (~(d.dead_d <= AFLINK_MAX_DIST_PX))]
print(f"  A) DUPLICATE/SPLIT  nearest ALIVE track <=50px          : {len(near_alive):3d} / {len(d)}"
      f"   -> parent never died; NOT connector-absorbable (NMS / lifecycle)")
print(f"  B) RESPAWN          nearest RECENTLY-DEAD <={AFLINK_MAX_DIST_PX}px       : {len(near_dead):3d} / {len(d)}"
      f"   -> ABSORBABLE (a real stitch AFLink missed)")
print(f"  C) ORPHAN/GHOST     neither                             : {len(orphan):3d} / {len(d)}"
      f"   -> detector FP / edge-truncation")
print(f"\n  alive_d: median={d.alive_d.median():.0f}px   dead_d: median={d.dead_d.median():.0f}px")
if len(near_dead):
    nd = near_dead
    print(f"  of the {len(nd)} RESPAWN candidates: dist median={nd.dead_d.median():.0f}px  "
          f"gap median={nd.dead_gap.median():.0f}f  drift@gap median={nd.drift_at_gap.median():.0f}px")
    print("  -> these were INSIDE the gate and refused anyway => connector-side blocker, not drift.")
d.to_csv("sliver_origin.csv", index=False)
print(f"\nwrote sliver_origin.csv")

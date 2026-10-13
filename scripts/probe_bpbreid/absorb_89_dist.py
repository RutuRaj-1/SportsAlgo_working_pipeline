#!/usr/bin/env python
"""§5.0 — WHY did AFLink refuse the 89 adjacent sliver pairs? Measure the endpoint distance. Read-only.

THE QUESTION: decompose_57 found 89 cluster pairs that are NO_DESCRIPTOR, non-overlapping, gap<=60f with a
MEDIAN GAP OF 0 -- temporally ADJACENT (one track ends, the next begins). That is the owner-observed
occlusion-death / camera-pan-death -> respawn pattern. They sit INSIDE AFLINK_MAX_GAP_FRAMES=60, so AFLink
saw them and refused them. WHY?

  dist > AFLINK_MAX_DIST_PX at gap~0  -> the DISTANCE GATE refused them. At gap~0 a real player cannot have
                                        moved far, so a large dist means the BOX MOVED WITHOUT THE PLAYER =
                                        camera-pan drift (measured 33px @ 60f). => homography is the whole
                                        ballgame; absorption and the homography lead are ONE job.
  dist <= AFLINK_MAX_DIST_PX          -> the pair was ELIGIBLE and refused ANYWAY => the blocker is NOT drift
                                        but the connector itself (greedy 1:1 assignment / score_thresh /
                                        min-hits / spawn rule) => a much CHEAPER fix, and the connector is
                                        not innocent after all.

Distance = centroid of the earlier track's LAST original box  ->  centroid of the later track's FIRST
original box (raw pixels, which is what AFLINK_MAX_DIST_PX gates on).
"""
from __future__ import annotations
import sys
from itertools import combinations
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path.cwd())); sys.stdout.reconfigure(encoding="utf-8")
from src.config import (AFLINK_MAX_DIST_PX, AFLINK_MAX_GAP_FRAMES, NEG_GRAPH_MIN_OVERLAP)
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_cosine_with_unmasked_fallback)

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/experiments/recon_4071/pipeline")
s9 = pd.read_parquet(RUN / "stage_9_final.parquet")
orig = s9[s9.box_source == "original"]
emb = load_embeddings(pd.read_parquet(RUN / "stage_2b_embeddings.parquet"))
app, _ = build_track_appearance(orig, emb, log=None)

cent, frames, first, last = {}, {}, {}, {}
for t, g in orig.groupby("track_id"):
    g = g.sort_values("frame_id")
    t = int(t); frames[t] = set(int(f) for f in g.frame_id)
    first[t], last[t] = int(g.frame_id.iloc[0]), int(g.frame_id.iloc[-1])
    for r in g.itertuples(index=False):
        cent[(t, int(r.frame_id))] = ((r.x1 + r.x2) / 2.0, (r.y1 + r.y2) / 2.0)

rows = []
for a, b in combinations(sorted(frames), 2):
    if frames[a] & frames[b]:
        continue
    cos, mode = masked_cosine_with_unmasked_fallback(app.get(a), app.get(b))
    if mode != "abstain":
        continue                                   # NO_DESCRIPTOR class only
    x, y = (a, b) if last[a] <= first[b] else (b, a)
    gap = first[y] - last[x]
    if not (0 <= gap <= AFLINK_MAX_GAP_FRAMES):
        continue
    p, q = cent[(x, last[x])], cent[(y, first[y])]
    rows.append(dict(tail=x, head=y, gap=gap, dist=float(np.hypot(p[0]-q[0], p[1]-q[1])),
                     tail_len=len(frames[x]), head_len=len(frames[y])))

d = pd.DataFrame(rows)
n = len(d)
print(f"\n§5.0 — WHY WERE THE ADJACENT SLIVER PAIRS REFUSED?   ({RUN})")
print(f"pairs: NO_DESCRIPTOR, non-overlapping, 0 <= gap <= {AFLINK_MAX_GAP_FRAMES}   n={n}")
print(f"gate:  AFLINK_MAX_DIST_PX = {AFLINK_MAX_DIST_PX}\n")
print("gap:  median=%.0f  mean=%.1f  max=%d   (gap==0: %d pairs)" % (
    d.gap.median(), d.gap.mean(), d.gap.max(), int((d.gap == 0).sum())))
print("dist: median=%.1fpx  mean=%.1f  p25=%.1f  p75=%.1f  max=%.0f" % (
    d.dist.median(), d.dist.mean(), d.dist.quantile(.25), d.dist.quantile(.75), d.dist.max()))

over = d[d.dist > AFLINK_MAX_DIST_PX]; under = d[d.dist <= AFLINK_MAX_DIST_PX]
print(f"\n  dist >  {AFLINK_MAX_DIST_PX}px  (distance gate REFUSED): {len(over):3d} / {n}  = {100*len(over)/max(n,1):.1f}%")
print(f"  dist <= {AFLINK_MAX_DIST_PX}px  (ELIGIBLE, refused anyway): {len(under):3d} / {n}  = {100*len(under)/max(n,1):.1f}%")

z = d[d.gap == 0]
if len(z):
    zo = z[z.dist > AFLINK_MAX_DIST_PX]
    print(f"\n  AT gap==0 (adjacent -- a real player CANNOT have moved far):")
    print(f"    dist median = {z.dist.median():.1f}px   >{AFLINK_MAX_DIST_PX}px: {len(zo)}/{len(z)} = {100*len(zo)/len(z):.1f}%")

print("\nclosest ELIGIBLE pairs (dist <= gate) — these were refused by the CONNECTOR, not by distance:")
for r in under.sort_values("dist").head(10).itertuples(index=False):
    print(f"  {r.tail:>6} -> {r.head:<6}  gap={r.gap:>3}f  dist={r.dist:6.1f}px   lens {r.tail_len}/{r.head_len}")

# --- READ THE NUMBERS. This tool deliberately prints NO verdict. -------------------------------------
# 2026-07-17: it originally auto-concluded "DRIFT CONFIRMED" whenever >50% exceeded the gate. That rule was
# WRONG and it fired: it reported drift at a median 612px separation while ORB-GMC drift is 33px @ 60f
# (~19px at these pairs' median 34f gap) -- THIRTY TIMES smaller. A distance that large means the pairs are
# simply FAR APART = different players, correctly refused. The heuristic confirmed the hypothesis its author
# was hoping for. Removed: compare `dist` against the DRIFT MAGNITUDE at the pair's own gap, not against the
# gate. Drift can only explain a refusal when dist is of ORDER ~33px*(gap/60) -- a few tens of px.
_drift60 = 33.0   # measured ORB-GMC drift @ 60f (config: AFLINK_APP_STAB_GATE_PX note)
d["drift_at_gap"] = _drift60 * (d.gap / 60.0)
d["dist_over_drift"] = d.dist / d.drift_at_gap.replace(0, np.nan)
print("\nSCALE CHECK — is drift even a plausible explanation for these refusals?")
print("  expected ORB-GMC drift at this gap: median %.1fpx   |   measured dist: median %.1fpx"
      % (d.drift_at_gap.median(), d.dist.median()))
print("  dist / drift: median %.0fx  (drift is only plausible when this is ~1x)"
      % d.dist_over_drift.median())
print("  pairs where dist is within 3x of drift (drift PLAUSIBLE): %d / %d"
      % (int((d.dist_over_drift <= 3).sum()), n))
d.to_csv("absorb_89_dist.csv", index=False)
print(f"\nwrote absorb_89_dist.csv ({n} pairs)")

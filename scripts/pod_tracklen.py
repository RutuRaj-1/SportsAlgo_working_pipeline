#!/usr/bin/env python
"""Tracklet length + DENSITY distribution. Read-only. Detects garbage merges that frags/player hides.

    python scripts/pod_tracklen.py p2_base aflink_120

WHY DENSITY IS THE GARBAGE DETECTOR: frags/player only counts clusters, so it CANNOT tell a good merge
from a bad one -- gluing two distant fragments improves frags exactly as much as a correct stitch. But a
glued track leaves a fingerprint: a large temporal SPAN holding few FRAMES.
    span    = last_frame - first_frame + 1     (how long the track claims to exist)
    n_frames= actual ORIGINAL detections        (how often it was really seen)
    density = n_frames / span                   (1.0 = seen every frame it spans)
A real track is dense (~1.0, minus occlusion gaps). A track glued across a 120f gap is SPARSE -- it
claims a long span while being absent for most of it. **Falling median density = the window is buying
frags with garbage.** Backfill rows are EXCLUDED (they are synthetic and would mask the gap).
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np, pandas as pd

RUNS = sys.argv[1:] or ["recon_4071"]
TP = 14

def stats(run: str):
    p = Path("data/experiments") / run / "pipeline" / "stage_9_final.parquet"
    if not p.exists():
        print(f"{run:<14} MISSING {p}"); return None
    df = pd.read_parquet(p)
    orig = df[df.box_source == "original"] if "box_source" in df else df
    g = orig.groupby("track_id").frame_id
    n = g.count(); span = g.max() - g.min() + 1
    dens = (n / span).replace([np.inf, -np.inf], np.nan).dropna()
    return dict(run=run, n_tracks=orig.track_id.nunique(), frags=orig.track_id.nunique()/TP,
                len_med=int(n.median()), len_mean=n.mean(), len_min=int(n.min()), len_max=int(n.max()),
                dens_med=dens.median(), dens_p25=dens.quantile(.25), dens_min=dens.min(),
                sparse=int((dens < 0.5).sum()), tiny=int((n <= 5).sum()),
                rows_in_tiny=int(n[n <= 5].sum()), rows=len(orig), n=n, dens=dens)

res = [r for r in (stats(r) for r in RUNS) if r]
print("\n%-14s %7s %7s | %7s %8s %7s %7s | %8s %8s | %6s %5s" % (
    "run","tracks","frags","len_med","len_mean","len_min","len_max","dens_med","dens_p25","sparse","tiny"))
print("-"*110)
for r in res:
    print("%-14s %7d %7.3f | %7d %8.1f %7d %7d | %8.3f %8.3f | %6d %5d" % (
        r["run"], r["n_tracks"], r["frags"], r["len_med"], r["len_mean"], r["len_min"], r["len_max"],
        r["dens_med"], r["dens_p25"], r["sparse"], r["tiny"]))
print("\nsparse = tracks with density < 0.5 (absent for >half the span they claim) -> GLUE SUSPECTS")
print("tiny   = tracks with <= 5 original detections -> slivers")

for r in res:
    b = [0,1,5,15,30,60,150,300,99999]
    h = np.histogram(r["n"], bins=b)[0]
    print(f"\n{r['run']}  track-length hist [1, 2-5, 6-15, 16-30, 31-60, 61-150, 151-300, 300+]:")
    print("   ", h.tolist(), f"   rows in <=5f tracks: {r['rows_in_tiny']}/{r['rows']} = {100*r['rows_in_tiny']/r['rows']:.1f}%")
    d = r["dens"]
    print(f"    density: <0.25:{int((d<0.25).sum())}  0.25-0.5:{int(((d>=0.25)&(d<0.5)).sum())}  "
          f"0.5-0.9:{int(((d>=0.5)&(d<0.9)).sum())}  >=0.9:{int((d>=0.9).sum())}")

if len(res) > 1:
    a, b = res[0], res[-1]
    print(f"\nDELTA  {a['run']} -> {b['run']}:")
    print(f"  tracks   {a['n_tracks']:>4} -> {b['n_tracks']:<4}  ({b['frags']-a['frags']:+.3f} frags)")
    print(f"  len_med  {a['len_med']:>4} -> {b['len_med']:<4}   dens_med {a['dens_med']:.3f} -> {b['dens_med']:.3f} ({b['dens_med']-a['dens_med']:+.3f})")
    print(f"  sparse   {a['sparse']:>4} -> {b['sparse']:<4}   tiny {a['tiny']} -> {b['tiny']}")
    print("\nVERDICT RULE:")
    print("  frags DOWN + dens_med FLAT/UP + sparse FLAT  -> REAL merges. Ship it.")
    print("  frags DOWN + dens_med DOWN  or  sparse UP    -> GARBAGE: bought frags by gluing distant")
    print("                                                  fragments. REJECT regardless of frags.")

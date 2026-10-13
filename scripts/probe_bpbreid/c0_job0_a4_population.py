#!/usr/bin/env python
"""JOB 0 / C0 — settle the crop-gate calibration contradiction on A4's ACTUAL population.

THE CONTRADICTION (FINDINGS §28 ISSUE, P1, open): A1 / the gate smoke = 2.8-9.4% multi-person on embed
inputs; A4 = 54.7% contamination (IoU>0.10), 39.0% heavy (IoU>0.30), 7.5% sliver. Phase-1's first pass
settled the DEFINITIONAL half (A4's numbers do NOT reproduce on the average population -> it is a POPULATION
effect) but its FRAG proxy was degenerate (97% of dets) and could not isolate A4's sample.

A4's POPULATION, read from a4_labelling_sampler.py (not guessed):
  pairs = data/experiments/audit_2026-07-06/a3_gap_distribution_near.csv, filtered to near & gap>240 & test1
  crops = the pair ENDPOINTS: the tail's LAST frame (a_id, a_f1) and the head's FIRST frame (b_id, b_f0)
  boxes = run_test1_base stage_5_tracks_merged.parquet, box_source=="original"

WHY ENDPOINTS ARE THE HYPOTHESIS: a tracklet ENDS where the tracker lost it, and it loses tracks at
occlusion/contact. So endpoint boxes should be far more contaminated than a random box. If that holds, the
5-6x gap is neither a bug nor a definitional artifact -- it is real, and the gate is calibrated on the wrong
population (the average) for the job it is being asked to do (fix fragmentation, which lives at endpoints).
"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd())); sys.stdout.reconfigure(encoding="utf-8")
from src.config import (REID_CROP_GATE_IOU_THRESH, REID_CROP_GATE_CONTAINMENT_THRESH, REID_MIN_BBOX_H)

PAIRS = Path("data/experiments/audit_2026-07-06/a3_gap_distribution_near.csv")
BOXES = Path("data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline/stage_5_tracks_merged.parquet")

def iou(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0.,x2-x1)*max(0.,y2-y1); ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.
def cont(a, b):
    x1=max(a[0],b[0]); y1=max(a[1],b[1]); x2=min(a[2],b[2]); y2=min(a[3],b[3])
    inter=max(0.,x2-x1)*max(0.,y2-y1); m=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
    return inter/m if m>0 else 0.

df = pd.read_parquet(BOXES); df = df[df.box_source=="original"]
p = pd.read_csv(PAIRS); p = p[(p["near"]==True) & (p["gap"]>240) & (p["clip"]=="run_test1_base")]

# every box, indexed by frame (neighbours) and by (track,frame) (lookup)
by_frame = defaultdict(list); box_at = {}
for r in df.itertuples(index=False):
    b=(float(r.x1),float(r.y1),float(r.x2),float(r.y2))
    by_frame[int(r.frame_id)].append((int(r.track_id), b)); box_at[(int(r.track_id),int(r.frame_id))]=b

# A4's population: the pair ENDPOINTS
endpoints=set()
for r in p.itertuples(index=False):
    endpoints.add((int(r.a_id), int(r.a_f1)))   # tail's last frame
    endpoints.add((int(r.b_id), int(r.b_f0)))   # head's first frame
endpoints={k for k in endpoints if k in box_at}

def measure(keys, label):
    gm=aa=ah=sl=0; n=0
    for (tid,fid) in keys:
        b=box_at.get((tid,fid))
        if b is None: continue
        n+=1
        if (b[3]-b[1]) < REID_MIN_BBOX_H: sl+=1
        i_max=c_max=0.
        for (otid,ob) in by_frame[fid]:
            if otid==tid: continue
            i_max=max(i_max,iou(b,ob)); c_max=max(c_max,cont(b,ob))
        if i_max>=REID_CROP_GATE_IOU_THRESH or c_max>=REID_CROP_GATE_CONTAINMENT_THRESH: gm+=1
        if i_max>0.10: aa+=1
        if i_max>0.30: ah+=1
    f=lambda x: 100.*x/max(n,1)
    print("%-26s %7d | %9.1f%% %9.1f%% %9.1f%% %8.1f%%" % (label, n, f(gm), f(aa), f(ah), f(sl)))
    return n, f(gm), f(aa), f(ah), f(sl)

print(f"\nJOB 0 / C0 — crop-gate calibration on A4's ACTUAL population")
print(f"gate: iou>={REID_CROP_GATE_IOU_THRESH} OR containment>={REID_CROP_GATE_CONTAINMENT_THRESH} | sliver: h<{REID_MIN_BBOX_H}")
print(f">240f near pairs (test1): {len(p)}   -> distinct endpoint boxes: {len(endpoints)}\n")
print("%-26s %7s | %10s %10s %10s %9s" % ("population","n","gate_multi","a4_any",'a4_heavy','sliver'))
print("-"*80)
allk=[(int(r.track_id),int(r.frame_id)) for r in df.itertuples(index=False)]
n_all,gm_all,aa_all,ah_all,sl_all = measure(allk, "ALL dets (avg population)")
n_ep,gm_ep,aa_ep,ah_ep,sl_ep     = measure(sorted(endpoints), "A4 >240f near ENDPOINTS")
print("\nA4 REPORTED (60 owner-sampled boxes):        %9s %9s %9s %8s" % ("-","54.7%","39.0%","7.5%"))
print("\nVERDICT")
print(f"  reproduces A4?      a4_any {aa_ep:.1f}% vs A4's 54.7% | a4_heavy {ah_ep:.1f}% vs 39.0% | sliver {sl_ep:.1f}% vs 7.5%")
print(f"  population effect?  gate_multi ALL={gm_all:.1f}% -> ENDPOINTS={gm_ep:.1f}%  ({gm_ep/max(gm_all,1e-9):.2f}x)")
print(f"  gate catch on A4 population: {100.*sum(1 for k in endpoints if True)/max(len(endpoints),1):.0f}% eval'd; "
      f"of a4_any boxes the gate flags -> see below")
# catch rate of a4_any on endpoints
c=t=0
for (tid,fid) in endpoints:
    b=box_at[(tid,fid)]; i_max=c_max=0.
    for (otid,ob) in by_frame[fid]:
        if otid==tid: continue
        i_max=max(i_max,iou(b,ob)); c_max=max(c_max,cont(b,ob))
    if i_max>0.10:
        t+=1
        if i_max>=REID_CROP_GATE_IOU_THRESH or c_max>=REID_CROP_GATE_CONTAINMENT_THRESH: c+=1
print(f"  CATCH RATE: gate flags {c}/{t} = {100.*c/max(t,1):.1f}% of the a4_any-contaminated endpoint boxes")
print("\n  (a4_heavy catch is TAUTOLOGICAL - IoU>0.30 subset of gate's IoU>=0.30 - and is NOT reported.)")

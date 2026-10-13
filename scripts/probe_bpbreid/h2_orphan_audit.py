#!/usr/bin/env python
"""H2 orphan-count audit (read-only). Buckets stage-5 backward orphans (track_id>=ORPHAN_ID_START)
by WHY they failed to merge, replicating stage_5_merge_tracks eligibility (overlap_ratio>=0.3 then
mean_iou>=0.25). Self-contained on stage_5_tracks_merged.parquet. Prints compact summary."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd

ORPHAN_ID_START = 200_001                 # stage_5_merge_tracks.py:36
MERGE_MIN_OVERLAP_RATIO = 0.3             # config.py:217
MERGE_IOU_THRESH = 0.25                   # config.py:216
_REPO = Path(__file__).resolve().parents[2]
RUNS = {
    "test1_base": _REPO/"data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline/stage_5_tracks_merged.parquet",
    "test2_base": _REPO/"data/experiments/stage2b_arms_2026-06-28/run_test2_base/pipeline/stage_5_tracks_merged.parquet",
    "casual_2406": _REPO/"data/experiments/run 24-06-2026/stage_5_tracks_merged.parquet",
}

def _lookup(df):
    out={}
    for r in df.itertuples(index=False):
        out.setdefault(int(r.track_id),{})[int(r.frame_id)]=np.array([r.x1,r.y1,r.x2,r.y2],np.float32)
    return out

def _iou(a,b):
    x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3])
    inter=max(0,x2-x1)*max(0,y2-y1)
    ua=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/ua if ua>0 else 0.0

def _pair(fl,bl):
    common=set(fl)&set(bl)
    if not common: return 0.0,0
    return float(np.mean([_iou(fl[f],bl[f]) for f in common])), len(common)

def audit(name,path):
    df=df=pd.read_parquet(path)
    df=df[df.box_source=="original"] if "box_source" in df else df
    lut=_lookup(df)
    ids=list(lut); orph=[t for t in ids if t>=ORPHAN_ID_START]; nonorph=[t for t in ids if t<ORPHAN_ID_START]
    rows=len(df); orph_rows=sum(len(lut[t]) for t in orph)
    print(f"\n=== {name} === ids={len(ids)} rows={rows}")
    print(f"  orphans(>= {ORPHAN_ID_START}): {len(orph)} ids = {100*len(orph)/len(ids):.1f}% of ids | {orph_rows} rows = {100*orph_rows/rows:.1f}% of rows")
    buckets={"no_overlap":0,"overlap_below_ratio":0,"iou_below_thresh":0,"eligible_unmatched":0}
    for o in orph:
        best_ratio=0.0; best_elig_iou=-1.0
        for f in nonorph:
            iou,n=_pair(lut[f],lut[o])
            ratio=n/max(len(lut[f]),len(lut[o]))
            best_ratio=max(best_ratio,ratio)
            if ratio>=MERGE_MIN_OVERLAP_RATIO: best_elig_iou=max(best_elig_iou,iou)
        if best_ratio==0: buckets["no_overlap"]+=1
        elif best_ratio<MERGE_MIN_OVERLAP_RATIO: buckets["overlap_below_ratio"]+=1
        elif best_elig_iou<MERGE_IOU_THRESH: buckets["iou_below_thresh"]+=1
        else: buckets["eligible_unmatched"]+=1
    print(f"  orphan reason buckets: {buckets}")
    olife=np.array([len(lut[t]) for t in orph]); nlife=np.array([len(lut[t]) for t in nonorph])
    def stats(a): return f"n={len(a)} min={a.min()} med={int(np.median(a))} mean={a.mean():.0f} max={a.max()}" if len(a) else "n=0"
    print(f"  lifespan(frames) orphans: {stats(olife)}")
    print(f"  lifespan(frames) non-orph: {stats(nlife)}")
    if len(olife):
        b=[1,5,15,30,60,99999]; h=np.histogram(olife,bins=[0]+b)[0]
        print(f"  orphan lifespan hist [1,2-5,6-15,16-30,31-60,60+]: {h.tolist()}")
    return name,buckets,len(orph),len(ids),orph_rows,rows,olife,nlife

if __name__=="__main__":
    for n,p in RUNS.items():
        if p.exists(): audit(n,p)
        else: print(f"\n=== {n} === MISSING {p}")

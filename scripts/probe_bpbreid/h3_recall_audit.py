#!/usr/bin/env python
"""H3 detector small-object recall audit (read-only). NOTE: stage_1 is already conf>=NMS_CONF_THRESH
(detector ran at 0.35), so sub-0.35 recall is NOT in these files — flagged. Measures NMS drop,
the REID_MIN_BBOX_H=96 skip band, and track-gap vs box-size correlation."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd

NMS_CONF_THRESH=0.35; NMS_IOU_THRESH=0.5; REID_MIN_BBOX_H=96   # config.py:194,195,260
_REPO=Path(__file__).resolve().parents[2]
RUNS={"test1":"stage2b_arms_2026-06-28/run_test1_base/pipeline","test2":"stage2b_arms_2026-06-28/run_test2_base/pipeline"}

def pct(a,ps=(5,25,50,75,95)): return {f"p{p}":round(float(np.percentile(a,p)),1) for p in ps}

def audit(name,sub):
    b=_REPO/"data/experiments"/sub
    s1=pd.read_parquet(b/"stage_1_detections.parquet")
    s2=pd.read_parquet(b/"stage_2_nms_detections.parquet")
    s9=pd.read_parquet(b/"stage_9_final.parquet")
    print(f"\n=== {name} ===")
    print(f"  stage_1 dets={len(s1)} conf[min={s1.conf.min():.3f} p5={np.percentile(s1.conf,5):.3f}] (ALL >= {NMS_CONF_THRESH}: detector pre-filtered; sub-0.35 NOT visible)")
    # A. NMS drop
    kept=s2[s2.nms_kept]; drop=s2[~s2.nms_kept]
    kh=(kept.y2-kept.y1).values; kw=(kept.x2-kept.x1).values
    print(f"  NMS dropped={len(drop)} ({100*len(drop)/len(s2):.1f}%) — overlap suppression only")
    if len(drop): dh=(drop.y2-drop.y1).values; print(f"    dropped H {pct(dh)} | kept H {pct(kh)} | dropped conf med={np.median(drop.conf):.3f}")
    # B. min-height gate band
    below=int((kh<REID_MIN_BBOX_H).sum())
    band=int(((kh>=REID_MIN_BBOX_H)&(kh<REID_MIN_BBOX_H+40)).sum())
    print(f"  REID_MIN_BBOX_H={REID_MIN_BBOX_H}: kept-det H {pct(kh)} W {pct(kw)}")
    print(f"    below-96 (NO embedding): {below}/{len(kept)} = {100*below/len(kept):.1f}% | just-above band [96,136): {band} ({100*band/len(kept):.1f}%)")
    # C. track gaps vs box size
    orig=s9[s9.box_source=="original"]; gap=s9[s9.box_source!="original"]
    oh=(orig.y2-orig.y1).values; gh=(gap.y2-gap.y1).values
    print(f"  track gaps (kalman/backfill): {len(gap)}/{len(s9)} = {100*len(gap)/len(s9):.1f}%")
    if len(gh): print(f"    gap-box H {pct(gh)} vs original-box H {pct(oh)}  -> gap_med/orig_med={np.median(gh)/np.median(oh):.2f}")
    # per-track: do small-box tracks gap more?
    rows=[]
    for tid,g in s9.groupby("track_id"):
        h=(g.y2-g.y1).values; ng=int((g.box_source!="original").sum())
        rows.append((np.median(h), ng, len(g)))
    R=pd.DataFrame(rows,columns=["med_h","ngap","len"])
    small=R[R.med_h<150]; big=R[R.med_h>=150]
    print(f"    tracks med_h<150px: n={len(small)} gap_rate={small.ngap.sum()/max(1,small.len.sum()):.3f} | med_h>=150: n={len(big)} gap_rate={big.ngap.sum()/max(1,big.len.sum()):.3f}")

if __name__=="__main__":
    for n,s in RUNS.items(): audit(n,s)

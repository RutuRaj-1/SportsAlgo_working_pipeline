#!/usr/bin/env python
"""Score arms A-F against OWNER labels from label_tool.html. Replicates the tool's exact event/
candidate/sim construction, then for each owner-verified real-match event checks whether each arm's
TOP-scored candidate == the owner's pick. Reports per-arm accuracy (the first ground-truth eval)."""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import (aS,aP,load,A_,M_,D_,E_,cosp,BASE,CLIP,  # noqa
                                                    MAX_GAP,MAX_DIST,MAX_CAND)  # constants reused
# arm G = swin6 vis-weighted via the WIRED production metric — reproduces the offline eval == consumer.
from src.exp_det_track.postprocess.reid_appearance import masked_mean_cosine
# Which ARM's stage_2b embeddings to score, i.e. BASE/f"{CLIP}_{SWIN_ARM}/pipeline/stage_2b_embeddings.parquet".
# Parameterised 2026-07-16 (was a hardcoded literal) so a sweep can score the arm IT produced.
#
# ⚠️ READ THIS BEFORE USING score_labels.py TO SCORE A SWEEP:
# This scorer is an EMBEDDING-ARM scorer on a FIXED substrate — it is NOT a pipeline scorer. It always reads
# the FIXED partition BASE/run_{CLIP}_base/stage_9_final.parquet and the 112 owner labels, which are tied to
# THAT partition's events/candidates (a different partition invalidates the labels). It therefore does NOT
# read whatever run you last executed. Running `python -m src.exp_det_track.run --exp-id X` then this script
# scores the ARM below, NOT run X — every sweep value would report an IDENTICAL number (the D7 failure mode:
# a sweep that looks measured but never read the varied input).
# TO SCORE A SWEEP CORRECTLY: produce ONE ARM PER SWEEP VALUE with scripts/run_stage2b_arm.py (standalone
# Stage 2b over the shared run_test1_base detections), then point SCORE_LABELS_ARM at each arm in turn:
#   REID_MIN_BBOX_H=48 python scripts/run_stage2b_arm.py --video data/test/test_1.mp4 \
#       --from-run run_test1_base --exp-out stage2b_arms_2026-06-28/test1_armH48_swin6 \
#       --reid-backend bpbreid_swin6_from_test2
#   SCORE_LABELS_ARM=armH48_swin6 python scripts/probe_bpbreid/score_labels.py
# frags/HARM are a SEPARATE substrate — they come from the full pipeline run, not from here.
# CROSS-SPLIT: test1 <- from_test2, test2 <- from_test1 (leakage-clean).
SWIN_ARM=os.getenv("SCORE_LABELS_ARM", "armG_swin6_from_test2")   # default = the shipped 91.7% arm (unchanged)
_ok=lambda v: v is not None and not (isinstance(v,float) and np.isnan(v))

LABELS=json.load(open('data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json'))

def main():
    s9=pd.read_parquet(BASE/f"run_{CLIP}_base/pipeline/stage_9_final.parquet");orig=s9[s9.box_source=="original"]
    rA,rB,rC=load("armA_prtreid"),load("armB_duke5"),load("armC_occduke8")
    rG=load(SWIN_ARM)
    aA,aB,aC,aG,info={},{},{},{},{}
    for t,g in orig.groupby("track_id"):
        g=g.sort_values("frame_id");EA,VA,EB,VB,EC,VC,EG,VG=[],[],[],[],[],[],[],[]
        for r in g.itertuples(index=False):
            k=(int(r.frame_id),int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]);VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]);VB.append(rB[k][1])
            if k in rC: EC.append(rC[k][0]);VC.append(rC[k][1])
            if k in rG: EG.append(rG[k][0]);VG.append(rG[k][1])
        if not EC: continue
        aA[t]=aS(np.array(EA),np.array(VA)) if EA else None
        aB[t]=aP(np.array(EB),np.array(VB)) if EB else None
        aC[t]=aP(np.array(EC),np.array(VC))
        aG[t]=aP(np.array(EG),np.array(VG)) if EG else None
        info[t]=dict(f0=int(g.frame_id.iloc[0]),f1=int(g.frame_id.iloc[-1]),
                     b1=g.iloc[-1][["x1","y1","x2","y2"]].values.astype(float),b0=g.iloc[0][["x1","y1","x2","y2"]].values.astype(float))
    ctr=lambda b:np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]);T=list(info)
    ev=[(a,b) for a in T for b in T if a!=b and 0<info[b]["f0"]-info[a]["f1"]<=MAX_GAP and np.linalg.norm(ctr(info[a]["b1"])-ctr(info[b]["b0"]))<=MAX_DIST]
    def cohortF(a,co): cm=np.stack([cosp(aC[a][0],aC[c][0]) for c in co]); w=cm.std(0); s=w.sum(); K=len(aC[a][0]); return w/s if s>1e-9 else np.ones(K)/K  # K=8 unchanged; K-parametric for swin6
    def sims(a,c,wF):
        sa=A_(aA[a],aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb=M_(aB[a],aB[c]) if aB.get(a) and aB.get(c) else None
        sg=masked_mean_cosine(aG[a],aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None
        return dict(A=sa,B=sb,C=M_(aC[a],aC[c]),D=D_(aC[a],aC[c]),E=E_(aC[a],aC[c]),
                    F=float((wF*cosp(aC[a][0],aC[c][0])).sum()),G=sg if _ok(sg) else None)  # G=swin6 vis-weighted (wired metric)
    ARMS=list("ABCDEFG"); tot={a:0 for a in ARMS}; cor={a:0 for a in ARMS}
    n_real=n_none=n_bad=0; guess_right=0; missing=0
    for ei,(a,b) in enumerate(ev):
        ch=LABELS.get(str(ei))
        if ch is None: continue
        if ch=="BAD": n_bad+=1; continue
        if ch=="NONE": n_none+=1; continue
        n_real+=1; ch=int(ch)
        if ch==b: guess_right+=1
        sf=info[b]["f0"]; dist=[t for t in T if t not in(a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        co=[b]+dist; wF=cohortF(a,co)
        # candidate RANKING excludes arm G — the owner's candidate sets are occ-duke-ranked (A-F); G is
        # only SCORED on those sets so its accuracy is comparable to Part C (same events, same candidates).
        scored=[(d,max([v for k,v in sims(a,d,wF).items() if k!="G" and v is not None]+[0])) for d in dist]
        scored.sort(key=lambda x:-x[1]); cand=[b]+[d for d,_ in scored[:MAX_CAND-1]]
        if ch not in cand: missing+=1; continue
        S={c:sims(a,c,wF) for c in cand}
        for ar in ARMS:
            vals=[(c,S[c][ar]) for c in cand if S[c][ar] is not None]
            if not vals: continue
            top=max(vals,key=lambda x:x[1])[0]; tot[ar]+=1; cor[ar]+= (top==ch)
    print(f"owner labels: real-match={n_real}  NONE={n_none}  BAD={n_bad}  (chosen tid not in shown candidates: {missing})")
    print(f"geometric guess == owner's real match: {guess_right}/{n_real} ({100*guess_right/max(1,n_real):.0f}%)  <- how often the geom pairing was right")
    print("\nper-arm accuracy on owner-verified real-match events (top-scored candidate == your pick):")
    for ar in ARMS:
        print(f"  {ar}: {cor[ar]}/{tot[ar]}  ({100*cor[ar]/max(1,tot[ar]):.0f}%)")

if __name__=="__main__": main()

#!/usr/bin/env python
"""
Arm D (per-pair adaptive torso-downweight, derived LOCALLY from arm C's 8 parts) + event sampling
harness for OWNER hand-verification (replaces AUC; no clean labels). THROWAWAY.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/arm_d_sampling.py
Outputs -> data/experiments/stage2b_arms_2026-06-28/sampling_test1/  (sheet PNGs + sampling.csv)
"""
from __future__ import annotations
import sys
from itertools import combinations
from pathlib import Path
import cv2, numpy as np, pandas as pd

_REPO = Path(__file__).resolve().parents[2]
CLIP = "test1"
BASE = _REPO/"data/experiments/stage2b_arms_2026-06-28"
VIDEO = _REPO/"data/test/test_1.mp4"
OUT = BASE/f"sampling_{CLIP}"
# arm-D reweight params (named, documented — not magic): arm C torso part index + downweight floor.
TORSO_IDX = 3                 # arm C parts: head,Larm,Rarm,TORSO,Lleg,Rleg,Lfeet,Rfeet
TORSO_FLOOR = 0.15            # torso weight never fully vanishes (keep 15% even at cos=1)
VIS_THR = 0.5
# event detection (geometric re-acquisition candidates — OWNER verifies; not ground truth)
MAX_GAP = 90; MAX_DIST = 220; MIN_LEN = 4

def agg_single(emb, vis):
    w = np.clip(vis.flatten(),0,1); w = w if w.sum()>1e-9 else np.ones(len(w))
    a = np.average(emb,axis=0,weights=w); n=np.linalg.norm(a); return a/n if n>1e-9 else a
def agg_parts(emb, vis):
    vis=np.clip(vis,0,1); K,D=emb.shape[1],emb.shape[2]; pa=np.zeros((K,D),np.float32)
    for k in range(K):
        w=vis[:,k]; w=w if w.sum()>1e-9 else np.ones(len(w))
        ak=np.average(emb[:,k,:],axis=0,weights=w); n=np.linalg.norm(ak); pa[k]=ak/n if n>1e-9 else ak
    return pa, vis.mean(axis=0)
def simA(a,b): n=np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a,b)/n) if n>1e-9 else 0.0
def sim_parts(qa,qv,ga,gv):
    m=(qv>VIS_THR)&(gv>VIS_THR)
    if not m.any(): return np.nan
    return float(np.sum(qa[m]*ga[m],axis=1).mean())
def sim_D(qa,qv,ga,gv):                       # arm D: adaptive torso downweight on arm C
    m=(qv>VIS_THR)&(gv>VIS_THR)
    if not m.any(): return np.nan
    cos=np.sum(qa*ga,axis=1); w=m.astype(float)
    if m[TORSO_IDX]: w[TORSO_IDX]*=max(TORSO_FLOOR,1.0-cos[TORSO_IDX])
    return float((w*cos)[m].sum()/w[m].sum())

def load_arm(path):
    df=pd.read_parquet(path); df=df[df.embed_valid]
    rec={}
    for r in df.itertuples(index=False):
        v=np.asarray(r.part_visibility,np.float32); e=np.asarray(r.embedding,np.float32).reshape(len(v),-1)
        rec[(int(r.frame_id),int(r.det_idx))]=(e,v)
    return rec

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s9=pd.read_parquet(BASE/f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig=s9[s9.box_source=="original"].copy()
    recA=load_arm(BASE/f"{CLIP}_armA_prtreid/pipeline/stage_2b_embeddings.parquet")
    recB=load_arm(BASE/f"{CLIP}_armB_duke5/pipeline/stage_2b_embeddings.parquet")
    recC=load_arm(BASE/f"{CLIP}_armC_occduke8/pipeline/stage_2b_embeddings.parquet")

    # per-track aggregates A/B/C (+ rep frame for crop)
    aggA,aggB,aggC,info={},{},{},{}
    for tid,g in orig.groupby("track_id"):
        g=g.sort_values("frame_id")
        EA,VA,EB,VB,EC,VC=[],[],[],[],[],[]
        for r in g.itertuples(index=False):
            k=(int(r.frame_id),int(r.src_det_idx))
            if k in recA: EA.append(recA[k][0][0]); VA.append(recA[k][1])
            if k in recB: EB.append(recB[k][0]); VB.append(recB[k][1])
            if k in recC: EC.append(recC[k][0]); VC.append(recC[k][1])
        if not EC: continue
        aggA[tid]=agg_single(np.array(EA),np.array(VA)) if EA else None
        aggB[tid]=agg_parts(np.array(EB),np.array(VB)) if EB else None
        aggC[tid]=agg_parts(np.array(EC),np.array(VC))
        mid=g.iloc[len(g)//2]
        info[tid]=dict(f0=int(g.frame_id.iloc[0]),f1=int(g.frame_id.iloc[-1]),
                       b0=g.iloc[0][["x1","y1","x2","y2"]].values.astype(float),
                       b1=g.iloc[-1][["x1","y1","x2","y2"]].values.astype(float),
                       repf=int(mid.frame_id),repbox=mid[["x1","y1","x2","y2"]].values.astype(float))
    def ctr(b): return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])

    # geometric re-acquisition events: pred ends, succ starts shortly after nearby
    tids=list(info)
    events=[]
    for a in tids:
        for b in tids:
            if a==b: continue
            gap=info[b]["f0"]-info[a]["f1"]
            if 0<gap<=MAX_GAP and np.linalg.norm(ctr(info[a]["b1"])-ctr(info[b]["b0"]))<=MAX_DIST:
                events.append((a,b,gap))
    # distractors for (a,b): tracks present at succ start frame (co-present, != a,b)
    rows=[]
    for a,b,gap in events:
        sf=info[b]["f0"]
        distract=[t for t in tids if t not in (a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        def sims(x,y):
            sA=simA(aggA[x],aggA[y]) if aggA.get(x) is not None and aggA.get(y) is not None else np.nan
            sB=sim_parts(*aggB[x],*aggB[y]) if aggB.get(x) and aggB.get(y) else np.nan
            sC=sim_parts(*aggC[x],*aggC[y]); sD=sim_D(*aggC[x],*aggC[y])
            return sA,sB,sC,sD
        tA,tB,tC,tD=sims(a,b)
        # best distractor per arm (max sim = most confusable)
        dA=max([simA(aggA[a],aggA[d]) for d in distract if aggA.get(d) is not None] or [np.nan])
        dC=max([sim_parts(*aggC[a],*aggC[d]) for d in distract] or [np.nan])
        dD=max([sim_D(*aggC[a],*aggC[d]) for d in distract] or [np.nan])
        samekit = (not np.isnan(tA)) and (not np.isnan(dA)) and (tA>0.85) and (dA>tA-0.05)
        rows.append(dict(pred=a,succ=b,gap=gap,n_distract=len(distract),
                         A_true=round(tA,3),B_true=round(tB,3),C_true=round(tC,3),D_true=round(tD,3),
                         A_bestdistract=round(dA,3),C_bestdistract=round(dC,3),D_bestdistract=round(dD,3),
                         A_margin=round(tA-dA,3),C_margin=round(tC-dC,3),D_margin=round(tD-dD,3),
                         same_kit=samekit))
    df=pd.DataFrame(rows).sort_values(["same_kit","A_margin"],ascending=[False,True])
    df.to_csv(OUT/"sampling.csv",index=False)
    n=len(df); print(f"[armD] events={n} same_kit_flagged={int(df.same_kit.sum())}")
    for arm in ["A","C","D"]:
        wins=int((df[f"{arm}_margin"]>0).sum()); print(f"  arm {arm}: true>bestdistractor in {wins}/{n} events (descriptive, owner-verify)")

    # render top-16 (same-kit first, smallest A margin) panels: pred | succ | with sims
    cap=cv2.VideoCapture(str(VIDEO)); need={}
    sel=df.head(16)
    for r in sel.itertuples(index=False):
        for t in (r.pred,r.succ): need.setdefault(info[t]["repf"],[]).append((t,info[t]["repbox"]))
    crops={}
    fi=-1
    while True:
        ok,fr=cap.read()
        if not ok: break
        fi+=1
        if fi not in need: continue
        for t,bx in need[fi]:
            x1,y1,x2,y2=[int(v) for v in bx]; x1=max(0,x1);y1=max(0,y1);x2=min(fr.shape[1],x2);y2=min(fr.shape[0],y2)
            if x2>x1 and y2>y1: crops[t]=fr[y1:y2,x1:x2].copy()
    cap.release()
    H=260; made=0
    for i,r in enumerate(sel.itertuples(index=False)):
        if r.pred not in crops or r.succ not in crops: continue
        def tile(t,lbl):
            c=crops[t]; s=H/c.shape[0]; c=cv2.resize(c,(max(1,int(c.shape[1]*s)),H))
            return cv2.copyMakeBorder(c,26,4,4,4,cv2.BORDER_CONSTANT,value=(20,20,20))
        a=tile(r.pred,"pred"); b=tile(r.succ,"succ")
        for im,lbl in ((a,f"pred t{r.pred}"),(b,f"succ t{r.succ}")):
            cv2.putText(im,lbl,(6,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(60,230,255),1,cv2.LINE_AA)
        body=np.hstack([a,np.full((H+30,12,3),40,np.uint8),b])
        W=max(body.shape[1],560)
        if body.shape[1]<W: body=np.hstack([body,np.full((body.shape[0],W-body.shape[1],3),20,np.uint8)])
        foot=np.full((96,W,3),18,np.uint8)
        sk="  [SAME-KIT]" if r.same_kit else ""
        lines=[f"event pred t{r.pred} -> succ t{r.succ}  gap={r.gap}f  distractors={r.n_distract}{sk}",
               f"A 1part   true={r.A_true:.3f}  bestDistract={r.A_bestdistract:.3f}  margin={r.A_margin:+.3f}",
               f"C 8part   true={r.C_true:.3f}  bestDistract={r.C_bestdistract:.3f}  margin={r.C_margin:+.3f}",
               f"D reweight true={r.D_true:.3f}  bestDistract={r.D_bestdistract:.3f}  margin={r.D_margin:+.3f}"]
        cols=[(230,230,230),(150,200,255),(150,240,150),(80,200,255)]
        for j,(t,c) in enumerate(zip(lines,cols)): cv2.putText(foot,t,(8,18+22*j),cv2.FONT_HERSHEY_SIMPLEX,0.46,c,1,cv2.LINE_AA)
        cv2.imwrite(str(OUT/f"event_{i:02d}_t{r.pred}_t{r.succ}.png"),np.vstack([body,foot])); made+=1
    print(f"[armD] wrote {made} event panels + sampling.csv -> {OUT}")

if __name__=="__main__":
    main()

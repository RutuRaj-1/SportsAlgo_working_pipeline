#!/usr/bin/env python
"""Task-D addendum: compare visibility-TRUSTING vs visibility-FREE reweighting on the same events.
The BPBReID vis head is domain-untransferred (L-feet masked 83% on football crops), so test variants
that ignore it. Variants:
  C  vis-mask equal     : mean cos over vis-mutual parts (>0.5)        [trusts vis]
  D  vis-mask + torso   : C + adaptive torso downweight               [trusts vis]
  E  vis-free equal     : mean cos over ALL 8 parts (no mask)         [ignores vis]
  F  vis-free discrim   : per-part cohort-variance weighting          [ignores vis]
Descriptive margins only (owner verifies pairings by eye). Run on arm C (test1)."""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
_REPO=Path(__file__).resolve().parents[2]
BASE=_REPO/"data/experiments/stage2b_arms_2026-06-28"; CLIP="test1"
TORSO_IDX=3; TORSO_FLOOR=0.15; VIS_THR=0.5; MAX_GAP=90; MAX_DIST=220

def agg_parts(emb,vis):
    vis=np.clip(vis,0,1); K,D=emb.shape[1],emb.shape[2]; pa=np.zeros((K,D),np.float32)
    for k in range(K):
        w=vis[:,k]; w=w if w.sum()>1e-9 else np.ones(len(w))
        ak=np.average(emb[:,k,:],axis=0,weights=w); n=np.linalg.norm(ak); pa[k]=ak/n if n>1e-9 else ak
    return pa, vis.mean(axis=0)
def percos(qa,ga): return np.sum(qa*ga,axis=1)            # per-part cosine (unit parts)
def sC(qa,qv,ga,gv):
    m=(qv>VIS_THR)&(gv>VIS_THR); return float(percos(qa,ga)[m].mean()) if m.any() else np.nan
def sD(qa,qv,ga,gv):
    m=(qv>VIS_THR)&(gv>VIS_THR)
    if not m.any(): return np.nan
    cos=percos(qa,ga); w=m.astype(float)
    if m[TORSO_IDX]: w[TORSO_IDX]*=max(TORSO_FLOOR,1-cos[TORSO_IDX])
    return float((w*cos)[m].sum()/w[m].sum())
def sE(qa,qv,ga,gv): return float(percos(qa,ga).mean())   # all parts, no vis
def sF(qa,cohort_parts):                                   # discriminative: weight by cohort spread
    # cohort_parts: list of (parts[K,D]) for candidates; weight_k = std over cohort of cos(q_k, c_k)
    cosmat=np.stack([percos(qa,cp) for cp in cohort_parts])   # (n_cand, K)
    w=cosmat.std(0); w=w/ (w.sum()+1e-9)
    return w                                                  # returns per-part weights for this cohort

def load(arm):
    d=pd.read_parquet(BASE/f"{CLIP}_{arm}/pipeline/stage_2b_embeddings.parquet"); d=d[d.embed_valid]
    rec={}
    for r in d.itertuples(index=False):
        v=np.asarray(r.part_visibility,np.float32); e=np.asarray(r.embedding,np.float32).reshape(len(v),-1)
        rec[(int(r.frame_id),int(r.det_idx))]=(e,v)
    return rec

def main():
    s9=pd.read_parquet(BASE/f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig=s9[s9.box_source=="original"]
    recC=load("armC_occduke8")
    aggC,info={},{}
    for tid,g in orig.groupby("track_id"):
        g=g.sort_values("frame_id"); E,V=[],[]
        for r in g.itertuples(index=False):
            k=(int(r.frame_id),int(r.src_det_idx))
            if k in recC: E.append(recC[k][0]); V.append(recC[k][1])
        if not E: continue
        aggC[tid]=agg_parts(np.array(E),np.array(V))
        info[tid]=dict(f0=int(g.frame_id.iloc[0]),f1=int(g.frame_id.iloc[-1]),
                       b1=g.iloc[-1][["x1","y1","x2","y2"]].values.astype(float),
                       b0=g.iloc[0][["x1","y1","x2","y2"]].values.astype(float))
    ctr=lambda b: np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])
    tids=list(info)
    events=[(a,b) for a in tids for b in tids if a!=b and 0<info[b]["f0"]-info[a]["f1"]<=MAX_GAP
            and np.linalg.norm(ctr(info[a]["b1"])-ctr(info[b]["b0"]))<=MAX_DIST]
    rows=[]
    for a,b in events:
        sf=info[b]["f0"]; dist=[t for t in tids if t not in(a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        cand=[b]+dist
        qa,qv=aggC[a]
        # vis-trusting margins
        def marg(fn):
            tv=fn(qa,qv,*aggC[b]); dv=[fn(qa,qv,*aggC[d]) for d in dist] or [np.nan]
            return tv-np.nanmax(dv)
        mC=marg(sC); mD=marg(sD); mE=marg(sE)
        # discriminative (vis-free): weights from cohort spread
        wF=sF(qa,[aggC[c][0] for c in cand])
        scoreF=lambda c: float((wF*percos(qa,aggC[c][0])).sum())
        mF=scoreF(b)-(np.nanmax([scoreF(d) for d in dist]) if dist else np.nan)
        # same-kit flag via vis-free all-parts (avoid relying on vis): high true-sim + close distractor
        tE=sE(qa,qv,*aggC[b]); dE=np.nanmax([sE(qa,qv,*aggC[d]) for d in dist]) if dist else np.nan
        sk=(not np.isnan(tE)) and (not np.isnan(dE)) and tE>0.85 and dE>tE-0.05
        rows.append(dict(pred=a,succ=b,mC=mC,mD=mD,mE=mE,mF=mF,same_kit=sk))
    df=pd.DataFrame(rows); n=len(df); sk=df[df.same_kit]
    df.to_csv(BASE/f"sampling_{CLIP}/reweight_compare.csv",index=False)
    print(f"events={n}  same_kit={len(sk)}")
    print(f"{'variant':22s} {'rank1_all':>10s} {'rank1_samekit':>14s} {'mean_marg_samekit':>18s}")
    for col,lbl in [("mC","C vis-mask equal"),("mD","D vis-mask+torso"),("mE","E vis-free equal"),("mF","F vis-free discrim")]:
        r1=int((df[col]>0).sum()); r1s=int((sk[col]>0).sum()); mm=sk[col].mean()
        print(f"{lbl:22s} {r1:>5d}/{n:<4d} {r1s:>7d}/{len(sk):<4d} {mm:>18.4f}")
if __name__=="__main__": main()

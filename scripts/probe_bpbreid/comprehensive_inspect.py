#!/usr/bin/env python
"""Comprehensive visual inspection — ALL re-acquisition events x ALL 6 arms/configs.
Configs: A 1-part global | B 5-part vis-mask | C 8-part vis-mask | D 8-part vis-mask+torso |
E 8-part vis-free equal | F 8-part vis-free discriminative(cohort). For EVERY event: true-succ sim,
best-distractor sim, margin per config. Emits unified CSV + paginated crop sheets (all events) +
detailed per-part panels for every same-kit/conflict event. Owner verifies pairings by eye.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/comprehensive_inspect.py
Out -> data/experiments/stage2b_arms_2026-06-28/visual_inspect/all_configs/
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
_REPO=Path(__file__).resolve().parents[2]
BASE=_REPO/"data/experiments/stage2b_arms_2026-06-28"; OUT=BASE/"visual_inspect/all_configs"
VIDEO=_REPO/"data/test/test_1.mp4"; CLIP="test1"
PARTS8=["head","L-arm","R-arm","torso","L-leg","R-leg","L-feet","R-feet"]
TORSO_IDX=3; TORSO_FLOOR=0.15; VIS=0.5; MAX_GAP=90; MAX_DIST=220

def aS(e,v): w=np.clip(v.flatten(),0,1); w=w if w.sum()>1e-9 else np.ones(len(w)); a=np.average(e,0,weights=w); n=np.linalg.norm(a); return a/n if n>1e-9 else a
def aP(e,v):
    v=np.clip(v,0,1);K,D=e.shape[1],e.shape[2];pa=np.zeros((K,D),np.float32)
    for k in range(K):
        w=v[:,k];w=w if w.sum()>1e-9 else np.ones(len(w));ak=np.average(e[:,k,:],0,weights=w);n=np.linalg.norm(ak);pa[k]=ak/n if n>1e-9 else ak
    return pa,v.mean(0)
def load(a):
    d=pd.read_parquet(BASE/f"{CLIP}_{a}/pipeline/stage_2b_embeddings.parquet");d=d[d.embed_valid];r={}
    for x in d.itertuples(index=False):
        vv=np.asarray(x.part_visibility,np.float32);ee=np.asarray(x.embedding,np.float32).reshape(len(vv),-1)
        r[(int(x.frame_id),int(x.det_idx))]=(ee,vv)
    return r
def cosp(q,g): return np.sum(q*g,axis=1)
def A_(a,b): n=np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a,b)/n) if n>1e-9 else np.nan
def M_(q,g):   m=(q[1]>VIS)&(g[1]>VIS); return float(cosp(q[0],g[0])[m].mean()) if m.any() else np.nan   # vis-mask equal (B or C)
def D_(q,g):
    m=(q[1]>VIS)&(g[1]>VIS)
    if not m.any(): return np.nan
    c=cosp(q[0],g[0]);w=m.astype(float)
    if m[TORSO_IDX]: w[TORSO_IDX]*=max(TORSO_FLOOR,1-c[TORSO_IDX])
    return float((w*c)[m].sum()/w[m].sum())
def E_(q,g): return float(cosp(q[0],g[0]).mean())                                                       # vis-free equal

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s9=pd.read_parquet(BASE/f"run_{CLIP}_base/pipeline/stage_9_final.parquet");orig=s9[s9.box_source=="original"]
    rA,rB,rC=load("armA_prtreid"),load("armB_duke5"),load("armC_occduke8")
    aA,aB,aC,info={},{},{},{}
    for t,g in orig.groupby("track_id"):
        g=g.sort_values("frame_id");EA,VA,EB,VB,EC,VC=[],[],[],[],[],[]
        for r in g.itertuples(index=False):
            k=(int(r.frame_id),int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]);VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]);VB.append(rB[k][1])
            if k in rC: EC.append(rC[k][0]);VC.append(rC[k][1])
        if not EC: continue
        aA[t]=aS(np.array(EA),np.array(VA)) if EA else None
        aB[t]=aP(np.array(EB),np.array(VB)) if EB else None
        aC[t]=aP(np.array(EC),np.array(VC))
        mid=g.iloc[len(g)//2]
        info[t]=dict(f0=int(g.frame_id.iloc[0]),f1=int(g.frame_id.iloc[-1]),
                     b1=g.iloc[-1][["x1","y1","x2","y2"]].values.astype(float),b0=g.iloc[0][["x1","y1","x2","y2"]].values.astype(float),
                     repf=int(mid.frame_id),repb=mid[["x1","y1","x2","y2"]].values.astype(float))
    ctr=lambda b:np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]);T=list(info)
    ev=[(a,b) for a in T for b in T if a!=b and 0<info[b]["f0"]-info[a]["f1"]<=MAX_GAP and np.linalg.norm(ctr(info[a]["b1"])-ctr(info[b]["b0"]))<=MAX_DIST]

    def Fweights(a,cohort):
        cm=np.stack([cosp(aC[a][0],aC[c][0]) for c in cohort]); w=cm.std(0); s=w.sum(); return w/s if s>1e-9 else np.ones(8)/8
    rows=[]
    for a,b in ev:
        sf=info[b]["f0"];dist=[t for t in T if t not in(a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        cohort=[b]+dist; wF=Fweights(a,cohort)
        def Fsim(g): return float((wF*cosp(aC[a][0],g[0])).sum())
        cfg={}
        cfg["A"]=(A_(aA[a],aA[b]) if aA.get(a) is not None and aA.get(b) is not None else np.nan,
                  np.nanmax([A_(aA[a],aA[d]) for d in dist if aA.get(d) is not None]) if dist else np.nan)
        cfg["B"]=(M_(aB[a],aB[b]) if aB.get(a) and aB.get(b) else np.nan,
                  np.nanmax([M_(aB[a],aB[d]) for d in dist if aB.get(d)]) if dist else np.nan)
        cfg["C"]=(M_(aC[a],aC[b]),np.nanmax([M_(aC[a],aC[d]) for d in dist]) if dist else np.nan)
        cfg["D"]=(D_(aC[a],aC[b]),np.nanmax([D_(aC[a],aC[d]) for d in dist]) if dist else np.nan)
        cfg["E"]=(E_(aC[a],aC[b]),np.nanmax([E_(aC[a],aC[d]) for d in dist]) if dist else np.nan)
        cfg["F"]=(Fsim(aC[b]),np.nanmax([Fsim(aC[d]) for d in dist]) if dist else np.nan)
        tE,dE=cfg["E"]; tC,dC=cfg["C"]
        conflict=(not np.isnan(tC*dC*tE*dE)) and ((tC>dC)!=(tE>dE))
        samekit=(not np.isnan(tE*dE)) and tE>0.85 and dE>tE-0.05
        row=dict(pred=a,succ=b,gap=info[b]["f0"]-info[a]["f1"],n_distract=len(dist),samekit=samekit,conflict=conflict)
        for c in "ABCDEF":
            row[f"{c}_true"]=round(cfg[c][0],3);row[f"{c}_dist"]=round(cfg[c][1],3);row[f"{c}_margin"]=round(cfg[c][0]-cfg[c][1],3)
        rows.append(row)
    df=pd.DataFrame(rows).sort_values(["conflict","samekit","A_margin"],ascending=[False,False,True])
    df.to_csv(OUT/"all_events_all_configs.csv",index=False)
    print(f"events={len(df)} configs=6 | conflicts={int(df.conflict.sum())} samekit={int(df.samekit.sum())}")
    print("rank-1 (true>bestdistractor) per config, all events:")
    for c in "ABCDEF": print(f"  {c}: {int((df[f'{c}_margin']>0).sum())}/{len(df)}")

    # crops for ALL involved pred/succ
    need={}
    for r in df.itertuples(index=False):
        for t in (r.pred,r.succ): need.setdefault(info[t]["repf"],[]).append(t)
    crops={};cap=cv2.VideoCapture(str(VIDEO));fi=-1
    while True:
        ok,fr=cap.read()
        if not ok:break
        fi+=1
        if fi not in need:continue
        for t in need[fi]:
            b=info[t]["repb"];x1,y1,x2,y2=max(0,int(b[0])),max(0,int(b[1])),min(fr.shape[1],int(b[2])),min(fr.shape[0],int(b[3]))
            if x2>x1 and y2>y1: crops[t]=fr[y1:y2,x1:x2].copy()
    cap.release()

    # paginated row-sheet: every event = 1 row (pred|succ crops + 6 config margins)
    Hr=110; rowsimg=[]
    def numcol(v): return (120,120,255) if (np.isnan(v) or v<=0) else (140,220,140)
    for r in df.itertuples(index=False):
        if r.pred not in crops or r.succ not in crops: continue
        def th(t):
            c=crops[t];s=Hr/c.shape[0];c=cv2.resize(c,(int(c.shape[1]*s),Hr));return c
        p,q=th(r.pred),th(r.succ)
        strip=np.hstack([p,np.full((Hr,4,3),50,np.uint8),q])
        strip=cv2.copyMakeBorder(strip,0,0,0,max(0,150-strip.shape[1]),cv2.BORDER_CONSTANT,value=(18,18,18))
        txt=np.full((Hr,760,3),18,np.uint8)
        tag=("CONFLICT" if r.conflict else ("same-kit" if r.samekit else ""))
        cv2.putText(txt,f"t{r.pred}->t{r.succ} gap{r.gap} dist{r.n_distract} {tag}",(4,16),cv2.FONT_HERSHEY_SIMPLEX,0.42,(0,220,255) if r.conflict else (210,210,210),1,cv2.LINE_AA)
        cv2.putText(txt,f"{'cfg':4s}{'true':>7s}{'dist':>7s}{'marg':>7s}",(4,36),cv2.FONT_HERSHEY_SIMPLEX,0.4,(170,170,170),1,cv2.LINE_AA)
        names={"A":"A 1p","B":"B 5p","C":"C 8m","D":"D tor","E":"E vf","F":"F disc"}
        for j,c in enumerate("ABCDEF"):
            tv=getattr(r,f"{c}_true");dv=getattr(r,f"{c}_dist");mv=getattr(r,f"{c}_margin")
            x=4+(j//3)*380; yy=54+(j%3)*18
            cv2.putText(txt,f"{names[c]:6s}{tv:>6.2f}{dv:>7.2f}{mv:>+7.2f}",(x,yy),cv2.FONT_HERSHEY_SIMPLEX,0.42,numcol(mv),1,cv2.LINE_AA)
        rowsimg.append(np.hstack([strip,txt]))
    per=24
    for pi in range(0,len(rowsimg),per):
        chunk=rowsimg[pi:pi+per]; W=max(t.shape[1] for t in chunk)
        chunk=[cv2.copyMakeBorder(t,1,1,0,W-t.shape[1],cv2.BORDER_CONSTANT,value=(40,40,40)) for t in chunk]
        cv2.imwrite(str(OUT/f"sheet_p{pi//per:02d}.png"),np.vstack(chunk))
    print(f"[all] wrote {(len(rowsimg)+per-1)//per} sheets ({len(rowsimg)} event rows) + CSV -> {OUT}")

if __name__=="__main__": main()

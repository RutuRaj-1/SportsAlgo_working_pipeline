#!/usr/bin/env python
"""Visual inspection #2 — per-pair, per-part breakdown across ALL arms + reweights + CONFLICTS.
For selected re-acquisition events: pred|succ crops + a per-part table (cos, vis_pred, vis_succ,
mask-kept) + every arm's similarity A/B/C/D/E/F to the true succ AND best distractor. Flags same-kit
and CONFLICT (where vis-mask C and vis-free E disagree on whether true>distractor). Owner verifies by
eye. Reuses pod embeddings (no re-inference).
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/visual_inspect_pairs.py
Output -> data/experiments/stage2b_arms_2026-06-28/visual_inspect/pairs/
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
_REPO=Path(__file__).resolve().parents[2]
BASE=_REPO/"data/experiments/stage2b_arms_2026-06-28"; OUT=BASE/"visual_inspect/pairs"
VIDEO=_REPO/"data/test/test_1.mp4"
PARTS=["head","L-arm","R-arm","torso","L-leg","R-leg","L-feet","R-feet"]
TORSO_IDX=3; TORSO_FLOOR=0.15; VIS=0.5; MAX_GAP=90; MAX_DIST=220

def aS(e,v): w=np.clip(v.flatten(),0,1); w=w if w.sum()>1e-9 else np.ones(len(w)); a=np.average(e,0,weights=w); n=np.linalg.norm(a); return a/n if n>1e-9 else a
def aP(e,v):
    v=np.clip(v,0,1);K,D=e.shape[1],e.shape[2];pa=np.zeros((K,D),np.float32)
    for k in range(K):
        w=v[:,k];w=w if w.sum()>1e-9 else np.ones(len(w));ak=np.average(e[:,k,:],0,weights=w);n=np.linalg.norm(ak);pa[k]=ak/n if n>1e-9 else ak
    return pa,v.mean(0)
def load(a):
    d=pd.read_parquet(BASE/f"test1_{a}/pipeline/stage_2b_embeddings.parquet");d=d[d.embed_valid];r={}
    for x in d.itertuples(index=False):
        vv=np.asarray(x.part_visibility,np.float32);ee=np.asarray(x.embedding,np.float32).reshape(len(vv),-1)
        r[(int(x.frame_id),int(x.det_idx))]=(ee,vv)
    return r
def cosp(qa,ga): return np.sum(qa*ga,axis=1)
def simA(a,b): n=np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a,b)/n) if n>1e-9 else np.nan
def simC(q,g): m=(q[1]>VIS)&(g[1]>VIS); return float(cosp(q[0],g[0])[m].mean()) if m.any() else np.nan
def simD(q,g):
    m=(q[1]>VIS)&(g[1]>VIS)
    if not m.any(): return np.nan
    c=cosp(q[0],g[0]);w=m.astype(float)
    if m[TORSO_IDX]: w[TORSO_IDX]*=max(TORSO_FLOOR,1-c[TORSO_IDX])
    return float((w*c)[m].sum()/w[m].sum())
def simE(q,g): return float(cosp(q[0],g[0]).mean())

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    s9=pd.read_parquet(BASE/"run_test1_base/pipeline/stage_9_final.parquet"); orig=s9[s9.box_source=="original"]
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
                     b1=g.iloc[-1][["x1","y1","x2","y2"]].values.astype(float),
                     b0=g.iloc[0][["x1","y1","x2","y2"]].values.astype(float),
                     repf=int(mid.frame_id),repb=mid[["x1","y1","x2","y2"]].values.astype(float))
    ctr=lambda b:np.array([(b[0]+b[2])/2,(b[1]+b[3])/2]); T=list(info)
    ev=[(a,b) for a in T for b in T if a!=b and 0<info[b]["f0"]-info[a]["f1"]<=MAX_GAP
        and np.linalg.norm(ctr(info[a]["b1"])-ctr(info[b]["b0"]))<=MAX_DIST]
    R=[]
    for a,b in ev:
        sf=info[b]["f0"]; dist=[t for t in T if t not in(a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        def bestd(fn,agg):
            vals=[fn(agg[a],agg[d]) for d in dist if agg.get(d) is not None] if agg is not rA else [simA(aA[a],aA[d]) for d in dist if aA.get(d) is not None]
            return np.nanmax(vals) if vals else np.nan
        tC=simC(aC[a],aC[b]); dC=np.nanmax([simC(aC[a],aC[d]) for d in dist]) if dist else np.nan
        tE=simE(aC[a],aC[b]); dE=np.nanmax([simE(aC[a],aC[d]) for d in dist]) if dist else np.nan
        conflict = (not np.isnan(tC*dC*tE*dE)) and ((tC>dC)!=(tE>dE))     # vis-mask vs vis-free disagree
        samekit = (not np.isnan(tE*dE)) and tE>0.85 and dE>tE-0.05
        R.append(dict(a=a,b=b,dist=dist,tC=tC,dC=dC,tE=tE,dE=dE,conflict=conflict,samekit=samekit))
    df=pd.DataFrame(R)
    sel=pd.concat([df[df.conflict].head(5),df[df.samekit & ~df.conflict].head(5)]).drop_duplicates(["a","b"])
    print(f"events={len(df)} conflicts={int(df.conflict.sum())} samekit={int(df.samekit.sum())} rendering={len(sel)}")
    # crops
    need={}
    for r in sel.itertuples(index=False):
        for t in [r.a,r.b]+list(r.dist)[:1]: need.setdefault(info[t]["repf"],[]).append(t)
    crops={}; cap=cv2.VideoCapture(str(VIDEO)); fi=-1
    while True:
        ok,fr=cap.read()
        if not ok: break
        fi+=1
        if fi not in need: continue
        for t in need[fi]:
            b=info[t]["repb"];x1,y1,x2,y2=max(0,int(b[0])),max(0,int(b[1])),min(fr.shape[1],int(b[2])),min(fr.shape[0],int(b[3]))
            if x2>x1 and y2>y1: crops[t]=fr[y1:y2,x1:x2].copy()
    cap.release()
    made=0
    for i,r in enumerate(sel.itertuples(index=False)):
        a,b=r.a,r.b
        if a not in crops or b not in crops: continue
        H=300
        def tl(t,lbl):
            c=crops[t];s=H/c.shape[0];c=cv2.resize(c,(int(c.shape[1]*s),H));c=cv2.copyMakeBorder(c,26,4,4,4,cv2.BORDER_CONSTANT,value=(20,20,20))
            cv2.putText(c,lbl,(4,18),cv2.FONT_HERSHEY_SIMPLEX,0.5,(60,230,255),1,cv2.LINE_AA);return c
        imgs=[tl(a,f"pred t{a}"),tl(b,f"succ t{b}")]
        body=np.hstack(imgs)
        # per-part table text block
        qa,qv=aC[a];ga,gv=aC[b];cos=cosp(qa,ga)
        W=720; tx=np.full((H+30,W,3),16,np.uint8); y=18
        hdr=f"event pred t{a} -> succ t{b}"+("  [SAME-KIT]" if r.samekit else "")+("  [CONFLICT vis-mask vs vis-free]" if r.conflict else "")
        cv2.putText(tx,hdr,(6,y),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,220,255) if r.conflict else (230,230,230),1,cv2.LINE_AA);y+=24
        cv2.putText(tx,f"{'part':9s}{'cos':>7s}{'vis_p':>7s}{'vis_s':>7s}  Cmask",(6,y),cv2.FONT_HERSHEY_SIMPLEX,0.42,(180,180,180),1,cv2.LINE_AA);y+=18
        for k in range(8):
            kept = (qv[k]>VIS) and (gv[k]>VIS)
            col=(150,240,150) if kept else (90,90,230)
            cv2.putText(tx,f"{PARTS[k]:9s}{cos[k]:>+7.2f}{qv[k]:>7.2f}{gv[k]:>7.2f}   {'keep' if kept else 'DROP'}",(6,y),cv2.FONT_HERSHEY_SIMPLEX,0.42,col,1,cv2.LINE_AA);y+=17
        y+=6
        sA=simA(aA[a],aA[b]) if aA.get(a) is not None and aA.get(b) is not None else np.nan
        sB=simC(aB[a],aB[b]) if aB.get(a) and aB.get(b) else np.nan
        lines=[f"A 1part={sA:.3f}   B 5part={sB:.3f}",
               f"C vis-mask ={r.tC:.3f}  bestDistract={r.dC:.3f}  margin={r.tC-r.dC:+.3f}",
               f"D vis+torso={simD(aC[a],aC[b]):.3f}",
               f"E vis-free ={r.tE:.3f}  bestDistract={r.dE:.3f}  margin={r.tE-r.dE:+.3f}"]
        for t in lines: cv2.putText(tx,t,(6,y),cv2.FONT_HERSHEY_SIMPLEX,0.44,(200,220,255),1,cv2.LINE_AA);y+=20
        h=max(body.shape[0],tx.shape[0])
        body=cv2.copyMakeBorder(body,0,h-body.shape[0],0,0,cv2.BORDER_CONSTANT,value=(16,16,16))
        tx=cv2.copyMakeBorder(tx,0,h-tx.shape[0],0,0,cv2.BORDER_CONSTANT,value=(16,16,16))
        cv2.imwrite(str(OUT/f"pair_{i:02d}_t{a}_t{b}{'_CONFLICT' if r.conflict else ''}.png"),np.hstack([body,tx]));made+=1
    print(f"[pairs] wrote {made} breakdown panels -> {OUT}")

if __name__=="__main__": main()

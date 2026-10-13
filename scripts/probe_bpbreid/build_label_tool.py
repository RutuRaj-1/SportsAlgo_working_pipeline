#!/usr/bin/env python
"""Build a self-contained interactive HTML labeller for re-acquisition events.
Per event: predecessor crop + candidate crops (geom-guessed successor + co-present distractors),
with EACH arm's single similarity score to each candidate. Owner clicks the TRUE same-player
candidate (or NONE / BAD-CROP); the tool marks, per arm, whether that arm's TOP-scoring candidate
matched the owner's pick, and tallies per-arm accuracy. Resolves the 'two scores' confusion:
one score per arm per candidate; an arm is right if its highest score is on the real player.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/build_label_tool.py
Out -> data/experiments/stage2b_arms_2026-06-28/visual_inspect/label_tool.html
"""
from __future__ import annotations
import base64, json, sys
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
_REPO=Path(__file__).resolve().parents[2]
BASE=_REPO/"data/experiments/stage2b_arms_2026-06-28"; CLIP="test1"
VIDEO=_REPO/"data/test/test_1.mp4"
TORSO_IDX=3; TORSO_FLOOR=0.15; VIS=0.5; MAX_GAP=90; MAX_DIST=220; MAX_CAND=7
# arm-D torso index depends on the backbone's part layout: 8-part occ-duke -> 3; 6-part swin6
# [head,torso,left_arm,right_arm,left_leg,right_leg] -> 1. Resolved per-K inside D_ so the existing
# 8-part arms are byte-identical (K=8 -> 3) while the swin6 6-part arm scores its real torso. arm-E
# (E_/mean_cosine) does NOT read this — it stays part-count-agnostic.
TORSO_IDX_BY_K={8:3, 6:1}

# Arm-E math (aP/E_/cosp) lives in the production module so this probe and the wired §4b consumer
# share ONE implementation — re-running score_labels.py re-proves 92% against the production code.
from src.exp_det_track.postprocess.reid_appearance import (  # noqa: E402
    aggregate_track_parts as aP, mean_cosine as E_, part_cosines as cosp)

def aS(e,v): w=np.clip(v.flatten(),0,1); w=w if w.sum()>1e-9 else np.ones(len(w)); a=np.average(e,0,weights=w); n=np.linalg.norm(a); return a/n if n>1e-9 else a
def load(a):
    d=pd.read_parquet(BASE/f"{CLIP}_{a}/pipeline/stage_2b_embeddings.parquet");d=d[d.embed_valid];r={}
    for x in d.itertuples(index=False):
        vv=np.asarray(x.part_visibility,np.float32);ee=np.asarray(x.embedding,np.float32).reshape(len(vv),-1)
        r[(int(x.frame_id),int(x.det_idx))]=(ee,vv)
    return r
def A_(a,b): n=np.linalg.norm(a)*np.linalg.norm(b); return float(np.dot(a,b)/n) if n>1e-9 else np.nan
def M_(q,g): m=(q[1]>VIS)&(g[1]>VIS); return float(cosp(q[0],g[0])[m].mean()) if m.any() else np.nan
def D_(q,g):
    m=(q[1]>VIS)&(g[1]>VIS)
    if not m.any(): return np.nan
    c=cosp(q[0],g[0]);w=m.astype(float)
    ti=TORSO_IDX_BY_K.get(len(q[1]),TORSO_IDX)  # K=8->3 (unchanged); K=6->1 (swin6)
    if m[ti]: w[ti]*=max(TORSO_FLOOR,1-c[ti])
    return float((w*c)[m].sum()/w[m].sum())

def main():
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
    def cohortF(a,cohort):
        cm=np.stack([cosp(aC[a][0],aC[c][0]) for c in cohort]); w=cm.std(0); s=w.sum(); K=len(aC[a][0]); return w/s if s>1e-9 else np.ones(K)/K  # K-parametric (twin of score_labels.py:cohortF); K=8 for occ-duke-ranked cohort, unchanged
    def sims(a,c,wF):
        sa=A_(aA[a],aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb=M_(aB[a],aB[c]) if aB.get(a) and aB.get(c) else None
        return dict(A=sa,B=sb,C=M_(aC[a],aC[c]),D=D_(aC[a],aC[c]),E=E_(aC[a],aC[c]),
                    F=float((wF*cosp(aC[a][0],aC[c][0])).sum()))
    events=[]; need_tracks=set()
    for a,b in ev:
        sf=info[b]["f0"]; dist=[t for t in T if t not in(a,b) and info[t]["f0"]<=sf<=info[t]["f1"]]
        cohort=[b]+dist; wF=cohortF(a,cohort)
        # rank distractors by max arm sim (most confusable first); cap candidates
        scored=[(d,max([v for v in sims(a,d,wF).values() if v is not None]+[0])) for d in dist]
        scored.sort(key=lambda x:-x[1])
        cand=[b]+[d for d,_ in scored[:MAX_CAND-1]]
        cands=[]
        for c in cand:
            s=sims(a,c,wF); cands.append(dict(tid=c, geom=(c==b), sims={k:(round(v,3) if v is not None else None) for k,v in s.items()}))
        events.append(dict(pred=a, gap=int(info[b]["f0"]-info[a]["f1"]), cands=cands))
        need_tracks.add(a); need_tracks.update(cand)
    # crops (one rep per track) -> base64 jpeg
    need={}
    for t in need_tracks: need.setdefault(info[t]["repf"],[]).append(t)
    crops={}; cap=cv2.VideoCapture(str(VIDEO)); fi=-1
    while True:
        ok,fr=cap.read()
        if not ok: break
        fi+=1
        if fi not in need: continue
        for t in need[fi]:
            b=info[t]["repb"];x1,y1,x2,y2=max(0,int(b[0])),max(0,int(b[1])),min(fr.shape[1],int(b[2])),min(fr.shape[0],int(b[3]))
            c=fr[y1:y2,x1:x2]
            if c.size==0: continue
            s=170/c.shape[0]; c=cv2.resize(c,(max(1,int(c.shape[1]*s)),170))
            ok2,buf=cv2.imencode('.jpg',c,[cv2.IMWRITE_JPEG_QUALITY,72])
            if ok2: crops[t]="data:image/jpeg;base64,"+base64.b64encode(buf).decode()
    cap.release()
    # order events: most distractors / hardest first (just keep all)
    data=json.dumps(dict(events=events, crops={str(k):v for k,v in crops.items()}))
    out=BASE/"visual_inspect/label_tool.html"
    html=_HTML.replace("__DATA__",data)
    out.write_text(html,encoding="utf-8")
    print(f"[label-tool] events={len(events)} tracks_crop={len(crops)} -> {out} ({out.stat().st_size/1e6:.1f} MB)")

_HTML=r"""<!doctype html><html><head><meta charset="utf-8"><title>Re-ID event labeller</title>
<style>
 body{background:#0f0f0f;color:#eee;font-family:system-ui,Arial;margin:0;padding:10px}
 #bar{position:sticky;top:0;background:#0f0f0f;padding:8px;border-bottom:1px solid #333;z-index:9}
 button{font-size:14px;padding:6px 12px;margin-right:6px;cursor:pointer}
 #tally{font-family:monospace;margin-top:6px;font-size:13px;color:#9f9}
 .ev{border:1px solid #2a2a2a;border-radius:8px;margin:10px 0;padding:8px;background:#161616}
 .pred{display:inline-block;vertical-align:top;border:2px solid #3cf;border-radius:6px;padding:4px;margin-right:14px}
 .cand{display:inline-block;vertical-align:top;border:2px solid #333;border-radius:6px;padding:4px;margin:3px;text-align:center;cursor:pointer}
 .cand.chosen{border-color:#2c2;background:#13301a}
 .cand img,.pred img{height:150px;border-radius:4px;display:block}
 .lab{font-size:12px;color:#9cf;margin:2px 0}
 .sims{font-family:monospace;font-size:11px;text-align:left;white-space:pre;color:#ccc}
 .top{color:#ff0;font-weight:700}
 .geom{color:#fa0}
 .opts{margin-top:6px}
 #out{width:100%;height:120px;background:#000;color:#6f6;font-family:monospace;margin-top:6px}
 h3{margin:4px 0}
</style></head><body>
<div id="bar">
 <h3>Re-ID event labeller — click the candidate that is the SAME player as the PREDECESSOR (blue box)</h3>
 <button onclick="exp()">Export + score</button><button onclick="cp()">Copy JSON</button>
 <span style="font-size:12px;color:#999">An arm is "right" if its TOP-scored candidate (yellow) = your pick. NONE = real player not shown. BAD = pred or all crops unusable (multi-person/occluded).</span>
 <div id="tally"></div><textarea id="out" placeholder="export appears here"></textarea>
</div>
<div id="root"></div>
<script>
const D=__DATA__; const ARMS=["A","B","C","D","E","F"];
const choice={}; // evIdx -> tid|'NONE'|'BAD'
function topArm(ev){ // per arm, tid with max sim
 const t={}; ARMS.forEach(ar=>{let best=null,bv=-2; ev.cands.forEach(c=>{const v=c.sims[ar]; if(v!=null&&v>bv){bv=v;best=c.tid;}}); t[ar]=best;}); return t;}
const root=document.getElementById("root");
D.events.forEach((ev,ei)=>{
 const tops=topArm(ev);
 const div=document.createElement("div"); div.className="ev";
 let h=`<h3>Event ${ei}  (pred t${ev.pred}, gap ${ev.gap}f)</h3>`;
 h+=`<div class="pred"><div class="lab">PRED t${ev.pred}</div><img src="${D.crops[ev.pred]||''}"></div>`;
 ev.cands.forEach(c=>{
   let sims=ARMS.map(ar=>{const v=c.sims[ar]; const isTop=tops[ar]===c.tid; return `<span class="${isTop?'top':''}">${ar}:${v==null?' -- ':v.toFixed(2)}</span>`;}).join("  ");
   h+=`<div class="cand" data-ev="${ei}" data-tid="${c.tid}"><div class="lab ${c.geom?'geom':''}">t${c.tid}${c.geom?' (guess)':''}</div><img src="${D.crops[c.tid]||''}"><div class="sims">${sims}</div></div>`;
 });
 h+=`<div class="opts"><button data-ev="${ei}" data-tid="NONE">NONE visible</button> <button data-ev="${ei}" data-tid="BAD">BAD crop</button></div>`;
 div.innerHTML=h; root.appendChild(div);
});
document.addEventListener("click",e=>{
 const t=e.target.closest(".cand")||(e.target.dataset&&e.target.dataset.tid?e.target:null);
 if(!t||t.dataset.ev===undefined)return;
 const ei=+t.dataset.ev, tid=t.dataset.tid;
 choice[ei]=tid;
 document.querySelectorAll(`.cand[data-ev="${ei}"]`).forEach(c=>c.classList.toggle("chosen",c.dataset.tid===tid));
 score();
});
function score(){
 const tot={},cor={}; ARMS.forEach(a=>{tot[a]=0;cor[a]=0;});
 let n=0,bad=0,none=0;
 D.events.forEach((ev,ei)=>{
   const ch=choice[ei]; if(ch===undefined)return;
   if(ch==="BAD"){bad++;return;} if(ch==="NONE"){none++;return;}
   n++; const tops=topArm(ev);
   ARMS.forEach(a=>{if(tops[a]!=null){tot[a]++; if(String(tops[a])===String(ch))cor[a]++;}});
 });
 let s=`labelled real-match: ${n}  | NONE: ${none}  | BAD: ${bad}\n`;
 s+=ARMS.map(a=>`${a}: ${cor[a]}/${tot[a]}${tot[a]?(' ('+(100*cor[a]/tot[a]).toFixed(0)+'%)'):''}`).join("   ");
 document.getElementById("tally").textContent=s;
}
function exp(){score(); document.getElementById("out").value=JSON.stringify(choice,null,0);}
function cp(){exp();const o=document.getElementById("out");o.select();document.execCommand("copy");}
</script></body></html>"""

if __name__=="__main__": main()

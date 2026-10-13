#!/usr/bin/env python
"""Visual inspection #1 — part MASKS + visibility scores on real football crops (arm C, 8-part).
Re-runs arm C on selected dets to get the SPATIAL part masks (out[7]['parts'] = [1,8,96,32]) and the
scalar visibility (out[1]['parts'] = [1,8]). Owner eyeballs: is each part mask on the right body region,
and is the visibility number sensible vs what's actually visible? Directly tests the 'vis head broken'
claim (L-feet masked 83%). Run: .venv/Scripts/python.exe scripts/probe_bpbreid/visual_inspect_masks.py
Output -> data/experiments/stage2b_arms_2026-06-28/visual_inspect/masks/
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch, numpy as np, cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.probe_lib import load_bpbreid_model
from src.exp_det_track.stage_2b_embed import _preprocess_crop

_REPO=Path(__file__).resolve().parents[2]
BASE=_REPO/"data/experiments/stage2b_arms_2026-06-28"
VIDEO=_REPO/"data/test/test_1.mp4"
# arm -> (embeddings folder, checkpoint, part names). Both part-models covered ("all arms").
ARMS={
 "C":("test1_armC_occduke8","bpbreid_occluded_duke_hrnet32.pth",
      ["head","L-arm","R-arm","torso","L-leg","R-leg","L-feet","R-feet"]),
 "B":("test1_armB_duke5","bpbreid_dukemtmcreid_hrnet32_10669.pth",
      ["head","up-torso","lo-torso","legs","feet"]),
}
ARM=sys.argv[1] if len(sys.argv)>1 else "C"
EMBF,CKPT,PARTS=ARMS[ARM]
OUT=BASE/f"visual_inspect/masks_{ARM}"

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    emb=pd.read_parquet(BASE/f"{EMBF}/pipeline/stage_2b_embeddings.parquet")
    emb=emb[emb.embed_valid].copy()
    nms=pd.read_parquet(BASE/"run_test1_base/pipeline/stage_2_nms_detections.parquet")
    nms=nms[nms.nms_kept][["frame_id","det_idx","x1","y1","x2","y2"]]
    emb["minvis"]=[float(np.asarray(v,np.float32).min()) for v in emb.part_visibility]  # most-masked part
    m=emb.merge(nms,on=["frame_id","det_idx"]); m["h"]=m.y2-m.y1
    # selection: 4 big w/ a part 'invisible', 4 big w/ all-high, 4 small — tests the claim + size effect
    big=m[m.h>180]; small=m[(m.h>=96)&(m.h<130)]
    sel=pd.concat([
        big[big.minvis<0.3].head(4), big[big.minvis>0.7].head(4), small.head(4)
    ]).drop_duplicates(["frame_id","det_idx"]).reset_index(drop=True)
    need={}
    for r in sel.itertuples(index=False): need.setdefault(int(r.frame_id),[]).append(r)
    dev=torch.device("cpu")
    model,K,D,ih,iw,_=load_bpbreid_model(_REPO/"models/reid"/CKPT,
                                          _REPO/"models/reid/hrnetv2_w32_imagenet_pretrained.pth",dev)
    cap=cv2.VideoCapture(str(VIDEO)); fi=-1; tiles=[]
    while True:
        ok,fr=cap.read()
        if not ok: break
        fi+=1
        if fi not in need: continue
        for r in need[fi]:
            x1,y1,x2,y2=max(0,int(r.x1)),max(0,int(r.y1)),min(fr.shape[1],int(r.x2)),min(fr.shape[0],int(r.y2))
            crop=fr[y1:y2,x1:x2]
            if crop.size==0: continue
            x=torch.from_numpy(_preprocess_crop(crop,ih,iw)[None]).float()
            with torch.no_grad(): out=model(x)
            masks=out[7]["parts"][0].cpu().numpy()       # [8,96,32]
            vis=out[1]["parts"][0].cpu().numpy()         # [8]
            Hd=300; cc=cv2.resize(crop,(int(crop.shape[1]*Hd/crop.shape[0]),Hd))
            cc=cv2.copyMakeBorder(cc,30,4,4,4,cv2.BORDER_CONSTANT,value=(20,20,20))
            cv2.putText(cc,f"f{fi} d{int(r.det_idx)} H={int(r.h)}",(4,20),cv2.FONT_HERSHEY_SIMPLEX,0.5,(60,230,255),1,cv2.LINE_AA)
            panels=[cc]
            for k in range(len(PARTS)):
                mk=masks[k]; mk=(mk-mk.min())/(mk.max()-mk.min()+1e-9)
                mk=cv2.resize((mk*255).astype(np.uint8),(cc.shape[1]-8,Hd))
                heat=cv2.applyColorMap(mk,cv2.COLORMAP_JET)
                base=cv2.resize(crop,(cc.shape[1]-8,Hd))
                ov=cv2.addWeighted(base,0.45,heat,0.55,0)
                tag="MASKED" if vis[k]<0.5 else ""
                col=(0,0,255) if vis[k]<0.5 else (0,230,0)
                ov=cv2.copyMakeBorder(ov,30,4,4,4,cv2.BORDER_CONSTANT,value=(20,20,20))
                cv2.putText(ov,f"{PARTS[k]} v={vis[k]:.2f} {tag}",(4,20),cv2.FONT_HERSHEY_SIMPLEX,0.45,col,1,cv2.LINE_AA)
                panels.append(ov)
            tiles.append(np.hstack(panels))
    cap.release()
    if tiles:
        W=max(t.shape[1] for t in tiles)
        tiles=[cv2.copyMakeBorder(t,0,0,0,W-t.shape[1],cv2.BORDER_CONSTANT,value=(20,20,20)) for t in tiles]
        for i,t in enumerate(tiles): cv2.imwrite(str(OUT/f"mask_{i:02d}.png"),t)
        cv2.imwrite(str(OUT/"mask_ALL.png"),np.vstack(tiles))
        print(f"[masks] wrote {len(tiles)} crop rows -> {OUT} (mask_ALL.png = full sheet)")

if __name__=="__main__": main()

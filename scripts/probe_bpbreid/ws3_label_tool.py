#!/usr/bin/env python
"""WS-research Component 3 — interactive HTML labeller for the 36 recovered merges.

Builds a self-contained HTML tool (like scripts/probe_bpbreid/build_label_tool.py) so the owner can label
each MULTICUT-on-GREEDY recovered merge SAME / DIFF / UNSURE in-browser and export the verdicts, instead of
hand-editing multicut_extra_merges.json.

CROP QUALITY (owner feedback 2026-07-12): the earlier per-event single-frame crops were unjudgeable —
arms-only boxes, multi-person boxes, truncated half-crops, empty boxes. This tool fixes both axes:
  * TRACKLET-LEVEL: shows up to K quality crops per tracklet, spread across the tracklet's lifespan (one
    per temporal bucket), so even if some detections are bad there are clean ones to judge identity by.
  * QUALITY-SELECTED: each candidate crop is scored from the phase-0 i03 flags (crop_multi_person,
    crop_trunc_frac, crop_min_size, crop_blur_var, crop_badness) + a min-height gate (drops arm/sliver
    boxes); the best crop per time-bucket is chosen. Crops carry a small context margin (not zoomed to
    the raw box).

Out -> data/experiments/wsresearch_2026-07-12/component3_multicut/label_tool.html
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws3_label_tool.py
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from scripts.probe_bpbreid.ws_crops import (
    load_quality, track_rows, select_track_crops, extract_crops, K_DEFAULT,
)

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5 = PIPE / "stage_5_tracks_merged.parquet"
I03 = _REPO / "data/experiments/phase0_2026-07-11/i03_crop_flags.parquet"
MC = _REPO / "data/experiments/wsresearch_2026-07-12/component3_multicut"
REC = MC / "recovered_merges.csv"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT = MC / "label_tool.html"


def _to_uri(bgr):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 78])
    return ("data:image/jpeg;base64," + base64.b64encode(buf).decode()) if ok else None


def main():
    rec = pd.read_csv(REC)
    s5 = pd.read_parquet(S5)
    orig = s5[s5.box_source == "original"]
    qual = load_quality(I03)
    trk = track_rows(orig)
    span = {t: (rows[0][0], rows[-1][0]) for t, rows in trk.items()}

    def _gap(a, b):
        a0, a1 = span[a]; b0, b1 = span[b]
        if a1 < b0:
            return b0 - a1
        if b1 < a0:
            return a0 - b1
        return 0

    involved = sorted(set(rec.a) | set(rec.b))
    picks = {t: select_track_crops(trk[t], qual, k=K_DEFAULT) for t in involved}
    bgr = extract_crops(picks, VIDEO)
    imgs = {k: _to_uri(v) for k, v in bgr.items()}

    merges = []
    for r in rec.itertuples(index=False):
        a, b = int(r.a), int(r.b)
        crops_a = [dict(f=f, img=imgs.get((a, f))) for _s, f, _box, _q in picks[a] if imgs.get((a, f))]
        crops_b = [dict(f=f, img=imgs.get((b, f))) for _s, f, _box, _q in picks[b] if imgs.get((b, f))]
        merges.append(dict(a=a, b=b, cos=round(float(r.cos), 4), gap=_gap(a, b),
                           copres=int(r.copresent_frames), conf=str(r.confidence),
                           crops_a=crops_a, crops_b=crops_b))
    merges.sort(key=lambda m: -m["cos"])

    data = json.dumps(dict(merges=merges))
    html = _HTML.replace("__DATA__", data)
    OUT.write_text(html, encoding="utf-8")
    n_crops = sum(len(m["crops_a"]) + len(m["crops_b"]) for m in merges)
    print("[ws3-label] %d merges, %d tracklets, %d crops -> %s (%.1f MB)"
          % (len(merges), len(involved), n_crops, OUT, OUT.stat().st_size / 1e6))


_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>WS-merge recovered-merge labeller</title>
<style>
 body{background:#0f0f0f;color:#eee;font-family:system-ui,Arial;margin:0;padding:10px}
 #bar{position:sticky;top:0;background:#0f0f0f;padding:8px;border-bottom:1px solid #333;z-index:9}
 button{font-size:14px;padding:6px 12px;margin-right:6px;cursor:pointer}
 #tally{font-family:monospace;margin-top:6px;font-size:13px;color:#9f9}
 .m{border:1px solid #2a2a2a;border-radius:8px;margin:12px 0;padding:8px;background:#161616}
 .m.done{border-color:#2c2}
 .row{white-space:nowrap;overflow-x:auto;padding:4px 0}
 .row img{height:170px;border-radius:4px;margin-right:5px;vertical-align:top;border:2px solid #333}
 .ta img{border-color:#2aa5c0}.tb img{border-color:#e08828}
 .cap{font-size:11px;color:#9cf;font-family:monospace}
 .hdr{font-size:15px;margin:2px 0 6px}
 .high{color:#6f6}.marginal{color:#fd6}
 .opts button.same{background:#13401a;color:#cfc}.opts button.diff{background:#401313;color:#fcc}
 .opts button.unsure{background:#3a3a13;color:#ffc}
 .opts button.sel{outline:3px solid #fff}
 #out{width:100%;height:110px;background:#000;color:#6f6;font-family:monospace;margin-top:6px}
</style></head><body>
<div id="bar">
 <h3 style="margin:4px 0">WS-merge recovered-merge labeller — is tracklet A the SAME player as tracklet B?</h3>
 <span style="font-size:12px;color:#999">Each tracklet shows up to 6 quality-selected crops across its lifespan.
 SAME = genuine recovery · DIFF = look-alike (would be HARM) · UNSURE. The <b>marginal</b> (yellow) merges decide the verdict.</span>
 <div><button onclick="exp()">Export + score</button><button onclick="cp()">Copy JSON</button></div>
 <div id="tally"></div><textarea id="out" placeholder="export appears here"></textarea>
</div>
<div id="root"></div>
<script>
const D=__DATA__; const choice={};
const root=document.getElementById("root");
D.merges.forEach((m,i)=>{
 const div=document.createElement("div"); div.className="m"; div.id="m"+i;
 let h=`<div class="hdr">Merge ${i}: t${m.a} &harr; t${m.b} &nbsp; cos=<b>${m.cos}</b> &nbsp; gap=${m.gap}f &nbsp; copresent=${m.copres} &nbsp; <span class="${m.conf}">[${m.conf}]</span></div>`;
 h+=`<div class="cap">tracklet A = t${m.a}</div><div class="row ta">`+m.crops_a.map(c=>`<span><img src="${c.img}"><div class="cap">f${c.f}</div></span>`).join("")+`</div>`;
 h+=`<div class="cap">tracklet B = t${m.b}</div><div class="row tb">`+m.crops_b.map(c=>`<span><img src="${c.img}"><div class="cap">f${c.f}</div></span>`).join("")+`</div>`;
 h+=`<div class="opts"><button class="same" data-m="${i}" data-v="SAME">SAME</button>`+
    `<button class="diff" data-m="${i}" data-v="DIFF">DIFF</button>`+
    `<button class="unsure" data-m="${i}" data-v="UNSURE">UNSURE</button></div>`;
 div.innerHTML=h; root.appendChild(div);
});
document.addEventListener("click",e=>{
 if(!e.target.dataset||e.target.dataset.m===undefined)return;
 const i=+e.target.dataset.m, v=e.target.dataset.v; choice[i]=v;
 document.querySelectorAll(`.opts button[data-m="${i}"]`).forEach(b=>b.classList.toggle("sel",b.dataset.v===v));
 document.getElementById("m"+i).classList.add("done");
 score();
});
function score(){
 let same=0,diff=0,unsure=0,n=0;
 D.merges.forEach((m,i)=>{const c=choice[i]; if(c===undefined)return; n++;
   if(c==="SAME")same++; else if(c==="DIFF")diff++; else unsure++;});
 const tracks_if_same=86; // greedy baseline
 document.getElementById("tally").textContent=
  `labelled ${n}/${D.merges.length}  |  SAME(recover)=${same}  DIFF(HARM avoided)=${diff}  UNSURE=${unsure}`+
  `   ->  if only SAME merges are applied, HARM from these = ${diff===0?'0 (clean)':diff}`;
}
function exp(){score(); const out=D.merges.map((m,i)=>({a:m.a,b:m.b,cos:m.cos,gap:m.gap,copres:m.copres,confidence:m.conf,verdict:choice[i]||""}));
 document.getElementById("out").value=JSON.stringify(out,null,0);}
function cp(){exp();const o=document.getElementById("out");o.select();document.execCommand("copy");}
score();
</script></body></html>"""


if __name__ == "__main__":
    main()

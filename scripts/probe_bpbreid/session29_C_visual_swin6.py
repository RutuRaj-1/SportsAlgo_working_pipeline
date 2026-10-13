#!/usr/bin/env python
"""
Session-29 — VISUAL PROOF of the swin6 (#8) appearance arm's per-event decisions.

For every owner-labelled REAL re-acq event (CLIP=test1, leakage-clean from_test2 model): show the
predecessor crop + the candidate crops the owner saw, each annotated with swin6's cosine (vis-weighted,
the winning config), the owner's TRUE pick outlined green, swin6's TOP pick marked, and a CORRECT / HARM
verdict + co-present tag. Correct matches first (proof it works), HARM last (honest). Self-contained HTML
(crops embedded as base64), open in any browser.

Run: ./.venv/Scripts/python.exe scripts/probe_bpbreid/session29_C_visual_swin6.py
Out: data/experiments/stage2b_arms_2026-06-28/visual_inspect/swin6_visual_proof.html
"""
from __future__ import annotations
import base64, json, sys
from pathlib import Path
import numpy as np, cv2, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import (
    aS, aP, load, A_, M_, D_, E_, cosp, BASE, CLIP, VIDEO, MAX_GAP, MAX_DIST, MAX_CAND,
)
from scripts.probe_bpbreid.session29_C_shipgate_swin6 import SWIN_ARM, LABELS


def build():
    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    rA, rB, rC = load("armA_prtreid"), load("armB_duke5"), load("armC_occduke8")
    rG = load(SWIN_ARM)
    aA, aB, aC, aG, info = {}, {}, {}, {}, {}
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        EA, VA, EB, VB, EC, VC, EG, VG = [], [], [], [], [], [], [], []
        for r in g.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]); VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]); VB.append(rB[k][1])
            if k in rC: EC.append(rC[k][0]); VC.append(rC[k][1])
            if k in rG: EG.append(rG[k][0]); VG.append(rG[k][1])
        if not EC: continue
        aA[t] = aS(np.array(EA), np.array(VA)) if EA else None
        aB[t] = aP(np.array(EB), np.array(VB)) if EB else None
        aC[t] = aP(np.array(EC), np.array(VC))
        aG[t] = aP(np.array(EG), np.array(VG)) if EG else None
        mid = g.iloc[len(g) // 2]
        info[t] = dict(f0=int(g.frame_id.iloc[0]), f1=int(g.frame_id.iloc[-1]),
                       b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
                       b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float),
                       repf=int(mid.frame_id), repb=mid[["x1", "y1", "x2", "y2"]].values.astype(float))
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    ev = [(a, b) for a in T for b in T if a != b
          and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
          and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST]

    def cohortF(a, co):
        cm = np.stack([cosp(aC[a][0], aC[c][0]) for c in co]); w = cm.std(0); s = w.sum()
        K = len(aC[a][0]); return w / s if s > 1e-9 else np.ones(K) / K

    def sims(a, c, wF):
        sa = A_(aA[a], aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb = M_(aB[a], aB[c]) if aB.get(a) and aB.get(c) else None
        return dict(A=sa, B=sb, C=M_(aC[a], aC[c]), D=D_(aC[a], aC[c]),
                    E=E_(aC[a], aC[c]), F=float((wF * cosp(aC[a][0], aC[c][0])).sum()))
    return aC, aG, info, T, ev, cohortF, sims


def swin(aG, a, c):
    """swin6 similarity for display: vis-weighted (winning config); fall back to vis-free if masked-out."""
    vw = M_(aG[a], aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None
    if vw is not None and not (isinstance(vw, float) and np.isnan(vw)):
        return vw, "vw"
    vf = E_(aG[a], aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None
    return (vf, "vf*") if vf is not None else (None, "-")


def main():
    aC, aG, info, T, ev, cohortF, sims = build()
    events, need = [], set()
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None or ch in ("BAD", "NONE"):
            continue
        ch = int(ch)
        sf = info[b]["f0"]; dist = [t for t in T if t not in (a, b) and info[t]["f0"] <= sf <= info[t]["f1"]]
        co = [b] + dist; wF = cohortF(a, co)
        scored = [(d, max([v for v in sims(a, d, wF).values() if v is not None] + [0])) for d in dist]
        scored.sort(key=lambda x: -x[1])
        cand = [b] + [d for d, _ in scored[:MAX_CAND - 1]]
        if ch not in cand:
            continue
        rows = []
        for c in cand:
            sv, tag = swin(aG, a, c)
            rows.append(dict(tid=int(c), sim=(round(sv, 3) if sv is not None else None), tag=tag,
                             true=(c == ch), copres=bool(info[c]["f0"] - info[a]["f1"] <= 0)))
        rows.sort(key=lambda r: (-(r["sim"] if r["sim"] is not None else -9)))
        top = rows[0]["tid"] if rows else None
        correct = (top == ch)
        events.append(dict(ei=ei, pred=int(a), gap=int(info[b]["f0"] - info[a]["f1"]),
                           copres=bool(info[ch]["f0"] - info[a]["f1"] <= 0),
                           correct=correct, true=int(ch), rows=rows))
        need.add(a); need.update(cand)

    # rep crop per track -> base64 jpeg (single video pass)
    by_frame = {}
    for t in need:
        by_frame.setdefault(info[t]["repf"], []).append(t)
    crops = {}; cap = cv2.VideoCapture(str(VIDEO)); fi = -1
    while True:
        ok, fr = cap.read()
        if not ok: break
        fi += 1
        if fi not in by_frame: continue
        for t in by_frame[fi]:
            bb = info[t]["repb"]
            x1, y1 = max(0, int(bb[0])), max(0, int(bb[1]))
            x2, y2 = min(fr.shape[1], int(bb[2])), min(fr.shape[0], int(bb[3]))
            c = fr[y1:y2, x1:x2]
            if c.size == 0: continue
            s = 170 / c.shape[0]; c = cv2.resize(c, (max(1, int(c.shape[1] * s)), 170))
            ok2, buf = cv2.imencode('.jpg', c, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok2: crops[int(t)] = "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    cap.release()

    # order: correct co-present first (proof), correct sequential, then HARM
    events.sort(key=lambda e: (e["correct"] is False, not e["copres"], e["ei"]))
    n = len(events); ncor = sum(e["correct"] for e in events); ncop = sum(e["copres"] for e in events)
    payload = json.dumps(dict(events=events, crops={str(k): v for k, v in crops.items()},
                              n=n, ncor=ncor, ncop=ncop))
    out = BASE / "visual_inspect/swin6_visual_proof.html"
    out.write_text(_HTML.replace("__DATA__", payload), encoding="utf-8")
    print(f"[visual] events={n} correct={ncor} co-present={ncop} tracks_crop={len(crops)} -> {out} "
          f"({out.stat().st_size/1e6:.1f} MB)")


_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><title>swin6 (#8) visual proof</title>
<style>
 body{background:#0d0d0d;color:#eee;font-family:system-ui,Arial;margin:0;padding:12px}
 h1{font-size:18px;margin:4px 0}
 #sum{font-family:monospace;color:#9f9;margin:6px 0 14px;font-size:13px}
 .ev{border:1px solid #262626;border-radius:8px;margin:10px 0;padding:8px;background:#151515}
 .hd{font-family:monospace;font-size:13px;margin-bottom:6px}
 .ok{color:#5c5} .bad{color:#f66} .cop{color:#fc6}
 .pred{display:inline-block;vertical-align:top;border:2px solid #3cf;border-radius:6px;padding:4px;margin-right:14px;text-align:center}
 .cand{display:inline-block;vertical-align:top;border:2px solid #333;border-radius:6px;padding:4px;margin:3px;text-align:center}
 .cand.true{border-color:#2c2} .cand.top{box-shadow:0 0 0 2px #fff inset}
 .cand.topbad{border-color:#f55}
 img{height:150px;border-radius:4px;display:block}
 .lab{font-size:12px;margin:2px 0;color:#9cf} .sim{font-family:monospace;font-size:13px}
 .tag{font-size:10px;color:#fc6}
</style></head><body>
<h1>swin6 (#8) appearance arm — visual proof of per-event decisions</h1>
<div id="sum"></div>
<div id="root"></div>
<script>
const D=__DATA__;
document.getElementById('sum').textContent =
  `${D.ncor}/${D.n} correct (top swin6 candidate = owner's true pick) · ${D.ncop} of ${D.n} are CO-PRESENT (same-kit teammate on screen at the same time) · score = swin6 vis-weighted cosine (vf* = vis-free fallback when all parts masked)`;
const root=document.getElementById('root');
function crop(t){return D.crops[String(t)]||''}
for(const e of D.events){
  const div=document.createElement('div'); div.className='ev';
  const v = e.correct? `<span class="ok">✓ CORRECT</span>` : `<span class="bad">✗ HARM (swin6 top ≠ owner pick)</span>`;
  const cp = e.copres? ` · <span class="cop">CO-PRESENT</span>`:'';
  div.innerHTML = `<div class="hd">event ${e.ei} · gap ${e.gap}f${cp} · ${v}</div>`;
  const pred=document.createElement('div'); pred.className='pred';
  pred.innerHTML=`<img src="${crop(e.pred)}"><div class="lab">predecessor<br>track ${e.pred}</div>`;
  div.appendChild(pred);
  e.rows.forEach((r,i)=>{
    const c=document.createElement('div');
    let cls='cand'+(r.true?' true':'')+((i===0&&e.correct)?' top':'')+((i===0&&!e.correct)?' topbad':'');
    c.className=cls;
    const s = r.sim===null? '—' : r.sim.toFixed(3);
    const mark = r.true? '✔ owner pick' : (i===0? (e.correct?'swin top':'swin top ✗'):'');
    c.innerHTML=`<img src="${crop(r.tid)}"><div class="sim">${s} <span class="tag">${r.tag}</span></div>`+
                `<div class="lab">track ${r.tid}${r.copres?' · co-pres':''}<br>${mark}</div>`;
    div.appendChild(c);
  });
  root.appendChild(div);
}
</script></body></html>"""


if __name__ == "__main__":
    main()

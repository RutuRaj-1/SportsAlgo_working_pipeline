#!/usr/bin/env python
"""
jersey_make_labeler.py - build a self-contained HTML labelling tool for the jersey tracklets.
Embeds every crop as base64, lets the owner set team + player per track-id, exports JSON in
the exact format jersey_probe_score.py reads. THROWAWAY.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_make_labeler.py
Output -> data/experiments/jersey_probe/jersey_labeler.html  (open in a browser)
"""
from __future__ import annotations
import base64, json
from pathlib import Path
import pandas as pd

_JD = Path(__file__).resolve().parents[2] / "data" / "experiments" / "jersey_probe"
_CR = _JD / "crops"


def main():
    guess = {}
    cf = _JD / "candidates.csv"
    if cf.exists():
        for r in pd.read_csv(cf).itertuples(index=False):
            guess[int(r.track_id)] = str(r.guess)

    tiles = []
    for p in sorted(_CR.glob("t*.png"), key=lambda x: int(x.stem[1:])):
        tid = int(p.stem[1:])
        b64 = base64.b64encode(p.read_bytes()).decode()
        tiles.append({"id": tid, "b64": b64, "guess": guess.get(tid, "OTHER")})
    # sort by guessed team so same-jersey players sit together
    order = {"RED": 0, "BLUE": 1, "OTHER": 2}
    tiles.sort(key=lambda t: (order.get(t["guess"], 9), t["id"]))

    data_json = json.dumps(tiles)
    html = """<!doctype html><html><head><meta charset="utf-8"><title>Jersey labeller</title>
<style>
 body{background:#111;color:#eee;font-family:system-ui,Arial;margin:0;padding:12px}
 h2{margin:6px 0}
 #bar{position:sticky;top:0;background:#111;padding:8px 0;border-bottom:1px solid #333;z-index:5}
 button{font-size:15px;padding:7px 14px;margin-right:8px;cursor:pointer}
 #grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;margin-top:10px}
 .tile{background:#1c1c1c;border:1px solid #333;border-radius:6px;padding:6px;text-align:center}
 .tile img{height:200px;border-radius:4px;background:#000}
 .tid{font-weight:700;color:#3cf;font-size:15px}
 .gss{color:#888;font-size:11px}
 select,input{font-size:14px;margin-top:4px;width:92%}
 .RED{box-shadow:0 0 0 2px #b33 inset}.BLUE{box-shadow:0 0 0 2px #36c inset}
 #out{width:100%;height:150px;background:#000;color:#6f6;font-family:monospace;margin-top:8px}
 .done{outline:3px solid #2c2}
</style></head><body>
<div id="bar">
 <h2>Jersey tracklet labeller &mdash; set TEAM + PLAYER for each track-id (same player number on fragments = grouped)</h2>
 <button onclick="exp()">Export JSON</button>
 <button onclick="cp()">Copy JSON</button>
 <span id="cnt"></span>
 <div>Save the JSON as <b>data/experiments/jersey_probe/jersey_labels.json</b> (or paste it back to Claude).</div>
 <textarea id="out" placeholder="exported JSON appears here"></textarea>
</div>
<div id="grid"></div>
<script>
const TILES=__DATA__;
const teams=["","RED","BLUE","OTHER"];
const g=document.getElementById("grid");
TILES.forEach(t=>{
 const d=document.createElement("div"); d.className="tile "+t.guess; d.dataset.id=t.id;
 const teamOpts=teams.map(x=>`<option ${x===t.guess?"selected":""}>${x}</option>`).join("");
 d.innerHTML=`<div class="tid">t${t.id}</div><div class="gss">guess ${t.guess}</div>
  <img src="data:image/png;base64,${t.b64}"><br>
  <select class="team">${teamOpts}</select>
  <input class="plr" placeholder="player e.g. 9 / gk / skip">`;
 g.appendChild(d);
});
function collect(){
 const res={}; let n=0;
 document.querySelectorAll(".tile").forEach(d=>{
  const team=d.querySelector(".team").value.trim();
  const plr=d.querySelector(".plr").value.trim();
  const id=parseInt(d.dataset.id);
  if(!team||!plr||plr.toLowerCase()==="skip"){d.classList.remove("done");return;}
  d.classList.add("done"); n++;
  res[team]=res[team]||{}; res[team][plr]=res[team][plr]||[]; res[team][plr].push(id);
 });
 document.getElementById("cnt").textContent=n+" / "+TILES.length+" labelled";
 return res;
}
function exp(){document.getElementById("out").value=JSON.stringify(collect(),null,1);}
function cp(){exp();const o=document.getElementById("out");o.select();document.execCommand("copy");}
</script></body></html>"""
    html = html.replace("__DATA__", data_json)
    out = _JD / "jersey_labeler.html"
    out.write_text(html, encoding="utf-8")
    mb = out.stat().st_size / 1e6
    print(f"[labeler] {len(tiles)} crops -> {out}  ({mb:.1f} MB). Open in a browser.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""PURITY metric — two-arm ID-switch detector for the 15 LONG tracks of the reconciled stack.

    python scripts/pod_purity.py                 # detect + render flags + build HTML (recon_4071)
    python scripts/pod_purity.py --no-render      # table + manifest only (fast; no video read)

MEASUREMENT-ONLY (session-34 SPEC `docs/data/changes/2026-07-18_session34_SPEC_purity_metric.md`).
Read-only over parquets. No default flipped, no pod, no commit, nothing in the shipped pipeline changes.

WHY (do not skip to a lever): `frags/player` is MASS-BLIND — 15 long tracks (>=300f) carry 91.4% of rows
for 14 players (~one track/player), and the 4.071 headline is dominated by 36 sliver tracks holding 2.5%
of rows. The real quality question is the PURITY of the 15 long tracks: a mid-track ID switch in a 1450f
track is a far worse defect than the whole sliver field — and it scores BETTER on frags. This script FLAGS
switch candidates for owner review; the owner labels them SWITCH/CLEAN/UNSURE (STEP 2), then purity =
confirmed SWITCH / long-track is computed (STEP 3).

Two-arm UNION detector (a long track is FLAGGED if EITHER arm fires):
  arm 1 — appearance seam: the SHIPPED stage_5c splitter math (`find_deepest_seam` reusing
          `aggregate_track_parts` + `masked_mean_cosine`); flag if the deepest seam cos < PURITY_SEAM_THRESHOLD.
          BLIND to same-kit swaps (cosine does not drop) — that is WHY arm 2 exists.
  arm 2 — geometric crossing + kinematic teleport (T1 method): a crossing (IoU>PURITY_CROSSING_IOU with
          ANOTHER track) across which the long track's box TELEPORTS (step > N_MED x its own median AND
          >= H_MULT x box-height). Appearance-free by construction — catches same-kit box-teleport swaps.

STEP 1 output (this script): per-track flag table (owner_verdict blank) + one montage mp4 & filmstrip per
flag + an HTML assessment page under data/experiments/<run>/purity_flags/ + a flags manifest JSON.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    PURITY_LONG_TRACK_MIN_F, PURITY_SEAM_THRESHOLD, PURITY_CROSSING_IOU,
    PURITY_TELEPORT_H_MULT, PURITY_TELEPORT_N_MED, PURITY_MONTAGE_WINDOW_F,
    STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE, REID_APP_EMBED_BACKEND,
)
from src.exp_det_track.postprocess.reid_appearance import load_embeddings
from src.exp_det_track.postprocess.tracklet_split import _per_det_app, find_deepest_seam

# Control (SPEC §7.1): the exact 15 tracks >=300f the handoff isolates. If these lengths do not
# reproduce, the script is reading the wrong thing — STOP.
EXPECTED_LONG_LENS = [1450, 1311, 1267, 1160, 1133, 1100, 1006, 960, 943, 924, 875, 810, 769, 469, 450]


# ---------------------------------------------------------------------------
def iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1); ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


# ---- ARM 1 — appearance seam (shipped stage_5c math, reused verbatim) -------
def arm1_seam(grp, emb_by_key):
    """Deepest appearance seam for one long track's ORIGINAL detections.

    Reuses the SHIPPED `_per_det_app` + `find_deepest_seam` (which call `aggregate_track_parts` +
    `masked_mean_cosine`) — the exact functions stage_5c_split / I0-2 use. Guards mirror the splitter:
    >= STAGE5_SPLIT_MIN_DETS embed-valid dets, each side >= STAGE5_SPLIT_MIN_SIDE. Returns a dict with
    seam_cos / seam_frame / flag, or a skip reason when the track cannot be tested."""
    g = grp.sort_values("frame_id")
    dets = []  # (frame_id, app)
    for r in g.itertuples(index=False):
        ea = emb_by_key.get((int(r.frame_id), int(r.src_det_idx)))
        if ea is None:
            continue
        dets.append((int(r.frame_id), _per_det_app(ea[0], ea[1])))
    n_emb = len(dets)
    if n_emb < STAGE5_SPLIT_MIN_DETS:
        return {"tested": False, "reason": f"n_emb {n_emb} < {STAGE5_SPLIT_MIN_DETS}", "n_emb": n_emb,
                "flag": False, "seam_cos": None, "seam_frame": None}
    apps = [d[1] for d in dets]
    seam_cos, seam_k = find_deepest_seam(apps, STAGE5_SPLIT_MIN_SIDE)
    if seam_k is None:
        return {"tested": True, "reason": "no valid split", "n_emb": n_emb,
                "flag": False, "seam_cos": None, "seam_frame": None}
    seam_frame = dets[seam_k][0]  # frame of the first det in the LATER segment (= splitter's split_frame)
    return {"tested": True, "reason": "", "n_emb": n_emb, "flag": bool(seam_cos < PURITY_SEAM_THRESHOLD),
            "seam_cos": float(seam_cos), "seam_frame": int(seam_frame)}


# ---- ARM 2 — geometric crossing + kinematic teleport (T1, ported) ----------
def _teleport_steps(g):
    """Per-track velocity-anomalous + player-scale teleport steps on ADJACENT original frames.

    A real switch teleports a box a player-scale distance onto another player. A step qualifies iff it is
    BOTH velocity-anomalous (> PURITY_TELEPORT_N_MED x the track's own median adjacent step) AND large in
    player-height units (>= PURITY_TELEPORT_H_MULT x box height) — T1's twin gates. Returns a list of
    (frame_after, mag_h, dist_px) for each qualifying step (frame_after = f[i+1], where the box lands)."""
    g = g.sort_values("frame_id").reset_index(drop=True)
    f = g.frame_id.to_numpy()
    cx = (g.x1 + g.x2).to_numpy() * 0.5
    cy = (g.y1 + g.y2).to_numpy() * 0.5
    h = (g.y2 - g.y1).to_numpy()
    adj = np.where(np.diff(f) == 1)[0]
    if len(adj) < 4:
        return []
    step = np.hypot(np.diff(cx), np.diff(cy))
    med = max(float(np.median(step[adj])), 1e-6)
    out = []
    for i in adj:
        d = float(step[i])
        if d <= PURITY_TELEPORT_N_MED * med:
            continue
        mag_h = d / max(float(h[i]), 1e-6)
        if mag_h >= PURITY_TELEPORT_H_MULT:
            out.append((int(f[i + 1]), float(mag_h), d))
    return out


def _crossings_for(tid, orig, by_frame):
    """Contiguous crossing episodes (a,b,start,end) where long track `tid` overlaps ANOTHER track at
    IoU > PURITY_CROSSING_IOU. Built from ORIGINAL detections only."""
    frames = sorted(f for f in by_frame if any(t == tid for t, *_ in by_frame[f]))
    pair_frames = {}  # partner_tid -> set(frames)
    for f in frames:
        items = by_frame[f]
        mine = [b for (t, *b) in items if t == tid]
        if not mine:
            continue
        me = mine[0]
        for (t2, *b2) in items:
            if t2 == tid:
                continue
            if iou(me, b2) > PURITY_CROSSING_IOU:
                pair_frames.setdefault(int(t2), set()).add(f)
    episodes = []
    for partner, fs in pair_frames.items():
        fs = sorted(fs)
        s = prev = fs[0]
        for f in fs[1:]:
            if f == prev + 1:
                prev = f
            else:
                episodes.append((tid, partner, s, prev)); s = prev = f
        episodes.append((tid, partner, s, prev))
    return episodes


def _max_step_in_window(grp, s, e):
    """Largest adjacent-frame step (mag in player-heights) of the track within [s, e+1]. For the
    audit near-miss: the most kinematically-suspicious moment of a crossing even when it is below the
    teleport gate. Returns (frame_after, mag_h, dist_px) or None."""
    g = grp.sort_values("frame_id").reset_index(drop=True)
    f = g.frame_id.to_numpy()
    cx = (g.x1 + g.x2).to_numpy() * 0.5; cy = (g.y1 + g.y2).to_numpy() * 0.5
    h = (g.y2 - g.y1).to_numpy()
    best = None
    for i in range(len(f) - 1):
        if f[i + 1] != f[i] + 1:
            continue
        if not (s <= f[i + 1] <= e + 1):
            continue
        d = float(np.hypot(cx[i + 1] - cx[i], cy[i + 1] - cy[i]))
        mag_h = d / max(float(h[i]), 1e-6)
        if best is None or mag_h > best[1]:
            best = (int(f[i + 1]), float(mag_h), d)
    return best


def arm2_crossing_teleport(tid, grp, orig, by_frame):
    """Two-arm-2 outputs on one long track:
      flags     — crossings across which the box TELEPORTS the full gate (tripped; feed the headline).
      nearmiss  — the single most-suspicious crossing (max coincident step) BELOW the gate, for the owner
                  to eyeball (this is where a same-kit smooth-follow swap would hide — the arm-1 blind spot).
    Returns (flags, nearmiss_or_None)."""
    episodes = _crossings_for(tid, orig, by_frame)
    if not episodes:
        return [], None
    teleports = _teleport_steps(grp)
    flags = []
    for (a, partner, s, e) in episodes:
        hit = [tp for tp in teleports if s <= tp[0] <= e + 1]  # teleport across the crossing (GAP-tolerant 1f)
        if not hit:
            continue
        tp = max(hit, key=lambda x: x[1])
        flags.append({"partner": int(partner), "cross_start": int(s), "cross_end": int(e),
                      "switch_frame": int(tp[0]), "mag_h": round(float(tp[1]), 2), "dist_px": round(float(tp[2]), 1)})
    # near-miss: crossing whose coincident step is largest (regardless of gate)
    best = None
    for (a, partner, s, e) in episodes:
        st = _max_step_in_window(grp, s, e)
        if st is None:
            continue
        if best is None or st[1] > best["mag_h"]:
            best = {"partner": int(partner), "cross_start": int(s), "cross_end": int(e),
                    "switch_frame": int(st[0]), "mag_h": round(float(st[1]), 2), "dist_px": round(float(st[2]), 1),
                    "n_crossings": len(episodes)}
    return flags, best


# ---------------------------------------------------------------------------
# Rendering (montage mp4 + cropped filmstrip). Original detections only, sliver_demo style.
# ---------------------------------------------------------------------------
def _draw_frame(img, frame_rows, tid, partner):
    import cv2
    F = cv2.FONT_HERSHEY_SIMPLEX
    for (t, x1, y1, x2, y2) in frame_rows:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        if t == tid:
            col, th = (60, 60, 255), 4          # long track = RED
        elif partner is not None and t == partner:
            col, th = (255, 160, 40), 4         # crossing partner = BLUE
        else:
            col, th = (150, 150, 150), 1        # everything else = grey
        cv2.rectangle(img, p1, p2, col, th)
        cv2.putText(img, str(t), (p1[0], max(12, p1[1] - 5)), F, 0.5, col, 2, cv2.LINE_AA)


def _put(img, txt, y, col=(255, 255, 255), s=0.7, th=2):
    import cv2
    F = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, txt, (14, y), F, s, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, txt, (14, y), F, s, col, th, cv2.LINE_AA)


def render_flag(cap, by_frame, flag, out_dir):
    """Render one flag: a full-frame montage mp4 (global context) + a cropped filmstrip PNG (zoom).
    Returns (mp4_name, strip_name)."""
    import cv2
    tid = flag["track_id"]; partner = flag.get("partner")
    sf = flag["switch_frame"]
    W_ = PURITY_MONTAGE_WINDOW_F
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    Wpx = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); Hpx = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = max(0, sf - W_); f1 = min(sf + W_ + 1, total)

    cap_txt = (f"track {tid}  |  {flag['arm']}  |  switch~f{sf}  |  " +
               (f"partner {partner}  mag {flag.get('mag_h')}h" if partner is not None
                else f"seam cos {flag.get('seam_cos')}"))

    # crop anchor = bbox of long-track + partner ORIGINAL boxes across the window, padded 40%.
    xs1, ys1, xs2, ys2 = [], [], [], []
    for f in range(f0, f1):
        for (t, x1, y1, x2, y2) in by_frame.get(f, []):
            if t == tid or (partner is not None and t == partner):
                xs1.append(x1); ys1.append(y1); xs2.append(x2); ys2.append(y2)
    if xs1:
        bx1, by1, bx2, by2 = min(xs1), min(ys1), max(xs2), max(ys2)
        pw, ph = (bx2 - bx1) * 0.4 + 20, (by2 - by1) * 0.4 + 20
        cx1 = int(max(0, bx1 - pw)); cy1 = int(max(0, by1 - ph))
        cx2 = int(min(Wpx, bx2 + pw)); cy2 = int(min(Hpx, by2 + ph))
    else:
        cx1, cy1, cx2, cy2 = 0, 0, Wpx, Hpx

    mp4_name = flag["flag_id"] + ".mp4"
    strip_name = flag["flag_id"] + ".jpg"
    vw = cv2.VideoWriter(str(out_dir / mp4_name), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (Wpx, Hpx))
    strip_targets = set(np.linspace(f0, f1 - 1, min(9, f1 - f0)).round().astype(int).tolist())
    strip_tiles = []

    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        rows = by_frame.get(f, [])
        _draw_frame(img, rows, tid, partner)
        live = "<< SWITCH FRAME" if f == sf else ""
        _put(img, cap_txt, 32, (60, 200, 255), 0.7, 2)
        _put(img, f"frame {f}   {live}", 60, (60, 60, 255) if f == sf else (200, 200, 200), 0.7, 2)
        vw.write(img)
        if f in strip_targets:
            tile = img[cy1:cy2, cx1:cx2].copy()
            if tile.size:
                h_t = 240
                w_t = max(1, int(tile.shape[1] * h_t / tile.shape[0]))
                tile = cv2.resize(tile, (w_t, h_t))
                bar = (0, 0, 255) if f == sf else (90, 90, 90)
                cv2.rectangle(tile, (0, 0), (w_t - 1, h_t - 1), bar, 3)
                cv2.putText(tile, f"f{f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(tile, f"f{f}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
                strip_tiles.append(tile)
    vw.release()
    if strip_tiles:
        strip = cv2.hconcat(strip_tiles)
        cv2.imwrite(str(out_dir / strip_name), strip, [cv2.IMWRITE_JPEG_QUALITY, 85])
    else:
        strip_name = None
    return mp4_name, strip_name


# ---------------------------------------------------------------------------
def build_html(run, tracks_table, flags, out_dir):
    """One self-contained assessment page: per-track table + one card per flag (video + filmstrip +
    metadata + SWITCH/CLEAN/UNSURE radios). An 'Export labels' button downloads the verdicts JSON that
    STEP 3 consumes."""
    rows = []
    for t in tracks_table:
        flagged = t["seam_flag"] or t["cross_flag"]
        cls = "flagged" if flagged else ""
        seam_mark = "●" if t["seam_flag"] else "·"
        cross_mark = "●" if t["cross_flag"] else "·"
        seam_cos = "" if t["seam_cos"] is None else f"{t['seam_cos']:.3f}"
        rows.append(
            f"<tr class='{cls}'><td>{t['track_id']}</td><td>{t['len_f']}</td>"
            f"<td>{t['density']:.3f}</td><td>{t['n_emb']}</td>"
            f"<td>{seam_mark}</td><td>{seam_cos}</td>"
            f"<td>{cross_mark}</td><td>{t['n_cross_flags']}</td>"
            f"<td class='verdict'></td></tr>")
    table_html = "\n".join(rows)

    def card(fl):
        fid = fl["flag_id"]
        strip = f"<img src='{fl['strip']}' loading='lazy' class='strip'>" if fl.get("strip") else ""
        poster = fl.get("strip") or ""
        video = (f"<video controls preload='none' width='720' poster='{poster}'>"
                 f"<source src='{fl['mp4']}' type='video/mp4'></video>") if fl.get("mp4") else ""
        if fl["arm"] == "crossing":
            gate = "TELEPORT ≥ gate" if fl["tripped"] else f"below {PURITY_TELEPORT_H_MULT}h gate"
            meta = (f"partner track <b>{fl['partner']}</b> · crossing f{fl['cross_start']}–{fl['cross_end']} · "
                    f"max step <b>{fl['mag_h']}h</b> ({fl['dist_px']}px) — {gate}")
        else:
            gate = f"seam &lt; {PURITY_SEAM_THRESHOLD:.2f}" if fl["tripped"] else f"seam ≥ {PURITY_SEAM_THRESHOLD:.2f} (clean)"
            meta = (f"deepest appearance seam cos <b>{fl['seam_cos']:.3f}</b> — {gate} · "
                    f"same track_id before/after (intra-track appearance change)")
        badge = "TRIPPED" if fl["tripped"] else "audit"
        return f"""
    <div class="card" id="card-{fid}">
      <h3>{html.escape(fid)} &nbsp;<span class="arm arm-{fl['arm']}">{fl['arm']}</span>
          <span class="badge {'trip' if fl['tripped'] else 'aud'}">{badge}</span></h3>
      <div class="m">track <b>{fl['track_id']}</b> · centre frame <b>{fl['switch_frame']}</b> · {meta}</div>
      {strip}
      {video}
      <div class="lab" data-flag="{fid}">
        <label><input type="radio" name="{fid}" value="SWITCH">SWITCH</label>
        <label><input type="radio" name="{fid}" value="CLEAN">CLEAN</label>
        <label><input type="radio" name="{fid}" value="UNSURE">UNSURE</label>
      </div>
    </div>"""

    tripped = [f for f in flags if f["tripped"]]
    seam_aud = [f for f in flags if not f["tripped"] and f["arm"] == "seam"]
    cross_aud = [f for f in flags if not f["tripped"] and f["arm"] == "crossing"]
    seam_aud.sort(key=lambda f: f["seam_cos"])            # closest to tripping first
    cross_aud.sort(key=lambda f: -f["mag_h"])             # largest step first

    sec = []
    if tripped:
        sec.append("<h2>① FLAGGED — tripped a gate (feeds the headline)</h2>" + "".join(card(f) for f in tripped))
    else:
        sec.append("<h2>① FLAGGED — tripped a gate</h2><p class='none'><b>NONE.</b> No long track tripped "
                   "either gate: every deepest appearance seam ≥ 0.80 and no box teleports ≥ 0.5 player-heights "
                   "at any crossing. The audit montages below let you confirm this negative visually.</p>")
    sec.append("<h2>② AUDIT — appearance arm, each track's DEEPEST seam (did not trip)</h2>"
               "<p class='note'>Ordered closest-to-tripping first. Watch for a mid-track identity change.</p>"
               + "".join(card(f) for f in seam_aud))
    sec.append("<h2>③ AUDIT — geometric arm, each track's LARGEST crossing step (did not trip)</h2>"
               "<p class='note'>The most likely same-kit swap moment (arm-1 blind spot). Largest step first. "
               "Watch whether the RED box follows the correct player out of the crossing.</p>"
               + "".join(card(f) for f in cross_aud))
    cards_html = "\n".join(sec)

    doc = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Purity flags — {run}</title>
<style>
 body{{font:14px/1.5 system-ui,Segoe UI,Arial;margin:0;background:#111;color:#eee}}
 header{{position:sticky;top:0;background:#1b1b1b;padding:14px 22px;border-bottom:1px solid #333;z-index:5}}
 h1{{margin:0 0 4px;font-size:19px}} .sub{{color:#9aa;font-size:12px}}
 main{{padding:22px;max-width:1100px;margin:auto}}
 table{{border-collapse:collapse;width:100%;margin:8px 0 26px;font-size:13px}}
 th,td{{border:1px solid #333;padding:5px 8px;text-align:right}} th{{background:#222;position:sticky;top:64px}}
 td:first-child,th:first-child{{text-align:left}} tr.flagged{{background:#2a1f14}}
 .card{{border:1px solid #333;border-radius:8px;padding:14px 16px;margin:0 0 20px;background:#181818}}
 .card h3{{margin:0 0 6px;font-size:15px}} .card .m{{color:#bcc;margin-bottom:10px;font-size:13px}}
 .strip{{display:block;max-width:100%;border:1px solid #333;border-radius:5px;margin-bottom:10px;overflow-x:auto}}
 video{{display:block;background:#000;border-radius:5px;max-width:100%}}
 .arm{{font-size:11px;padding:2px 7px;border-radius:10px;vertical-align:middle}}
 .arm-seam{{background:#243}}.arm-crossing{{background:#234}}
 .badge{{font-size:11px;padding:2px 7px;border-radius:10px;margin-left:4px}}
 .badge.trip{{background:#7a2222;color:#fff}} .badge.aud{{background:#333;color:#aaa}}
 .note{{color:#9aa;font-size:12px;margin:-4px 0 12px}} .none{{background:#14261a;border:1px solid #2a4;padding:12px;border-radius:6px}}
 h2{{margin-top:30px;font-size:16px;border-bottom:1px solid #333;padding-bottom:5px}}
 .lab{{margin-top:10px}} .lab label{{margin-right:16px;cursor:pointer}}
 .bar{{position:fixed;bottom:0;left:0;right:0;background:#1b1b1b;border-top:1px solid #333;padding:10px 22px;text-align:right}}
 button{{background:#2d6cdf;color:#fff;border:0;padding:9px 18px;border-radius:6px;font-size:14px;cursor:pointer}}
 #count{{color:#9aa;margin-right:14px}}
</style></head><body>
<header><h1>PURITY — flagged ID-switch candidates · {run}</h1>
 <div class="sub">{len(tracks_table)} long tracks (&ge;{PURITY_LONG_TRACK_MIN_F}f). embeddings={REID_APP_EMBED_BACKEND} · original dets only ·
 arm1 seam&lt;{PURITY_SEAM_THRESHOLD:.2f} · arm2 IoU&gt;{PURITY_CROSSING_IOU} + teleport&ge;{PURITY_TELEPORT_H_MULT}h.
 Label each flag <b>SWITCH / CLEAN / UNSURE</b>, then click Export.</div></header>
<main>
 <h2>Per-track table</h2>
 <table><thead><tr><th>track</th><th>len_f</th><th>density</th><th>n_emb</th>
  <th>seam</th><th>seam_cos</th><th>cross</th><th>#cross</th><th>owner_verdict</th></tr></thead>
  <tbody>{table_html}</tbody></table>
 {cards_html}
</main>
<div class="bar"><span id="count"></span>
 <button onclick="exportLabels()">Export labels JSON</button></div>
<script>
 const KEY="purity_{run}";
 const saved=JSON.parse(localStorage.getItem(KEY)||"{{}}");
 document.querySelectorAll(".lab").forEach(d=>{{
   const fid=d.dataset.flag;
   if(saved[fid]){{const r=d.querySelector(`input[value="${{saved[fid]}}"]`); if(r)r.checked=true;}}
   d.addEventListener("change",e=>{{saved[fid]=e.target.value;localStorage.setItem(KEY,JSON.stringify(saved));upd();}});
 }});
 function upd(){{const n=Object.keys(saved).length,tot=document.querySelectorAll(".lab").length;
   document.getElementById("count").textContent=n+" / "+tot+" labelled";}}
 function exportLabels(){{const blob=new Blob([JSON.stringify(saved,null,2)],{{type:"application/json"}});
   const a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="purity_labels_{run}.json";a.click();}}
 upd();
</script></body></html>"""
    (out_dir / "index.html").write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="PURITY two-arm ID-switch detector (measurement-only).")
    ap.add_argument("run", nargs="?", default="recon_4071")
    ap.add_argument("--video", default="data/test/test_1.mp4")
    ap.add_argument("--no-render", action="store_true", help="table + manifest only (skip video read)")
    args = ap.parse_args()

    base = _REPO_ROOT / "data/experiments" / args.run / "pipeline"
    s9 = pd.read_parquet(base / "stage_9_final.parquet")
    emb_df = pd.read_parquet(base / "stage_2b_embeddings.parquet")
    emb_by_key = load_embeddings(emb_df)

    # SPEC §1/§7.4: ORIGINAL detections only.
    orig = s9[s9.is_synthetic == False].copy()  # noqa: E712

    # SPEC §7.1 CONTROL — for recon_4071 the 15 long-track lengths MUST reproduce the handoff, else STOP.
    # For any other run (e.g. the test2 generalization) the control is informational (different roster/clip).
    lens = orig.groupby("track_id").frame_id.count()
    long_lens = lens[lens >= PURITY_LONG_TRACK_MIN_F].sort_values(ascending=False)
    if args.run == "recon_4071":
        if sorted(long_lens.tolist(), reverse=True) != EXPECTED_LONG_LENS:
            print("CONTROL FAILED — long-track lengths do not reproduce the handoff's 15 tracks.")
            print("  got     :", sorted(long_lens.tolist(), reverse=True))
            print("  expected:", EXPECTED_LONG_LENS)
            print("  => reading the wrong substrate (SPEC §7.1). STOP.")
            sys.exit(1)
        print(f"CONTROL OK — 15 long tracks >= {PURITY_LONG_TRACK_MIN_F}f reproduced "
              f"(embeddings={REID_APP_EMBED_BACKEND}, original dets only).\n")
    else:
        print(f"[{args.run}] {len(long_lens)} long tracks >= {PURITY_LONG_TRACK_MIN_F}f "
              f"(embeddings={REID_APP_EMBED_BACKEND}, original dets only) — control INFO-only (non-recon_4071).")
        print(f"  lengths: {sorted(long_lens.tolist(), reverse=True)}\n")
    long_ids = long_lens.index.tolist()

    by_frame = {}
    for r in orig.itertuples(index=False):
        by_frame.setdefault(int(r.frame_id), []).append(
            (int(r.track_id), float(r.x1), float(r.y1), float(r.x2), float(r.y2)))

    # ---- run both arms per long track ----
    # review_items = every montage the owner eyeballs. tripped=True => the arm's gate fired (a FLAG that
    # feeds the headline + P/R); tripped=False => a per-track AUDIT (the track's single most-suspicious
    # moment, below the gate) so a 0-flag verdict is visually auditable and same-kit smooth-follow swaps
    # (the arm-1 blind spot) can still be caught by the owner.
    tracks_table, review_items = [], []
    tot_crossings = 0
    for tid in long_ids:
        grp = orig[orig.track_id == tid]
        length = int(len(grp))
        span = int(grp.frame_id.max() - grp.frame_id.min() + 1)
        density = length / max(span, 1)

        a1 = arm1_seam(grp, emb_by_key)
        a2flags, a2near = arm2_crossing_teleport(tid, grp, orig, by_frame)
        n_cross_ep = a2near["n_crossings"] if a2near else 0
        tot_crossings += n_cross_ep

        # arm-1 seam review item (flag if tripped, else audit) — only when testable
        if a1["seam_frame"] is not None:
            review_items.append({
                "item_id": f"t{tid}_seam_f{a1['seam_frame']}", "track_id": tid, "arm": "seam",
                "tripped": bool(a1["flag"]), "switch_frame": a1["seam_frame"], "seam_cos": a1["seam_cos"],
                "partner": None})
        # arm-2 crossing: tripped teleports as flags, else the near-miss as an audit
        if a2flags:
            for fl in a2flags:
                review_items.append({
                    "item_id": f"t{tid}_cross_f{fl['switch_frame']}_p{fl['partner']}", "track_id": tid,
                    "arm": "crossing", "tripped": True, **fl})
        elif a2near:
            review_items.append({
                "item_id": f"t{tid}_cross_f{a2near['switch_frame']}_p{a2near['partner']}", "track_id": tid,
                "arm": "crossing", "tripped": False, **a2near})

        tracks_table.append({
            "track_id": tid, "len_f": length, "density": density, "n_emb": a1["n_emb"],
            "seam_flag": bool(a1["flag"]), "seam_cos": a1["seam_cos"], "seam_frame": a1["seam_frame"],
            "seam_reason": a1["reason"], "cross_flag": bool(a2flags), "n_cross_flags": len(a2flags),
            "n_crossings": n_cross_ep,
            "max_cross_mag_h": (a2near["mag_h"] if a2near else (a2flags[0]["mag_h"] if a2flags else None)),
        })

    flags = [it for it in review_items if it["tripped"]]

    # ---- print per-track table (owner_verdict blank; SPEC §5) ----
    print(f"{'track':>5} {'len_f':>6} {'dens':>6} {'n_emb':>6} {'seam':>5} {'seam_cos':>9} "
          f"{'cross':>6} {'#cr':>4} {'maxΔh':>6}  owner_verdict")
    print("-" * 84)
    for t in sorted(tracks_table, key=lambda x: -x["len_f"]):
        sc = "" if t["seam_cos"] is None else f"{t['seam_cos']:.3f}"
        mh = "" if t["max_cross_mag_h"] is None else f"{t['max_cross_mag_h']:.2f}"
        print(f"{t['track_id']:>5} {t['len_f']:>6} {t['density']:>6.3f} {t['n_emb']:>6} "
              f"{'FLAG' if t['seam_flag'] else '·':>5} {sc:>9} "
              f"{'FLAG' if t['cross_flag'] else '·':>6} {t['n_crossings']:>4} {mh:>6}")
    n_seam = sum(t["seam_flag"] for t in tracks_table)
    n_cross = sum(t["cross_flag"] for t in tracks_table)
    n_union = sum((t["seam_flag"] or t["cross_flag"]) for t in tracks_table)
    min_seam = min((t["seam_cos"] for t in tracks_table if t["seam_cos"] is not None), default=None)
    max_mag = max((t["max_cross_mag_h"] for t in tracks_table if t["max_cross_mag_h"] is not None), default=None)
    print("-" * 84)
    print(f"FLAGGED long tracks (union): {n_union}/{len(long_ids)}   (arm1 seam<{PURITY_SEAM_THRESHOLD:.2f}: {n_seam}   "
          f"arm2 crossing-teleport>={PURITY_TELEPORT_H_MULT}h: {n_cross})")
    print(f"EVIDENCE the detector looked: {tot_crossings} crossing episodes (IoU>{PURITY_CROSSING_IOU}) "
          f"scanned; deepest seam cos = {min_seam:.3f} (gate {PURITY_SEAM_THRESHOLD:.2f}); "
          f"largest crossing step = {max_mag:.2f}h (gate {PURITY_TELEPORT_H_MULT}h).")
    dens_med = float(np.median([t["density"] for t in tracks_table]))
    _n_core = int((lens >= 60).sum())
    _pct_big = 100.0 * int(lens[lens >= PURITY_LONG_TRACK_MIN_F].sum()) / max(len(orig), 1)
    print(f"\nHEADLINE (blank until owner labels): confirmed ID-switches/long-track = <N> / {len(long_ids)}   "
          f"(core>=60f={_n_core}, %rows>=300f={_pct_big:.1f}, dens_med={dens_med:.3f})")
    print("detector: arm1 P/R = .. / ..   arm2 P/R = .. / ..   (computed in STEP 3 vs owner labels)")
    print(f"\nreview items for owner (montages): {len(review_items)}  "
          f"(tripped flags {len(flags)}, audit near-miss {len(review_items)-len(flags)})")

    # ---- render + HTML ----
    out_dir = _REPO_ROOT / "data/experiments" / args.run / "purity_flags"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.no_render and review_items:
        import cv2
        cap = cv2.VideoCapture(str(_REPO_ROOT / args.video))
        if not cap.isOpened():
            print(f"\n[warn] cannot open {args.video} — skipping render (table/manifest still written).")
        else:
            print(f"\nrendering {len(review_items)} montages -> {out_dir} ...")
            for i, it in enumerate(review_items):
                it["flag_id"] = it["item_id"]  # render_flag/build_html key
                mp4, strip = render_flag(cap, by_frame, it, out_dir)
                it["mp4"], it["strip"] = mp4, strip
                print(f"  [{i+1}/{len(review_items)}] {it['item_id']}  -> {mp4}")
            cap.release()
    # Reuse ALREADY-RENDERED media so a --no-render re-run (e.g. to refresh the table) still produces a page
    # WITH the montages instead of silently dropping them.
    _reused = 0
    for it in review_items:
        it.setdefault("flag_id", it["item_id"])
        for key, ext in (("mp4", ".mp4"), ("strip", ".jpg")):
            if not it.get(key) and (out_dir / (it["item_id"] + ext)).exists():
                it[key] = it["item_id"] + ext
                _reused += 1
    if _reused:
        print(f"reused {_reused} already-rendered media files from {out_dir.name}/ (no re-render needed)")
    build_html(args.run, tracks_table, review_items, out_dir)
    print(f"HTML assessment page -> {out_dir / 'index.html'}")

    # ---- manifest JSON (STEP 3 consumes this + the owner labels) ----
    manifest = {
        "run": args.run, "embeddings_backend": REID_APP_EMBED_BACKEND,
        "constants": {
            "PURITY_LONG_TRACK_MIN_F": PURITY_LONG_TRACK_MIN_F,
            "PURITY_SEAM_THRESHOLD": PURITY_SEAM_THRESHOLD,
            "PURITY_CROSSING_IOU": PURITY_CROSSING_IOU,
            "PURITY_TELEPORT_H_MULT": PURITY_TELEPORT_H_MULT,
            "PURITY_TELEPORT_N_MED": PURITY_TELEPORT_N_MED,
            "PURITY_MONTAGE_WINDOW_F": PURITY_MONTAGE_WINDOW_F,
            "STAGE5_SPLIT_MIN_DETS": STAGE5_SPLIT_MIN_DETS,
            "STAGE5_SPLIT_MIN_SIDE": STAGE5_SPLIT_MIN_SIDE,
        },
        "control": {"expected_long_lens": EXPECTED_LONG_LENS, "reproduced": True, "long_ids": long_ids},
        "summary": {"n_union_flagged": n_union, "n_seam_flags": n_seam, "n_cross_flags": n_cross,
                    "tot_crossings": tot_crossings, "min_seam_cos": min_seam, "max_cross_mag_h": max_mag,
                    "n_review_items": len(review_items), "n_tripped": len(flags)},
        "tracks": tracks_table, "review_items": review_items,
    }
    (out_dir / "flags_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(f"manifest -> {out_dir / 'flags_manifest.json'}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    main()

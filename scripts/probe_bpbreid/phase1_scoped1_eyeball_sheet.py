#!/usr/bin/env python
"""Phase-1 scoped-#1 — build the owner EYEBALL sheet for scoped-restitch candidate merges.

DISPATCH: 2026-07-11_session30_DISPATCH_phase1_scoped1_restitch.md (STEP 3 HARM scoring, owner-eyeball path
chosen 2026-07-11 because owner_labels.json keys to run_test1_base, NOT this substrate).

Computes the UNION of scoped re-stitch merges that are ACCEPTED (post greedy 1:1) across the full sweep grid
  SPLIT_THRESHOLD {0.80, 0.85} x SPLIT_RESTITCH_FLOOR {0.84, 0.86, 0.88} x SPLIT_RESTITCH_MAX_GAP {90,150,240}
— i.e. every merge some combo would actually make — and renders an HTML sheet (crops of both tracklets side
by side) so the owner labels each SAME (genuine same player) / DIFF (look-alike, = HARM) / UNSURE. The
scorer (phase1_scoped1_score.py) then reads these verdicts to compute per-combo frags + HARM.

Everything in-process (split_tracklets + the aflink proposer internals) on the untouched
run_swin6_appearance_ON stage_5 + swin6 embeddings + the phase0 i03 crop flags. No pipeline run, no pod.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/phase1_scoped1_eyeball_sheet.py
Outputs (data/experiments/phase0_2026-07-11/):
  scoped1_eyeball.html          — the sheet the owner opens
  scoped1_candidates.json       — per-candidate metadata + accepting combos + a "verdict" field to fill
"""
from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import AFLINK_APP_STAB_GATE_PX
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_mean_cosine,
)
from src.exp_det_track.postprocess.aflink import (
    _build_summaries, _track_centroids_and_frames, _gate_distance, _greedy_assign, _app_within_gap,
)
from src.exp_det_track.postprocess.tracklet_split import split_tracklets

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
I03  = _REPO / "data/experiments/phase0_2026-07-11/i03_crop_flags.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT = _REPO / "data/experiments/phase0_2026-07-11"
GATE = AFLINK_APP_STAB_GATE_PX

SPLIT_THRS   = [0.80, 0.85]
RESTITCH_FLOORS = [0.84, 0.86, 0.88]
RESTITCH_GAPS   = [90, 150, 240]
MIN_DETS, MIN_SIDE, NEW_ID = 12, 5, 300001
CROPS_PER_TRACK = 4


def _disjoint_gap(sa, sc):
    if sa.end_frame < sc.start_frame:
        return sc.start_frame - sa.end_frame
    if sc.end_frame < sa.start_frame:
        return sa.start_frame - sc.end_frame
    return None


def _accepted_scoped_edges(df, track_app, split_ids, forbidden, floor, gap):
    """Enumerate scoped-eligible split-provenance pairs, greedy-assign, return accepted edges (a,c) with >=1
    split-derived side. Mirrors run_aflink_appearance_lead's scoped path for split-provenance pairs."""
    summ = {s.track_id: s for s in _build_summaries(df)}
    cen, frames = _track_centroids_and_frames(df)
    tids = sorted(summ.keys())
    cands = []
    info = {}
    for i in range(len(tids)):
        a = tids[i]
        for j in range(i + 1, len(tids)):
            c = tids[j]
            if a not in split_ids and c not in split_ids:
                continue
            if frozenset((a, c)) in forbidden:
                continue
            g = _disjoint_gap(summ[a], summ[c])
            if g is None or not (0 < g <= gap):
                continue
            aa, ab = track_app.get(a), track_app.get(c)
            if aa is None or ab is None:
                continue
            cos = float(masked_mean_cosine(aa, ab))
            if np.isnan(cos) or cos < floor:
                continue
            dist = _gate_distance(a, c, summ, cen, frames)
            if dist > GATE:
                continue
            ka = (summ[a].start_frame, summ[a].end_frame, a)
            kc = (summ[c].start_frame, summ[c].end_frame, c)
            tail, head = (a, c) if ka <= kc else (c, a)
            cands.append((cos, tail, head))
            info[(tail, head)] = (cos, int(g), round(dist, 1))
    cands.sort(key=lambda x: x[0], reverse=True)
    accepted = _greedy_assign(cands)
    return [(t, h, *info[(t, h)]) for (t, h) in accepted]


def _crop_b64(frame, box, h=140):
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
    if x2 <= x1 or y2 <= y1:
        return ""
    crop = frame[y1:y2, x1:x2]
    s = h / max(crop.shape[0], 1)
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), h))
    return base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s5 = pd.read_parquet(PIPE / "stage_5_tracks_merged.parquet")
    emb = load_embeddings(pd.read_parquet(PIPE / "stage_2b_embeddings.parquet"))
    i03 = pd.read_parquet(I03)
    crop_gate = {(int(r.frame_id), int(r.det_idx)): (bool(r.crop_flagged), float(r.crop_badness))
                 for r in i03.itertuples(index=False)}

    # candidate[(thr,a,c)] = dict(cos,gap,dist, combos=[...], a_split,c_split, boxes for crops)
    cand = {}
    per_thr_df = {}
    for thr in SPLIT_THRS:
        rel, stats = split_tracklets(s5, emb, threshold=thr, min_dets=MIN_DETS, min_side=MIN_SIDE,
                                     new_id_start=NEW_ID, crop_gate=crop_gate, min_kept=10, log=None)
        per_thr_df[thr] = rel
        split_ids = set()
        forbidden = set()
        for rec in stats["seam_records"]:
            split_ids.add(int(rec["orig_track_id"])); split_ids.add(int(rec["new_track_id"]))
            forbidden.add(frozenset((int(rec["orig_track_id"]), int(rec["new_track_id"]))))
        track_app, _ = build_track_appearance(rel, emb, log=None, crop_gate=crop_gate, min_kept=10)
        for floor in RESTITCH_FLOORS:
            for gap in RESTITCH_GAPS:
                for (t, h, cos, g, dist) in _accepted_scoped_edges(rel, track_app, split_ids, forbidden, floor, gap):
                    key = (thr, t, h)
                    combo = f"thr{thr}/f{floor}/g{gap}"
                    if key not in cand:
                        cand[key] = dict(thr=thr, tail=int(t), head=int(h), cos=round(cos, 4), gap=int(g),
                                         dist=float(dist), tail_split=int(t) in split_ids,
                                         head_split=int(h) in split_ids, combos=[])
                    cand[key]["combos"].append(combo)
        print("thr=%.2f: %d splits; cumulative accepted-union candidates=%d" % (thr, stats["n_split"], len(cand)))

    print("\nTOTAL unique accepted-union candidate merges to eyeball: %d" % len(cand))

    # collect crops: per (thr, track_id) sample up to CROPS_PER_TRACK frames evenly
    need = {}   # frame_id -> list of (thr, track_id, box, slot)
    track_frames = {}
    for (thr, t, h), c in cand.items():
        for tid in (t, h):
            if (thr, tid) in track_frames:
                continue
            g = per_thr_df[thr]
            rows = g[g.track_id == tid].sort_values("frame_id")
            if not len(rows):
                track_frames[(thr, tid)] = []
                continue
            idx = np.linspace(0, len(rows) - 1, min(CROPS_PER_TRACK, len(rows))).astype(int)
            picks = rows.iloc[idx]
            track_frames[(thr, tid)] = []
            for r in picks.itertuples(index=False):
                need.setdefault(int(r.frame_id), []).append((thr, int(tid), (r.x1, r.y1, r.x2, r.y2)))

    crops = {}  # (thr, tid) -> [b64,...]
    cap = cv2.VideoCapture(str(VIDEO))
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        for (thr, tid, box) in need[fi]:
            b = _crop_b64(frame, box)
            if b:
                crops.setdefault((thr, tid), []).append(b)
    cap.release()

    # render HTML
    rows_html = []
    cand_json = []
    for i, ((thr, t, h), c) in enumerate(sorted(cand.items(), key=lambda kv: -kv[1]["cos"])):
        tail_imgs = "".join(f'<img src="data:image/jpeg;base64,{b}">' for b in crops.get((thr, t), []))
        head_imgs = "".join(f'<img src="data:image/jpeg;base64,{b}">' for b in crops.get((thr, h), []))
        pid = f"p{i}"
        tag_t = "SPLIT" if c["tail_split"] else "orig"
        tag_h = "SPLIT" if c["head_split"] else "orig"
        rows_html.append(f"""
        <tr id="{pid}">
          <td class="meta"><b>{pid}</b><br>thr={thr}<br>cos={c['cos']}<br>gap={c['gap']}f<br>dist={c['dist']}px<br>
             <span class=combos>{len(c['combos'])} combos</span></td>
          <td class="side"><div class=tid>tail {t} ({tag_t})</div><div class=imgs>{tail_imgs}</div></td>
          <td class="side"><div class=tid>head {h} ({tag_h})</div><div class=imgs>{head_imgs}</div></td>
          <td class="verdict">SAME &nbsp; DIFF &nbsp; UNSURE</td>
        </tr>""")
        cand_json.append(dict(pair_id=pid, thr=thr, tail=int(t), head=int(h), cos=c["cos"], gap=c["gap"],
                              dist=c["dist"], tail_split=c["tail_split"], head_split=c["head_split"],
                              combos=c["combos"], verdict="?"))

    html = f"""<html><head><meta charset=utf-8><style>
    body{{font-family:system-ui;background:#111;color:#ddd;padding:14px}}
    h1{{font-size:18px}} .note{{color:#f9c23c;font-size:13px;max-width:1100px}}
    table{{border-collapse:collapse}} td{{border:1px solid #333;padding:6px;vertical-align:top}}
    .meta{{font-size:12px;white-space:nowrap}} .combos{{color:#7fd}} .tid{{font-size:12px;color:#9cf;margin-bottom:4px}}
    .imgs img{{height:120px;margin:2px;border:1px solid #444}} .verdict{{font-weight:bold;color:#fc8;white-space:nowrap}}
    tr:nth-child(even){{background:#181818}}</style></head><body>
    <h1>Scoped-#1 re-stitch — candidate merges to eyeball ({len(cand)} pairs)</h1>
    <p class=note>Each row is a merge some sweep combo would make. Left=tail tracklet crops, right=head tracklet crops.
    For each: is this the SAME physical player (genuine recovery) or a DIFFERENT look-alike (= HARM)?
    Tell me your verdict per pair-id (SAME / DIFF / UNSURE), or edit "verdict" in scoped1_candidates.json.
    Sorted by cosine (high first). "SPLIT" = a split-derived fragment (300000+ or a truncated original).</p>
    <table><tr><th>meta</th><th>tail</th><th>head</th><th>verdict</th></tr>{''.join(rows_html)}</table>
    </body></html>"""
    (OUT / "scoped1_eyeball.html").write_text(html, encoding="utf-8")
    (OUT / "scoped1_candidates.json").write_text(json.dumps(cand_json, indent=2))
    print("\n[eyeball] -> scoped1_eyeball.html (%d pairs) + scoped1_candidates.json" % len(cand))
    print("Owner: open the HTML, give me SAME/DIFF/UNSURE per pair-id (or edit the JSON verdicts).")


if __name__ == "__main__":
    main()

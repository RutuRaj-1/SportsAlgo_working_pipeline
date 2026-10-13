#!/usr/bin/env python
"""Phase-1 scoped-#1 STEP 3 scorer — per-combo frags + HARM from the owner eyeball verdicts.

DISPATCH: 2026-07-11_session30_DISPATCH_phase1_scoped1_restitch.md (STEP 3). Reads the owner-labelled
scoped1_candidates.json (verdict per candidate: SAME=genuine recovery / DIFF=look-alike=HARM / UNSURE) and,
for every sweep combo SPLIT_THRESHOLD x SPLIT_RESTITCH_FLOOR x SPLIT_RESTITCH_MAX_GAP, replays the exact
Stage-6 flow in-process (geometric run_aflink + scoped appearance-led proposer) to get the final track count
(= frags/player numerator; stages 7-9 preserve track count) and the ACTUAL accepted scoped merges, then
scores HARM from the verdicts.

ACCEPTANCE: frags/player < 6.14 AT HARM=0 (no DIFF accepted) -> that combo is a winner. Else park.

Run AFTER the owner fills verdicts: .venv/Scripts/python.exe scripts/probe_bpbreid/phase1_scoped1_score.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH, NEG_GRAPH_MIN_OVERLAP,
    REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX,
)
from src.exp_det_track.postprocess.reid_appearance import load_embeddings, build_track_appearance
from src.exp_det_track.postprocess.aflink import run_aflink, run_aflink_appearance_lead
from src.exp_det_track.postprocess.tracklet_split import split_tracklets

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
I03  = _REPO / "data/experiments/phase0_2026-07-11/i03_crop_flags.parquet"
CAND = _REPO / "data/experiments/phase0_2026-07-11/scoped1_candidates.json"
OUT  = _REPO / "data/experiments/phase0_2026-07-11/scoped1_score.json"

SPLIT_THRS = [0.80, 0.85]
FLOORS = [0.84, 0.86, 0.88, 0.94, 0.95, 0.96]   # extended: owner labels show SAME/DIFF separate ~0.95, not below
GAPS = [90, 150, 240]
TRUE_PLAYERS = 14
BASELINE_FRAGS = 6.14   # appearance-ON stage_9 (86/14)
FLOOR_G = REID_APP_SIM_FLOOR
GATE = AFLINK_APP_STAB_GATE_PX


def _split_ctx(s5, emb, crop_gate, thr):
    rel, stats = split_tracklets(s5, emb, threshold=thr, min_dets=12, min_side=5, new_id_start=300001,
                                 crop_gate=crop_gate, min_kept=10, log=None)
    split_ids, forbidden = set(), set()
    for rec in stats["seam_records"]:
        split_ids.add(int(rec["orig_track_id"])); split_ids.add(int(rec["new_track_id"]))
        forbidden.add(frozenset((int(rec["orig_track_id"]), int(rec["new_track_id"]))))
    return rel, split_ids, forbidden


def main():
    cands = json.load(open(CAND))
    verdict = {(c["thr"], c["tail"], c["head"]): str(c.get("verdict", "?")).upper() for c in cands}
    n_labeled = sum(1 for v in verdict.values() if v in ("SAME", "DIFF", "UNSURE"))
    if n_labeled == 0:
        print("[warn] NO verdicts filled yet — frags landscape is valid, but HARM shows as 'unlabeled'. "
              "Owner must label SAME/DIFF/UNSURE in scoped1_candidates.json for the HARM gate.")
    print("loaded %d candidate verdicts (%d labeled: SAME=%d DIFF=%d UNSURE=%d)" % (
        len(verdict), n_labeled,
        sum(v == "SAME" for v in verdict.values()), sum(v == "DIFF" for v in verdict.values()),
        sum(v == "UNSURE" for v in verdict.values())))

    s5 = pd.read_parquet(PIPE / "stage_5_tracks_merged.parquet")
    emb = load_embeddings(pd.read_parquet(PIPE / "stage_2b_embeddings.parquet"))
    i03 = pd.read_parquet(I03)
    crop_gate = {(int(r.frame_id), int(r.det_idx)): (bool(r.crop_flagged), float(r.crop_badness))
                 for r in i03.itertuples(index=False)}

    results = []
    for thr in SPLIT_THRS:
        rel, split_ids, forbidden = _split_ctx(s5, emb, crop_gate, thr)
        v1_app, _ = build_track_appearance(rel, emb, log=None, crop_gate=crop_gate, min_kept=10)
        geo_df, _ = run_aflink(rel, max_gap=AFLINK_MAX_GAP_FRAMES, max_dist_px=float(AFLINK_MAX_DIST_PX),
                               score_thresh=AFLINK_SCORE_THRESH, neg_graph_enabled=False,
                               neg_graph_min_overlap=NEG_GRAPH_MIN_OVERLAP, app_enabled=True,
                               track_app=v1_app, app_floor=FLOOR_G)
        lead_app, _ = build_track_appearance(geo_df, emb, log=None, crop_gate=crop_gate, min_kept=10)
        for floor in FLOORS:
            for gap in GAPS:
                final_df, ls = run_aflink_appearance_lead(
                    geo_df, lead_app, app_floor=FLOOR_G, gate_px=GATE, max_gap=AFLINK_MAX_GAP_FRAMES,
                    split_derived_ids=split_ids, forbidden_pairs=forbidden,
                    restitch_floor=floor, restitch_max_gap=gap)
                accepted = ls["app_lead_accepted_pairs"]
                scoped_acc = [(t, h) for (t, h) in accepted if t in split_ids or h in split_ids]
                harm = same = unsure = unlabeled = 0
                for (t, h) in scoped_acc:
                    v = verdict.get((thr, t, h), verdict.get((thr, h, t), "MISSING"))
                    if v == "DIFF": harm += 1
                    elif v == "SAME": same += 1
                    elif v == "UNSURE": unsure += 1
                    else: unlabeled += 1
                n_tracks = int(final_df["track_id"].nunique())
                frags = n_tracks / TRUE_PLAYERS
                results.append(dict(thr=thr, floor=floor, gap=gap, tracks=n_tracks, frags=round(frags, 3),
                                    n_scoped_accepted=len(scoped_acc), genuine=same, HARM=harm,
                                    unsure=unsure, unlabeled=unlabeled,
                                    frags_pass=bool(frags < BASELINE_FRAGS), harm_pass=bool(harm == 0)))

    results.sort(key=lambda r: (r["HARM"], r["frags"]))
    print("\n%-5s %-6s %-5s | %-7s %-6s %-8s %-5s %-6s %-8s %s" %
          ("thr", "floor", "gap", "tracks", "frags", "scoped", "SAME", "HARM", "unsure", "verdict"))
    print("-" * 92)
    for r in results:
        v = "WIN" if (r["frags_pass"] and r["harm_pass"]) else ("frags✗" if not r["frags_pass"] else "HARM✗")
        print("%-5.2f %-6.2f %-5d | %-7d %-6.2f %-8d %-5d %-6d %-8d %s" %
              (r["thr"], r["floor"], r["gap"], r["tracks"], r["frags"], r["n_scoped_accepted"],
               r["genuine"], r["HARM"], r["unsure"], v))
    wins = [r for r in results if r["frags_pass"] and r["harm_pass"]]
    print("\nbaseline (appearance-ON, no split) = 6.14 frags (86/14), HARM=0")
    if wins:
        best = min(wins, key=lambda r: r["frags"])
        print("WINNERS (frags<6.14 AND HARM=0): %d — best = thr%.2f/floor%.2f/gap%d -> frags %.2f (%d tracks), "
              "genuine=%d" % (len(wins), best["thr"], best["floor"], best["gap"], best["frags"],
                              best["tracks"], best["genuine"]))
    else:
        print("NO WINNER: no combo reaches frags<6.14 at HARM=0 -> park #2 beside general REENTRY (P2).")
    OUT.write_text(json.dumps(results, indent=2))
    print("[score] -> %s" % OUT)


if __name__ == "__main__":
    main()

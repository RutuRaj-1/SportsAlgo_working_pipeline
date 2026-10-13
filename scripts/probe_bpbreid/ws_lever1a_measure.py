#!/usr/bin/env python
"""Lever 1 Part A acceptance — unmasked-cosine fallback on masked abstain (LOCAL, no re-embed).

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_lever1_abstain.md §Part A.
Measures the shipped Stage-6 connector with REID_APP_UNMASKED_FALLBACK OFF (must reproduce today
byte-identical) vs ON at unmasked_floor in {0.85, 0.90, 0.95}. Reports, per setting: final track count /
frags, how many fallback vetoes fired, and which owner-flagged bad merges are now blocked. The addressable
class is the masked-NaN-WITH-descriptors bad merges (e.g. (16,35), unmasked=0.70); the NO-descriptor bad
merges (58/180/186/200014) are NOT fixable here (Parts B+C, pod re-embed).

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws_lever1a_measure.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH, NEG_GRAPH_MIN_OVERLAP,
    NEG_GRAPH_ENABLED, REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
)
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_mean_cosine, mean_cosine,
)
from src.exp_det_track.postprocess.aflink import (
    _build_summaries, score_pair, _app_within_gap, _gate_distance, _track_centroids_and_frames,
    _greedy_assign, _resolve_chains,
)

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
FLOOR = REID_APP_SIM_FLOOR
TP = 14
FLAGGED_BAD = [(16, 35), (58, 200025), (180, 200004), (186, 200003), (200014, 156)]


def _partition(s5, emb, unmasked_fallback, unmasked_floor):
    """Replicate the shipped Stage-6 tracklet partition (verified pattern from ws1b/ws3), with the Part-A
    unmasked fallback threaded into the §4b floor-gate of the geometric pass."""
    track_app, _ = build_track_appearance(s5, emb, log=None)
    summ = {s.track_id: s for s in _build_summaries(s5)}
    tids = sorted(summ.keys())

    # PASS 1 — geometric + §4b floor-gate (+ optional unmasked fallback on masked abstain).
    p1_elig = []
    for i in range(len(tids)):
        a = summ[tids[i]]
        for j in range(len(tids)):
            if i == j:
                continue
            b = summ[tids[j]]
            sc = score_pair(a, b, AFLINK_MAX_GAP_FRAMES, float(AFLINK_MAX_DIST_PX))
            if sc is None or sc < AFLINK_SCORE_THRESH:
                continue
            aa, ab = track_app.get(a.track_id), track_app.get(b.track_id)
            cos = masked_mean_cosine(aa, ab) if (aa is not None and ab is not None) else float("nan")
            if aa is not None and ab is not None and not np.isnan(cos):
                if cos < FLOOR:
                    continue  # masked floor_rej
                app_key = float(cos)
            elif unmasked_fallback and aa is not None and ab is not None and np.isnan(cos):
                u = mean_cosine(aa, ab)
                if u < unmasked_floor:
                    continue  # fallback veto
                app_key = float("-inf")
            else:
                app_key = float("-inf")  # abstain (motion-only)
            p1_elig.append((sc, app_key, a.track_id, b.track_id))
    p1_elig.sort(key=lambda x: (x[0], x[1]), reverse=True)
    p1_accept = _greedy_assign([(g, t, h) for g, _k, t, h in p1_elig])
    p1_map = _resolve_chains(p1_accept, set(tids))
    geo = s5.copy()
    geo["track_id"] = geo["track_id"].map(p1_map).astype("int64")

    # PASS 2 — appearance-led proposer (UNCHANGED by Part A).
    lead_app, _ = build_track_appearance(geo, emb, log=None)
    summ2 = {s.track_id: s for s in _build_summaries(geo)}
    cen2, frames2 = _track_centroids_and_frames(geo)
    tids2 = sorted(summ2.keys())
    p2_elig = []
    for i in range(len(tids2)):
        a = tids2[i]
        for j in range(i + 1, len(tids2)):
            c = tids2[j]
            if not _app_within_gap(summ2[a], summ2[c], AFLINK_APP_MAX_GAP_FRAMES):
                continue
            ka = (summ2[a].start_frame, summ2[a].end_frame, a)
            kc = (summ2[c].start_frame, summ2[c].end_frame, c)
            tail, head = (a, c) if ka <= kc else (c, a)
            aa, ab = lead_app.get(a), lead_app.get(c)
            if aa is None or ab is None:
                continue
            cos = float(masked_mean_cosine(aa, ab))
            if np.isnan(cos) or cos < FLOOR:
                continue
            if _gate_distance(a, c, summ2, cen2, frames2) > AFLINK_APP_STAB_GATE_PX:
                continue
            p2_elig.append((cos, tail, head))
    p2_elig.sort(key=lambda x: x[0], reverse=True)
    p2_accept = _greedy_assign([(cos, t, h) for cos, t, h in p2_elig])
    p2_map = _resolve_chains(p2_accept, set(tids2))
    return {t: int(p2_map[p1_map[t]]) for t in tids}


def _merged(part, a, b):
    return (a in part and b in part and part[a] == part[b])


def main():
    s5 = pd.read_parquet(PIPE / "stage_5_tracks_merged.parquet")
    emb = load_embeddings(pd.read_parquet(PIPE / "stage_2b_embeddings.parquet"))
    print("=" * 92)
    print("LEVER 1 PART A — unmasked-cosine fallback on masked abstain")
    print("masked floor=%.4f | flagged bad merges: %s" % (FLOOR, FLAGGED_BAD))
    print("=" * 92)

    off = _partition(s5, emb, unmasked_fallback=False, unmasked_floor=None)
    n_off = len(set(off.values()))
    print("\nOFF (default, byte-identical target): %d tracks, frags %.2f" % (n_off, n_off / TP))
    for a, b in FLAGGED_BAD:
        print("   flagged (%d,%d) merged OFF? %s" % (a, b, _merged(off, a, b)))

    print("\n%-16s %-8s %-8s %s" % ("setting", "tracks", "frags", "flagged-bad-merge still merged?"))
    print("-" * 92)
    print("%-16s %-8d %-8.2f %s" % ("OFF", n_off, n_off / TP,
          ", ".join("(%d,%d)=%s" % (a, b, "Y" if _merged(off, a, b) else "N") for a, b in FLAGGED_BAD)))
    for uf in (0.85, 0.90, 0.95):
        part = _partition(s5, emb, unmasked_fallback=True, unmasked_floor=uf)
        n = len(set(part.values()))
        blocked = [(a, b) for a, b in FLAGGED_BAD if _merged(off, a, b) and not _merged(part, a, b)]
        print("%-16s %-8d %-8.2f %s" % ("ON @%.2f" % uf, n, n / TP,
              ", ".join("(%d,%d)=%s" % (a, b, "Y" if _merged(part, a, b) else "N") for a, b in FLAGGED_BAD)))
        print("     -> newly BLOCKED bad merges: %s | track delta vs OFF: %+d" % (blocked or "none", n - n_off))

    print("\nNote: only masked-NaN-WITH-descriptors bad merges are addressable here (e.g. (16,35)). The")
    print("NO-descriptor bad merges (crops all dropped by REID_MIN_BBOX_H) need Parts B+C (pod re-embed).")
    print("=" * 92)


if __name__ == "__main__":
    main()

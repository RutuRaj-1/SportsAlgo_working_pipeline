#!/usr/bin/env python
"""Phase-1 scoped-#1 STEP 1 — characterize the split-provenance re-stitch RECOVERABLE subset (the gate).

DISPATCH: 2026-07-11_session30_DISPATCH_phase1_scoped1_restitch.md §STEP 1 ("MEASURE before tuning").
Substrate: run_swin6_split_test (a copy of run_swin6_appearance_ON) with the split ON (thr from env) so
stage_5c_tracks_split.parquet + stage_5c_split_provenance.json exist.

For every strictly-disjoint candidate pair where >=1 side is a split-derived fragment (excluding a split's
own forbidden halves), compute gap + swin6 masked cosine + raw gate distance, and bucket by the dispatch's
bands so chat can read whether a scoped re-stitch policy has anything to recover:
  RECOVERABLE-marginal : gap <= 60f (in ceiling reach) AND cosine in [0.84, 0.9098)  -> only the FLOOR blocks it
  REACH-blocked        : gap in (60f, 240f]                                           -> the CEILING blocks it
  P2-walled            : gap > 240f                                                   -> leave to P2 (owner (a))
Plus the union the DEFAULT scoped policy (floor 0.86 / max_gap 150) would newly ADMIT vs the current global
(0.9098 / 60f) — the opportunity size. GATE: recoverable+reach-blocked ~ 0 => STOP/park #2.

NOTE (label caveat, surfaced to chat): "genuine same-player" confirmation needs owner_labels.json, which is
event-index-keyed to run_test1_base (NOT this substrate; detections are 99.9% shared but track assignments
differ). So this reports the GAP+COSINE opportunity size faithfully; genuine-vs-lookalike separation (hence
HARM) is deferred to the owner-label substrate or an owner eyeball (STEP 3 blocker).

Run (env sets exp + split): see the bash driver phase1_scoped1_run.sh
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX, PIPELINE_EXP_ID
from src.exp_det_track.utils import get_checkpoint_dir
from src.exp_det_track.postprocess.reid_appearance import load_embeddings, build_track_appearance, masked_mean_cosine
from src.exp_det_track.postprocess.aflink import _build_summaries, _track_centroids_and_frames, _gate_distance

FLOOR = REID_APP_SIM_FLOOR       # 0.9098 global
GATE = AFLINK_APP_STAB_GATE_PX   # 873.5
# scoped policy DEFAULTS (dispatch STEP 2) — used here only to size the opportunity, not applied.
SCOPED_FLOOR = 0.86
SCOPED_MAX_GAP = 150
GLOBAL_MAX_GAP = 60
MARGINAL_LO = 0.84


def _disjoint_gap(sa, sc):
    if sa.end_frame < sc.start_frame:
        return sc.start_frame - sa.end_frame
    if sc.end_frame < sa.start_frame:
        return sa.start_frame - sc.end_frame
    return None


def main():
    exp = PIPELINE_EXP_ID
    ck = get_checkpoint_dir(exp)
    prov = json.load(open(ck / "stage_5c_split_provenance.json"))
    split_ids = set(prov["split_derived_ids"])
    forbidden = set(frozenset(p) for p in prov["forbidden_pairs"])
    print("=" * 92)
    print("STEP 1 CHARACTERIZE | exp=%s | split thr=%.2f | %d split-derived ids | %d forbidden pairs"
          % (exp, prov["threshold"], len(split_ids), len(forbidden)))
    print("global floor=%.4f ceiling=%df | scoped default floor=%.2f max_gap=%df | GATE=%.1fpx"
          % (FLOOR, GLOBAL_MAX_GAP, SCOPED_FLOOR, SCOPED_MAX_GAP, GATE))
    print("=" * 92)

    df = pd.read_parquet(ck / "stage_5c_tracks_split.parquet")
    emb = load_embeddings(pd.read_parquet(ck / "stage_2b_embeddings.parquet"))
    track_app, _ = build_track_appearance(df, emb, log=None)
    summ = {s.track_id: s for s in _build_summaries(df)}
    cen, frames = _track_centroids_and_frames(df)
    tids = sorted(summ.keys())

    rows = []
    for i in range(len(tids)):
        a = tids[i]
        for j in range(i + 1, len(tids)):
            c = tids[j]
            if a not in split_ids and c not in split_ids:
                continue  # scoped policy touches ONLY pairs with >=1 split-derived side
            if frozenset((a, c)) in forbidden:
                continue  # a split's own two halves — hard-vetoed by design, not a recovery candidate
            gap = _disjoint_gap(summ[a], summ[c])
            if gap is None or gap <= 0:
                continue
            aa, ab = track_app.get(a), track_app.get(c)
            if aa is None or ab is None:
                continue
            cos = float(masked_mean_cosine(aa, ab))
            if np.isnan(cos):
                continue
            dist = _gate_distance(a, c, summ, cen, frames)
            rows.append(dict(a=a, c=c, gap=int(gap), cos=round(cos, 4), dist=round(dist, 1),
                             a_split=a in split_ids, c_split=c in split_ids))
    R = pd.DataFrame(rows)
    print("\nsplit-provenance strictly-disjoint scored pairs (forbidden excluded): %d" % len(R))
    if not len(R):
        print("GATE: no split-provenance pairs at all -> nothing to recover. STOP/park #2.")
        return

    # current policy: accepted iff cos>=FLOOR AND gap<=60 AND dist<=GATE
    cur_accept = (R.cos >= FLOOR) & (R.gap <= GLOBAL_MAX_GAP) & (R.dist <= GATE)
    # scoped policy (default): accepted iff cos>=SCOPED_FLOOR AND gap<=SCOPED_MAX_GAP AND dist<=GATE
    scoped_accept = (R.cos >= SCOPED_FLOOR) & (R.gap <= SCOPED_MAX_GAP) & (R.dist <= GATE)
    newly = R[scoped_accept & ~cur_accept]

    # dispatch bands (on the pairs the current policy REJECTS)
    rej = R[~cur_accept]
    recoverable_marginal = rej[(rej.gap <= GLOBAL_MAX_GAP) & (rej.cos >= MARGINAL_LO) & (rej.cos < FLOOR) & (rej.dist <= GATE)]
    reach_blocked = rej[(rej.gap > GLOBAL_MAX_GAP) & (rej.gap <= 240) & (rej.cos >= MARGINAL_LO) & (rej.dist <= GATE)]
    p2_walled = rej[(rej.gap > 240)]

    print("\n--- dispatch bands (over current-policy-REJECTED split-provenance pairs) ---")
    print("  RECOVERABLE-marginal (gap<=60, cos in [0.84,0.9098), dist<=GATE) : %d" % len(recoverable_marginal))
    print("  REACH-blocked        (gap in (60,240], cos>=0.84, dist<=GATE)    : %d" % len(reach_blocked))
    print("  P2-walled            (gap>240)                                   : %d" % len(p2_walled))
    print("  --> GATE quantity RECOVERABLE + REACH-blocked = %d" % (len(recoverable_marginal) + len(reach_blocked)))
    print("\n--- opportunity: pairs the DEFAULT scoped policy (0.86/150) NEWLY admits vs current (0.9098/60) ---")
    print("  newly-admitted split-provenance pairs: %d" % len(newly))
    if len(newly):
        print("  their cos: min=%.4f p50=%.4f max=%.4f | gap: min=%d p50=%d max=%d"
              % (newly.cos.min(), newly.cos.median(), newly.cos.max(),
                 newly.gap.min(), int(newly.gap.median()), newly.gap.max()))
        print("  top newly-admitted (cos desc) — owner/label check for genuine-vs-lookalike:")
        for r in newly.sort_values("cos", ascending=False).head(12).itertuples(index=False):
            print("    %6d <-> %-6d gap=%4d cos=%.4f dist=%.0f  (split: a=%s c=%s)"
                  % (r.a, r.c, r.gap, r.cos, r.dist, r.a_split, r.c_split))

    out = {
        "exp": exp, "threshold": prov["threshold"],
        "n_split_provenance_pairs": int(len(R)),
        "recoverable_marginal": int(len(recoverable_marginal)),
        "reach_blocked": int(len(reach_blocked)),
        "p2_walled": int(len(p2_walled)),
        "gate_recoverable_plus_reach": int(len(recoverable_marginal) + len(reach_blocked)),
        "scoped_newly_admitted": int(len(newly)),
        "newly_pairs": newly.sort_values("cos", ascending=False).head(30).to_dict("records"),
    }
    (ck / "step1_characterize.json").write_text(json.dumps(out, indent=2, default=int))
    R.to_parquet(ck / "step1_split_provenance_pairs.parquet", index=False)
    print("\n[step1] -> step1_characterize.json , step1_split_provenance_pairs.parquet")
    print("=" * 92)


if __name__ == "__main__":
    main()

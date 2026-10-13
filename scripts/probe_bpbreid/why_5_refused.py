#!/usr/bin/env python
"""Diagnose why AFLink refused the 5 eligible respawn pairs — using the REAL production functions on the
REAL stage_5 (137-track) substrate. Torch-free, LOCAL, no pod.

The earlier replicas failed because they ran on stage_9 (57 already-merged survivors) — the wrong candidate
pool. AFLink runs on stage_5's 137 tracklets, so the greedy competition that refuses a pair only exists
there. This imports `_build_summaries` / `_find_candidates` / `_greedy_assign` (the shipped code) and runs
them exactly as Stage-6 does with the reconciled defaults (neg-graph OFF, appearance ABSTAINS on these
NO_DESCRIPTOR pairs), then traces each of the 5 pairs through the pipeline.
"""
import sys; sys.path.insert(0, ".")
import pandas as pd
from src.config import (AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH)
from src.exp_det_track.postprocess.aflink import (
    _build_summaries, _find_candidates, _greedy_assign, score_pair)

S5 = "data/experiments/recon_4071/pipeline/stage_5_tracks_merged.parquet"
FIVE = [(105, 111), (24, 119), (134, 200012), (167, 174), (176, 185)]

df = pd.read_parquet(S5)
summ = _build_summaries(df)
by_id = {s.track_id: s for s in summ}
print(f"stage_5 tracklets: {len(summ)}   gate: dist<={AFLINK_MAX_DIST_PX} gap<={AFLINK_MAX_GAP_FRAMES} score>={AFLINK_SCORE_THRESH}\n")

# Exactly the production call under reconciled defaults: no neg-graph, no appearance (abstains here).
candidates, vetoed, app_vetoed, geom_refused = _find_candidates(
    summ, AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH,
    neg_graph=None, track_app=None, app_floor=None)
accepted = set(_greedy_assign(candidates))
cand_index = {(a, b): s for s, a, b in candidates}

# who claimed a given tail / head in the accepted set
tail_used = {}; head_used = {}
for a, b in accepted:
    tail_used[a] = b; head_used[b] = a

print("%-16s %6s %-9s  %s" % ("pair(dead->slvr)", "score", "accepted?", "why not"))
print("-" * 88)
for a, b in FIVE:
    if a not in by_id or b not in by_id:
        print(f"  {a}->{b}: one side ABSENT from stage_5 (was itself merged upstream at stage_5)"); continue
    raw = score_pair(by_id[a], by_id[b], AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX)
    incand = (a, b) in cand_index
    acc = (a, b) in accepted
    why = ""
    if raw is None:
        why = "score_pair=None (a pre-filter fails on the REAL stage_5 boxes)"
    elif not incand:
        why = "passed score_pair but NOT in candidate list (neg-graph/appearance veto)"
    elif not acc:
        bits = []
        if a in tail_used and tail_used[a] != b:
            s2 = cand_index.get((a, tail_used[a]))
            bits.append(f"tail {a} taken by {a}->{tail_used[a]} @ {s2:.3f}" if s2 else f"tail {a} taken by {a}->{tail_used[a]}")
        if b in head_used and head_used[b] != a:
            s2 = cand_index.get((head_used[b], b))
            bits.append(f"head {b} taken by {head_used[b]}->{b} @ {s2:.3f}" if s2 else f"head {b} taken by {head_used[b]}->{b}")
        why = "GREEDY LOST: " + ("; ".join(bits) if bits else "outbid (both sides free? investigate)")
    else:
        why = ">>> ACCEPTED by AFLink — separate in stage_9 for a LATER reason (chain resolve / stage-5c / re-split)"
    rs = f"{raw:.3f}" if raw is not None else "  -"
    print(f"  {a:>5}->{b:<7} {rs:>6} {str(acc):<9}  {why}")

print(f"\n(context: {len(candidates)} candidates, {len(accepted)} accepted by greedy, "
      f"{len(vetoed)} neg-graph vetoed, {len(app_vetoed)} app vetoed)")

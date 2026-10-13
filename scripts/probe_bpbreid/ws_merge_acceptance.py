#!/usr/bin/env python
"""WS-merge acceptance — constrained-multicut merge layer on the Part-A-ON base (LOCAL, no re-embed).

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_wsmerge_multicut.md.
Exercises the PRODUCTION merge (src/exp_det_track/postprocess/multicut.run_multicut_merge) on the
Part-A-ON base partition (REID_APP_UNMASKED_FALLBACK=ON @ 0.95, which un-merges the false merges first),
then reports the dispatch ACCEPTANCE:
  - OFF == the Part-A base byte-identical (no merge => the base partition reproduces);
  - frags/player before/after (target: well below the 6.14 greedy baseline);
  - HARM = 0 on co-present (structural, neg-graph) AND on the owner labels (no DIFF/marginal merged);
  - which of the owner's high-conf (cos >= 0.95) recoveries applied on the new base.

Owner labels: data/experiments/wsresearch_2026-07-12/component3_multicut/multicut_extra_merges.json
(the study manifest, owner-labelled SAME/DIFF/UNSURE). Pairs are ORIGINAL stage_5 tracklet ids.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws_merge_acceptance.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import MULTICUT_FLOOR, NEG_GRAPH_MIN_OVERLAP, REID_APP_UNMASKED_FLOOR
from src.exp_det_track.postprocess.reid_appearance import load_embeddings, build_track_appearance
from src.exp_det_track.postprocess.multicut import run_multicut_merge
from src.exp_det_track.tracker.neg_graph import build_negative_graph

# The Part-A base reconstruction is the verified pattern from the Lever-1 Part A harness.
from scripts.probe_bpbreid.ws_lever1a_measure import _partition

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
OWNER = _REPO / "data/experiments/wsresearch_2026-07-12/component3_multicut/multicut_extra_merges.json"
OUT_DIR = _REPO / "data/experiments/wsresearch_2026-07-12/wsmerge_acceptance"
TP = 14
HICONF = 0.95


def _copresent_violations(final_of, cl_pairs):
    """# co-present cannot-link pairs whose two tracklets share a FINAL cluster."""
    return sum(1 for a, b in cl_pairs if final_of.get(a) is not None
               and final_of.get(a) == final_of.get(b))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s5 = pd.read_parquet(PIPE / "stage_5_tracks_merged.parquet")
    emb = load_embeddings(pd.read_parquet(PIPE / "stage_2b_embeddings.parquet"))
    orig = s5[s5.box_source == "original"]

    print("=" * 96)
    print("WS-MERGE ACCEPTANCE — constrained multicut on the Part-A-ON base")
    print("MULTICUT_FLOOR=%.4f | Part-A unmasked_floor=%.4f | cannot-link=co-present>%d | true_players=%d"
          % (MULTICUT_FLOOR, REID_APP_UNMASKED_FLOOR, NEG_GRAPH_MIN_OVERLAP, TP))
    print("=" * 96)

    # --- Part-A-ON base partition (stage_5 tracklet -> Part-A track_id) ---
    partA_map = _partition(s5, emb, unmasked_fallback=True, unmasked_floor=REID_APP_UNMASKED_FLOOR)
    n_base = len(set(partA_map.values()))
    print("\nPart-A-ON base: %d tracks, frags %.3f" % (n_base, n_base / TP))

    # co-present cannot-link at the stage_5-tracklet level (the structural HARM ground truth).
    tf = {int(t): set(int(f) for f in g.frame_id) for t, g in orig.groupby("track_id")}
    cl_pairs = build_negative_graph(tf, NEG_GRAPH_MIN_OVERLAP).to_pairs()

    # base HARM sanity (must be 0 — the base is a real partition of co-present-safe stitches).
    base_viol = _copresent_violations(partA_map, cl_pairs)
    print("   base co-present violations: %d (must be 0)" % base_viol)

    # --- relabel stage_5 to the Part-A base, then run the PRODUCTION multicut on it ---
    partA_df = s5.copy()
    partA_df["track_id"] = partA_df["track_id"].map(partA_map).astype("int64")
    mc_track_app, _ = build_track_appearance(partA_df, emb, log=None)

    # OFF control: multicut with an impossibly-high floor contracts nothing => must reproduce the base.
    off_df, off_stats = run_multicut_merge(partA_df, mc_track_app, floor=1.01,
                                           neg_graph_min_overlap=NEG_GRAPH_MIN_OVERLAP,
                                           unmasked_fallback=True)
    off_ok = (off_stats["n_multicut_after"] == n_base and off_stats["n_multicut_contracted"] == 0)
    print("\nOFF control (floor=1.01, contracts nothing): tracks=%d contracted=%d -> reproduces base? %s"
          % (off_stats["n_multicut_after"], off_stats["n_multicut_contracted"], off_ok))

    # ON: the shipped MULTICUT_FLOOR with the Part-A unmasked fallback.
    on_df, on_stats = run_multicut_merge(partA_df, mc_track_app, floor=MULTICUT_FLOOR,
                                         neg_graph_min_overlap=NEG_GRAPH_MIN_OVERLAP,
                                         unmasked_fallback=True)
    n_after = on_stats["n_multicut_after"]
    contracted = on_stats["multicut_contracted_edges"]   # (cos, partA_a, partA_b)

    # --- compose stage_5 tracklet -> FINAL cluster (partA_tid -> final via DSU over contracted edges) ---
    partA_tids = sorted(set(partA_map.values()))
    parent = {t: t for t in partA_tids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for _cos, a, b in contracted:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[min(ra, rb)] = parent[max(ra, rb)] = min(ra, rb)  # min-id canonical (matches production)
    # collapse to canonical roots
    partA_final = {t: find(t) for t in partA_tids}
    final_of = {tid: partA_final[partA_map[tid]] for tid in partA_map}   # stage_5 tid -> final cluster

    print("\n%-32s %-9s %-8s %s" % ("stage", "clusters", "frags", "co-present false-merge"))
    print("-" * 72)
    print("%-32s %-9d %-8.3f %d" % ("Part-A base (before multicut)", n_base, n_base / TP, base_viol))
    print("%-32s %-9d %-8.3f %d" % ("Part-A + WS-merge (after)", n_after, n_after / TP,
                                     _copresent_violations(final_of, cl_pairs)))

    # --- owner-label HARM + recovery accounting ---
    owner = json.loads(OWNER.read_text())
    same = [(o["a"], o["b"]) for o in owner if o["verdict"] == "SAME"]
    diff = [(o["a"], o["b"]) for o in owner if o["verdict"] == "DIFF"]
    unsure = [(o["a"], o["b"]) for o in owner if o["verdict"] in ("UNSURE",)]
    hi_same = [(o["a"], o["b"]) for o in owner if o["verdict"] == "SAME" and o["cos"] >= HICONF]

    def merged(a, b):
        return (a in final_of and b in final_of and final_of[a] == final_of[b])

    harm_diff = [(a, b) for a, b in diff if merged(a, b)]
    harm_unsure = [(a, b) for a, b in unsure if merged(a, b)]
    hi_applied = [(a, b) for a, b in hi_same if merged(a, b)]
    marg_same_applied = [(a, b) for a, b in same if o_cos(owner, a, b) < HICONF and merged(a, b)]

    print("\n--- owner-label HARM (target: 0 DIFF/marginal merged) ---")
    print("  owner DIFF pairs merged (HARM):   %d / %d  %s" % (len(harm_diff), len(diff), harm_diff or ""))
    print("  owner UNSURE pairs merged:        %d / %d  %s" % (len(harm_unsure), len(unsure), harm_unsure or ""))
    print("\n--- recoveries applied on the Part-A base ---")
    print("  high-conf (cos>=%.2f) SAME applied: %d / %d" % (HICONF, len(hi_applied), len(hi_same)))
    print("  marginal SAME also merged:          %d" % len(marg_same_applied))
    print("  total contracted edges:             %d" % len(contracted))

    co_viol_after = _copresent_violations(final_of, cl_pairs)
    harm_zero = (co_viol_after == 0 and len(harm_diff) == 0 and len(harm_unsure) == 0)
    beats = (n_after / TP) < 6.143
    verdict = "PASS" if (off_ok and harm_zero and beats and base_viol == 0) else "FAIL"
    print("\n" + "=" * 96)
    print("ACCEPTANCE: %s  | OFF-reproduces-base=%s  frags %.3f<6.143=%s  co-present-HARM=%d  "
          "owner-DIFF-HARM=%d" % (verdict, off_ok, n_after / TP, beats, co_viol_after, len(harm_diff)))
    print("=" * 96)

    summary = dict(
        multicut_floor=MULTICUT_FLOOR, part_a_unmasked_floor=REID_APP_UNMASKED_FLOOR,
        true_players=TP, base_clusters=n_base, base_frags=round(n_base / TP, 3),
        base_copresent_violations=base_viol, off_reproduces_base=bool(off_ok),
        after_clusters=n_after, after_frags=round(n_after / TP, 3),
        after_copresent_violations=co_viol_after,
        contracted_edges=len(contracted), att_edges=on_stats["n_multicut_att_edges"],
        att_fallback=on_stats["n_multicut_att_fallback"], cannot_link_edges=on_stats["n_multicut_cannot_link"],
        owner_diff_merged_HARM=harm_diff, owner_unsure_merged=harm_unsure,
        highconf_recoveries_applied=len(hi_applied), highconf_recoveries_total=len(hi_same),
        marginal_same_merged=len(marg_same_applied), verdict=verdict,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=list))
    print("\nwrote %s" % (OUT_DIR / "summary.json"))


def o_cos(owner, a, b):
    for o in owner:
        if o["a"] == a and o["b"] == b:
            return o["cos"]
    return 1.0


if __name__ == "__main__":
    main()

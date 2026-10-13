"""Analyze §3 re-measurement configs: impure-tracklet count (I0-2 criterion) + end-to-end frags/HARM
(Part-A base + WS-merge, via _partition + run_multicut_merge). Torch-free."""
import sys, json
from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import REID_APP_SIM_FLOOR, NEG_GRAPH_MIN_OVERLAP, REID_APP_UNMASKED_FLOOR, MULTICUT_FLOOR
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, aggregate_track_parts, masked_mean_cosine)
from src.exp_det_track.postprocess.multicut import run_multicut_merge
from src.exp_det_track.tracker.neg_graph import build_negative_graph
from scripts.probe_bpbreid.ws_lever1a_measure import _partition

configs = sys.argv[1:]  # list of scratch/exp pipeline dirs (each holds stage_5 + a seeded stage_2b)
# Embeddings are identical across configs (seeded from one source) -> load once from the first config dir.
EMB = load_embeddings(pd.read_parquet(Path(configs[0])/"stage_2b_embeddings.parquet"))
_owner_p = Path("data/experiments/wsresearch_2026-07-12/component3_multicut/multicut_extra_merges.json")
OWNER = json.loads(_owner_p.read_text()) if _owner_p.exists() else []   # owner-HARM optional (skip if absent)
TP = 14; MIN_DETS = 12; MIN_SIDE = 5

def per_det_app(parts, vis):
    return aggregate_track_parts(parts[None, :, :], vis[None, :])

def count_impure(s5):
    """I0-2 criterion: tracklet impure if deepest temporal 2-split seam cosine < REID_APP_SIM_FLOOR."""
    orig = s5[s5.box_source == "original"]
    n_impure = 0; n_test = 0
    for tid, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        dets = []
        for r in g.itertuples(index=False):
            e = EMB.get((int(r.frame_id), int(r.src_det_idx)))
            if e is not None:
                dets.append(per_det_app(e[0], e[1]))
        if len(dets) < MIN_DETS:
            continue
        n_test += 1
        best = 1.0
        for k in range(MIN_SIDE, len(dets) - MIN_SIDE + 1):
            L = [dets[i][0] for i in range(k)]; Lv = [dets[i][1] for i in range(k)]
            R = [dets[i][0] for i in range(k, len(dets))]; Rv = [dets[i][1] for i in range(k, len(dets))]
            la = aggregate_track_parts(np.array(L), np.array(Lv))
            ra = aggregate_track_parts(np.array(R), np.array(Rv))
            c = masked_mean_cosine(la, ra)
            if not np.isnan(c):
                best = min(best, c)
        if best < REID_APP_SIM_FLOOR:
            n_impure += 1
    return n_impure, n_test

def frags_harm(s5):
    orig = s5[s5.box_source == "original"]
    partA = _partition(s5, EMB, unmasked_fallback=True, unmasked_floor=REID_APP_UNMASKED_FLOOR)
    n_base = len(set(partA.values()))
    partA_df = s5.copy(); partA_df["track_id"] = partA_df["track_id"].map(partA).astype("int64")
    ta, _ = build_track_appearance(partA_df, EMB, log=None)
    df, st = run_multicut_merge(partA_df, ta, MULTICUT_FLOOR, NEG_GRAPH_MIN_OVERLAP, unmasked_fallback=True)
    n_after = st["n_multicut_after"]
    # compose stage_5 tid -> final via DSU over contracted edges (min canonical)
    pt = sorted(set(partA.values())); par = {t: t for t in pt}
    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for _c, a, b in st["multicut_contracted_edges"]:
        ra, rb = find(a), find(b)
        if ra != rb: par[min(ra, rb)] = par[max(ra, rb)] = min(ra, rb)
    final = {tid: find(partA[tid]) for tid in partA}
    # co-present HARM (structural) on stage_5 frame sets
    tf = {int(t): set(int(f) for f in g.frame_id) for t, g in orig.groupby("track_id")}
    cl = build_negative_graph(tf, NEG_GRAPH_MIN_OVERLAP).to_pairs()
    coviol = sum(1 for a, b in cl if final.get(a) is not None and final.get(a) == final.get(b))
    # owner HARM
    def merged(a, b): return a in final and b in final and final[a] == final[b]
    diff = [(o["a"], o["b"]) for o in OWNER if o["verdict"] == "DIFF"]
    uns = [(o["a"], o["b"]) for o in OWNER if o["verdict"] == "UNSURE"]
    harm_diff = sum(1 for a, b in diff if merged(a, b)); harm_uns = sum(1 for a, b in uns if merged(a, b))
    return n_base, n_after, coviol, harm_diff, harm_uns, st["n_multicut_contracted"]

print("%-8s %-7s %-7s %-9s %-9s %-8s %-7s %-6s %-6s" % (
    "cfg", "impure", "ntest", "s5_trk", "base_cl", "after_cl", "frags", "coHARM", "ownHARM"))
print("-"*80)
for d in configs:
    p = Path(d)/"stage_5_tracks_merged.parquet"
    if not p.exists():
        print(f"{Path(d).name:8s} MISSING stage_5"); continue
    s5 = pd.read_parquet(p)
    imp, ntest = count_impure(s5)
    nb, na, cov, hd, hu, nc = frags_harm(s5)
    print("%-8s %-7d %-7d %-9d %-9d %-8d %-7.3f %-6d %-6d" % (
        Path(d).name, imp, ntest, s5.track_id.nunique(), nb, na, na/TP, cov, hd+hu))

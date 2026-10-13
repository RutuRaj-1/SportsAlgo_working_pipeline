#!/usr/bin/env python
"""WS-research Component 3 — constrained-multicut DESIGN STUDY (gates all of WS-merge).

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_wsresearch.md  §Component 3.
MEASURE-ONLY. On the EXISTING run_swin6_appearance_ON stage_5 tracklets + swin6 embeddings + the neg-graph,
prototype constrained correlation clustering and compare its partition against (a) the current greedy
pairwise AFLink (= the real stage_6 partition, verified in ws1b) and (b) an unconstrained DSU/union-find
baseline.

Graph
-----
  nodes           = 140 stage_5 tracklets
  attractive edge = masked_mean_cosine(a,b) >= REID_APP_SIM_FLOOR (0.9098)  [weight = cos]
  repulsive edge  = neg-graph co-present cannot-link (share > NEG_GRAPH_MIN_OVERLAP frames) [HARD]

Methods
-------
  GREEDY   : the shipped connector partition (geometric AFLink + §4b veto + appearance-led proposer).
  DSU      : union ALL attractive edges, ignore cannot-link (shows why the constraint matters).
  MULTICUT : constrained GAEC (contract highest-cos attractive edge, never uniting a cannot-link pair)
             + one KL-style boundary-move refinement.

Metrics (dispatch): frags/player · co-present false-merge (objective NONE-false-merge, measurable now) ·
recovered-merges greedy missed. The same-kit look-alike HARM (two DIFFERENT non-co-present players wrongly
merged by appearance) needs owner adjudication -> we EMIT a labelling manifest (multicut_extra_merges.json,
scoped1-style) + paired visuals for the differential merges, and report that HARM as owner-gated.

KILL-CRITERION: if MULTICUT does not beat GREEDY (fewer frags) with co-present-HARM=0 AND the differential
merges survive owner labelling at HARM=0 -> the same-kit wall is confirmed, WS-merge dies (P2 the only lever).
This script reports everything measurable now and surfaces the manifest that closes the verdict.

Out -> data/experiments/wsresearch_2026-07-12/component3_multicut/
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws3_multicut.py
"""
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH, NEG_GRAPH_MIN_OVERLAP,
    NEG_GRAPH_ENABLED, REID_APP_SIM_FLOOR, AFLINK_APP_STAB_GATE_PX, AFLINK_APP_MAX_GAP_FRAMES,
    REID_APP_CONSUMER_ENABLED,
)
from src.exp_det_track.postprocess.reid_appearance import (
    load_embeddings, build_track_appearance, masked_mean_cosine,
)
from src.exp_det_track.postprocess.aflink import (
    _build_summaries, score_pair, _euclidean, _app_within_gap, _gate_distance,
    _track_centroids_and_frames, _greedy_assign, _resolve_chains,
    run_aflink, run_aflink_appearance_lead,
)
from src.exp_det_track.tracker.neg_graph import build_negative_graph

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5 = PIPE / "stage_5_tracks_merged.parquet"
S2B = PIPE / "stage_2b_embeddings.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT_DIR = _REPO / "data/experiments/wsresearch_2026-07-12/component3_multicut"

FLOOR = REID_APP_SIM_FLOOR
TRUE_PLAYERS = 14
HICONF = 0.95   # cos above this = confidently-same (owner-eval SAME/DIFF split point, session-30)


# --------------------------------------------------------------------------------------------------
# partition helpers (partition = dict tracklet_id -> cluster_label)
# --------------------------------------------------------------------------------------------------
def _clusters(part):
    out = {}
    for t, c in part.items():
        out.setdefault(c, set()).add(t)
    return list(out.values())


def _intra_pairs(part):
    """set of frozenset({a,b}) for tracklets in the same cluster."""
    pairs = set()
    for cl in _clusters(part):
        for a, b in combinations(sorted(cl), 2):
            pairs.add(frozenset((a, b)))
    return pairs


def _copresent_violations(part, cl_edges):
    """# cannot-link (co-present) pairs that land in the SAME cluster."""
    ip = _intra_pairs(part)
    return sum(1 for e in cl_edges if e in ip)


# --------------------------------------------------------------------------------------------------
# GREEDY partition — reconstruct the shipped connector's stage_5 -> stage_6 tracklet map at the
# TRACKLET-ID level via _resolve_chains (NOT detection keys: stage_5 already has 1993 shared-detection
# keys from the fwd/bwd merge, so key-join is ambiguous). This replicates ws1b's verified derivation.
# --------------------------------------------------------------------------------------------------
def greedy_partition(s5, emb):
    track_app, _ = build_track_appearance(s5, emb, log=None)
    summ = {s.track_id: s for s in _build_summaries(s5)}
    tids = sorted(summ.keys())

    # PASS 1 — geometric run_aflink + §4b appearance floor-gate veto.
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
            if REID_APP_CONSUMER_ENABLED and not np.isnan(cos) and cos < FLOOR:
                continue  # floor_rej
            app_key = float(cos) if (REID_APP_CONSUMER_ENABLED and not np.isnan(cos)) else float("-inf")
            p1_elig.append((sc, app_key, a.track_id, b.track_id))
    p1_elig.sort(key=lambda x: (x[0], x[1]), reverse=True)
    p1_accept = _greedy_assign([(g, t, h) for g, _k, t, h in p1_elig])
    p1_map = _resolve_chains(p1_accept, set(tids))

    geo = s5.copy()
    geo["track_id"] = geo["track_id"].map(p1_map).astype("int64")

    # PASS 2 — appearance-led proposer over the geometric output.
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

    # Compose: original stage_5 tracklet -> pass-1 id -> final cluster id.
    part = {t: int(p2_map[p1_map[t]]) for t in tids}
    return part


# --------------------------------------------------------------------------------------------------
# DSU baseline — union ALL attractive edges, ignore cannot-link.
# --------------------------------------------------------------------------------------------------
def dsu_partition(tids, att_edges):
    parent = {t: t for t in tids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for cos, a, b in att_edges:
        parent[find(a)] = find(b)
    return {t: find(t) for t in tids}


# --------------------------------------------------------------------------------------------------
# Constrained multicut — GAEC (cannot-link-aware contraction) + one KL boundary sweep.
# --------------------------------------------------------------------------------------------------
def multicut_partition(tids, att_edges, cl_set, cos_lookup):
    parent = {t: t for t in tids}
    members = {t: {t} for t in tids}
    # forbidden[root] = tracklets that cannot join this cluster (union of members' cannot-link neighbors)
    cl_nbr = {t: set() for t in tids}
    for e in cl_set:
        a, b = tuple(e)
        cl_nbr[a].add(b); cl_nbr[b].add(a)
    forbidden = {t: set(cl_nbr[t]) for t in tids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    # GAEC: contract highest-cos attractive edge if the merge introduces no cannot-link violation.
    for cos, a, b in sorted(att_edges, key=lambda e: -e[0]):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if members[ra] & forbidden[rb] or members[rb] & forbidden[ra]:
            continue  # would unite a cannot-link pair
        # merge rb into ra
        parent[rb] = ra
        members[ra] |= members[rb]
        forbidden[ra] |= forbidden[rb]
    part = {t: find(t) for t in tids}

    # KL-lite: try moving each tracklet to the neighbor cluster with max attractive gain (cannot-link safe).
    moved = _kl_sweep(part, tids, cl_nbr, cos_lookup)
    return part, moved


def multicut_on_greedy(seed_part, tids, att_edges, cl_nbr):
    """The real WS-merge candidate: constrained GAEC SEEDED on the greedy partition — start from greedy's
    clusters and contract cross-cluster attractive edges (highest cos first) whenever the merge introduces
    no cannot-link violation. Strictly ADDITIVE over greedy (only merges clusters, never splits), so its
    extra merges are exactly the clean recoveries greedy missed."""
    # relabel seed clusters to canonical roots
    root = {t: seed_part[t] for t in tids}
    members = {}
    forbidden = {}
    for t in tids:
        members.setdefault(root[t], set()).add(t)
    for r, mem in members.items():
        f = set()
        for m in mem:
            f |= cl_nbr[m]
        forbidden[r] = f

    parent = {r: r for r in members}
    contracted = []   # the actual GAEC merge decisions (cos, a, b) that reduced the greedy partition

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    for cos, a, b in sorted(att_edges, key=lambda e: -e[0]):
        ra, rb = find(root[a]), find(root[b])
        if ra == rb:
            continue
        if members[ra] & forbidden[rb] or members[rb] & forbidden[ra]:
            continue
        parent[rb] = ra
        members[ra] |= members[rb]
        forbidden[ra] |= forbidden[rb]
        contracted.append((float(cos), int(a), int(b)))
    return {t: find(root[t]) for t in tids}, contracted


def _kl_sweep(part, tids, cl_nbr, cos_lookup):
    """One boundary-move refinement. Move t to a cluster if it raises sum-cos to that cluster over its
    current cluster, without creating a cannot-link violation. Returns #moves made."""
    moved = 0
    clusters = {}
    for t, c in part.items():
        clusters.setdefault(c, set()).add(t)
    for t in tids:
        cur = part[t]
        # gain to current cluster
        def gain(cluster_members):
            return sum(cos_lookup.get(frozenset((t, m)), 0.0) for m in cluster_members if m != t)
        cur_gain = gain(clusters[cur])
        best, best_gain = cur, cur_gain
        # candidate target clusters = clusters of appearance-neighbors of t
        cand_clusters = {part[m] for m in tids if m != t and cos_lookup.get(frozenset((t, m)), 0.0) >= FLOOR}
        for cc in cand_clusters:
            if cc == cur:
                continue
            cm = clusters[cc]
            if cl_nbr[t] & cm:
                continue  # cannot-link violation
            g = gain(cm)
            if g > best_gain + 1e-9:
                best, best_gain = cc, g
        if best != cur:
            clusters[cur].discard(t)
            clusters[best].add(t)
            part[t] = best
            moved += 1
    return moved


# --------------------------------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("WS COMPONENT 3 — constrained-multicut design study")
    print("floor=%.4f | cannot-link=co-present>%d frames | true_players=%d" % (FLOOR, NEG_GRAPH_MIN_OVERLAP, TRUE_PLAYERS))
    print("=" * 96)

    s5 = pd.read_parquet(S5)
    orig = s5[s5.box_source == "original"]
    emb = load_embeddings(pd.read_parquet(S2B))
    track_app, _ = build_track_appearance(s5, emb, log=None)
    tids = sorted(int(t) for t in orig.track_id.unique())

    # cannot-link (co-present) edges from stage_5 frame-sets (the neg-graph definition).
    tf = {int(t): set(int(f) for f in g.frame_id) for t, g in orig.groupby("track_id")}
    neg = build_negative_graph(tf, NEG_GRAPH_MIN_OVERLAP)
    cl_set = set(frozenset(p) for p in neg.to_pairs())

    # attractive edges: masked cosine >= floor for every pair with descriptors on both sides.
    att_edges = []
    cos_lookup = {}
    for a, b in combinations(tids, 2):
        aa, ab = track_app.get(a), track_app.get(b)
        if aa is None or ab is None:
            continue
        cos = masked_mean_cosine(aa, ab)
        if np.isnan(cos):
            continue
        cos_lookup[frozenset((a, b))] = float(cos)
        if cos >= FLOOR:
            att_edges.append((float(cos), a, b))
    n_att_copresent = sum(1 for cos, a, b in att_edges if frozenset((a, b)) in cl_set)
    print("nodes=%d  attractive edges(cos>=floor)=%d  (of which co-present cannot-link=%d)  cannot-link edges=%d"
          % (len(tids), len(att_edges), n_att_copresent, len(cl_set)))

    # cannot-link neighbor sets (shared by the seeded method).
    cl_nbr = {t: set() for t in tids}
    for e in cl_set:
        a, b = tuple(e)
        cl_nbr[a].add(b); cl_nbr[b].add(a)

    greedy = greedy_partition(s5, emb)
    dsu = dsu_partition(tids, att_edges)
    multicut, kl_moves = multicut_partition(tids, att_edges, cl_set, cos_lookup)
    mc_greedy, contracted = multicut_on_greedy(greedy, tids, att_edges, cl_nbr)   # the real WS-merge candidate
    print("KL refinement moves (from-scratch multicut): %d" % kl_moves)

    def stat(name, part):
        nc = len(set(part.values()))
        frags = nc / TRUE_PLAYERS
        viol = _copresent_violations(part, cl_set)
        return dict(method=name, clusters=nc, frags=round(frags, 3), copresent_false_merge=viol)

    rows = [stat("GREEDY (stage_6)", greedy), stat("DSU (unconstrained)", dsu),
            stat("MULTICUT (from scratch)", multicut),
            stat("MULTICUT-on-GREEDY (WS-merge)", mc_greedy)]
    print("\n%-24s %-9s %-8s %-s" % ("method", "clusters", "frags", "co-present false-merge"))
    print("-" * 72)
    for r in rows:
        print("%-24s %-9d %-8.3f %d" % (r["method"], r["clusters"], r["frags"], r["copresent_false_merge"]))

    # recovered merges = the ACTUAL contracted edges (the GAEC merge DECISIONS that reduced greedy 86->N),
    # NOT the transitive intra-pair closure — this is the minimal owner-labelling set. The seeded method is
    # strictly additive so every contracted edge is a genuine "greedy missed this" recovery.
    n_cluster_merges = len(set(greedy.values())) - len(set(mc_greedy.values()))
    rec_list = []
    for cos, a, b in contracted:
        a2, b2 = sorted((a, b))
        cop = len(tf[a2] & tf[b2])
        rec_list.append(dict(a=a2, b=b2, cos=round(float(cos), 4), copresent_frames=cop,
                             co_present=bool(frozenset((a2, b2)) in cl_set),
                             confidence=("high" if cos >= HICONF else "marginal")))
    rec_list.sort(key=lambda r: -r["cos"])
    greedy_only = _intra_pairs(greedy) - _intra_pairs(mc_greedy)   # 0 by construction
    n_rec_copres = sum(1 for r in rec_list if r["co_present"])
    n_rec_high = sum(1 for r in rec_list if r["confidence"] == "high" and not r["co_present"])
    n_rec_marg = sum(1 for r in rec_list if r["confidence"] == "marginal" and not r["co_present"])
    print("\n--- recovered merges (MULTICUT-on-GREEDY contracted edges greedy missed) ---")
    print("  cluster merges=%d (86->%d) | contracted edges=%d | co-present(OBJECTIVE HARM)=%d | "
          "high-conf(>=%.2f)=%d | marginal(<%.2f)=%d"
          % (n_cluster_merges, len(set(mc_greedy.values())), len(rec_list), n_rec_copres,
             HICONF, n_rec_high, HICONF, n_rec_marg))
    print("  greedy-only pairs the WS-merge candidate split (0 by construction — seeded, additive)=%d"
          % len(greedy_only))

    # --- owner labelling manifest for the clean (non-co-present) recovered merges ---
    manifest = [dict(a=r["a"], b=r["b"], cos=r["cos"], gap=_gap(tf, r["a"], r["b"]),
                     confidence=r["confidence"], verdict="")
                for r in rec_list if not r["co_present"]]
    (OUT_DIR / "multicut_extra_merges.json").write_text(json.dumps(manifest, indent=2))

    # kill-criterion reasoning (measurable-now portion) — judged on the WS-merge candidate (mc-on-greedy).
    frags_greedy = rows[0]["frags"]; frags_mc = rows[3]["frags"]
    mc_copres_harm = rows[3]["copresent_false_merge"]
    beats_frags = frags_mc < frags_greedy
    clean_now = (mc_copres_harm == 0)
    n_owner_pending = len(manifest)
    if not beats_frags:
        verdict = ("MULTICUT does NOT reduce frags below greedy (%.3f vs %.3f) -> nothing to adjudicate; "
                   "same-kit wall stands, WS-merge dies here (P2 the only lever)." % (frags_mc, frags_greedy))
    elif not clean_now:
        verdict = ("MULTICUT reduces frags (%.3f<%.3f) BUT introduces %d co-present false-merges (objective "
                   "HARM>0) -> constrained relaxation is leaking; NOT a clean win." % (frags_mc, frags_greedy, mc_copres_harm))
    else:
        verdict = ("MULTICUT-on-GREEDY reduces frags (%.3f<%.3f, %d cluster merges) at co-present-HARM=0 via "
                   "%d contracted edges (%d high-conf>=%.2f, %d MARGINAL 0.91-0.95). The co-present cannot-link "
                   "only guards CO-VISIBLE pairs — different same-kit players who never co-appear are UNGUARDED, "
                   "and %d of %d recoveries sit in the marginal band where session-30 owner labels found "
                   "SAME/DIFF do NOT separate. GO/NO-GO is OWNER-GATED on multicut_extra_merges.json: if the "
                   "marginal band is mostly look-alikes -> same-kit wall confirmed, WS-merge dies (P2 only lever); "
                   "the %d high-conf edges MAY be a smaller genuine win." %
                   (frags_mc, frags_greedy, n_cluster_merges, len(rec_list), n_rec_high, HICONF, n_rec_marg,
                    n_rec_marg, len(rec_list), n_rec_high))
    print("\nKILL-CRITERION VERDICT: " + verdict)

    summary = dict(
        floor=FLOOR, true_players=TRUE_PLAYERS, nodes=len(tids),
        attractive_edges=len(att_edges), attractive_copresent=n_att_copresent, cannot_link_edges=len(cl_set),
        kl_moves_from_scratch=kl_moves, methods=rows,
        recovered_total=len(rec_list), recovered_copresent_HARM=n_rec_copres,
        recovered_clean_highconf=n_rec_high, recovered_clean_marginal=n_rec_marg,
        greedy_only_pairs=len(greedy_only), owner_manifest_pairs=n_owner_pending,
        dsu_copresent_false_merge=rows[1]["copresent_false_merge"], verdict=verdict,
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.DataFrame(rec_list).to_csv(OUT_DIR / "recovered_merges.csv", index=False)

    _render_recovered_visuals(s5, rec_list)
    print("\nwrote summary.json , recovered_merges.csv , multicut_extra_merges.json (%d for owner) , visuals -> %s"
          % (n_owner_pending, OUT_DIR))
    print("=" * 96)


def _gap(tf, a, b):
    fa, fb = tf[a], tf[b]
    if fa & fb:
        return 0
    return int(max(min(fb) - max(fa), min(fa) - max(fb)))


def _render_recovered_visuals(s5, rec_list):
    """Side-by-side rep crops for each recovered merge (owner adjudication substrate)."""
    orig = s5[s5.box_source == "original"]
    reps = {}
    for tid, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        mid = g.iloc[len(g) // 2]
        reps[int(tid)] = (int(mid.frame_id), mid[["x1", "y1", "x2", "y2"]].values.astype(float))
    need = {}
    for r in rec_list:
        for t in (r["a"], r["b"]):
            if t in reps:
                need.setdefault(reps[t][0], []).append(t)
    crops = {}
    cap = cv2.VideoCapture(str(VIDEO))
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        H, W = fr.shape[:2]
        for t in need[fi]:
            b = reps[t][1]
            x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(W, int(b[2])), min(H, int(b[3]))
            c = fr[y1:y2, x1:x2]
            if c.size:
                s = 160 / c.shape[0]
                crops[t] = cv2.resize(c, (max(1, int(c.shape[1] * s)), 160))
    cap.release()
    sub = OUT_DIR / "recovered_visuals"
    sub.mkdir(exist_ok=True)
    n = 0
    for r in rec_list:
        ca, cb = crops.get(r["a"]), crops.get(r["b"])
        if ca is None or cb is None:
            continue
        img = np.hstack([ca, np.full((160, 6, 3), 40, np.uint8), cb])
        tag = "COPRES-HARM" if r["co_present"] else r["confidence"].upper()
        col = (40, 140, 240) if r["co_present"] else ((60, 200, 60) if r["confidence"] == "high" else (60, 180, 220))
        band = np.full((30, img.shape[1], 3), 22, np.uint8)
        cv2.putText(band, f"[{tag}] t{r['a']}<->t{r['b']} cos={r['cos']} copres={r['copresent_frames']}",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        cv2.imwrite(str(sub / f"{tag}_t{r['a']}_t{r['b']}.png"), np.vstack([band, img]))
        n += 1
    print("   rendered %d recovered-merge visuals -> %s/" % (n, sub.name))


if __name__ == "__main__":
    main()

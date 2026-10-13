# src/exp_det_track/postprocess/multicut.py
"""
WS-merge — constrained-multicut merge layer (Stage-6 post-AFLink).

WS-research Component 3 (verified in scripts/probe_bpbreid/ws3_multicut.py) = GO: a constrained
multicut SEEDED on the current (greedy AFLink) partition beats greedy at co-present-HARM=0. This is
the PRODUCTION port of that study's `multicut_on_greedy`: a strictly-ADDITIVE GAEC pass that only
merges the current partition's clusters (never splits), contracting the highest-cosine appearance
edges under a HARD co-present cannot-link constraint.

Graph (built on the CURRENT partition, i.e. the post-AFLink track_ids):
  nodes           = current track_ids (box_source == "original")
  attractive edge = masked_mean_cosine(a, b) >= floor, with the Lever-1 Part-A UNMASKED fallback used
                    when the masked metric abstains (NaN: no jointly-visible parts) and both sides have
                    descriptors — so the merge layer inherits the same abstain handling as the §4b veto.
  repulsive edge  = neg-graph co-present cannot-link (share > neg_graph_min_overlap frames) — HARD.

Method: GAEC seeded on identity (each current track is its own cluster, so the pass is strictly
additive over the current partition). Contract the highest-cosine attractive edge whenever the merge
unites no cannot-link pair. NO KL boundary-move refinement — that can MOVE a tracklet between clusters
(a split), which violates the "only merges, never splits" guardrail; the verified WS-merge candidate is
GAEC-only, and this port matches it. Gap is NOT limited: long re-entries are recovered by construction;
the floor + hard cannot-link are the safety.

Numpy-only (imports only the arm-E similarity math + the neg-graph builder); no torch / cv2. Default-OFF
at the call site (STAGE6_MULTICUT_ENABLED) => Stage-6 output byte-identical.
"""
from __future__ import annotations

import logging
from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.exp_det_track.tracker.neg_graph import build_negative_graph
from src.exp_det_track.postprocess.reid_appearance import (
    TrackAppearance, masked_mean_cosine, mean_cosine,
)

log = logging.getLogger(__name__)


def _build_edges(
    tids: List[int],
    track_app: Dict[int, TrackAppearance],
    floor: float,
    unmasked_fallback: bool,
) -> Tuple[List[Tuple[float, int, int]], int]:
    """Attractive edges (cos, a, b) with cos >= floor for pairs with descriptors on both sides.

    Masked (vis-weighted) cosine is primary; on a masked-NaN abstain WITH descriptors on both sides and
    unmasked_fallback ON, fall back to the UNMASKED mean cosine (Lever-1 Part A) so the merge layer sees
    the same pairs the §4b veto's fallback does. Returns (att_edges, n_fallback_edges).
    """
    att: List[Tuple[float, int, int]] = []
    n_fallback = 0
    for a, b in combinations(tids, 2):
        aa, ab = track_app.get(a), track_app.get(b)
        if aa is None or ab is None:
            continue
        cos = masked_mean_cosine(aa, ab)
        if np.isnan(cos):
            if not unmasked_fallback:
                continue
            cos = mean_cosine(aa, ab)   # Part-A unmasked fallback on abstain
            if np.isnan(cos):
                continue
            used_fallback = True
        else:
            used_fallback = False
        if cos >= floor:
            att.append((float(cos), a, b))
            if used_fallback:
                n_fallback += 1
    return att, n_fallback


def gaec_seeded_merge(
    seed_part: Dict[int, int],
    tids: List[int],
    att_edges: List[Tuple[float, int, int]],
    cl_nbr: Dict[int, Set[int]],
) -> Tuple[Dict[int, int], List[Tuple[float, int, int]]]:
    """Constrained GAEC seeded on ``seed_part`` (strictly additive — only merges clusters).

    Port of ws3_multicut.multicut_on_greedy. Contracts cross-cluster attractive edges highest-cosine
    first whenever the merge introduces no cannot-link violation. Returns (node -> merged cluster root,
    contracted-edge list) where each contracted edge is a genuine "greedy missed this" recovery.
    """
    root = {t: seed_part[t] for t in tids}
    members: Dict[int, Set[int]] = {}
    for t in tids:
        members.setdefault(root[t], set()).add(t)
    forbidden: Dict[int, Set[int]] = {}
    for r, mem in members.items():
        f: Set[int] = set()
        for m in mem:
            f |= cl_nbr[m]
        forbidden[r] = f

    parent = {r: r for r in members}
    contracted: List[Tuple[float, int, int]] = []

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for cos, a, b in sorted(att_edges, key=lambda e: -e[0]):
        ra, rb = find(root[a]), find(root[b])
        if ra == rb:
            continue
        if members[ra] & forbidden[rb] or members[rb] & forbidden[ra]:
            continue  # would unite a cannot-link (co-present) pair
        parent[rb] = ra
        members[ra] |= members[rb]
        forbidden[ra] |= forbidden[rb]
        contracted.append((float(cos), int(a), int(b)))
    return {t: find(root[t]) for t in tids}, contracted


def run_multicut_merge(
    df: pd.DataFrame,
    track_app: Dict[int, TrackAppearance],
    floor: float,
    neg_graph_min_overlap: int,
    unmasked_fallback: bool = False,
    log_: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply the WS-merge constrained-multicut pass to a Stage-6 partition.

    Args:
        df                   : current Stage-6 tracks (post-AFLink). Same schema; track_ids are the
                               clusters the pass merges (seed = identity => strictly additive).
        track_app            : {track_id: arm-E TrackAppearance}, built by the caller from THIS df's
                               original-box detections so a merged track's descriptor covers all members.
        floor                : attractive-edge cosine floor (MULTICUT_FLOOR).
        neg_graph_min_overlap: co-present cannot-link threshold (NEG_GRAPH_MIN_OVERLAP); HARD constraint.
        unmasked_fallback    : Lever-1 Part A — use the unmasked cosine when the masked metric abstains.
        log_                 : optional logger (loud accounting).

    Returns:
        (merged_df, stats) — merged_df has the same schema/rows with track_ids remapped to the min id of
        each merged cluster; stats carries n_multicut_* counters.
    """
    lg = log_ or log
    orig = df[df["box_source"] == "original"]
    tids = sorted(int(t) for t in orig["track_id"].unique())
    n_before = df["track_id"].nunique()

    # cannot-link (co-present) neighbours from the CURRENT partition's frame sets — HARD constraint.
    track_frames: Dict[int, Set[int]] = {
        int(t): set(int(f) for f in g["frame_id"]) for t, g in orig.groupby("track_id")
    }
    neg = build_negative_graph(track_frames, neg_graph_min_overlap)
    cl_pairs = neg.to_pairs()
    cl_nbr: Dict[int, Set[int]] = {t: set() for t in tids}
    for a, b in cl_pairs:
        cl_nbr[a].add(b)
        cl_nbr[b].add(a)

    att_edges, n_fallback = _build_edges(tids, track_app, floor, unmasked_fallback)
    n_att_copresent = sum(1 for _c, a, b in att_edges if b in cl_nbr[a])

    seed = {t: t for t in tids}   # identity seed => strictly additive over the current partition
    merged_part, contracted = gaec_seeded_merge(seed, tids, att_edges, cl_nbr)

    # Relabel each merged cluster to the minimum member track_id (lower-id-wins, matching AFLink).
    cluster_members: Dict[int, List[int]] = {}
    for t, r in merged_part.items():
        cluster_members.setdefault(r, []).append(t)
    id_map: Dict[int, int] = {}
    for r, mem in cluster_members.items():
        canon = min(mem)
        for t in mem:
            id_map[t] = canon

    merged_df = df.copy()
    merged_df["track_id"] = merged_df["track_id"].map(lambda t: id_map.get(int(t), int(t))).astype("int64")
    merged_df = merged_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    n_after = merged_df["track_id"].nunique()

    lg.warning(
        "[Stage 6][MULTICUT] WS-merge pass: nodes=%d  attractive edges(cos>=%.4f)=%d "
        "(fallback=%d, co-present=%d)  cannot-link edges=%d  contracted=%d  tracks %d -> %d.",
        len(tids), floor, len(att_edges), n_fallback, n_att_copresent, len(cl_pairs),
        len(contracted), n_before, n_after,
    )
    for canon, mem in sorted(cluster_members.items()):
        if len(mem) > 1:
            lg.info("[Stage 6][MULTICUT] merged into track_id=%d: %s", min(mem), sorted(mem))

    stats = {
        "n_multicut_before"      : n_before,
        "n_multicut_after"       : n_after,
        "n_multicut_contracted"  : len(contracted),
        "n_multicut_att_edges"   : len(att_edges),
        "n_multicut_att_fallback": n_fallback,
        "n_multicut_att_copresent": n_att_copresent,
        "n_multicut_cannot_link" : len(cl_pairs),
        "multicut_contracted_edges": [(round(c, 4), a, b) for c, a, b in contracted],
    }
    return merged_df, stats

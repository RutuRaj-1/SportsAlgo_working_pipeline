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
from typing import Any, Dict, List, Optional, Set, Tuple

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
    track_frames: Optional[Dict[int, Set[int]]] = None,
    rejected_out: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[Dict[int, int], List[Tuple[float, int, int]]]:
    """Constrained GAEC seeded on ``seed_part`` (strictly additive — only merges clusters).

    Port of ws3_multicut.multicut_on_greedy. Contracts cross-cluster attractive edges highest-cosine
    first whenever the merge introduces no cannot-link violation and (when track_frames is provided)
    no duplicate (track_id, frame_id) collision across merged cluster observations.
    """
    root = {t: seed_part[t] for t in tids}
    members: Dict[int, Set[int]] = {}
    for t in tids:
        members.setdefault(root[t], set()).add(t)
    forbidden: Dict[int, Set[int]] = {}
    cluster_frames: Dict[int, Set[int]] = {}
    for r, mem in members.items():
        f: Set[int] = set()
        fs: Set[int] = set()
        for m in mem:
            f |= cl_nbr.get(m, set())
            if track_frames is not None:
                fs |= track_frames.get(m, set())
        forbidden[r] = f
        cluster_frames[r] = fs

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
            if rejected_out is not None:
                rejected_out.append({
                    "tail_id": int(a),
                    "head_id": int(b),
                    "method": "gaec_multicut",
                    "accepted": False,
                    "app_similarity": round(float(cos), 4),
                    "rejection_reason": "CANNOT_LINK_CO_PRESENT",
                })
            continue  # would unite a cannot-link (co-present) pair
        if track_frames is not None and (cluster_frames[ra] & cluster_frames[rb]):
            if rejected_out is not None:
                rejected_out.append({
                    "tail_id": int(a),
                    "head_id": int(b),
                    "method": "gaec_multicut",
                    "accepted": False,
                    "app_similarity": round(float(cos), 4),
                    "rejection_reason": "DUPLICATE_TRACK_FRAME_CONFLICT",
                })
            continue  # would create duplicate (track_id, frame_id) collision
        parent[rb] = ra
        members[ra] |= members[rb]
        forbidden[ra] |= forbidden[rb]
        if track_frames is not None:
            cluster_frames[ra] |= cluster_frames[rb]
        contracted.append((float(cos), int(a), int(b)))
    return {t: find(root[t]) for t in tids}, contracted


def run_multicut_merge(
    df: pd.DataFrame,
    track_app: Dict[int, TrackAppearance],
    floor: float,
    neg_graph_min_overlap: int,
    unmasked_fallback: bool = False,
    log_: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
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

    # Track exact frames across ALL rows of df to prevent DUPLICATE_TRACK_FRAME_CONFLICT
    all_track_frames: Dict[int, Set[int]] = {}
    for t, g in df.groupby("track_id"):
        f_list = [int(f) for f in g["frame_id"].tolist()]
        if len(f_list) != len(set(f_list)):
            raise RuntimeError(
                f"[Stage 6][MULTICUT] Input track_id={int(t)} already contains duplicate (track_id, frame_id) rows."
            )
        all_track_frames[int(t)] = set(f_list)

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
    rejected_details: List[Dict[str, Any]] = []
    merged_part, contracted = gaec_seeded_merge(
        seed,
        tids,
        att_edges,
        cl_nbr,
        track_frames=all_track_frames,
        rejected_out=rejected_details,
    )

    # Relabel each merged cluster to the minimum member track_id (lower-id-wins, matching AFLink).
    # Defensive invariant: if any component would overlap in frames, reject the whole component cleanly.
    cluster_members: Dict[int, List[int]] = {}
    for t, r in merged_part.items():
        cluster_members.setdefault(r, []).append(t)

    id_map: Dict[int, int] = {int(t): int(t) for t in df["track_id"].unique()}
    rejected_components = 0
    for r, mem in cluster_members.items():
        if len(mem) <= 1:
            canon = mem[0]
            id_map[canon] = canon
            continue
        total_rows_expected = sum(len(all_track_frames.get(m, set())) for m in mem)
        union_frames: Set[int] = set()
        for m in mem:
            union_frames |= all_track_frames.get(m, set())
        if len(union_frames) != total_rows_expected:
            rejected_components += 1
            lg.warning(
                "[Stage 6][MULTICUT] Rejecting conflicting component %s due to DUPLICATE_TRACK_FRAME_CONFLICT.",
                sorted(mem),
            )
            for m in mem:
                id_map[int(m)] = int(m)
            continue
        canon = min(mem)
        for t in mem:
            id_map[int(t)] = int(canon)

    merged_df = df.copy()
    merged_df["track_id"] = merged_df["track_id"].map(lambda t: id_map.get(int(t), int(t))).astype("int64")
    merged_df = merged_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    n_after = merged_df["track_id"].nunique()

    n_conflict_rej = sum(1 for e in rejected_details if e.get("rejection_reason") == "DUPLICATE_TRACK_FRAME_CONFLICT")
    lg.warning(
        "[Stage 6][MULTICUT] WS-merge pass: nodes=%d  attractive edges(cos>=%.4f)=%d "
        "(fallback=%d, co-present=%d)  cannot-link edges=%d  contracted=%d  conflict_rejected=%d  tracks %d -> %d.",
        len(tids), floor, len(att_edges), n_fallback, n_att_copresent, len(cl_pairs),
        len(contracted), n_conflict_rej, n_before, n_after,
    )
    for canon, mem in sorted(cluster_members.items()):
        if len(mem) > 1 and id_map.get(mem[0]) == min(mem):
            lg.info("[Stage 6][MULTICUT] merged into track_id=%d: %s", min(mem), sorted(mem))

    accepted_details = [
        {
            "tail_id": int(a),
            "head_id": int(b),
            "method": "gaec_multicut",
            "accepted": True,
            "app_similarity": round(float(c), 4),
            "app_mode": "multicut",
        }
        for c, a, b in contracted
        if id_map.get(int(a)) == id_map.get(int(b))
    ]

    stats = {
        "n_multicut_before"      : n_before,
        "n_multicut_after"       : n_after,
        "n_multicut_contracted"  : len(contracted),
        "n_multicut_att_edges"   : len(att_edges),
        "n_multicut_att_fallback": n_fallback,
        "n_multicut_att_copresent": n_att_copresent,
        "n_multicut_cannot_link" : len(cl_pairs),
        "n_multicut_conflict_rejected": n_conflict_rej,
        "n_multicut_components_rejected": rejected_components,
        "multicut_contracted_edges": [(round(c, 4), a, b) for c, a, b in contracted],
        "multicut_accepted_details": accepted_details,
        "multicut_rejected_details": rejected_details,
        "multicut_id_map": {int(k): int(v) for k, v in id_map.items()},
    }
    return merged_df, stats

# src/exp_det_track/postprocess/swin6_relink.py
"""
Swin6 Offline Tracklet Re-Linking Module (Combination 3).

Applies an offline global association pass to reconnect fragmented tracklets
produced by online tracking (OC-SORT).

Enforces:
1. Negative graph / Co-presence: Strict non-overlap (no two tracklets co-existing on the same frame can merge).
2. Temporal direction and gap: Tracklet B must start strictly after Tracklet A ends, within max_gap frames.
3. Spatial feasibility: Euclidean displacement between tracklet endpoints must satisfy max_speed.
4. Swin6 Multi-Part Appearance: Multi-part cosine similarity (with joint-visibility masking and unmasked fallback)
   must meet or exceed sim_thresh, and both tracklets must have at least min_app_count valid crops.
5. Global 1:1 Assignment: Bipartite matching via Hungarian algorithm guarantees no many-to-one collapse,
   no branching, and strictly acyclic path chains.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from src.config import (
    SWIN6_RELINK_ENABLED,
    SWIN6_RELINK_MAX_GAP,
    SWIN6_RELINK_MAX_SPEED,
    SWIN6_RELINK_SIM_THRESH,
    SWIN6_RELINK_MIN_APP_COUNT,
    SWIN6_RELINK_W_APP,
    SWIN6_RELINK_W_SPATIAL,
    SWIN6_RELINK_W_TEMPORAL,
)
from src.exp_det_track.postprocess.reid_appearance import (
    APP_VIS_THRESH,
    TrackAppearance,
    build_track_appearance,
    masked_cosine_with_unmasked_fallback,
)

_log = logging.getLogger(__name__)


class TrackletSummary:
    """Summary of a tracklet's temporal, spatial, and appearance properties."""
    def __init__(
        self,
        track_id: int,
        start_frame: int,
        end_frame: int,
        frames: Set[int],
        first_box: np.ndarray,
        last_box: np.ndarray,
        first_center: np.ndarray,
        last_center: np.ndarray,
        n_obs: int,
        app: Optional[TrackAppearance] = None,
        n_app: int = 0,
    ) -> None:
        self.track_id = track_id
        self.start_frame = start_frame
        self.end_frame = end_frame
        self.frames = frames
        self.first_box = first_box
        self.last_box = last_box
        self.first_center = first_center
        self.last_center = last_center
        self.n_obs = n_obs
        self.app = app
        self.n_app = n_app


def extract_tracklet_summaries(
    df: pd.DataFrame,
    track_app: Optional[Dict[int, TrackAppearance]] = None,
    emb_counts: Optional[Dict[int, int]] = None,
) -> Dict[int, TrackletSummary]:
    """Extract temporal, spatial, and appearance summaries for each tracklet in df."""
    summaries: Dict[int, TrackletSummary] = {}
    grouped = df.groupby("track_id", sort=True)

    for tid, grp in grouped:
        tid_int = int(tid)
        grp_sorted = grp.sort_values("frame_id")
        frames = set(grp_sorted["frame_id"].astype(int))
        start_frame = int(grp_sorted["frame_id"].iloc[0])
        end_frame = int(grp_sorted["frame_id"].iloc[-1])

        first_row = grp_sorted.iloc[0]
        last_row = grp_sorted.iloc[-1]

        first_box = np.array([first_row["x1"], first_row["y1"], first_row["x2"], first_row["y2"]], dtype=np.float32)
        last_box = np.array([last_row["x1"], last_row["y1"], last_row["x2"], last_row["y2"]], dtype=np.float32)

        first_center = np.array([(first_box[0] + first_box[2]) / 2.0, (first_box[1] + first_box[3]) / 2.0], dtype=np.float32)
        last_center = np.array([(last_box[0] + last_box[2]) / 2.0, (last_box[1] + last_box[3]) / 2.0], dtype=np.float32)

        app = track_app.get(tid_int) if track_app is not None else None
        n_app = emb_counts.get(tid_int, 0) if emb_counts is not None else (1 if app is not None else 0)

        summaries[tid_int] = TrackletSummary(
            track_id=tid_int,
            start_frame=start_frame,
            end_frame=end_frame,
            frames=frames,
            first_box=first_box,
            last_box=last_box,
            first_center=first_center,
            last_center=last_center,
            n_obs=len(grp_sorted),
            app=app,
            n_app=n_app,
        )

    return summaries


def swin6_offline_relink(
    df: pd.DataFrame,
    emb_by_key: Optional[Dict[Tuple[int, int], TrackAppearance]] = None,
    enabled: bool = SWIN6_RELINK_ENABLED,
    max_gap: int = SWIN6_RELINK_MAX_GAP,
    max_speed: float = SWIN6_RELINK_MAX_SPEED,
    sim_thresh: float = SWIN6_RELINK_SIM_THRESH,
    min_app_count: int = SWIN6_RELINK_MIN_APP_COUNT,
    w_app: float = SWIN6_RELINK_W_APP,
    w_spatial: float = SWIN6_RELINK_W_SPATIAL,
    w_temporal: float = SWIN6_RELINK_W_TEMPORAL,
    crop_gate: Optional[Dict[Tuple[int, int], Tuple[bool, float]]] = None,
    log: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Offline tracklet re-linking using Swin6 appearance, temporal constraints, and spatial feasibility.

    Parameters:
        df: Input DataFrame containing tracklet rows.
        emb_by_key: Mapping (frame_id, src_det_idx) -> TrackAppearance.
        enabled: Master toggle.
        max_gap: Maximum allowed frame gap between end of track A and start of track B.
        max_speed: Maximum plausible speed (pixels/frame).
        sim_thresh: Minimum Swin6 multi-part cosine similarity threshold.
        min_app_count: Minimum valid embedding crops required for appearance matching.
        w_app, w_spatial, w_temporal: Weights for linking cost formulation.

    Returns:
        (out_df, stats_dict)
    """
    logger = log or _log
    n_tracks_before = int(df["track_id"].nunique()) if len(df) > 0 else 0

    stats = {
        "n_tracks_before": n_tracks_before,
        "n_total_directed_pairs": 0,
        "n_candidates": 0,
        "n_forward_candidates": 0,
        "n_rejected_copresent": 0,
        "n_rejected_backward": 0,
        "n_rejected_gap": 0,
        "n_gap_eligible": 0,
        "n_rejected_speed": 0,
        "n_appearance_eligible": 0,
        "n_rejected_appearance": 0,
        "n_links_accepted": 0,
        "n_accepted": 0,
        "n_app_vetoed": 0,
        "n_tracks_after": n_tracks_before,
    }

    if not enabled or len(df) == 0 or n_tracks_before <= 1:
        logger.info("[Swin6-Relink] Skipped (enabled=%s, n_tracks=%d)", enabled, n_tracks_before)
        return df.copy(), stats

    # 1. Build tracklet appearances and count valid crops per tracklet
    track_app: Dict[int, TrackAppearance] = {}
    emb_counts: Dict[int, int] = {}

    if emb_by_key is not None and len(emb_by_key) > 0:
        track_app, app_stats = build_track_appearance(
            tracks_df=df,
            emb_by_key=emb_by_key,
            log=logger,
            crop_gate=crop_gate,
        )
        # Count original detections with valid embeddings per track_id
        orig_df = df[df["box_source"] == "original"]
        for tid, grp in orig_df.groupby("track_id"):
            cnt = 0
            for r in grp.itertuples(index=False):
                if (int(r.frame_id), int(r.src_det_idx)) in emb_by_key:
                    cnt += 1
            emb_counts[int(tid)] = cnt
    else:
        logger.warning(
            "[Swin6-Relink] No embeddings provided (emb_by_key is empty/None). "
            "Offline linking requires valid appearance evidence and will abstain."
        )

    # 2. Extract tracklet summaries
    summaries = extract_tracklet_summaries(df, track_app=track_app, emb_counts=emb_counts)
    track_ids = sorted(summaries.keys())
    n = len(track_ids)

    # Total weight sum for cost normalization
    w_sum = w_app + w_spatial + w_temporal
    if w_sum <= 0.0:
        w_sum = 1.0

    # 3. Construct candidate association cost matrix
    # Sources: tracklet i (tail). Targets: tracklet j (head).
    INF_COST = 1e6
    cost_matrix = np.full((n, n), INF_COST, dtype=np.float64)

    for i in range(n):
        tid_i = track_ids[i]
        sum_i = summaries[tid_i]

        for j in range(n):
            if i == j:
                continue

            stats["n_total_directed_pairs"] += 1
            tid_j = track_ids[j]
            sum_j = summaries[tid_j]

            # Constraint 1: Co-presence / Negative graph (hard cannot-link)
            if len(sum_i.frames & sum_j.frames) > 0:
                stats["n_rejected_copresent"] += 1
                continue

            # Constraint 2: Temporal direction (strictly forward in time)
            dt = sum_j.start_frame - sum_i.end_frame
            if dt <= 0:
                # Target occurs before source ends (backward temporal order)
                stats["n_rejected_backward"] += 1
                continue

            # Forward candidate pair (dt > 0)
            stats["n_candidates"] += 1
            stats["n_forward_candidates"] += 1

            # Constraint 2b: Maximum forward temporal gap
            if dt > max_gap:
                stats["n_rejected_gap"] += 1
                continue

            stats["n_gap_eligible"] += 1

            # Constraint 3: Spatial feasibility & maximum speed gate
            disp = float(np.linalg.norm(sum_j.first_center - sum_i.last_center))
            speed = disp / float(dt)
            if speed > max_speed:
                stats["n_rejected_speed"] += 1
                continue

            stats["n_appearance_eligible"] += 1

            # Constraint 4: Appearance evidence and multi-part similarity
            if (
                sum_i.app is None
                or sum_j.app is None
                or sum_i.n_app < min_app_count
                or sum_j.n_app < min_app_count
            ):
                stats["n_rejected_appearance"] += 1
                continue

            cos_sim, mode = masked_cosine_with_unmasked_fallback(
                sum_i.app, sum_j.app, vis_thresh=APP_VIS_THRESH
            )

            if mode == "abstain" or np.isnan(cos_sim) or cos_sim < sim_thresh:
                stats["n_rejected_appearance"] += 1
                continue

            # Normalized component costs
            # Appearance cost: in [0, 1] assuming cosine in [0, 1]
            c_app = max(0.0, 1.0 - cos_sim)
            # Spatial cost: normalized by max_speed * dt
            c_spatial = min(1.0, disp / (max_speed * float(dt)))
            # Temporal cost: normalized by max_gap
            c_temporal = min(1.0, float(dt) / float(max_gap))

            pair_cost = (
                w_app * c_app + w_spatial * c_spatial + w_temporal * c_temporal
            ) / w_sum

            cost_matrix[i, j] = pair_cost

    # 4. Global 1:1 assignment via Hungarian algorithm
    # Solves bipartite matching: each tail can match to at most one head,
    # and each head can match from at most one tail.
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    accepted_links: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < INF_COST:
            accepted_links.append((track_ids[r], track_ids[c], float(cost_matrix[r, c])))

    stats["n_links_accepted"] = len(accepted_links)
    stats["n_accepted"] = len(accepted_links)
    logger.info(
        "[Swin6-Relink] Directed pairs=%d | Rejections: copresent=%d, backward=%d | Forward candidates=%d | "
        "Gap rejected (>%d f)=%d, Speed rejected (>%.1f px/f)=%d, Appearance rejected/absent=%d | "
        "Hungarian links matched=%d",
        stats["n_total_directed_pairs"],
        stats["n_rejected_copresent"],
        stats["n_rejected_backward"],
        stats["n_forward_candidates"],
        max_gap,
        stats["n_rejected_gap"],
        max_speed,
        stats["n_rejected_speed"],
        stats["n_rejected_appearance"],
        stats["n_links_accepted"],
    )

    # 5. Build linked chains and assign canonical IDs
    # In-degree <= 1, out-degree <= 1 ensures disjoint path graphs
    next_node: Dict[int, int] = {}
    prev_node: Dict[int, int] = {}

    for src, dst, _ in accepted_links:
        next_node[src] = dst
        prev_node[dst] = src

    # Find heads of chains (nodes with no predecessor)
    all_nodes = set(track_ids)
    heads = [tid for tid in track_ids if tid in next_node and tid not in prev_node]

    id_mapping: Dict[int, int] = {}
    for head in heads:
        curr = head
        chain = [curr]
        chain_frames: Set[int] = set(summaries[curr].frames)

        while curr in next_node:
            nxt = next_node[curr]
            # Safety check: non-overlapping frames across entire chain
            nxt_frames = summaries[nxt].frames
            assert not (chain_frames & nxt_frames), (
                f"Invariant violation: Co-present frames {chain_frames & nxt_frames} in re-linked chain!"
            )
            chain_frames.update(nxt_frames)
            chain.append(nxt)
            curr = nxt

        # Map all members of chain to the canonical head ID (earliest tracklet)
        canonical_id = head
        for tid in chain:
            id_mapping[tid] = canonical_id

        logger.info("[Swin6-Relink] Merged chain %s -> canonical ID %d", chain, canonical_id)

    # 6. Apply mapping to DataFrame
    out_df = df.copy()
    if id_mapping:
        out_df["track_id"] = out_df["track_id"].map(lambda tid: id_mapping.get(int(tid), int(tid)))

    stats["n_tracks_after"] = int(out_df["track_id"].nunique())
    logger.info(
        "[Swin6-Relink] Complete: tracks_before=%d -> tracks_after=%d (reduction: %d)",
        stats["n_tracks_before"],
        stats["n_tracks_after"],
        stats["n_tracks_before"] - stats["n_tracks_after"],
    )

    return out_df, stats

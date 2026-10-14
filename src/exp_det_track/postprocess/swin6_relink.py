# src/exp_det_track/postprocess/swin6_relink.py
"""
Swin6 Offline Tracklet Re-Linking Module (Combinations 3 & 13).

Applies an offline global association pass to reconnect fragmented tracklets
produced by online tracking (OC-SORT).

Supports:
1. Combination 3 (C3-B): Fixed-weight multi-part Swin6 appearance fusion.
2. Combination 13 (C13): Quality-Gated Part-Aware Swin6 Re-ID with adaptive
   appearance/motion fusion and multi-signal reliability weighting.

Enforces:
1. Negative graph / Co-presence: Strict non-overlap (no two tracklets co-existing on the same frame can merge).
2. Temporal direction and gap: Tracklet B must start strictly after Tracklet A ends, within max_gap frames.
3. Spatial feasibility: Euclidean displacement between tracklet endpoints must satisfy max_speed.
4. Swin6 Multi-Part Appearance: Multi-part cosine similarity (with joint-visibility masking and unmasked fallback)
   must meet or exceed sim_thresh, and both tracklets must have at least min_app_count valid crops.
5. Adaptive Appearance Quality (C13): Dynamic downweighting and gating when features are unreliable
   (low visibility, small crops, low detector confidence, small sample volume).
6. Global 1:1 Assignment: Bipartite matching via Hungarian algorithm guarantees no many-to-one collapse,
   no branching, and strictly acyclic path chains.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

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
    SWIN6_QUALITY_GATED_ENABLED,
    SWIN6_QUALITY_MIN_THRESH,
    SWIN6_QUALITY_FLOOR,
    SWIN6_QUALITY_W_PART,
    SWIN6_QUALITY_W_SCALE,
    SWIN6_QUALITY_W_CONF,
    SWIN6_QUALITY_W_VOL,
    SWIN6_QUALITY_H_MIN_THRESH,
    SWIN6_QUALITY_H_TARGET,
    SWIN6_QUALITY_VOL_SAT,
)
from src.exp_det_track.postprocess.reid_appearance import (
    APP_VIS_THRESH,
    TrackAppearance,
    build_track_appearance,
    masked_cosine_with_unmasked_fallback,
)
from src.exp_det_track.postprocess.reid_quality import (
    CandidateDiagnostic,
    adaptive_fusion,
    categorize_quality,
    compute_appearance_quality,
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
        mean_h: float = 0.0,
        min_h: float = 0.0,
        mean_conf: float = 0.50,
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
        self.mean_h = mean_h
        self.min_h = min_h
        self.mean_conf = mean_conf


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

        # Compute crop height & confidence statistics
        orig_rows = grp_sorted[grp_sorted["box_source"] == "original"] if "box_source" in grp_sorted.columns else grp_sorted
        if len(orig_rows) > 0:
            heights = orig_rows["y2"] - orig_rows["y1"]
            mean_h = float(heights.mean())
            min_h = float(heights.min())
            mean_conf = float(orig_rows["conf"].mean()) if "conf" in orig_rows.columns else 0.50
        else:
            mean_h = float(first_box[3] - first_box[1])
            min_h = mean_h
            mean_conf = 0.50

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
            mean_h=mean_h,
            min_h=min_h,
            mean_conf=mean_conf,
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
    quality_gated: bool = SWIN6_QUALITY_GATED_ENABLED,
    quality_min_thresh: float = SWIN6_QUALITY_MIN_THRESH,
    quality_floor: float = SWIN6_QUALITY_FLOOR,
    quality_w_part: float = SWIN6_QUALITY_W_PART,
    quality_w_scale: float = SWIN6_QUALITY_W_SCALE,
    quality_w_conf: float = SWIN6_QUALITY_W_CONF,
    quality_w_vol: float = SWIN6_QUALITY_W_VOL,
    quality_h_min_thresh: float = SWIN6_QUALITY_H_MIN_THRESH,
    quality_h_target: float = SWIN6_QUALITY_H_TARGET,
    quality_vol_sat: int = SWIN6_QUALITY_VOL_SAT,
    diagnostics_out: Optional[List[CandidateDiagnostic]] = None,
    log: Optional[logging.Logger] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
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
        crop_gate: Optional Stage-2b measurement crop gate.
        quality_gated: Enable C13 quality estimation and adaptive fusion.
        quality_min_thresh: Minimum appearance quality score q required to propose a link.
        quality_floor: Quality floor for adaptive appearance weighting beta(q).
        quality_w_part, quality_w_scale, quality_w_conf, quality_w_vol: Component quality weights.
        quality_h_min_thresh, quality_h_target, quality_vol_sat: Quality normalization bounds.
        diagnostics_out: Optional list receiving CandidateDiagnostic telemetry.
        log: Optional logger.

    Returns:
        (out_df, stats_dict)
    """
    logger = log or _log
    n_tracks_before = int(df["track_id"].nunique()) if len(df) > 0 else 0

    stats: Dict[str, Any] = {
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
        "n_rejected_quality": 0,
        "n_links_accepted": 0,
        "n_accepted": 0,
        "n_accepted_high_q": 0,
        "n_accepted_med_q": 0,
        "n_accepted_low_q": 0,
        "n_app_vetoed": 0,
        "n_tracks_after": n_tracks_before,
        "quality_gated": quality_gated,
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

    # Total weight sum for baseline cost normalization
    w_sum = w_app + w_spatial + w_temporal
    if w_sum <= 0.0:
        w_sum = 1.0

    # 3. Construct candidate association cost matrix
    INF_COST = 1e6
    cost_matrix = np.full((n, n), INF_COST, dtype=np.float64)

    # Candidate diagnostic telemetry map: (tid_i, tid_j) -> CandidateDiagnostic
    candidate_diags: Dict[Tuple[int, int], CandidateDiagnostic] = {}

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
                diag = CandidateDiagnostic(
                    src_id=tid_i, dst_id=tid_j, dt=dt, disp=disp, speed=speed,
                    cos_sim=float("nan"), sim_mode="abstain", q=0.0, q_category="INVALID",
                    alpha=0.0, eff_w_spatial=0.0, eff_w_temporal=0.0,
                    c_app=1.0, c_spatial=min(1.0, disp / (max_speed * float(dt))),
                    c_temporal=min(1.0, float(dt) / float(max_gap)), cost=INF_COST,
                    eligible=False, accepted=False, rejection_reason="insufficient_appearance_crops",
                )
                candidate_diags[(tid_i, tid_j)] = diag
                continue

            cos_sim, mode = masked_cosine_with_unmasked_fallback(
                sum_i.app, sum_j.app, vis_thresh=APP_VIS_THRESH
            )

            if mode == "abstain" or np.isnan(cos_sim) or cos_sim < sim_thresh:
                stats["n_rejected_appearance"] += 1
                diag = CandidateDiagnostic(
                    src_id=tid_i, dst_id=tid_j, dt=dt, disp=disp, speed=speed,
                    cos_sim=float(cos_sim) if not np.isnan(cos_sim) else 0.0,
                    sim_mode=mode, q=0.0, q_category="INVALID",
                    alpha=0.0, eff_w_spatial=0.0, eff_w_temporal=0.0,
                    c_app=1.0, c_spatial=min(1.0, disp / (max_speed * float(dt))),
                    c_temporal=min(1.0, float(dt) / float(max_gap)), cost=INF_COST,
                    eligible=False, accepted=False, rejection_reason="low_cosine_similarity",
                )
                candidate_diags[(tid_i, tid_j)] = diag
                continue

            # Normalized component costs in [0, 1]
            c_app = max(0.0, 1.0 - cos_sim)
            c_spatial = min(1.0, disp / (max_speed * float(dt)))
            c_temporal = min(1.0, float(dt) / float(max_gap))

            # Quality-Gated Fusion (C13) vs. Fixed Weighting (C3-B)
            if quality_gated:
                meta_i = {
                    "n_app": sum_i.n_app,
                    "mean_h": sum_i.mean_h,
                    "mean_conf": sum_i.mean_conf,
                    "n_obs": sum_i.n_obs,
                }
                meta_j = {
                    "n_app": sum_j.n_app,
                    "mean_h": sum_j.mean_h,
                    "mean_conf": sum_j.mean_conf,
                    "n_obs": sum_j.n_obs,
                }
                q_val, q_comp = compute_appearance_quality(
                    sum_i.app,
                    sum_j.app,
                    meta_a=meta_i,
                    meta_b=meta_j,
                    vis_thresh=APP_VIS_THRESH,
                    min_app_count=min_app_count,
                    w_part=quality_w_part,
                    w_scale=quality_w_scale,
                    w_conf=quality_w_conf,
                    w_vol=quality_w_vol,
                    h_min_thresh=quality_h_min_thresh,
                    h_target=quality_h_target,
                    vol_sat=quality_vol_sat,
                )

                if (not q_comp.q_valid) or (q_val < quality_min_thresh):
                    stats["n_rejected_quality"] += 1
                    diag = CandidateDiagnostic(
                        src_id=tid_i, dst_id=tid_j, dt=dt, disp=disp, speed=speed,
                        cos_sim=float(cos_sim), sim_mode=mode, q=q_val, q_category=q_comp.category,
                        alpha=0.0, eff_w_spatial=0.0, eff_w_temporal=0.0,
                        c_app=c_app, c_spatial=c_spatial, c_temporal=c_temporal, cost=INF_COST,
                        eligible=False, accepted=False, rejection_reason=f"quality_gate({q_comp.reason})",
                    )
                    candidate_diags[(tid_i, tid_j)] = diag
                    continue

                pair_cost, eff_alpha, eff_ws, eff_wt = adaptive_fusion(
                    c_app=c_app,
                    c_spatial=c_spatial,
                    c_temporal=c_temporal,
                    q=q_val,
                    w_app=w_app,
                    w_spatial=w_spatial,
                    w_temporal=w_temporal,
                    quality_floor=quality_floor,
                )
                q_cat = q_comp.category
            else:
                pair_cost = (
                    w_app * c_app + w_spatial * c_spatial + w_temporal * c_temporal
                ) / w_sum
                eff_alpha = w_app / w_sum
                eff_ws = w_spatial / w_sum
                eff_wt = w_temporal / w_sum
                q_val = 1.0
                q_cat = "HIGH"

            cost_matrix[i, j] = pair_cost

            diag = CandidateDiagnostic(
                src_id=tid_i, dst_id=tid_j, dt=dt, disp=disp, speed=speed,
                cos_sim=float(cos_sim), sim_mode=mode, q=q_val, q_category=q_cat,
                alpha=eff_alpha, eff_w_spatial=eff_ws, eff_w_temporal=eff_wt,
                c_app=c_app, c_spatial=c_spatial, c_temporal=c_temporal, cost=pair_cost,
                eligible=True, accepted=False, rejection_reason="none",
            )
            candidate_diags[(tid_i, tid_j)] = diag

    # 4. Global 1:1 assignment via Hungarian algorithm
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    accepted_links: List[Tuple[int, int, float]] = []
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] < INF_COST:
            src_t = track_ids[r]
            dst_t = track_ids[c]
            cost_val = float(cost_matrix[r, c])
            accepted_links.append((src_t, dst_t, cost_val))

            if (src_t, dst_t) in candidate_diags:
                cd = candidate_diags[(src_t, dst_t)]
                cd.accepted = True
                if cd.q_category == "HIGH":
                    stats["n_accepted_high_q"] += 1
                elif cd.q_category == "MEDIUM":
                    stats["n_accepted_med_q"] += 1
                elif cd.q_category == "LOW":
                    stats["n_accepted_low_q"] += 1

    # Mark eligible but unselected candidate pairs as rejected by competition
    accepted_pairs = set((s, d) for s, d, _ in accepted_links)
    for pair_key, cd in candidate_diags.items():
        if cd.eligible and pair_key not in accepted_pairs:
            cd.rejection_reason = "hungarian_suboptimal"

    if diagnostics_out is not None:
        diagnostics_out.extend(candidate_diags.values())

    stats["n_links_accepted"] = len(accepted_links)
    stats["n_accepted"] = len(accepted_links)
    logger.info(
        "[Swin6-Relink] Directed pairs=%d | Rejections: copresent=%d, backward=%d | Forward candidates=%d | "
        "Gap rejected (>%d f)=%d, Speed rejected (>%.1f px/f)=%d, Appearance rejected/absent=%d, Quality rejected=%d | "
        "Hungarian links matched=%d (HighQ=%d, MedQ=%d, LowQ=%d)",
        stats["n_total_directed_pairs"],
        stats["n_rejected_copresent"],
        stats["n_rejected_backward"],
        stats["n_forward_candidates"],
        max_gap,
        stats["n_rejected_gap"],
        max_speed,
        stats["n_rejected_speed"],
        stats["n_rejected_appearance"],
        stats["n_rejected_quality"],
        stats["n_links_accepted"],
        stats["n_accepted_high_q"],
        stats["n_accepted_med_q"],
        stats["n_accepted_low_q"],
    )

    # 5. Build linked chains and assign canonical IDs
    next_node: Dict[int, int] = {}
    prev_node: Dict[int, int] = {}

    for src, dst, _ in accepted_links:
        next_node[src] = dst
        prev_node[dst] = src

    heads = [tid for tid in track_ids if tid in next_node and tid not in prev_node]

    id_mapping: Dict[int, int] = {}
    for head in heads:
        curr = head
        chain = [curr]
        chain_frames: Set[int] = set(summaries[curr].frames)

        while curr in next_node:
            nxt = next_node[curr]
            nxt_frames = summaries[nxt].frames
            assert not (chain_frames & nxt_frames), (
                f"Invariant violation: Co-present frames {chain_frames & nxt_frames} in re-linked chain!"
            )
            chain_frames.update(nxt_frames)
            chain.append(nxt)
            curr = nxt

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

"""
measure_phase_b.py
==================
Phase B instrumentation: PRTreID embedding separability measurements.
Analysis-only — no source edits, no config changes.

Measures:
  B1  Mid-track swap prevalence (intra-track cosine discontinuities)
  B2  Re-acquisition separability (predecessor↔successor vs random pairs)
  B3  Contested-pair appearance margins (correct vs competitor aggregate)

Inputs:
  data/experiments/run 24-06-2026/stage_2b_embeddings.parquet
  data/experiments/run 24-06-2026/stage_5_tracks_merged.parquet
  data/experiments/run 24-06-2026/stage_9_final.parquet
  data/experiments/exp_t1000_1088/track_split_analysis.csv
  data/experiments/exp_t1000_1088/phase_a_measurements/ (for M1 contested pairs)

Step 0: Join embeddings->tracks via box coordinate matching (IoU≈1) per frame.
B1: Sliding-window intra-track cosine similarity to detect mid-track swaps.
B2: Predecessor/successor aggregate cosine vs random-pair cosine -> ROC/AUC.
B3: For M1 contested pairs, cosine(det, correct) vs cosine(det, competitor).

Outputs:
  data/experiments/run 24-06-2026/phase_b_measurements/
    step0_join_report.csv
    b1_intra_track_summary.csv
    b1_discontinuities.csv
    b2_reacq_pairs.csv
    b2_roc_summary.csv
    b3_contested_margins.csv
    phase_b_findings.json

Usage:
  cd d:\\SportsAlgo\\workspace\\football_vision
  python -m src.exp_det_track.measure_phase_b
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

_RUN_DIR = _REPO_ROOT / "data" / "experiments" / "run 24-06-2026"
_EXP_DIR = _REPO_ROOT / "data" / "experiments" / "exp_t1000_1088"
_OUT_DIR = _RUN_DIR / "phase_b_measurements"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two 1-D vectors."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _cosine_sim_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pairwise cosine between rows of A and rows of B (same length)."""
    nA = np.linalg.norm(A, axis=1, keepdims=True).clip(1e-9)
    nB = np.linalg.norm(B, axis=1, keepdims=True).clip(1e-9)
    return np.sum((A / nA) * (B / nB), axis=1)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU matrix (M, N) between two sets of [x1,y1,x2,y2] boxes."""
    M, N = len(boxes_a), len(boxes_b)
    iou = np.zeros((M, N), dtype=np.float64)
    for i in range(M):
        xa1, ya1, xa2, ya2 = boxes_a[i]
        for j in range(N):
            xb1, yb1, xb2, yb2 = boxes_b[j]
            xi1 = max(xa1, xb1)
            yi1 = max(ya1, yb1)
            xi2 = min(xa2, xb2)
            yi2 = min(ya2, yb2)
            inter = max(0, xi2 - xi1) * max(0, yi2 - yi1)
            area_a = (xa2 - xa1) * (ya2 - ya1)
            area_b = (xb2 - xb1) * (yb2 - yb1)
            union = area_a + area_b - inter
            iou[i, j] = inter / union if union > 0 else 0.0
    return iou


def _iou_matrix_fast(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized IoU matrix (M, N)."""
    M, N = len(boxes_a), len(boxes_b)
    # Broadcast: (M, 1, 4) vs (1, N, 4)
    a = boxes_a[:, None, :]  # (M, 1, 4)
    b = boxes_b[None, :, :]  # (1, N, 4)
    
    xi1 = np.maximum(a[:, :, 0], b[:, :, 0])
    yi1 = np.maximum(a[:, :, 1], b[:, :, 1])
    xi2 = np.minimum(a[:, :, 2], b[:, :, 2])
    yi2 = np.minimum(a[:, :, 3], b[:, :, 3])
    
    inter = np.maximum(0, xi2 - xi1) * np.maximum(0, yi2 - yi1)
    area_a = (a[:, :, 2] - a[:, :, 0]) * (a[:, :, 3] - a[:, :, 1])
    area_b = (b[:, :, 2] - b[:, :, 0]) * (b[:, :, 3] - b[:, :, 1])
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


def _extract_embedding(row) -> Optional[np.ndarray]:
    """Extract embedding as float32 numpy array from a parquet row."""
    emb = row["embedding"]
    if emb is None:
        return None
    arr = np.array(emb, dtype=np.float32)
    if arr.shape != (256,):
        return None
    return arr


def _percentile_dict(series: pd.Series, label: str) -> dict:
    pcts = [5, 10, 25, 50, 75, 90, 95, 99]
    vals = {f"p{p}": float(series.quantile(p / 100)) for p in pcts}
    vals["mean"] = float(series.mean())
    vals["std"] = float(series.std()) if len(series) > 1 else 0.0
    vals["n"] = int(len(series))
    vals["label"] = label
    return vals


# ===========================================================================
# Step 0: Join embeddings -> tracks via box matching
# ===========================================================================

def step0_join(
    emb_df: pd.DataFrame,
    nms_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, dict]:
    """
    Join embeddings (keyed frame_id, det_idx) to tracks (keyed frame_id, track_id)
    by matching boxes per frame via IoU ≈ 1.

    Strategy:
      1. Use NMS detections (stage_2_nms with nms_kept=True) as the bridge:
         they share (frame_id, det_idx) with embeddings and have (x1,y1,x2,y2).
      2. For each frame, compute IoU between NMS det boxes and track boxes (stage_5, original only).
      3. Match greedily: best IoU pair, accept if IoU > 0.95.
      4. Attach track_id to each embedding row.

    Returns:
        joined: DataFrame with columns [frame_id, det_idx, track_id, embedding, 
                part_visibility, embed_valid, iou_match]
        report: summary dict
    """
    print("[Step 0] Joining embeddings -> tracks via box matching...")
    
    # Filter to embed_valid=True only
    emb_valid = emb_df[emb_df["embed_valid"] == True].copy()
    print(f"  Embeddings: {len(emb_df)} total, {len(emb_valid)} valid (embed_valid=True)")
    
    # NMS kept detections with boxes
    nms_kept = nms_df[nms_df["nms_kept"] == True].copy()
    print(f"  NMS kept: {len(nms_kept)}")
    
    # Tracks: only original box_source
    tracks_orig = tracks_df[tracks_df["box_source"] == "original"].copy()
    print(f"  Tracks (original): {len(tracks_orig)}")
    
    # Merge embeddings with NMS to get boxes for each embedding
    emb_with_boxes = emb_valid.merge(
        nms_kept[["frame_id", "det_idx", "x1", "y1", "x2", "y2"]],
        on=["frame_id", "det_idx"],
        how="inner",
    )
    print(f"  Embeddings with boxes (after NMS join): {len(emb_with_boxes)}")
    
    # Now match per frame
    frames = sorted(emb_with_boxes["frame_id"].unique())
    matched_rows = []
    unmatched_embed = 0
    unmatched_track = 0
    total_tracks_original = 0
    iou_values = []
    
    tracks_by_frame = {fid: grp for fid, grp in tracks_orig.groupby("frame_id")}
    emb_by_frame = {fid: grp for fid, grp in emb_with_boxes.groupby("frame_id")}
    
    for frame_id in frames:
        e_rows = emb_by_frame.get(frame_id)
        t_rows = tracks_by_frame.get(frame_id)
        
        if e_rows is None or len(e_rows) == 0:
            continue
        if t_rows is None or len(t_rows) == 0:
            unmatched_embed += len(e_rows)
            continue
        
        total_tracks_original += len(t_rows)
        
        e_boxes = e_rows[["x1", "y1", "x2", "y2"]].values.astype(np.float64)
        t_boxes = t_rows[["x1", "y1", "x2", "y2"]].values.astype(np.float64)
        
        iou_mat = _iou_matrix_fast(e_boxes, t_boxes)  # (M_emb, N_track)
        
        # Greedy matching: highest IoU first
        used_e = set()
        used_t = set()
        
        e_indices = e_rows.index.tolist()
        t_indices = t_rows.index.tolist()
        
        # Get flat sorted order
        flat_order = np.argsort(-iou_mat.ravel())
        
        for flat_idx in flat_order:
            ei = int(flat_idx // iou_mat.shape[1])
            ti = int(flat_idx % iou_mat.shape[1])
            
            if ei in used_e or ti in used_t:
                continue
            
            iou_val = iou_mat[ei, ti]
            if iou_val < 0.80:
                break  # No more good matches
            
            used_e.add(ei)
            used_t.add(ti)
            
            e_row = e_rows.iloc[ei]
            t_row = t_rows.iloc[ti]
            
            matched_rows.append({
                "frame_id": int(e_row["frame_id"]),
                "det_idx": int(e_row["det_idx"]),
                "track_id": int(t_row["track_id"]),
                "iou_match": float(iou_val),
            })
            iou_values.append(float(iou_val))
        
        unmatched_embed += len(e_rows) - len(used_e)
        unmatched_track += len(t_rows) - len(used_t)
    
    matched_df = pd.DataFrame(matched_rows)
    print(f"  Matched: {len(matched_df)} embedding-track pairs")
    print(f"  Unmatched embeddings: {unmatched_embed}")
    print(f"  Unmatched tracks: {unmatched_track}")
    
    if len(iou_values) > 0:
        iou_arr = np.array(iou_values)
        print(f"  IoU stats: mean={iou_arr.mean():.4f}, min={iou_arr.min():.4f}, "
              f"p5={np.percentile(iou_arr,5):.4f}, p50={np.percentile(iou_arr,50):.4f}")
    
    # Now attach the actual embedding vectors
    # Merge back with emb_valid
    joined = matched_df.merge(
        emb_valid[["frame_id", "det_idx", "embedding", "part_visibility", "embed_valid"]],
        on=["frame_id", "det_idx"],
        how="inner",
    )
    
    match_rate = len(matched_df) / len(emb_valid) if len(emb_valid) > 0 else 0
    
    report = {
        "total_embeddings": int(len(emb_df)),
        "valid_embeddings": int(len(emb_valid)),
        "nms_kept": int(len(nms_kept)),
        "tracks_original_rows": int(len(tracks_orig)),
        "embeddings_with_boxes": int(len(emb_with_boxes)),
        "matched_pairs": int(len(matched_df)),
        "unmatched_embeddings": int(unmatched_embed),
        "unmatched_tracks": int(unmatched_track),
        "match_rate": round(match_rate, 4),
        "iou_mean": float(np.mean(iou_values)) if iou_values else None,
        "iou_min": float(np.min(iou_values)) if iou_values else None,
        "iou_p5": float(np.percentile(iou_values, 5)) if iou_values else None,
        "unique_tracks_joined": int(matched_df["track_id"].nunique()) if len(matched_df) > 0 else 0,
    }
    
    print(f"  Match rate: {match_rate:.1%}")
    print(f"  Unique tracks with embeddings: {report['unique_tracks_joined']}")
    
    return joined, report


# ===========================================================================
# B1: Mid-track swap prevalence
# ===========================================================================

def measure_b1(
    joined: pd.DataFrame,
    thresholds: List[float] = None,
    window_k: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    For each track_id, order matched embeddings by frame.
    Compute cosine similarity:
      (a) consecutive valid frames (k=1)
      (b) sliding window of k=5 (mean sim over the window)
    
    A sharp drop below threshold = candidate mid-track swap.
    
    Returns:
        summary_df:  per-track summary (n_frames, n_discontinuities per threshold, min_sim)
        disc_df:     individual discontinuity events
        summary:     aggregate stats dict
    """
    if thresholds is None:
        thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    
    print(f"[B1] Measuring mid-track swap prevalence (window k={window_k})...")
    
    # Extract embeddings as numpy arrays
    track_groups = joined.sort_values(["track_id", "frame_id"]).groupby("track_id")
    
    track_summaries = []
    disc_events = []
    all_consec_sims = []
    all_window_sims = []
    
    for track_id, grp in track_groups:
        frames = grp["frame_id"].values
        n_frames = len(frames)
        
        if n_frames < 2:
            track_summaries.append({
                "track_id": int(track_id),
                "n_embed_frames": n_frames,
                "min_consec_sim": None,
                "mean_consec_sim": None,
                **{f"n_disc_t{int(t*100)}": 0 for t in thresholds},
            })
            continue
        
        # Extract embedding matrix
        embeddings = np.array([np.array(e, dtype=np.float32) for e in grp["embedding"].values])
        # Normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True).clip(1e-9)
        embeddings_norm = embeddings / norms
        
        # Consecutive cosine similarities
        consec_sims = np.sum(embeddings_norm[:-1] * embeddings_norm[1:], axis=1)
        all_consec_sims.extend(consec_sims.tolist())
        
        # Sliding window (k) mean similarity
        # For each position i, compute mean sim to [i-k..i-1] (or available range)
        window_sims = []
        for i in range(1, n_frames):
            start = max(0, i - window_k)
            # Mean cosine similarity of embedding[i] vs embeddings[start:i]
            ref_embs = embeddings_norm[start:i]
            sims = ref_embs @ embeddings_norm[i]
            window_sims.append(float(sims.mean()))
        all_window_sims.extend(window_sims)
        window_sims_arr = np.array(window_sims)
        
        # Count discontinuities per threshold
        disc_counts = {}
        for t in thresholds:
            disc_mask = consec_sims < t
            n_disc = int(disc_mask.sum())
            disc_counts[f"n_disc_t{int(t*100)}"] = n_disc
            
            # Record individual events
            if n_disc > 0:
                disc_indices = np.where(disc_mask)[0]
                for di in disc_indices:
                    disc_events.append({
                        "track_id": int(track_id),
                        "frame_from": int(frames[di]),
                        "frame_to": int(frames[di + 1]),
                        "frame_gap": int(frames[di + 1] - frames[di]),
                        "cosine_sim": float(consec_sims[di]),
                        "threshold": float(t),
                        "window_sim": float(window_sims[di]) if di < len(window_sims) else None,
                    })
        
        track_summaries.append({
            "track_id": int(track_id),
            "n_embed_frames": n_frames,
            "min_consec_sim": float(consec_sims.min()),
            "mean_consec_sim": float(consec_sims.mean()),
            "min_window_sim": float(window_sims_arr.min()) if len(window_sims_arr) > 0 else None,
            "mean_window_sim": float(window_sims_arr.mean()) if len(window_sims_arr) > 0 else None,
            **disc_counts,
        })
    
    summary_df = pd.DataFrame(track_summaries)
    disc_df = pd.DataFrame(disc_events)
    
    # Aggregate stats
    all_consec = np.array(all_consec_sims) if all_consec_sims else np.array([])
    all_window = np.array(all_window_sims) if all_window_sims else np.array([])
    
    n_tracks = len(summary_df)
    agg = {
        "n_tracks_total": n_tracks,
        "consec_sim_distribution": _percentile_dict(
            pd.Series(all_consec), "consecutive cosine sim"
        ) if len(all_consec) > 0 else None,
        "window_sim_distribution": _percentile_dict(
            pd.Series(all_window), f"window-{window_k} cosine sim"
        ) if len(all_window) > 0 else None,
        "tracks_with_disc_by_threshold": {},
    }
    
    for t in thresholds:
        col = f"n_disc_t{int(t*100)}"
        if col in summary_df.columns:
            n_with = int((summary_df[col] > 0).sum())
            pct = n_with / n_tracks if n_tracks > 0 else 0
            total_disc = int(summary_df[col].sum())
            agg["tracks_with_disc_by_threshold"][str(t)] = {
                "n_tracks_with_disc": n_with,
                "pct_tracks": round(pct, 4),
                "total_disc_events": total_disc,
            }
            print(f"  threshold={t:.2f}: {n_with}/{n_tracks} tracks ({pct:.1%}) "
                  f"with >=1 discontinuity, {total_disc} events total")
    
    if len(all_consec) > 0:
        print(f"  Consecutive sim: mean={all_consec.mean():.4f}, "
              f"p5={np.percentile(all_consec,5):.4f}, min={all_consec.min():.4f}")
    
    return summary_df, disc_df, agg


# ===========================================================================
# B2: Re-acquisition separability
# ===========================================================================

def measure_b2(
    joined: pd.DataFrame,
    splits_df: pd.DataFrame,
    stage5: pd.DataFrame,
    rng_seed: int = 42,
    n_random_per_event: int = 10,
) -> Tuple[pd.DataFrame, dict]:
    """
    For each OCCLUSION/SPLIT fragmentation event with a predecessor->successor pair:
      - Compute predecessor aggregate embedding (visibility-weighted mean over valid frames)
      - Compute successor aggregate embedding (same)
      - Compute cosine(pred_agg, succ_agg) -> TRUE pair similarity
      - Sample RANDOM track pairs co-existing around the same time -> RANDOM pair similarity
    
    Returns:
        pairs_df:  per-event row with true_sim and random_sims
        summary:   distributions + ROC/AUC + recommended floor
    """
    print("[B2] Measuring re-acquisition separability...")
    
    occ_split = splits_df[splits_df["cause"].isin(["OCCLUSION", "SPLIT"])].copy()
    print(f"  OCCLUSION/SPLIT events: {len(occ_split)}")
    
    # Pre-compute per-track aggregate embeddings (visibility-weighted mean)
    track_aggregates: Dict[int, np.ndarray] = {}
    track_frame_ranges: Dict[int, Tuple[int, int]] = {}  # (min_frame, max_frame)
    
    for track_id, grp in joined.groupby("track_id"):
        embeddings = np.array([np.array(e, dtype=np.float32) for e in grp["embedding"].values])
        visibilities = np.array([np.array(v, dtype=np.float32) for v in grp["part_visibility"].values])
        # Visibility is shape (n_frames, 1) for 1-part model
        vis_weights = visibilities.flatten()
        # Clamp to [0, 1]
        vis_weights = np.clip(vis_weights, 0, 1)
        # If all zero, use uniform
        if vis_weights.sum() < 1e-9:
            vis_weights = np.ones(len(vis_weights))
        
        agg = np.average(embeddings, axis=0, weights=vis_weights)
        # Normalize
        norm = np.linalg.norm(agg)
        if norm > 1e-9:
            agg = agg / norm
        track_aggregates[int(track_id)] = agg
        
        frames = grp["frame_id"].values
        track_frame_ranges[int(track_id)] = (int(frames.min()), int(frames.max()))
    
    print(f"  Track aggregates computed: {len(track_aggregates)}")
    
    # Also compute PRE-gap and POST-gap aggregates for predecessor/successor
    # Predecessor: use frames BEFORE the gap (before emerge_frame - gap_frames)
    # Successor: use frames AFTER the gap (from emerge_frame onward)
    
    rng = np.random.RandomState(rng_seed)
    pair_records = []
    true_sims = []
    random_sims = []
    
    for _, ev in occ_split.iterrows():
        track_id = int(ev["track_id"])  # successor
        pred_id_raw = ev.get("predecessor_id", np.nan)
        if pd.isna(pred_id_raw):
            continue
        pred_id = int(pred_id_raw)
        emerge_frame = int(ev["emerge_frame"])
        gap_frames = int(ev["gap_frames"]) if pd.notna(ev.get("gap_frames")) else 0
        cause = str(ev["cause"])
        
        # Predecessor: frames before the gap
        pred_gap_end = emerge_frame - gap_frames
        pred_rows = joined[(joined["track_id"] == pred_id) & (joined["frame_id"] < pred_gap_end)]
        
        # Successor: frames from emerge_frame onward
        succ_rows = joined[(joined["track_id"] == track_id) & (joined["frame_id"] >= emerge_frame)]
        
        # Fallback: if segment-specific rows are empty, use full track aggregate
        pred_fallback = False
        succ_fallback = False
        if len(pred_rows) == 0 and pred_id in track_aggregates:
            pred_fallback = True
        if len(succ_rows) == 0 and track_id in track_aggregates:
            succ_fallback = True
        
        has_pred = len(pred_rows) > 0 or pred_fallback
        has_succ = len(succ_rows) > 0 or succ_fallback
        
        if not has_pred or not has_succ:
            pair_records.append({
                "successor_id": track_id,
                "predecessor_id": pred_id,
                "emerge_frame": emerge_frame,
                "cause": cause,
                "gap_frames": gap_frames,
                "pred_n_frames": len(pred_rows),
                "succ_n_frames": len(succ_rows),
                "true_cosine": None,
                "random_cosines_mean": None,
                "random_cosines_median": None,
                "random_cosines_std": None,
                "note": f"insufficient_frames (pred_in_join={pred_id in track_aggregates}, succ_in_join={track_id in track_aggregates})",
            })
            continue
        
        # Compute pre-gap aggregate for predecessor
        if pred_fallback:
            pred_agg = track_aggregates[pred_id]
        else:
            pred_embs = np.array([np.array(e, dtype=np.float32) for e in pred_rows["embedding"].values])
            pred_vis = np.array([np.array(v, dtype=np.float32) for v in pred_rows["part_visibility"].values]).flatten()
            pred_vis = np.clip(pred_vis, 0, 1)
            if pred_vis.sum() < 1e-9:
                pred_vis = np.ones(len(pred_vis))
            pred_agg = np.average(pred_embs, axis=0, weights=pred_vis)
            pred_norm = np.linalg.norm(pred_agg)
            if pred_norm > 1e-9:
                pred_agg = pred_agg / pred_norm
        
        # Compute post-gap aggregate for successor
        if succ_fallback:
            succ_agg = track_aggregates[track_id]
        else:
            succ_embs = np.array([np.array(e, dtype=np.float32) for e in succ_rows["embedding"].values])
            succ_vis = np.array([np.array(v, dtype=np.float32) for v in succ_rows["part_visibility"].values]).flatten()
            succ_vis = np.clip(succ_vis, 0, 1)
            if succ_vis.sum() < 1e-9:
                succ_vis = np.ones(len(succ_vis))
            succ_agg = np.average(succ_embs, axis=0, weights=succ_vis)
            succ_norm = np.linalg.norm(succ_agg)
            if succ_norm > 1e-9:
                succ_agg = succ_agg / succ_norm
        
        true_sim = _cosine_sim(pred_agg, succ_agg)
        true_sims.append(true_sim)
        
        # Sample RANDOM pairs: different-identity tracks co-existing around this time
        # Co-existing = track that has embeddings in [emerge_frame - 100, emerge_frame + 100]
        time_window = 100
        candidate_tracks = []
        for tid, (fmin, fmax) in track_frame_ranges.items():
            if tid == track_id or tid == pred_id:
                continue
            # Does this track overlap with the event time window?
            if fmax >= (emerge_frame - time_window) and fmin <= (emerge_frame + time_window):
                candidate_tracks.append(tid)
        
        event_random_sims = []
        if len(candidate_tracks) >= 1:
            n_samples = min(n_random_per_event, len(candidate_tracks))
            sampled = rng.choice(candidate_tracks, size=n_samples, replace=False)
            for random_tid in sampled:
                if random_tid in track_aggregates:
                    rsim = _cosine_sim(pred_agg, track_aggregates[random_tid])
                    event_random_sims.append(rsim)
                    random_sims.append(rsim)
        
        pair_records.append({
            "successor_id": track_id,
            "predecessor_id": pred_id,
            "emerge_frame": emerge_frame,
            "cause": cause,
            "gap_frames": gap_frames,
            "pred_n_frames": len(pred_rows),
            "succ_n_frames": len(succ_rows),
            "true_cosine": round(true_sim, 6),
            "random_cosines_mean": round(np.mean(event_random_sims), 6) if event_random_sims else None,
            "random_cosines_median": round(np.median(event_random_sims), 6) if event_random_sims else None,
            "random_cosines_std": round(np.std(event_random_sims), 6) if event_random_sims else None,
            "n_random_samples": len(event_random_sims),
            "note": "ok" + ("_pred_fallback" if pred_fallback else "") + ("_succ_fallback" if succ_fallback else ""),
        })
    
    pairs_df = pd.DataFrame(pair_records)
    
    # Compute ROC/AUC
    true_arr = np.array(true_sims) if true_sims else np.array([])
    rand_arr = np.array(random_sims) if random_sims else np.array([])
    
    roc_auc = None
    best_threshold = None
    best_f1 = None
    
    if len(true_arr) > 0 and len(rand_arr) > 0:
        # Labels: 1=true pair, 0=random pair
        scores = np.concatenate([true_arr, rand_arr])
        labels = np.concatenate([np.ones(len(true_arr)), np.zeros(len(rand_arr))])
        
        # Simple AUC calculation (Mann-Whitney U)
        # AUC = P(score_positive > score_negative)
        n_pos = len(true_arr)
        n_neg = len(rand_arr)
        n_correct = 0
        n_ties = 0
        for ts in true_arr:
            n_correct += int((ts > rand_arr).sum())
            n_ties += int((ts == rand_arr).sum())
        roc_auc = (n_correct + 0.5 * n_ties) / (n_pos * n_neg) if (n_pos * n_neg) > 0 else None
        
        # Sweep threshold for best F1
        best_f1 = 0
        for t_cand in np.arange(0.0, 1.01, 0.01):
            tp = int((true_arr >= t_cand).sum())
            fp = int((rand_arr >= t_cand).sum())
            fn = int((true_arr < t_cand).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(t_cand)
    
    summary = {
        "n_events_total": len(occ_split),
        "n_events_with_embeddings": int(pairs_df["note"].str.startswith("ok").sum() if not pairs_df.empty else 0),
        "n_events_insufficient": int((~pairs_df["note"].str.startswith("ok")).sum() if not pairs_df.empty else 0),
        "true_pair_distribution": _percentile_dict(
            pd.Series(true_arr), "true pair cosine"
        ) if len(true_arr) > 0 else None,
        "random_pair_distribution": _percentile_dict(
            pd.Series(rand_arr), "random pair cosine"
        ) if len(rand_arr) > 0 else None,
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "best_f1_threshold": round(best_threshold, 2) if best_threshold is not None else None,
        "best_f1": round(best_f1, 4) if best_f1 is not None else None,
        "recommended_floor": round(best_threshold, 2) if best_threshold is not None else None,
    }
    
    if len(true_arr) > 0 and len(rand_arr) > 0:
        print(f"  TRUE pairs:   n={len(true_arr)}, mean={true_arr.mean():.4f}, "
              f"median={np.median(true_arr):.4f}, min={true_arr.min():.4f}")
        print(f"  RANDOM pairs: n={len(rand_arr)}, mean={rand_arr.mean():.4f}, "
              f"median={np.median(rand_arr):.4f}, max={rand_arr.max():.4f}")
        print(f"  ROC AUC: {roc_auc:.4f}")
        print(f"  Best F1 threshold: {best_threshold:.2f} (F1={best_f1:.4f})")
    
    return pairs_df, summary


# ===========================================================================
# B3: Contested-pair appearance margins
# ===========================================================================

def measure_b3(
    joined: pd.DataFrame,
    stage3: pd.DataFrame,
    nms_df: pd.DataFrame,
    tracks_df: pd.DataFrame,
    margin: float = 0.30,
) -> Tuple[pd.DataFrame, dict]:
    """
    For each M1 contested decision (margin <= 0.30):
      - Identify the detection, the winning track, and the competitor track
      - Compute cosine(detection_embedding, winner_aggregate) vs
               cosine(detection_embedding, competitor_aggregate)
      - Report the margin: correct_sim - competitor_sim
    
    Uses stage_3 forward tracks + stage_5 (merged) track assignments to
    determine the "correct" track.
    
    Returns:
        contested_df: per-contested-decision rows
        summary:      stats dict
    """
    print(f"[B3] Measuring contested-pair appearance margins (margin={margin})...")
    
    # Re-run contention detection from measure_phase_a logic
    from src.exp_det_track.tracker.matching import hmiou_batch, soft_biou_inflate
    
    nms_kept = nms_df[nms_df["nms_kept"] == True].copy()
    
    # Pre-compute per-track aggregate embeddings from joined data
    track_aggregates: Dict[int, np.ndarray] = {}
    for track_id, grp in joined.groupby("track_id"):
        embeddings = np.array([np.array(e, dtype=np.float32) for e in grp["embedding"].values])
        if len(embeddings) == 0:
            continue
        agg = embeddings.mean(axis=0)
        norm = np.linalg.norm(agg)
        if norm > 1e-9:
            agg = agg / norm
        track_aggregates[int(track_id)] = agg
    
    # Build lookup: (frame_id, det_idx) -> embedding
    det_embeddings: Dict[Tuple[int, int], np.ndarray] = {}
    for _, row in joined.iterrows():
        fid = int(row["frame_id"])
        did = int(row["det_idx"])
        emb = np.array(row["embedding"], dtype=np.float32)
        norm = np.linalg.norm(emb)
        if norm > 1e-9:
            emb = emb / norm
        det_embeddings[(fid, did)] = emb
    
    # Build stage_5 lookup: (frame_id) -> {track_id: box}
    s5_orig = tracks_df[tracks_df["box_source"] == "original"].copy()
    
    # For matching NMS dets to stage_5 tracks, we need IoU per frame
    # Build: frame_id -> list of (det_idx, x1,y1,x2,y2)
    nms_by_frame = {}
    for _, r in nms_kept.iterrows():
        fid = int(r["frame_id"])
        if fid not in nms_by_frame:
            nms_by_frame[fid] = []
        nms_by_frame[fid].append((int(r["det_idx"]), r["x1"], r["y1"], r["x2"], r["y2"]))
    
    # Process frame by frame through stage_3 to find contested decisions
    frames = sorted(stage3["frame_id"].unique())
    s3_by_frame = {fid: grp for fid, grp in stage3.groupby("frame_id")}
    s5_by_frame = {fid: grp for fid, grp in s5_orig.groupby("frame_id")}
    
    contested_rows = []
    
    for frame_id in frames:
        t_rows = s3_by_frame.get(frame_id)
        if t_rows is None or len(t_rows) == 0:
            continue
        
        d_frame = nms_by_frame.get(frame_id)
        if d_frame is None or len(d_frame) == 0:
            continue
        
        t_boxes = t_rows[["x1", "y1", "x2", "y2"]].values.astype(np.float64)
        t_track_ids = t_rows["track_id"].values
        
        d_det_idxs = [d[0] for d in d_frame]
        d_boxes = np.array([[d[1], d[2], d[3], d[4]] for d in d_frame], dtype=np.float64)
        
        # Compute cost matrix
        hmiou_mat = hmiou_batch(t_boxes, d_boxes)
        hmiou_mat = soft_biou_inflate(hmiou_mat, t_boxes, d_boxes)
        cost_mat = 1.0 - hmiou_mat  # (M_tracks, N_dets)
        
        M = cost_mat.shape[0]
        
        for ti in range(M):
            costs = cost_mat[ti, :]
            if len(costs) < 2:
                continue
            
            sorted_indices = np.argsort(costs)
            best_det_local = sorted_indices[0]
            second_det_local = sorted_indices[1]
            best_cost = costs[best_det_local]
            second_cost = costs[second_det_local]
            
            gap = second_cost - best_cost
            if gap > margin:
                continue
            
            # This is a contested decision
            winning_track_id = int(t_track_ids[ti])
            det_idx = d_det_idxs[best_det_local]
            
            # Find the "correct" track assignment from stage_5
            s5_frame = s5_by_frame.get(frame_id)
            correct_track_id = None
            if s5_frame is not None:
                # Match the NMS detection to stage_5 tracks by IoU
                det_box = d_boxes[[best_det_local]]
                s5_boxes = s5_frame[["x1", "y1", "x2", "y2"]].values.astype(np.float64)
                s5_tids = s5_frame["track_id"].values
                
                iou = _iou_matrix_fast(det_box, s5_boxes)[0]
                if len(iou) > 0 and iou.max() > 0.80:
                    correct_track_id = int(s5_tids[iou.argmax()])
            
            # Find competitor tracks at this frame (all other tracks)
            competitor_track_ids = [int(t_track_ids[j]) for j in range(M) 
                                   if j != ti and costs[sorted_indices[0]] < 1.0]
            # The actual competitor is the one whose cost for the SAME det is closest
            # Actually, let's find the track with the second-lowest cost for this detection
            # Column-wise: which OTHER track had the next-best cost for this same det?
            col_costs = cost_mat[:, best_det_local]
            col_sorted = np.argsort(col_costs)
            competitor_track_id = None
            for ci in col_sorted:
                if ci != ti:
                    competitor_track_id = int(t_track_ids[ci])
                    break
            
            # Now compute appearance margins
            det_emb = det_embeddings.get((frame_id, det_idx))
            if det_emb is None:
                continue
            
            correct_agg = track_aggregates.get(correct_track_id) if correct_track_id else None
            winning_agg = track_aggregates.get(winning_track_id)
            competitor_agg = track_aggregates.get(competitor_track_id) if competitor_track_id else None
            
            if winning_agg is None or competitor_agg is None:
                continue
            
            sim_winner = _cosine_sim(det_emb, winning_agg)
            sim_competitor = _cosine_sim(det_emb, competitor_agg)
            sim_correct = _cosine_sim(det_emb, correct_agg) if correct_agg is not None else None
            
            contested_rows.append({
                "frame_id": frame_id,
                "det_idx": det_idx,
                "winning_track_id": winning_track_id,
                "correct_track_id": correct_track_id,
                "competitor_track_id": competitor_track_id,
                "cost_gap": round(float(gap), 6),
                "sim_winner": round(sim_winner, 6),
                "sim_competitor": round(sim_competitor, 6),
                "sim_correct": round(sim_correct, 6) if sim_correct is not None else None,
                "appearance_margin_winner": round(sim_winner - sim_competitor, 6),
                "appearance_margin_correct": round(sim_correct - sim_competitor, 6) if sim_correct is not None else None,
                "winner_is_correct": winning_track_id == correct_track_id if correct_track_id is not None else None,
            })
    
    contested_df = pd.DataFrame(contested_rows)
    
    # Summary
    n_total = len(contested_df)
    summary = {"n_contested_decisions": n_total}
    
    if n_total > 0:
        margins_winner = contested_df["appearance_margin_winner"].dropna()
        margins_correct = contested_df["appearance_margin_correct"].dropna()
        
        summary["appearance_margin_winner_dist"] = _percentile_dict(
            margins_winner, "appearance margin (winner - competitor)"
        ) if len(margins_winner) > 0 else None
        
        summary["appearance_margin_correct_dist"] = _percentile_dict(
            margins_correct, "appearance margin (correct - competitor)"
        ) if len(margins_correct) > 0 else None
        
        if "winner_is_correct" in contested_df.columns:
            correct_count = contested_df["winner_is_correct"].sum()
            summary["winner_is_correct_rate"] = round(
                float(correct_count) / n_total, 4
            ) if n_total > 0 else None
        
        # Appearance correctly resolves = sim_correct > sim_competitor
        if len(margins_correct) > 0:
            n_correct_by_appearance = int((margins_correct > 0).sum())
            summary["appearance_resolves_correctly"] = n_correct_by_appearance
            summary["appearance_resolves_correctly_rate"] = round(
                n_correct_by_appearance / len(margins_correct), 4
            )
        
        print(f"  Contested decisions found: {n_total}")
        if len(margins_winner) > 0:
            print(f"  Winner margin:  mean={margins_winner.mean():.4f}, "
                  f"median={margins_winner.median():.4f}")
        if len(margins_correct) > 0:
            print(f"  Correct margin: mean={margins_correct.mean():.4f}, "
                  f"median={margins_correct.median():.4f}, "
                  f"resolves={summary.get('appearance_resolves_correctly_rate', 'N/A')}")
    else:
        print("  No contested decisions found with available embeddings.")
    
    return contested_df, summary


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    print("=" * 70)
    print("PHASE B — PRTreID Embedding Separability Analysis")
    print("=" * 70)
    
    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    print("\n[Loading data...]")
    
    emb_df = pd.read_parquet(_RUN_DIR / "stage_2b_embeddings.parquet")
    nms_df = pd.read_parquet(_RUN_DIR / "stage_2_nms_detections.parquet")
    stage5 = pd.read_parquet(_RUN_DIR / "stage_5_tracks_merged.parquet")
    stage9 = pd.read_parquet(_RUN_DIR / "stage_9_final.parquet")
    stage3 = pd.read_parquet(_RUN_DIR / "stage_3_tracks_forward.parquet")
    splits_df = pd.read_csv(_EXP_DIR / "track_split_analysis.csv")
    
    print(f"  Embeddings: {len(emb_df)} rows, {emb_df['embed_valid'].sum()} valid")
    print(f"  NMS dets: {len(nms_df)} rows, {(nms_df['nms_kept']==True).sum()} kept")
    print(f"  Stage 5: {len(stage5)} rows, {stage5['track_id'].nunique()} tracks")
    print(f"  Stage 9: {len(stage9)} rows, {stage9['track_id'].nunique()} tracks")
    print(f"  Splits: {len(splits_df)} events")
    
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # -----------------------------------------------------------------------
    # Step 0: Join
    # -----------------------------------------------------------------------
    print()
    joined, join_report = step0_join(emb_df, nms_df, stage5)
    
    # Save join report
    join_report_df = pd.DataFrame([join_report])
    join_report_df.to_csv(_OUT_DIR / "step0_join_report.csv", index=False)
    
    # -----------------------------------------------------------------------
    # B1: Mid-track swap prevalence
    # -----------------------------------------------------------------------
    print()
    b1_summary_df, b1_disc_df, b1_agg = measure_b1(joined)
    b1_summary_df.to_csv(_OUT_DIR / "b1_intra_track_summary.csv", index=False)
    b1_disc_df.to_csv(_OUT_DIR / "b1_discontinuities.csv", index=False)
    
    # -----------------------------------------------------------------------
    # B2: Re-acquisition separability
    # -----------------------------------------------------------------------
    print()
    b2_pairs_df, b2_summary = measure_b2(joined, splits_df, stage5)
    b2_pairs_df.to_csv(_OUT_DIR / "b2_reacq_pairs.csv", index=False)
    
    # -----------------------------------------------------------------------
    # B3: Contested-pair appearance margins
    # -----------------------------------------------------------------------
    print()
    b3_contested_df, b3_summary = measure_b3(joined, stage3, nms_df, stage5)
    b3_contested_df.to_csv(_OUT_DIR / "b3_contested_margins.csv", index=False)
    
    # -----------------------------------------------------------------------
    # Save master findings JSON
    # -----------------------------------------------------------------------
    findings = {
        "step0_join": join_report,
        "b1_mid_track_swap": b1_agg,
        "b2_reacquisition": b2_summary,
        "b3_contention": b3_summary,
    }
    
    with open(_OUT_DIR / "phase_b_findings.json", "w") as f:
        json.dump(findings, f, indent=2, default=str)
    
    print(f"\n[Phase B] All outputs saved to: {_OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

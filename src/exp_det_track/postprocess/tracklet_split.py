# src/exp_det_track/postprocess/tracklet_split.py
"""Tracklet-purity SPLIT (Phase-1 #2) — cut an impure Stage-5 tracklet at its deepest appearance seam.

Root cause (phase0 I0-2, `2026-07-11_session30_phase0_investigation.md`): 27/77 testable Stage-5 tracklets
contain >=2 identities under swin6 (20 Stage-3/4 mid-track swaps + 7 Stage-5 merges), and each impure
tracklet trips a co-present neg-graph veto ("hallucinated overlap"). This module implements the GTA-style
post-hoc splitter (FINDINGS §8): for each tracklet, find the DEEPEST temporal 2-split using the SHIPPED
appearance metric (`aggregate_track_parts` + `masked_mean_cosine`) and, if the seam cosine is below the
threshold, relabel the later segment to a fresh id so Stage-6 AFLink re-stitches PURE fragments and rebuilds
the neg-graph on pure tracklets.

numpy/pandas only (no torch/cv2 at module scope) — mirrors reid_appearance.py so it is cheap to import in
the Stage-5c orchestrator. The seam math is IDENTICAL to scripts/probe_bpbreid/phase0_i02_purity.py, which
imports the same shipped functions, so the sizing probe and the wired stage agree.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.exp_det_track.postprocess.reid_appearance import (
    TrackAppearance, aggregate_track_parts, masked_mean_cosine,
)


def _per_det_app(emb: np.ndarray, vis: np.ndarray) -> TrackAppearance:
    """Build a single-det TrackAppearance (parts[K,D] L2-normed, vis[K]) for the masked metric.

    Identical to phase0_i02_purity._per_det_app: reshape the flat embedding to (K, D), L2-normalize each
    part, clip visibility to [0,1]. K is inferred from len(vis)."""
    K = len(vis)
    parts = emb.reshape(K, -1).astype(np.float32).copy()
    n = np.linalg.norm(parts, axis=1, keepdims=True)
    parts = np.where(n > 1e-9, parts / n, parts)
    return (parts, np.clip(vis, 0, 1).astype(np.float32))


def find_deepest_seam(
    apps: List[TrackAppearance], min_side: int,
) -> Tuple[Optional[float], Optional[int]]:
    """Deepest temporal 2-split of an ordered per-det descriptor list.

    For every split point k in [min_side, n-min_side], aggregate the left/right dets with the shipped
    ``aggregate_track_parts`` and score with ``masked_mean_cosine``; return the (min cosine, k) over all
    valid, non-NaN splits. ``apps`` MUST already be sorted by frame. Returns (None, None) if no valid split
    exists (too few dets, or every split masked-NaN)."""
    n = len(apps)
    best_cos = np.inf
    best_k: Optional[int] = None
    for k in range(min_side, n - min_side + 1):
        la = aggregate_track_parts(np.asarray([a[0] for a in apps[:k]]),
                                   np.asarray([a[1] for a in apps[:k]]))
        ra = aggregate_track_parts(np.asarray([a[0] for a in apps[k:]]),
                                   np.asarray([a[1] for a in apps[k:]]))
        cos = masked_mean_cosine(la, ra)
        if not np.isnan(cos) and cos < best_cos:
            best_cos = cos
            best_k = k
    if best_k is None:
        return None, None
    return float(best_cos), int(best_k)


def _apply_crop_floor(
    dets: List[Tuple[int, int, TrackAppearance, bool, float]], min_kept: int,
) -> List[Tuple[int, int, TrackAppearance]]:
    """Drop crop-flagged dets from the seam set, keeping the least-bad flagged crops back so the tracklet is
    never starved below ``min_kept`` (the X3 volume floor, mirroring reid_appearance.build_track_appearance).
    ``dets`` items are (frame_id, src_det_idx, app, flagged, badness). Returns (frame_id, src_det_idx, app)."""
    unflagged = [d for d in dets if not d[3]]
    flagged_sorted = sorted((d for d in dets if d[3]), key=lambda d: d[4])   # least-bad first
    n_need = max(0, min_kept - len(unflagged))
    kept = unflagged + flagged_sorted[:n_need]
    # Preserve chronological order (dets came in sorted by frame).
    kept_keys = {(d[0], d[1]) for d in kept}
    return [(d[0], d[1], d[2]) for d in dets if (d[0], d[1]) in kept_keys]


def split_tracklets(
    tracks_df: pd.DataFrame,
    emb_by_key: Dict[Tuple[int, int], TrackAppearance],
    threshold: float,
    min_dets: int,
    min_side: int,
    new_id_start: int,
    crop_gate: Optional[Dict[Tuple[int, int], Tuple[bool, float]]] = None,
    min_kept: int = 0,
    log=None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Split impure tracklets at their deepest appearance seam. Returns (relabeled_df, stats).

    For each track_id with >= ``min_dets`` embed-valid detections: build per-det descriptors (optionally
    dropping crop-flagged dets under the ``min_kept`` floor), find the deepest 2-split, and if its cosine
    < ``threshold`` relabel every row at frame >= the seam frame to a NEW id (counting up from
    ``new_id_start``). Rows without an embedding move with the frame-threshold segment they fall in, so the
    schema (src_det_idx, box_source, coords) is preserved byte-for-byte except the relabeled track_id.

    A tracklet carrying an ``is_synthetic`` column that is synthetic-only is never split (defensive; at the
    Stage-5 call site there is no synthetic box yet). Tracklets whose BOTH post-split halves still fall below
    the floor are logged as candidate >2-identity for a follow-up recurse pass.
    """
    has_synth = "is_synthetic" in tracks_df.columns
    id_col = tracks_df["track_id"].to_numpy().copy()
    frame_col = tracks_df["frame_id"].to_numpy()
    tid_index = {}  # track_id -> row positions (for O(1) relabel)
    for pos, t in enumerate(tracks_df["track_id"].to_numpy()):
        tid_index.setdefault(int(t), []).append(pos)

    next_id = int(new_id_start)
    n_tested = n_split = 0
    seam_records: List[dict] = []
    candidate_multi: List[int] = []

    for tid, grp in tracks_df.groupby("track_id", sort=True):
        if has_synth and not (~grp["is_synthetic"].astype(bool)).any():
            continue  # synthetic-only tracklet — never split
        grp = grp.sort_values("frame_id")
        dets: List[Tuple[int, int, TrackAppearance, bool, float]] = []
        for r in grp.itertuples(index=False):
            key = (int(r.frame_id), int(r.src_det_idx))
            ea = emb_by_key.get(key)
            if ea is None:
                continue
            if crop_gate is not None:
                fg = crop_gate.get(key, (False, -1.0))
                dets.append((int(r.frame_id), int(r.src_det_idx), _per_det_app(ea[0], ea[1]),
                             bool(fg[0]), float(fg[1])))
            else:
                dets.append((int(r.frame_id), int(r.src_det_idx), _per_det_app(ea[0], ea[1]),
                             False, -1.0))
        if crop_gate is not None:
            kept = _apply_crop_floor(dets, min_kept)
        else:
            kept = [(d[0], d[1], d[2]) for d in dets]
        if len(kept) < min_dets:
            continue
        n_tested += 1

        apps = [d[2] for d in kept]
        seam_cos, seam_k = find_deepest_seam(apps, min_side)
        if seam_k is None or seam_cos >= threshold:
            continue

        # split frame = frame of the first det in the LATER segment; relabel all rows at frame >= it.
        split_frame = kept[seam_k][0]
        new_id = next_id
        next_id += 1
        moved = 0
        for pos in tid_index[int(tid)]:
            if frame_col[pos] >= split_frame:
                id_col[pos] = new_id
                moved += 1
        n_split += 1

        # candidate >2-identity check: does either post-split half still hold an internal sub-floor seam?
        left_cos, _ = find_deepest_seam(apps[:seam_k], min_side)
        right_cos, _ = find_deepest_seam(apps[seam_k:], min_side)
        both_below = ((left_cos is not None and left_cos < threshold) and
                      (right_cos is not None and right_cos < threshold))
        if both_below:
            candidate_multi.append(int(tid))
        seam_records.append(dict(
            orig_track_id=int(tid), new_track_id=int(new_id), seam_cos=round(float(seam_cos), 4),
            split_frame=int(split_frame), n_emb=len(kept), n_rows_moved=int(moved),
            left_subseam=(round(float(left_cos), 4) if left_cos is not None else None),
            right_subseam=(round(float(right_cos), 4) if right_cos is not None else None),
            candidate_multi_identity=bool(both_below),
        ))
        if log is not None:
            log.warning(
                "[Stage 5c][SPLIT] track %d -> new %d at frame %d (seam cos=%.4f < %.2f; moved %d rows; "
                "sub-seams L=%s R=%s%s).",
                int(tid), int(new_id), int(split_frame), float(seam_cos), threshold, moved,
                seam_records[-1]["left_subseam"], seam_records[-1]["right_subseam"],
                " CANDIDATE>2-IDENTITY" if both_below else "",
            )

    out = tracks_df.copy()
    out["track_id"] = id_col
    out = out.sort_values(["track_id", "frame_id"]).reset_index(drop=True)

    stats = {
        "n_tracks_in": int(tracks_df["track_id"].nunique()),
        "n_tested": int(n_tested),
        "n_split": int(n_split),
        "n_tracks_out": int(out["track_id"].nunique()),
        "n_candidate_multi_identity": int(len(candidate_multi)),
        "candidate_multi_identity_ids": sorted(candidate_multi),
        "seam_records": seam_records,
    }
    if log is not None:
        log.warning(
            "[Stage 5c][SPLIT] tested=%d  split=%d  tracks %d -> %d  candidate>2-identity=%d.",
            n_tested, n_split, stats["n_tracks_in"], stats["n_tracks_out"], len(candidate_multi),
        )
    return out, stats

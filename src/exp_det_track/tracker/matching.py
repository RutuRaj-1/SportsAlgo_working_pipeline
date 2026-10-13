# src/exp_det_track/tracker/matching.py
"""
HMIoU + Soft BIoU cost matrix and Hungarian assignment for BoostTrack++.

This module is stateless — every function is a pure function with no side effects.

Design:
  - HMIoU (Height-Modulated IoU) used in iou_cost() for tracker matching.
    Formula: HMIoU(t, d) = IoU(t, d) * (min(h_t, h_d) / max(h_t, h_d))
    This penalises matches where the predicted box height and detection height
    differ significantly — e.g. near-camera vs far-camera player mismatches.
    The height ratio is purely geometric (no appearance dependency).
  - Soft BIoU (Buffered IoU, from BoostTrack++): for pairs where HMIoU=0 but
    the boxes are geometrically close (within biou_frac of their height), assign
    a small positive similarity (0.05-0.10). This re-associates fast-moving
    players whose detected box has moved just outside the IoU overlap zone.
    Self-scaling: biou_frac=0.25 of each box's own height automatically handles
    zoomed footage (h~94px, buffer~23px) and full-match (h~139px, buffer~35px).
  - Plain iou_batch() retained as a primitive (used where raw IoU is needed).
  - Hungarian assignment via scipy.optimize.linear_sum_assignment
  - Cascade matching: confirmed tracks matched first, tentative tracks second
  - No ReID features (per project constraint: IoU/geometry only)

Adapted from BoostTrack++ / BoT-SORT / Deep SORT (MIT License).
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# IoU computation
# ---------------------------------------------------------------------------

def iou_batch(
    bboxes_a: np.ndarray,
    bboxes_b: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise IoU between two sets of bounding boxes.

    Args:
        bboxes_a: (M, 4) array of boxes [x1, y1, x2, y2]
        bboxes_b: (N, 4) array of boxes [x1, y1, x2, y2]

    Returns:
        (M, N) IoU matrix.  iou[i, j] = IoU(bboxes_a[i], bboxes_b[j])
    """
    # Expand for broadcasting: a -> (M,1,4), b -> (1,N,4)
    a = bboxes_a[:, np.newaxis, :]  # (M, 1, 4)
    b = bboxes_b[np.newaxis, :, :]  # (1, N, 4)

    # Intersection rectangle corners
    inter_x1 = np.maximum(a[..., 0], b[..., 0])  # (M, N)
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    # Intersection area (clamp to 0)
    inter_w = np.maximum(inter_x2 - inter_x1, 0.0)
    inter_h = np.maximum(inter_y2 - inter_y1, 0.0)
    inter_area = inter_w * inter_h  # (M, N)

    # Individual areas
    area_a = (bboxes_a[:, 2] - bboxes_a[:, 0]) * (bboxes_a[:, 3] - bboxes_a[:, 1])  # (M,)
    area_b = (bboxes_b[:, 2] - bboxes_b[:, 0]) * (bboxes_b[:, 3] - bboxes_b[:, 1])  # (N,)

    # Union area (broadcast)
    union_area = area_a[:, np.newaxis] + area_b[np.newaxis, :] - inter_area  # (M, N)

    # Guard against zero-area boxes
    iou = np.where(union_area > 0, inter_area / union_area, 0.0)
    return iou  # (M, N)


def hmiou_batch(
    bboxes_a: np.ndarray,
    bboxes_b: np.ndarray,
) -> np.ndarray:
    """
    Compute pairwise Height-Modulated IoU (HMIoU) between two sets of boxes.

    HMIoU(a, b) = IoU(a, b) * (min(h_a, h_b) / max(h_a, h_b))

    The height ratio term down-weights matches between boxes of very different
    heights (e.g. a near-camera player matched to a far-camera player).  In
    a football wide-angle shot, box height is a reliable proxy for depth —
    a correct match should have similar heights.

    When IoU is 0 the result is 0 regardless of heights.
    When heights are equal the result equals plain IoU.

    Args:
        bboxes_a: (M, 4) array [x1, y1, x2, y2]
        bboxes_b: (N, 4) array [x1, y1, x2, y2]

    Returns:
        (M, N) HMIoU matrix in [0, 1].
    """
    # Compute plain IoU first (vectorised)
    iou = iou_batch(bboxes_a, bboxes_b)  # (M, N)

    # Extract box heights: shape (M,) and (N,)
    h_a = bboxes_a[:, 3] - bboxes_a[:, 1]  # (M,)
    h_b = bboxes_b[:, 3] - bboxes_b[:, 1]  # (N,)

    # Broadcast to (M, N)
    h_min = np.minimum(h_a[:, np.newaxis], h_b[np.newaxis, :])  # (M, N)
    h_max = np.maximum(h_a[:, np.newaxis], h_b[np.newaxis, :])  # (M, N)

    # Height ratio in (0, 1]: 1.0 when heights are equal, → 0 as they diverge
    # Guard against zero-height boxes (degenerate detections)
    h_ratio = np.where(h_max > 0.0, h_min / h_max, 0.0)  # (M, N)

    return iou * h_ratio  # (M, N) HMIoU


# ---------------------------------------------------------------------------
# Soft BIoU inflation (BoostTrack++)
# ---------------------------------------------------------------------------

# biou_frac: fraction of each box's own height used as the proximity buffer.
# Self-scaling: at h=94px (zoomed) buffer=23px; at h=139px (full) buffer=35px.
# Calibrated from 884K real detections: exp_02 median h=139px, exp_test median h=94px.
_BIOU_FRAC: float = 0.25

# Similarity assigned to near-miss pairs (IoU=0 but within buffer).
# Must be < iou_thresh (0.30) so it doesn't force a match — only breaks ties
# and keeps the cost matrix from treating close-but-not-overlapping as equally
# bad as far-away pairs.
_BIOU_SIM: float = 0.08


def soft_biou_inflate(
    hmiou_mat: np.ndarray,
    t_boxes: np.ndarray,
    d_boxes: np.ndarray,
    biou_frac: float = _BIOU_FRAC,
    biou_sim: float = _BIOU_SIM,
) -> np.ndarray:
    """
    Inflate zero-HMIoU entries where boxes are geometrically close.

    For pairs where HMIoU=0 (no overlap), check whether the boxes are within
    `biou_frac * box_height` pixels of each other. If so, assign a small
    positive similarity `biou_sim`. This re-associates fast-moving players
    whose detection box has just exited the predicted Kalman box.

    Purely geometric — no appearance features. Works identically for jersey
    or casual-clothing footage.

    Args:
        hmiou_mat:  (M, N) HMIoU matrix from hmiou_batch(); modified in-place.
        t_boxes:    (M, 4) predicted track boxes [x1, y1, x2, y2].
        d_boxes:    (N, 4) detection boxes [x1, y1, x2, y2].
        biou_frac:  Buffer = biou_frac * box_height. Default 0.25.
        biou_sim:   Similarity assigned to near-miss pairs. Default 0.08.

    Returns:
        (M, N) inflated HMIoU matrix (same array, some zeros replaced by biou_sim).
    """
    # Only process pairs that currently have zero similarity — skip if no zeros
    zero_mask = (hmiou_mat == 0.0)  # (M, N) boolean
    if not zero_mask.any():
        return hmiou_mat

    # Buffer per track box: biou_frac * track_height — shape (M,)
    h_t = t_boxes[:, 3] - t_boxes[:, 1]           # (M,) track heights
    buf_t = np.maximum(biou_frac * h_t, 1.0)       # (M,) min 1px buffer

    # Buffer per detection box: biou_frac * det_height — shape (N,)
    h_d = d_boxes[:, 3] - d_boxes[:, 1]            # (N,) detection heights
    buf_d = np.maximum(biou_frac * h_d, 1.0)       # (N,) min 1px buffer

    # Combined buffer: mean of track and detection buffers — shape (M, N)
    buf = (buf_t[:, np.newaxis] + buf_d[np.newaxis, :]) / 2.0  # (M, N)

    # Expand track and detection boxes for vectorised proximity check
    t = t_boxes[:, np.newaxis, :]   # (M, 1, 4)
    d = d_boxes[np.newaxis, :, :]   # (1, N, 4)

    # Horizontal gap: max(0, max(x1_t, x1_d) - min(x2_t, x2_d))
    gap_x = np.maximum(0.0, np.maximum(t[..., 0], d[..., 0]) - np.minimum(t[..., 2], d[..., 2]))  # (M, N)
    # Vertical gap: max(0, max(y1_t, y1_d) - min(y2_t, y2_d))
    gap_y = np.maximum(0.0, np.maximum(t[..., 1], d[..., 1]) - np.minimum(t[..., 3], d[..., 3]))  # (M, N)

    # A pair is "near" if both horizontal and vertical gaps are within the buffer
    near_mask = (gap_x <= buf) & (gap_y <= buf)   # (M, N)

    # Only inflate entries that are BOTH zero-IoU AND near — not overlapping ones
    inflate_mask = zero_mask & near_mask
    hmiou_mat[inflate_mask] = biou_sim

    return hmiou_mat


def iou_cost(
    tracks: list,
    detections: list,
    track_indices: list[int],
    det_indices: list[int],
) -> np.ndarray:
    """
    Build HMIoU + Soft BIoU cost matrix (1 - similarity) for a subset of
    tracks and detections.

    Step 1: Compute Height-Modulated IoU (HMIoU) matrix.
    Step 2: Inflate zero-similarity entries where boxes are geometrically
            close (Soft BIoU, BoostTrack++). Self-scaling buffer based on
            each box's own height — no pixel constant needed.

    Args:
        tracks:        All active Track objects (with .get_tlbr() method).
        detections:    All Detection namedtuples (with .tlbr attribute).
        track_indices: Indices into `tracks` to include.
        det_indices:   Indices into `detections` to include.

    Returns:
        (len(track_indices), len(det_indices)) cost matrix where
        cost[i,j] = 1 - inflated_HMIoU(tracks[i], dets[j]).
    """
    if len(track_indices) == 0 or len(det_indices) == 0:
        return np.zeros((len(track_indices), len(det_indices)), dtype=np.float32)

    # Build arrays of predicted boxes and detection boxes
    t_boxes = np.array([tracks[i].get_tlbr() for i in track_indices], dtype=np.float64)
    d_boxes = np.array([detections[j].tlbr for j in det_indices], dtype=np.float64)

    # Step 1: HMIoU (plain IoU modulated by per-pair height ratio)
    hmiou_mat = hmiou_batch(t_boxes, d_boxes)  # (M, N)

    # Step 2: Soft BIoU — inflate near-zero entries for close-but-not-overlapping pairs
    # This is cheap: only arithmetic on the (M, N) matrix, no new allocations.
    hmiou_mat = soft_biou_inflate(hmiou_mat, t_boxes, d_boxes)

    cost_mat = 1.0 - hmiou_mat                 # (M, N) — minimise cost
    return cost_mat.astype(np.float32)


# ---------------------------------------------------------------------------
# Hungarian assignment
# ---------------------------------------------------------------------------

def hungarian_match(
    cost_matrix: np.ndarray,
    thresh: float,
    gate_matrix: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Apply Hungarian algorithm to a cost matrix and threshold the results.

    Assignments with cost > thresh are rejected (treated as unmatched).

    Args:
        cost_matrix: (M, N) float32 cost matrix minimised by the assignment.
        thresh:      Maximum cost to accept a match (e.g. 1 - iou_thresh).
        gate_matrix: Optional (M, N) matrix to THRESHOLD on instead of ``cost_matrix``. §9.3 assigns on
                     ``G + λ·A`` (appearance-aware) but gates ACCEPTANCE on geometry ``G`` alone, so an
                     appearance nudge can never push a good geometric match past ``thresh``. When None the
                     behaviour is unchanged (gate == assignment cost).

    Returns:
        matches:        List of (track_idx, det_idx) pairs that were matched.
        unmatched_tracks: Indices of tracks not matched.
        unmatched_dets:   Indices of detections not matched.
    """
    if cost_matrix.size == 0:
        # No rows or cols — everything is unmatched
        m, n = cost_matrix.shape
        return [], list(range(m)), list(range(n))

    gate = gate_matrix if gate_matrix is not None else cost_matrix

    # scipy Hungarian: returns (row_ind, col_ind) of optimal assignment
    row_inds, col_inds = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_tracks = list(range(cost_matrix.shape[0]))
    unmatched_dets = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_inds, col_inds):
        if gate[r, c] > thresh:
            # Geometry too poor — don't match this pair (acceptance is geometry-only under §9.3).
            continue
        matches.append((r, c))
        unmatched_tracks.remove(r)
        unmatched_dets.remove(c)

    return matches, unmatched_tracks, unmatched_dets


# ---------------------------------------------------------------------------
# Cascade matching (confirmed tracks first, then tentative)
# ---------------------------------------------------------------------------

def cascade_match(
    tracks: list,
    detections: list,
    iou_thresh: float,
    confirmed_indices: list[int],
    tentative_indices: list[int],
    app_cost_fn: Optional[Callable[[List[int], List[int]], np.ndarray]] = None,
    app_lambda: float = 0.0,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """
    Two-stage cascade matching.

    Stage 1: Match confirmed tracks (high-confidence, well-established tracks)
             against all unmatched detections. These get priority.
    Stage 2: Match remaining tentative tracks (not yet confirmed, < min_hits)
             against detections that were not matched in stage 1.

    Args:
        tracks:             All Track objects.
        detections:         All Detection namedtuples.
        iou_thresh:         IoU threshold (cost threshold = 1 - iou_thresh).
        confirmed_indices:  Indices of confirmed tracks (hit_streak >= min_hits).
        tentative_indices:  Indices of tentative tracks.
        app_cost_fn:        §9.3 optional. ``app_cost_fn(track_indices, det_indices) -> A[M,N]`` appearance
                            cost (0 where appearance abstains). When given with ``app_lambda`` > 0 the
                            Hungarian ASSIGNS on ``G + λ·A`` but ACCEPTANCE is thresholded on geometry ``G``
                            alone — appearance breaks near-tied crossings without ever rejecting a good
                            geometric match. None / λ=0 ⇒ geometry-only (byte-identical).
        app_lambda:         Appearance weight λ.

    Returns:
        (matches, unmatched_tracks, unmatched_dets) across both stages.
    """
    all_det_indices = list(range(len(detections)))
    thresh = 1.0 - iou_thresh  # convert IoU threshold to cost threshold
    _app_on = app_cost_fn is not None and app_lambda > 0.0

    def _assign(track_idx: List[int], det_idx: List[int]):
        """Hungarian on G (or G+λA), thresholded on G. Returns hungarian_match's triple."""
        g = iou_cost(tracks, detections, track_idx, det_idx)
        if _app_on and len(track_idx) and len(det_idx):
            a = app_cost_fn(track_idx, det_idx)
            return hungarian_match(g + app_lambda * a, thresh, gate_matrix=g)
        return hungarian_match(g, thresh)

    # --- Stage 1: confirmed tracks ---
    if confirmed_indices and all_det_indices:
        matches_conf, unmatched_conf_tracks, unmatched_dets_after_conf = _assign(
            confirmed_indices, all_det_indices
        )
        # Remap local indices back to global indices
        matches_stage1 = [
            (confirmed_indices[r], all_det_indices[c])
            for r, c in matches_conf
        ]
        remaining_dets = [all_det_indices[i] for i in unmatched_dets_after_conf]
        unmatched_conf = [confirmed_indices[i] for i in unmatched_conf_tracks]
    else:
        matches_stage1 = []
        remaining_dets = list(all_det_indices)
        unmatched_conf = list(confirmed_indices)

    # --- Stage 2: tentative tracks against remaining detections ---
    if tentative_indices and remaining_dets:
        matches_tent, unmatched_tent_tracks, unmatched_dets_after_tent = _assign(
            tentative_indices, remaining_dets
        )
        matches_stage2 = [
            (tentative_indices[r], remaining_dets[c])
            for r, c in matches_tent
        ]
        final_unmatched_dets = [remaining_dets[i] for i in unmatched_dets_after_tent]
        unmatched_tent = [tentative_indices[i] for i in unmatched_tent_tracks]
    else:
        matches_stage2 = []
        final_unmatched_dets = list(remaining_dets)
        unmatched_tent = list(tentative_indices)

    # Combine results
    all_matches = matches_stage1 + matches_stage2
    all_unmatched_tracks = unmatched_conf + unmatched_tent
    return all_matches, all_unmatched_tracks, final_unmatched_dets


# ---------------------------------------------------------------------------
# Combination 1: ByteTrack-inspired confidence-tiered association
# ---------------------------------------------------------------------------

def bytetrack_two_stage_match(
    tracks: list,
    detections: list,
    confirmed_indices: list[int],
    tentative_indices: list[int],
    lost_bank_indices: list[int],
    iou_thresh: float,
    lost_iou_thresh: float,
    high_det_indices: Optional[List[int]] = None,
    low_det_indices: Optional[List[int]] = None,
    high_conf_thresh: float = 0.6,
    low_conf_thresh: float = 0.35,
    app_cost_fn: Optional[Callable[[List[int], List[int]], np.ndarray]] = None,
    app_lambda: float = 0.0,
) -> Tuple[List[Tuple[int, int]], List[int], List[int], List[int]]:
    """Two-stage confidence-tiered association inspired by ByteTrack.

    Differences from standard ByteTrack:
      1. Motion Model & Warp: ByteTrack uses a standard linear Kalman filter
         without GMC or velocity dampening. Our pipeline applies ORB Global Motion
         Compensation (GMC) and ROCM exponential velocity decay (0.85^t) during coasting.
      2. Geometry Cost: ByteTrack uses standard IoU or GIoU. Our pipeline uses
         Height-Modulated IoU (HMIoU) with Soft-BIoU proximity inflation (BoostTrack++).
      3. Lost-Track Memory & Eligibility: In standard ByteTrack, Pass 2 matches low-confidence
         detections ONLY against tracks that were tracked in the previous frame (state 'Tracked'),
         explicitly excluding 'Lost' tracks. In our football-specific variant, we maintain an
         extended lost bank (tracks coasting between max_age and max_age + bt2_lost_max_age) and
         permit eligible confirmed lost tracks to be recovered by low-confidence detections,
         protected by a stricter acceptance gate (lost_iou_thresh=0.5 vs standard iou_thresh=0.3).
      4. Three-tier Priority Hierarchy: Integrates BoostTrack++ track maturity tiers
         (confirmed, lost-bank, tentative) with ByteTrack detection confidence tiers.
         Tentative tracks are NEVER eligible for low-confidence recovery.
      5. Appearance Integration: Compatible with BoostTrack++ appearance cost (G + λ·A)
         and post-association appearance veto.

    Pass 1: High-confidence detections (conf >= high_conf_thresh)
      - Matches confirmed tracks first (gate: 1 - iou_thresh).
      - Matches lost-bank tracks second (gate: 1 - lost_iou_thresh).
      - Matches tentative tracks third (gate: 1 - iou_thresh).
      - Unmatched high-confidence detections can spawn new tracks (track birth).

    Pass 2: Low-confidence recovery (low_conf_thresh <= conf < high_conf_thresh)
      - Remaining unmatched confirmed and lost-bank tracks are matched against
        remaining low-confidence detections.
      - Enforces strict gate: 1 - lost_iou_thresh.
      - Tentative tracks are NOT eligible.
      - Unmatched low-confidence detections NEVER spawn new tracks.

    Args:
        tracks:             All Track objects.
        detections:         All Detection objects (with .conf attribute or indexed via high/low det lists).
        confirmed_indices:  Indices into `tracks` of active confirmed tracks (time_since_update <= max_age).
        tentative_indices:  Indices into `tracks` of tentative tracks (hits < min_hits, time_since_update <= max_age).
        lost_bank_indices:  Indices into `tracks` of extended lost-bank tracks (max_age < time_since_update <= max_age + bt2_lost_max_age).
        iou_thresh:         Standard IoU threshold for Pass 1 (e.g. 0.3).
        lost_iou_thresh:    Stricter IoU threshold for low-confidence recovery / lost-bank matching (e.g. 0.5).
        high_det_indices:   Optional explicit list of high-confidence detection indices.
        low_det_indices:    Optional explicit list of low-confidence detection indices.
        high_conf_thresh:   Threshold to partition detections if high_det_indices is None (default 0.6).
        low_conf_thresh:    Floor to partition low-confidence detections if low_det_indices is None (default 0.35).
        app_cost_fn:        Optional appearance cost callback fn(track_indices, det_indices) -> A[M,N].
        app_lambda:         Appearance cost weight.

    Returns:
        (matches, unmatched_tracks, unmatched_high_dets, unmatched_low_dets)
        where:
          matches:             List of (track_idx, det_idx) across both passes.
          unmatched_tracks:    Indices of tracks not matched in either pass.
          unmatched_high_dets: Indices of high-confidence detections unmatched (eligible for birth).
          unmatched_low_dets:  Indices of low-confidence detections unmatched (discarded, no birth).
    """
    # 0. Partition detections if explicit index lists were not supplied
    if high_det_indices is None:
        high_det_indices = [
            j for j, d in enumerate(detections) if getattr(d, "conf", 0.0) >= high_conf_thresh
        ]
    if low_det_indices is None:
        low_det_indices = [
            j for j, d in enumerate(detections)
            if low_conf_thresh <= getattr(d, "conf", 0.0) < high_conf_thresh
        ]

    # Guard: high and low detection pools must be disjoint
    overlap_dets = set(high_det_indices) & set(low_det_indices)
    if overlap_dets:
        raise ValueError(
            f"high_det_indices and low_det_indices must be disjoint; found overlapping indices: {overlap_dets}"
        )

    thresh_high = 1.0 - iou_thresh
    thresh_lost = 1.0 - lost_iou_thresh
    _app_on = app_cost_fn is not None and app_lambda > 0.0

    def _assign(track_idx: List[int], det_idx: List[int], thresh: float):
        if not track_idx or not det_idx:
            return [], list(track_idx), list(det_idx)
        g = iou_cost(tracks, detections, track_idx, det_idx)
        if _app_on:
            a = app_cost_fn(track_idx, det_idx)
            return hungarian_match(g + app_lambda * a, thresh, gate_matrix=g)
        return hungarian_match(g, thresh)

    # =========================================================================
    # PASS 1: High-confidence detection matching
    # =========================================================================
    # 1a. Confirmed tracks vs high-confidence detections
    if confirmed_indices and high_det_indices:
        m_conf, unm_conf_t, rem_high_1 = _assign(confirmed_indices, high_det_indices, thresh_high)
        matches_pass1_conf = [(confirmed_indices[r], high_det_indices[c]) for r, c in m_conf]
        rem_high = [high_det_indices[c] for c in rem_high_1]
        unm_conf = [confirmed_indices[r] for r in unm_conf_t]
    else:
        matches_pass1_conf = []
        rem_high = list(high_det_indices)
        unm_conf = list(confirmed_indices)

    # 1b. Lost-bank tracks vs remaining high-confidence detections
    if lost_bank_indices and rem_high:
        m_lost_high, unm_lost_t, rem_high_2 = _assign(lost_bank_indices, rem_high, thresh_lost)
        matches_pass1_lost = [(lost_bank_indices[r], rem_high[c]) for r, c in m_lost_high]
        rem_high = [rem_high[c] for c in rem_high_2]
        unm_lost = [lost_bank_indices[r] for r in unm_lost_t]
    else:
        matches_pass1_lost = []
        unm_lost = list(lost_bank_indices)

    # 1c. Tentative tracks vs remaining high-confidence detections
    if tentative_indices and rem_high:
        m_tent, unm_tent_t, rem_high_3 = _assign(tentative_indices, rem_high, thresh_high)
        matches_pass1_tent = [(tentative_indices[r], rem_high[c]) for r, c in m_tent]
        unmatched_high_dets = [rem_high[c] for c in rem_high_3]
        unm_tent = [tentative_indices[r] for r in unm_tent_t]
    else:
        matches_pass1_tent = []
        unmatched_high_dets = list(rem_high)
        unm_tent = list(tentative_indices)

    matches_pass1 = matches_pass1_conf + matches_pass1_lost + matches_pass1_tent

    # =========================================================================
    # PASS 2: Low-confidence detection recovery
    # =========================================================================
    # Candidate tracks for Pass 2: unmatched confirmed + unmatched lost-bank tracks.
    # Tentative tracks are explicitly excluded from low-conf recovery to prevent false births.
    eligible_pass2_tracks = unm_conf + unm_lost

    if eligible_pass2_tracks and low_det_indices:
        m_low, unm_p2_t, rem_low = _assign(eligible_pass2_tracks, low_det_indices, thresh_lost)
        matches_pass2 = [(eligible_pass2_tracks[r], low_det_indices[c]) for r, c in m_low]
        unmatched_confirmed_post_p2 = [eligible_pass2_tracks[r] for r in unm_p2_t]
        unmatched_low_dets = [low_det_indices[c] for c in rem_low]
    else:
        matches_pass2 = []
        unmatched_confirmed_post_p2 = list(eligible_pass2_tracks)
        unmatched_low_dets = list(low_det_indices)

    all_matches = matches_pass1 + matches_pass2
    all_unmatched_tracks = unmatched_confirmed_post_p2 + unm_tent

    return all_matches, all_unmatched_tracks, unmatched_high_dets, unmatched_low_dets

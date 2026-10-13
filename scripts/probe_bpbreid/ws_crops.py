#!/usr/bin/env python
"""Shared TRACKLET-LEVEL quality crop engine for the WS-research visuals.

Owner feedback (2026-07-12): single-frame raw-box crops are unjudgeable — arm/sliver boxes, multi-person
boxes, truncated half-crops, empty boxes. This module fixes both axes and is the ONE place crop selection
lives so every WS visual (transitions, merges, multicut labeller) uses good crops:

  * TRACKLET-LEVEL — up to K crops per tracklet, one per temporal bucket, so identity is judged over the
    tracklet's whole lifespan (a clean early crop is always among them) rather than from one bad frame.
  * QUALITY-SELECTED — each candidate is scored from the phase-0 i03 flags (crop_multi_person,
    crop_trunc_frac, crop_min_size, crop_blur_var, crop_badness) plus a min-height gate that drops
    arm/sliver boxes; the best crop per bucket wins. Crops are cut with a small context margin.

Join key: i03 (frame_id, det_idx) == stage (frame_id, src_det_idx) (both = the original detection index).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# defaults (callers may override)
K_DEFAULT = 6
MIN_H = 90        # px — drop boxes shorter than this (arm/sliver detections)
PAD = 0.10        # context margin around each box (fraction of box dims)
CROP_H = 180      # rendered crop height


def load_quality(i03_path: Path) -> Dict[Tuple[int, int], dict]:
    """Build {(frame_id, det_idx): i03 flag dict} from the phase-0 crop-flags parquet."""
    i03 = pd.read_parquet(i03_path)
    return {(int(r.frame_id), int(r.det_idx)): dict(
                crop_multi_person=bool(r.crop_multi_person), crop_trunc_frac=float(r.crop_trunc_frac),
                crop_min_size=bool(r.crop_min_size), crop_blur_var=float(r.crop_blur_var),
                crop_badness=float(r.crop_badness))
            for r in i03.itertuples(index=False)}


def crop_score(q: Optional[dict]) -> float:
    """Higher = better. q = i03 flag dict for a detection, or None (neutral)."""
    if q is None:
        return 0.0
    blur_norm = min(float(q["crop_blur_var"]) / 8000.0, 1.0)
    return (blur_norm
            - float(q["crop_badness"])
            - 3.0 * bool(q["crop_multi_person"])
            - 2.0 * bool(q["crop_min_size"])
            - 2.0 * float(q["crop_trunc_frac"]))


def track_rows(orig_df: pd.DataFrame) -> Dict[int, List[Tuple[int, int, np.ndarray]]]:
    """{track_id: [(frame_id, src_det_idx, box[4]), ... sorted by frame]} from an original-box frame."""
    out: Dict[int, List[Tuple[int, int, np.ndarray]]] = {}
    for tid, g in orig_df.groupby("track_id"):
        g = g.sort_values("frame_id")
        out[int(tid)] = [(int(r.frame_id), int(r.src_det_idx),
                          np.array([r.x1, r.y1, r.x2, r.y2], float)) for r in g.itertuples(index=False)]
    return out


def select_track_crops(rows, qual, k: int = K_DEFAULT, min_h: int = MIN_H):
    """rows: [(frame_id, src_det_idx, box)] sorted by frame. Returns up to k (score, frame, box, q) picks:
    the best-quality crop in each of k temporal buckets, after dropping tiny (arm) boxes."""
    cand = []
    for f, d, box in rows:
        if (box[3] - box[1]) < min_h:
            continue
        q = qual.get((int(f), int(d)))
        cand.append((float(crop_score(q)), int(f), box, q))
    if not cand:  # everything tiny — relax the height gate rather than show nothing
        cand = [(float(crop_score(qual.get((int(f), int(d))))), int(f), box, qual.get((int(f), int(d))))
                for f, d, box in rows]
    if not cand:
        return []
    cand.sort(key=lambda c: c[1])
    n = len(cand)
    if n <= k:
        return cand
    picks = []
    for i in range(k):
        lo, hi = (i * n) // k, ((i + 1) * n) // k
        bucket = cand[lo:hi] or cand[lo:lo + 1]
        picks.append(max(bucket, key=lambda c: c[0]))
    return picks


def extract_crops(picks_by_track, video_path: Path, pad: float = PAD, crop_h: int = CROP_H
                  ) -> Dict[Tuple[int, int], np.ndarray]:
    """One video pass. picks_by_track: {track_id: [(score, frame, box, q), ...]}. Returns
    {(track_id, frame_id): BGR crop (crop_h tall, context-padded)}."""
    need: Dict[int, list] = {}
    for t, ps in picks_by_track.items():
        for _s, f, box, _q in ps:
            need.setdefault(int(f), []).append((int(t), box))
    out: Dict[Tuple[int, int], np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        H, W = fr.shape[:2]
        for t, box in need[fi]:
            bw, bh = box[2] - box[0], box[3] - box[1]
            x1 = max(0, int(box[0] - pad * bw)); y1 = max(0, int(box[1] - pad * bh))
            x2 = min(W, int(box[2] + pad * bw)); y2 = min(H, int(box[3] + pad * bh))
            c = fr[y1:y2, x1:x2]
            if c.size == 0:
                continue
            out[(t, fi)] = cv2.resize(c, (max(1, int(c.shape[1] * crop_h / c.shape[0])), crop_h))
    cap.release()
    return out

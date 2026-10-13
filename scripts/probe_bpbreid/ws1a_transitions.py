#!/usr/bin/env python
"""WS-research Component 1a — track death->birth TRANSITION montages (owner-facing categorization).

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_wsresearch.md  §Component 1 (1a).
MEASURE-ONLY. Reads EXISTING run outputs only (run_swin6_appearance_ON stage_9 + source video). No
pipeline/source change, no default flip, no fix proposed.

What it does
------------
Detects every track death->birth event on the FINAL tracks (stage_9_final, the fragmentation the owner
sees): for track A's last observed original-box frame, any track B whose first observed original-box
frame falls within a temporal AND spatial window after it. For each event it renders one labeled montage
(A's last N crops | gap | B's first N crops) with bbox / track_id / frame_id / gap overlaid, A and B
color-coded, and writes an index manifest transitions.csv with an EMPTY `category` column for the owner
to fill (REENTRY / OCCLUSION / CROP-WINDOW-SWEEP / NEW_PLAYER / SPLIT / NOISE / OTHER).

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws1a_transitions.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from scripts.probe_bpbreid.ws_crops import load_quality, track_rows, select_track_crops, extract_crops

PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S9 = PIPE / "stage_9_final.parquet"
I03 = _REPO / "data/experiments/phase0_2026-07-11/i03_crop_flags.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT_DIR = _REPO / "data/experiments/wsresearch_2026-07-12/component1_transitions"

# Event window: capture meaningful re-entry / re-birth pairs. Deliberately GENEROUS (wider than the
# AFLINK gap/dist gates) so the owner SEES the events the connector never even considered (I0-1: mass
# at 240f+). These are diagnostic windows, not connector parameters.
MAX_GAP = 300         # frames between A's death and B's birth
MAX_DIST = 350.0      # px between A's last centroid and B's first centroid
K_CROPS = 5           # quality crops shown per tracklet (spread across its lifespan; owner feedback 2026-07-12)
CROP_H = 180          # montage crop height (px)

# Color-coding (BGR): A = cyan, B = orange.
COL_A = (230, 200, 40)
COL_B = (40, 150, 240)


def _orig(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["box_source"] == "original"].copy()


def _centroid(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(S9)
    orig = _orig(df)
    print("=" * 96)
    print("WS COMPONENT 1a — track death->birth transition montages")
    print("substrate=run_swin6_appearance_ON stage_9_final | MAX_GAP=%d MAX_DIST=%.0f K_CROPS=%d"
          % (MAX_GAP, MAX_DIST, K_CROPS))
    print("=" * 96)

    # Per-track boundary summary from ORIGINAL boxes (real crops only).
    summ = {}
    for tid, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        rows = g[["frame_id", "x1", "y1", "x2", "y2"]].values
        summ[int(tid)] = dict(
            f0=int(rows[0, 0]), f1=int(rows[-1, 0]),
            b0=rows[0, 1:5].astype(float), b1=rows[-1, 1:5].astype(float),
            rows=rows,
        )

    # Enumerate death->birth events. Framing: ONE event per mid-clip track BIRTH, paired with its
    # BEST-matching preceding DEATH (smallest centroid distance, tie-break smallest gap). This answers
    # the owner's categorization question directly ("where did this new track come from?") without the
    # combinatorial fan-out of every coincidental birth. n_alt records how many other deaths also fell in
    # the window (ambiguity flag). A birth present from the very first frame (f0<=FIRST_FRAME) is an
    # initial track, not a transition. Births with NO candidate death in window go to orphan_births.csv.
    FIRST_FRAME = int(orig["frame_id"].min())
    events = []
    orphan_births = []
    for b, sb in summ.items():
        if sb["f0"] <= FIRST_FRAME:
            continue  # initial track — no death precedes it
        cands = []
        for a, sa in summ.items():
            if a == b:
                continue
            gap = sb["f0"] - sa["f1"]
            if gap <= 0 or gap > MAX_GAP:
                continue
            dist = float(np.linalg.norm(_centroid(sa["b1"]) - _centroid(sb["b0"])))
            if dist > MAX_DIST:
                continue
            cands.append((dist, gap, a))
        if not cands:
            orphan_births.append((b, sb["f0"]))
            continue
        cands.sort()
        dist, gap, a = cands[0]
        events.append((a, b, summ[a]["f1"], sb["f0"], gap, dist, len(cands)))
    # Sort by frame of death then gap for a natural browse order.
    events.sort(key=lambda e: (e[2], e[4]))
    print("detected %d birth events with a candidate predecessor (+ %d orphan births with none) "
          "over %d final tracks" % (len(events), len(orphan_births), len(summ)))

    # QUALITY tracklet-level crops (owner feedback 2026-07-12): for each track show K clean crops spread
    # across its lifespan (i03-flag-selected, arm/multi-person/truncated boxes dropped) instead of raw
    # boundary frames — so identity is judgeable. A's early buckets already give a clean pre-gap anchor.
    qual = load_quality(I03)
    trk = track_rows(orig)
    involved = sorted({a for a, *_ in events} | {b for _, b, *_ in events})
    picks = {t: select_track_crops(trk[t], qual, k=K_CROPS) for t in involved}
    bgr = extract_crops(picks, VIDEO, crop_h=CROP_H)

    def _track_panels(t, col, prefix):
        out = []
        for _s, f, _box, _q in picks.get(t, []):
            c = bgr.get((t, f))
            if c is not None:
                out.append(_label(c, f"{prefix} t{t} f{f}", col))
        return out

    # Compose montages.
    for ei, (a, b, fa, fb, gap, dist, n_alt) in enumerate(events):
        panels = _track_panels(a, COL_A, "A")
        panels.append(_gap_panel(gap, dist))
        panels += _track_panels(b, COL_B, "B")
        montage = _hstack(panels)
        alt = f"  (+{n_alt-1} other cand.)" if n_alt > 1 else ""
        montage = _header(montage,
                          f"event {ei}: t{a} (end f{fa}) --> t{b} (start f{fb})  gap={gap}f  "
                          f"dist={dist:.0f}px{alt}")
        cv2.imwrite(str(OUT_DIR / f"event_{ei:03d}_t{a}_to_t{b}.png"), montage)

    # Manifest.
    csv_path = OUT_DIR / "transitions.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "track_a", "track_b", "frame_a_end", "frame_b_start",
                    "gap_frames", "box_a", "box_b", "dist_px", "n_candidates", "category"])
        for ei, (a, b, fa, fb, gap, dist, n_alt) in enumerate(events):
            ba = ";".join("%.0f" % v for v in summ[a]["b1"])
            bb = ";".join("%.0f" % v for v in summ[b]["b0"])
            w.writerow([ei, a, b, fa, fb, gap, ba, bb, "%.1f" % dist, n_alt, ""])

    # Orphan births (a new mid-clip track with NO death in window — candidate NEW_PLAYER / NOISE).
    orphan_path = OUT_DIR / "orphan_births.csv"
    with open(orphan_path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["track_b", "frame_b_start", "category"])
        for b, f0 in sorted(orphan_births, key=lambda x: x[1]):
            w.writerow([b, f0, ""])
    print("wrote %d montages + %s (category column EMPTY for owner) + %s (%d orphan births)"
          % (len(events), csv_path.name, orphan_path.name, len(orphan_births)))
    print("=" * 96)


def _label(crop, text, color):
    """Add a colored top border + caption to a crop."""
    h, w = crop.shape[:2]
    w = max(w, 90)
    canvas = np.full((h + 26, w, 3), 24, np.uint8)
    canvas[26:, :crop.shape[1]] = crop
    cv2.rectangle(canvas, (0, 0), (w - 1, 24), color, -1)
    cv2.putText(canvas, text, (3, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 26), (crop.shape[1] - 1, h + 25), color, 2)
    return canvas


def _gap_panel(gap, dist):
    p = np.full((CROP_H + 26, 90, 3), 12, np.uint8)
    cv2.putText(p, "GAP", (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2, cv2.LINE_AA)
    cv2.putText(p, f"{gap}f", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 220, 120), 1, cv2.LINE_AA)
    cv2.putText(p, f"{dist:.0f}px", (10, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 180, 220), 1, cv2.LINE_AA)
    return p


def _hstack(panels):
    h = max(p.shape[0] for p in panels)
    padded = []
    for p in panels:
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 24, np.uint8)])
        padded.append(p)
        padded.append(np.full((h, 3, 3), 40, np.uint8))  # 3px separator
    return np.hstack(padded[:-1])


def _header(img, text):
    band = np.full((28, img.shape[1], 3), 30, np.uint8)
    cv2.putText(band, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack([band, img])


if __name__ == "__main__":
    main()

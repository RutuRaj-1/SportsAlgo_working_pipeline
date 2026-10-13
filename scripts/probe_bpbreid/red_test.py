#!/usr/bin/env python
"""
red_test.py - same-kit discrimination test on the RED-clothed players (FINDINGS §13
owner-raised case). THROWAWAY. Color used ONLY to SELECT the test cohort (never as an
association signal). Identity labels are owner-confirmed afterwards (geometric labels
proved unreliable). Run: .venv/Scripts/python.exe scripts/probe_bpbreid/red_test.py

Outputs -> data/experiments/run 24-06-2026/probe_bpbreid/red_test/
  red_candidates.csv        per-track red-torso fraction (sorted)
  red_contact_sheet.png     one clearest-red crop per candidate track, labelled
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

_OUT = _REPO / "data" / "experiments" / "run 24-06-2026" / "probe_bpbreid"
_RED = _OUT / "red_test"
_VIDEO = _REPO / "data" / "test" / "test_1.mp4"


def red_fraction(crop_bgr):
    """Fraction of red pixels in the torso band (upper-mid, center cols)."""
    h, w = crop_bgr.shape[:2]
    if h < 8 or w < 4:
        return 0.0
    band = crop_bgr[int(0.12 * h):int(0.55 * h), int(0.18 * w):int(0.82 * w)]
    if band.size == 0:
        return 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255))
    m2 = cv2.inRange(hsv, (160, 80, 50), (179, 255, 255))
    red = (m1 | m2) > 0
    return float(red.mean())


def main():
    _RED.mkdir(parents=True, exist_ok=True)
    fs = pd.read_csv(_OUT / "probe_frame_set.csv")

    # frame -> [(track_id, frame_id, src_det_idx, box)]
    by_frame = {}
    for r in fs.itertuples(index=False):
        by_frame.setdefault(int(r.frame_id), []).append(
            (int(r.track_id), int(r.src_det_idx),
             (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))
    needed = set(by_frame.keys())

    # per track: keep the crop with the MAX red fraction across its sampled frames
    best = {}  # tid -> (red_frac, crop, frame_id, det_idx)
    cap = cv2.VideoCapture(str(_VIDEO))
    fidx = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx not in needed:
            continue
        fh, fw = fr.shape[:2]
        for tid, did, (x1, y1, x2, y2) in by_frame[fidx]:
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(fw, int(x2)), min(fh, int(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = fr[cy1:cy2, cx1:cx2]
            rf = red_fraction(crop)
            if tid not in best or rf > best[tid][0]:
                best[tid] = (rf, crop.copy(), fidx, did)
    cap.release()

    rows = [{"track_id": t, "red_frac": round(v[0], 4), "frame_id": v[2], "det_idx": v[3]}
            for t, v in best.items()]
    cand = pd.DataFrame(rows).sort_values("red_frac", ascending=False).reset_index(drop=True)
    cand.to_csv(_RED / "red_candidates.csv", index=False)
    print("[red] top red-fraction tracks:")
    print(cand.head(16).to_string(index=False))

    # contact sheet: tracks with red_frac >= 0.12 (or top 12), clearest-red crop each
    sel = cand[cand.red_frac >= 0.12]
    if len(sel) < 3:
        sel = cand.head(12)
    sel = sel.head(16)

    H = 240
    tiles = []
    for r in sel.itertuples(index=False):
        rf, crop, _, _ = best[int(r.track_id)]
        s = H / crop.shape[0]
        c = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), H))
        c = cv2.copyMakeBorder(c, 30, 6, 4, 4, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(c, f"t{int(r.track_id)} red={rf:.2f}", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    # pad tiles to equal width, lay out in rows of 8
    maxw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, maxw - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
             for t in tiles]
    per_row = 8
    rows_img = []
    for i in range(0, len(tiles), per_row):
        chunk = tiles[i:i + per_row]
        while len(chunk) < per_row:
            chunk.append(np.full_like(tiles[0], 20))
        rows_img.append(np.hstack(chunk))
    sheet = np.vstack(rows_img)
    cv2.imwrite(str(_RED / "red_contact_sheet.png"), sheet)
    print(f"[red] {len(sel)} candidate red tracks -> {_RED/'red_contact_sheet.png'}")


if __name__ == "__main__":
    main()

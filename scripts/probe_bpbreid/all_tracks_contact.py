#!/usr/bin/env python
"""
all_tracks_contact.py - full-roster labelling aid: one representative crop per track in the
probe frame_set, labelled with track_id + red-fraction, for owner identity labelling
(thread #1: harden the same-kit test). THROWAWAY.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/all_tracks_contact.py
Output -> data/experiments/run 24-06-2026/probe_bpbreid/red_test/all_tracks_sheet.png
          + all_tracks_index.csv
"""
from __future__ import annotations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
_OUT = _REPO / "data" / "experiments" / "run 24-06-2026" / "probe_bpbreid"
_RED = _OUT / "red_test"
_VIDEO = _REPO / "data" / "test" / "test_1.mp4"

# already owner-labelled (annotate so owner only fills the gaps)
KNOWN = {**{t: "RED1" for t in [4, 14, 99, 149]},
         **{t: "RED2" for t in [13, 68, 139, 174]},
         **{t: "RED3?" for t in [90]},
         **{t: "ORANGE" for t in [54, 74, 143, 156, 200008, 200027]},
         **{t: "solo9" for t in [9]}}


def red_fraction(crop):
    h, w = crop.shape[:2]
    if h < 8 or w < 4:
        return 0.0
    band = crop[int(0.12 * h):int(0.55 * h), int(0.18 * w):int(0.82 * w)]
    if band.size == 0:
        return 0.0
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    m = (cv2.inRange(hsv, (0, 80, 50), (10, 255, 255)) | cv2.inRange(hsv, (160, 80, 50), (179, 255, 255))) > 0
    return float(m.mean())


def main():
    fs = pd.read_csv(_OUT / "probe_frame_set.csv")
    # representative = middle sampled frame per track
    reps = {}
    for tid, grp in fs.sort_values("frame_id").groupby("track_id"):
        g = grp.reset_index(drop=True)
        reps[int(tid)] = g.iloc[len(g) // 2]

    need = {}
    for tid, r in reps.items():
        need.setdefault(int(r.frame_id), []).append((tid, int(r.src_det_idx),
                       (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))
    crops = {}
    cap = cv2.VideoCapture(str(_VIDEO)); fidx = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx not in need:
            continue
        fh, fw = fr.shape[:2]
        for tid, did, (x1, y1, x2, y2) in need[fidx]:
            cx1, cy1, cx2, cy2 = max(0, int(x1)), max(0, int(y1)), min(fw, int(x2)), min(fh, int(y2))
            if cx2 > cx1 and cy2 > cy1:
                crops[tid] = fr[cy1:cy2, cx1:cx2].copy()
    cap.release()

    ids = sorted(crops.keys())
    rows = []
    H = 190
    tiles = []
    for tid in ids:
        c = crops[tid]
        rf = red_fraction(c)
        lbl = KNOWN.get(tid, "")
        rows.append({"track_id": tid, "red_frac": round(rf, 3), "known_label": lbl})
        s = H / c.shape[0]
        t = cv2.resize(c, (max(1, int(c.shape[1] * s)), H))
        t = cv2.copyMakeBorder(t, 40, 6, 4, 4, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        col = (180, 180, 255) if rf >= 0.12 else (200, 200, 200)
        cv2.putText(t, f"t{tid} r={rf:.2f}", (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        if lbl:
            cv2.putText(t, lbl, (5, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 230, 120), 1, cv2.LINE_AA)
        tiles.append(t)

    pd.DataFrame(rows).to_csv(_RED / "all_tracks_index.csv", index=False)
    maxw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, maxw - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)) for t in tiles]
    per = 7
    rimg = []
    for i in range(0, len(tiles), per):
        chunk = tiles[i:i + per]
        while len(chunk) < per:
            chunk.append(np.full_like(tiles[0], 20))
        rimg.append(np.hstack(chunk))
    cv2.imwrite(str(_RED / "all_tracks_sheet.png"), np.vstack(rimg))
    print(f"[all] {len(ids)} tracks -> {_RED/'all_tracks_sheet.png'}  (+ all_tracks_index.csv)")
    print("[all] already-labelled tracks annotated green; r=red-fraction (>=0.12 = reddish, blue label)")


if __name__ == "__main__":
    main()

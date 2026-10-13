#!/usr/bin/env python
"""
jersey_label_sheet.py - bigger, team-colour-sorted labelling aid built from the saved
jersey tracklet crops (no re-embedding). Colour used ONLY to ORGANISE the sheet for the
owner; never an association signal. THROWAWAY.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_label_sheet.py
Output -> data/experiments/jersey_probe/label_sheet_red.png / _blue.png / candidates.csv
"""
from __future__ import annotations
from pathlib import Path
import cv2, numpy as np, pandas as pd

_JD = Path(__file__).resolve().parents[2] / "data" / "experiments" / "jersey_probe"
_CR = _JD / "crops"


def color_frac(crop, lo1, hi1, lo2=None, hi2=None):
    h, w = crop.shape[:2]
    if h < 8 or w < 4:
        return 0.0
    band = crop[int(0.12*h):int(0.6*h), int(0.15*w):int(0.85*w)]
    hsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, lo1, hi1)
    if lo2 is not None:
        m = m | cv2.inRange(hsv, lo2, hi2)
    return float((m > 0).mean())


def sheet(items, title, path, per=5, H=300):
    tiles = []
    for tid, c, tag in items:
        s = H / c.shape[0]
        t = cv2.resize(c, (max(1, int(c.shape[1]*s)), H))
        t = cv2.copyMakeBorder(t, 40, 8, 6, 6, cv2.BORDER_CONSTANT, value=(18, 18, 18))
        cv2.putText(t, f"t{tid}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 230, 255), 2, cv2.LINE_AA)
        cv2.putText(t, tag, (60, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        tiles.append(t)
    if not tiles:
        return
    maxw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, maxw-t.shape[1], cv2.BORDER_CONSTANT, value=(18, 18, 18)) for t in tiles]
    rows = [np.hstack(tiles[i:i+per] + [np.full_like(tiles[0], 18)]*(per-len(tiles[i:i+per]))) for i in range(0, len(tiles), per)]
    body = np.vstack(rows)
    hdr = np.full((48, body.shape[1], 3), 8, np.uint8)
    cv2.putText(hdr, title, (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([hdr, body]))


def main():
    rows = []
    crops = {}
    for p in sorted(_CR.glob("t*.png")):
        tid = int(p.stem[1:])
        c = cv2.imread(str(p))
        if c is None:
            continue
        crops[tid] = c
        red = color_frac(c, (0, 80, 50), (10, 255, 255), (160, 80, 50), (179, 255, 255))
        blue = color_frac(c, (100, 70, 40), (130, 255, 255))
        rows.append({"track_id": tid, "red": round(red, 3), "blue": round(blue, 3),
                     "guess": "RED" if red > blue and red > 0.10 else ("BLUE" if blue > 0.10 else "OTHER")})
    df = pd.DataFrame(rows).sort_values(["guess", "red", "blue"], ascending=[True, False, False])
    df.to_csv(_JD / "candidates.csv", index=False)
    print(df.guess.value_counts().to_dict())

    for grp, name in [("RED", "label_sheet_red.png"), ("BLUE", "label_sheet_blue.png"), ("OTHER", "label_sheet_other.png")]:
        sub = df[df.guess == grp]
        items = [(int(r.track_id), crops[int(r.track_id)], f"r{r.red:.2f} b{r.blue:.2f}") for r in sub.itertuples(index=False)]
        sheet(items, f"{grp} team candidates (label which track-ids = which player)", _JD / name)
        print(f"[sheet] {grp}: {len(items)} -> {name}")


if __name__ == "__main__":
    main()

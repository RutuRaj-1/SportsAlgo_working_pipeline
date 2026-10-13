#!/usr/bin/env python
"""
red_figure.py - before/after figure for the §9 write-up: same-kit discrimination of the
two RED players (RED1 vs RED2). One dot-plot per arm (A 1-part / B 5-part / C 8-part):
green = within-player pairs, red = between-player pairs. Shows 1-part OVERLAP vs part-based GAP.
THROWAWAY. Run: .venv/Scripts/python.exe scripts/probe_bpbreid/red_figure.py
Output -> data/experiments/run 24-06-2026/probe_bpbreid/red_test/FIGURE_red_samekit.png
"""
from __future__ import annotations
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
_RED = _REPO / "data" / "experiments" / "run 24-06-2026" / "probe_bpbreid" / "red_test"

RED1 = [4, 14, 99, 149]
RED2 = [13, 68, 139, 174]
SMIN, SMAX = 0.60, 1.00          # similarity axis range
W, ROWH = 1040, 200              # panel width, height
LM, RM = 230, 40                 # left/right margins inside panel


def pairs(M):
    ids = RED1 + RED2
    grp = {**{i: 0 for i in RED1}, **{i: 1 for i in RED2}}
    win, bet = [], []
    for a, b in combinations(ids, 2):
        s = float(M.loc[a, b])
        (win if grp[a] == grp[b] else bet).append(s)
    return np.array(win), np.array(bet)


def auc(win, bet):
    nc = sum(int((w > bet).sum()) for w in win)
    nt = sum(int((w == bet).sum()) for w in win)
    return (nc + 0.5 * nt) / (len(win) * len(bet))


def x_of(s):
    s = min(SMAX, max(SMIN, s))
    return int(LM + (s - SMIN) / (SMAX - SMIN) * (W - LM - RM))


def panel(title, win, bet):
    img = np.full((ROWH, W, 3), 22, np.uint8)
    cy = 96
    # axis
    cv2.line(img, (LM, cy), (W - RM, cy), (90, 90, 90), 1)
    for s in np.arange(0.60, 1.001, 0.05):
        x = x_of(s)
        cv2.line(img, (x, cy - 5), (x, cy + 5), (90, 90, 90), 1)
        cv2.putText(img, f"{s:.2f}", (x - 14, cy + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 150, 150), 1, cv2.LINE_AA)
    # dots: green=within (above), red=between (below)
    rng = np.random.RandomState(0)
    for s in win:
        cv2.circle(img, (x_of(s), cy - 22 - int(rng.randint(0, 16))), 6, (90, 210, 90), -1, cv2.LINE_AA)
    for s in bet:
        cv2.circle(img, (x_of(s), cy + 30 + int(rng.randint(0, 16))), 6, (90, 90, 230), -1, cv2.LINE_AA)
    # overlap shading: region between max(bet) and min(win) is the GAP (good); if min(win)<=max(bet) -> overlap
    gmin, gmax = win.min(), bet.max()
    a = auc(win, bet)
    overlap = int((bet >= win.min()).sum())
    verdict = "PERFECT SEPARATION" if overlap == 0 else f"OVERLAP {overlap}/{len(bet)}"
    vcol = (90, 210, 90) if overlap == 0 else (90, 90, 230)
    cv2.putText(img, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(img, f"AUC={a:.3f}   within mu={win.mean():.3f}  between mu={bet.mean():.3f}  margin={win.mean()-bet.mean():+.3f}",
                (12, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(img, verdict, (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.56, vcol, 2, cv2.LINE_AA)
    # legend on right
    cv2.circle(img, (W - RM - 150, 22), 6, (90, 210, 90), -1); cv2.putText(img, "same player", (W - RM - 138, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    cv2.circle(img, (W - RM - 150, 44), 6, (90, 90, 230), -1); cv2.putText(img, "diff player", (W - RM - 138, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return img


def crop_strip():
    """RED1 (t4) | RED2 (t13) reps, to show they are genuinely different people in identical kit."""
    H = 220
    def load(tid, label):
        p = _RED / "crops" / f"t{tid}.png"
        c = cv2.imread(str(p))
        s = H / c.shape[0]
        c = cv2.resize(c, (max(1, int(c.shape[1] * s)), H))
        c = cv2.copyMakeBorder(c, 30, 6, 6, 6, cv2.BORDER_CONSTANT, value=(22, 22, 22))
        cv2.putText(c, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 255), 2, cv2.LINE_AA)
        return c
    tiles = [load(4, "RED1 (player A)"), load(14, "RED1 again"), load(13, "RED2 (player B)"), load(68, "RED2 again")]
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(22, 22, 22)) for t in tiles]
    strip = np.hstack(tiles)
    if strip.shape[1] < W:
        strip = cv2.copyMakeBorder(strip, 0, 0, 0, W - strip.shape[1], cv2.BORDER_CONSTANT, value=(22, 22, 22))
    else:
        strip = cv2.resize(strip, (W, int(strip.shape[0] * W / strip.shape[1])))
    return strip


def header(text, sub):
    img = np.full((70, W, 3), 14, np.uint8)
    cv2.putText(img, text, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (240, 240, 240), 2, cv2.LINE_AA)
    cv2.putText(img, sub, (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (170, 170, 170), 1, cv2.LINE_AA)
    return img


def main():
    MA = pd.read_csv(_RED / "sim_A.csv", index_col=0); MA.index = MA.index.astype(int); MA.columns = MA.columns.astype(int)
    MB = pd.read_csv(_RED / "sim_B.csv", index_col=0); MB.index = MB.index.astype(int); MB.columns = MB.columns.astype(int)
    MC = pd.read_csv(_RED / "sim_C.csv", index_col=0); MC.index = MC.index.astype(int); MC.columns = MC.columns.astype(int)
    pA, pB, pC = pairs(MA), pairs(MB), pairs(MC)
    fig = np.vstack([
        header("Same-kit discrimination: two RED players (identical kit, different people)",
               "owner-verified ids RED1={4,14,99,149} RED2={13,68,139,174}; dots = aggregate cosine per fragment-pair"),
        crop_strip(),
        panel("Arm A - 1-part global (the shipped baseline)", *pA),
        panel("Arm B - 5-part Duke (body-part)", *pB),
        panel("Arm C - 8-part Occluded-Duke (body-part)", *pC),
    ])
    out = _RED / "FIGURE_red_samekit.png"
    cv2.imwrite(str(out), fig)
    print(f"[fig] wrote {out}  ({fig.shape[1]}x{fig.shape[0]})")


if __name__ == "__main__":
    main()

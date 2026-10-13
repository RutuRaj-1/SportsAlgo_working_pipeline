#!/usr/bin/env python
"""X1 · drift_check.py — REQUIRED validity check for the composed-affine substrate.

The stabilized eval maps every detection into a frame-0 virtual-panorama frame by composing the
per-frame ORB affines from frame 0 (C_t = W_1@...@W_t). If that cumulative product DRIFTS, positions
reconstructed across a long gap are wrong and the geometric arms are invalid. We measure drift
directly: for temporally-distant frame pairs (t1, t2) where the crop window REVISITS the same pitch
region (a direct ORB registration succeeds with many inliers = static background co-visible), compare
the COMPOSED transform t2->t1 (routed through frame 0) against the DIRECT one-shot registration
t2->t1 (ground truth). The reprojection error of a grid of static-world anchor points is the drift.

Reuses ORB_GMC READ-ONLY (drives it with a 2-frame sequence for the direct registration) — the drift
check is independent of the sequential pass it validates, using the SAME production ORB math.

Threshold (prompt): if drift > 0.5 * GATE over 60 frames -> switch to WINDOWED composition. We ALSO
report drift vs AFLINK_MAX_DIST_PX (100px) — the tight gate the GEOMETRIC arms actually use, where a
few-tens-of-px drift bites hardest.

Run: .venv/Scripts/python.exe scripts/probe_stabilized/drift_check.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from src.exp_det_track.tracker.gmc import ORB_GMC  # noqa: E402  READ-ONLY
from scripts.probe_stabilized.compute_affines import _Capture, _decode, DOWNSCALE, MIN_INLIERS

AFFINES = Path(__file__).resolve().parent / "affines.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
GATE = 873.5                     # p95 stabilized dist over owner-true pairs (from stabilize_eval log)
AFLINK_MAX_DIST_PX = 100
GAPS = [30, 60, 90, 120, 180, 240, 360, 480, 600, 900]
N_PER_GAP = 12                   # evenly-spaced t1 samples per gap
REVISIT_MIN_INLIERS = 20         # co-visible static background (large-gap pans legitimately drop to ~20-40)
W_IMG, H_IMG = 1920, 1080


def load_C():
    df = pd.read_parquet(AFFINES).sort_values("frame_id").reset_index(drop=True)
    n = int(df.frame_id.max()) + 1
    W = np.repeat(np.eye(3)[None], n, axis=0)
    for r in df.itertuples(index=False):
        W[int(r.frame_id)] = [[r.a11, r.a12, r.tx], [r.a21, r.a22, r.ty], [0, 0, 1.0]]
    C = np.repeat(np.eye(3)[None], n, axis=0)
    for t in range(1, n):
        C[t] = C[t - 1] @ W[t]
    return W, C, n


def grid_pts():
    xs = np.linspace(W_IMG * 0.1, W_IMG * 0.9, 5)
    ys = np.linspace(H_IMG * 0.1, H_IMG * 0.9, 5)
    return np.array([[x, y, 1.0] for y in ys for x in xs])   # 25 anchors


def direct_register(cap, t1, t2, gmc, cap_handler):
    """Direct one-shot ORB registration t2 -> t1 via ORB_GMC (2-frame drive). Returns (W2x3, inliers)."""
    gmc.reset()
    cap.set(cv2.CAP_PROP_POS_FRAMES, t1); ok1, f1 = cap.read()
    cap.set(cv2.CAP_PROP_POS_FRAMES, t2); ok2, f2 = cap.read()
    if not (ok1 and ok2):
        return None, 0
    # ORB_GMC warm-up: the FIRST apply after reset stores a frame WITHOUT descriptors, so feed t1
    # TWICE (init, then store-with-descriptors) before t2 — otherwise every registration no-ops.
    cap_handler.reset(); gmc.apply(f1)                       # init store (no descriptors)
    cap_handler.reset(); gmc.apply(f1)                       # store t1 WITH descriptors
    cap_handler.reset(); Wd = gmc.apply(f2)                  # maps t2 -> t1 (real registration)
    n_in, reason = _decode(cap_handler.records)
    if reason != "":                                         # failed/identity -> not a usable revisit
        return None, n_in
    return Wd, n_in


def main():
    W, C, n = load_C()
    P = grid_pts()
    cap = cv2.VideoCapture(str(VIDEO))
    gmc = ORB_GMC(downscale=DOWNSCALE, min_inliers=MIN_INLIERS)
    logger_handler = _Capture()
    import logging
    lg = logging.getLogger("src.exp_det_track.tracker.gmc"); lg.setLevel(logging.DEBUG)
    lg.propagate = False; lg.addHandler(logger_handler)

    print("=" * 84)
    print("DRIFT CHECK — composed(through frame-0) vs direct ORB registration, reprojection error")
    print(f"  GATE={GATE:.0f}px  0.5*GATE={0.5*GATE:.0f}px  AFLINK_MAX_DIST_PX={AFLINK_MAX_DIST_PX}px  "
          f"downscale={DOWNSCALE}")
    print("=" * 84)
    print(f"{'gap':>5s} {'revisits':>9s} {'drift_med':>10s} {'drift_p90':>10s} {'drift_max':>10s} {'inlier_med':>11s}")
    per_gap = {}
    for gap in GAPS:
        t1s = np.linspace(0, n - gap - 1, N_PER_GAP).astype(int)
        drifts, inls = [], []
        for t1 in t1s:
            t2 = t1 + gap
            Wd, n_in = direct_register(cap, int(t1), int(t2), gmc, logger_handler)
            if Wd is None or n_in < REVISIT_MIN_INLIERS:
                continue
            Wd3 = np.vstack([Wd, [0, 0, 1.0]])               # direct t2 -> t1
            Comp = np.linalg.inv(C[t1]) @ C[t2]              # composed t2 -> t1 (through frame 0)
            pd_ = (Wd3 @ P.T).T; pc_ = (Comp @ P.T).T
            err = np.hypot(pd_[:, 0] - pc_[:, 0], pd_[:, 1] - pc_[:, 1])
            drifts.append(float(err.mean())); inls.append(n_in)
        if drifts:
            d = np.array(drifts)
            per_gap[gap] = d
            print(f"{gap:>5d} {len(drifts):>9d} {np.median(d):>10.1f} {np.percentile(d,90):>10.1f} "
                  f"{d.max():>10.1f} {int(np.median(inls)):>11d}")
        else:
            print(f"{gap:>5d} {0:>9d} {'--':>10s} {'--':>10s} {'--':>10s} {'--':>11s}")
    cap.release()

    # --- verdict ---
    print("-" * 84)
    d60 = per_gap.get(60)
    drift60 = float(np.median(d60)) if d60 is not None and len(d60) else float("nan")
    print(f"drift @ 60-frame gap (median): {drift60:.1f}px")
    trig_gate = drift60 > 0.5 * GATE
    print(f"  vs 0.5*GATE ({0.5*GATE:.0f}px): {'EXCEEDS -> switch to WINDOWED composition' if trig_gate else 'BELOW -> full composition is valid (prompt trigger not met)'}")
    print(f"  vs AFLINK_MAX_DIST_PX ({AFLINK_MAX_DIST_PX}px): drift is {100*drift60/AFLINK_MAX_DIST_PX:.0f}% of the geometric gate "
          f"-> {'MATERIAL for geometric arms' if drift60 > 0.2*AFLINK_MAX_DIST_PX else 'negligible'}")
    print("=" * 84)


if __name__ == "__main__":
    main()

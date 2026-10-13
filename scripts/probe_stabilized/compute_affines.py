#!/usr/bin/env python
"""X1 · compute_affines.py — standalone ORB-GMC affine pass over test_1.mp4.

Emits per-frame the similarity affine W_t that maps frame-t pixel coords -> frame-(t-1)
pixel coords (the ORB_GMC convention: "current -> previous"). Composing these forward
(C_t = W_1 @ W_2 @ ... @ W_t as 3x3 homogeneous) maps any frame-t point into the frame-0
virtual-static-panorama coordinate system — the substrate the stabilized-stitch eval needs.

SR-compliance:
  * Reuses src/exp_det_track/tracker/gmc.py ORB math READ-ONLY (imports ORB_GMC, does NOT
    reimplement or edit it). n_inliers / fail_reason are recovered from the module's own loud
    log records (a read-only capture handler) — not by re-running the estimator.
  * Loud-fail (SR3): every frame whose affine fell back to identity (too_few_features /
    too_few_matches / ransac_failed / too_few_inliers / startup) is recorded with its reason;
    nothing is dropped silently. A summary of failure counts prints at the end.

Output: scripts/probe_stabilized/affines.parquet
  columns: frame_id, a11,a12,a21,a22,tx,ty, n_inliers, fail_reason

Run: .venv/Scripts/python.exe scripts/probe_stabilized/compute_affines.py
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
from src.exp_det_track.tracker.gmc import ORB_GMC  # noqa: E402  READ-ONLY import

VIDEO = _REPO / "data/test/test_1.mp4"
OUT = Path(__file__).resolve().parent / "affines.parquet"

# Production ORB-GMC defaults (config.py: ORB_GMC_DOWNSCALE=4, min_inliers=10). Using the
# production tuning so the reconstructed positions reflect what the live tracker's GMC sees.
DOWNSCALE = 4.0
MIN_INLIERS = 10

_REASON_RE = re.compile(r"reason=(\w+)")


class _Capture(logging.Handler):
    """Read-only sink for the GMC module's own log records (one apply() call's worth)."""
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def reset(self):
        self.records = []


def _decode(records) -> tuple[int, str]:
    """Map one apply() call's log records -> (n_inliers, fail_reason).

    fail_reason == "" means a real affine was estimated (the returned warp is trustworthy).
    """
    for r in records:
        msg = r.getMessage()
        if msg.startswith("[GMC] Warp estimated"):
            # success template: "[GMC] Warp estimated: inliers=%d ..." -> args[0] = n_inliers
            n = int(r.args[0]) if r.args else 0
            return n, ""
        if "affine estimation failed" in msg:
            m = _REASON_RE.search(msg)
            return 0, (m.group(1) if m else "unknown_failure")
        if "No usable previous frame" in msg:
            return 0, "startup"
    return 0, "startup"  # first frame: apply() returns identity before logging anything


def main() -> None:
    logging.basicConfig(level=logging.WARNING)  # keep console quiet; we capture DEBUG ourselves
    gmc_logger = logging.getLogger("src.exp_det_track.tracker.gmc")
    gmc_logger.setLevel(logging.DEBUG)
    gmc_logger.propagate = False  # don't spam the root handler with per-frame DEBUG
    cap_handler = _Capture()
    gmc_logger.addHandler(cap_handler)

    if not VIDEO.exists():
        raise SystemExit(f"[compute_affines] SR5 STOP: video missing: {VIDEO}")

    gmc = ORB_GMC(downscale=DOWNSCALE, min_inliers=MIN_INLIERS)
    cap = cv2.VideoCapture(str(VIDEO))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    rows = []
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        cap_handler.reset()
        warp = gmc.apply(frame)              # 2x3 float32, current-frame -> previous-frame
        n_inliers, fail_reason = _decode(cap_handler.records)
        rows.append(dict(
            frame_id=fi,
            a11=float(warp[0, 0]), a12=float(warp[0, 1]), tx=float(warp[0, 2]),
            a21=float(warp[1, 0]), a22=float(warp[1, 1]), ty=float(warp[1, 2]),
            n_inliers=int(n_inliers), fail_reason=fail_reason,
        ))
    cap.release()

    df = pd.DataFrame(rows, columns=["frame_id", "a11", "a12", "a21", "a22", "tx", "ty",
                                     "n_inliers", "fail_reason"])
    df.to_parquet(OUT, index=False)

    # --- Loud failure accounting (SR3) ---
    n = len(df)
    real = df[df.fail_reason == ""]
    fails = df[(df.fail_reason != "") & (~df.fail_reason.isin(["startup"]))]
    startup = df[df.fail_reason == "startup"]
    print("=" * 78)
    print(f"[compute_affines] frames read={n} (video reports {n_frames})  -> {OUT}")
    print(f"  real affine estimated : {len(real)}/{n} ({100*len(real)/n:.1f}%)")
    print(f"  startup identity      : {len(startup)} (frames 0-1, expected)")
    print(f"  FAILED->identity      : {len(fails)}  reasons={fails.fail_reason.value_counts().to_dict()}")
    if len(real):
        print(f"  n_inliers (successful): min={real.n_inliers.min()} med={int(real.n_inliers.median())} "
              f"mean={real.n_inliers.mean():.0f} max={real.n_inliers.max()}")
    if len(fails):
        print(f"  WARNING: {len(fails)} non-startup frames fell back to identity — pan uncorrected there. "
              f"frame_ids: {fails.frame_id.tolist()[:50]}{'...' if len(fails) > 50 else ''}")
    print("=" * 78)


if __name__ == "__main__":
    main()

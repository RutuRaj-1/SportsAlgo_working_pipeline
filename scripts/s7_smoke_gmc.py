"""
§7 loud-GMC smoke (CPU-only — no GPU/video needed).

Verifies:
  1. A clean translated frame pair yields a NON-identity warp with inliers and
     NO WARNING, and the failure streak stays 0 (math path unchanged).
  2. A featureless (blank) frame trips a WARNING on one of the affine-failure
     paths and increments the consecutive-failure streak.

Run:  python scripts/s7_smoke_gmc.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.exp_det_track.tracker.gmc import ORB_GMC


class _CountingHandler(logging.Handler):
    """Capture WARNING+ records emitted by gmc.py."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _textured_frame(seed: int = 0) -> np.ndarray:
    """A frame with many ORB-detectable corners (drawn shapes = repeatable)."""
    import cv2

    rng = np.random.default_rng(seed)
    img = np.full((540, 960, 3), 30, dtype=np.uint8)
    for _ in range(120):
        x, y = int(rng.integers(40, 920)), int(rng.integers(40, 500))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        color = tuple(int(c) for c in rng.integers(80, 256, size=3))
        if rng.random() < 0.5:
            cv2.rectangle(img, (x, y), (x + w, y + h), color, -1)
        else:
            cv2.circle(img, (x, y), max(w, h) // 2, color, -1)
    return img


def _translate(frame: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift content by (dx, dy), wrap-around (keeps features in-frame)."""
    return np.roll(np.roll(frame, dy, axis=0), dx, axis=1)


def main() -> int:
    handler = _CountingHandler()
    gmc_log = logging.getLogger("src.exp_det_track.tracker.gmc")
    gmc_log.addHandler(handler)
    gmc_log.setLevel(logging.WARNING)

    ok = True

    # --- Case 1: clean translated pair → warp, no WARNING ---
    # GMC needs init + a warmup frame (init stores no descriptors) before it can
    # match. Third frame is the real translated comparison.
    gmc = ORB_GMC(downscale=2.0)
    base = _textured_frame(seed=1)
    gmc.apply(base)                            # init → identity
    gmc.apply(base)                            # warmup → stores descriptors (DEBUG, benign)
    warp = gmc.apply(_translate(base, 12, 6))  # real translation → estimated warp

    is_identity = np.allclose(warp, np.eye(2, 3, dtype=np.float32))
    clean_warnings = len(handler.records)
    tx, ty = float(warp[0, 2]), float(warp[1, 2])
    print(f"[case1] warp tx={tx:.2f} ty={ty:.2f}  identity={is_identity}  "
          f"warnings={clean_warnings}  fail_streak={gmc._fail_streak}")
    if is_identity or clean_warnings != 0 or gmc._fail_streak != 0:
        print("[case1] FAIL — expected non-identity warp, 0 warnings, streak 0")
        ok = False
    else:
        print("[case1] PASS — clean frame: estimated warp, no spurious WARNING")

    # --- Case 2: a featureless CURRENT frame after a good prev → WARNING fires ---
    handler.records.clear()
    gmc2 = ORB_GMC(downscale=2.0)
    blank = np.zeros((540, 960, 3), dtype=np.uint8)
    gmc2.apply(base)    # init
    gmc2.apply(base)    # warmup → good prev descriptors (DEBUG, benign)
    gmc2.apply(blank)   # current featureless → too_few_features WARNING

    fail_warnings = [r for r in handler.records if "affine estimation failed" in r.getMessage()]
    print(f"[case2] warnings={len(fail_warnings)}  level="
          f"{fail_warnings[0].levelname if fail_warnings else 'NONE'}  "
          f"fail_streak={gmc2._fail_streak}")
    if fail_warnings and fail_warnings[0].levelname == "WARNING" and gmc2._fail_streak >= 1:
        print(f"[case2] PASS — reason logged: {fail_warnings[0].getMessage()}")
    else:
        print("[case2] FAIL — expected a WARNING-level affine-failure log + streak >= 1")
        ok = False

    # --- Case 3: startup warmup must NOT warn (benign DEBUG only) ---
    handler.records.clear()
    gmc3 = ORB_GMC(downscale=2.0)
    gmc3.apply(base)   # init
    gmc3.apply(base)   # warmup → benign; must be silent at WARNING level
    startup_warnings = len(handler.records)
    print(f"[case3] startup warnings={startup_warnings}  fail_streak={gmc3._fail_streak}")
    if startup_warnings == 0 and gmc3._fail_streak == 0:
        print("[case3] PASS — benign startup stays quiet")
    else:
        print("[case3] FAIL — startup must not emit a WARNING")
        ok = False

    print("\nSMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""sample_turf_profile — measure per-game turf colour from the footage (FINDINGS §28.5 / §OWN-3).

Tags: FINDING·PROPOSITION — Severity: (med) — Priority: P1
SPEC:  docs/data/changes/2026-07-07_session28_adaptive_turf_SPEC.md §1.1
TRIGGER: FINDINGS §28.5 §OWN-1 — a FIXED HSV mask cannot separate neon-lime kit from turf (they are
         ADJACENT in HSV). Owner-recommended replacement (§OWN-3): measure the turf colour per-game and
         build the mask around the measured median so kit auto-excludes.

WHAT THIS DOES (CPU-only, no model, no pod)
──────────────────────────────────────────
1. Decode frames 0-10 of the source video (before players spread — mostly pitch).
2. Sample pixels from field-boundary regions where players rarely stand: the four frame corners + a
   near-touchline band (top + bottom). Regions are FRACTIONAL-coord config constants (not literals).
3. Convert the pooled sample to HSV; compute median H/S/V.
4. Emit `game_turf_profile` JSON: {median_hsv, sample_n, source_video, frames_used, region_spec, ...}.
5. LOUD: log sample size + medians; WARNING when the corner sample is high-variance or bimodal (caught
   crowd / boards / sideline — the profile is untrustworthy). Handled HONESTLY, not emitted silently.

HONEST LIMIT (§SPEC ISSUE med)
──────────────────────────────
Frame corners are NOT guaranteed turf (stands, boards, sideline can intrude). This script REPORTS the
sample variance and sets `variance_flag` when the sample is high-variance or bimodal, rather than
silently emitting a bad median. When the flag fires, the auto-sample is untrustworthy and the eyedropper
variant (§SPEC §2, a later build) is the fallback. The profile JSON always records the flag so a
downstream consumer can refuse an untrustworthy profile.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/sample_turf_profile.py \
        [--video data/test/test_1.mp4] [--out data/experiments/run_armE_local_test/game_turf_profile.json] \
        [--region <corners|touchline_band|all>]  # region is for the deliberate-bad-region C2 test

Author: Claude Code / session 28 / 2026-07-07
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ── UTF-8 stdout on Windows ──────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[2]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("sample_turf_profile")

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG — sampling geometry as FRACTIONAL coords (SPEC §1.1: not literals)
# ══════════════════════════════════════════════════════════════════════════════

FRAMES_START = 0
FRAMES_END   = 10          # inclusive: decode frames 0..10 (11 frames)

# Corner boxes: a square patch in each corner, side = CORNER_FRAC of min(frame_w, frame_h).
CORNER_FRAC  = 0.10

# Near-touchline horizontal bands (top + bottom strips), height = BAND_FRAC of frame_h,
# spanning the middle BAND_X_INSET..(1-BAND_X_INSET) of the width (avoid the corners' overlap only
# incidentally; players rarely stand right against the touchline early in the clip).
BAND_FRAC    = 0.06
BAND_X_INSET = 0.15

# Variance-flag gates (SPEC ISSUE med — flag an untrustworthy corner sample rather than emit silently).
# The turf pool should be tight in Hue and Saturation. Crowd/boards/sideline inflate the spread and/or
# make the Hue distribution bimodal.
HUE_STD_MAX        = 25.0   # circular-ish; turf Hue clusters tightly. > this ⇒ suspicious.
SAT_STD_MAX        = 55.0   # muted turf Sat is fairly tight. > this ⇒ suspicious.
BIMODAL_HUE_FRAC   = 0.25   # if a 2nd Hue peak (≥ this share, ≥ BIMODAL_HUE_SEP from main) exists ⇒ bimodal.
BIMODAL_HUE_SEP    = 20      # OpenCV Hue units between the two peaks to count as a distinct 2nd mode.
MIN_SAMPLE_N       = 5000    # too few pixels ⇒ can't trust the median.

# Region presets (for the deliberate-bad-region C2 test: 'center' samples the pitch centre where players
# stand, i.e. an intentionally worse region to prove the flag can fire).
REGION_PRESETS = ("corners", "touchline_band", "all", "center")


# ══════════════════════════════════════════════════════════════════════════════
# SAMPLING
# ══════════════════════════════════════════════════════════════════════════════

def _corner_boxes(w: int, h: int) -> List[Tuple[int, int, int, int]]:
    s = max(1, int(CORNER_FRAC * min(w, h)))
    return [
        (0, 0, s, s),                 # TL
        (w - s, 0, w, s),             # TR
        (0, h - s, s, h),             # BL
        (w - s, h - s, w, h),         # BR
    ]


def _touchline_band_boxes(w: int, h: int) -> List[Tuple[int, int, int, int]]:
    band_h = max(1, int(BAND_FRAC * h))
    x0 = int(BAND_X_INSET * w)
    x1 = int((1 - BAND_X_INSET) * w)
    return [
        (x0, 0, x1, band_h),              # top touchline band
        (x0, h - band_h, x1, h),          # bottom touchline band
    ]


def _center_box(w: int, h: int) -> List[Tuple[int, int, int, int]]:
    """Deliberately-bad region for the C2 flag test: the pitch centre, where players stand."""
    bw, bh = int(0.25 * w), int(0.25 * h)
    cx, cy = w // 2, h // 2
    return [(cx - bw // 2, cy - bh // 2, cx + bw // 2, cy + bh // 2)]


def _region_boxes(w: int, h: int, region: str) -> Tuple[List[Tuple[int, int, int, int]], Dict]:
    if region == "corners":
        boxes = _corner_boxes(w, h)
    elif region == "touchline_band":
        boxes = _touchline_band_boxes(w, h)
    elif region == "center":
        boxes = _center_box(w, h)
    else:  # "all" — corners + touchline bands (the production default)
        boxes = _corner_boxes(w, h) + _touchline_band_boxes(w, h)
    spec = {
        "region": region,
        "corner_frac": CORNER_FRAC,
        "band_frac": BAND_FRAC,
        "band_x_inset": BAND_X_INSET,
        "boxes_px": [list(b) for b in boxes],
    }
    return boxes, spec


def _collect_pixels(video_path: Path, region: str) -> Tuple[np.ndarray, Dict, int]:
    """Decode frames 0..FRAMES_END, sample HSV pixels from the region boxes. Returns
    (hsv_pixels [N,3] uint8, region_spec, n_frames_used)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", video_path)
        sys.exit(1)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    boxes, spec = _region_boxes(w, h, region)
    log.info("[sample] Video %dx%d | region=%s | %d sample box(es)", w, h, region, len(boxes))

    pooled: List[np.ndarray] = []
    n_frames_used = 0
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi < FRAMES_START:
            continue
        if fi > FRAMES_END:
            break
        for (x0, y0, x1, y1) in boxes:
            patch = frame[y0:y1, x0:x1]
            if patch.size == 0:
                continue
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3)
            pooled.append(hsv)
        n_frames_used += 1
    cap.release()

    if not pooled:
        log.error("[LOUD FAIL] No pixels sampled (empty region boxes?)")
        sys.exit(1)
    pixels = np.concatenate(pooled, axis=0)
    log.info("[sample] Pooled %d pixels across %d frames", len(pixels), n_frames_used)
    return pixels, spec, n_frames_used


# ══════════════════════════════════════════════════════════════════════════════
# VARIANCE / BIMODALITY FLAG (the honest failure-mode handling)
# ══════════════════════════════════════════════════════════════════════════════

def _analyze_variance(hsv_pixels: np.ndarray) -> Dict:
    """Compute spread + bimodality diagnostics and decide whether the sample is trustworthy."""
    H = hsv_pixels[:, 0].astype(np.float64)
    S = hsv_pixels[:, 1].astype(np.float64)
    V = hsv_pixels[:, 2].astype(np.float64)

    hue_std = float(H.std())
    sat_std = float(S.std())
    val_std = float(V.std())

    # Bimodality on Hue: histogram over OpenCV 0-179, find the two tallest well-separated peaks.
    hist = np.bincount(hsv_pixels[:, 0].astype(np.int64), minlength=180).astype(np.float64)
    total = hist.sum()
    main_bin = int(hist.argmax())
    # zero out a window around the main peak, look for a 2nd peak outside BIMODAL_HUE_SEP.
    masked = hist.copy()
    lo = max(0, main_bin - BIMODAL_HUE_SEP)
    hi = min(180, main_bin + BIMODAL_HUE_SEP + 1)
    masked[lo:hi] = 0.0
    second_bin = int(masked.argmax())
    second_share = float(masked[second_bin] / total) if total > 0 else 0.0
    bimodal = second_share >= BIMODAL_HUE_FRAC

    reasons: List[str] = []
    if len(hsv_pixels) < MIN_SAMPLE_N:
        reasons.append(f"sample_n<{MIN_SAMPLE_N}")
    if hue_std > HUE_STD_MAX:
        reasons.append(f"hue_std>{HUE_STD_MAX}")
    if sat_std > SAT_STD_MAX:
        reasons.append(f"sat_std>{SAT_STD_MAX}")
    if bimodal:
        reasons.append(f"bimodal_hue(2nd_peak@{second_bin},share={second_share:.2f})")

    return {
        "hue_std": round(hue_std, 2),
        "sat_std": round(sat_std, 2),
        "val_std": round(val_std, 2),
        "hue_main_peak": main_bin,
        "hue_second_peak": second_bin,
        "hue_second_share": round(second_share, 4),
        "bimodal_hue": bool(bimodal),
        "variance_flag": bool(reasons),
        "variance_reasons": reasons,
    }


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def build_profile(video_path: Path, region: str) -> Dict:
    pixels, region_spec, n_frames = _collect_pixels(video_path, region)

    median_hsv = [int(np.median(pixels[:, c])) for c in range(3)]
    diag = _analyze_variance(pixels)

    log.info("[median] median_hsv (H,S,V) = %s  | sample_n=%d", median_hsv, len(pixels))
    log.info("[spread] hue_std=%.1f sat_std=%.1f val_std=%.1f | bimodal_hue=%s (2nd peak @%d, share=%.2f)",
             diag["hue_std"], diag["sat_std"], diag["val_std"],
             diag["bimodal_hue"], diag["hue_second_peak"], diag["hue_second_share"])
    if diag["variance_flag"]:
        log.warning("[UNTRUSTWORTHY] variance_flag SET — reasons: %s", ", ".join(diag["variance_reasons"]))
        log.warning("[UNTRUSTWORTHY] The corner/band sample likely caught non-turf (crowd/boards/sideline "
                    "or players in-region). The median is NOT trustworthy; eyedropper fallback (SPEC §2) applies.")
    else:
        log.info("[OK] variance_flag clear — sample looks like a tight turf pool; median is trustworthy.")

    profile = {
        "median_hsv": median_hsv,
        "sample_n": int(len(pixels)),
        "source_video": str(video_path).replace("\\", "/"),
        "frames_used": n_frames,
        "frames_range": [FRAMES_START, FRAMES_END],
        "region_spec": region_spec,
        "diagnostics": diag,
        "variance_flag": diag["variance_flag"],
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "HSV proxy per-game turf profile. Trust median_hsv only when variance_flag is false.",
    }
    return profile


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample per-game turf colour profile from footage.")
    ap.add_argument("--video", default=str(_REPO / "data/test/test_1.mp4"),
                    help="source video (default: run_armE_local_test source = data/test/test_1.mp4)")
    ap.add_argument("--out", default=str(_REPO / "data/experiments/run_armE_local_test/game_turf_profile.json"),
                    help="output profile JSON path")
    ap.add_argument("--region", default="all", choices=REGION_PRESETS,
                    help="sample region ('all'=corners+touchline; 'center'=deliberate-bad-region C2 test)")
    args = ap.parse_args()

    video_path = Path(args.video)
    out_path = Path(args.out)
    if not video_path.exists():
        log.error("[LOUD FAIL] Missing source video: %s", video_path)
        sys.exit(1)

    log.info("=" * 72)
    log.info("SAMPLE TURF PROFILE — per-game turf median H/S/V (SPEC §1.1)")
    log.info("  video=%s | region=%s | frames %d-%d", video_path, args.region, FRAMES_START, FRAMES_END)
    log.info("=" * 72)

    profile = build_profile(video_path, args.region)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    log.info("[out] Profile written → %s", out_path)
    log.info("=" * 72)


if __name__ == "__main__":
    main()

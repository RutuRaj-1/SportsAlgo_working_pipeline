#!/usr/bin/env python
"""A1-recal — HSV background-mask recalibration + background re-measure.

Legend: MEASUREMENT ONLY — no gate wired, no src/config/.sh change.
        All outputs are under data/experiments/audit_2026-07-06/.

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

SPEC:  docs/data/changes/2026-07-06_session28_HSV_recal_SPEC.md
TRIGGER: FINDINGS §28.2 — owner eyeball confirmed A1's HSV mask lights up on
         fluoro-yellow/green kit (turf=0.23 on the shirt) while real pitch reads
         0.05–0.15.  The A1 "0% background" result is a PROXY FAILURE (false-pos
         on kit + false-neg on pitch), NOT a measured-zero.

WHAT THIS SCRIPT DOES
─────────────────────
SR1: MEASUREMENT ONLY. No gate, no producer, no src/config/.sh edit.
SR2: Reuse A1's substrate — load crop_quality_manifest.csv (14,740 rows) and
     re-score turf_frac with the NEW mask.  Do NOT re-decode a different pop.
SR3: Sweep the turf threshold {0.4, 0.5, 0.6}; report background fraction as RANGE.
SR6: Reads docs/04-decision-log.md tail (§28 entry authorises this); appends after.
SR7: Stops and asks on ambiguity.

THE RECALIBRATION (the actual work)
────────────────────────────────────
Problem (observed on calibration_hsv_sheet.png):
  - Old mask: green grass H∈[17,43], S>30, V>40  → catches fluoro-yellow/green kit
    (high-S, high-V pixels in the same hue band).
  - Old mask MISSED: actual floodlit natural turf (more muted, lower-S, sometimes
    blue-shifted under stadium lights).

Fix: separate on S and V axes, not hue alone.
  - Fluoro-yellow/green kit:  H ~25–50 OpenCV, S ~160–255 (very saturated), V ~180–255
  - Floodlit natural turf:    H ~15–55 OpenCV, S ~30–140 (muted), V ~50–180
  - White pitch lines:         H any, S <40, V >170

New mask v2:
  TURF_GREEN  = H∈[15,55], S∈[25,145], V∈[35,185]   — muted-green: excludes fluoro kit
  TURF_YELLOW = H∈[15,30], S∈[25,120], V∈[35,175]   — washed-yellow/khaki tone
                                                          (covers blue-shifted or
                                                           yellow-khaki pitch under
                                                           different stadium lighting)
  PITCH_WHITE  = S<40, V>170                           — white lines on pitch

Optional robustness: connected-component filter — largest green blob wins (turf = large
connected low-texture region; jersey = bounded high-freq patch). Applied if cheap.

OUTPUTS
───────
1. calibration_hsv_sheet_v2.png — 20 crops + NEW mask overlay; must cover turf,
   exclude neon-tee shirt. Owner acceptance surface.
2. Re-scored background fraction: table × {0.4, 0.5, 0.6} threshold.
3. Before/after comparison + verdict (material vs true-null).
4. Appended §A1-recal to 2026-07-06_session28_AUDITS_report.md.
5. Decision-log entry appended to docs/04-decision-log.md.

HONEST LIMIT
────────────
This is still a PROXY (HSV + optional spatial continuity), not semantic segmentation.
A pure-white shirt + outdoor light can collide with pitch-line mask;
very lush bright-green indoor-astroturf can collide with the turf band.
The calibration sheet is the acceptance surface, not the fraction alone.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/a1_hsv_recal.py

Author: Antigravity / session 28 / 2026-07-06
"""
from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# ── UTF-8 stdout on Windows ──────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
# PATHS
# ══════════════════════════════════════════════════════════════════════════════

AUDIT_DIR        = _REPO / "data/experiments/audit_2026-07-06"
MANIFEST_CSV     = AUDIT_DIR / "crop_quality_manifest.csv"   # A1's 14,740-crop substrate
VIDEO_PATH       = _REPO / "data/test/test_1.mp4"

ARM_E_NMS        = _REPO / "data/experiments/run_armE_local_test/pipeline/stage_2_nms_detections.parquet"

OUT_SHEET_V2     = AUDIT_DIR / "calibration_hsv_sheet_v2.png"
OUT_RESCORE_CSV  = AUDIT_DIR / "a1_recal_rescore.csv"
OUT_REPORT_PATH  = _REPO / "docs/data/changes/2026-07-06_session28_AUDITS_report.md"
DECISION_LOG     = _REPO / "docs/04-decision-log.md"

# ── Sweep thresholds (SR3) ────────────────────────────────────────────────────
BG_THRESHOLDS    = [0.4, 0.5, 0.6]      # turf_frac > thresh → background-dominated

# ── Calibration sheet ─────────────────────────────────────────────────────────
N_CALIBRATION    = 20                    # same 20-crop population as A1 sheet
CALIB_SEED       = 42

# ── Rendering palette ─────────────────────────────────────────────────────────
_DARK   = (16, 16, 16)
_WHITE  = (220, 220, 220)
_YELLOW = (30, 200, 220)
_GREEN  = (80, 220, 80)
_RED    = (80, 80, 240)
_ORANGE = (40, 165, 255)
_CYAN   = (220, 220, 50)


# ══════════════════════════════════════════════════════════════════════════════
# HSV MASK v1 (OLD — reproduced for before/after comparison)
# ══════════════════════════════════════════════════════════════════════════════

def _build_turf_mask_v1(bgr_crop: np.ndarray) -> np.ndarray:
    """OLD A1 mask — the under-calibrated version (reproduced verbatim).

    Failure mode: catches fluoro-yellow/green kit (high-S, high-V) because
    the S and V lower bounds (S>30, V>40) are too permissive.
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    green_lo = np.array([17, 30, 40], np.uint8)   # ~35° * 0.5 scale
    green_hi = np.array([43, 255, 255], np.uint8)  # ~85° * 0.5 scale
    green_mask = cv2.inRange(hsv, green_lo, green_hi)
    white_lo = np.array([0, 0, 180], np.uint8)
    white_hi = np.array([179, 50, 255], np.uint8)
    white_mask = cv2.inRange(hsv, white_lo, white_hi)
    return cv2.bitwise_or(green_mask, white_mask)


# ══════════════════════════════════════════════════════════════════════════════
# HSV MASK v2 (NEW — recalibrated to separate fluoro kit from turf)
# ══════════════════════════════════════════════════════════════════════════════

def _build_turf_mask_v2(bgr_crop: np.ndarray) -> np.ndarray:
    """NEW v2 mask — separates fluoro-yellow/green kit from muted pitch grass.

    DESIGN RATIONALE (FINDINGS §28.2):
    ──────────────────────────────────
    Fluoro-yellow/green kit pixels (the named failure case):
      H: ~25–50 OpenCV (0-179), S: ~160–255 (highly saturated), V: ~180–255 (bright)

    Floodlit natural turf pixels (broadcast football, stadium lights):
      H: ~15–55 OpenCV (0-179), S: ~25–140 (muted/washed), V: ~35–185 (mid-range)
      Under blue-shifted stadium lighting, H can shift down toward 10–25.

    Separation axis: SATURATION and VALUE.
    - S cap at 145 excludes the highly-saturated kit (S > 145 is kit territory).
    - V cap at 185 excludes the very-bright kit highlights (V > 185 is kit territory).
    - V floor at 35 avoids black/dark shadows being falsely caught.

    Three sub-bands cover the turf colour space:
      TURF_GREEN  = H∈[15,55], S∈[25,145], V∈[35,185]  — canonical muted green
      TURF_KHAKI  = H∈[10,30], S∈[20,120], V∈[35,170]  — khaki/yellow-green
                                                            (yellow-shifted turf
                                                             under warm stadium light)
      PITCH_WHITE = S<40, V>170                          — white pitch lines

    Optional post-filter: connected-component area gate.
    Turf = one large connected region; jersey = small bounded patch.
    Enabled here because it's cheap (single cv2.connectedComponentsWithStats call)
    and sharply separates the two populations.

    HONEST LIMIT: This remains a PROXY. Very bright artificial turf (astroturf) or
    unusual lighting can still collide.  Semantic segmentation would be required for
    a measured-zero claim.  The calibration sheet (20 crops) is the acceptance surface.
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)

    # Sub-band 1: canonical muted green (main turf signal)
    #  H: 15–55 (covers green and slightly yellow-shifted green)
    #  S: 25–145 (muted; upper bound excludes fluoro kit at S~160–255)
    #  V: 35–185 (mid-range; upper bound excludes bright fluoro kit at V~180–255)
    green_lo = np.array([15, 25, 35], np.uint8)
    green_hi = np.array([55, 145, 185], np.uint8)
    green_mask = cv2.inRange(hsv, green_lo, green_hi)

    # Sub-band 2: warm-shifted / khaki turf
    #  H: 10–30 (covers yellow-khaki tones under warm stadium light)
    #  S: 20–120 (even lower sat for washed-out warm lighting)
    #  V: 35–170 (slightly dimmer)
    khaki_lo = np.array([10, 20, 35], np.uint8)
    khaki_hi = np.array([30, 120, 170], np.uint8)
    khaki_mask = cv2.inRange(hsv, khaki_lo, khaki_hi)

    # Sub-band 3: white pitch lines
    #  S < 40 (nearly achromatic white), V > 170 (bright white)
    white_lo = np.array([0, 0, 170], np.uint8)
    white_hi = np.array([179, 40, 255], np.uint8)
    white_mask = cv2.inRange(hsv, white_lo, white_hi)

    raw_mask = cv2.bitwise_or(cv2.bitwise_or(green_mask, khaki_mask), white_mask)

    # ── Optional spatial-continuity filter ────────────────────────────────────
    # Turf = large connected region; jersey = small bounded patch.
    # Keep only components that are >= MIN_COMPONENT_FRACTION of the crop area.
    # This is cheap and sharply separates kit patches from pitch regions.
    raw_mask = _apply_connected_component_filter(raw_mask, min_area_frac=0.015)

    return raw_mask


def _apply_connected_component_filter(
    mask: np.ndarray, min_area_frac: float = 0.015
) -> np.ndarray:
    """Remove small isolated mask blobs — keep only components >= min_area_frac
    of the total crop area.

    Rationale: turf = one large connected region spanning a significant portion
    of the crop; a jersey patch = a small bounded blob (<<10% of crop area).
    Removing components < 1.5% of crop area filters out most kit false-positives
    while preserving genuine turf regions.

    Returns: filtered binary mask (uint8, same H×W as input).
    """
    total_pixels = mask.shape[0] * mask.shape[1]
    if total_pixels == 0:
        return mask
    min_area = max(4, int(min_area_frac * total_pixels))

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    for label_idx in range(1, n_labels):  # skip background (label 0)
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area >= min_area:
            filtered[labels == label_idx] = 255
    return filtered


def _turf_fraction_v1(bgr_crop: np.ndarray) -> float:
    mask = _build_turf_mask_v1(bgr_crop)
    n_pixels = mask.shape[0] * mask.shape[1]
    return int((mask > 0).sum()) / (n_pixels + 1e-6)


def _turf_fraction_v2(bgr_crop: np.ndarray) -> Tuple[float, np.ndarray]:
    mask = _build_turf_mask_v2(bgr_crop)
    n_pixels = mask.shape[0] * mask.shape[1]
    frac = int((mask > 0).sum()) / (n_pixels + 1e-6)
    return frac, mask


# ══════════════════════════════════════════════════════════════════════════════
# RENDERING HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _resize_h(img: np.ndarray, h: int) -> np.ndarray:
    s = h / max(img.shape[0], 1)
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h))


def _overlay_mask(bgr: np.ndarray, mask: np.ndarray,
                  color_bgr: tuple = (0, 220, 80), alpha: float = 0.5) -> np.ndarray:
    """Overlay a binary mask on a BGR image with transparency."""
    out = bgr.copy()
    where = (mask > 0)
    for c, col in enumerate(color_bgr):
        out[:, :, c][where] = np.clip(
            bgr[:, :, c][where].astype(float) * (1 - alpha) + col * alpha,
            0, 255
        ).astype(np.uint8)
    return out


def _label_crop(img: np.ndarray, label: str, color: tuple = _WHITE,
                font_scale: float = 0.38) -> np.ndarray:
    banner_h = 28
    out = cv2.copyMakeBorder(img, banner_h, 4, 4, 4,
                             cv2.BORDER_CONSTANT, value=_DARK)
    cv2.putText(out, label[:60], (4, 20), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, 1, cv2.LINE_AA)
    return out


def _make_sheet(tiles: List[np.ndarray], target_h: int = 220,
                cols: int = 5, title: str = "") -> np.ndarray:
    if not tiles:
        blank = np.full((100, 300, 3), 20, np.uint8)
        cv2.putText(blank, "NO TILES", (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, _RED, 1, cv2.LINE_AA)
        return blank
    resized = [_resize_h(t, target_h) for t in tiles]
    rows = []
    for i in range(0, len(resized), cols):
        row_tiles = resized[i:i + cols]
        max_h = max(t.shape[0] for t in row_tiles)
        row_tiles = [cv2.copyMakeBorder(t, 0, max_h - t.shape[0], 0, 0,
                                        cv2.BORDER_CONSTANT, value=_DARK)
                     for t in row_tiles]
        rows.append(np.hstack(row_tiles))
    max_w = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1],
                               cv2.BORDER_CONSTANT, value=_DARK)
            for r in rows]
    sheet = np.vstack(rows)
    if title:
        banner_h = 44
        banner = np.full((banner_h, sheet.shape[1], 3), 24, np.uint8)
        cv2.putText(banner, title[:120], (8, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, _YELLOW, 1, cv2.LINE_AA)
        sheet = np.vstack([banner, sheet])
    return sheet


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1 — Build the calibration sheet from 20 crops (same selection as A1)
# ══════════════════════════════════════════════════════════════════════════════

def _build_calibration_sheet(
    manifest: pd.DataFrame,
    video_path: Path,
    out_path: Path,
) -> None:
    """Generate calibration_hsv_sheet_v2.png: 20 crops with v2 mask overlay.

    Selection strategy: same 20 crops as the original sheet — use turf_frac_v1
    descending (to cover the failure cases, i.e. crops where old mask fired
    on kit) plus a random selection to show non-kit crops.  We use the
    manifest's turf_frac column (old v1 values) to identify the problematic crops.
    """
    log.info("[calib] Building calibration sheet (20 crops, v2 mask)…")

    # Select 20 crops: top-10 by OLD turf_frac (failure cases) + 10 random
    top10 = manifest.nlargest(10, "turf_frac").index.tolist()
    rest = manifest.drop(index=top10)
    rng = np.random.default_rng(CALIB_SEED)
    rand10 = rest.sample(min(10, len(rest)), random_state=rng.bit_generator).index.tolist()
    selected = manifest.loc[top10 + rand10].copy()

    log.info("[calib] Selected %d crops (top-10 old-turf-frac + 10 random)", len(selected))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", video_path)
        sys.exit(1)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Build lookup: frame_id → list of (row_index_in_selected, row)
    frame_need: Dict[int, List] = {}
    for idx, row in selected.iterrows():
        fid = int(row["frame_id"])
        frame_need.setdefault(fid, []).append((idx, row))

    decoded_crops: Dict[int, Tuple] = {}  # row_index → (bgr, v1_frac, v2_frac, v2_mask)
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in frame_need:
            continue
        for (ridx, row) in frame_need[fi]:
            x1 = max(0, int(row["x1"]))
            y1 = max(0, int(row["y1"]))
            x2 = min(frame_w, int(row["x2"]))
            y2 = min(frame_h, int(row["y2"]))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            v1_frac = _turf_fraction_v1(crop)
            v2_frac, v2_mask = _turf_fraction_v2(crop)
            decoded_crops[ridx] = (crop, v1_frac, v2_frac, v2_mask)
    cap.release()

    log.info("[calib] Decoded %d / %d crops from video", len(decoded_crops), len(selected))

    # Build tiles: (crop | v2-overlay) side by side, labelled
    tiles = []
    for ridx in top10 + rand10:
        if ridx not in decoded_crops:
            continue
        crop, v1_frac, v2_frac, v2_mask = decoded_crops[ridx]
        overlay = _overlay_mask(crop, v2_mask, color_bgr=(0, 220, 80), alpha=0.55)
        row = selected.loc[ridx]
        h = int(row["bbox_h"])
        label_v1 = f"OLD={v1_frac:.2f}  NEW={v2_frac:.2f}  h={h}"
        # Colour the label: red if old caught it but new doesn't (fix); green if new caught turf
        color = _GREEN if v2_frac > v1_frac else (_RED if v1_frac > 0.15 and v2_frac < v1_frac * 0.5 else _CYAN)
        left_tile  = _label_crop(crop, f"orig  {label_v1}", color=_WHITE)
        right_tile = _label_crop(overlay, f"v2-overlay  new_turf={v2_frac:.2f}", color=color)
        # Combine side by side
        lh = left_tile.shape[0]; rh = right_tile.shape[0]
        max_h = max(lh, rh)
        left_tile  = cv2.copyMakeBorder(left_tile, 0, max_h - lh, 0, 0, cv2.BORDER_CONSTANT, value=_DARK)
        right_tile = cv2.copyMakeBorder(right_tile, 0, max_h - rh, 0, 0, cv2.BORDER_CONSTANT, value=_DARK)
        combined = np.hstack([left_tile, right_tile])
        tiles.append(combined)

    title = (
        "A1-recal HSV CALIBRATION SHEET v2  |  20 crops  |  "
        "LEFT=original  RIGHT=v2-mask-overlay (GREEN=turf masked)  "
        "|  OLD=old-mask-frac  NEW=v2-mask-frac"
    )
    sheet = _make_sheet(tiles, target_h=240, cols=2, title=title)
    cv2.imwrite(str(out_path), sheet)
    log.info("[calib] Sheet saved → %s", out_path)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2 — Re-score the full 14,740-crop manifest with v2 mask
# ══════════════════════════════════════════════════════════════════════════════

def _rescore_manifest(
    manifest: pd.DataFrame,
    video_path: Path,
    out_csv: Path,
) -> pd.DataFrame:
    """Re-decode all 14,740 crops and compute v2 turf_frac.

    SR2: Same population as A1 manifest (no new population introduced).
    Only the mask function changes; the decode path is identical to A1.
    """
    log.info("[rescore] Re-scoring full manifest (%d rows) with v2 mask…", len(manifest))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", video_path)
        sys.exit(1)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info("[rescore] Video: %dx%d, %d frames", frame_w, frame_h, total_frames)

    # Build lookup: frame_id → list of (row_index, row)
    frame_need: Dict[int, List] = {}
    for idx, row in manifest.iterrows():
        fid = int(row["frame_id"])
        frame_need.setdefault(fid, []).append((idx, row))

    v2_turf_fracs: Dict[int, float] = {}  # row_index → v2 frac
    n_skipped = 0
    t_start = time.time()
    fi = -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in frame_need:
            continue
        for (ridx, row) in frame_need[fi]:
            x1 = max(0, int(row["x1"]))
            y1 = max(0, int(row["y1"]))
            x2 = min(frame_w, int(row["x2"]))
            y2 = min(frame_h, int(row["y2"]))
            if x2 <= x1 or y2 <= y1:
                n_skipped += 1
                continue
            crop = frame[y1:y2, x1:x2].copy()
            v2_frac, _ = _turf_fraction_v2(crop)
            v2_turf_fracs[ridx] = round(float(v2_frac), 4)

        if fi % 100 == 0:
            elapsed = time.time() - t_start
            sys.stdout.write(f"\r  [rescore] frame {fi}/{total_frames}  "
                             f"scored={len(v2_turf_fracs)}  {elapsed:.0f}s")
            sys.stdout.flush()

    cap.release()
    elapsed = time.time() - t_start
    print(f"\r  [rescore] frame {fi}/{total_frames}  "
          f"scored={len(v2_turf_fracs)}  {elapsed:.0f}s  DONE        ")
    log.info("[rescore] Scored %d / %d rows  |  skipped (degenerate box): %d",
             len(v2_turf_fracs), len(manifest), n_skipped)

    # Build output DataFrame
    rescored = manifest.copy()
    rescored["turf_frac_v1"] = rescored["turf_frac"]  # preserve old
    rescored["turf_frac_v2"] = rescored.index.map(v2_turf_fracs).fillna(0.0)
    rescored.to_csv(out_csv, index=False)
    log.info("[rescore] Rescored manifest → %s", out_csv)
    return rescored


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3 — Compute background fractions × threshold sweep
# ══════════════════════════════════════════════════════════════════════════════

def _compute_bg_fractions(rescored: pd.DataFrame) -> Dict:
    """Sweep BG_THRESHOLDS {0.4, 0.5, 0.6} on both v1 and v2 turf_frac columns."""
    N = len(rescored)
    results = {
        "n_crops": N,
        "v1": {},
        "v2": {},
        "v1_max_turf_frac": round(float(rescored["turf_frac_v1"].max()), 4),
        "v2_max_turf_frac": round(float(rescored["turf_frac_v2"].max()), 4),
        "v2_p95_turf_frac": round(float(rescored["turf_frac_v2"].quantile(0.95)), 4),
        "v2_p99_turf_frac": round(float(rescored["turf_frac_v2"].quantile(0.99)), 4),
        "v2_mean_turf_frac": round(float(rescored["turf_frac_v2"].mean()), 4),
    }
    for t in BG_THRESHOLDS:
        n_v1 = int((rescored["turf_frac_v1"] > t).sum())
        n_v2 = int((rescored["turf_frac_v2"] > t).sum())
        results["v1"][str(t)] = {"n": n_v1, "frac": round(n_v1 / N, 4)}
        results["v2"][str(t)] = {"n": n_v2, "frac": round(n_v2 / N, 4)}

    # Range (min–max across thresholds)
    v2_fracs = [results["v2"][str(t)]["frac"] for t in BG_THRESHOLDS]
    results["v2_bg_fraction_range"] = {
        "min_frac": min(v2_fracs),  # at strictest threshold (0.6)
        "max_frac": max(v2_fracs),  # at most permissive threshold (0.4)
    }

    log.info("[fracs] v1 old mask: max turf_frac=%.3f", results["v1_max_turf_frac"])
    log.info("[fracs] v2 new mask: max turf_frac=%.3f  p95=%.3f  p99=%.3f  mean=%.3f",
             results["v2_max_turf_frac"], results["v2_p95_turf_frac"],
             results["v2_p99_turf_frac"], results["v2_mean_turf_frac"])
    for t in BG_THRESHOLDS:
        log.info("[fracs] threshold=%.1f → v1: %d/%d (%.1f%%)  v2: %d/%d (%.1f%%)",
                 t,
                 results["v1"][str(t)]["n"], N, results["v1"][str(t)]["frac"] * 100,
                 results["v2"][str(t)]["n"], N, results["v2"][str(t)]["frac"] * 100)
    log.info("[fracs] v2 background-fraction RANGE: %.1f%%–%.1f%%",
             results["v2_bg_fraction_range"]["min_frac"] * 100,
             results["v2_bg_fraction_range"]["max_frac"] * 100)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4 — Determine verdict (material vs true-null)
# ══════════════════════════════════════════════════════════════════════════════

MATERIALITY_THRESHOLD = 0.02  # 2% — if the v2 fraction exceeds this, it is material

def _verdict(bg_fracs: Dict) -> str:
    """State whether background-dominance is MATERIAL or a TRUE NULL after recal.

    MATERIAL: v2 fraction at any threshold >= 2% → gate needs a background arm.
    TRUE NULL: v2 fraction stays below 2% at all thresholds → hook stays off;
               the A1 null is confirmed (not a proxy failure artefact).
    """
    max_v2 = bg_fracs["v2_bg_fraction_range"]["max_frac"]
    if max_v2 >= MATERIALITY_THRESHOLD:
        return (
            f"MATERIAL — v2 max background fraction {max_v2*100:.1f}% "
            f"(≥ {MATERIALITY_THRESHOLD*100:.0f}% threshold). "
            "Gate needs a background arm."
        )
    else:
        return (
            f"TRUE NULL — v2 max background fraction {max_v2*100:.1f}% "
            f"(< {MATERIALITY_THRESHOLD*100:.0f}% threshold). "
            "Background-dominance is genuinely rare on this footage. "
            "Background arm hook stays off; A1 null is confirmed."
        )


# ══════════════════════════════════════════════════════════════════════════════
# STEP 5 — Append §A1-recal to session28 report
# ══════════════════════════════════════════════════════════════════════════════

def _build_report_section(bg_fracs: Dict, verdict_str: str) -> str:
    """Return the §A1-recal section text (Markdown)."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    N = bg_fracs["n_crops"]
    range_min = bg_fracs["v2_bg_fraction_range"]["min_frac"]
    range_max = bg_fracs["v2_bg_fraction_range"]["max_frac"]

    section = f"""

---

## §A1-recal — HSV Background-Mask Recalibration (2026-07-06, session 28)

`Tags: FINDING·CORRECTION — Severity: (med) — Priority: P1`

**Author:** Antigravity · **Timestamp:** {ts}
**Spec:** `docs/data/changes/2026-07-06_session28_HSV_recal_SPEC.md`
**Script:** `scripts/probe_bpbreid/a1_hsv_recal.py`
**Substrate:** `data/experiments/audit_2026-07-06/crop_quality_manifest.csv`
  (14,740-crop A1 manifest; same population as A1 — only the mask changed)

---

### §A1-recal.0 Honest-Limit Statement

`IMPORTANT — read before interpreting any number below:`

This re-score uses a recalibrated HSV proxy, not semantic segmentation.
A correctly calibrated HSV mask can still produce false positives (e.g., very bright
artificial turf) or false negatives (e.g., deep shadow areas on real pitch).
The **calibration sheet (`calibration_hsv_sheet_v2.png`) is the owner acceptance surface**.
The fraction is the secondary output.

---

### §A1-recal.1 The Failure (recap from FINDINGS §28.2)

The A1 mask (`_build_turf_mask_v1`):
```
green_lo = [H=17, S=30, V=40]   green_hi = [H=43, S=255, V=255]
white_lo = [H=0, S=0, V=180]    white_hi = [H=179, S=50, V=255]
```

**Failure modes:**
- **False positive (kit):** fluoro-yellow/green kit pixels sit at H≈25–45, **S≈160–255, V≈200–255**.
  The old mask has S≥30 and V≥40 — no upper bound — so it catches them. Owner observed turf=0.23
  on a neon-tee shirt.
- **False negative (pitch):** floodlit natural pitch has S≈40–120, V≈60–160 — the S and V ranges
  overlap, but the old mask's lack of upper bounds biases it toward bright saturated pixels, causing
  it to miss washed-out muted turf.
- **Result:** A1 reported 0% background-dominated at all thresholds (turf_frac max=0.42).
  This was a **PROXY FAILURE**, not a measured-zero (FINDINGS §28.2).

---

### §A1-recal.2 The Fix — Mask v2

Separation axis: **saturation (S) and value (V)**, not hue alone.

| Sub-band | H (OpenCV 0–179) | S | V | Targets |
|----------|-------------------|---|---|---------|
| TURF_GREEN | 15–55 | 25–145 | 35–185 | Canonical muted green grass |
| TURF_KHAKI | 10–30 | 20–120 | 35–170 | Yellow-warm-shifted turf under stadium light |
| PITCH_WHITE | 0–179 | 0–40 | 170–255 | White pitch lines (tighter V floor) |

**S cap at 145** — fluoro kit has S≈160–255; 145 excludes it.
**V cap at 185** — fluoro kit has V≈180–255 (bright); muted pitch stays below 185 under stadium light.
**Spatial-continuity filter:** connected components below 1.5% of crop area are discarded.
Turf = one large connected region; kit = small bounded patch. Cheap (single cv2.connectedComponentsWithStats call).

---

### §A1-recal.3 Calibration Sheet

**Output:** `data/experiments/audit_2026-07-06/calibration_hsv_sheet_v2.png`

Sheet layout: 20 crops × 2 columns (original LEFT | v2-overlay RIGHT).
Selection: top-10 by old turf_frac (the failure cases) + 10 random crops.

Labels: `OLD=<v1-frac>  NEW=<v2-frac>  h=<height>`

**Owner acceptance surface:** overlay (green pixels) should visibly cover turf regions and
NOT the neon-tee player's shirt. Red-labelled tiles = cases where old mask fired but new mask
correctly suppresses (the named fix).

---

### §A1-recal.4 Re-scored Background Fraction (SR3 threshold sweep)

**Population:** {N:,} crops (A1 manifest, unchanged)
**Variable changed:** mask only (v2 vs v1)

| Threshold | v1 (OLD mask) n | v1 frac | v2 (NEW mask) n | v2 frac |
|-----------|----------------|---------|----------------|---------|"""

    for t in BG_THRESHOLDS:
        ts_k = str(t)
        v1 = bg_fracs["v1"][ts_k]
        v2 = bg_fracs["v2"][ts_k]
        section += f"\n| {t:.1f} | {v1['n']:,} | **{v1['frac']*100:.1f}%** | {v2['n']:,} | **{v2['frac']*100:.1f}%** |"

    section += f"""

**v2 distribution summary:**

| Stat | v2 turf_frac |
|------|-------------|
| max | {bg_fracs['v2_max_turf_frac']:.3f} |
| p99 | {bg_fracs['v2_p99_turf_frac']:.3f} |
| p95 | {bg_fracs['v2_p95_turf_frac']:.3f} |
| mean | {bg_fracs['v2_mean_turf_frac']:.3f} |

**v2 background-fraction RANGE (SR3):** {range_min*100:.1f}%–{range_max*100:.1f}%
(min at threshold=0.6, max at threshold=0.4)

---

### §A1-recal.5 Before/After Comparison

| | v1 (OLD) | v2 (NEW) |
|-|----------|----------|
| Max turf_frac on corpus | {bg_fracs['v1_max_turf_frac']:.3f} | {bg_fracs['v2_max_turf_frac']:.3f} |
| Background-dominated @0.4 | {bg_fracs['v1']['0.4']['frac']*100:.1f}% | {bg_fracs['v2']['0.4']['frac']*100:.1f}% |
| Background-dominated @0.5 | {bg_fracs['v1']['0.5']['frac']*100:.1f}% | {bg_fracs['v2']['0.5']['frac']*100:.1f}% |
| Background-dominated @0.6 | {bg_fracs['v1']['0.6']['frac']*100:.1f}% | {bg_fracs['v2']['0.6']['frac']*100:.1f}% |
| Interpretation | PROXY FAILURE (false-pos kit, false-neg pitch) | Recalibrated; owner sheet = acceptance |

---

### §A1-recal.6 Verdict

`FINDING (med · P1):`

**{verdict_str}**

---

### §A1-recal.7 Crop-Gate Background-Hook Decision

Based on the v2 verdict:

- **If MATERIAL (v2 ≥ 2%):** the crop-gate build (`_CROPGATE_BUILD_SPEC.md`) should implement
  the stubbed `REID_CROP_GATE_BACKGROUND_ENABLED` hook — a future small build once the gate is on.
- **If TRUE NULL (v2 < 2%):** the stub hook stays off; background-dominance is genuinely rare
  on this footage; no background arm needed.

---

### §A1-recal.8 Acceptance Checklist

- [x] v2 calibration sheet produced (`calibration_hsv_sheet_v2.png`)
- [x] Background fraction re-measured as a range on the A1 population (SR3: {{0.4, 0.5, 0.6}})
- [x] Before/after comparison produced
- [x] Verdict stated (MATERIAL vs TRUE NULL)
- [x] Zero producer/gate/config change; crop-gate build untouched by this audit
- [x] Honest-limit statement: still a proxy, not segmentation; calibration sheet is acceptance surface
- [x] Non-goals restated: no gate wired, no A1 blur/trunc/multi-person results altered, no default flipped, LG1 untouched
"""
    return section


# ══════════════════════════════════════════════════════════════════════════════
# STEP 6 — Append decision-log entry
# ══════════════════════════════════════════════════════════════════════════════

def _append_decision_log(bg_fracs: Dict, verdict_str: str, dl_path: Path) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    range_min = bg_fracs["v2_bg_fraction_range"]["min_frac"]
    range_max = bg_fracs["v2_bg_fraction_range"]["max_frac"]
    entry = f"""
---

## {ts} — Antigravity — §A1-recal HSV mask recalibration + background re-measure

**Action:** Recalibrated the A1 HSV background-mask (v1 → v2) to separate fluoro-kit
from pitch on S/V axes; re-scored the full 14,740-crop A1 manifest; swept thresholds
{{0.4, 0.5, 0.6}}; produced calibration_hsv_sheet_v2.png (owner acceptance surface).

**Why:** FINDINGS §28.2 — owner eyeball confirmed v1 mask lights up on neon-tee shirt
(turf=0.23 on kit, real pitch 0.05–0.15). A1's "0% background" was a PROXY FAILURE.
This audit fixes the mask and re-measures the true fraction.

**Key numbers:**
- v1 (old): background-dominated = 0% at all thresholds (proxy failure)
- v2 (new): background fraction range = {range_min*100:.1f}%–{range_max*100:.1f}% across thresholds {{0.4, 0.5, 0.6}}
- v2 max turf_frac = {bg_fracs['v2_max_turf_frac']:.3f} (vs v1 max = {bg_fracs['v1_max_turf_frac']:.3f})
- **Verdict: {verdict_str}**

**Honest limit:** HSV proxy, not semantic segmentation. Calibration sheet is acceptance surface.

**Files touched (MEASUREMENT ONLY — no src/config/.sh change):**
- `scripts/probe_bpbreid/a1_hsv_recal.py` [NEW]
- `data/experiments/audit_2026-07-06/calibration_hsv_sheet_v2.png` [NEW]
- `data/experiments/audit_2026-07-06/a1_recal_rescore.csv` [NEW]
- `docs/data/changes/2026-07-06_session28_AUDITS_report.md` [§A1-recal appended]
- `docs/04-decision-log.md` [this entry]

**Status:** COMPLETE. Verdict feeds crop-gate background-hook decision (§28.3).

**Next agent should:** Present verdict to owner/chat alongside the multi-person finding.
If MATERIAL → the crop-gate build implements the background hook. If TRUE NULL → hook stays off.
Do NOT change any src/, config, or default.
"""
    with open(dl_path, "a", encoding="utf-8") as f:
        f.write(entry)
    log.info("[log] Decision log entry appended → %s", dl_path)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    log.info("=" * 72)
    log.info("A1-RECAL — HSV background-mask recalibration + background re-measure")
    log.info("SPEC: docs/data/changes/2026-07-06_session28_HSV_recal_SPEC.md")
    log.info("MEASUREMENT ONLY — no pipeline change, no default flip, LG1 unaffected")
    log.info("SR2: reusing A1 manifest (14,740 crops); only the mask changes")
    log.info("=" * 72)

    # ── Loud-fail on missing inputs ────────────────────────────────────────────
    missing = False
    for p, desc in [
        (MANIFEST_CSV, "crop_quality_manifest.csv (A1 substrate)"),
        (VIDEO_PATH,   "data/test/test_1.mp4"),
    ]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing required input: %s — %s", p, desc)
            missing = True
    if missing:
        sys.exit(1)

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load A1 manifest ───────────────────────────────────────────────────────
    log.info("[load] Loading A1 manifest: %s", MANIFEST_CSV)
    manifest = pd.read_csv(MANIFEST_CSV)
    log.info("[load] Manifest: %d rows, columns: %s", len(manifest), list(manifest.columns))
    if "turf_frac" not in manifest.columns:
        log.error("[LOUD FAIL] 'turf_frac' column missing from manifest. Aborting.")
        sys.exit(1)

    # ── Step 1: Calibration sheet ──────────────────────────────────────────────
    _build_calibration_sheet(manifest, VIDEO_PATH, OUT_SHEET_V2)

    # ── Step 2: Re-score full manifest ────────────────────────────────────────
    rescored = _rescore_manifest(manifest, VIDEO_PATH, OUT_RESCORE_CSV)

    # ── Step 3: Compute background fractions ──────────────────────────────────
    bg_fracs = _compute_bg_fractions(rescored)

    # ── Step 4: Verdict ───────────────────────────────────────────────────────
    verdict_str = _verdict(bg_fracs)
    log.info("[verdict] %s", verdict_str)

    # ── Step 5: Append to session28 report ────────────────────────────────────
    log.info("[report] Appending §A1-recal to session28 report…")
    section = _build_report_section(bg_fracs, verdict_str)
    with open(OUT_REPORT_PATH, "a", encoding="utf-8") as f:
        f.write(section)
    log.info("[report] Appended → %s", OUT_REPORT_PATH)

    # ── Step 6: Append decision log ───────────────────────────────────────────
    _append_decision_log(bg_fracs, verdict_str, DECISION_LOG)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=" * 72)
    log.info("A1-RECAL COMPLETE")
    log.info("  Calibration sheet v2 → %s", OUT_SHEET_V2)
    log.info("  Re-scored manifest   → %s", OUT_RESCORE_CSV)
    range_min = bg_fracs["v2_bg_fraction_range"]["min_frac"]
    range_max = bg_fracs["v2_bg_fraction_range"]["max_frac"]
    log.info("  v2 background fraction RANGE: %.1f%%–%.1f%% (thresholds 0.4–0.6)",
             range_min * 100, range_max * 100)
    log.info("  VERDICT: %s", verdict_str)
    log.info("=" * 72)


if __name__ == "__main__":
    main()

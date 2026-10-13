#!/usr/bin/env python
"""A1 — Crop-quality audit of production embed inputs (arm-E / run_armE_local_test).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

SPEC:  docs/data/changes/2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md  §2
DISPATCH: session-28 prompt / docs/04-decision-log.md tail (2026-07-06 entry)

WHAT THIS SCRIPT DOES
─────────────────────
Primary substrate:
  - Stage-2b embeddings on run_armE_local_test (embed_valid=True rows only,
    i.e. rows that passed the REID_MIN_BBOX_H=96 gate).  N=13,418.
  - Reconstruct crops by decoding data/test/test_1.mp4 at the original
    (frame_id, x1..y2) box — same crop path Stage-2b uses
    (full-res frame, pre-resize box, no padding).
  - If full-population decode is feasible (1500 frames, ≤13k crops): do it.
    Otherwise: stratified sample ≥2,000 crops, uniform over frames.

Secondary substrate (reported SEPARATELY, never pooled):
  - Tail/head member crops of the 51 labelled eligible pairs in E
    (g1_rescope_harness.py mapping, run_g1_accept_c2_ON lineage).

Classifiers (ALL thresholds SWEPT, never a single cut):
  1. blur        — Laplacian variance; sweep {25, 50, 100}
                   # ported from training_reid/src/extract_crops.py — Laplacian blur
  2. truncated   — compute_truncation fraction-outside-frame (padded 10px);
                   sweep {0.1, 0.2, 0.3}
                   # ported from training_reid/src/extract_crops.py — truncation + min-size
  3. too_small   — h/w distribution; verify observed min vs 96px gate (no re-cut).
  4. background  — turf-fraction proxy (HSV green + pitch-line mask);
                   CALIBRATE on 20 hand-checked crops FIRST (calibration sheet);
                   sweep {0.5, 0.6, 0.7}.  This is a PROXY — misclassifications
                   are FINDINGS, not tuning targets.
  5. multi_person — geometric: count same-frame dets whose box intersects the
                   target at IoU >= {0.3, 0.4} OR containment >= {0.5, 0.7};
                   flag if count >= 1.  Report IoU and containment SEPARATELY.

Outputs (all under data/experiments/audit_2026-07-06/):
  crop_quality_manifest.csv        — per-crop measurements
  aggregate_table.csv              — fractions × threshold
  crosstab_per_track.csv           — per-track breakdown
  crosstab_head_tail_mid.csv       — head/tail 10-crop windows vs mid-track
  crosstab_labelled_pairs.csv      — 51 labelled E-pairs: crop status vs outcome
  visual_inspect_blur*.png         — category contact sheets
  visual_inspect_truncated*.png
  visual_inspect_background*.png
  visual_inspect_multiperson*.png
  visual_inspect_random*.png       — random ~48 crops with predicted category
  calibration_hsv_sheet.png        — 20-crop HSV mask calibration sheet
  a1_audit_summary.json            — machine-readable summary

CONSTRAINTS (SR1–SR7):
  - ZERO changes to src/, config.py, any .sh or pipeline stage.
  - No default flips (AFLINK_APP_LEAD_ENABLED / REID_APP_CONSUMER_ENABLED etc.).
  - No ON runs needed — operates on existing parquets + video.
  - Loud failure: missing file / empty join → WARNING logged + counted.
  - LG1 unaffected.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/a1_crop_quality_audit.py

Author: Antigravity / session 28 / 2026-07-06
"""
from __future__ import annotations

import csv
import json
import logging
import random
import sys
import time
import warnings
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


# ═══════════════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════════════

ARM_E_PIPELINE   = _REPO / "data/experiments/run_armE_local_test/pipeline"
ARM_E_S2B        = ARM_E_PIPELINE / "stage_2b_embeddings.parquet"
ARM_E_NMS        = ARM_E_PIPELINE / "stage_2_nms_detections.parquet"
ARM_E_S5         = ARM_E_PIPELINE / "stage_5_tracks_merged.parquet"
ARM_E_S9         = ARM_E_PIPELINE / "stage_9_final.parquet"

# Harness substrate for secondary (51 labelled E-pairs)
C2_PIPELINE      = _REPO / "data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline"
C2_S9            = C2_PIPELINE / "stage_9_final.parquet"
C2_S5            = C2_PIPELINE / "stage_5_tracks_merged.parquet"
# arm-E embeddings for secondary substrate (armC_occduke8 = arm-E production arm)
C2_EMB           = (_REPO / "data/experiments/stage2b_arms_2026-06-28"
                    / "test1_armC_occduke8/pipeline/stage_2b_embeddings.parquet")
LABELS_FILE      = _REPO / "data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"
FLOOR_SWEEP_JSON = _REPO / "data/experiments/run_g1_accept_c2_ON/floor_sweep.json"

VIDEO_PATH       = _REPO / "data/test/test_1.mp4"

OUT_DIR          = _REPO / "data/experiments/audit_2026-07-06"
REPORT_PATH      = _REPO / "docs/data/changes/2026-07-06_session28_AUDITS_report.md"

# ── Harness constants (mirror g1_rescope_harness.py) ─────────────────────────
MAX_GAP_FRAMES = 60
STAB_GATE_PX   = 873.5
LABEL_MAX_GAP  = 90
LABEL_MAX_DIST = 220

# ── Sweep grids (SR2 — no magic numbers) ─────────────────────────────────────
BLUR_THRESHOLDS        = [25, 50, 100]      # Laplacian variance (< thresh → blurry)
TRUNC_THRESHOLDS       = [0.1, 0.2, 0.3]   # fraction outside frame (> thresh → truncated)
BG_THRESHOLDS          = [0.5, 0.6, 0.7]   # turf fraction (> thresh → background-dominated)
IOU_THRESHOLDS         = [0.3, 0.4]        # multi-person IoU overlap
CONT_THRESHOLDS        = [0.5, 0.7]        # multi-person containment overlap

PADDING_PX = 10          # same 10px padding as repo-B
N_CALIBRATION_CROPS = 20  # for HSV mask calibration sheet
N_SHEET_CROPS = 24        # per-category contact sheet size
N_RANDOM_SHEET = 48       # random spot-check sheet

# ── Category assignment: use MEDIAN threshold for the single-column "category"
# (used for cross-tab; all threshold details are in the sweep table)
BLUR_CAT_THRESH  = 50    # middle of sweep
TRUNC_CAT_THRESH = 0.2   # middle of sweep
BG_CAT_THRESH    = 0.6   # middle of sweep
IOU_CAT_THRESH   = 0.3   # (conservative)
CONT_CAT_THRESH  = 0.5   # (conservative)

# ── Rendering palette ─────────────────────────────────────────────────────────
_DARK   = (16, 16, 16)
_WHITE  = (220, 220, 220)
_CYAN   = (200, 220, 50)
_GREEN  = (80, 220, 80)
_RED    = (80, 80, 240)
_ORANGE = (40, 165, 255)
_YELLOW = (30, 200, 220)


# ═══════════════════════════════════════════════════════════════════════════════
# ported from training_reid/src/extract_crops.py — Laplacian blur + truncation
# (invariant a: one-scope-one-repo — no import; logic ported with provenance)
# ═══════════════════════════════════════════════════════════════════════════════

def _laplacian_variance(gray_crop: np.ndarray) -> float:
    """Blur detection: Laplacian variance.
    # ported from training_reid/src/extract_crops.py::compute_laplacian_variance
    """
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def _compute_truncation(
    x1: int, y1: int, x2: int, y2: int,
    x1p: int, y1p: int, x2p: int, y2p: int,
    frame_w: int, frame_h: int,
) -> float:
    """Fraction of the padded bbox that falls outside the frame boundary.
    # ported from training_reid/src/extract_crops.py::compute_truncation
    # Note: catches FRAME-EDGE truncation only; half-player/arms-only boxes
    # INSIDE the frame are only partially covered by (3) background proxy.
    """
    crop_w = x2p - x1p
    crop_h = y2p - y1p
    if crop_w <= 0 or crop_h <= 0:
        return 1.0
    outside_left   = max(0, -x1p)
    outside_right  = max(0, x2p - frame_w)
    outside_top    = max(0, -y1p)
    outside_bottom = max(0, y2p - frame_h)
    return float((outside_left + outside_right) / crop_w +
                 (outside_top + outside_bottom) / crop_h)


# ═══════════════════════════════════════════════════════════════════════════════
# HSV turf-fraction proxy  (NEW — §17.3; repo-B lacks this)
# ═══════════════════════════════════════════════════════════════════════════════

def _build_turf_mask(bgr_crop: np.ndarray) -> np.ndarray:
    """Return binary mask of turf pixels (green grass + pitch lines).

    Turf = natural green grass:
       HSV H in [35°, 85°], S > 30, V > 40
    Pitch lines (white lines painted on turf):
       V > 200, S < 50
    Returns uint8 binary mask same H×W as input.

    This is a PROXY calibrated on 20 hand-checked crops.  If the mask
    visibly misclassifies crops, that is a FINDING, not a tuning target.
    """
    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    # Green grass: H in [35, 85] (OpenCV H is 0-179), S>30, V>40
    green_lo = np.array([17, 30, 40], np.uint8)   # ~35° * 0.5 scale
    green_hi = np.array([43, 255, 255], np.uint8)  # ~85° * 0.5 scale
    green_mask = cv2.inRange(hsv, green_lo, green_hi)
    # Pitch lines (white): S < 50, V > 180
    white_lo = np.array([0, 0, 180], np.uint8)
    white_hi = np.array([179, 50, 255], np.uint8)
    white_mask = cv2.inRange(hsv, white_lo, white_hi)
    return cv2.bitwise_or(green_mask, white_mask)


def _turf_fraction(bgr_crop: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute fraction of pixels classified as turf + return the mask.

    NOTE: cv2.inRange returns a uint8 mask with values 0 or 255.
    We use (mask > 0).sum() to count turf pixels correctly.
    """
    mask = _build_turf_mask(bgr_crop)
    n_pixels = mask.shape[0] * mask.shape[1]
    n_turf = int((mask > 0).sum())  # avoid 255x over-counting from uint8 sum()
    frac = n_turf / (n_pixels + 1e-6)
    return frac, mask


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-person proxy  (NEW — geometric only, no new model)
# ═══════════════════════════════════════════════════════════════════════════════

def _box_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU between two boxes [x1, y1, x2, y2]."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_containment(a: np.ndarray, b: np.ndarray) -> float:
    """intersection / min(area_a, area_b): how much does a overlap b?"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    min_area = min(area_a, area_b)
    return inter / min_area if min_area > 0 else 0.0


# ═══════════════════════════════════════════════════════════════════════════════
# Rendering helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _resize_h(img: np.ndarray, h: int) -> np.ndarray:
    s = h / max(img.shape[0], 1)
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h))


def _label_crop(img: np.ndarray, label: str, color: tuple = _WHITE) -> np.ndarray:
    banner_h = 32
    out = cv2.copyMakeBorder(img, banner_h, 4, 4, 4, cv2.BORDER_CONSTANT, value=_DARK)
    cv2.putText(out, label[:60], (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def _make_sheet(tiles: List[np.ndarray], target_h: int = 220,
                cols: int = 6, title: str = "") -> np.ndarray:
    """Build a contact sheet of tiles."""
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
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, max_w - r.shape[1], cv2.BORDER_CONSTANT, value=_DARK)
            for r in rows]
    sheet = np.vstack(rows)
    if title:
        banner_h = 40
        banner = np.full((banner_h, sheet.shape[1], 3), 24, np.uint8)
        cv2.putText(banner, title[:120], (8, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, _YELLOW, 1, cv2.LINE_AA)
        sheet = np.vstack([banner, sheet])
    return sheet


# ═══════════════════════════════════════════════════════════════════════════════
# Harness pairing helpers (reuse g1_rescope_harness.py logic verbatim)
# ═══════════════════════════════════════════════════════════════════════════════

def _ctr(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _build_track_info(s9_df: pd.DataFrame) -> Dict[int, dict]:
    """Build {track_id: {f0,f1,b0,b1,frames,boxes}} from stage-9 original rows."""
    info: Dict[int, dict] = {}
    orig = s9_df[s9_df["box_source"] == "original"]
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        frames = g["frame_id"].tolist()
        boxes  = g[["x1", "y1", "x2", "y2"]].values.astype(float)
        info[int(t)] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b0=boxes[0],
            b1=boxes[-1],
            frames=frames,
            boxes=boxes,
        )
    return info


def _enumerate_E(info: Dict[int, dict]) -> List[Tuple[int, int]]:
    """Enumerate production eligible set E (strictly-disjoint, gap≤60f, dist≤873.5px)."""
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP_FRAMES
        and np.linalg.norm(_ctr(info[a]["b1"]) - _ctr(info[b]["b0"])) <= STAB_GATE_PX
    ]


def _enumerate_label_events(info: Dict[int, dict]) -> List[Tuple[int, int]]:
    """Re-enumerate label harness events (larger envelope)."""
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= LABEL_MAX_GAP
        and np.linalg.norm(_ctr(info[a]["b1"]) - _ctr(info[b]["b0"])) <= LABEL_MAX_DIST
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    log.info("=" * 72)
    log.info("A1 CROP-QUALITY AUDIT — production embed inputs (arm-E / run_armE_local_test)")
    log.info("SPEC: docs/data/changes/2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md §2")
    log.info("MEASUREMENT ONLY — no pipeline change, no default flip, LG1 unaffected")
    log.info("=" * 72)

    # ── SR3: Loud-fail on missing inputs ──────────────────────────────────────
    missing = False
    for p, desc in [
        (ARM_E_S2B,     "run_armE_local_test stage_2b_embeddings.parquet"),
        (ARM_E_NMS,     "run_armE_local_test stage_2_nms_detections.parquet"),
        (ARM_E_S5,      "run_armE_local_test stage_5_tracks_merged.parquet"),
        (ARM_E_S9,      "run_armE_local_test stage_9_final.parquet"),
        (C2_S9,         "run_test1_base stage_9_final.parquet (secondary substrate)"),
        (C2_EMB,        "test1_armC_occduke8 stage_2b_embeddings.parquet (secondary)"),
        (LABELS_FILE,   "owner_labels.json"),
        (VIDEO_PATH,    "data/test/test_1.mp4"),
    ]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing required input: %s — %s", p, desc)
            missing = True
    if missing:
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 1 — Build the primary substrate: embed_valid=True rows on armE run
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step1] Loading stage_2b_embeddings (primary substrate)…")
    s2b = pd.read_parquet(ARM_E_S2B)
    valid_emb = s2b[s2b["embed_valid"] == True].copy()
    log.info("[step1] Total NMS-kept rows: %d | embed_valid=True (production gate): %d",
             len(s2b), len(valid_emb))
    log.info("[step1] embed_valid=False (skip reason breakdown):")
    inv = s2b[s2b["embed_valid"] == False]
    for reason, cnt in inv["embed_skip_reason"].value_counts().items():
        log.info("[step1]   skip_reason=%s : %d rows", reason, cnt)

    # Join with NMS to get bbox coordinates
    nms_df = pd.read_parquet(ARM_E_NMS)
    nms_k  = nms_df[nms_df["nms_kept"] == True].copy()
    log.info("[step1] NMS kept rows: %d", len(nms_k))
    embed_pop = valid_emb.merge(
        nms_k[["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf"]],
        on=["frame_id", "det_idx"], how="inner",
    )
    log.info("[step1] Primary substrate after join: %d rows (expected 13,418)", len(embed_pop))
    if len(embed_pop) == 0:
        log.error("[LOUD FAIL] Empty join of embed_valid rows with NMS. Aborting.")
        sys.exit(1)

    # Join with stage5 to get track_id
    s5 = pd.read_parquet(ARM_E_S5)
    # stage5 has (frame_id, track_id, src_det_idx, box_source, ...)
    s5_orig = s5[s5["box_source"] == "original"][["frame_id", "track_id", "src_det_idx"]].copy()
    s5_orig = s5_orig.rename(columns={"src_det_idx": "det_idx"})
    embed_pop = embed_pop.merge(s5_orig, on=["frame_id", "det_idx"], how="left")
    n_no_track = embed_pop["track_id"].isna().sum()
    if n_no_track > 0:
        log.warning("[step1] WARNING: %d embed rows have no track_id from stage5 join. "
                    "These will be reported without track_id.", n_no_track)
    embed_pop["track_id"] = embed_pop["track_id"].fillna(-1).astype(int)
    log.info("[step1] Primary substrate with track_id: %d rows, %d unique tracks",
             len(embed_pop), embed_pop[embed_pop["track_id"] >= 0]["track_id"].nunique())

    # Check if full population is feasible (1500 frames, ~13k crops)
    SAMPLE_SIZE = None  # None = full population
    if len(embed_pop) > 20000:
        SAMPLE_SIZE = 2000
        log.warning("[step1] Population >20k rows: using stratified sample of %d crops", SAMPLE_SIZE)

    if SAMPLE_SIZE is not None:
        # Stratified: uniform over frames, all tracks represented
        log.info("[step1] Stratifying: uniform over frames, all tracks present…")
        frame_counts = embed_pop.groupby("frame_id").size().reset_index(name="n")
        per_frame = max(1, SAMPLE_SIZE // len(frame_counts))
        samples = embed_pop.groupby("frame_id").apply(
            lambda g: g.sample(min(len(g), per_frame), random_state=42)
        ).reset_index(drop=True)
        embed_pop = samples
        log.info("[step1] Stratified sample: %d crops from %d frames",
                 len(embed_pop), embed_pop["frame_id"].nunique())
    else:
        log.info("[step1] Using FULL population: %d crops (no subsampling)", len(embed_pop))

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 2 — Decode video and compute per-crop measurements
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step2] Decoding video at %s…", VIDEO_PATH)
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", VIDEO_PATH)
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    log.info("[step2] Video: %dx%d, %d frames", frame_w, frame_h, total_frames)

    # Build lookup: frame_id → list of row dicts (idx in embed_pop)
    frame_need: Dict[int, List[int]] = {}
    for row_i, row in embed_pop.iterrows():
        fid = int(row["frame_id"])
        frame_need.setdefault(fid, []).append(row_i)

    # Per-crop results
    results: Dict[int, dict] = {}  # row_i → measurement dict
    n_missing_frame = 0
    n_bad_decode = 0

    t_start = time.time()
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in frame_need:
            continue
        for row_i in frame_need[fi]:
            row = embed_pop.loc[row_i]
            x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
            x2, y2 = min(frame_w, int(row["x2"])), min(frame_h, int(row["y2"]))
            if x2 <= x1 or y2 <= y1:
                log.warning("[step2] WARNING: Degenerate box at frame %d det_idx %d — skipped",
                            fi, int(row["det_idx"]))
                n_bad_decode += 1
                continue

            # ── Extract crop (no padding — same as Stage-2b input path) ──────
            crop = frame[y1:y2, x1:x2].copy()

            # ── 1. Blur ───────────────────────────────────────────────────────
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap_var = _laplacian_variance(gray)

            # ── 2. Truncation (with 10px padding as in repo-B) ────────────────
            x1p, y1p = x1 - PADDING_PX, y1 - PADDING_PX
            x2p, y2p = x2 + PADDING_PX, y2 + PADDING_PX
            trunc = _compute_truncation(x1, y1, x2, y2, x1p, y1p, x2p, y2p, frame_w, frame_h)

            # ── 3. Height/width (already gated ≥96; report distribution only) ─
            bbox_h = y2 - y1
            bbox_w = x2 - x1

            # ── 4. Background-dominated (turf-fraction proxy) ─────────────────
            turf_frac, turf_mask = _turf_fraction(crop)

            results[row_i] = dict(
                frame_id=int(row["frame_id"]),
                det_idx=int(row["det_idx"]),
                track_id=int(row["track_id"]),
                x1=x1, y1=y1, x2=x2, y2=y2,
                bbox_h=bbox_h,
                bbox_w=bbox_w,
                lap_var=round(float(lap_var), 4),
                trunc=round(float(trunc), 4),
                turf_frac=round(float(turf_frac), 4),
                n_overlapping_dets_iou03=0,   # filled below
                n_overlapping_dets_iou04=0,
                n_overlapping_dets_cont05=0,
                n_overlapping_dets_cont07=0,
                iou_max=0.0,
                containment_max=0.0,
                # category fields (median threshold)
                cat_blur=(lap_var < BLUR_CAT_THRESH),
                cat_truncated=(trunc > TRUNC_CAT_THRESH),
                cat_too_small=False,   # all rows passed 96px gate
                cat_background=(turf_frac > BG_CAT_THRESH),
                cat_multi_iou=False,   # filled in multi-person pass
                cat_multi_cont=False,
            )
        if fi % 100 == 0:
            elapsed = time.time() - t_start
            sys.stdout.write(f"\r  [decode] frame {fi}/{total_frames}  "
                             f"processed={len(results)}  {elapsed:.0f}s")
            sys.stdout.flush()

    cap.release()
    elapsed = time.time() - t_start
    print(f"\r  [decode] frame {fi}/{total_frames}  processed={len(results)}  "
          f"{elapsed:.0f}s  DONE        ")

    n_unprocessed = len(embed_pop) - len(results) - n_bad_decode
    if n_unprocessed > 0:
        log.warning("[step2] WARNING: %d embed rows have no matching video frame "
                    "(frames beyond video end). Counted but excluded.", n_unprocessed)
        n_missing_frame += n_unprocessed

    log.info("[step2] Processed: %d crops | Bad decode: %d | Missing frame: %d",
             len(results), n_bad_decode, n_missing_frame)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 3 — Multi-person geometric pass
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step3] Computing multi-person overlaps…")
    # Build per-frame box lookup for all NMS-kept dets (including those not embedded)
    # Each entry: (det_idx, box_array)  so we can exclude self by det_idx.
    frame_boxes: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for _, r in nms_k.iterrows():
        fid = int(r["frame_id"])
        box = np.array([r["x1"], r["y1"], r["x2"], r["y2"]], float)
        frame_boxes.setdefault(fid, []).append((int(r["det_idx"]), box))

    for row_i, meas in results.items():
        fid = meas["frame_id"]
        my_det_idx = meas["det_idx"]
        my_box = np.array([meas["x1"], meas["y1"], meas["x2"], meas["y2"]], float)
        # Exclude self by det_idx (float coords differ from int-clamped stored values)
        others = [b for (didx, b) in frame_boxes.get(fid, [])
                  if didx != my_det_idx]
        if not others:
            continue
        ious = [_box_iou(my_box, b) for b in others]
        conts = [_box_containment(my_box, b) for b in others]
        meas["iou_max"] = round(max(ious), 4)
        meas["containment_max"] = round(max(conts), 4)
        # Count overlapping dets at each threshold
        meas["n_overlapping_dets_iou03"] = sum(v >= 0.3 for v in ious)
        meas["n_overlapping_dets_iou04"] = sum(v >= 0.4 for v in ious)
        meas["n_overlapping_dets_cont05"] = sum(v >= 0.5 for v in conts)
        meas["n_overlapping_dets_cont07"] = sum(v >= 0.7 for v in conts)
        # Category at median threshold
        meas["cat_multi_iou"]  = meas["n_overlapping_dets_iou03"] >= 1
        meas["cat_multi_cont"] = meas["n_overlapping_dets_cont05"] >= 1

    log.info("[step3] Multi-person pass complete.")

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 4 — Write manifest CSV
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step4] Writing crop_quality_manifest.csv…")
    manifest_cols = [
        "frame_id", "det_idx", "track_id", "x1", "y1", "x2", "y2",
        "bbox_h", "bbox_w", "lap_var", "trunc", "turf_frac",
        "n_overlapping_dets_iou03", "n_overlapping_dets_iou04",
        "n_overlapping_dets_cont05", "n_overlapping_dets_cont07",
        "iou_max", "containment_max",
        "cat_blur", "cat_truncated", "cat_too_small", "cat_background",
        "cat_multi_iou", "cat_multi_cont",
    ]
    manifest_path = OUT_DIR / "crop_quality_manifest.csv"
    meas_list = [results[i] for i in sorted(results.keys())]
    mdf = pd.DataFrame(meas_list)
    # Assign headline "category" (single worst-case label for cross-tab)
    def _assign_category(row: pd.Series) -> str:
        if row["cat_background"]:
            return "background"
        if row["cat_multi_iou"] or row["cat_multi_cont"]:
            return "multi_person"
        if row["cat_truncated"]:
            return "truncated"
        if row["cat_blur"]:
            return "blurred"
        return "clean"
    mdf["category"] = mdf.apply(_assign_category, axis=1)
    mdf[manifest_cols + ["category"]].to_csv(manifest_path, index=False)
    log.info("[step4] Manifest written: %s (%d rows)", manifest_path, len(mdf))

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 5 — Aggregate table: fraction per category × threshold
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step5] Computing aggregate table (sweep)…")
    N = len(mdf)
    sweep_rows = []

    for blur_t in BLUR_THRESHOLDS:
        for trunc_t in TRUNC_THRESHOLDS:
            for bg_t in BG_THRESHOLDS:
                for iou_t in IOU_THRESHOLDS:
                    for cont_t in CONT_THRESHOLDS:
                        blur_f  = (mdf["lap_var"] < blur_t).sum() / N
                        trunc_f = (mdf["trunc"] > trunc_t).sum() / N
                        bg_f    = (mdf["turf_frac"] > bg_t).sum() / N
                        # multi: IoU OR containment at these thresholds
                        n_ov_iou_col = "n_overlapping_dets_iou03" if iou_t == 0.3 else "n_overlapping_dets_iou04"
                        n_ov_cont_col = "n_overlapping_dets_cont05" if cont_t == 0.5 else "n_overlapping_dets_cont07"
                        multi_f_iou  = (mdf[n_ov_iou_col] >= 1).sum() / N
                        multi_f_cont = (mdf[n_ov_cont_col] >= 1).sum() / N
                        multi_f      = ((mdf[n_ov_iou_col] >= 1) | (mdf[n_ov_cont_col] >= 1)).sum() / N
                        # "clean" = passes ALL filters at this threshold combination
                        clean_f = (
                            (mdf["lap_var"] >= blur_t) &
                            (mdf["trunc"] <= trunc_t) &
                            (mdf["turf_frac"] <= bg_t) &
                            (mdf[n_ov_iou_col] < 1) &
                            (mdf[n_ov_cont_col] < 1)
                        ).sum() / N
                        sweep_rows.append({
                            "blur_thresh": blur_t,
                            "trunc_thresh": trunc_t,
                            "bg_thresh": bg_t,
                            "iou_thresh": iou_t,
                            "cont_thresh": cont_t,
                            "frac_blur": round(blur_f, 4),
                            "frac_truncated": round(trunc_f, 4),
                            "frac_background": round(bg_f, 4),
                            "frac_multi_iou": round(multi_f_iou, 4),
                            "frac_multi_cont": round(multi_f_cont, 4),
                            "frac_multi_any": round(multi_f, 4),
                            "frac_clean": round(clean_f, 4),
                            "frac_low_quality": round(1.0 - clean_f, 4),
                        })

    sweep_df = pd.DataFrame(sweep_rows)
    agg_path = OUT_DIR / "aggregate_table.csv"
    sweep_df.to_csv(agg_path, index=False)
    log.info("[step5] Aggregate table: %d rows × %d columns → %s",
             len(sweep_df), len(sweep_df.columns), agg_path)

    # Compute the headline RANGE (best/worst across the sweep)
    clean_min = sweep_df["frac_clean"].min()
    clean_max = sweep_df["frac_clean"].max()
    low_q_min = sweep_df["frac_low_quality"].min()
    low_q_max = sweep_df["frac_low_quality"].max()
    log.info("[step5] HEADLINE: clean-fraction range = %.1f%%–%.1f%% "
             "→ low-quality range = %.1f%%–%.1f%%",
             clean_min * 100, clean_max * 100,
             low_q_min * 100, low_q_max * 100)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 6 — Cross-tabs
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step6] Computing cross-tabs…")

    # (i) Per-track
    if "track_id" in mdf.columns:
        per_track = mdf.groupby("track_id").agg(
            n_crops=("frame_id", "count"),
            frac_blur=("cat_blur", "mean"),
            frac_truncated=("cat_truncated", "mean"),
            frac_background=("cat_background", "mean"),
            frac_multi_iou=("cat_multi_iou", "mean"),
            frac_multi_cont=("cat_multi_cont", "mean"),
            frac_clean=("category", lambda x: (x == "clean").mean()),
        ).reset_index()
        ct_track_path = OUT_DIR / "crosstab_per_track.csv"
        per_track.to_csv(ct_track_path, index=False)
        log.info("[step6] Per-track crosstab → %s (%d tracks)", ct_track_path, len(per_track))

    # (ii) Head/tail 10-crop windows vs mid-track
    head_tail_rows = []
    for tid, group in mdf.groupby("track_id"):
        group = group.sort_values("frame_id").reset_index(drop=True)
        n = len(group)
        head = group.iloc[:min(10, n)]
        tail = group.iloc[max(0, n - 10):]
        mid  = group.iloc[10:max(10, n - 10)] if n > 20 else pd.DataFrame()

        def _frac(g: pd.DataFrame, col: str) -> float:
            return g[col].mean() if len(g) > 0 else float("nan")

        for segment, seg_df in [("head", head), ("tail", tail), ("mid", mid)]:
            if len(seg_df) == 0:
                continue
            head_tail_rows.append({
                "track_id": tid,
                "segment": segment,
                "n_crops": len(seg_df),
                "frac_blur": round(_frac(seg_df, "cat_blur"), 4),
                "frac_truncated": round(_frac(seg_df, "cat_truncated"), 4),
                "frac_background": round(_frac(seg_df, "cat_background"), 4),
                "frac_multi_iou": round(_frac(seg_df, "cat_multi_iou"), 4),
                "frac_clean": round((seg_df["category"] == "clean").mean(), 4),
            })

    ct_ht_path = OUT_DIR / "crosstab_head_tail_mid.csv"
    pd.DataFrame(head_tail_rows).to_csv(ct_ht_path, index=False)
    log.info("[step6] Head/tail/mid crosstab → %s", ct_ht_path)

    # (iii) 51 labelled E-pairs: tail/head crop status vs outcome
    log.info("[step6] Building labelled-pair crosstab (secondary substrate)…")
    _build_secondary_crosstab(mdf, OUT_DIR)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 7 — Visual contact sheets
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step7] Rendering visual contact sheets…")
    # Need to collect example crops (BGR images) from disk decode
    # Re-decode for sheet rendering (we cached results but not the pixel data)
    _render_contact_sheets(mdf, embed_pop, VIDEO_PATH, OUT_DIR, frame_w, frame_h, N)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 8 — Write summary JSON
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step8] Writing summary JSON…")
    summary = {
        "audit": "A1-crop-quality",
        "substrate": "run_armE_local_test embed_valid=True",
        "n_embed_valid": int(len(valid_emb)),
        "n_processed": int(len(mdf)),
        "n_missing_frame_warnings": int(n_missing_frame),
        "n_bad_decode_warnings": int(n_bad_decode),
        "sampled": SAMPLE_SIZE is not None,
        "sample_size": SAMPLE_SIZE,
        "category_counts_at_median_thresh": mdf["category"].value_counts().to_dict(),
        "category_fracs_at_median_thresh": {
            k: round(v / len(mdf), 4)
            for k, v in mdf["category"].value_counts().to_dict().items()
        },
        "clean_fraction_range": {
            "best_case": round(float(clean_max), 4),
            "worst_case": round(float(clean_min), 4),
        },
        "low_quality_fraction_range": {
            "best_case": round(float(low_q_min), 4),
            "worst_case": round(float(low_q_max), 4),
        },
        "height_distribution": {
            "min": int(mdf["bbox_h"].min()),
            "p5":  int(mdf["bbox_h"].quantile(0.05)),
            "p25": int(mdf["bbox_h"].quantile(0.25)),
            "p50": int(mdf["bbox_h"].quantile(0.50)),
            "p75": int(mdf["bbox_h"].quantile(0.75)),
            "p95": int(mdf["bbox_h"].quantile(0.95)),
            "max": int(mdf["bbox_h"].max()),
        },
        "width_distribution": {
            "min": int(mdf["bbox_w"].min()),
            "p50": int(mdf["bbox_w"].quantile(0.50)),
            "max": int(mdf["bbox_w"].max()),
        },
    }
    summary_path = OUT_DIR / "a1_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("[step8] Summary JSON → %s", summary_path)
    log.info("=" * 72)
    log.info("A1 COMPLETE. HEADLINE RANGE: %.0f%%–%.0f%% of production embed inputs are low-quality",
             low_q_min * 100, low_q_max * 100)
    log.info("  (worst=all thresholds most permissive, best=all thresholds most strict)")
    log.info("  Contact sheets → %s", OUT_DIR)
    log.info("=" * 72)
    return summary, mdf, sweep_df


# ─────────────────────────────────────────────────────────────────────────────
# Secondary substrate: 51 labelled E-pairs crosstab
# ─────────────────────────────────────────────────────────────────────────────

def _build_secondary_crosstab(primary_mdf: pd.DataFrame, out_dir: Path) -> None:
    """Build per-pair crosstab for the 51 labelled eligible pairs in E.

    Substrate: g1_rescope_harness.py pairing code (run_test1_base lineage).
    The secondary arm-E embedding is the test1_armC_occduke8 run;
    the crop quality is measured from the SAME video (test_1.mp4) at the
    track boxes from the run_test1_base stage_9.
    """
    log.info("[secondary] Loading run_test1_base stage_9…")
    if not C2_S9.exists():
        log.warning("[secondary] WARNING: %s not found — secondary crosstab skipped", C2_S9)
        return
    s9 = pd.read_parquet(C2_S9)
    info = _build_track_info(s9)
    labels: Dict[str, str] = json.load(open(LABELS_FILE))

    # Enumerate both E and label events
    E_pairs = _enumerate_E(info)
    label_ev = _enumerate_label_events(info)
    label_pair_to_ei: Dict[Tuple[int, int], int] = {
        (a, b): ei for ei, (a, b) in enumerate(label_ev)
    }

    # Find the 51 labelled eligible pairs
    labelled_in_E = []
    for (a, b) in E_pairs:
        ei = label_pair_to_ei.get((a, b))
        lbl = labels.get(str(ei)) if ei is not None else None
        if lbl is not None and lbl != "BAD":
            outcome = "NONE" if lbl == "NONE" else ("CORRECT" if int(lbl) == b else "HARM")
            labelled_in_E.append({
                "tail_id": a, "head_id": b, "event_idx": ei,
                "label": lbl, "outcome": outcome,
            })

    log.info("[secondary] Labelled E-pairs: %d (expected ~51)", len(labelled_in_E))
    if len(labelled_in_E) == 0:
        log.warning("[secondary] WARNING: No labelled pairs found in E — secondary crosstab skipped")
        return

    # For each pair, get the tail's last crop and head's first crop from the video
    # We need to measure quality on the production video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Collect (frame_id, box, track_id, role, pair_idx) we need
    need: Dict[int, List[Tuple[int, np.ndarray, str, int]]] = {}  # frame→list[(tid, box, role, pidx)]
    for pidx, pair in enumerate(labelled_in_E):
        # Tail: last 5 frames of tail track
        ti = info[pair["tail_id"]]
        tail_frames = ti["frames"][-5:]
        tail_boxes  = ti["boxes"][-5:]
        for fr, bx in zip(tail_frames, tail_boxes):
            need.setdefault(fr, []).append((pair["tail_id"], bx, "tail", pidx))
        # Head: first 5 frames of head track
        hi = info[pair["head_id"]]
        head_frames = hi["frames"][:5]
        head_boxes  = hi["boxes"][:5]
        for fr, bx in zip(head_frames, head_boxes):
            need.setdefault(fr, []).append((pair["head_id"], bx, "head", pidx))

    crop_meas: Dict[Tuple[int, str], List[dict]] = {}  # (pair_idx, role) → measurements
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        for (tid, bx, role, pidx) in need[fi]:
            x1, y1 = max(0, int(bx[0])), max(0, int(bx[1]))
            x2, y2 = min(frame_w, int(bx[2])), min(frame_h, int(bx[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            lap_var = _laplacian_variance(gray)
            x1p, y1p, x2p, y2p = x1 - PADDING_PX, y1 - PADDING_PX, x2 + PADDING_PX, y2 + PADDING_PX
            trunc = _compute_truncation(x1, y1, x2, y2, x1p, y1p, x2p, y2p, frame_w, frame_h)
            turf_frac, _ = _turf_fraction(crop)
            key = (pidx, role)
            crop_meas.setdefault(key, []).append({
                "lap_var": lap_var, "trunc": trunc, "turf_frac": turf_frac,
                "bbox_h": y2 - y1, "bbox_w": x2 - x1,
            })
    cap.release()

    # Aggregate measurements per pair/role
    out_rows = []
    for pidx, pair in enumerate(labelled_in_E):
        for role in ["tail", "head"]:
            meas_list_r = crop_meas.get((pidx, role), [])
            if not meas_list_r:
                log.warning("[secondary] WARNING: No crop measurements for pair %d role %s",
                            pidx, role)
                continue
            avg_lap = np.mean([m["lap_var"] for m in meas_list_r])
            avg_trunc = np.mean([m["trunc"] for m in meas_list_r])
            avg_turf = np.mean([m["turf_frac"] for m in meas_list_r])
            out_rows.append({
                "pair_idx": pidx,
                "tail_id": pair["tail_id"],
                "head_id": pair["head_id"],
                "outcome": pair["outcome"],
                "role": role,
                "n_crops": len(meas_list_r),
                "avg_lap_var": round(float(avg_lap), 4),
                "avg_trunc": round(float(avg_trunc), 4),
                "avg_turf_frac": round(float(avg_turf), 4),
                "cat_blur_50": avg_lap < 50,
                "cat_truncated_02": avg_trunc > 0.2,
                "cat_background_06": avg_turf > 0.6,
                "any_low_quality": (avg_lap < 50) or (avg_trunc > 0.2) or (avg_turf > 0.6),
            })

    ct_pairs_path = out_dir / "crosstab_labelled_pairs.csv"
    pd.DataFrame(out_rows).to_csv(ct_pairs_path, index=False)
    log.info("[secondary] Labelled-pair crosstab → %s (%d rows)", ct_pairs_path, len(out_rows))

    # Print cross-tab summary
    df_out = pd.DataFrame(out_rows)
    for outcome in ["CORRECT", "HARM", "NONE"]:
        sub = df_out[df_out["outcome"] == outcome]
        if len(sub) == 0:
            continue
        low_q_frac = sub["any_low_quality"].mean() if len(sub) > 0 else 0.0
        log.info("[secondary] outcome=%-8s  n_pair_roles=%d  low_quality_frac=%.1f%%",
                 outcome, len(sub), low_q_frac * 100)


# ─────────────────────────────────────────────────────────────────────────────
# Visual contact sheets
# ─────────────────────────────────────────────────────────────────────────────

def _render_contact_sheets(
    mdf: pd.DataFrame,
    embed_pop: pd.DataFrame,
    video_path: Path,
    out_dir: Path,
    frame_w: int,
    frame_h: int,
    N: int,
) -> None:
    """Render per-category and random contact sheets.

    Re-decodes the video to get pixel data for sampled crops.
    """
    log.info("[sheets] Selecting crops for contact sheets…")

    # For each category, sample N_SHEET_CROPS across the SCORE RANGE (not just extremes)
    categories = ["blur", "truncated", "background", "multi_person", "clean"]
    cat_col_map = {
        "blur":         "cat_blur",
        "truncated":    "cat_truncated",
        "background":   "cat_background",
        "multi_person": "cat_multi_iou",
        "clean":        None,   # category == "clean"
    }
    score_col_map = {
        "blur":         "lap_var",
        "truncated":    "trunc",
        "background":   "turf_frac",
        "multi_person": "iou_max",
        "clean":        "turf_frac",
    }

    # Collect (frame_id, x1, y1, x2, y2, label) for needed crops
    needed_rows: List[Tuple[int, int, int, int, int, str]] = []  # (frame_id, x1,y1,x2,y2, label)
    category_indices: Dict[str, List[int]] = {}  # category → indices in needed_rows

    # Calibration sheet: 20 crops uniformly sampled from full set (for HSV mask tuning)
    rng = random.Random(42)
    calib_sample = rng.sample(range(len(mdf)), min(N_CALIBRATION_CROPS, len(mdf)))
    calib_indices: List[int] = []  # indices in needed_rows

    for cat in categories:
        col = cat_col_map[cat]
        if col is not None:
            sub = mdf[mdf[col] == True]
        else:
            sub = mdf[mdf["category"] == "clean"]
        if len(sub) == 0:
            log.warning("[sheets] WARNING: Zero crops in category '%s' — sheet will be empty", cat)
            category_indices[cat] = []
            continue
        # Sample across score range: quantile-uniform
        score_col = score_col_map[cat]
        sub_s = sub.sort_values(score_col).reset_index()
        n_sample = min(N_SHEET_CROPS, len(sub_s))
        idxs = [int(i) for i in np.linspace(0, len(sub_s) - 1, n_sample, dtype=int)]
        rows_for_cat = sub_s.iloc[idxs]
        cat_ridxs = []
        for _, row in rows_for_cat.iterrows():
            x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
            x2, y2 = min(frame_w, int(row["x2"])), min(frame_h, int(row["y2"]))
            if x2 > x1 and y2 > y1:
                needed_rows.append((int(row["frame_id"]), x1, y1, x2, y2, cat))
                cat_ridxs.append(len(needed_rows) - 1)
        category_indices[cat] = cat_ridxs

    # Random sheet
    rand_sample = rng.sample(range(len(mdf)), min(N_RANDOM_SHEET, len(mdf)))
    rand_ridxs = []
    for ri in rand_sample:
        row = mdf.iloc[ri]
        x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
        x2, y2 = min(frame_w, int(row["x2"])), min(frame_h, int(row["y2"]))
        if x2 > x1 and y2 > y1:
            needed_rows.append((int(row["frame_id"]), x1, y1, x2, y2, f"RANDOM:{row['category']}"))
            rand_ridxs.append(len(needed_rows) - 1)

    # Calibration
    for ri in calib_sample:
        row = mdf.iloc[ri]
        x1, y1 = max(0, int(row["x1"])), max(0, int(row["y1"]))
        x2, y2 = min(frame_w, int(row["x2"])), min(frame_h, int(row["y2"]))
        if x2 > x1 and y2 > y1:
            needed_rows.append((int(row["frame_id"]), x1, y1, x2, y2, "calib"))
            calib_indices.append(len(needed_rows) - 1)

    log.info("[sheets] Collecting %d unique crop tiles from video…", len(needed_rows))

    # Build frame→list[(ridx, x1,y1,x2,y2,label)] lookup
    frame_need2: Dict[int, List[Tuple[int, int, int, int, int, str]]] = {}
    for ridx, (fid, x1, y1, x2, y2, label) in enumerate(needed_rows):
        frame_need2.setdefault(fid, []).append((ridx, x1, y1, x2, y2, label))

    decoded: Dict[int, np.ndarray] = {}  # ridx → BGR crop

    cap2 = cv2.VideoCapture(str(video_path))
    fi2 = -1
    while True:
        ok, frame = cap2.read()
        if not ok:
            break
        fi2 += 1
        if fi2 not in frame_need2:
            continue
        for (ridx, x1, y1, x2, y2, label) in frame_need2[fi2]:
            crop = frame[y1:y2, x1:x2].copy()
            decoded[ridx] = crop
    cap2.release()
    log.info("[sheets] Decoded %d crop tiles", len(decoded))

    # Render per-category sheets
    for cat in categories:
        ridxs = category_indices.get(cat, [])
        tiles = []
        for ridx in ridxs:
            img = decoded.get(ridx)
            if img is None:
                continue
            # Get row data for score label
            src_row = mdf.iloc[0]  # placeholder
            # reconstruct label text
            fid, x1, y1, x2, y2, _ = needed_rows[ridx]
            score_col = score_col_map[cat]
            match_rows = mdf[
                (mdf["frame_id"] == fid) &
                (mdf["x1"] == x1) & (mdf["y1"] == y1)
            ]
            if len(match_rows) > 0:
                row_v = match_rows.iloc[0]
                lbl = f"{score_col}={row_v[score_col]:.3f}  h={row_v['bbox_h']}"
            else:
                lbl = f"f={fid}"
            tiles.append(_label_crop(img, lbl, _CYAN))

        sheet = _make_sheet(tiles, target_h=220, cols=6,
                            title=f"A1 CONTACT — category={cat.upper()} "
                                  f"({len(tiles)} crops sampled across score range)")
        sheet_path = out_dir / f"visual_inspect_{cat}.png"
        cv2.imwrite(str(sheet_path), sheet)
        log.info("[sheets] %s → %s (%d tiles)", cat, sheet_path, len(tiles))

    # Random spot-check sheet
    rand_tiles = []
    for ridx in rand_ridxs:
        img = decoded.get(ridx)
        if img is None:
            continue
        _, _, _, _, _, lbl = needed_rows[ridx]  # label = "RANDOM:category"
        cat_lbl = lbl.replace("RANDOM:", "")
        color = _GREEN if cat_lbl == "clean" else _RED
        rand_tiles.append(_label_crop(img, cat_lbl, color))
    rand_sheet = _make_sheet(rand_tiles, target_h=220, cols=8,
                             title=f"A1 RANDOM SAMPLE — {len(rand_tiles)} crops "
                                   "with predicted category (GREEN=clean, RED=low-quality)")
    rand_path = out_dir / "visual_inspect_random.png"
    cv2.imwrite(str(rand_path), rand_sheet)
    log.info("[sheets] Random sheet → %s (%d tiles)", rand_path, len(rand_tiles))

    # HSV calibration sheet: show crop + mask overlay
    calib_tiles = []
    for ridx in calib_indices:
        img = decoded.get(ridx)
        if img is None:
            continue
        fid, x1, y1, x2, y2, _ = needed_rows[ridx]
        turf_frac, mask = _turf_fraction(img)
        # Overlay mask in green on a copy
        overlay = img.copy()
        overlay[mask > 0] = [0, 200, 0]
        alpha = 0.45
        blend = cv2.addWeighted(img, 1 - alpha, overlay, alpha, 0)
        # Label with turf_frac
        labeled = _label_crop(blend, f"turf={turf_frac:.2f}  h={y2-y1}", _YELLOW)
        calib_tiles.append(labeled)
    calib_sheet = _make_sheet(calib_tiles, target_h=260, cols=5,
                              title=f"A1 HSV CALIBRATION SHEET — {len(calib_tiles)} crops "
                                    "(green overlay=turf mask; review misclassifications as FINDINGs)")
    calib_path = out_dir / "calibration_hsv_sheet.png"
    cv2.imwrite(str(calib_path), calib_sheet)
    log.info("[sheets] HSV calibration sheet → %s (%d tiles)", calib_path, len(calib_tiles))


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()

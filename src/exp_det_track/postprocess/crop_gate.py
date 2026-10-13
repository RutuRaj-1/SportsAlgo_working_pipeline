# src/exp_det_track/postprocess/crop_gate.py
"""G1 crop-quality gate — per-crop MEASUREMENT (Stage-2b producer half of the 2b/6 seam).

First FIX in the G1 line (FINDINGS §28.3): owner eyeball (§28.1) confirmed A1's multi-person flag
catches REAL two-players-in-one-box crops; A1 measured 2.8-9.4% of production embed inputs low-quality
(dominant = multi-person via containment). This module flags such crops so per-track appearance
aggregates (Stage-6 build_track_appearance) can be computed from clean crops.

Split rationale: Stage 2b has the crop PIXELS (blur) but no track_id; Stage-6 has the track_id (for the
X3 per-track min-kept floor). This module is the pixel-side MEASUREMENT and is deliberately cv2+numpy only
(NO torch), so it imports without a GPU and the smoke can exercise the exact shipped function. The Stage-6
DROP + floor lives in reid_appearance.build_track_appearance.

# ported from scripts/probe_bpbreid/a1_crop_quality_audit.py (which itself ported repo-B
# training_reid/src/extract_crops.py — Laplacian blur + truncation + multi-person geometry).
# Same provenance as A1 so the gate flags the SAME crops A1 measured (owner eyeballed §28.1).
# invariant (a): logic ported with provenance, NOT cross-repo imported.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.config import (
    REID_CROP_GATE_BLUR_VAR_MIN,
    REID_CROP_GATE_TRUNC_FRAC_MAX,
    REID_CROP_GATE_MIN_HEIGHT,
    REID_CROP_GATE_IOU_THRESH,
    REID_CROP_GATE_CONTAINMENT_THRESH,
    REID_CROP_GATE_BACKGROUND_ENABLED,
    REID_TURF_PROFILE_PATH,
    REID_CROP_GATE_BACKGROUND_MAX_TURF_FRAC,
    REID_TURF_ADAPTIVE_H_MARGIN,
    REID_TURF_ADAPTIVE_S_MARGIN,
    REID_TURF_ADAPTIVE_S_CAP,
    REID_TURF_ADAPTIVE_V_MARGIN,
    REID_TURF_ADAPTIVE_MIN_COMPONENT_FRAC,
)

_CROP_GATE_PADDING_PX = 10   # same 10px padding as repo-B / A1 for the truncation calc

Box = Tuple[float, float, float, float]


def _crop_laplacian_variance(gray_crop: np.ndarray) -> float:
    """Blur detection: Laplacian variance (low => blurry).
    # ported from a1_crop_quality_audit.py::_laplacian_variance
    """
    return float(cv2.Laplacian(gray_crop, cv2.CV_64F).var())


def _crop_truncation(x1: float, y1: float, x2: float, y2: float, frame_w: int, frame_h: int) -> float:
    """Fraction of the 10px-padded bbox that falls outside the frame boundary.
    # ported from a1_crop_quality_audit.py::_compute_truncation (padded box vs frame edges).
    """
    p = _CROP_GATE_PADDING_PX
    x1p, y1p, x2p, y2p = x1 - p, y1 - p, x2 + p, y2 + p
    crop_w = x2p - x1p
    crop_h = y2p - y1p
    if crop_w <= 0 or crop_h <= 0:
        return 1.0
    outside_left   = max(0.0, -x1p)
    outside_right  = max(0.0, x2p - frame_w)
    outside_top    = max(0.0, -y1p)
    outside_bottom = max(0.0, y2p - frame_h)
    return float((outside_left + outside_right) / crop_w +
                 (outside_top + outside_bottom) / crop_h)


def _box_iou(a: Box, b: Box) -> float:
    """IoU between two [x1,y1,x2,y2] boxes.  # ported from a1_crop_quality_audit.py::_box_iou"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _box_containment(a: Box, b: Box) -> float:
    """intersection / min(area_a, area_b).  # ported from a1_crop_quality_audit.py::_box_containment"""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    min_area = min(area_a, area_b)
    return inter / min_area if min_area > 0 else 0.0


_turf_profile_cache: dict | None = None
_TURF_PROFILE_UNSET = object()


def _load_turf_profile() -> dict:
    """Load + validate the per-game turf profile ONCE (crop_gate_measure runs per crop, so this must not
    touch disk per call). Only reached when the background arm is ON.

    LOUD-FAILS rather than degrading to a no-op: an inert quality gate that silently flags nothing is
    exactly the §28.2 proxy failure ("0% background") this arm exists to replace. So a missing path or an
    untrustworthy profile raises instead of quietly returning False forever."""
    global _turf_profile_cache
    if _turf_profile_cache is not None:
        return _turf_profile_cache

    if not REID_TURF_PROFILE_PATH:
        raise ValueError(
            "[CropGate][BACKGROUND] REID_CROP_GATE_BACKGROUND_ENABLED=1 but REID_TURF_PROFILE_PATH is empty. "
            "The turf arm needs a MEASURED per-game profile (scripts/probe_bpbreid/sample_turf_profile.py) — "
            "a fixed HSV box cannot separate neon kit from pitch (§OWN-1). Point it at a clean-region profile "
            "whose variance_flag is false."
        )
    p = Path(REID_TURF_PROFILE_PATH)
    if not p.exists():
        raise FileNotFoundError(f"[CropGate][BACKGROUND] turf profile not found: {p}")

    profile = json.loads(p.read_text())
    if "median_hsv" not in profile:
        raise ValueError(f"[CropGate][BACKGROUND] turf profile {p} has no 'median_hsv' key.")
    if profile.get("variance_flag", False):
        raise ValueError(
            f"[CropGate][BACKGROUND] turf profile {p} has variance_flag=true "
            f"(reasons={profile.get('diagnostics', {}).get('variance_reasons')}). The sampler's own contract is "
            "'trust median_hsv only when variance_flag is false' — a high-variance sample means the region caught "
            "crowd/boards, not pitch, and would build a bad mask. Re-sample a CLEAN region (region=center)."
        )
    _turf_profile_cache = profile
    return profile


def _crop_gate_background(crop_bgr: np.ndarray) -> bool:
    """Turf-dominance flag (REID_CROP_GATE_BACKGROUND_ENABLED, 1e). True => the crop is mostly pitch, so the
    player occupies little of its own box and the crop is a poor descriptor input.

    Uses the ADAPTIVE mask (per-game measured profile + the v3 margins), never a fixed HSV box: kit and turf
    are adjacent in HSV, and only the profile-relative S CAP separates neon-lime kit (S≈160-200) from turf."""
    frac = turf_fraction_adaptive(crop_bgr, _load_turf_profile())
    return bool(frac > REID_CROP_GATE_BACKGROUND_MAX_TURF_FRAC)


def crop_gate_measure(
    crop_bgr: np.ndarray,
    self_box: Box,
    self_det_idx: int,
    frame_boxes: List[Tuple[int, Box]],
    frame_w: int,
    frame_h: int,
) -> dict:
    """Measure one crop's quality flags + a badness score (higher = worse; the Stage-6 floor ranks flagged
    crops by it to decide which to keep back). `self_box` is the CLAMPED int box (the crop's actual extent,
    matching A1 step-3 geometry); `frame_boxes` is (det_idx, raw_float_box) for ALL NMS-kept dets in this
    frame (self excluded by det_idx). Thresholds are config (A1 median defaults)."""
    # 1. Blur (Laplacian variance on the same crop that is embedded)
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    blur_var = _crop_laplacian_variance(gray)

    # 2. Truncation (padded box vs frame edges)
    trunc = _crop_truncation(self_box[0], self_box[1], self_box[2], self_box[3], frame_w, frame_h)

    # 3. Min-size (bbox height)
    bbox_h = self_box[3] - self_box[1]

    # 4. Multi-person (geometric overlap with other same-frame dets)
    iou_max = 0.0
    cont_max = 0.0
    for didx, ob in frame_boxes:
        if didx == self_det_idx:
            continue
        iou_max = max(iou_max, _box_iou(self_box, ob))
        cont_max = max(cont_max, _box_containment(self_box, ob))

    flag_multi = (iou_max >= REID_CROP_GATE_IOU_THRESH) or (cont_max >= REID_CROP_GATE_CONTAINMENT_THRESH)
    flag_blur  = blur_var < REID_CROP_GATE_BLUR_VAR_MIN
    flag_trunc = trunc > REID_CROP_GATE_TRUNC_FRAC_MAX
    flag_size  = bbox_h < REID_CROP_GATE_MIN_HEIGHT
    flag_bg    = _crop_gate_background(crop_bgr) if REID_CROP_GATE_BACKGROUND_ENABLED else False

    flagged = bool(flag_multi or flag_blur or flag_trunc or flag_size or flag_bg)

    # Badness (higher = worse). Multi-person dominates (A1: the real, owner-confirmed low-quality driver);
    # other terms add only when they trip, so a marginally-overlapping crop ranks as "least bad" and the
    # Stage-6 floor keeps it back before a two-body crop.
    badness = cont_max + 0.5 * iou_max
    if flag_blur:
        badness += (REID_CROP_GATE_BLUR_VAR_MIN - blur_var) / max(REID_CROP_GATE_BLUR_VAR_MIN, 1e-6)
    if flag_trunc:
        badness += trunc
    if flag_size:
        badness += (REID_CROP_GATE_MIN_HEIGHT - bbox_h) / max(REID_CROP_GATE_MIN_HEIGHT, 1e-6)

    return {
        "flagged":      flagged,
        "badness":      float(badness),
        "multi_person": bool(flag_multi),
        "blur_var":     float(blur_var),
        "trunc_frac":   float(trunc),
        "min_size":     bool(flag_size),
    }


# ══════════════════════════════════════════════════════════════════════════════
# ADAPTIVE TURF MASK — NOW WIRED to the background arm (FINDINGS §28.5 / §OWN-3; session 33, 1e)
# ══════════════════════════════════════════════════════════════════════════════
# `_crop_gate_background` above calls turf_fraction_adaptive() when REID_CROP_GATE_BACKGROUND_ENABLED=1
# (the stub it replaced is gone). The arm stays default-OFF, so the shipped path is byte-identical unless
# the owner opts in with a profile. These functions are also imported by the sample_turf_profile /
# re-score probes.
#
# WHY adaptive (owner §OWN-1): a FIXED HSV box cannot separate neon-lime kit (H≈30-50, S≈150-200,
# V≈180-240) from muted grass (H≈25-55, S≈40-140, V≈50-185) — they are ADJACENT in HSV. The fix is to
# measure the turf median H/S/V per-game from the footage (sample_turf_profile.py) and build the mask
# tightly around it, with S capped so neon kit at S≈160-200 auto-excludes.

def _apply_turf_component_filter(mask: np.ndarray, min_area_frac: float) -> np.ndarray:
    """Spatial-continuity filter (ported from a1_hsv_recal._apply_connected_component_filter).
    Keep only mask components >= min_area_frac of the crop area — turf is one large connected region;
    a jersey/kit patch is a small bounded blob. Cheap (single connectedComponentsWithStats call)."""
    total_pixels = mask.shape[0] * mask.shape[1]
    if total_pixels == 0:
        return mask
    min_area = max(4, int(min_area_frac * total_pixels))
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    filtered = np.zeros_like(mask)
    for label_idx in range(1, n_labels):  # skip background (label 0)
        if int(stats[label_idx, cv2.CC_STAT_AREA]) >= min_area:
            filtered[labels == label_idx] = 255
    return filtered


def _build_turf_mask_adaptive(bgr_crop: np.ndarray, turf_profile: dict) -> np.ndarray:
    """Build a per-game turf mask from a MEASURED colour profile (does NOT touch v1/v2).

    `turf_profile` is the dict emitted by sample_turf_profile.py; it must carry
    `median_hsv = [median_H, median_S, median_V]` (OpenCV HSV, H 0-179, S/V 0-255). The mask bands are:
        H ∈ [med_H − H_MARGIN,               med_H + H_MARGIN]
        S ∈ [med_S − S_MARGIN,   min(med_S + S_MARGIN, S_CAP)]   ← the S cap excludes neon kit
        V ∈ [med_V − V_MARGIN,               med_V + V_MARGIN]
    All margins are config constants (REID_TURF_ADAPTIVE_*), owner-retunable without a code edit.
    A v2-style spatial-continuity filter drops components < MIN_COMPONENT_FRAC of the crop area.

    HONEST LIMIT: still an HSV proxy, not semantic segmentation — a profile measured from a bad corner
    sample (crowd/boards) will build a bad mask. The sampler flags that case; trust the profile only when
    its variance flag is clear. Torch-free (cv2+numpy) so it imports and smoke-tests without a GPU."""
    med = turf_profile["median_hsv"]
    med_h, med_s, med_v = int(round(med[0])), int(round(med[1])), int(round(med[2]))

    h_lo = max(0,   med_h - REID_TURF_ADAPTIVE_H_MARGIN)
    h_hi = min(179, med_h + REID_TURF_ADAPTIVE_H_MARGIN)
    s_lo = max(0,   med_s - REID_TURF_ADAPTIVE_S_MARGIN)
    s_hi = min(255, min(med_s + REID_TURF_ADAPTIVE_S_MARGIN, REID_TURF_ADAPTIVE_S_CAP))
    v_lo = max(0,   med_v - REID_TURF_ADAPTIVE_V_MARGIN)
    v_hi = min(255, med_v + REID_TURF_ADAPTIVE_V_MARGIN)

    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv,
                       np.array([h_lo, s_lo, v_lo], np.uint8),
                       np.array([h_hi, s_hi, v_hi], np.uint8))
    return _apply_turf_component_filter(mask, REID_TURF_ADAPTIVE_MIN_COMPONENT_FRAC)


def turf_fraction_adaptive(bgr_crop: np.ndarray, turf_profile: dict) -> float:
    """Fraction of crop pixels the adaptive mask calls turf (probe/re-score convenience)."""
    mask = _build_turf_mask_adaptive(bgr_crop, turf_profile)
    n_pixels = mask.shape[0] * mask.shape[1]
    return int((mask > 0).sum()) / (n_pixels + 1e-6)

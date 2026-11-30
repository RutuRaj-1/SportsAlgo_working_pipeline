# src/exp_det_track/postprocess/reid_quality.py
"""
Appearance-Quality Estimation and Adaptive Fusion for Swin6 Re-ID (Combination 13).

Provides:
1. Appearance-Quality Estimation:
   Multi-signal, interpretable evaluation of appearance reliability for tracklet pairs:
   - Part visibility and joint-part observation
   - Part-level feature consistency/agreement
   - Crop scale (height) and resolution
   - Detection confidence
   - Observation volume (temporal sample count)
   - Hard finiteness and non-zero validity checks

2. Adaptive Appearance/Motion Fusion:
   Dynamically modulates appearance vs. motion cost influence:
     S_combined = alpha(q) * S_app + w_spatial(q) * S_spatial + w_temporal(q) * S_temporal
   where alpha(q) = w_app * beta(q), and alpha(q) + w_spatial(q) + w_temporal(q) == 1.0.
   When appearance evidence is low-quality, appearance influence is gracefully suppressed,
   preventing spurious long-distance associations without overriding spatial/temporal gates.

3. Structured Diagnostic Logging:
   Complete per-candidate tracking audit records (scores, quality, weights, acceptance).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.exp_det_track.postprocess.reid_appearance import (
    APP_VIS_THRESH,
    TrackAppearance,
    part_cosines,
)


# Explicit quality category thresholds
QUALITY_HIGH_THRESH: float = 0.70
QUALITY_MED_THRESH: float = 0.40


def categorize_quality(q: float) -> str:
    """Map continuous quality score q in [0, 1] to documented category."""
    if q <= 0.0 or not np.isfinite(q):
        return "INVALID"
    if q >= QUALITY_HIGH_THRESH:
        return "HIGH"
    if q >= QUALITY_MED_THRESH:
        return "MEDIUM"
    return "LOW"


@dataclass
class QualityComponents:
    """Interpretable sub-components of the pairwise appearance quality score."""
    q_valid: bool
    q_part: float
    q_scale: float
    q_conf: float
    q_vol: float
    q_total: float
    category: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ObservationQualityComponents:
    """
    Interpretable sub-components of an INDIVIDUAL observation crop's appearance quality.
    Strictly decoupled from pairwise match probability.
    """
    is_valid: bool
    q_scale: float               # Bounding box scale score in [0, 1]
    q_parts: float               # Part visibility and usable coverage score in [0, 1]
    q_conf: float                # Detector confidence score in [0, 1]
    q_blur: float                # Image sharpness / blur score in [0, 1]
    q_geom: float                # Non-truncation and non-contamination score in [0, 1]
    q_app: float                 # Final bounded appearance quality score in [0, 1]
    category: str                # "HIGH", "MEDIUM", "LOW", "INVALID"
    reason: str                  # Audit reason code
    crop_height: float
    usable_parts_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_observation_appearance_quality(
    embed_valid: bool,
    embedding: Optional[Sequence[float]] = None,
    part_visibility: Optional[Sequence[float]] = None,
    crop_height: float = 0.0,
    crop_width: float = 0.0,
    detector_confidence: float = 1.0,
    blur_var: Optional[float] = None,
    trunc_frac: Optional[float] = None,
    multi_person: bool = False,
    num_parts: int = 6,
    embed_dim_per_part: int = 512,
    h_min_thresh: float = 96.0,
    h_target: float = 180.0,
    vis_thresh: float = 0.20,
    w_scale: float = 0.35,
    w_parts: float = 0.35,
    w_conf: float = 0.15,
    w_blur: float = 0.10,
    w_geom: float = 0.05,
) -> Tuple[float, ObservationQualityComponents]:
    """
    Compute bounded appearance quality q_app in [0, 1] for an individual observation.

    Signals evaluated:
      1. Crop Scale (Height): Scaled from h_min_thresh (96px) to h_target (180px).
      2. Part Visibility: Usable part count (visibility >= vis_thresh) and mean part confidence.
      3. Upstream Detector Confidence: Quality of detector localisation.
      4. Image Sharpness: Laplacian blur variance.
      5. Geometric Integrity: Truncation at frame boundaries and multi-person containment.

    Returns:
        (q_app, components) where q_app in [0.0, 1.0].
    """
    # 1. Hard validity gating
    if not embed_valid or crop_height < h_min_thresh:
        reason = "BELOW_MIN_HEIGHT" if crop_height < h_min_thresh else "EMBED_INVALID"
        comps = ObservationQualityComponents(
            is_valid=False,
            q_scale=0.0,
            q_parts=0.0,
            q_conf=float(np.clip(detector_confidence, 0.0, 1.0)),
            q_blur=0.0,
            q_geom=0.0,
            q_app=0.0,
            category="INVALID",
            reason=reason,
            crop_height=float(crop_height),
            usable_parts_count=0,
        )
        return 0.0, comps

    # 2. Embedding tensor sanity (finiteness and non-zero norm)
    if embedding is not None:
        arr = np.asarray(embedding, dtype=np.float32)
        expected_len = num_parts * embed_dim_per_part
        if len(arr) != expected_len or not np.all(np.isfinite(arr)) or float(np.linalg.norm(arr)) < 1e-6:
            comps = ObservationQualityComponents(
                is_valid=False,
                q_scale=0.0,
                q_parts=0.0,
                q_conf=float(np.clip(detector_confidence, 0.0, 1.0)),
                q_blur=0.0,
                q_geom=0.0,
                q_app=0.0,
                category="INVALID",
                reason="NON_FINITE_OR_ZERO_NORM",
                crop_height=float(crop_height),
                usable_parts_count=0,
            )
            return 0.0, comps

    # 3. Scale score: reward height above threshold towards target
    q_scale = float(np.clip((crop_height - h_min_thresh) / max(1e-4, h_target - h_min_thresh), 0.0, 1.0))

    # 4. Part visibility score
    usable_count = 0
    q_parts = 0.0
    if part_visibility is not None and len(part_visibility) > 0:
        vis_arr = np.asarray(part_visibility, dtype=np.float32)
        has_active_vis = bool((vis_arr > 0.0).any())
        if has_active_vis:
            usable_mask = vis_arr >= vis_thresh
            usable_count = int(np.sum(usable_mask))
            cov_ratio = float(usable_count / max(1, num_parts))
            mean_vis = float(np.mean(vis_arr[usable_mask])) if usable_count > 0 else 0.0
            q_parts = float(np.clip(0.6 * cov_ratio + 0.4 * mean_vis, 0.0, 1.0))
        else:
            # Fallback when visibility head is zero-filled in artifact (unmasked mode)
            usable_count = num_parts
            q_parts = 0.5
    else:
        # Fallback if visibility vector missing but embedding valid
        q_parts = 0.5
        usable_count = num_parts

    # 5. Detector confidence score
    q_conf = float(np.clip(detector_confidence, 0.0, 1.0))

    # 6. Blur score (Laplacian variance saturation at 120.0)
    if blur_var is not None and blur_var >= 0.0:
        q_blur = float(np.clip(blur_var / 120.0, 0.0, 1.0))
    else:
        q_blur = 1.0

    # 7. Geometric integrity (truncation and multi-person penalties)
    trunc_pen = float(np.clip(trunc_frac, 0.0, 1.0)) if trunc_frac is not None else 0.0
    multi_pen = 0.40 if multi_person else 0.0
    q_geom = float(np.clip(1.0 - trunc_pen - multi_pen, 0.0, 1.0))

    # 8. Weighted combination
    w_sum = w_scale + w_parts + w_conf + w_blur + w_geom
    raw_q = (w_scale * q_scale + w_parts * q_parts + w_conf * q_conf + w_blur * q_blur + w_geom * q_geom) / max(1e-4, w_sum)
    q_app = float(np.clip(raw_q, 0.0, 1.0))
    category = categorize_quality(q_app)

    comps = ObservationQualityComponents(
        is_valid=True,
        q_scale=q_scale,
        q_parts=q_parts,
        q_conf=q_conf,
        q_blur=q_blur,
        q_geom=q_geom,
        q_app=q_app,
        category=category,
        reason="VALID_DESCRIPTOR",
        crop_height=float(crop_height),
        usable_parts_count=usable_count,
    )
    return q_app, comps


def compute_appearance_quality(
    app_a: Optional[TrackAppearance],
    app_b: Optional[TrackAppearance],
    meta_a: Optional[Dict[str, Any]] = None,
    meta_b: Optional[Dict[str, Any]] = None,
    vis_thresh: float = APP_VIS_THRESH,
    min_app_count: int = 3,
    w_part: float = 0.50,
    w_scale: float = 0.20,
    w_conf: float = 0.15,
    w_vol: float = 0.15,
    h_min_thresh: float = 96.0,
    h_target: float = 180.0,
    vol_sat: int = 20,
) -> Tuple[float, QualityComponents]:
    """
    Compute bounded appearance quality q in [0, 1] for a candidate tracklet pair.

    Signals utilized:
    1. Finiteness & Validity: Rejects NaNs, Infs, zero-norm embeddings, or missing descriptors.
    2. Minimum Observation Count: Requires at least min_app_count valid crops.
    3. Part Visibility & Part Agreement:
       - When part visibility values are informative (>0), evaluates joint visibility.
       - When visibility is degenerate/unmasked, evaluates cosine agreement across parts.
    4. Crop Scale / Resolution: Rewards crops above the detection scale floor towards target height.
    5. Detection Confidence: Accounts for upstream detector confidence.
    6. Volume Saturation: Accounts for temporal sample depth up to saturation ceiling.

    Returns:
        (q, components) where q in [0.0, 1.0].
    """
    meta_a = meta_a or {}
    meta_b = meta_b or {}

    # Check 1: Descriptor presence
    if app_a is None or app_b is None:
        comp = QualityComponents(
            q_valid=False, q_part=0.0, q_scale=0.0, q_conf=0.0, q_vol=0.0,
            q_total=0.0, category="INVALID", reason="missing_appearance",
        )
        return 0.0, comp

    # Check 2: Minimum valid observations
    n_app_a = int(meta_a.get("n_app", 1 if app_a is not None else 0))
    n_app_b = int(meta_b.get("n_app", 1 if app_b is not None else 0))
    n_min_app = min(n_app_a, n_app_b)
    if n_min_app < min_app_count:
        comp = QualityComponents(
            q_valid=False, q_part=0.0, q_scale=0.0, q_conf=0.0, q_vol=0.0,
            q_total=0.0, category="INVALID", reason=f"below_min_app_count({n_min_app}<{min_app_count})",
        )
        return 0.0, comp

    emb_a, vis_a = app_a
    emb_b, vis_b = app_b

    # Check 3: Numerical finiteness
    if not (np.isfinite(emb_a).all() and np.isfinite(emb_b).all() and
            np.isfinite(vis_a).all() and np.isfinite(vis_b).all()):
        comp = QualityComponents(
            q_valid=False, q_part=0.0, q_scale=0.0, q_conf=0.0, q_vol=0.0,
            q_total=0.0, category="INVALID", reason="non_finite_features",
        )
        return 0.0, comp

    # Check 4: Non-zero part norms
    norm_a = np.linalg.norm(emb_a, axis=1)
    norm_b = np.linalg.norm(emb_b, axis=1)
    if (norm_a < 1e-6).any() or (norm_b < 1e-6).any():
        comp = QualityComponents(
            q_valid=False, q_part=0.0, q_scale=0.0, q_conf=0.0, q_vol=0.0,
            q_total=0.0, category="INVALID", reason="zero_norm_embeddings",
        )
        return 0.0, comp

    # Signal A: Part visibility / Part agreement
    k_parts = len(vis_a)
    has_active_visibility = bool((vis_a > 0.0).any() or (vis_b > 0.0).any())
    if has_active_visibility:
        # Informative visibility head available
        min_v = np.minimum(np.clip(vis_a, 0.0, 1.0), np.clip(vis_b, 0.0, 1.0))
        q_mean_vis = float(min_v.mean())
        n_joint = float(((vis_a > vis_thresh) & (vis_b > vis_thresh)).sum())
        q_joint_ratio = n_joint / max(1.0, float(k_parts))
        q_part = 0.5 * q_mean_vis + 0.5 * q_joint_ratio
    else:
        # Fallback to multi-part consistency across the K body parts
        p_cos = part_cosines(emb_a, emb_b)
        q_agree = float((p_cos >= 0.50).mean())
        q_cont = float(np.clip(p_cos, 0.0, 1.0).mean())
        q_part = 0.5 * q_agree + 0.5 * q_cont

    q_part = float(np.clip(q_part, 0.0, 1.0))

    # Signal B: Crop scale / height
    mean_h_a = float(meta_a.get("mean_h", h_min_thresh))
    mean_h_b = float(meta_b.get("mean_h", h_min_thresh))
    h_min = min(mean_h_a, mean_h_b)
    h_span = max(1.0, h_target - h_min_thresh)
    q_scale = float(np.clip((h_min - h_min_thresh) / h_span, 0.0, 1.0))

    # Signal C: Detection confidence
    conf_a = float(meta_a.get("mean_conf", 0.50))
    conf_b = float(meta_b.get("mean_conf", 0.50))
    conf_min = min(conf_a, conf_b)
    # Typical confidence interval: [0.40, 0.85]
    q_conf = float(np.clip((conf_min - 0.40) / 0.45, 0.0, 1.0))

    # Signal D: Observation volume
    vol_span = max(1.0, float(vol_sat - min_app_count))
    q_vol = float(np.clip((float(n_min_app) - float(min_app_count)) / vol_span, 0.0, 1.0))

    # Weighted combination
    w_sum = w_part + w_scale + w_conf + w_vol
    if w_sum <= 0.0:
        w_sum = 1.0

    q_total = float(np.clip((w_part * q_part + w_scale * q_scale + w_conf * q_conf + w_vol * q_vol) / w_sum, 0.0, 1.0))
    cat = categorize_quality(q_total)

    comp = QualityComponents(
        q_valid=True,
        q_part=q_part,
        q_scale=q_scale,
        q_conf=q_conf,
        q_vol=q_vol,
        q_total=q_total,
        category=cat,
        reason="ok",
    )
    return q_total, comp


def adaptive_fusion(
    c_app: float,
    c_spatial: float,
    c_temporal: float,
    q: float,
    w_app: float = 0.60,
    w_spatial: float = 0.25,
    w_temporal: float = 0.15,
    quality_floor: float = 0.0,
) -> Tuple[float, float, float, float]:
    """
    Compute adaptively fused association cost with dynamic weight allocation.

    Formulation:
      beta(q) = clip((q - floor) / (1 - floor), 0, 1)
      alpha(q) = w_app * beta(q)
      rem = 1.0 - alpha(q)
      w_spatial(q) = rem * (w_spatial / (w_spatial + w_temporal))
      w_temporal(q) = rem * (w_temporal / (w_spatial + w_temporal))
      cost = alpha(q) * c_app + w_spatial(q) * c_spatial + w_temporal(q) * c_temporal

    Guarantees:
      - alpha(q) + w_spatial(q) + w_temporal(q) == 1.0
      - Higher quality q increases appearance influence up to w_app.
      - Lower quality q gracefully redirects weight to motion/spatial consistency.
      - All inputs c_* in [0, 1] produce cost in [0, 1].

    Returns:
        (fused_cost, alpha, effective_w_spatial, effective_w_temporal)
    """
    # Defensive bounds
    c_app = float(np.clip(c_app, 0.0, 1.0))
    c_spatial = float(np.clip(c_spatial, 0.0, 1.0))
    c_temporal = float(np.clip(c_temporal, 0.0, 1.0))
    q = float(np.clip(q, 0.0, 1.0))

    denom = max(1e-6, 1.0 - quality_floor)
    beta = float(np.clip((q - quality_floor) / denom, 0.0, 1.0))

    alpha = w_app * beta
    rem = max(0.0, 1.0 - alpha)

    w_mot_base = w_spatial + w_temporal
    if w_mot_base > 1e-9:
        eff_w_spatial = rem * (w_spatial / w_mot_base)
        eff_w_temporal = rem * (w_temporal / w_mot_base)
    else:
        eff_w_spatial = rem * 0.5
        eff_w_temporal = rem * 0.5

    fused_cost = alpha * c_app + eff_w_spatial * c_spatial + eff_w_temporal * c_temporal
    return float(fused_cost), float(alpha), float(eff_w_spatial), float(eff_w_temporal)


@dataclass
class CandidateDiagnostic:
    """Diagnostic telemetry for an association candidate pair."""
    src_id: int
    dst_id: int
    dt: int
    disp: float
    speed: float
    cos_sim: float
    sim_mode: str
    q: float
    q_category: str
    alpha: float
    eff_w_spatial: float
    eff_w_temporal: float
    c_app: float
    c_spatial: float
    c_temporal: float
    cost: float
    eligible: bool
    accepted: bool
    rejection_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

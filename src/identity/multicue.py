"""Phase 8A: reliability-aware multi-cue relationship features, tracklet quality diagnostics and bounded historical
appearance retrieval (shadow mode; every parameter UNCALIBRATED_HEURISTIC; no score is a probability).

Contract ``relationship_features_v1``: every candidate relationship (earlier -> later, job-scoped TrackletRefs)
carries one block per cue -- appearance, temporal, spatial_continuity, motion_direction, boundary_reentry,
scale_consistency, camera_motion, team, jersey -- each with ``available``, ``score`` in [-1, 1] (soft evidence;
``None`` when unavailable, never invented), ``reliability`` in [0, 1], ``flags`` and ``missing_reason``.

Ground truths about this pipeline that shape the cues:
* No camera-motion, homography or pitch calibration exists in the CV outputs, so every image-position cue is
  ``CAMERA_DEPENDENT`` and only ever soft, low-reliability evidence; there is no pixel-speed hard rejection.
* No per-tracklet team or jersey labels exist, so those cues are unavailable (the contract can carry them later).
* Only genuine (non-synthetic) Stage 9 observations and the authoritative media clock are used.

Fusion (profile ``MULTICUE_EXPERIMENTAL_V1``): ``ranking_score = appearance + sum_c w_c * r_c * s_c`` over available
non-appearance cues. With every extra weight at zero it equals the appearance similarity exactly, so ordering and
grouping reproduce the appearance-only baseline. The LEGACY profile never reaches this module.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
from pydantic import BaseModel, Field

RELATIONSHIP_FEATURES_SCHEMA = "relationship_features_v1"
MULTICUE_ALGORITHM_VERSION = "1.0.0"
HISTORICAL_RETRIEVAL_VERSION = "1.0.0"
PARAMETER_STATUS = "UNCALIBRATED_HEURISTIC"
CAMERA_UNAVAILABLE_REASON = "NO_CAMERA_MOTION_HOMOGRAPHY_OR_PITCH_CALIBRATION_IN_PIPELINE_OUTPUTS"
EXTRA_CUES = ("temporal", "spatial_continuity", "motion_direction", "boundary_reentry", "scale_consistency")


class CueWeights(BaseModel):
    temporal: float = Field(0.02, ge=0.0, le=1.0)
    spatial_continuity: float = Field(0.04, ge=0.0, le=1.0)
    motion_direction: float = Field(0.02, ge=0.0, le=1.0)
    boundary_reentry: float = Field(0.02, ge=0.0, le=1.0)
    scale_consistency: float = Field(0.02, ge=0.0, le=1.0)
    team: float = Field(0.0, ge=0.0, le=1.0)      # contract slots; no trusted source exists yet
    jersey: float = Field(0.0, ge=0.0, le=1.0)


class HistoricalRetrievalConfig(BaseModel):
    """Bounded long-gap retrieval, independent of the rolling 30 s recent-tracklet cache."""
    enabled: bool = False
    mode: Literal["RETROSPECTIVE", "CAUSAL"] = "RETROSPECTIVE"
    as_of_timestamp: Optional[float] = Field(None, ge=0.0)
    short_window_seconds: float = Field(30.0, gt=0.0)      # gaps at or below belong to the recent path
    horizon_seconds: float = Field(300.0, gt=0.0)
    top_k: int = Field(3, ge=1, le=20)
    max_targets_per_query: int = Field(60, ge=1, le=500)
    min_appearance_similarity: float = Field(0.80, ge=0.0, le=1.0)
    parameter_status: Literal["UNCALIBRATED_HEURISTIC"] = PARAMETER_STATUS


class SpatialScales(BaseModel):
    speed_scale_heights_per_second: float = Field(4.0, gt=0.0)   # ~ sprint speed in body heights / s
    boundary_margin_fraction: float = Field(0.03, ge=0.0, le=0.2)
    end_window_seconds: float = Field(1.0, gt=0.0)
    temporal_reference_seconds: float = Field(60.0, gt=0.0)
    scale_log_reference: float = Field(math.log(2.5), gt=0.0)


@dataclass(frozen=True)
class TrackObservations:
    """Genuine observations of one tracklet in frame order (boxes in image pixels)."""
    frames: np.ndarray       # (n,) int
    seconds: np.ndarray      # (n,) float, media clock
    boxes: np.ndarray        # (n, 4) x1, y1, x2, y2


def _rel(level: str) -> float:
    return {"HIGH": 1.0, "MEDIUM": 0.5, "LOW": 0.25, "VERY_LOW": 0.1, "UNAVAILABLE": 0.0}[level]


def _cue(available: bool, score: Optional[float] = None, reliability: float = 0.0, *, flags: Sequence[str] = (),
         missing_reason: Optional[str] = None, **detail: Any) -> Dict[str, Any]:
    if not available:
        return {"available": False, "score": None, "reliability": 0.0, "flags": sorted(flags),
                "missing_reason": missing_reason or "UNAVAILABLE", **detail}
    return {"available": True, "score": round(float(max(-1.0, min(1.0, score))), 4), "reliability": round(reliability, 4),
            "flags": sorted(flags), "missing_reason": None, **detail}


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


# ---------------------------------------------------------------------------------------------------------------
# End-of-track motion summaries
# ---------------------------------------------------------------------------------------------------------------
def end_summary(obs: TrackObservations, end: Literal["tail", "head"], frame_size: Tuple[int, int],
                scales: SpatialScales) -> Dict[str, Any]:
    """Position (feet: bottom-centre), robust velocity (median of per-step velocities over media time), box height
    and frame-boundary proximity over the first/last ``end_window_seconds`` of genuine observations."""
    if obs.frames.size == 0:
        return {"available": False, "missing_reason": "NO_GENUINE_OBSERVATIONS"}
    if end == "tail":
        sel = obs.seconds >= obs.seconds[-1] - scales.end_window_seconds
    else:
        sel = obs.seconds <= obs.seconds[0] + scales.end_window_seconds
    t, b = obs.seconds[sel], obs.boxes[sel]
    feet = np.stack([(b[:, 0] + b[:, 2]) / 2.0, b[:, 3]], axis=1)
    heights = b[:, 3] - b[:, 1]
    anchor = feet[-1] if end == "tail" else feet[0]
    height = float(np.median(heights))
    w, h = frame_size
    margin_x, margin_y = scales.boundary_margin_fraction * w, scales.boundary_margin_fraction * h
    box = b[-1] if end == "tail" else b[0]
    boundary_available = w > 0 and h > 0
    sides = [s for s, near in (("left", box[0] <= margin_x), ("right", box[2] >= w - margin_x),
                               ("top", box[1] <= margin_y), ("bottom", box[3] >= h - margin_y)) if near] \
        if boundary_available else []
    out: Dict[str, Any] = {"available": True, "position": [round(float(anchor[0]), 2), round(float(anchor[1]), 2)],
                           "box_height": round(height, 2), "observations": int(t.size),
                           "window_seconds": round(float(t[-1] - t[0]), 3) if t.size else 0.0,
                           "boundary_sides": sides, "boundary_available": boundary_available}
    dt = np.diff(t)
    ok = dt > 1e-6
    if t.size < 3 or ok.sum() < 2:
        out.update(velocity=None, velocity_reliability="UNAVAILABLE", velocity_missing_reason="TOO_FEW_OBSERVATIONS")
        return out
    v = np.diff(feet, axis=0)[ok] / dt[ok][:, None]
    vel = np.median(v, axis=0)
    span = float(t[-1] - t[0])
    out.update(velocity=[round(float(vel[0]), 3), round(float(vel[1]), 3)],
               velocity_reliability="MEDIUM" if t.size >= 5 and span >= 0.3 else "LOW",
               velocity_missing_reason=None)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Relationship features
# ---------------------------------------------------------------------------------------------------------------
def relationship_features(*, appearance: Mapping[str, Any], earlier: Mapping[str, Any], later: Mapping[str, Any],
                          tail: Mapping[str, Any], head: Mapping[str, Any], clock_verified: bool,
                          retrieval_path: str, scales: SpatialScales,
                          quality: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """``earlier``/``later``: {tracklet_id, first/last_genuine_seconds, first/last_frame_seconds}. ``tail``/``head``:
    end summaries of earlier/later. Pure and deterministic."""
    gap = later["first_genuine_seconds"] - earlier["last_genuine_seconds"]
    full_gap = None
    if later.get("first_frame_seconds") is not None and earlier.get("last_frame_seconds") is not None:
        full_gap = later["first_frame_seconds"] - earlier["last_frame_seconds"]
    cues: Dict[str, Any] = {}
    # Appearance (base; never weighted away).
    vs, pc = appearance.get("valid_sample_count") or 0, appearance.get("prototype_count") or 0
    level = "HIGH" if vs >= 3 and pc >= 3 else "MEDIUM" if vs >= 2 and pc >= 2 else "LOW"
    flags = []
    if appearance.get("used_unmasked_fallback"):
        flags.append("UNMASKED_FALLBACK")
    if appearance.get("visibility_mask_status") == "ALL_ZERO_UNAVAILABLE":
        flags.append("VISIBILITY_UNAVAILABLE")
    if appearance.get("ambiguity_flag"):
        flags.append("RECONCILIATION_AMBIGUITY_FLAG")
    sim = appearance.get("appearance_similarity")
    cues["appearance"] = _cue(sim is not None, sim if sim is not None else 0.0, _rel(level), flags=flags,
                              missing_reason="NO_COMPATIBLE_VALID_EMBEDDINGS", similarity=sim,
                              best_exemplar_similarity=appearance.get("best_exemplar_similarity"),
                              median_pair_similarity=appearance.get("median_pair_similarity"),
                              medoid_similarity=appearance.get("medoid_similarity"),
                              valid_sample_count=vs, prototype_count=pc, reliability_level=level)
    # Temporal prior (soft; short gaps slightly favoured; not a window limit).
    cues["temporal"] = _cue(gap > 0, 1.0 - 2.0 * _clip01(gap / scales.temporal_reference_seconds),
                            _rel("HIGH" if clock_verified else "MEDIUM"),
                            flags=[] if clock_verified else ["NOMINAL_FPS_UNVERIFIED_CLOCK"],
                            missing_reason="NOT_CHRONOLOGICALLY_ORDERED", genuine_gap_seconds=round(gap, 3),
                            full_extent_gap_seconds=None if full_gap is None else round(full_gap, 3),
                            earlier_duration_seconds=round(earlier["last_genuine_seconds"] - earlier["first_genuine_seconds"], 3),
                            later_duration_seconds=round(later["last_genuine_seconds"] - later["first_genuine_seconds"], 3))
    cam = ["CAMERA_DEPENDENT"]
    gap_level = "MEDIUM" if gap <= 2.0 else "LOW" if gap <= 10.0 else "VERY_LOW"
    if tail.get("available") and head.get("available"):
        d = np.subtract(head["position"], tail["position"])
        mean_h = max(1e-6, (tail["box_height"] + head["box_height"]) / 2.0)
        d_norm = float(np.linalg.norm(d)) / mean_h
        implied = d_norm / max(gap, 0.25)
        cues["spatial_continuity"] = _cue(True, 1.0 - 2.0 * _clip01(implied / scales.speed_scale_heights_per_second),
                                          _rel(gap_level), flags=cam,
                                          displacement_box_heights=round(d_norm, 3),
                                          implied_speed_box_heights_per_second=round(implied, 3))
        if tail.get("velocity") is not None and gap <= 10.0 and d_norm > 0.5:
            v = np.asarray(tail["velocity"])
            nv = float(np.linalg.norm(v))
            if nv > 1e-6:
                cos = float(np.dot(v, d) / (nv * float(np.linalg.norm(d))))
                level = "LOW" if tail["velocity_reliability"] == "MEDIUM" else "VERY_LOW"
                cues["motion_direction"] = _cue(True, cos, _rel(level), flags=cam,
                                                exit_velocity_px_per_s=tail["velocity"], cosine=round(cos, 4))
            else:
                cues["motion_direction"] = _cue(False, missing_reason="STATIONARY_AT_EXIT", flags=cam)
        else:
            reason = ("NO_RELIABLE_EXIT_VELOCITY" if tail.get("velocity") is None else
                      "GAP_TOO_LONG_FOR_DIRECTION" if gap > 10.0 else "DISPLACEMENT_TOO_SMALL")
            cues["motion_direction"] = _cue(False, missing_reason=reason, flags=cam)
        if not (tail.get("boundary_available", True) and head.get("boundary_available", True)):
            cues["boundary_reentry"] = _cue(False, missing_reason="FRAME_SIZE_UNKNOWN", flags=cam)
        elif tail["boundary_sides"]:
            same = bool(set(tail["boundary_sides"]) & set(head["boundary_sides"]))
            score = 1.0 if same else (-0.5 if head["boundary_sides"] else 0.0)
            cues["boundary_reentry"] = _cue(True, score, _rel("LOW"), flags=cam, exit_sides=tail["boundary_sides"],
                                            entry_sides=head["boundary_sides"])
        else:
            cues["boundary_reentry"] = _cue(False, missing_reason="EXIT_NOT_AT_FRAME_BOUNDARY", flags=cam,
                                            entry_sides=head["boundary_sides"])
        ratio = head["box_height"] / max(1e-6, tail["box_height"])
        cues["scale_consistency"] = _cue(True, 1.0 - 2.0 * _clip01(abs(math.log(max(ratio, 1e-6))) / scales.scale_log_reference),
                                         _rel("LOW"), flags=cam + ["PERSPECTIVE_DEPENDENT"],
                                         scale_ratio=round(ratio, 3))
    else:
        reason = tail.get("missing_reason") or head.get("missing_reason") or "NO_GENUINE_OBSERVATIONS"
        for name in ("spatial_continuity", "motion_direction", "boundary_reentry", "scale_consistency"):
            cues[name] = _cue(False, missing_reason=reason, flags=cam)
    cues["camera_motion"] = _cue(False, missing_reason=CAMERA_UNAVAILABLE_REASON)
    cues["team"] = _cue(False, missing_reason="NO_TRUSTED_TRACKLET_TEAM_LABELS")
    cues["jersey"] = _cue(False, missing_reason="NO_JERSEY_NUMBER_RECOGNITION")
    q = quality or {}
    warnings = sorted({f"{side}:{flag}" for side, tid in (("earlier", earlier["tracklet_id"]), ("later", later["tracklet_id"]))
                       for flag in (q.get(tid) or {}).get("review_flags", [])})
    return {"schema": RELATIONSHIP_FEATURES_SCHEMA, "retrieval_path": retrieval_path, "cues": cues,
            "tracklet_quality_warnings": warnings,
            "positions": {"earlier_exit": tail.get("position"), "later_entry": head.get("position"),
                          "earlier_exit_velocity": tail.get("velocity"), "later_entry_velocity": head.get("velocity"),
                          "earlier_box_height": tail.get("box_height"), "later_box_height": head.get("box_height")}}


def fuse(features: Mapping[str, Any], weights: CueWeights) -> Dict[str, Any]:
    """Explainable reliability-weighted score. Missing cues contribute nothing and are listed."""
    cues = features["cues"]
    base = cues["appearance"]["similarity"]
    if base is None:
        return {"ranking_score": None, "terms": {}, "missing": sorted(c for c, v in cues.items() if not v["available"])}
    terms, missing = {}, []
    for name in EXTRA_CUES + ("team", "jersey"):
        cue, w = cues[name], getattr(weights, name)
        if not cue["available"]:
            missing.append(name)
            continue
        if w == 0.0:
            continue
        terms[name] = round(w * cue["reliability"] * cue["score"], 6)
    # Without active terms the score IS the appearance similarity (exact, so the baseline ordering is reproduced).
    score = round(base + sum(terms.values()), 6) if terms else base
    return {"ranking_score": score, "appearance": base, "terms": terms,
            "missing": sorted(missing + ["camera_motion"]), "parameter_status": PARAMETER_STATUS}


# ---------------------------------------------------------------------------------------------------------------
# Tracklet quality diagnostics (non-destructive)
# ---------------------------------------------------------------------------------------------------------------
def tracklet_quality(obs: TrackObservations, sample_features: Sequence[Any], evidence_eligible: bool, *,
                     min_observations: int = 10, appearance_inconsistency_cosine: float = 0.5,
                     scale_jump_ratio: float = 1.6, motion_jump_box_heights: float = 1.5,
                     human_issues: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """Heuristic flags only (UNCALIBRATED_HEURISTIC); an appearance change is never declared an identity switch."""
    flags, details = [], {}
    n = int(obs.frames.size)
    if n < min_observations:
        flags.append("LOW_OBSERVATION_COUNT")
    if not evidence_eligible:
        flags.append("POOR_VISUAL_EVIDENCE")
    if n >= 2:
        heights = obs.boxes[:, 3] - obs.boxes[:, 1]
        step = np.diff(obs.frames)
        close = step <= 2
        ratio = np.maximum(heights[1:], 1e-6) / np.maximum(heights[:-1], 1e-6)
        jumps = np.where(close & ((ratio > scale_jump_ratio) | (ratio < 1 / scale_jump_ratio)))[0]
        if jumps.size:
            flags.append("ABRUPT_SCALE_CHANGE")
            details["scale_jump_frames"] = [int(obs.frames[i + 1]) for i in jumps[:5]]
        feet = np.stack([(obs.boxes[:, 0] + obs.boxes[:, 2]) / 2.0, obs.boxes[:, 3]], axis=1)
        disp = np.linalg.norm(np.diff(feet, axis=0), axis=1) / np.maximum((heights[1:] + heights[:-1]) / 2, 1e-6)
        mj = np.where(close & (disp > motion_jump_box_heights))[0]
        if mj.size:
            flags.append("MOTION_DISCONTINUITY")
            details["motion_jump_frames"] = [int(obs.frames[i + 1]) for i in mj[:5]]
    feats = [f for f in sample_features if f is not None]
    if len(feats) >= 2:
        from src.exp_det_track.postprocess.reid_appearance import masked_cosine_with_unmasked_fallback

        sims = []
        for i in range(len(feats)):
            for j in range(i + 1, len(feats)):
                c, mode = masked_cosine_with_unmasked_fallback(feats[i], feats[j])
                if mode != "abstain" and math.isfinite(c):
                    sims.append(float(c))
        if sims:
            details["intra_tracklet_cosine_min"] = round(min(sims), 4)
            details["intra_tracklet_cosine_median"] = round(float(np.median(sims)), 4)
            if min(sims) < appearance_inconsistency_cosine:
                flags.append("INCONSISTENT_APPEARANCE_SAMPLES")
    if human_issues:
        flags.append("HUMAN_REVIEW_ISSUE")
        details["human_issues"] = [dict(i) for i in human_issues]
    review = sorted(set(flags) & {"ABRUPT_SCALE_CHANGE", "MOTION_DISCONTINUITY", "INCONSISTENT_APPEARANCE_SAMPLES",
                                  "HUMAN_REVIEW_ISSUE"})
    return {"status": "REVIEW_REQUIRED" if review else ("LIMITED" if flags else "OK"), "flags": sorted(flags),
            "review_flags": review, "genuine_observations": n, "details": details,
            "parameter_status": PARAMETER_STATUS}


# ---------------------------------------------------------------------------------------------------------------
# Bounded historical retrieval
# ---------------------------------------------------------------------------------------------------------------
def historical_candidates(samples: Mapping[str, Sequence[Tuple[Dict[str, Any], Any]]],
                          spans: Mapping[str, Tuple[float, float]], config: HistoricalRetrievalConfig, *,
                          existing_pairs: Iterable[Tuple[str, str]] = (), expected_checkpoint: Optional[str] = None
                          ) -> Dict[str, Any]:
    """Long-gap (> short window, <= horizon) appearance retrieval over verified samples of ONE job.

    ``samples``: tracklet -> [(sample item, feature tuple)]; ``spans``: tracklet -> (first, last) genuine seconds.
    Targets always end before the query starts (no future evidence). CAUSAL mode additionally restricts queries and
    query samples to ``as_of_timestamp``. Per query at most ``max_targets_per_query`` comparisons (nearest in time
    first) and ``top_k`` results at or above ``min_appearance_similarity``."""
    from .reconciliation import compare_tracklet_evidence

    stats = {"enabled": config.enabled, "version": HISTORICAL_RETRIEVAL_VERSION, "queries": 0, "comparisons": 0,
             "candidates": 0, "capped_queries": 0, "feature_space": "COMPATIBLE", "disabled_reason": None}
    if not config.enabled:
        stats["disabled_reason"] = "DISABLED_BY_CONFIGURATION"
        return {"candidates": [], "stats": stats}
    checkpoints = {item.get("checkpoint_sha256") for rows in samples.values() for item, _ in rows}
    if len(checkpoints) > 1 or (expected_checkpoint and checkpoints and checkpoints != {expected_checkpoint}):
        stats.update(feature_space="INCOMPATIBLE", disabled_reason="FEATURE_SPACE_INCOMPATIBLE")
        return {"candidates": [], "stats": stats}
    existing = {tuple(sorted(p)) for p in existing_pairs}
    as_of = config.as_of_timestamp if config.mode == "CAUSAL" else None
    if config.mode == "CAUSAL" and as_of is None:
        stats.update(disabled_reason="CAUSAL_REQUIRES_AS_OF_TIMESTAMP")
        return {"candidates": [], "stats": stats}
    out = []
    eligible = sorted(t for t in samples if t in spans and samples[t])
    # Bounded enumeration (Phase 8B): targets indexed by genuine end time; each query binary-searches its window
    # (short_window, horizon] and walks back from the nearest end, stopping at max_targets_per_query -- O(log N + cap)
    # per query instead of a scan of every tracklet.
    import bisect

    by_end = sorted(eligible, key=lambda t: (spans[t][1], t))
    enumerated = [0]   # diagnostic only (kept out of persisted content so existing runs stay byte-identical)
    ends = [spans[t][1] for t in by_end]
    for query in sorted(eligible, key=lambda t: (spans[t][0], t)):
        q_first = spans[query][0]
        if as_of is not None and q_first > as_of:
            continue
        q_samples = [(i, f) for i, f in samples[query]
                     if as_of is None or float(i.get("timestamp_seconds", 0.0)) <= as_of]
        if not q_samples:
            continue
        # The index only narrows a slightly widened window; the exact original predicate decides membership below.
        lo = bisect.bisect_left(ends, q_first - config.horizon_seconds - 1e-6)
        hi = bisect.bisect_right(ends, q_first - config.short_window_seconds + 1e-6)
        cap, picked, i = config.max_targets_per_query, [], hi - 1
        while i >= lo:   # nearest end first; stop after cap+1 picks, keeping every tie at the boundary
            t = by_end[i]
            if len(picked) > cap and spans[t][1] != spans[picked[-1]][1]:
                break
            i -= 1
            enumerated[0] += 1
            if t != query and tuple(sorted((t, query))) not in existing \
                    and config.short_window_seconds < q_first - spans[t][1] <= config.horizon_seconds:
                picked.append(t)
        targets = sorted(picked, key=lambda t: (q_first - spans[t][1], t))
        if len(targets) > cap:
            stats["capped_queries"] += 1
            targets = targets[:cap]
        stats["queries"] += 1
        scored = []
        for target in targets:
            stats["comparisons"] += 1
            result = compare_tracklet_evidence(q_samples, samples[target])
            if result is None or result["appearance_similarity"] < config.min_appearance_similarity:
                continue
            scored.append((result["appearance_similarity"], target, result))
        scored.sort(key=lambda s: (-s[0], s[1]))
        ambiguous = len(scored) > 1 and scored[0][0] - scored[1][0] < 0.04   # top two within the run's margin
        for rank, (sim, target, result) in enumerate(scored[:config.top_k], 1):
            gap = q_first - spans[target][1]
            out.append({"source_tracklet_id": query, "target_tracklet_id": target, "candidate_rank": rank,
                        "candidate_id": "hc_" + hashlib.sha256(f"{query}|{target}".encode()).hexdigest()[:16],
                        "retrieval_path": "HISTORICAL", "genuine_temporal_gap_seconds": round(gap, 6),
                        "ambiguity_flag": ambiguous and rank <= 2,
                        **{k: result[k] for k in ("appearance_similarity", "best_exemplar_similarity",
                                                  "median_pair_similarity", "medoid_similarity", "valid_sample_count",
                                                  "prototype_count", "used_unmasked_fallback", "visibility_mask_status",
                                                  "comparison_method")}})
    stats["candidates"] = len(out)
    return {"candidates": out, "stats": stats, "enumerated_targets": enumerated[0]}


__all__ = ["CAMERA_UNAVAILABLE_REASON", "CueWeights", "HISTORICAL_RETRIEVAL_VERSION", "HistoricalRetrievalConfig",
           "MULTICUE_ALGORITHM_VERSION", "PARAMETER_STATUS", "RELATIONSHIP_FEATURES_SCHEMA", "SpatialScales",
           "TrackObservations", "end_summary", "fuse", "historical_candidates", "relationship_features",
           "tracklet_quality"]

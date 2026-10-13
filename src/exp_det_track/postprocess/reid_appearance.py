# src/exp_det_track/postprocess/reid_appearance.py
"""
Arm-E appearance metric — SINGLE SOURCE OF TRUTH for the §4b casual re-acq consumer.

Arm E (owner-eval winner, FINDINGS §16.3): the 8-part BPBReID Occluded-Duke embedding, visibility
head IGNORED at the cross-tracklet comparison, metric = equal-weight MEAN COSINE over the parts.
Temporal aggregation per tracklet is visibility-WEIGHTED (per-part frame mean weighted by the
per-frame part visibility), then each part vector is L2-normalized.

This module holds the EXACT math the owner-verified probe scored 92 % with. `scripts/probe_bpbreid/
build_label_tool.py` (hence `score_labels.py`) imports `aggregate_track_parts` / `mean_cosine` /
`part_cosines` from here, so the wired production path and the offline eval share one implementation —
re-running `score_labels.py` re-proves the 92 % against THIS code. Do not fork the math.

Numpy-only; no torch / cv2 / pandas import at module scope so it is cheap to import in Stage 6.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

# A per-track appearance descriptor: (part_embeddings[K, D] L2-normalized, mean_visibility[K]).
TrackAppearance = Tuple[np.ndarray, np.ndarray]


def part_cosines(q_parts: np.ndarray, g_parts: np.ndarray) -> np.ndarray:
    """Per-part cosine between two already-L2-normalized part matrices [K, D] -> [K].

    (Equivalent to the probe's ``cosp``: rows are unit vectors, so the dot product is the cosine.)
    """
    return np.sum(q_parts * g_parts, axis=1)


def aggregate_track_parts(embeddings: np.ndarray, visibilities: np.ndarray) -> TrackAppearance:
    """Visibility-weighted per-part temporal aggregation for one tracklet (probe's ``aP``).

    Args:
        embeddings  : [N, K, D] — per-frame, per-part embedding vectors for the tracklet.
        visibilities: [N, K]    — per-frame, per-part visibility scores in [0, 1].

    Returns:
        (parts[K, D] L2-normalized per part, mean_visibility[K]).
    """
    v = np.clip(visibilities, 0, 1)
    K, D = embeddings.shape[1], embeddings.shape[2]
    parts = np.zeros((K, D), np.float32)
    for k in range(K):
        w = v[:, k]
        w = w if w.sum() > 1e-9 else np.ones(len(w))          # all-masked part -> unweighted mean
        ak = np.average(embeddings[:, k, :], 0, weights=w)
        n = np.linalg.norm(ak)
        parts[k] = ak / n if n > 1e-9 else ak
    return parts, v.mean(0)


def mean_cosine(a: TrackAppearance, b: TrackAppearance) -> float:
    """Arm-E similarity: equal-weight MEAN cosine over the K parts, visibility IGNORED (probe's ``E_``)."""
    return float(part_cosines(a[0], b[0]).mean())


# Cross-tracklet visibility threshold for the masked metric (probe's ``VIS`` in build_label_tool.py).
APP_VIS_THRESH = 0.5


def masked_mean_cosine(a: TrackAppearance, b: TrackAppearance, vis_thresh: float = APP_VIS_THRESH) -> float:
    """Vis-WEIGHTED similarity: mean cosine over the parts BOTH tracklets see (probe's ``M_``).

    The in-domain swin6 model has a working visibility head, so masking the cross-tracklet comparison
    to jointly-visible parts BEATS the equal-weight ``mean_cosine`` (session-29 Part C.2: 91.7% vs
    86.3%; the occ-duke "vis-free wins" result does NOT transfer to an in-domain vis head). Numerically
    IDENTICAL to build_label_tool's ``M_`` at the same threshold, so the wired consumer reproduces the
    offline swin6 eval. Returns NaN when no part is jointly visible (mask empty) — the caller treats
    a NaN like an absent descriptor and ABSTAINS (motion-only), never vetoes or proposes on it.
    """
    m = (a[1] > vis_thresh) & (b[1] > vis_thresh)
    if not m.any():
        return float("nan")
    return float(part_cosines(a[0], b[0])[m].mean())


def masked_cosine_with_unmasked_fallback(
    a: Optional[TrackAppearance], b: Optional[TrackAppearance], vis_thresh: float = APP_VIS_THRESH,
) -> Tuple[float, str]:
    """SINGLE SOURCE for the Lever-1 Part-A fallback: masked cosine, falling back to the unmasked mean.

    Returns ``(cos, mode)`` where mode is one of:
      * ``"masked"``   — ``masked_mean_cosine`` was valid (>=1 jointly-visible part); cos is that value.
      * ``"unmasked"`` — the masked metric ABSTAINED (NaN: no jointly-visible part) but BOTH descriptors
                          exist; cos is the UNMASKED ``mean_cosine`` (all K parts, visibility ignored).
      * ``"abstain"``  — a descriptor is absent on either side; cos is NaN, callers must not veto/propose.

    Shared by ``aflink.py`` (§4b Part-A veto — applies its own masked vs unmasked floor per ``mode``) and
    the §3 in-tracker veto (applies the single ``REID_INTRACK_VETO_FLOOR`` to cos whenever mode != abstain).
    ONE implementation of the fallback so the two consumers never diverge.
    """
    if a is None or b is None:
        return float("nan"), "abstain"
    m = masked_mean_cosine(a, b, vis_thresh)
    if not np.isnan(m):
        return float(m), "masked"
    return float(mean_cosine(a, b)), "unmasked"


# --- Probe-facing aliases (build_label_tool.py imports these exact names) ---
aP = aggregate_track_parts
E_ = mean_cosine
cosp = part_cosines


def build_track_appearance(
    tracks_df,
    emb_by_key: Dict[Tuple[int, int], TrackAppearance],
    log=None,
    crop_gate: Optional[Dict[Tuple[int, int], Tuple[bool, float]]] = None,
    min_kept: int = 0,
) -> Tuple[Dict[int, TrackAppearance], Dict[str, int]]:
    """Aggregate one arm-E descriptor per track_id from its ORIGINAL-box detections.

    Joins each track's ``(frame_id, src_det_idx)`` rows (box_source == "original") to the Stage-2b
    embedding table, stacks the per-frame (K, D) part embeddings, and aggregates with
    ``aggregate_track_parts``. Tracks whose detections all fall below the Stage-2b crop gate
    (``embed_valid == False`` ⇒ absent from ``emb_by_key``) yield no descriptor and are ABSTAINED
    (the caller keeps them motion-only). Every abstain is loud-logged.

    G1 CROP-QUALITY GATE (Stage-6 half of the 2b/6 seam). When ``crop_gate`` is provided (built by
    ``load_crop_gate`` from the Stage-2b measurement columns), per-track low-quality crops are DROPPED
    before aggregation, subject to the X3 volume floor (FINDINGS §20.6: temporal averaging over VOLUME
    is the signal — starving a track below ~10 crops is worse than dirty-but-numerous). The floor:
    keep every un-flagged crop; if that leaves fewer than ``min_kept``, keep the LEAST-BAD flagged
    crops (lowest ``crop_badness``) back up to the floor. ``crop_gate is None`` (gate OFF, or Stage-2b
    columns absent) ⇒ this whole path is skipped and the aggregation is byte-identical to before.

    Args:
        tracks_df : Stage-6 input DataFrame (frame_id, track_id, box_source, src_det_idx).
        emb_by_key: {(frame_id, det_idx): (part_embeddings[K, D], part_visibility[K])} for the
                    EMBED-VALID detections only (built by ``load_embeddings``).
        log       : optional logger for loud per-track abstain + crop-gate accounting.
        crop_gate : optional {(frame_id, det_idx): (flagged, badness)} from ``load_crop_gate``. None ⇒
                    gate inactive (byte-identical path).
        min_kept  : per-track quality floor (REID_CROP_GATE_MIN_KEPT). Only consulted when crop_gate set.

    Returns:
        (track_app, stats). stats always carries {"n_tracks","n_with_app","n_abstain","n_dets_used",
        "n_dets_gated"}; when crop_gate is active it also carries {"n_dets_crop_gated",
        "n_tracks_floor_triggered", "crop_gate_per_track"} where crop_gate_per_track maps
        track_id -> (n_before, n_after, n_flagged, n_kept_back) for the volume-cost distribution.
    """
    track_app: Dict[int, TrackAppearance] = {}
    n_dets_used = n_dets_gated = 0
    n_dets_crop_gated = 0
    n_tracks_floor_triggered = 0
    crop_gate_per_track: Dict[int, Tuple[int, int, int, int]] = {}
    orig = tracks_df[tracks_df["box_source"] == "original"]
    n_tracks = int(orig["track_id"].nunique())
    abstained = []
    for tid, grp in orig.groupby("track_id"):
        # dets: list of (emb[K,D], vis[K], flagged, badness) for this track's embed-valid detections.
        dets = []
        for r in grp.itertuples(index=False):
            key = (int(r.frame_id), int(r.src_det_idx))
            ea = emb_by_key.get(key)
            if ea is None:
                n_dets_gated += 1          # below REID_MIN_BBOX_H at Stage 2b (embed_valid False) or unmatched
                continue
            if crop_gate is not None:
                fg = crop_gate.get(key, (False, -1.0))
                dets.append((ea[0], ea[1], bool(fg[0]), float(fg[1])))
            else:
                dets.append((ea[0], ea[1], False, -1.0))
        if not dets:
            abstained.append(int(tid)); continue

        if crop_gate is not None:
            n_before = len(dets)
            unflagged = [d for d in dets if not d[2]]
            flagged_sorted = sorted((d for d in dets if d[2]), key=lambda d: d[3])  # least-bad first
            n_need = max(0, min_kept - len(unflagged))     # how many flagged to keep to reach the floor
            kept = unflagged + flagged_sorted[:n_need]     # X3 quality-floor: never starve below min_kept
            n_kept_back = min(n_need, len(flagged_sorted))
            n_dropped = n_before - len(kept)
            n_dets_crop_gated += n_dropped
            if n_kept_back > 0:
                n_tracks_floor_triggered += 1
            crop_gate_per_track[int(tid)] = (n_before, len(kept), len(flagged_sorted), n_kept_back)
            if log is not None and n_dropped > 0:
                log.warning(
                    "[AFLink][CROP-GATE] track %d: %d crops -> %d kept (dropped %d flagged; "
                    "%d least-bad kept back for the min_kept=%d floor).",
                    int(tid), n_before, len(kept), n_dropped, n_kept_back, min_kept,
                )
            if not kept:                                   # only if min_kept<=0 and all crops flagged
                abstained.append(int(tid)); continue
        else:
            kept = dets

        embs = [d[0] for d in kept]
        viss = [d[1] for d in kept]
        n_dets_used += len(embs)
        track_app[int(tid)] = aggregate_track_parts(np.asarray(embs), np.asarray(viss))
    stats = {
        "n_tracks": n_tracks,
        "n_with_app": len(track_app),
        "n_abstain": len(abstained),
        "n_dets_used": n_dets_used,
        "n_dets_gated": n_dets_gated,
    }
    if crop_gate is not None:
        stats["n_dets_crop_gated"] = n_dets_crop_gated
        stats["n_tracks_floor_triggered"] = n_tracks_floor_triggered
        stats["crop_gate_per_track"] = crop_gate_per_track
    if log is not None and abstained:
        log.warning(
            "[AFLink][APP] %d/%d tracks have NO valid arm-E embedding (all dets below "
            "REID_MIN_BBOX_H crop gate) -> appearance ABSTAINS (motion-only) for: %s",
            len(abstained), n_tracks, sorted(abstained),
        )
    if crop_gate is not None and log is not None:
        log.warning(
            "[AFLink][CROP-GATE] ON: dropped %d low-quality crops across %d tracks; "
            "%d tracks hit the min_kept=%d floor (least-bad crops kept back to avoid starvation).",
            n_dets_crop_gated, len(crop_gate_per_track), n_tracks_floor_triggered, min_kept,
        )
    return track_app, stats


def load_embeddings(emb_df) -> Dict[Tuple[int, int], TrackAppearance]:
    """Build the {(frame_id, det_idx): (parts[K, D], vis[K])} map from a Stage-2b embeddings frame.

    Uses EMBED-VALID rows only (mirrors the probe's ``load``); the flat ``embedding`` column is
    reshaped to (K, D) with K = len(part_visibility).
    """
    d = emb_df[emb_df["embed_valid"]]
    out: Dict[Tuple[int, int], TrackAppearance] = {}
    for x in d.itertuples(index=False):
        vv = np.asarray(x.part_visibility, np.float32)
        ee = np.asarray(x.embedding, np.float32).reshape(len(vv), -1)
        out[(int(x.frame_id), int(x.det_idx))] = (ee, vv)
    return out


def load_crop_gate(emb_df) -> Optional[Dict[Tuple[int, int], Tuple[bool, float]]]:
    """Build the {(frame_id, det_idx): (crop_flagged, crop_badness)} map from the G1 crop-gate columns.

    Returns None when the Stage-2b embeddings were produced with the gate OFF (columns absent) — the
    caller then treats the gate as inactive and ``build_track_appearance`` runs its byte-identical path.
    Embed-valid rows only (mirrors ``load_embeddings``): rows the producer never cropped carry sentinel
    values and are absent from ``emb_by_key`` anyway.
    """
    if "crop_flagged" not in emb_df.columns or "crop_badness" not in emb_df.columns:
        return None
    d = emb_df[emb_df["embed_valid"]]
    out: Dict[Tuple[int, int], Tuple[bool, float]] = {}
    for x in d.itertuples(index=False):
        out[(int(x.frame_id), int(x.det_idx))] = (bool(x.crop_flagged), float(x.crop_badness))
    return out

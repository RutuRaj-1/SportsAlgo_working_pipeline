"""
Prompt 05: Long-Gap Reappearance Matching & Shadow-Mode Player Identity Reconciliation.

Reuses Prompt 03 verified tracklet evidence, Prompt 04 hierarchical PlayerIdentityMemory
and RollingAppearanceMemory, Swin6 part-cosine comparisons, and MatchCalibrator safety
guarantees without modifying Stage 1-9 Parquets, rewriting tracklet IDs, or auto-confirming
canonical player identities.
"""

from __future__ import annotations

import hashlib
import json
import math
from enum import Enum
from pathlib import Path
from time import perf_counter
from typing import Any, Callable, Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from src.exp_det_track.identity_reconciliation import ReconciliationMode
from src.exp_det_track.match_calibrator import AssociationDecision, MatchCalibrator
from src.exp_det_track.postprocess.identity_memory import exemplar_peer_scores
from src.exp_det_track.postprocess.reid_appearance import masked_cosine_with_unmasked_fallback
from src.pipeline.image_artifacts import atomic_write
from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)
from .evidence_access import load_evidence, output_directory
from .evidence_contracts import EVIDENCE_MANIFEST
from .evidence_provenance import STAGE2B, STAGE9, artifact_hash
from .identity_lock import identity_write_section
from .media_clock import evidence_timestamp_mismatches, resolve_media_clock
from .human_review import IdentityDecisionState, get_job_decision_state_map, list_review_audit_history
from .memory_sources import feature_space, load_tracklet_evidence
from .player_memory import PlayerIdentityMemory, _digest, decision_state_revision
from .identity_events import TRACKLET_PAIR_CONSTRAINT
from .rolling_memory import ChronologicalRollingReplay, GenuineRetentionIndex, MemoryPolicy, json_bytes
from .tracklet_layer import make_tracklet_id
from .roster_manager import RosterManager

RECONCILIATION_SCHEMA_VERSION = "1.0.0"
# Algorithm revision of candidate generation. Part of every run signature, so runs produced by an earlier
# algorithm are never reused as current runs and are reported STALE_ALGORITHM_VERSION.
#   1.0.0 (implicit, no field): RETROSPECTIVE Path 1 replayed the rolling cache to the end of the match (D1).
#   2.1.0: Path 1 uses one chronological sweep; each query sees the cache as of its own first_seen time.
#          Temporal validity (gap/overlap/co-presence) uses the full tracklet-index extent, not crop times.
#   2.2.0: Rolling-cache expiry is anchored on the tracklet's last genuine (non-synthetic) Stage 9 observation,
#          not on its last evidence-crop capture time (R6). Falls back to crop time, reported, when unavailable.
#   2.3.0: Path 1 applies projected tracklet<->tracklet decisions: active cannot-links and link/cannot-link
#          conflicts are excluded (both modes); accepted links are annotated (RETROSPECTIVE only).
RECONCILIATION_ALGORITHM_VERSION = "2.4.0"  # 2.4.0: one media clock (D20); short window on the genuine gap
DEFAULT_AMBIGUITY_MARGIN = 0.04


class ReconciliationCandidateType(str, Enum):
    PLAYER_REAPPEARANCE_CANDIDATE = "PLAYER_REAPPEARANCE_CANDIDATE"
    TRACKLET_REAPPEARANCE_CANDIDATE = "TRACKLET_REAPPEARANCE_CANDIDATE"


class ReconciliationDecisionState(str, Enum):
    PLAYER_REAPPEARANCE_CANDIDATE = "PLAYER_REAPPEARANCE_CANDIDATE"
    TRACKLET_REAPPEARANCE_CANDIDATE = "TRACKLET_REAPPEARANCE_CANDIDATE"
    HUMAN_CONFIRMED_ASSOCIATION = "HUMAN_CONFIRMED_ASSOCIATION"
    UNRESOLVED_IDENTITY = "UNRESOLVED_IDENTITY"
    REJECTED_ASSOCIATION = "REJECTED_ASSOCIATION"
    INELIGIBLE_EVIDENCE = "INELIGIBLE_EVIDENCE"


class ReconciliationConfig(BaseModel):
    reconciliation_mode: Literal["CAUSAL", "RETROSPECTIVE"] = "CAUSAL"
    as_of_timestamp: Optional[float] = Field(None, ge=0.0, allow_inf_nan=False)
    max_short_window_seconds: Optional[float] = Field(None, gt=0.0, le=600.0, allow_inf_nan=False)
    top_k: int = Field(5, ge=1, le=25)
    ambiguity_margin: float = Field(DEFAULT_AMBIGUITY_MARGIN, ge=0.0, le=1.0, allow_inf_nan=False)
    min_sample_comparisons: int = Field(1, ge=1, le=10)
    target_tracklet_ids: Optional[List[str]] = None
    force_rebuild: bool = False


class TrackletSpanSummary(BaseModel):
    job_id: str
    tracklet_id: str
    source_track_id: int
    first_seen_frame: int
    last_seen_frame: int
    first_seen_timestamp: float
    last_seen_timestamp: float
    timestamp_source: str
    sample_count: int
    valid_timestamp: bool = True
    invalid_reason: Optional[str] = None
    # Phase 4.2 (D20): genuine (non-synthetic) observation extent on the same media clock; None when unknown.
    first_genuine_timestamp: Optional[float] = None
    last_genuine_timestamp: Optional[float] = None


def _require_valid_ts(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f) or f < 0.0:
        return None
    return f


def _extract_tracklet_span(
    trk_id: str,
    original_track_id: int,
    job_id: str,
    trk_meta: Optional[Dict[str, Any]],
    samples: Sequence[Dict[str, Any]],
    fps_hint: Optional[float] = None,
    clock: Any = None,
    genuine_extent: Optional[Tuple[int, int]] = None,
) -> TrackletSpanSummary:
    """Resolve media timestamps cleanly (decoder PTS -> FPS fallback; reject negative/NaN/inverted).

    Phase 4.2 (D20): with a ``media_clock.MediaClock`` every time is the clock's time of the frame id (sample frames,
    tracklet-index extent frames and the genuine extent), so no two time bases are mixed; stored sample / index
    timestamps are not used.
    """
    if clock is not None:
        return _clock_span(trk_id, original_track_id, job_id, trk_meta, samples, clock, genuine_extent)
    if samples:
        pts_list: List[float] = []
        frame_list: List[int] = []
        sources: Set[str] = set()
        for item in samples:
            fid = int(item["frame_id"])
            frame_list.append(fid)
            ts = _require_valid_ts(item.get("timestamp_seconds"))
            if ts is None:
                if fps_hint and fps_hint > 0 and math.isfinite(fps_hint):
                    ts = float(fid) / float(fps_hint)
                    sources.add("nominal_fps_fallback")
                else:
                    return TrackletSpanSummary(
                        job_id=job_id,
                        tracklet_id=trk_id,
                        source_track_id=int(original_track_id),
                        first_seen_frame=min(frame_list),
                        last_seen_frame=max(frame_list),
                        first_seen_timestamp=0.0,
                        last_seen_timestamp=0.0,
                        timestamp_source="invalid",
                        sample_count=len(samples),
                        valid_timestamp=False,
                        invalid_reason="INVALID_TIMESTAMP_DATA",
                    )
            else:
                sources.add(str(item.get("timestamp_source") or "decoder_pts"))
            pts_list.append(ts)

        f0 = min(frame_list)
        f1 = max(frame_list)
        t0 = min(pts_list)
        t1 = max(pts_list)
        # Evidence crops (<= 5 per tracklet) cover only part of a tracklet. Temporal validity (gap, overlap,
        # co-presence) must use the tracklet's full Stage 9 extent, otherwise tracklets that were on screen
        # at the same time can look sequential. Widen to the tracklet-index extent when it is valid.
        idx_f0, idx_f1 = (trk_meta or {}).get("first_frame"), (trk_meta or {}).get("last_frame")
        idx_t0 = _require_valid_ts((trk_meta or {}).get("first_timestamp_s"))
        idx_t1 = _require_valid_ts((trk_meta or {}).get("last_timestamp_s"))
        if (
            isinstance(idx_f0, int) and isinstance(idx_f1, int) and 0 <= idx_f0 <= idx_f1
            and idx_t0 is not None and idx_t1 is not None and idx_t0 <= idx_t1
        ):
            f0, f1 = min(f0, idx_f0), max(f1, idx_f1)
            t0, t1 = min(t0, idx_t0), max(t1, idx_t1)
            sources.add("tracklet_index_extent")
        if t1 < t0:
            return TrackletSpanSummary(
                job_id=job_id,
                tracklet_id=trk_id,
                source_track_id=int(original_track_id),
                first_seen_frame=f0,
                last_seen_frame=f1,
                first_seen_timestamp=t0,
                last_seen_timestamp=t1,
                timestamp_source="invalid",
                sample_count=len(samples),
                valid_timestamp=False,
                invalid_reason="INVALID_TIMESTAMP_ORDER",
            )
        return TrackletSpanSummary(
            job_id=job_id,
            tracklet_id=trk_id,
            source_track_id=int(original_track_id),
            first_seen_frame=f0,
            last_seen_frame=f1,
            first_seen_timestamp=t0,
            last_seen_timestamp=t1,
            timestamp_source="+".join(sorted(sources)),
            sample_count=len(samples),
            valid_timestamp=True,
        )

    # Fallback from tracklets_index metadata when no eligible samples exist
    f0 = int((trk_meta or {}).get("first_frame", 0))
    f1 = int((trk_meta or {}).get("last_frame", f0))
    t0 = _require_valid_ts((trk_meta or {}).get("first_timestamp_s"))
    t1 = _require_valid_ts((trk_meta or {}).get("last_timestamp_s"))
    if t0 is None or t1 is None:
        if fps_hint and fps_hint > 0 and math.isfinite(fps_hint):
            t0 = float(f0) / float(fps_hint)
            t1 = float(f1) / float(fps_hint)
            ts_src = "nominal_fps_fallback"
        else:
            return TrackletSpanSummary(
                job_id=job_id,
                tracklet_id=trk_id,
                source_track_id=int(original_track_id),
                first_seen_frame=f0,
                last_seen_frame=f1,
                first_seen_timestamp=0.0,
                last_seen_timestamp=0.0,
                timestamp_source="unavailable",
                sample_count=0,
                valid_timestamp=False,
                invalid_reason="UNAVAILABLE_TIMESTAMP_DATA",
            )
    else:
        ts_src = "tracklet_index_timestamps"

    if t1 < t0:
        return TrackletSpanSummary(
            job_id=job_id,
            tracklet_id=trk_id,
            source_track_id=int(original_track_id),
            first_seen_frame=f0,
            last_seen_frame=f1,
            first_seen_timestamp=t0,
            last_seen_timestamp=t1,
            timestamp_source="invalid",
            sample_count=0,
            valid_timestamp=False,
            invalid_reason="INVALID_TIMESTAMP_ORDER",
        )
    return TrackletSpanSummary(
        job_id=job_id,
        tracklet_id=trk_id,
        source_track_id=int(original_track_id),
        first_seen_frame=f0,
        last_seen_frame=f1,
        first_seen_timestamp=t0,
        last_seen_timestamp=t1,
        timestamp_source=ts_src,
        sample_count=0,
        valid_timestamp=True,
    )


def _clock_span(trk_id, original_track_id, job_id, trk_meta, samples, clock, genuine_extent):
    frames = [int(item["frame_id"]) for item in samples]
    idx_f0, idx_f1 = (trk_meta or {}).get("first_frame"), (trk_meta or {}).get("last_frame")
    if isinstance(idx_f0, int) and isinstance(idx_f1, int) and 0 <= idx_f0 <= idx_f1:
        frames += [idx_f0, idx_f1]
    if genuine_extent is not None:
        frames += list(genuine_extent)
    source = f"media_clock:{clock.status}"
    if not frames:
        return TrackletSpanSummary(job_id=job_id, tracklet_id=trk_id, source_track_id=int(original_track_id),
                                   first_seen_frame=0, last_seen_frame=0, first_seen_timestamp=0.0,
                                   last_seen_timestamp=0.0, timestamp_source="unavailable", sample_count=0,
                                   valid_timestamp=False, invalid_reason="UNAVAILABLE_TIMESTAMP_DATA")
    f0, f1 = min(frames), max(frames)
    t0, t1 = clock.seconds(f0), clock.seconds(f1)
    g0 = g1 = None
    if genuine_extent is not None:
        g0, g1 = clock.seconds(genuine_extent[0]), clock.seconds(genuine_extent[1])
    times = [t0, t1] + ([g0, g1] if genuine_extent is not None else [])
    if not all(math.isfinite(t) and t >= 0 for t in times) or t1 < t0:
        return TrackletSpanSummary(job_id=job_id, tracklet_id=trk_id, source_track_id=int(original_track_id),
                                   first_seen_frame=f0, last_seen_frame=f1, first_seen_timestamp=0.0,
                                   last_seen_timestamp=0.0, timestamp_source="invalid", sample_count=len(samples),
                                   valid_timestamp=False, invalid_reason="INVALID_TIMESTAMP_DATA")
    return TrackletSpanSummary(job_id=job_id, tracklet_id=trk_id, source_track_id=int(original_track_id),
                               first_seen_frame=f0, last_seen_frame=f1, first_seen_timestamp=round(t0, 9),
                               last_seen_timestamp=round(t1, 9), timestamp_source=source, sample_count=len(samples),
                               valid_timestamp=True,
                               first_genuine_timestamp=None if g0 is None else round(g0, 9),
                               last_genuine_timestamp=None if g1 is None else round(g1, 9))


def validate_temporal_compatibility(
    first_span: TrackletSpanSummary,
    second_span: TrackletSpanSummary,
    *,
    max_gap_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Validate chronological sequential order vs overlap / zero / negative gaps.
    Sequential reappearance requires first tracklet ending strictly before second begins
    (gap_seconds > 0 and first.last_seen_frame < second.first_seen_frame).
    """
    if not first_span.valid_timestamp or not second_span.valid_timestamp:
        return {
            "compatible": False,
            "reason": first_span.invalid_reason or second_span.invalid_reason or "INVALID_TIMESTAMP_DATA",
            "gap_seconds": None,
            "overlap_frames": 0,
            "overlap_seconds": 0.0,
        }

    overlap_f0 = max(int(first_span.first_seen_frame), int(second_span.first_seen_frame))
    overlap_f1 = min(int(first_span.last_seen_frame), int(second_span.last_seen_frame))
    overlap_frames = max(0, overlap_f1 - overlap_f0 + 1)

    overlap_t0 = max(float(first_span.first_seen_timestamp), float(second_span.first_seen_timestamp))
    overlap_t1 = min(float(first_span.last_seen_timestamp), float(second_span.last_seen_timestamp))
    overlap_seconds = max(0.0, round(overlap_t1 - overlap_t0, 6))

    gap_seconds = round(float(second_span.first_seen_timestamp) - float(first_span.last_seen_timestamp), 6)

    if overlap_frames > 0 or overlap_seconds > 1e-6 or int(second_span.first_seen_frame) <= int(first_span.last_seen_frame):
        # Classify simultaneous overlap vs ordering inversion
        if overlap_frames > 0 or (
            float(second_span.first_seen_timestamp) < float(first_span.last_seen_timestamp)
            and float(second_span.last_seen_timestamp) > float(first_span.first_seen_timestamp)
        ):
            reason = "TEMPORAL_OVERLAP_CONFLICT"
        elif gap_seconds < 0.0:
            reason = "NEGATIVE_TEMPORAL_GAP"
        else:
            reason = "ZERO_FRAME_OR_TIMESTAMP_GAP"
        return {
            "compatible": False,
            "reason": reason,
            "gap_seconds": gap_seconds,
            "overlap_frames": int(overlap_frames),
            "overlap_seconds": float(overlap_seconds),
        }

    if gap_seconds <= 0.0:
        return {
            "compatible": False,
            "reason": "NON_POSITIVE_TEMPORAL_GAP",
            "gap_seconds": gap_seconds,
            "overlap_frames": int(overlap_frames),
            "overlap_seconds": float(overlap_seconds),
        }

    if max_gap_seconds is not None and gap_seconds > float(max_gap_seconds) + 1e-9:
        return {
            "compatible": False,
            "reason": "EXCEEDED_SHORT_WINDOW",
            "gap_seconds": gap_seconds,
            "overlap_frames": 0,
            "overlap_seconds": 0.0,
        }

    return {
        "compatible": True,
        "reason": None,
        "gap_seconds": gap_seconds,
        "overlap_frames": 0,
        "overlap_seconds": 0.0,
    }


def validate_frames_and_times_disjoint(
    span_a: TrackletSpanSummary,
    span_b: TrackletSpanSummary,
) -> Dict[str, Any]:
    """Symmetric non-overlap check used for multi-tracklet confirmed player identity compatibility."""
    ov_f0 = max(int(span_a.first_seen_frame), int(span_b.first_seen_frame))
    ov_f1 = min(int(span_a.last_seen_frame), int(span_b.last_seen_frame))
    overlap_frames = max(0, ov_f1 - ov_f0 + 1)

    ov_t0 = max(float(span_a.first_seen_timestamp), float(span_b.first_seen_timestamp))
    ov_t1 = min(float(span_a.last_seen_timestamp), float(span_b.last_seen_timestamp))
    overlap_seconds = max(0.0, round(ov_t1 - ov_t0, 6))

    has_overlap = bool(overlap_frames > 0 or overlap_seconds > 1e-6)
    return {
        "disjoint": not has_overlap,
        "overlap_frames": int(overlap_frames),
        "overlap_seconds": float(overlap_seconds),
    }


def compare_tracklet_evidence(
    query_samples: Sequence[Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]],
    target_prototypes: Sequence[Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]],
    *,
    min_sample_comparisons: int = 1,
) -> Optional[Dict[str, Any]]:
    """
    Compare query tracklet samples against target prototypes/samples using the existing
    `masked_cosine_with_unmasked_fallback` similarity contract + medoid anchor check.

    Formula:
      - For each query sample q_i, take best cosine across target prototypes p_j:
            b_i = max_j cosine(q_i, p_j)
      - Aggregate with `median(b_i)` so one blurry/occluded query frame cannot hijack
        the score while genuine multi-viewpoint prototypes can each match matching views.
      - Compute `best_exemplar_similarity = max_ij cosine(q_i, p_j)`, `medoid_similarity`
        between query medoid and target best/medoid, and gallery-split maxima
        (`confirmed_prototype_similarity`, `static_reference_similarity`).
    """
    if not query_samples or not target_prototypes:
        return None

    per_query_best: List[float] = []
    all_pair_sims: List[float] = []
    modes: Set[str] = set()
    query_vis_statuses: Set[str] = set()
    target_vis_statuses: Set[str] = set()
    prototype_comparisons: List[Dict[str, Any]] = []
    best_pair_by_target: Dict[int, Dict[str, Any]] = {}
    confirmed_sims: List[float] = []
    static_sims: List[float] = []
    valid_pair_count = 0

    for q_idx, (q_item, q_feat) in enumerate(query_samples):
        if q_feat is None:
            continue
        query_vis_statuses.add(str(q_item.get("visibility_mask_status") or "UNKNOWN"))
        q_sims: List[float] = []
        for p_idx, (p_item, p_feat) in enumerate(target_prototypes):
            if p_feat is None:
                continue
            target_vis_statuses.add(str(p_item.get("visibility_mask_status") or "UNKNOWN"))
            cos_val, mode = masked_cosine_with_unmasked_fallback(q_feat, p_feat)
            if mode == "abstain" or not math.isfinite(cos_val):
                continue
            c = float(cos_val)
            valid_pair_count += 1
            modes.add(mode)
            q_sims.append(c)
            all_pair_sims.append(c)
            coll = str(p_item.get("collection") or "RECENT_TRACKLET")
            if coll == "CONFIRMED_TRACKLET":
                confirmed_sims.append(c)
            elif coll == "STATIC_REFERENCE":
                static_sims.append(c)
            prev_best = best_pair_by_target.get(p_idx)
            if prev_best is None or c > prev_best["similarity"]:
                best_pair_by_target[p_idx] = {
                    "collection": coll,
                    "prototype_ref_id": p_item.get("asset_id") or p_item.get("sample_id") or f"proto_{p_idx}",
                    "source_tracklet_id": p_item.get("tracklet_id"),
                    "frame_id": p_item.get("frame_id"),
                    "similarity": round(c, 4),
                    "comparison_mode": mode,
                    "visibility_mask_status": p_item.get("visibility_mask_status"),
                    "prototype_selection": p_item.get("prototype_selection"),
                    "suitability": p_item.get("suitability"),
                }
        if q_sims:
            per_query_best.append(max(q_sims))

    if len(per_query_best) < int(min_sample_comparisons) or not all_pair_sims:
        return None

    # Medoid similarity using Prompt 04's exemplar_peer_scores when >= 2 query samples
    q_parts_list = [feat[0] for _, feat in query_samples]
    t_parts_list = [feat[0] for _, feat in target_prototypes]
    if len(q_parts_list) > 1:
        q_med_idx = int(np.argmax(exemplar_peer_scores(q_parts_list, [1.0] * len(q_parts_list))))
    else:
        q_med_idx = 0
    if len(t_parts_list) > 1:
        t_med_idx = int(np.argmax(exemplar_peer_scores(t_parts_list, [1.0] * len(t_parts_list))))
    else:
        t_med_idx = 0

    med_cos, med_mode = masked_cosine_with_unmasked_fallback(
        query_samples[q_med_idx][1], target_prototypes[t_med_idx][1]
    )
    medoid_similarity = round(float(med_cos), 4) if math.isfinite(med_cos) else None

    for p_idx in sorted(best_pair_by_target.keys()):
        prototype_comparisons.append(best_pair_by_target[p_idx])

    all_vis = query_vis_statuses | target_vis_statuses
    unmasked_used = "unmasked" in modes

    return {
        "appearance_similarity": round(float(np.median(per_query_best)), 4),
        "best_exemplar_similarity": round(float(max(all_pair_sims)), 4),
        "median_pair_similarity": round(float(np.median(all_pair_sims)), 4),
        "mean_pair_similarity": round(float(np.mean(all_pair_sims)), 4),
        "medoid_similarity": medoid_similarity,
        "confirmed_prototype_similarity": round(float(max(confirmed_sims)), 4) if confirmed_sims else None,
        "static_reference_similarity": round(float(max(static_sims)), 4) if static_sims else None,
        "comparison_method": "median_over_query_samples_of_max_prototype_cosine",
        "comparison_modes": sorted(modes),
        "medoid_comparison_mode": med_mode,
        "valid_sample_count": len(per_query_best),
        "valid_pair_comparisons": int(valid_pair_count),
        "prototype_count": len(target_prototypes),
        "confirmed_prototype_count": sum(1 for item, _ in target_prototypes if item.get("collection") == "CONFIRMED_TRACKLET"),
        "static_reference_count": sum(1 for item, _ in target_prototypes if item.get("collection") == "STATIC_REFERENCE"),
        "visibility_mask_statuses": sorted(all_vis),
        "visibility_mask_status": "ALL_ZERO_UNAVAILABLE"
        if "ALL_ZERO_UNAVAILABLE" in all_vis
        else ("INVALID_UNAVAILABLE" if "INVALID_UNAVAILABLE" in all_vis else "AVAILABLE"),
        "used_unmasked_fallback": bool(unmasked_used),
        "prototype_comparisons": prototype_comparisons,
    }


class ShadowReconciliationService:
    """
    Production Prompt 05 service orchestrating shadow-mode long-gap candidate retrieval,
    temporal/conflict validation, deterministic multi-prototype comparison, and persistence.
    """

    def __init__(
        self,
        match_id: str,
        *,
        store: Optional[LocalStorageService] = None,
        memory: Optional[PlayerIdentityMemory] = None,
    ) -> None:
        self.store = store or get_local_store()
        self.match = self.store.get_match(match_id)
        self.match_id = match_id
        self.memory = memory or PlayerIdentityMemory(match_id, store=self.store)
        self.root = self.store.safe_resolve(Path("matches") / match_id / "identity_reconciliation")

    def _run_dir(self, run_id: str) -> Path:
        self.store.validate_identifier(run_id, "reconciliation_run_id")
        return self.store.safe_resolve(Path("matches") / self.match_id / "identity_reconciliation" / "runs" / run_id)

    def _latest_ptr_path(self, job_id: str) -> Path:
        self.store.validate_identifier(job_id, "job_id")
        return self.store.safe_resolve(
            Path("matches") / self.match_id / "identity_reconciliation" / "latest_by_job" / f"{job_id}.json"
        )

    def _revalidate_publication(self, out_dir: Path, mem_manifest: Dict[str, Any], evidence_sha: str) -> None:
        """Called under the identity writer lock: refuse to publish a run computed from superseded inputs."""
        current, health = self.memory._load()
        if health != "READY" or not current or current["memory_revision"] != mem_manifest["memory_revision"]:
            raise StorageConflictError(
                "Identity memory changed while reconciliation was running "
                f"(now {health}); the run was not published. Rerun reconciliation."
            )
        if (artifact_hash(out_dir / EVIDENCE_MANIFEST) or "") != evidence_sha:
            raise StorageConflictError(
                "Evidence manifest changed while reconciliation was running; the run was not published."
            )

    @staticmethod
    def _safety_policy_snapshot() -> Dict[str, Any]:
        cal = MatchCalibrator()
        return {
            "calibration_status": AssociationDecision.NOT_CALIBRATED.value,
            "match_calibrator_fitted": bool(cal.is_fitted),
            "match_calibrator_calibrated": bool(cal.is_calibrated),
            "global_reconciliation_mode": ReconciliationMode.SHADOW_MODE.value,
            "shadow_mode": True,
            "auto_confirm_enabled": False,
            "auto_conservative_enabled": False,
            "similarity_is_probability": False,
        }

    def _validate_job_and_memory(
        self,
        job_id: str,
        config: ReconciliationConfig,
    ) -> Tuple[Dict[str, Any], Path, Any, Dict[str, Any], Dict[str, Any]]:
        job = self.store.get_job(job_id, match_id=self.match_id)
        if job.get("pipeline_id") == "input_analysis":
            raise StorageValidationError(f"Job '{job_id}' is an input_analysis job, not a CV tracking job.")

        summary = self.memory.get_memory_summary()
        health = summary.get("memory_health", "UNINITIALIZED")
        if health != "READY":
            raise StorageConflictError(
                f"Identity memory for match '{self.match_id}' is {health}; "
                "rebuild Prompt 04 memory before running reconciliation."
            )

        mem_manifest = self.memory._ready()
        if job_id not in mem_manifest.get("compatible_job_ids", []):
            raise StorageConflictError(
                f"Job '{job_id}' does not share the active compatible feature space or source video of identity memory."
            )

        out_dir = output_directory(self.store, self.match_id, job_id)
        evidence, stale = load_evidence(self.store, self.match_id, job_id, "samples")
        if evidence is None:
            raise StorageNotFoundError(
                f"Verified evidence manifest missing for match '{self.match_id}' job '{job_id}'."
            )
        if stale:
            raise StorageConflictError(
                f"Evidence manifest for job '{job_id}' is stale relative to video/Stage 9/Stage 2b provenance."
            )

        space = feature_space(out_dir, evidence)
        if space is None or space != mem_manifest.get("feature_space"):
            raise StorageConflictError(
                f"Feature space for job '{job_id}' is unverified or incompatible with active identity memory."
            )

        effective_window = (
            float(config.max_short_window_seconds)
            if config.max_short_window_seconds is not None
            else float(mem_manifest["policy"]["identity_memory_short_window_seconds"])
        )
        effective_policy = MemoryPolicy(
            identity_memory_short_window_seconds=effective_window,
            max_short_entries=int(mem_manifest["policy"].get("max_short_entries", 256)),
            short_term_max_bytes=int(mem_manifest["policy"].get("short_term_max_bytes", 1_048_576)),
            max_confirmed_prototypes=int(mem_manifest["policy"].get("max_confirmed_prototypes", 5)),
        )
        return job, out_dir, evidence, mem_manifest, effective_policy.model_dump()

    def retrieve_recent_tracklets(
        self,
        job_id: str,
        *,
        as_of_timestamp: Optional[float] = None,
        mode: Literal["CAUSAL", "RETROSPECTIVE"] = "CAUSAL",
        max_short_window_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Expose bounded rolling cache retrieval reusing Prompt 04 `PlayerIdentityMemory` + configured policy."""
        self.store.get_job(job_id, match_id=self.match_id)
        manifest = self.memory._ready()
        if job_id not in manifest.get("compatible_job_ids", []):
            raise StorageConflictError("Job does not share this identity memory feature space.")
        if mode == "CAUSAL" and as_of_timestamp is None:
            raise StorageValidationError("CAUSAL recent tracklet retrieval requires as_of_timestamp.")
        if as_of_timestamp is not None and (not math.isfinite(float(as_of_timestamp)) or float(as_of_timestamp) < 0.0):
            raise StorageValidationError("as_of_timestamp must be finite and nonnegative.")

        if max_short_window_seconds is None:
            return self.memory.get_recent_tracklets(job_id, as_of_timestamp=as_of_timestamp, mode=mode)

        from .rolling_memory import replay_evidence

        pol_dict = dict(manifest["policy"])
        pol_dict["identity_memory_short_window_seconds"] = float(max_short_window_seconds)
        pol = MemoryPolicy.model_validate(pol_dict)
        cache = replay_evidence(manifest["replay_samples"], self.match_id, job_id, pol, as_of_timestamp, mode)
        return {
            "mode": mode,
            "as_of_timestamp": as_of_timestamp,
            "tracklets": cache.get_recent_tracklets(),
            **cache.get_memory_statistics(),
        }

    def retrieve_confirmed_player_prototypes(
        self,
        player_id: str,
        *,
        expected_feature_space: Dict[str, Any],
        as_of_timestamp: Optional[float] = None,
        query_job_id: Optional[str] = None,
        mode: Literal["CAUSAL", "RETROSPECTIVE"] = "RETROSPECTIVE",
    ) -> Tuple[List[Dict[str, Any]], int]:
        """Retrieve human-confirmed player tracklet prototypes from persistent Prompt 04 gallery."""
        all_protos = self.memory.get_player_prototypes(player_id, expected_feature_space=expected_feature_space)
        kept: List[Dict[str, Any]] = []
        causal_withheld = 0
        for item in all_protos:
            if item.get("collection") != "CONFIRMED_TRACKLET":
                continue
            if mode == "CAUSAL" and as_of_timestamp is not None:
                # Causal rule: confirmed samples from the SAME job cannot leak backward before they occurred
                ts = _require_valid_ts(item.get("timestamp_seconds"))
                if (query_job_id is None or item.get("job_id") == query_job_id) and (ts is None or ts > float(as_of_timestamp) + 1e-9):
                    causal_withheld += 1
                    continue
            kept.append(item)
        return kept, causal_withheld

    def retrieve_static_references(
        self,
        player_id: str,
        *,
        expected_feature_space: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Retrieve pre-match verified individual-player reference prototypes separately from dynamic tracklets."""
        all_protos = self.memory.get_player_prototypes(player_id, expected_feature_space=expected_feature_space)
        return [item for item in all_protos if item.get("collection") == "STATIC_REFERENCE"]

    def validate_cannot_link_history(
        self,
        *,
        query_job_id: str,
        query_tracklet_id: str,
        target_player_id: str,
        cannot_link_records: Sequence[Dict[str, Any]],
        decisions_by_trk: Dict[str, Dict[str, Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        Enforce Prompt 04 cannot-link history and active tracklet decision rejections.
        Preserves prior rejection review_id; if later reassigned explicitly to another/same player,
        only blocks unless current active decision explicitly overrode to target_player_id via reassign.
        """
        active_dec = decisions_by_trk.get(query_tracklet_id) or {}
        if (
            active_dec.get("action") == "reassign"
            and active_dec.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED"}
            and active_dec.get("assigned_player_id") == target_player_id
        ):
            return None

        for cl in cannot_link_records:
            if (
                cl.get("job_id") == query_job_id
                and cl.get("tracklet_id") == query_tracklet_id
                and cl.get("player_id") == target_player_id
            ):
                return {
                    "blocked": True,
                    "reason": "CANNOT_LINK_REJECTED",
                    "prior_rejection_review_id": cl.get("review_id"),
                    "prior_rejection_timestamp": cl.get("timestamp"),
                    "prior_rejection_notes": cl.get("reason"),
                }

        if target_player_id in set(active_dec.get("rejected_player_ids") or []):
            return {
                "blocked": True,
                "reason": "CANNOT_LINK_REJECTED",
                "prior_rejection_review_id": active_dec.get("review_id"),
                "prior_rejection_timestamp": active_dec.get("timestamp"),
                "prior_rejection_notes": active_dec.get("notes"),
            }
        return None

    def validate_identity_conflicts(
        self,
        *,
        query_tracklet_id: str,
        query_span: TrackletSpanSummary,
        target_player_id: str,
        decisions_by_trk: Dict[str, Dict[str, Any]],
        confirmed_spans_by_player: Dict[str, List[TrackletSpanSummary]],
        cannot_link_records: Sequence[Dict[str, Any]],
        query_job_id: str,
    ) -> List[Dict[str, Any]]:
        """Detect hard conflicts preventing safe player proposal: cannot-link, confirmed overlap, existing decision."""
        conflicts: List[Dict[str, Any]] = []
        cl_hit = self.validate_cannot_link_history(
            query_job_id=query_job_id,
            query_tracklet_id=query_tracklet_id,
            target_player_id=target_player_id,
            cannot_link_records=cannot_link_records,
            decisions_by_trk=decisions_by_trk,
        )
        if cl_hit:
            conflicts.append(cl_hit)

        active_dec = decisions_by_trk.get(query_tracklet_id)
        if active_dec and active_dec.get("lifecycle_state") in {
            IdentityDecisionState.CONFIRMED.value,
            IdentityDecisionState.MANUALLY_ASSIGNED.value,
        }:
            existing_pid = active_dec.get("assigned_player_id")
            if existing_pid and existing_pid != target_player_id:
                conflicts.append(
                    {
                        "blocked": True,
                        "reason": "EXISTING_CONFIRMED_IDENTITY_CONFLICT",
                        "existing_player_id": existing_pid,
                        "existing_review_id": active_dec.get("review_id"),
                    }
                )

        for confirmed_span in confirmed_spans_by_player.get(target_player_id, []):
            if confirmed_span.tracklet_id == query_tracklet_id and confirmed_span.job_id == query_job_id:
                continue
            ov = validate_frames_and_times_disjoint(query_span, confirmed_span)
            if not ov["disjoint"]:
                conflicts.append(
                    {
                        "blocked": True,
                        "reason": "CONFIRMED_PLAYER_TEMPORAL_OVERLAP",
                        "conflicting_tracklet_id": confirmed_span.tracklet_id,
                        "conflicting_job_id": confirmed_span.job_id,
                        "overlap_frames": ov["overlap_frames"],
                        "overlap_seconds": ov["overlap_seconds"],
                    }
                )
        return conflicts

    @staticmethod
    def _build_genuine_retention(
        out_dir: Path,
        evidence: Any,
        fps: Optional[float],
        window_seconds: float,
    ) -> Tuple[Optional[GenuineRetentionIndex], str]:
        """Genuine-observation retention index from Stage 9 (``is_synthetic is False`` rows only).

        Returns (None, reason) instead of guessing when Stage 9 cannot be trusted for this evidence, has no
        synthetic flag, or FPS is unknown; the rolling cache then keeps the pre-2.2 crop-time expiry.
        """
        if fps is None:
            return None, "UNAVAILABLE_NO_VALID_FPS"
        if not hasattr(fps, "seconds") and (not math.isfinite(float(fps)) or float(fps) <= 0):
            return None, "UNAVAILABLE_NO_VALID_FPS"
        stage9 = out_dir / STAGE9
        if artifact_hash(stage9) != evidence.sources.stage_9_sha256:
            return None, "UNAVAILABLE_STAGE9_NOT_EVIDENCE_SOURCE"
        try:
            schema_names = pq.read_schema(stage9).names
            if "is_synthetic" not in schema_names:
                return None, "UNAVAILABLE_NO_SYNTHETIC_FLAG"
            table = pq.read_table(stage9, columns=["track_id", "frame_id", "is_synthetic"])
        except (OSError, ValueError) as exc:
            return None, f"UNAVAILABLE_STAGE9_UNREADABLE: {type(exc).__name__}"
        frames: Dict[str, List[int]] = {}
        for tid, fid, synthetic in zip(*(col.to_pylist() for col in table.columns)):
            if synthetic is False and tid is not None and fid is not None:
                frames.setdefault(make_tracklet_id(int(tid)), []).append(int(fid))
        clock_or_fps = fps if hasattr(fps, "seconds") else float(fps)
        return GenuineRetentionIndex.from_genuine_frames(frames, clock_or_fps, float(window_seconds)), "AVAILABLE"

    def _compute_run_id(
        self,
        *,
        job_id: str,
        mem_manifest: Dict[str, Any],
        evidence_sha: str,
        config: ReconciliationConfig,
        effective_policy: Dict[str, Any],
        retention_status: str = "AVAILABLE",
        media_clock: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        input_sig = {
            "schema_version": RECONCILIATION_SCHEMA_VERSION,
            "reconciliation_algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
            "match_id": self.match_id,
            "job_id": job_id,
            "memory_scope_id": mem_manifest["memory_scope_id"],
            "memory_revision": mem_manifest["memory_revision"],
            "evidence_manifest_sha256": evidence_sha,
            "reconciliation_mode": config.reconciliation_mode,
            "as_of_timestamp": round(float(config.as_of_timestamp), 6) if config.as_of_timestamp is not None else None,
            "max_short_window_seconds": float(effective_policy["identity_memory_short_window_seconds"]),
            "top_k": int(config.top_k),
            "ambiguity_margin": float(config.ambiguity_margin),
            "min_sample_comparisons": int(config.min_sample_comparisons),
            "target_tracklet_ids": sorted(config.target_tracklet_ids) if config.target_tracklet_ids else None,
            "rolling_retention_anchor": "GENUINE_TRACKLET_OBSERVATION",
            "rolling_retention_status": retention_status,
            "decision_state_revision": decision_state_revision(mem_manifest),
            "media_clock": media_clock,
            "short_window_gap_basis": "GENUINE_OBSERVATION",
        }
        digest = _digest(input_sig)
        return f"recon_{digest[:16]}", input_sig

    def _load_run_bundle(self, run_id: str) -> Dict[str, Any]:
        run_dir = self._run_dir(run_id)
        man_path = run_dir / "manifest.json"
        if not man_path.is_file():
            raise StorageNotFoundError(f"Reconciliation run '{run_id}' not found.")
        manifest = json.loads(man_path.read_bytes())
        if manifest.get("match_id") != self.match_id or manifest.get("reconciliation_run_id") != run_id:
            raise StorageConflictError("Reconciliation run manifest scope mismatch.")

        expected_hashes = manifest.get("artifact_checksums") or {}
        for filename, expected_sha in expected_hashes.items():
            target = (run_dir / filename).resolve()
            if not target.is_relative_to(run_dir.resolve()):
                raise StorageConflictError("Reconciliation artifact escapes its run directory.")
            actual_sha = artifact_hash(target)
            if not actual_sha or actual_sha != expected_sha:
                raise StorageConflictError(f"Reconciliation artifact '{filename}' checksum verification failed.")

        def _read_jsonl(fname: str) -> List[Dict[str, Any]]:
            p = run_dir / fname
            if not p.is_file():
                return []
            return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

        return {
            "manifest": manifest,
            "candidates": _read_jsonl("candidates.jsonl"),
            "comparisons": _read_jsonl("comparisons.jsonl"),
            "exclusions": _read_jsonl("exclusions.jsonl"),
            "run_metrics": json.loads((run_dir / "run_metrics.json").read_bytes()),
        }

    def generate_tracklet_candidates(
        self,
        job_id: str,
        *,
        config: Optional[ReconciliationConfig] = None,
        progress: Optional[Callable[..., None]] = None,
    ) -> Dict[str, Any]:
        """
        Execute shadow-mode long-gap candidate reconciliation for a completed job.
        ``progress(stage, completed, total, detail)`` (Task 3C) is report-only: it never sees or alters candidate
        data, ordering or the run signature.
        Combines:
          Path 1: RollingAppearanceMemory recent tracklets (media-time bounded short window).
          Path 2: PlayerIdentityMemory confirmed player prototypes + compatible static references.
        Never mutates Stage 1-9 Parquets or auto-confirms canonical player IDs.
        """
        t_start = perf_counter()
        cfg = config or ReconciliationConfig()
        report = progress or (lambda *args, **kwargs: None)
        report("source_verification", 0, 1, {})
        job, out_dir, evidence, mem_manifest, effective_policy = self._validate_job_and_memory(job_id, cfg)
        evidence_sha = artifact_hash(out_dir / EVIDENCE_MANIFEST) or ""
        report("source_verification", 1, 1, {"evidence_manifest_sha256": evidence_sha})
        report("memory_verification", 1, 1, {"memory_revision": mem_manifest["memory_revision"],
                                             "decision_state_revision": decision_state_revision(mem_manifest)})
        short_window_sec = float(effective_policy["identity_memory_short_window_seconds"])

        idx_path = out_dir / "identity" / "tracklets_index.json"
        idx_data = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {"tracklets": []}
        video_meta = self.store.get_video_metadata(self.match_id)
        fps_hint = (
            float(idx_data.get("fps_verified"))
            if idx_data.get("fps_verified")
            else (float(video_meta.fps) if video_meta and video_meta.fps else None)
        )
        # Phase 4.2 (D20): one media clock for spans, retention, replay cutoffs and gaps (verified decoder PTS index
        # when bound to this source; otherwise an explicitly flagged nominal clock).
        clock = resolve_media_clock(self.store, self.match_id, job_id, fps_hint)
        clock_provenance = clock.provenance() if clock is not None else {"status": "UNAVAILABLE"}
        clock_provenance = {**clock_provenance, "evidence_timestamp_check": evidence_timestamp_mismatches(evidence, clock)}
        retention_index, retention_status = self._build_genuine_retention(out_dir, evidence, clock, short_window_sec)

        run_id, input_sig = self._compute_run_id(
            job_id=job_id,
            mem_manifest=mem_manifest,
            evidence_sha=evidence_sha,
            config=cfg,
            effective_policy=effective_policy,
            retention_status=retention_status,
            media_clock=clock_provenance,
        )

        # Deterministic idempotency check
        existing_run_dir = self._run_dir(run_id)
        existing = None
        if not cfg.force_rebuild and (existing_run_dir / "manifest.json").is_file():
            try:
                existing = self._load_run_bundle(run_id)
            except StorageConflictError:
                # Phase 3D: a deterministic run whose bundle fails verification is recomputed and republished
                # (same run ID, same inputs) instead of blocking every non-forced request.
                existing = None
        if existing is not None:
            report("artifact_publication", 0, 1, {"idempotent_reuse": True, "reconciliation_run_id": run_id})
            with identity_write_section(self.store, self.match_id):
                self._revalidate_publication(out_dir, mem_manifest, evidence_sha)
                atomic_write(
                    self._latest_ptr_path(job_id),
                    json_bytes(
                        {
                            "schema_version": RECONCILIATION_SCHEMA_VERSION,
                            "match_id": self.match_id,
                            "job_id": job_id,
                            "reconciliation_run_id": run_id,
                            "memory_revision": mem_manifest["memory_revision"],
                            "updated_at": _utc_now(),
                        }
                    ),
                )
            report("artifact_publication", 1, 1, {"idempotent_reuse": True, "reconciliation_run_id": run_id})
            return {**existing, "idempotent_reuse": True}

        report("candidate_retrieval", 0, 1, {})
        # Load verified Stage 2b features ONCE for all job tracklets using Prompt 04 integrity verifier
        all_trk_ids = {t.tracklet_id for t in evidence.tracklets}
        dependencies: Dict[Path, str] = {}
        loaded_items, rejected_items = load_tracklet_evidence(out_dir, evidence, all_trk_ids, dependencies)

        features_by_trk: Dict[str, List[Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]]] = {}
        for item, feat in loaded_items:
            if feat is not None:
                features_by_trk.setdefault(item["tracklet_id"], []).append((item, feat))
        rejected_by_trk: Dict[str, List[Dict[str, Any]]] = {}
        for rej in rejected_items:
            rejected_by_trk.setdefault(rej["tracklet_id"], []).append(rej)

        trk_meta_by_id = {t["tracklet_id"]: t for t in idx_data.get("tracklets", [])}

        # Build tracklet spans sorted deterministically in media time
        spans_by_trk: Dict[str, TrackletSpanSummary] = {}
        for trk in evidence.tracklets:
            tid = trk.tracklet_id
            q_items = [item for item, _ in features_by_trk.get(tid, [])]
            spans_by_trk[tid] = _extract_tracklet_span(
                tid,
                int(trk.source_track_id),
                job_id,
                trk_meta_by_id.get(tid),
                q_items,
                fps_hint=fps_hint,
                clock=clock,
                genuine_extent=(retention_index.genuine_frame_extent(tid) if retention_index is not None else None),
            )

        roster = RosterManager(self.store).read_roster(self.match_id)
        teams_by_id = {t.team_id: t for t in roster.teams}
        active_players = {p.player_id: p for p in roster.players if p.status == "active"}
        conflicted_jerseys = {(c.team_id, c.jersey_number): c for c in roster.jersey_conflicts}
        decisions_by_trk = get_job_decision_state_map(self.match_id, job_id, store=self.store)
        cannot_link_records = self.memory.get_cannot_link_history()
        # Task 2.3: job-scoped, order-independent pairwise decisions from the memory projection.
        pair_decisions: Dict[Tuple[Tuple[str, str], Tuple[str, str]], Dict[str, Any]] = {}
        for rec_pair in (
            [r for r in mem_manifest["cannot_link"] if r.get("constraint_type") == TRACKLET_PAIR_CONSTRAINT]
            + list(mem_manifest.get("tracklet_links", []))
            + list(mem_manifest.get("decision_conflicts", []))
        ):
            if rec_pair["job_id"] == job_id and rec_pair["other_job_id"] == job_id:
                pair_key = tuple(sorted(((job_id, rec_pair["tracklet_id"]), (job_id, rec_pair["other_tracklet_id"]))))
                pair_decisions[pair_key] = rec_pair
        pair_blocks = 0

        # Build spans of already-confirmed tracklets grouped by player_id (for temporal overlap checks)
        confirmed_spans_by_player: Dict[str, List[TrackletSpanSummary]] = {}
        replay_by_trk: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        for samp in mem_manifest.get("replay_samples", []):
            replay_by_trk.setdefault((samp["job_id"], samp["tracklet_id"]), []).append(samp)
        for trk_id_c, dec in decisions_by_trk.items():
            if dec.get("lifecycle_state") not in {
                IdentityDecisionState.CONFIRMED.value,
                IdentityDecisionState.MANUALLY_ASSIGNED.value,
            }:
                continue
            pid_c = dec.get("assigned_player_id")
            if not pid_c:
                continue
            c_span = spans_by_trk.get(trk_id_c)
            if c_span is None:
                c_samps = replay_by_trk.get((job_id, trk_id_c), [])
                c_span = _extract_tracklet_span(
                    trk_id_c,
                    int(dec.get("track_id", 0)),
                    job_id,
                    trk_meta_by_id.get(trk_id_c),
                    c_samps,
                    fps_hint=fps_hint,
                    clock=clock,
                    genuine_extent=(retention_index.genuine_frame_extent(trk_id_c)
                                    if retention_index is not None else None),
                )
            confirmed_spans_by_player.setdefault(pid_c, []).append(c_span)

        # Load persistent player prototypes ONCE per active player (CONFIRMED_TRACKLET & STATIC_REFERENCE)
        expected_space = mem_manifest["feature_space"]
        player_protos_raw: Dict[str, List[Dict[str, Any]]] = {}
        for pid in sorted(active_players.keys()):
            player_protos_raw[pid] = self.memory.get_player_prototypes(pid, expected_feature_space=expected_space)

        cond = (self.match.player_identification_conditions or "Unknown").strip()
        uniform_caution = cond in {"Standard Jerseys", "Mixed Equipment"}
        safety = self._safety_policy_snapshot()

        target_set = set(cfg.target_tracklet_ids) if cfg.target_tracklet_ids else None
        if target_set is not None:
            unknown_targets = sorted(target_set - all_trk_ids)
            if unknown_targets:
                raise StorageNotFoundError(
                    f"Target tracklet(s) not found in job '{job_id}': {unknown_targets[:5]}"
                )

        # Path 1 rolling memory: ONE chronological sweep over the job's replay samples for the whole run.
        # Queries are visited in non-decreasing first_seen order, so each advance only applies new samples.
        rolling_sweep = ChronologicalRollingReplay(
            mem_manifest["replay_samples"],
            self.match_id,
            job_id,
            MemoryPolicy.model_validate(effective_policy),
            cfg.reconciliation_mode,
            retention=retention_index,
        )
        recovered_by_retention = 0

        def _reappearance(span: TrackletSpanSummary) -> float:
            """Query reappearance time: first GENUINE observation (D20); full-extent start if unknown."""
            return (float(span.first_genuine_timestamp) if span.first_genuine_timestamp is not None
                    else float(span.first_seen_timestamp))

        ordered_tracklets = sorted(
            evidence.tracklets,
            key=lambda t: (
                _reappearance(spans_by_trk[t.tracklet_id]),
                spans_by_trk[t.tracklet_id].first_seen_frame,
                t.tracklet_id,
            ),
        )
        genuine_window_blocks = 0

        candidates_out: List[Dict[str, Any]] = []
        comparisons_out: List[Dict[str, Any]] = []
        exclusions_out: List[Dict[str, Any]] = []
        tracklet_outcomes: Dict[str, str] = {}

        recent_examined_total = 0
        proto_attempts = 0
        proto_rejected = 0
        source_inspected = 0
        eligible_sources = 0

        report("candidate_retrieval", 1, 1, {"tracklets": len(ordered_tracklets)})
        progress_total = len(ordered_tracklets)
        progress_step = max(1, progress_total // 20)
        for progress_index, trk in enumerate(ordered_tracklets, 1):
            if progress_index % progress_step == 0 or progress_index == progress_total:
                report("candidate_generation", progress_index, progress_total, {})
            trk_id = trk.tracklet_id
            if target_set is not None and trk_id not in target_set:
                continue

            q_span = spans_by_trk[trk_id]
            # In CAUSAL mode with an as_of_timestamp cutoff, ignore tracklets starting after the cutoff
            if cfg.reconciliation_mode == "CAUSAL" and cfg.as_of_timestamp is not None:
                if q_span.valid_timestamp and q_span.first_seen_timestamp > float(cfg.as_of_timestamp) + 1e-9:
                    continue

            source_inspected += 1
            q_samples = features_by_trk.get(trk_id, [])
            q_dec = decisions_by_trk.get(trk_id)
            canonical_pid = (
                q_dec.get("assigned_player_id")
                if q_dec
                and q_dec.get("lifecycle_state")
                in {IdentityDecisionState.CONFIRMED.value, IdentityDecisionState.MANUALLY_ASSIGNED.value}
                else None
            )

            if not q_span.valid_timestamp or not q_samples:
                in_reason = (
                    q_span.invalid_reason
                    if not q_span.valid_timestamp
                    else (
                        "NO_COMPATIBLE_VALID_EMBEDDINGS"
                        if not rejected_by_trk.get(trk_id)
                        else str(rejected_by_trk[trk_id][0].get("reason") or trk.evidence_status)
                    )
                )
                exclusions_out.append(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "reconciliation_run_id": run_id,
                        "match_id": self.match_id,
                        "job_id": job_id,
                        "source_tracklet_id": trk_id,
                        "target_type": None,
                        "target_id": None,
                        "exclusion_reason": in_reason,
                        "decision_state": (
                            ReconciliationDecisionState.HUMAN_CONFIRMED_ASSOCIATION.value
                            if canonical_pid
                            else ReconciliationDecisionState.INELIGIBLE_EVIDENCE.value
                        ),
                    }
                )
                tracklet_outcomes[trk_id] = (
                    ReconciliationDecisionState.HUMAN_CONFIRMED_ASSOCIATION.value
                    if canonical_pid
                    else ReconciliationDecisionState.INELIGIBLE_EVIDENCE.value
                )
                continue

            eligible_sources += 1
            generated_for_trk: List[Dict[str, Any]] = []
            rejected_for_trk = False

            # Effective cutoff for CAUSAL mode: strictly <= query tracklet start (bounded by optional as_of_timestamp)
            if cfg.reconciliation_mode == "CAUSAL":
                causal_cutoff = (
                    min(float(cfg.as_of_timestamp), float(q_span.first_seen_timestamp))
                    if cfg.as_of_timestamp is not None
                    else float(q_span.first_seen_timestamp)
                )
            else:
                causal_cutoff = float(cfg.as_of_timestamp) if cfg.as_of_timestamp is not None else None

            # -----------------------------------------------------------------
            # Path 2: Persistent Confirmed-Player & Static-Reference Retrieval
            # (NOT arbitrarily restricted to the 30s rolling cache window!)
            # -----------------------------------------------------------------
            for pid, plr in sorted(active_players.items()):
                all_p_entries = player_protos_raw.get(pid, [])
                if not all_p_entries:
                    continue

                eligible_p_tuples: List[Tuple[Dict[str, Any], Tuple[np.ndarray, np.ndarray]]] = []
                causal_excluded_count = 0
                for ent in all_p_entries:
                    coll = ent["collection"]
                    if cfg.reconciliation_mode == "CAUSAL" and coll == "CONFIRMED_TRACKLET" and causal_cutoff is not None:
                        ent_ts = _require_valid_ts(ent.get("timestamp_seconds"))
                        if ent.get("job_id") == job_id and (ent_ts is None or ent_ts > causal_cutoff + 1e-9):
                            causal_excluded_count += 1
                            continue
                    eligible_p_tuples.append(
                        (ent, (np.asarray(ent["embedding"], np.float32), np.asarray(ent["part_visibility"], np.float32)))
                    )

                if not eligible_p_tuples:
                    if causal_excluded_count > 0:
                        exclusions_out.append(
                            {
                                "schema_version": RECONCILIATION_SCHEMA_VERSION,
                                "reconciliation_run_id": run_id,
                                "match_id": self.match_id,
                                "job_id": job_id,
                                "source_tracklet_id": trk_id,
                                "target_type": ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value,
                                "target_id": pid,
                                "exclusion_reason": "CAUSAL_FUTURE_PROTOTYPE_WITHHELD",
                                "causal_withheld_prototypes": causal_excluded_count,
                            }
                        )
                    continue

                conflicts = self.validate_identity_conflicts(
                    query_tracklet_id=trk_id,
                    query_span=q_span,
                    target_player_id=pid,
                    decisions_by_trk=decisions_by_trk,
                    confirmed_spans_by_player=confirmed_spans_by_player,
                    cannot_link_records=cannot_link_records,
                    query_job_id=job_id,
                )

                cmp_res = compare_tracklet_evidence(
                    q_samples,
                    eligible_p_tuples,
                    min_sample_comparisons=cfg.min_sample_comparisons,
                )
                proto_attempts += len(q_samples) * len(eligible_p_tuples)

                if cmp_res is None:
                    proto_rejected += len(q_samples) * len(eligible_p_tuples)
                    exclusions_out.append(
                        {
                            "schema_version": RECONCILIATION_SCHEMA_VERSION,
                            "reconciliation_run_id": run_id,
                            "match_id": self.match_id,
                            "job_id": job_id,
                            "source_tracklet_id": trk_id,
                            "target_type": ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value,
                            "target_id": pid,
                            "exclusion_reason": "INSUFFICIENT_VALID_SAMPLE_COMPARISONS",
                        }
                    )
                    continue

                comparisons_out.append(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "reconciliation_run_id": run_id,
                        "source_tracklet_id": trk_id,
                        "target_type": ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value,
                        "target_id": pid,
                        "metrics": {k: v for k, v in cmp_res.items() if k != "prototype_comparisons"},
                    }
                )

                blocked_reasons = [c["reason"] for c in conflicts if c.get("blocked")]
                if blocked_reasons:
                    rejected_for_trk = True
                    exclusions_out.append(
                        {
                            "schema_version": RECONCILIATION_SCHEMA_VERSION,
                            "reconciliation_run_id": run_id,
                            "match_id": self.match_id,
                            "job_id": job_id,
                            "source_tracklet_id": trk_id,
                            "target_type": ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value,
                            "target_id": pid,
                            "exclusion_reason": blocked_reasons[0],
                            "conflicts": conflicts,
                            "suppressed_similarity": cmp_res["appearance_similarity"],
                        }
                    )
                    continue

                # Determine temporal gap vs latest eligible confirmed sample of that player (if any in this job)
                prior_conf_spans = [
                    cs
                    for cs in confirmed_spans_by_player.get(pid, [])
                    if cs.job_id == job_id and cs.last_seen_timestamp < q_span.first_seen_timestamp
                ]
                temporal_gap_s: Optional[float] = None
                retrieved_after_short_expiry = False
                if prior_conf_spans:
                    latest_prev = max(prior_conf_spans, key=lambda s: s.last_seen_timestamp)
                    temporal_gap_s = round(float(q_span.first_seen_timestamp) - float(latest_prev.last_seen_timestamp), 4)
                    retrieved_after_short_expiry = temporal_gap_s > short_window_sec + 1e-9

                n_conf = cmp_res["confirmed_prototype_count"]
                n_stat = cmp_res["static_reference_count"]
                if n_conf > 0 and n_stat > 0:
                    gallery_type = "HYBRID_CONFIRMED_AND_STATIC"
                elif n_conf > 0:
                    gallery_type = "CONFIRMED_TRACKLET"
                else:
                    gallery_type = "STATIC_REFERENCE"

                team = teams_by_id.get(plr.team_id)
                team_name = team.team_name if team else plr.team_id
                warnings: List[str] = []
                if uniform_caution:
                    warnings.append(
                        f"Match condition '{cond}': shared kit appearance across teammates cannot confirm identity."
                    )
                if cmp_res["visibility_mask_status"] == "ALL_ZERO_UNAVAILABLE":
                    warnings.append(
                        "Part-level Swin6 visibility masks are ALL_ZERO_UNAVAILABLE; comparison used unmasked cosine fallback."
                    )
                if plr.jersey_number and (plr.team_id, plr.jersey_number) in conflicted_jerseys:
                    warnings.append(conflicted_jerseys[(plr.team_id, plr.jersey_number)].message)

                reasons = [
                    f"Persistent {gallery_type} Swin6 {cmp_res['comparison_method']}={cmp_res['appearance_similarity']:.3f} "
                    f"(best={cmp_res['best_exemplar_similarity']:.3f}) across {n_conf} confirmed prototype(s) and {n_stat} static ref(s).",
                    f"Compared {cmp_res['valid_sample_count']} quality-gated query sample(s) against {cmp_res['prototype_count']} prototype(s).",
                ]
                if retrieved_after_short_expiry and temporal_gap_s is not None:
                    reasons.append(
                        f"Retrieved from persistent confirmed gallery {temporal_gap_s:.2f}s after last confirmed sighting "
                        f"(beyond {short_window_sec:.1f}s rolling cache expiry)."
                    )

                cand_id = f"rc_{run_id[-12:]}_{trk_id}_{pid}"
                generated_for_trk.append(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "candidate_id": cand_id,
                        "reconciliation_run_id": run_id,
                        "match_id": self.match_id,
                        "source_job_id": job_id,
                        "source_tracklet_id": trk_id,
                        "source_track_id": q_span.source_track_id,
                        "candidate_type": ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value,
                        "decision_state": ReconciliationDecisionState.PLAYER_REAPPEARANCE_CANDIDATE.value,
                        "target_player_id": pid,
                        "target_player_name": plr.player_name,
                        "target_team_id": plr.team_id,
                        "target_team_name": team_name,
                        "target_tracklet_id": None,
                        "canonical_player_id": canonical_pid,
                        "source_gallery_type": gallery_type,
                        "temporal_gap_seconds": temporal_gap_s,
                        "retrieved_after_short_window_expiry": retrieved_after_short_expiry,
                        "appearance_similarity": cmp_res["appearance_similarity"],
                        "best_exemplar_similarity": cmp_res["best_exemplar_similarity"],
                        "median_pair_similarity": cmp_res["median_pair_similarity"],
                        "medoid_similarity": cmp_res["medoid_similarity"],
                        "confirmed_prototype_similarity": cmp_res["confirmed_prototype_similarity"],
                        "static_reference_similarity": cmp_res["static_reference_similarity"],
                        "comparison_method": cmp_res["comparison_method"],
                        "comparison_modes": cmp_res["comparison_modes"],
                        "valid_comparison_count": cmp_res["valid_pair_comparisons"],
                        "valid_sample_count": cmp_res["valid_sample_count"],
                        "prototype_count": cmp_res["prototype_count"],
                        "confirmed_prototype_count": n_conf,
                        "static_reference_count": n_stat,
                        "evidence_quality_status": trk.evidence_status,
                        "visibility_mask_status": cmp_res["visibility_mask_status"],
                        "used_unmasked_fallback": cmp_res["used_unmasked_fallback"],
                        "model_provenance": {
                            "backend": expected_space["backend"],
                            "checkpoint_sha256": expected_space["checkpoint_sha256"],
                            "evidence_manifest_sha256": evidence_sha,
                        },
                        "evidence_sample_refs": [
                            {
                                "sample_id": q_it["sample_id"],
                                "frame_id": q_it["frame_id"],
                                "src_det_idx": q_it["src_det_idx"],
                                "crop_sha256": q_it["crop_sha256"],
                                "timestamp_seconds": q_it.get("timestamp_seconds"),
                            }
                            for q_it, _ in q_samples
                        ],
                        "prototype_comparisons": cmp_res["prototype_comparisons"],
                        "conflict_flags": [],
                        "cannot_link_blocked": False,
                        "eligible": True,
                        "ambiguity_flag": False,
                        "calibration_status": safety["calibration_status"],
                        "shadow_mode": True,
                        "human_review_required": True,
                        "reconciliation_mode": cfg.reconciliation_mode,
                        "review_status": q_dec["lifecycle_state"] if q_dec else "UNREVIEWED",
                        "human_review_event_id": q_dec.get("review_id") if q_dec else None,
                        "inclusion_reasons": reasons,
                        "warnings": warnings,
                        "candidate_rank": 0,
                        "created_at": _utc_now(),
                    }
                )

            # -----------------------------------------------------------------
            # Path 1: Short-Term Recent Tracklet Retrieval (Rolling Cache)
            # Supports 15-20s disappearances without propagating canonical IDs!
            # -----------------------------------------------------------------
            # The rolling cache is always taken at the query's own first_seen time (bounded by as_of_timestamp
            # when given), in both modes. RETROSPECTIVE differs from CAUSAL only in keeping review labels in
            # the cache; it must not read the end-of-match cache (D1).
            # Phase 4.2: the cutoff is the query's first GENUINE observation on the media clock (a synthetic head of
            # the query track must not pull the cutoff earlier).
            recent_cutoff = (
                min(float(cfg.as_of_timestamp), _reappearance(q_span))
                if cfg.as_of_timestamp is not None
                else _reappearance(q_span)
            )
            recent_entries = rolling_sweep.advance_to(recent_cutoff)
            recent_examined_total += len(recent_entries)

            for rec in recent_entries:
                prev_trk_id = rec["tracklet_id"]
                if prev_trk_id == trk_id:
                    continue
                prev_tuples = features_by_trk.get(prev_trk_id, [])
                if not prev_tuples:
                    continue
                prev_span = spans_by_trk.get(prev_trk_id)
                if prev_span is None:
                    continue

                t_check = validate_temporal_compatibility(
                    prev_span,
                    q_span,
                    max_gap_seconds=short_window_sec,
                )
                if not t_check["compatible"]:
                    exclusions_out.append(
                        {
                            "schema_version": RECONCILIATION_SCHEMA_VERSION,
                            "reconciliation_run_id": run_id,
                            "match_id": self.match_id,
                            "job_id": job_id,
                            "source_tracklet_id": trk_id,
                            "target_type": ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                            "target_id": prev_trk_id,
                            "exclusion_reason": t_check["reason"],
                            "temporal_check": t_check,
                        }
                    )
                    continue

                # Phase 4.2 (D20): short-term eligibility is the GENUINE disappearance gap (query first genuine
                # observation minus the target's last genuine observation known at the cutoff), inclusive at the
                # window; synthetic rows that shorten the full-extent gap cannot qualify a longer genuine gap.
                target_last_genuine = rec.get("last_genuine_observation_timestamp")
                if target_last_genuine is not None:
                    genuine_gap = round(float(recent_cutoff) - float(target_last_genuine), 6)
                    if genuine_gap > short_window_sec + 1e-9:
                        genuine_window_blocks += 1
                        exclusions_out.append(
                            {
                                "schema_version": RECONCILIATION_SCHEMA_VERSION,
                                "reconciliation_run_id": run_id,
                                "match_id": self.match_id,
                                "job_id": job_id,
                                "source_tracklet_id": trk_id,
                                "target_type": ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                                "target_id": prev_trk_id,
                                "exclusion_reason": "GENUINE_GAP_EXCEEDS_SHORT_WINDOW",
                                "genuine_gap_seconds": genuine_gap,
                                "window_seconds": short_window_sec,
                                "temporal_check": t_check,
                            }
                        )
                        continue

                # Human pairwise decisions (Task 2.3). Negative decisions block in both modes, like tracklet->player
                # cannot-links; a link/cannot-link conflict is never resolved by event order.
                pair_decision = pair_decisions.get(tuple(sorted(((job_id, trk_id), (job_id, prev_trk_id)))))
                pair_relation = (pair_decision or {}).get("relation")
                if pair_relation in {"CANNOT_LINK", "CONFLICT"}:
                    pair_blocks += 1
                    exclusions_out.append(
                        {
                            "schema_version": RECONCILIATION_SCHEMA_VERSION,
                            "reconciliation_run_id": run_id,
                            "match_id": self.match_id,
                            "job_id": job_id,
                            "source_tracklet_id": trk_id,
                            "target_type": ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                            "target_id": prev_trk_id,
                            "exclusion_reason": (
                                "TRACKLET_CANNOT_LINK" if pair_relation == "CANNOT_LINK" else "TRACKLET_DECISION_CONFLICT"
                            ),
                            "decision_event_ids": list(pair_decision["event_ids"]),
                            "temporal_check": t_check,
                        }
                    )
                    continue

                # True when the pre-2.2 crop-time rule would already have expired this entry at the query cutoff.
                retained_by_anchor = bool(
                    float(recent_cutoff) - float(rec.get("last_evidence_timestamp", rec.get("last_seen_timestamp")))
                    > short_window_sec + 1e-9
                )
                marked_prev_tuples = [({**p_it, "collection": "RECENT_TRACKLET"}, p_ft) for p_it, p_ft in prev_tuples]
                cmp_trk = compare_tracklet_evidence(
                    q_samples,
                    marked_prev_tuples,
                    min_sample_comparisons=cfg.min_sample_comparisons,
                )
                proto_attempts += len(q_samples) * len(marked_prev_tuples)
                if cmp_trk is None:
                    proto_rejected += len(q_samples) * len(marked_prev_tuples)
                    continue

                comparisons_out.append(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "reconciliation_run_id": run_id,
                        "source_tracklet_id": trk_id,
                        "target_type": ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                        "target_id": prev_trk_id,
                        "temporal_gap_seconds": t_check["gap_seconds"],
                        "metrics": {k: v for k, v in cmp_trk.items() if k != "prototype_comparisons"},
                    }
                )

                # CRITICAL NON-PROPAGATION RULE:
                # Never infer or propagate a canonical_player_id from an unverified tracklet!
                prev_review_state = (decisions_by_trk.get(prev_trk_id) or {}).get("lifecycle_state", "UNREVIEWED")
                t_warnings = [
                    "Tracklet-to-tracklet similarity is unresolved correspondence and does not establish a canonical player identity."
                ]
                if uniform_caution:
                    t_warnings.append(
                        f"Match condition '{cond}': visual resemblance between tracklets requires human review."
                    )
                if cmp_trk["visibility_mask_status"] == "ALL_ZERO_UNAVAILABLE":
                    t_warnings.append(
                        "Part-level Swin6 visibility masks are ALL_ZERO_UNAVAILABLE; comparison used unmasked cosine fallback."
                    )

                cand_id = f"rc_{run_id[-12:]}_{trk_id}_{prev_trk_id}"
                generated_for_trk.append(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "candidate_id": cand_id,
                        "reconciliation_run_id": run_id,
                        "match_id": self.match_id,
                        "source_job_id": job_id,
                        "source_tracklet_id": trk_id,
                        "source_track_id": q_span.source_track_id,
                        "candidate_type": ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                        "decision_state": ReconciliationDecisionState.TRACKLET_REAPPEARANCE_CANDIDATE.value,
                        "target_player_id": None,
                        "target_player_name": None,
                        "target_team_id": None,
                        "target_team_name": None,
                        "target_tracklet_id": prev_trk_id,
                        "target_tracklet_source_id": prev_span.source_track_id,
                        "target_tracklet_review_state": (
                            None if cfg.reconciliation_mode == "CAUSAL" else prev_review_state
                        ),
                        "canonical_player_id": canonical_pid,
                        "source_gallery_type": "RECENT_ROLLING_MEMORY",
                        "temporal_gap_seconds": t_check["gap_seconds"],
                        "target_last_evidence_timestamp": rec.get("last_evidence_timestamp", rec.get("last_seen_timestamp")),
                        "target_last_genuine_observation_timestamp": rec.get("last_genuine_observation_timestamp"),
                        "genuine_temporal_gap_seconds": (
                            round(float(recent_cutoff) - float(rec["last_genuine_observation_timestamp"]), 6)
                            if rec.get("last_genuine_observation_timestamp") is not None
                            else None
                        ),
                        "retained_by_genuine_observation_anchor": retained_by_anchor,
                        # Positive review labels are withheld in CAUSAL mode (existing contract).
                        "pair_decision_state": (
                            "NOT_EVALUATED_IN_CAUSAL" if cfg.reconciliation_mode == "CAUSAL"
                            else ("ACCEPTED_LINK" if pair_relation == "ACCEPTED_LINK" else "UNREVIEWED")
                        ),
                        "pair_decision_event_ids": (
                            list(pair_decision["event_ids"])
                            if pair_relation == "ACCEPTED_LINK" and cfg.reconciliation_mode != "CAUSAL" else []
                        ),
                        "retrieved_after_short_window_expiry": False,
                        "appearance_similarity": cmp_trk["appearance_similarity"],
                        "best_exemplar_similarity": cmp_trk["best_exemplar_similarity"],
                        "median_pair_similarity": cmp_trk["median_pair_similarity"],
                        "medoid_similarity": cmp_trk["medoid_similarity"],
                        "confirmed_prototype_similarity": None,
                        "static_reference_similarity": None,
                        "comparison_method": cmp_trk["comparison_method"],
                        "comparison_modes": cmp_trk["comparison_modes"],
                        "valid_comparison_count": cmp_trk["valid_pair_comparisons"],
                        "valid_sample_count": cmp_trk["valid_sample_count"],
                        "prototype_count": cmp_trk["prototype_count"],
                        "confirmed_prototype_count": 0,
                        "static_reference_count": 0,
                        "evidence_quality_status": trk.evidence_status,
                        "visibility_mask_status": cmp_trk["visibility_mask_status"],
                        "used_unmasked_fallback": cmp_trk["used_unmasked_fallback"],
                        "model_provenance": {
                            "backend": expected_space["backend"],
                            "checkpoint_sha256": expected_space["checkpoint_sha256"],
                            "evidence_manifest_sha256": evidence_sha,
                        },
                        "evidence_sample_refs": [
                            {
                                "sample_id": q_it["sample_id"],
                                "frame_id": q_it["frame_id"],
                                "src_det_idx": q_it["src_det_idx"],
                                "crop_sha256": q_it["crop_sha256"],
                                "timestamp_seconds": q_it.get("timestamp_seconds"),
                            }
                            for q_it, _ in q_samples
                        ],
                        "prototype_comparisons": cmp_trk["prototype_comparisons"],
                        "conflict_flags": [],
                        "cannot_link_blocked": False,
                        "eligible": True,
                        "ambiguity_flag": False,
                        "calibration_status": safety["calibration_status"],
                        "shadow_mode": True,
                        "human_review_required": True,
                        "reconciliation_mode": cfg.reconciliation_mode,
                        "review_status": q_dec["lifecycle_state"] if q_dec else "UNREVIEWED",
                        "human_review_event_id": q_dec.get("review_id") if q_dec else None,
                        "inclusion_reasons": [
                            f"Short-term rolling memory match vs {prev_trk_id} after {t_check['gap_seconds']:.2f}s disappearance "
                            f"(window={short_window_sec:.1f}s, {cmp_trk['comparison_method']}={cmp_trk['appearance_similarity']:.3f}).",
                            "Recent tracklet correspondence leaves canonical_player_id unresolved pending human verification.",
                        ],
                        "warnings": t_warnings,
                        "candidate_rank": 0,
                        "created_at": _utc_now(),
                    }
                )

            # Deterministic ranking + stable tie-breakers:
            # similarity desc -> prefer PLAYER candidate over unverified TRACKLET on tie -> sample count desc -> target id asc
            generated_for_trk.sort(
                key=lambda c: (
                    -float(c["appearance_similarity"]),
                    -float(c["best_exemplar_similarity"]),
                    0 if c["candidate_type"] == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value else 1,
                    -int(c["valid_comparison_count"]),
                    str(c.get("target_player_id") or c.get("target_tracklet_id") or ""),
                )
            )
            generated_for_trk = generated_for_trk[: int(cfg.top_k)]

            # Ambiguity detection across top-2 candidates
            if len(generated_for_trk) >= 2:
                delta = float(generated_for_trk[0]["appearance_similarity"]) - float(
                    generated_for_trk[1]["appearance_similarity"]
                )
                if delta < float(cfg.ambiguity_margin):
                    for idx_a in (0, 1):
                        generated_for_trk[idx_a]["ambiguity_flag"] = True
                        generated_for_trk[idx_a]["warnings"].append(
                            f"Top-2 candidate margin is narrow (delta={delta:.4f} < {cfg.ambiguity_margin:.4f}); ambiguous."
                        )

            for r_idx, cand in enumerate(generated_for_trk, 1):
                cand["candidate_rank"] = r_idx
                if cand.get("retained_by_genuine_observation_anchor"):
                    recovered_by_retention += 1
            candidates_out.extend(generated_for_trk)

            if canonical_pid:
                tracklet_outcomes[trk_id] = ReconciliationDecisionState.HUMAN_CONFIRMED_ASSOCIATION.value
            elif generated_for_trk:
                tracklet_outcomes[trk_id] = generated_for_trk[0]["candidate_type"]
            elif rejected_for_trk:
                tracklet_outcomes[trk_id] = ReconciliationDecisionState.REJECTED_ASSOCIATION.value
            else:
                tracklet_outcomes[trk_id] = ReconciliationDecisionState.UNRESOLVED_IDENTITY.value

        gen_duration = round(perf_counter() - t_start, 6)
        t_persist = perf_counter()

        run_metrics = {
            "source_tracklets_inspected": int(source_inspected),
            "eligible_source_tracklets": int(eligible_sources),
            "recent_tracklets_examined": int(recent_examined_total),
            "persistent_player_profiles_examined": int(sum(1 for plist in player_protos_raw.values() if plist)),
            "prototype_comparisons_attempted": int(proto_attempts),
            "prototype_comparisons_rejected": int(proto_rejected),
            "valid_candidates_generated": int(len(candidates_out)),
            "player_candidates_generated": int(
                sum(1 for c in candidates_out if c["candidate_type"] == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value)
            ),
            "tracklet_candidates_generated": int(
                sum(1 for c in candidates_out if c["candidate_type"] == ReconciliationCandidateType.TRACKLET_REAPPEARANCE_CANDIDATE.value)
            ),
            "conflict_exclusions": int(len(exclusions_out)),
            "reconciliation_algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
            "rolling_memory_replay": rolling_sweep.get_statistics(),
            "rolling_retention_status": retention_status,
            "candidates_recovered_by_genuine_retention": int(recovered_by_retention),
            "tracklet_pair_decisions_blocked": int(pair_blocks),
            "genuine_gap_window_exclusions": int(genuine_window_blocks),
            "media_clock": clock_provenance,
            "decision_state_revision": decision_state_revision(mem_manifest),
            "candidate_generation_seconds": gen_duration,
            "persistence_seconds": 0.0,
            "persisted_bytes": 0,
            "outcome_counts": {
                state: sum(1 for v in tracklet_outcomes.values() if v == state)
                for state in sorted(set(tracklet_outcomes.values()))
            },
        }

        def _encode_jsonl(rows: Sequence[Dict[str, Any]]) -> bytes:
            if not rows:
                return b""
            return b"\n".join(json_bytes(r) for r in rows) + b"\n"

        cands_bytes = _encode_jsonl(candidates_out)
        cmps_bytes = _encode_jsonl(comparisons_out)
        excls_bytes = _encode_jsonl(exclusions_out)
        report("result_validation", 1, 1, {"candidates": len(candidates_out), "exclusions": len(exclusions_out)})

        # Task 3.3: candidate generation above runs without the match lock (it is long). Publication of the
        # run bundle and the latest pointer is serialised across processes, after re-verifying that identity
        # memory and the evidence manifest are still exactly the inputs this run was computed from.
        report("artifact_publication", 0, 1, {"reconciliation_run_id": run_id})
        with identity_write_section(self.store, self.match_id):
            self._revalidate_publication(out_dir, mem_manifest, evidence_sha)
            target_dir = self._run_dir(run_id)
            target_dir.mkdir(parents=True, exist_ok=True)
            atomic_write(target_dir / "candidates.jsonl", cands_bytes)
            atomic_write(target_dir / "comparisons.jsonl", cmps_bytes)
            atomic_write(target_dir / "exclusions.jsonl", excls_bytes)

            run_metrics["persistence_seconds"] = round(perf_counter() - t_persist, 6)
            metrics_bytes_pre = json_bytes(run_metrics)
            run_metrics["persisted_bytes"] = len(cands_bytes) + len(cmps_bytes) + len(excls_bytes) + len(metrics_bytes_pre)
            metrics_bytes = json_bytes(run_metrics)
            atomic_write(target_dir / "run_metrics.json", metrics_bytes)

            artifact_checksums = {
                "candidates.jsonl": hashlib.sha256(cands_bytes).hexdigest(),
                "comparisons.jsonl": hashlib.sha256(cmps_bytes).hexdigest(),
                "exclusions.jsonl": hashlib.sha256(excls_bytes).hexdigest(),
                "run_metrics.json": hashlib.sha256(metrics_bytes).hexdigest(),
            }

            manifest = {
                "schema_version": RECONCILIATION_SCHEMA_VERSION,
                "reconciliation_run_id": run_id,
                "match_id": self.match_id,
                "job_id": job_id,
                "memory_scope_id": mem_manifest["memory_scope_id"],
                "memory_revision": mem_manifest["memory_revision"],
                "source_video_sha256": evidence.sources.source_video_sha256,
                "swin6_checkpoint_sha256": expected_space["checkpoint_sha256"],
                "feature_preprocessing": expected_space["preprocessing"],
                "evidence_manifest_sha256": evidence_sha,
                "reconciliation_mode": cfg.reconciliation_mode,
                "as_of_timestamp": cfg.as_of_timestamp,
                "max_short_window_seconds": short_window_sec,
                "top_k": int(cfg.top_k),
                "ambiguity_margin": float(cfg.ambiguity_margin),
                "input_signature": input_sig,
                "reconciliation_algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
                "decision_state_revision": decision_state_revision(mem_manifest),
                "media_clock": clock_provenance,
                "short_window_gap_basis": "GENUINE_OBSERVATION",
                "calibration_status": safety["calibration_status"],
                "shadow_mode": True,
                "auto_confirm_enabled": False,
                "candidate_count": len(candidates_out),
                "excluded_candidate_count": len(exclusions_out),
                "conflict_count": sum(1 for e in exclusions_out if "CONFLICT" in str(e.get("exclusion_reason", "")) or "CANNOT_LINK" in str(e.get("exclusion_reason", ""))),
                "tracklet_outcomes": tracklet_outcomes,
                "artifact_checksums": artifact_checksums,
                "run_health": "HEALTHY",
                "staleness_status": "CURRENT",
                "created_at": _utc_now(),
            }
            atomic_write(target_dir / "manifest.json", json_bytes(manifest))
            atomic_write(
                self._latest_ptr_path(job_id),
                json_bytes(
                    {
                        "schema_version": RECONCILIATION_SCHEMA_VERSION,
                        "match_id": self.match_id,
                        "job_id": job_id,
                        "reconciliation_run_id": run_id,
                        "memory_revision": mem_manifest["memory_revision"],
                        "updated_at": manifest["created_at"],
                    }
                ),
            )
        report("artifact_publication", 1, 1, {"reconciliation_run_id": run_id})
        return {
            "manifest": manifest,
            "candidates": candidates_out,
            "comparisons": comparisons_out,
            "exclusions": exclusions_out,
            "run_metrics": run_metrics,
            "idempotent_reuse": False,
        }

    def get_reconciliation_status(self, job_id: str, *, run_id: Optional[str] = None) -> Dict[str, Any]:
        """Return safe status metadata (or explicit initialized=False for historical/uninitialized jobs)."""
        self.store.get_job(job_id, match_id=self.match_id)
        mem_summary = self.memory.get_memory_summary()

        target_run_id = run_id
        if not target_run_id:
            ptr_path = self._latest_ptr_path(job_id)
            if not ptr_path.is_file():
                return {
                    "initialized": False,
                    "match_id": self.match_id,
                    "job_id": job_id,
                    "memory_initialized": bool(mem_summary.get("initialized")),
                    "memory_health": mem_summary.get("memory_health", "UNINITIALIZED"),
                    "calibration_status": AssociationDecision.NOT_CALIBRATED.value,
                    "shadow_mode": True,
                    "run_health": "UNINITIALIZED",
                    "candidate_count": 0,
                    "conflict_count": 0,
                    "excluded_candidate_count": 0,
                    "warnings": ["No shadow-mode reconciliation run exists yet for this job."],
                }
            target_run_id = json.loads(ptr_path.read_bytes())["reconciliation_run_id"]

        try:
            bundle = self._load_run_bundle(target_run_id)
        except StorageConflictError as exc:
            return {
                "initialized": True,
                "match_id": self.match_id,
                "job_id": job_id,
                "reconciliation_run_id": target_run_id,
                "run_health": "CORRUPT",
                "staleness_status": "CORRUPT",
                "calibration_status": AssociationDecision.NOT_CALIBRATED.value,
                "shadow_mode": True,
                "warnings": [str(exc)],
            }

        man = bundle["manifest"]
        if man.get("job_id") != job_id:
            raise StorageConflictError("Reconciliation run belongs to a different job.")

        warnings: List[str] = []
        staleness = "CURRENT"
        run_health = "HEALTHY"
        if mem_summary.get("memory_health") != "READY":
            staleness = str(mem_summary.get("memory_health") or "STALE")
            run_health = "DEGRADED_MEMORY_NOT_READY"
            warnings.append(f"Backing identity memory health is {staleness}.")
        elif mem_summary.get("memory_revision") != man.get("memory_revision"):
            staleness = "STALE"
            run_health = "STALE_MEMORY_REVISION"
            warnings.append("Identity memory revision changed since this reconciliation run was generated.")
        run_algorithm = man.get("reconciliation_algorithm_version") or "1.0.0"
        if run_algorithm != RECONCILIATION_ALGORITHM_VERSION:
            staleness = "STALE"
            run_health = "STALE_ALGORITHM_VERSION"
            warnings.append(
                f"Run was generated by reconciliation algorithm {run_algorithm}; current is "
                f"{RECONCILIATION_ALGORITHM_VERSION}. Re-run reconciliation."
            )

        out_dir = output_directory(self.store, self.match_id, job_id)
        ev_sha = artifact_hash(out_dir / EVIDENCE_MANIFEST)
        if ev_sha != man.get("evidence_manifest_sha256"):
            staleness = "STALE"
            run_health = "STALE_EVIDENCE_MANIFEST"
            warnings.append("Evidence manifest changed since this reconciliation run.")

        return {
            "initialized": True,
            "match_id": self.match_id,
            "job_id": job_id,
            "reconciliation_run_id": man["reconciliation_run_id"],
            "memory_scope_id": man["memory_scope_id"],
            "memory_revision": man["memory_revision"],
            "reconciliation_mode": man["reconciliation_mode"],
            "as_of_timestamp": man.get("as_of_timestamp"),
            "max_short_window_seconds": man.get("max_short_window_seconds"),
            "reconciliation_algorithm_version": run_algorithm,
            "current_reconciliation_algorithm_version": RECONCILIATION_ALGORITHM_VERSION,
            "decision_state_revision": man.get("decision_state_revision"),
            "calibration_status": man["calibration_status"],
            "shadow_mode": man["shadow_mode"],
            "candidate_count": man["candidate_count"],
            "conflict_count": man["conflict_count"],
            "excluded_candidate_count": man["excluded_candidate_count"],
            "run_health": run_health,
            "staleness_status": staleness,
            "last_updated": man["created_at"],
            "run_metrics": bundle["run_metrics"],
            "warnings": warnings,
        }

    def _resolve_canonical_context(self, job_id: str) -> Dict[str, Any]:
        """Load authoritative roster, tracklet spans, active decisions, and cannot-link sets once per request."""
        roster = RosterManager(self.store).read_roster(self.match_id)
        players_by_id = {p.player_id: p for p in roster.players}
        teams_by_id = {t.team_id: t for t in roster.teams}
        decisions_by_trk = get_job_decision_state_map(self.match_id, job_id, store=self.store)

        idx_path = output_directory(self.store, self.match_id, job_id) / "identity" / "tracklets_index.json"
        trk_by_id: Dict[str, Dict[str, Any]] = {}
        if idx_path.is_file():
            try:
                idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
                trk_by_id = {t["tracklet_id"]: t for t in idx_data.get("tracklets", [])}
            except Exception:
                trk_by_id = {}

        cannot_link_pairs: Set[Tuple[str, str]] = set()
        try:
            for item in self.memory.get_cannot_link_history():
                if item.get("job_id") == job_id and item.get("tracklet_id") and item.get("player_id"):
                    cannot_link_pairs.add((str(item["tracklet_id"]), str(item["player_id"])))
        except StorageError:
            pass
        for event in list_review_audit_history(self.match_id, job_id=job_id, append_order=True, store=self.store):
            if event.get("action") == "reject":
                rej_pid = event.get("rejected_player_id") or (
                    ((event.get("evidence_snapshot") or {}).get("candidate_snapshot") or {}).get("candidate_player_id")
                )
                if rej_pid and event.get("tracklet_id"):
                    cannot_link_pairs.add((str(event["tracklet_id"]), str(rej_pid)))

        from .canonical_store import canonical_lookup

        return {
            "players_by_id": players_by_id,
            "teams_by_id": teams_by_id,
            "decisions_by_trk": decisions_by_trk,
            "trk_by_id": trk_by_id,
            "cannot_link_pairs": cannot_link_pairs,
            "job_id": job_id,
            # Phase 5 read-side enrichment: the immutable run artifacts and run ID are not changed.
            "canonical": canonical_lookup(self.store, self.match_id),
        }

    @staticmethod
    def _canonical_identity_refs(cand: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        """Display metadata only: which canonical identities the candidate's source and target belong to. Never
        changes ranking, eligibility or review state, and never confirms or enrolls anything."""
        lookup = ctx.get("canonical")
        refs: Dict[str, Any] = {
            "source_canonical_identity_id": None, "source_canonical_identity_state": "UNKNOWN",
            "source_display_player_number": None, "target_canonical_identity_id": None,
            "target_canonical_identity_state": "UNKNOWN", "target_display_player_number": None,
            "target_canonical_roster_player_id": None, "target_canonical_trusted": False,
            "same_canonical_identity": False,
            "canonical_reference": lookup.provenance() if lookup is not None else {"projection_status": "UNAVAILABLE"},
        }
        if lookup is None or not lookup.available:
            return refs
        job_id = ctx.get("job_id")
        source = lookup.identity_of(job_id, str(cand["source_tracklet_id"]))
        if cand.get("candidate_type") == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value:
            bound = lookup.verified_by_player.get(str(cand.get("target_player_id") or ""), [])
            target = next((r for r in bound if r["state"] == "VERIFIED"), bound[0] if bound else None)
        else:
            target = lookup.identity_of(job_id, str(cand.get("target_tracklet_id") or ""))
        if source:
            refs.update(source_canonical_identity_id=source["canonical_identity_id"],
                        source_canonical_identity_state=source["state"],
                        source_display_player_number=source["display_player_number"])
        if target:
            refs.update(target_canonical_identity_id=target["canonical_identity_id"],
                        target_canonical_identity_state=target["state"],
                        target_display_player_number=target["display_player_number"],
                        target_canonical_roster_player_id=target.get("roster_player_id"),
                        target_canonical_trusted=bool(target.get("trusted")))
        refs["same_canonical_identity"] = bool(source and target and
                                               source["canonical_identity_id"] == target["canonical_identity_id"])
        return refs

    def _enrich_candidate_with_canonical_resolution(
        self,
        cand: Dict[str, Any],
        ctx: Dict[str, Any],
    ) -> Dict[str, Any]:
        decisions_by_trk = ctx["decisions_by_trk"]
        players_by_id = ctx["players_by_id"]
        teams_by_id = ctx["teams_by_id"]
        trk_by_id = ctx["trk_by_id"]
        cannot_link_pairs = ctx["cannot_link_pairs"]

        src_trk_id = str(cand["source_tracklet_id"])
        src_dec = decisions_by_trk.get(src_trk_id)
        updated = dict(cand)
        if src_dec:
            updated.update(
                {
                    "review_status": src_dec["lifecycle_state"],
                    "human_review_event_id": src_dec.get("review_id"),
                    "canonical_player_id": (
                        src_dec.get("assigned_player_id")
                        if src_dec.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED"}
                        else None
                    ),
                }
            )

        blocked_reasons: List[str] = []
        overlapping_tracklets: List[Dict[str, Any]] = []
        proposed_player_id: Optional[str] = None
        anchor_trk_id: Optional[str] = None
        anchor_dec: Optional[Dict[str, Any]] = None

        if cand.get("candidate_type") == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value:
            proposed_player_id = cand.get("target_player_id")
        else:
            anchor_trk_id = cand.get("target_tracklet_id")
            if anchor_trk_id:
                anchor_dec = decisions_by_trk.get(anchor_trk_id)
                if not anchor_dec:
                    blocked_reasons.append("UNVERIFIED_SOURCE_TRACKLET")
                elif anchor_dec.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED"} and anchor_dec.get(
                    "assigned_player_id"
                ):
                    proposed_player_id = str(anchor_dec["assigned_player_id"])
                elif anchor_dec.get("previous_player_id"):
                    blocked_reasons.append("STALE_OR_REVOKED_SOURCE")
                else:
                    blocked_reasons.append("UNVERIFIED_SOURCE_TRACKLET")
            else:
                blocked_reasons.append("UNVERIFIED_SOURCE_TRACKLET")

            # Strict causal safeguard: anchor tracklet must strictly precede query tracklet
            if cand.get("reconciliation_mode") == "CAUSAL":
                gap_s = cand.get("temporal_gap_seconds")
                src_m = trk_by_id.get(src_trk_id)
                anc_m = trk_by_id.get(anchor_trk_id) if anchor_trk_id else None
                chron_ok = gap_s is not None and float(gap_s) > 0.0
                if src_m and anc_m and int(anc_m["last_frame"]) >= int(src_m["first_frame"]):
                    chron_ok = False
                if not chron_ok:
                    blocked_reasons.append("CAUSAL_FUTURE_ANCHOR_BLOCKED")

        plr = players_by_id.get(proposed_player_id) if proposed_player_id else None
        if proposed_player_id and (plr is None or plr.status != "active"):
            blocked_reasons.append("INACTIVE_ROSTER_PLAYER")

        ev_status = str(cand.get("evidence_quality_status") or "").upper()
        if cand.get("eligible") is False or ev_status in {"NO_USABLE_EVIDENCE", "INELIGIBLE_EVIDENCE", "UNAVAILABLE"}:
            blocked_reasons.append("INELIGIBLE_EVIDENCE")

        if src_dec and src_dec.get("lifecycle_state") in {"CONFIRMED", "MANUALLY_ASSIGNED"}:
            blocked_reasons.append("EXISTING_CONFIRMED_IDENTITY_CONFLICT")

        if (
            cand.get("cannot_link_blocked")
            or cand.get("decision_state") == "REJECTED_ASSOCIATION"
            or (src_dec and cand["candidate_id"] in src_dec.get("rejected_candidate_ids", []))
            or (src_dec and proposed_player_id and proposed_player_id in src_dec.get("rejected_player_ids", []))
            or (proposed_player_id and (src_trk_id, proposed_player_id) in cannot_link_pairs)
        ):
            blocked_reasons.append("CANNOT_LINK_BLOCKED")

        flags = set(cand.get("conflict_flags") or [])
        if {"TEMPORAL_OVERLAP_CONFLICT", "CONFIRMED_PLAYER_TEMPORAL_OVERLAP"} & flags:
            blocked_reasons.append("TEMPORAL_OVERLAP_CONFLICT")

        src_meta = trk_by_id.get(src_trk_id)
        if proposed_player_id and src_meta:
            s1, e1 = int(src_meta["first_frame"]), int(src_meta["last_frame"])
            for other_trk_id, other_dec in decisions_by_trk.items():
                if other_trk_id == src_trk_id:
                    continue
                if other_dec.get("lifecycle_state") not in {"CONFIRMED", "MANUALLY_ASSIGNED"}:
                    continue
                if other_dec.get("assigned_player_id") != proposed_player_id:
                    continue
                other_meta = trk_by_id.get(other_trk_id)
                if not other_meta:
                    continue
                s2, e2 = int(other_meta["first_frame"]), int(other_meta["last_frame"])
                if max(s1, s2) <= min(e1, e2):
                    overlapping_tracklets.append(
                        {
                            "tracklet_id": other_trk_id,
                            "track_id": other_meta.get("original_track_id"),
                            "overlap_frames": int(min(e1, e2) - max(s1, s2) + 1),
                        }
                    )
            if overlapping_tracklets and "TEMPORAL_OVERLAP_CONFLICT" not in blocked_reasons:
                blocked_reasons.append("TEMPORAL_OVERLAP_CONFLICT")

        if plr and cand.get("target_team_id") and cand.get("target_team_id") != plr.team_id:
            blocked_reasons.append("TEAM_CONSTRAINT_MISMATCH")

        canonical_refs = self._canonical_identity_refs(cand, ctx)
        if canonical_refs["target_canonical_identity_state"] == "AMBIGUOUS":
            blocked_reasons.append("AMBIGUOUS_TARGET_IDENTITY")
        updated.update(canonical_refs)

        dedup_reasons: List[str] = []
        for r in blocked_reasons:
            if r not in dedup_reasons:
                dedup_reasons.append(r)

        eligible_canonical = bool(proposed_player_id and plr and plr.status == "active" and len(dedup_reasons) == 0)
        if eligible_canonical:
            resolution_status = (
                "DIRECT_PLAYER_CANDIDATE"
                if cand.get("candidate_type") == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value
                else "VERIFIED_SOURCE_PLAYER"
            )
            required_action: Optional[str] = (
                "confirm"
                if cand.get("candidate_type") == ReconciliationCandidateType.PLAYER_REAPPEARANCE_CANDIDATE.value
                else "manual_assign"
            )
        else:
            resolution_status = dedup_reasons[0] if dedup_reasons else "UNRESOLVED"
            required_action = None

        team_obj = teams_by_id.get(plr.team_id) if plr else None
        updated["canonical_resolution"] = {
            "eligible_for_canonical_assignment": eligible_canonical,
            "resolution_status": resolution_status,
            "blocked_reasons": dedup_reasons,
            "required_action": required_action,
            "resolved_player_id": plr.player_id if plr else proposed_player_id,
            "resolved_player_name": plr.player_name if plr else (anchor_dec.get("assigned_player_name") if anchor_dec else cand.get("target_player_name")),
            "resolved_jersey_number": plr.jersey_number if plr else None,
            "resolved_team_id": plr.team_id if plr else None,
            "resolved_team_name": team_obj.team_name if team_obj else None,
            "anchor_tracklet_id": anchor_trk_id,
            "anchor_track_id": cand.get("target_tracklet_source_id"),
            "anchor_review_id": anchor_dec.get("review_id") if anchor_dec else None,
            "anchor_lifecycle_state": anchor_dec.get("lifecycle_state") if anchor_dec else None,
            "anchor_action": anchor_dec.get("action") if anchor_dec else None,
            "anchor_verified_at": anchor_dec.get("timestamp") if anchor_dec else None,
            "overlapping_tracklets": overlapping_tracklets,
        }
        return updated

    def get_reconciliation_candidates(
        self,
        job_id: str,
        *,
        run_id: Optional[str] = None,
        tracklet_id: Optional[str] = None,
        candidate_type: Optional[str] = None,
        review_status: Optional[str] = None,
        eligible_only: Optional[bool] = None,
        has_conflict: Optional[bool] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        status = self.get_reconciliation_status(job_id, run_id=run_id)
        if not status.get("initialized"):
            return {
                **status,
                "total": 0,
                "limit": limit,
                "offset": offset,
                "candidates": [],
                "exclusions": [],
            }
        if status.get("run_health") == "CORRUPT":
            raise StorageConflictError("; ".join(status.get("warnings") or ["Corrupt reconciliation artifacts."]))

        bundle = self._load_run_bundle(status["reconciliation_run_id"])
        ctx = self._resolve_canonical_context(job_id)
        filtered = []
        for cand in bundle["candidates"]:
            cand = self._enrich_candidate_with_canonical_resolution(cand, ctx)
            if tracklet_id and cand["source_tracklet_id"] != tracklet_id:
                continue
            if candidate_type and cand["candidate_type"] != candidate_type:
                continue
            if review_status and cand["review_status"] != review_status:
                continue
            if eligible_only is True and not cand.get("eligible", True):
                continue
            cand_conflict = bool(cand.get("conflict_flags") or cand.get("cannot_link_blocked"))
            if has_conflict is True and not cand_conflict:
                continue
            if has_conflict is False and cand_conflict:
                continue
            filtered.append(cand)

        exclusions = bundle["exclusions"]
        if tracklet_id:
            exclusions = [e for e in exclusions if e.get("source_tracklet_id") == tracklet_id]

        return {
            **status,
            "total": len(filtered),
            "limit": limit,
            "offset": offset,
            "candidates": filtered[offset : offset + limit],
            "exclusions": exclusions,
        }

    def get_reconciliation_candidate_detail(
        self,
        job_id: str,
        candidate_id: str,
        *,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.store.validate_identifier(candidate_id, "candidate_id")
        resp = self.get_reconciliation_candidates(job_id, run_id=run_id, limit=5000, offset=0)
        if not resp.get("initialized"):
            raise StorageNotFoundError(f"Reconciliation is not initialized for job '{job_id}'.")
        bundle = self._load_run_bundle(resp["reconciliation_run_id"])
        cand = next((c for c in bundle["candidates"] if c["candidate_id"] == candidate_id), None)
        if not cand:
            raise StorageNotFoundError(f"Candidate '{candidate_id}' not found in reconciliation run.")
        ctx = self._resolve_canonical_context(job_id)
        cand = self._enrich_candidate_with_canonical_resolution(cand, ctx)
        rel_cmps = [
            c
            for c in bundle["comparisons"]
            if c["source_tracklet_id"] == cand["source_tracklet_id"]
            and c["target_id"] == (cand.get("target_player_id") or cand.get("target_tracklet_id"))
        ]
        rel_excls = [e for e in bundle["exclusions"] if e.get("source_tracklet_id") == cand["source_tracklet_id"]]
        return {
            "match_id": self.match_id,
            "job_id": job_id,
            "reconciliation_run_id": resp["reconciliation_run_id"],
            "candidate": cand,
            "comparisons": rel_cmps,
            "related_exclusions": rel_excls,
        }

    def rebuild_reconciliation_results(
        self,
        job_id: str,
        *,
        config: Optional[ReconciliationConfig] = None,
        rebuild_memory_first: bool = False,
    ) -> Dict[str, Any]:
        if rebuild_memory_first:
            self.memory.rebuild_from_review_history(job_id)
        cfg = (config or ReconciliationConfig()).model_copy(update={"force_rebuild": True})
        return self.generate_tracklet_candidates(job_id, config=cfg)


def generate_tracklet_candidates(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
    config: Optional[ReconciliationConfig] = None,
) -> Dict[str, Any]:
    return ShadowReconciliationService(match_id, store=store).generate_tracklet_candidates(job_id, config=config)


def get_reconciliation_status(
    match_id: str,
    job_id: str,
    *,
    run_id: Optional[str] = None,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    return ShadowReconciliationService(match_id, store=store).get_reconciliation_status(job_id, run_id=run_id)


def get_reconciliation_candidates(
    match_id: str,
    job_id: str,
    **kwargs: Any,
) -> Dict[str, Any]:
    store = kwargs.pop("store", None)
    return ShadowReconciliationService(match_id, store=store).get_reconciliation_candidates(job_id, **kwargs)


def get_reconciliation_candidate_detail(
    match_id: str,
    job_id: str,
    candidate_id: str,
    *,
    run_id: Optional[str] = None,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    return ShadowReconciliationService(match_id, store=store).get_reconciliation_candidate_detail(
        job_id, candidate_id, run_id=run_id
    )


def rebuild_reconciliation_results(
    match_id: str,
    job_id: str,
    *,
    config: Optional[ReconciliationConfig] = None,
    rebuild_memory_first: bool = False,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    return ShadowReconciliationService(match_id, store=store).rebuild_reconciliation_results(
        job_id, config=config, rebuild_memory_first=rebuild_memory_first
    )

# src/exp_det_track/candidate_generator.py
"""
Candidate Edge Generation and Bounding Interface for Long-Term Re-Identification.

Responsibilities:
  1. Construct auditable tracklet trajectory summaries from genuine observations.
  2. Generate directed tracklet pairs (earlier -> later) obeying temporal causality (gap >= 1).
  3. Enforce hard temporal horizons (gap <= max_gap_frames).
  4. Enforce physical velocity bounds (required_speed <= max_speed_px_per_frame).
  5. Identify and classify co-present temporally overlapping tracklets as cannot-link edges.
  6. Support all appearance status combinations (READY, LIMITED, APPEARANCE_STARVED) without
     premature visual rejection.
  7. Provide complete 100% disposition logging for all evaluated pairs.

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 7, 8.6, 9.3; Prompt 6 Specification.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.exp_det_track.contracts.schemas import (
    CandidatePairRecord,
    TrackletSummaryRecord,
    make_tracklet_key,
)
from src.exp_det_track.contracts.config_schema import AssociationPolicyConfig

_logger = logging.getLogger("sportsalgo.candidate_generator")


@dataclass
class TrackletTrajectorySummary:
    """
    Rich tracklet trajectory representation used for candidate generation and feature construction.
    Distinguishes genuine observations from synthetic records.
    """
    sequence_id: str
    tracker_run_id: str
    tracker_name: str
    tracker_version: str
    tracklet_id: int
    tracklet_key: str
    start_frame: int
    end_frame: int
    duration_frames: int
    observation_count: int
    genuine_observation_count: int

    # Boundary geometry (genuine observations)
    first_box: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    last_box: Tuple[float, float, float, float]
    first_center: Tuple[float, float]             # (cx, cy)
    last_center: Tuple[float, float]

    # Bounding box statistics
    mean_width: float
    mean_height: float
    median_width: float
    median_height: float
    std_width: float
    std_height: float

    # Robust velocity and motion estimation
    velocity_x: float                             # px / frame
    velocity_y: float                             # px / frame
    speed: float                                  # magnitude sqrt(vx^2 + vy^2)
    motion_direction_rad: float                   # atan2(vy, vx)
    motion_reliable: bool
    motion_support_count: int

    # Appearance metadata from Prompt 5 gallery
    gallery_status: str                           # READY, LIMITED, APPEARANCE_STARVED, etc.
    num_exemplars: int                            # K in [0, 5]
    anchor_quality: float                         # q_anchor in [0, 1]
    mean_appearance_quality: float                # mean q_app
    descriptor_coverage: float                    # valid_descriptors / total_observations

    # Raw observation keys
    source_detection_keys: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_tracklet_velocity(
    observations: Sequence[Dict[str, Any]],
    tail_window: int = 10,
    min_support: int = 3,
) -> Tuple[float, float, bool, int]:
    """
    Estimate robust velocity (vx, vy in px/frame) near the terminus of a tracklet.
    Uses Theil-Sen median-of-slopes estimator over the tail window of genuine observations.

    Parameters:
        observations: Sequence of observation dicts containing 'frame_id', 'x1', 'y1', 'x2', 'y2'.
        tail_window: Maximum number of recent observations to include.
        min_support: Minimum observations required for reliable velocity.

    Returns:
        (vx, vy, is_reliable, support_count)
    """
    if len(observations) < 2:
        return 0.0, 0.0, False, len(observations)

    # Sort observations by frame_id
    sorted_obs = sorted(observations, key=lambda o: int(o["frame_id"]))
    tail = sorted_obs[-tail_window:]
    n_pts = len(tail)

    if n_pts < min_support:
        # Fallback to simple endpoint difference if below min_support but >= 2
        f0 = int(tail[0]["frame_id"])
        fn = int(tail[-1]["frame_id"])
        dt = fn - f0
        if dt <= 0:
            return 0.0, 0.0, False, n_pts
        cx0 = (float(tail[0]["x1"]) + float(tail[0]["x2"])) / 2.0
        cy0 = (float(tail[0]["y1"]) + float(tail[0]["y2"])) / 2.0
        cxn = (float(tail[-1]["x1"]) + float(tail[-1]["x2"])) / 2.0
        cyn = (float(tail[-1]["y1"]) + float(tail[-1]["y2"])) / 2.0
        return (cxn - cx0) / dt, (cyn - cy0) / dt, False, n_pts

    # Pairwise slopes across the tail window (Theil-Sen estimator)
    slopes_x: List[float] = []
    slopes_y: List[float] = []

    for i in range(n_pts):
        f_i = int(tail[i]["frame_id"])
        cx_i = (float(tail[i]["x1"]) + float(tail[i]["x2"])) / 2.0
        cy_i = (float(tail[i]["y1"]) + float(tail[i]["y2"])) / 2.0
        for j in range(i + 1, n_pts):
            f_j = int(tail[j]["frame_id"])
            dt = f_j - f_i
            if dt > 0:
                cx_j = (float(tail[j]["x1"]) + float(tail[j]["x2"])) / 2.0
                cy_j = (float(tail[j]["y1"]) + float(tail[j]["y2"])) / 2.0
                slopes_x.append((cx_j - cx_i) / dt)
                slopes_y.append((cy_j - cy_i) / dt)

    if not slopes_x:
        return 0.0, 0.0, False, n_pts

    vx = float(np.median(slopes_x))
    vy = float(np.median(slopes_y))
    return vx, vy, True, n_pts


def build_tracklet_summary(
    tracklet_id: int,
    observations: Sequence[Dict[str, Any]],
    gallery_summary: Optional[Dict[str, Any]] = None,
    sequence_id: str = "test_run",
    tracker_run_id: str = "run_d1_prompt3",
    tracker_name: str = "deep_eiou",
    tracker_version: str = "1.0",
    tail_window: int = 10,
    min_support: int = 3,
) -> TrackletTrajectorySummary:
    """
    Construct a validated TrackletTrajectorySummary from raw observation records.
    Filters out synthetic rows from boundary geometry and velocity estimation.
    """
    if not observations:
        raise ValueError(f"Cannot build summary for empty tracklet {tracklet_id}")

    # Exclude synthetic rows
    genuine_obs = [
        o for o in observations
        if not bool(o.get("is_synthetic", False))
    ]
    if not genuine_obs:
        genuine_obs = list(observations)  # fallback if all marked synthetic

    sorted_genuine = sorted(genuine_obs, key=lambda o: int(o["frame_id"]))

    first_o = sorted_genuine[0]
    last_o = sorted_genuine[-1]

    first_box = (
        float(first_o["x1"]), float(first_o["y1"]),
        float(first_o["x2"]), float(first_o["y2"]),
    )
    last_box = (
        float(last_o["x1"]), float(last_o["y1"]),
        float(last_o["x2"]), float(last_o["y2"]),
    )

    first_center = ((first_box[0] + first_box[2]) / 2.0, (first_box[1] + first_box[3]) / 2.0)
    last_center = ((last_box[0] + last_box[2]) / 2.0, (last_box[1] + last_box[3]) / 2.0)

    start_frame = int(first_o["frame_id"])
    end_frame = int(last_o["frame_id"])
    duration_frames = end_frame - start_frame + 1

    widths = [float(o["x2"]) - float(o["x1"]) for o in sorted_genuine]
    heights = [float(o["y2"]) - float(o["y1"]) for o in sorted_genuine]

    vx, vy, motion_reliable, support_cnt = estimate_tracklet_velocity(
        sorted_genuine, tail_window=tail_window, min_support=min_support
    )
    speed = float(np.sqrt(vx * vx + vy * vy))
    direction_rad = float(np.arctan2(vy, vx)) if speed > 1e-4 else 0.0

    # Extract appearance metadata from gallery_summary if available
    g_status = "APPEARANCE_STARVED"
    num_ex = 0
    anchor_q = 0.0
    mean_q = 0.0
    coverage = 0.0

    if gallery_summary is not None:
        g_status = str(gallery_summary.get("gallery_status", "APPEARANCE_STARVED"))
        num_ex = int(gallery_summary.get("selected_exemplar_count", 0))
        anchor_q = float(gallery_summary.get("anchor_quality", gallery_summary.get("mean_quality", 0.0)))
        mean_q = float(gallery_summary.get("mean_quality", 0.0))
        coverage = float(gallery_summary.get("coverage_ratio", 0.0))

    detection_keys = [
        str(o.get("source_detection_key", f"{sequence_id}:{int(o['frame_id']):06d}:{int(o.get('det_idx', 0)):04d}"))
        for o in sorted_genuine
    ]

    tracklet_key = make_tracklet_key(sequence_id, tracklet_id)

    return TrackletTrajectorySummary(
        sequence_id=sequence_id,
        tracker_run_id=tracker_run_id,
        tracker_name=tracker_name,
        tracker_version=tracker_version,
        tracklet_id=tracklet_id,
        tracklet_key=tracklet_key,
        start_frame=start_frame,
        end_frame=end_frame,
        duration_frames=duration_frames,
        observation_count=len(observations),
        genuine_observation_count=len(sorted_genuine),
        first_box=first_box,
        last_box=last_box,
        first_center=first_center,
        last_center=last_center,
        mean_width=float(np.mean(widths)),
        mean_height=float(np.mean(heights)),
        median_width=float(np.median(widths)),
        median_height=float(np.median(heights)),
        std_width=float(np.std(widths)) if len(widths) > 1 else 0.0,
        std_height=float(np.std(heights)) if len(heights) > 1 else 0.0,
        velocity_x=vx,
        velocity_y=vy,
        speed=speed,
        motion_direction_rad=direction_rad,
        motion_reliable=motion_reliable,
        motion_support_count=support_cnt,
        gallery_status=g_status,
        num_exemplars=num_ex,
        anchor_quality=anchor_q,
        mean_appearance_quality=mean_q,
        descriptor_coverage=coverage,
        source_detection_keys=detection_keys,
    )


class CandidateGenerator:
    """
    Constructs candidate association edges between tracklets with hard constraint gating.
    Preserves plausible candidate edges and records 100% auditable rejection reasons.
    """

    def __init__(self, config: Optional[AssociationPolicyConfig] = None, fps: float = 25.0) -> None:
        self.config = config or AssociationPolicyConfig()
        self.fps = fps

    def build_tracklet_summaries(
        self,
        observations_by_tracklet: Dict[int, Sequence[Dict[str, Any]]],
        gallery_summaries_by_tracklet: Optional[Dict[int, Dict[str, Any]]] = None,
        sequence_id: str = "test_run",
        tracker_run_id: str = "run_d1_prompt3",
        tracker_name: str = "deep_eiou",
        tracker_version: str = "1.0",
    ) -> Dict[int, TrackletTrajectorySummary]:
        """
        Build summaries for all tracklets in the population.
        """
        gallery_summaries = gallery_summaries_by_tracklet or {}
        summaries: Dict[int, TrackletTrajectorySummary] = {}

        for t_id, obs_list in observations_by_tracklet.items():
            g_sum = gallery_summaries.get(t_id)
            summaries[t_id] = build_tracklet_summary(
                tracklet_id=t_id,
                observations=obs_list,
                gallery_summary=g_sum,
                sequence_id=sequence_id,
                tracker_run_id=tracker_run_id,
                tracker_name=tracker_name,
                tracker_version=tracker_version,
            )
        return summaries

    def find_copresence_conflicts(
        self,
        summaries: Dict[int, TrackletTrajectorySummary],
    ) -> Set[Tuple[int, int]]:
        """
        Identify unordered pairs (id_a, id_b) with id_a < id_b that co-exist in time.
        """
        conflicts: Set[Tuple[int, int]] = set()
        track_ids = sorted(summaries.keys())
        n = len(track_ids)

        for i in range(n):
            id_a = track_ids[i]
            s_a = summaries[id_a]
            for j in range(i + 1, n):
                id_b = track_ids[j]
                s_b = summaries[id_b]
                # Co-existence check: overlap in frame range
                if not (s_a.end_frame < s_b.start_frame or s_b.end_frame < s_a.start_frame):
                    conflicts.add((id_a, id_b))

        return conflicts

    def evaluate_pair(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
    ) -> Dict[str, Any]:
        """
        Evaluate a single directed tracklet pair (src -> dst).
        Returns a detailed evaluation record with eligibility disposition and exclusion reasons.
        """
        gap_frames = dst.start_frame - src.end_frame
        gap_seconds = gap_frames / self.fps if self.fps > 0 else 0.0

        # Raw displacement
        dx = dst.first_center[0] - src.last_center[0]
        dy = dst.first_center[1] - src.last_center[1]
        dist_px = float(np.sqrt(dx * dx + dy * dy))

        ref_scale = (src.mean_height + dst.mean_height) / 2.0
        normalized_dist = dist_px / max(ref_scale, 1.0)

        # Extrapolated prediction
        pred_dst_cx = src.last_center[0] + src.velocity_x * max(gap_frames, 0)
        pred_dst_cy = src.last_center[1] + src.velocity_y * max(gap_frames, 0)
        pred_error_px = float(np.sqrt((pred_dst_cx - dst.first_center[0]) ** 2 + (pred_dst_cy - dst.first_center[1]) ** 2))
        normalized_pred_error = pred_error_px / max(ref_scale, 1.0)

        # Category
        candidate_category = f"{src.gallery_status}-to-{dst.gallery_status}"

        # Evaluation record
        record: Dict[str, Any] = {
            "source_tracklet_id": src.tracklet_id,
            "target_tracklet_id": dst.tracklet_id,
            "source_tracklet_key": src.tracklet_key,
            "target_tracklet_key": dst.tracklet_key,
            "gap_frames": gap_frames,
            "gap_seconds": round(gap_seconds, 4),
            "raw_distance_px": round(dist_px, 2),
            "normalized_distance": round(normalized_dist, 4),
            "predicted_error_px": round(pred_error_px, 2),
            "normalized_predicted_error": round(normalized_pred_error, 4),
            "required_speed_px_per_frame": round(dist_px / gap_frames, 2) if gap_frames > 0 else 0.0,
            "candidate_category": candidate_category,
            "eligible": False,
            "cannot_link": False,
            "cannot_link_reason": None,
            "exclusion_reason": None,
            "candidate_generation_reason": None,
        }

        # Temporal evaluation
        if gap_frames < 0:
            record["cannot_link"] = True
            record["cannot_link_reason"] = "co_present_overlap"
            record["exclusion_reason"] = "temporal_overlap"
            return record

        if gap_frames == 0:
            record["cannot_link"] = True
            record["cannot_link_reason"] = "co_present_touching"
            record["exclusion_reason"] = "temporal_overlap_touching"
            return record

        if gap_frames > self.config.max_gap_frames:
            record["exclusion_reason"] = "gap_exceeded"
            return record

        # Speed feasibility evaluation
        req_speed = dist_px / gap_frames
        if req_speed > self.config.max_speed_px_per_frame:
            record["exclusion_reason"] = "speed_exceeded"
            return record

        # Eligible candidate
        record["eligible"] = True
        record["candidate_generation_reason"] = "spatiotemporal_window"
        return record

    def generate_candidates(
        self,
        summaries: Dict[int, TrackletTrajectorySummary],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Generate all candidate pairs across the tracklet population.

        Returns:
            (eligible_candidates, all_evaluations)
            - eligible_candidates: List of evaluation dicts where eligible == True.
            - all_evaluations: List of all evaluated directed pairs with full accounting.
        """
        all_evaluations: List[Dict[str, Any]] = []
        eligible_candidates: List[Dict[str, Any]] = []

        track_ids = sorted(summaries.keys())
        n = len(track_ids)

        for i in range(n):
            id_a = track_ids[i]
            src = summaries[id_a]
            for j in range(n):
                if i == j:
                    continue
                id_b = track_ids[j]
                dst = summaries[id_b]

                eval_rec = self.evaluate_pair(src, dst)
                all_evaluations.append(eval_rec)
                if eval_rec["eligible"]:
                    eligible_candidates.append(eval_rec)

        # Sort eligible deterministically by gap_frames, source_id, target_id
        eligible_candidates.sort(
            key=lambda c: (c["gap_frames"], c["source_tracklet_id"], c["target_tracklet_id"])
        )

        return eligible_candidates, all_evaluations

    def compute_candidate_generation_stats(
        self,
        all_evaluations: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Summarize candidate edge generation accounting across all evaluated directed pairs."""
        total = len(all_evaluations)
        eligible = sum(1 for e in all_evaluations if e["eligible"])
        rejected_overlap = sum(1 for e in all_evaluations if e.get("exclusion_reason") in ("temporal_overlap", "temporal_overlap_touching"))
        rejected_gap = sum(1 for e in all_evaluations if e.get("exclusion_reason") == "gap_exceeded")
        rejected_speed = sum(1 for e in all_evaluations if e.get("exclusion_reason") == "speed_exceeded")

        return {
            "total_directed_pairs_evaluated": total,
            "eligible_candidates": eligible,
            "rejected_temporal_overlap": rejected_overlap,
            "rejected_gap_exceeded": rejected_gap,
            "rejected_speed_exceeded": rejected_speed,
            "accounting_delta": total - (eligible + rejected_overlap + rejected_gap + rejected_speed),
        }


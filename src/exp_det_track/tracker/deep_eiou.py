# src/exp_det_track/tracker/deep_eiou.py
"""
Deep-EIoU Online Multi-Object Tracker Implementation.

Research Reference:
  Huang et al., "Iterative Scale-Up ExpansionIoU and Deep Features Association for
  Multi-Object Tracking in Sports," WACV Workshops 2024 / arXiv:2306.13074.
  Official Repository: https://github.com/hsiangwei0903/Deep-EIoU

Core Architectural Characteristics:
  1. No Kalman Filter: Dispenses with linear constant velocity prediction in dynamic sports,
     eliminating Kalman overshoot and drift under rapid acceleration and camera panning.
  2. Iterative Scale-Up ExpansionIoU (ISU-EIoU): Symmetrically expands bounding boxes around
     their centroids across an ordered sequence of scales (e.g. 1.0 -> 1.1 -> 1.2 -> 1.3),
     safely recovering fast player displacements without causing false-positive merges.
  3. Two-Stage Detection Association: Detections are partitioned into high-confidence
     (conf >= track_thresh) and low-confidence (low_thresh <= conf < track_thresh). High-conf
     detections match active and lost tracklets; low-conf detections recover partially occluded
     or motion-blurred tracklets without initiating new tracks.
  4. Contract Conformance: Emits verified TrackletObservationRecord objects preserving
     exact (sequence_id, frame_id, det_idx) composite key provenance.
  5. Strict Model Separation:
     - Mode A (D1): Pure ExpansionIoU geometric association (appearance disabled).
     - Mode B (D2): Internal OSNet appearance association (blocked if weights absent).
     - External Re-ID (Swin6 BPBReID) is downstream and strictly separated.
"""
from __future__ import annotations

from enum import IntEnum
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment

from src.exp_det_track.contracts.schemas import (
    DetectionRecord,
    TrackletObservationRecord,
)
from src.exp_det_track.contracts.config_schema import DeepEIoUTrackerConfig


# -----------------------------------------------------------------------------
# 1. Pure NumPy ExpansionIoU Vectorized Computation
# -----------------------------------------------------------------------------

def expansion_iou_batch(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """
    Vectorized symmetrical ExpansionIoU computation between two sets of bounding boxes.

    Parameters:
        boxes_a: Array of shape (N, 4) in [x1, y1, x2, y2] pixel coordinates.
        boxes_b: Array of shape (M, 4) in [x1, y1, x2, y2] pixel coordinates.
        scale: Centroid expansion factor (s >= 1.0). When s == 1.0, returns standard IoU.

    Returns:
        np.ndarray of shape (N, M) with ExpansionIoU overlap scores in [0.0, 1.0].
    """
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    boxes_a = np.asarray(boxes_a, dtype=np.float32)
    boxes_b = np.asarray(boxes_b, dtype=np.float32)

    # Compute centroids and dimensions for boxes_a
    w_a = boxes_a[:, 2] - boxes_a[:, 0]
    h_a = boxes_a[:, 3] - boxes_a[:, 1]
    xc_a = (boxes_a[:, 0] + boxes_a[:, 2]) * 0.5
    yc_a = (boxes_a[:, 1] + boxes_a[:, 3]) * 0.5

    # Compute centroids and dimensions for boxes_b
    w_b = boxes_b[:, 2] - boxes_b[:, 0]
    h_b = boxes_b[:, 3] - boxes_b[:, 1]
    xc_b = (boxes_b[:, 0] + boxes_b[:, 2]) * 0.5
    yc_b = (boxes_b[:, 1] + boxes_b[:, 3]) * 0.5

    # Centroid expansion by scale s
    half_ws_a = (scale * w_a) * 0.5
    half_hs_a = (scale * h_a) * 0.5
    x1_a = xc_a - half_ws_a
    y1_a = yc_a - half_hs_a
    x2_a = xc_a + half_ws_a
    y2_a = yc_a + half_hs_a

    half_ws_b = (scale * w_b) * 0.5
    half_hs_b = (scale * h_b) * 0.5
    x1_b = xc_b - half_ws_b
    y1_b = yc_b - half_hs_b
    x2_b = xc_b + half_ws_b
    y2_b = yc_b + half_hs_b

    # Vectorized intersection
    inter_x1 = np.maximum(x1_a[:, None], x1_b[None, :])
    inter_y1 = np.maximum(y1_a[:, None], y1_b[None, :])
    inter_x2 = np.minimum(x2_a[:, None], x2_b[None, :])
    inter_y2 = np.minimum(y2_a[:, None], y2_b[None, :])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # Areas of expanded boxes
    area_a = (2.0 * half_ws_a) * (2.0 * half_hs_a)
    area_b = (2.0 * half_ws_b) * (2.0 * half_hs_b)

    union = area_a[:, None] + area_b[None, :] - inter_area
    union = np.maximum(union, 1e-6)

    eiou = inter_area / union
    return np.clip(eiou, 0.0, 1.0).astype(np.float32)


def linear_assignment(
    cost_matrix: np.ndarray,
    cost_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve bipartite matching using the Hungarian algorithm with a maximum cost threshold.

    Parameters:
        cost_matrix: Matrix of shape (N, M).
        cost_threshold: Matches with cost > cost_threshold are rejected.

    Returns:
        matches: Array of shape (K, 2) containing valid (row_idx, col_idx) pairs.
        unmatched_a: 1D array of unmatched row indices.
        unmatched_b: 1D array of unmatched column indices.
    """
    if cost_matrix.size == 0:
        return (
            np.empty((0, 2), dtype=int),
            np.arange(cost_matrix.shape[0], dtype=int),
            np.arange(cost_matrix.shape[1], dtype=int),
        )

    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    matches = []
    unmatched_a = list(range(cost_matrix.shape[0]))
    unmatched_b = list(range(cost_matrix.shape[1]))

    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= cost_threshold:
            matches.append((r, c))
            if r in unmatched_a:
                unmatched_a.remove(r)
            if c in unmatched_b:
                unmatched_b.remove(c)

    return (
        np.array(matches, dtype=int) if matches else np.empty((0, 2), dtype=int),
        np.array(unmatched_a, dtype=int),
        np.array(unmatched_b, dtype=int),
    )


# -----------------------------------------------------------------------------
# 2. Tracklet Representation and Lifecycle State Machine
# -----------------------------------------------------------------------------

class TrackState(IntEnum):
    """Deep-EIoU tracklet lifecycle states."""
    Tentative = 1   # Newly initiated, not yet confirmed by min_hits
    Tracked = 2     # Actively tracked in recent frame
    Lost = 3        # Temporarily lost (coasting up to max_age)
    Removed = 4     # Terminated (dead track)


class STrackEIoU:
    """
    Deep-EIoU single tracklet representation.
    
    Dispenses with Kalman state vector (x, y, a, h, dx, dy, da, dh) and maintains
    the exact confirmed bounding box coordinates and detection history.
    """

    def __init__(
        self,
        box: np.ndarray,
        score: float,
        frame_id: int,
        det_idx: int,
        sequence_id: str,
        track_id: int,
    ) -> None:
        self.track_id: int = track_id
        self.box: np.ndarray = np.asarray(box, dtype=np.float32)
        self.score: float = float(score)
        self.sequence_id: str = sequence_id
        
        self.state: TrackState = TrackState.Tentative
        self.start_frame: int = frame_id
        self.last_frame: int = frame_id
        self.last_det_idx: int = det_idx
        
        self.hit_streak: int = 1
        self.total_hits: int = 1
        self.time_since_update: int = 0
        
        # History of verified observations: (frame_id, det_idx, box, score)
        self.observations: List[Tuple[int, int, np.ndarray, float]] = [
            (frame_id, det_idx, self.box.copy(), self.score)
        ]

    @property
    def is_confirmed(self) -> bool:
        return self.state == TrackState.Tracked

    @property
    def is_lost(self) -> bool:
        return self.state == TrackState.Lost

    @property
    def is_removed(self) -> bool:
        return self.state == TrackState.Removed

    def mark_confirmed(self) -> None:
        self.state = TrackState.Tracked

    def mark_lost(self) -> None:
        self.state = TrackState.Lost

    def mark_removed(self) -> None:
        self.state = TrackState.Removed

    def mark_missed(self) -> None:
        """Advance time since update when track is not matched in a frame."""
        self.time_since_update += 1
        self.hit_streak = 0
        if self.state == TrackState.Tracked:
            self.state = TrackState.Lost

    def update(
        self,
        box: np.ndarray,
        score: float,
        frame_id: int,
        det_idx: int,
    ) -> None:
        """Update track with matched detection."""
        self.box = np.asarray(box, dtype=np.float32)
        self.score = float(score)
        self.last_frame = frame_id
        self.last_det_idx = det_idx
        self.time_since_update = 0
        self.hit_streak += 1
        self.total_hits += 1
        if self.state != TrackState.Tentative:
            self.state = TrackState.Tracked
        self.observations.append((frame_id, det_idx, self.box.copy(), self.score))

    def to_observation_record(
        self,
        tracker_name: str = "deep_eiou",
        tracker_version: str = "1.0.0",
        tracker_run_id: str = "online_run",
    ) -> TrackletObservationRecord:
        """Convert current observation to typed Prompt 2 TrackletObservationRecord."""
        return TrackletObservationRecord(
            sequence_id=self.sequence_id,
            tracker_name=tracker_name,
            tracker_version=tracker_version,
            tracker_run_id=tracker_run_id,
            tracklet_id=self.track_id,
            frame_id=self.last_frame,
            det_idx=self.last_det_idx,
            x1=float(self.box[0]),
            y1=float(self.box[1]),
            x2=float(self.box[2]),
            y2=float(self.box[3]),
            detector_confidence=float(self.score),
            observation_status="confirmed" if self.is_confirmed else "tentative",
            is_synthetic=False,
            box_source="original",
            source_detection_key=f"{self.sequence_id}:{self.last_frame:06d}:{self.last_det_idx:04d}",
        )


# -----------------------------------------------------------------------------
# 3. Deep-EIoU Online Tracker Class
# -----------------------------------------------------------------------------

class DeepEIoUTracker:
    """
    Online multi-object tracker combining Iterative Scale-Up ExpansionIoU
    and two-stage detection association.
    """

    def __init__(self, config: Optional[DeepEIoUTrackerConfig] = None) -> None:
        self.config: DeepEIoUTrackerConfig = config or DeepEIoUTrackerConfig()
        
        # Validate Mode B requirements
        if self.config.internal_app_enabled:
            chk = self.config.internal_app_checkpoint
            if not chk or not os.path.exists(chk):
                raise FileNotFoundError(
                    f"Mode B (D2: Deep-EIoU with internal appearance) requested, but checkpoint "
                    f"not found at '{chk}'. Mode B is blocked due to missing OSNet weights. "
                    f"Please run Mode A (D1: pure ExpansionIoU) with internal_app_enabled=False."
                )

        self._frame_count: int = 0
        self._next_track_id: int = 1
        
        # Tracklet pools
        self.tracked_stracks: List[STrackEIoU] = []    # Confirmed active
        self.lost_stracks: List[STrackEIoU] = []       # Confirmed lost (coasting)
        self.tentative_stracks: List[STrackEIoU] = []  # Unconfirmed
        self.removed_stracks: List[STrackEIoU] = []    # Terminated tracks
        
        # Diagnostics accumulators
        self._diagnostics_history: List[Dict[str, Any]] = []
        self._cumulative_scale_matches: Dict[float, int] = {}
        self._stage1_match_count: int = 0
        self._stage2_match_count: int = 0

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def active_track_count(self) -> int:
        return len(self.tracked_stracks)

    @property
    def lost_track_count(self) -> int:
        return len(self.lost_stracks)

    @property
    def total_tracks_spawned(self) -> int:
        return self._next_track_id - 1

    def reset(self) -> None:
        """Reset internal state, frame counters, and tracklet pools."""
        self._frame_count = 0
        self._next_track_id = 1
        self.tracked_stracks.clear()
        self.lost_stracks.clear()
        self.tentative_stracks.clear()
        self.removed_stracks.clear()
        self._diagnostics_history.clear()
        self._cumulative_scale_matches.clear()
        self._stage1_match_count = 0
        self._stage2_match_count = 0

    def _get_scale_sequence(self) -> List[float]:
        """Return the ordered list of expansion scales."""
        if hasattr(self.config, "scale_list") and self.config.scale_list:
            return list(self.config.scale_list)
        # Compute dynamically from scale_steps and expansion_factor
        steps = max(1, self.config.scale_steps)
        max_s = self.config.expansion_factor
        if steps == 1 or max_s <= 1.0:
            return [1.0]
        return list(np.linspace(1.0, max_s, steps + 1))

    def _match_iterative_scale_up(
        self,
        tracks: List[STrackEIoU],
        detections: List[DetectionRecord],
        scales: List[float],
        iou_threshold: float,
    ) -> Tuple[List[Tuple[STrackEIoU, DetectionRecord]], List[STrackEIoU], List[DetectionRecord], Dict[float, int]]:
        """
        Perform Iterative Scale-Up ExpansionIoU association across the specified scale sequence.
        """
        matched_pairs: List[Tuple[STrackEIoU, DetectionRecord]] = []
        scale_match_counts: Dict[float, int] = {s: 0 for s in scales}

        if not tracks or not detections:
            return matched_pairs, list(tracks), list(detections), scale_match_counts

        unmatched_tracks = list(tracks)
        unmatched_dets = list(detections)
        cost_thresh = 1.0 - iou_threshold

        for s in scales:
            if not unmatched_tracks or not unmatched_dets:
                break

            track_boxes = np.array([t.box for t in unmatched_tracks], dtype=np.float32)
            det_boxes = np.array([[d.x1, d.y1, d.x2, d.y2] for d in unmatched_dets], dtype=np.float32)

            eiou_mat = expansion_iou_batch(track_boxes, det_boxes, scale=s)
            cost_mat = 1.0 - eiou_mat

            matches, u_t_idx, u_d_idx = linear_assignment(cost_mat, cost_threshold=cost_thresh)

            # Extract matches for this scale
            new_unmatched_tracks = []
            new_unmatched_dets = []
            matched_track_indices = set()
            matched_det_indices = set()

            for r, c in matches:
                matched_pairs.append((unmatched_tracks[r], unmatched_dets[c]))
                matched_track_indices.add(r)
                matched_det_indices.add(c)
                scale_match_counts[s] += 1

            for idx, t in enumerate(unmatched_tracks):
                if idx not in matched_track_indices:
                    new_unmatched_tracks.append(t)

            for idx, d in enumerate(unmatched_dets):
                if idx not in matched_det_indices:
                    new_unmatched_dets.append(d)

            unmatched_tracks = new_unmatched_tracks
            unmatched_dets = new_unmatched_dets

        return matched_pairs, unmatched_tracks, unmatched_dets, scale_match_counts

    def update(
        self,
        detections: List[DetectionRecord],
        frame_id: int,
        frame_image: Optional[np.ndarray] = None,
    ) -> List[TrackletObservationRecord]:
        """
        Execute single-frame tracking update step via Deep-EIoU.

        Parameters:
            detections: List of verified DetectionRecord objects for this frame.
            frame_id: Sequential integer frame index.
            frame_image: Optional BGR image array (reserved for GMC or visual overlay).

        Returns:
            List of confirmed TrackletObservationRecord objects active and observed in this frame.
        """
        self._frame_count += 1
        scales = self._get_scale_sequence()
        track_thresh = getattr(self.config, "track_thresh", 0.60)
        low_thresh = getattr(self.config, "low_thresh", 0.10)
        iou_thresh = self.config.iou_threshold
        max_age = self.config.max_age
        min_hits = self.config.min_hits

        # Step 1: Partition detections by confidence
        dets_high: List[DetectionRecord] = []
        dets_low: List[DetectionRecord] = []
        for det in detections:
            if det.conf >= track_thresh:
                dets_high.append(det)
            elif det.conf >= low_thresh:
                dets_low.append(det)

        # Step 2: Pool confirmed active and lost tracks for Stage 1
        pool_tracks = self.tracked_stracks + self.lost_stracks

        # Step 3: Stage 1 association (High-confidence detections with iterative scale-up)
        stage1_matches, unmatched_pool, unmatched_dets_high, scale_counts = self._match_iterative_scale_up(
            pool_tracks, dets_high, scales, iou_thresh
        )
        self._stage1_match_count += len(stage1_matches)
        for s, cnt in scale_counts.items():
            self._cumulative_scale_matches[s] = self._cumulative_scale_matches.get(s, 0) + cnt

        # Update matched tracks from Stage 1
        activated_stracks: List[STrackEIoU] = []
        for track, det in stage1_matches:
            box = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
            track.update(box, det.conf, frame_id, det.det_idx)
            activated_stracks.append(track)

        # Separate remaining unmatched tracks into tracked vs lost
        unmatched_tracked = [t for t in unmatched_pool if t.is_confirmed]
        unmatched_lost = [t for t in unmatched_pool if t.is_lost]

        # Step 4: Stage 2 association (Low-confidence detections with unmatched confirmed tracks)
        # Low-confidence detections are matched using unit scale (s=1.0)
        stage2_matches, unmatched_tracked_after_stage2, unmatched_dets_low, _ = self._match_iterative_scale_up(
            unmatched_tracked, dets_low, [1.0], iou_thresh
        )
        self._stage2_match_count += len(stage2_matches)

        for track, det in stage2_matches:
            box = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
            track.update(box, det.conf, frame_id, det.det_idx)
            activated_stracks.append(track)

        # Step 5: Associate remaining high-conf detections with tentative tracklets
        tentative_matches, unmatched_tentative, remaining_dets_high, _ = self._match_iterative_scale_up(
            self.tentative_stracks, unmatched_dets_high, [1.0], iou_thresh
        )

        for track, det in tentative_matches:
            box = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
            track.update(box, det.conf, frame_id, det.det_idx)
            if track.total_hits >= min_hits:
                track.mark_confirmed()
                activated_stracks.append(track)

        # Step 6: Initialize new tracklets from remaining high-confidence detections
        new_tentatives: List[STrackEIoU] = []
        for det in remaining_dets_high:
            box = np.array([det.x1, det.y1, det.x2, det.y2], dtype=np.float32)
            new_track = STrackEIoU(
                box=box,
                score=det.conf,
                frame_id=frame_id,
                det_idx=det.det_idx,
                sequence_id=det.sequence_id,
                track_id=self._next_track_id,
            )
            self._next_track_id += 1

            if min_hits <= 1:
                new_track.mark_confirmed()
                activated_stracks.append(new_track)
            else:
                new_tentatives.append(new_track)

        # Step 7: Update lifecycle states of unmatched tracks
        # Unmatched confirmed tracks become lost
        for track in unmatched_tracked_after_stage2:
            track.mark_missed()
            # If still within max_age, stays in lost pool; otherwise removed
            if track.time_since_update > max_age:
                track.mark_removed()
                self.removed_stracks.append(track)

        # Unmatched lost tracks increment coast age
        for track in unmatched_lost:
            track.mark_missed()
            if track.time_since_update > max_age:
                track.mark_removed()
                self.removed_stracks.append(track)

        # Unmatched tentative tracks: removed once consecutive misses exceed tentative_max_misses (default 0 => 1 miss discards)
        tent_max_misses = int(getattr(self.config, "tentative_max_misses", 0))
        for track in unmatched_tentative:
            track.mark_missed()
            if track.time_since_update > tent_max_misses:
                track.mark_removed()
                self.removed_stracks.append(track)

        # Step 8: Rebuild active track pools
        # Active tracked pool: all currently confirmed tracks updated in this frame
        self.tracked_stracks = [t for t in activated_stracks if t.is_confirmed]
        
        # Lost pool: confirmed tracks that were missed in this or previous frames and not yet removed
        all_lost_candidates = (
            [t for t in unmatched_tracked_after_stage2 if t.is_lost and not t.is_removed]
            + [t for t in unmatched_lost if t.is_lost and not t.is_removed]
        )
        # Deduplicate lost pool by track_id
        seen_lost_ids = set()
        self.lost_stracks = []
        for t in all_lost_candidates:
            if t.track_id not in seen_lost_ids:
                seen_lost_ids.add(t.track_id)
                self.lost_stracks.append(t)

        # Tentative pool: active tentative tracks
        self.tentative_stracks = (
            [t for t in self.tentative_stracks if t.state == TrackState.Tentative and not t.is_removed]
            + new_tentatives
        )

        # Step 9: Collect diagnostic snapshot
        frame_diag = {
            "frame_id": frame_id,
            "input_detections": len(detections),
            "dets_high": len(dets_high),
            "dets_low": len(dets_low),
            "stage1_matches": len(stage1_matches),
            "stage2_matches": len(stage2_matches),
            "scale_matches": scale_counts,
            "active_tracks": len(self.tracked_stracks),
            "lost_tracks": len(self.lost_stracks),
            "tentative_tracks": len(self.tentative_stracks),
            "spawned_this_frame": len(new_tentatives) + (len(remaining_dets_high) if min_hits <= 1 else 0),
        }
        self._diagnostics_history.append(frame_diag)

        # Step 10: Emit confirmed TrackletObservationRecord objects
        # Only tracks updated and confirmed in the current frame are emitted
        observations: List[TrackletObservationRecord] = [
            t.to_observation_record(
                tracker_name=self.config.tracker_name,
                tracker_version=self.config.tracker_version,
            )
            for t in self.tracked_stracks
        ]
        return observations

    def get_tracker_diagnostics(self) -> Dict[str, Any]:
        """Return diagnostic metrics including expansion steps, matching rates, and track counts."""
        total_matched = self._stage1_match_count + self._stage2_match_count
        return {
            "tracker_name": self.config.tracker_name,
            "tracker_version": self.config.tracker_version,
            "total_frames": self._frame_count,
            "total_tracks_spawned": self.total_tracks_spawned,
            "active_tracks_final": len(self.tracked_stracks),
            "lost_tracks_final": len(self.lost_stracks),
            "removed_tracks_total": len(self.removed_stracks),
            "stage1_high_conf_matches": self._stage1_match_count,
            "stage2_low_conf_matches": self._stage2_match_count,
            "total_matches": total_matched,
            "scale_step_breakdown": dict(self._cumulative_scale_matches),
            "frame_diagnostics": self._diagnostics_history,
        }

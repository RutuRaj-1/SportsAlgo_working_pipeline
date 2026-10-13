# src/exp_det_track/tracker/boosttrack.py
"""
BoostTrack++ core tracker — IoU-only, no ReID.

This is a clean-room adaptation of BoostTrack++, stripped to IoU-only
matching as required by project constraints (no ReID to avoid false merges
in grassroots football where players look similar).

Key design:
  - Each player detection is a Detection namedtuple [tlbr, conf].
  - Each tracked player is a Track object with its own Kalman state.
  - Per-frame update:
      1. Predict Kalman states forward.
      2. (Optional) Apply GMC warp to correct for camera pan.
      3. Cascade match: confirmed tracks first, then tentative.
      4. Update matched tracks with new detections.
      5. Increment age of unmatched tracks (marks as lost).
      6. Create new tracks for unmatched detections.
      7. Kill tracks that exceeded max_age.
  - Output: only tracks with hit_streak >= min_hits are "active" (confirmed).

Track state machine:
  tentative -> confirmed (after min_hits consecutive hits)
  confirmed -> lost (after missing a hit)
  lost -> confirmed (if re-associated within max_age frames)
  lost -> killed (if not re-associated within max_age frames, removed)

Reference: https://github.com/vukasin-stanojevic/BoostTrack (MIT License)
"""

from __future__ import annotations

import logging
from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from .kalman_filter import (
    KalmanFilter,
    xyxy_to_cxcyarh,
    cxcyarh_to_xyxy,
)
from .matching import cascade_match, bytetrack_two_stage_match
from .gmc import warp_predicted_boxes
from src.config import validate_bt2_config
from src.exp_det_track.postprocess.reid_appearance import (
    TrackAppearance,
    aggregate_track_parts,
    masked_cosine_with_unmasked_fallback,
)

_log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Detection input type
# ---------------------------------------------------------------------------

class Detection(NamedTuple):
    """Single detection from NMS stage."""
    tlbr: np.ndarray   # shape (4,): [x1, y1, x2, y2] in original pixel coords
    conf: float        # confidence score [0, 1]
    det_idx: int = -1  # original per-frame det_idx from stage_1/stage_2 (-1 = unknown)
    # §3 appearance veto: per-detection descriptor from Stage-2b embeddings.
    # None when veto OFF or detection has no valid embedding (embed_valid=False at Stage 2b).
    parts: Optional[np.ndarray] = None  # shape (K, D): per-part embeddings, L2-normalized
    vis: Optional[np.ndarray] = None    # shape (K,): per-part visibility scores in [0, 1]


# ---------------------------------------------------------------------------
# Track class
# ---------------------------------------------------------------------------

# Shared Kalman filter instance (stateless — state passed in/out)
_KF = KalmanFilter()

# Global track ID counter (class variable, resets per BoostTracker instance)
_TRACK_COUNT = 0


class Track:
    """
    Represents one tracked object (player).

    Each Track owns a Kalman mean+covariance pair and maintains hit/miss
    counts to determine whether it is tentative, confirmed, or lost.
    """

    def __init__(self, detection: Detection, track_id: int) -> None:
        """
        Initialise track from the first detection.

        Args:
            detection: First observed bounding box + confidence.
            track_id:  Unique integer ID for this track.
        """
        # Convert x1y1x2y2 detection to cx,cy,ar,h for Kalman
        meas = xyxy_to_cxcyarh(detection.tlbr)
        self.mean, self.covariance = _KF.initiate(meas)

        self.track_id: int = track_id
        self.conf: float = detection.conf
        # §8: original det_idx of the detection that created/last-updated this track
        self.last_det_idx: int = detection.det_idx

        # Hit / miss counters
        self.hits: int = 1        # total confirmed hits
        self.hit_streak: int = 1  # consecutive frames with a detection
        self.age: int = 1         # frames since track was first created
        self.time_since_update: int = 0  # frames since last detection hit

        # §3 running appearance accumulator (incremental visibility-weighted mean).
        # Mathematically identical to aggregate_track_parts computed online — NOT a separate EMA.
        # Per part p: running Σ(vis_p · parts_p) and Σ(vis_p).
        # Track appearance = Σ(vis·parts) / Σvis, L2-normalized per part.
        self._app_sum: Optional[np.ndarray] = None    # (K, D): running weighted embedding sum
        self._vis_sum: Optional[np.ndarray] = None    # (K,): running visibility sum
        self._app_count: int = 0                      # contributing descriptors count (maturity gate)

        # Seed from first detection if it has descriptors
        if detection.parts is not None and detection.vis is not None:
            v = np.clip(detection.vis, 0.0, 1.0)
            self._app_sum = v[:, np.newaxis] * detection.parts  # (K, D)
            self._vis_sum = v.copy()                             # (K,)
            self._app_count = 1

        # H4 ORU: Kalman state saved at the last detection frame (post-update, pre-predict).
        # Restored on re-association after a coast gap to correct velocity estimation.
        # None until the first update() call (initiate() sets mean/cov but no pre-predict save).
        self._last_obs_mean: Optional[np.ndarray] = None
        self._last_obs_cov: Optional[np.ndarray] = None

    # --- Kalman operations ---

    def predict(self) -> None:
        """Run Kalman predict step (called once per frame before matching)."""
        # H4 ORU: save the pre-predict Kalman state on the LAST DETECTION FRAME
        # (time_since_update == 0 means: the track had a detection in the previous frame).
        # This stored state is the post-update, pre-predict state at the last observation —
        # exactly what ORU needs to replay the re-observation during re-association.
        if self.time_since_update == 0:
            self._last_obs_mean = self.mean.copy()
            self._last_obs_cov = self.covariance.copy()

        # ROCM-inspired exponential velocity decay during occlusion (HybridSORT, AAAI 2024).
        # Original: binary 0.5x on first miss — too aggressive (at t=1: 0.50x, t=3: 0.125x).
        # ROCM: geometric decay 0.85^t — gentler (at t=1: 0.85x, t=3: 0.61x).
        # Effect: predicted box stays closer to the player's actual position during brief
        # occlusions, allowing IoU re-association without spawning a new track.
        if self.time_since_update > 0:
            decay = 0.85 ** self.time_since_update  # exponential decay factor
            self.mean[4] *= decay   # damp vcx (camera-compensated x-velocity)
            self.mean[5] *= decay   # damp vcy (camera-compensated y-velocity)

        self.mean, self.covariance = _KF.predict(self.mean, self.covariance)
        self.age += 1
        self.time_since_update += 1

    def update(self, detection: Detection, oru_enabled: bool = False, oru_min_gap: int = 2) -> None:
        """
        Update Kalman state with a matched detection.

        Args:
            detection:   The matched detection bounding box + confidence.
            oru_enabled: Enable OC-SORT Observation-centric Re-Update (H4). When True and
                         the track coasted ≥ oru_min_gap frames, the Kalman state is restored
                         to last-seen, re-observed, and re-predicted forward before the normal
                         update. Default False → byte-identical to pre-H4 path.
            oru_min_gap: Minimum coast gap (frames) required to trigger ORU. 1-frame misses
                         don't benefit (velocity barely changed), default 2.
        """
        meas = xyxy_to_cxcyarh(detection.tlbr)

        if (
            oru_enabled
            and self.time_since_update >= oru_min_gap
            and self._last_obs_mean is not None
            and self._last_obs_cov is not None
        ):
            # OC-SORT ORU replay (Cao et al., CVPR 2023):
            # 1. Restore Kalman state to the last detection frame (post-update, pre-predict)
            mean = self._last_obs_mean.copy()
            cov  = self._last_obs_cov.copy()
            # 2. Re-observe the last known position (virtual update at last-seen box).
            #    The last measurement is the position component of the stored mean.
            last_meas = mean[:4]  # [cx, cy, ar, h] — the last observed measurement
            mean, cov = _KF.update(mean, cov, last_meas)
            # 3. Re-predict forward G frames with ROCM velocity decay applied each step.
            #    This replicates what predict() would have done across the coast gap.
            G = self.time_since_update
            for step in range(1, G + 1):
                decay = 0.85 ** step
                mean[4] *= decay  # damp vcx
                mean[5] *= decay  # damp vcy
                mean, cov = _KF.predict(mean, cov)
            # 4. Standard Kalman update with the new detection on the corrected state
            self.mean, self.covariance = _KF.update(mean, cov, meas)
            _log.debug(
                "[Track] ORU applied: track_id=%d gap=%d frames",
                self.track_id, G,
            )
        else:
            # Standard update path — byte-identical when ORU OFF or gap < oru_min_gap
            self.mean, self.covariance = _KF.update(self.mean, self.covariance, meas)

        self.conf = detection.conf
        # §8: record the original det_idx of the detection matched this frame
        self.last_det_idx = detection.det_idx
        self.hits += 1
        self.hit_streak += 1
        self.time_since_update = 0
        self.update_appearance(detection.parts, detection.vis)

    def mark_missed(self) -> None:
        """Mark this track as unmatched this frame (no detection associated)."""
        # hit_streak resets on any miss — used to detect re-acquisition
        self.hit_streak = 0

    def update_appearance(self, parts: Optional[np.ndarray], vis: Optional[np.ndarray]) -> None:
        """Update running appearance accumulator with a new detection's descriptor.

        Called on each confirmed (non-vetoed) assignment. No-op when parts is None
        (detection has no valid embedding — veto was either OFF or abstained).
        """
        if parts is None or vis is None:
            return
        v = np.clip(vis, 0.0, 1.0)
        if self._app_sum is None:
            # First valid descriptor for this track
            self._app_sum = v[:, np.newaxis] * parts  # (K, D)
            self._vis_sum = v.copy()                   # (K,)
        else:
            self._app_sum += v[:, np.newaxis] * parts
            self._vis_sum += v
        self._app_count += 1

    @property
    def running_appearance(self) -> Optional[TrackAppearance]:
        """Current running appearance descriptor, or None if no descriptors accumulated.

        Returns (parts[K, D] L2-normalized per part, mean_visibility[K]).
        Mathematically identical to aggregate_track_parts over all contributing detections.
        """
        if self._app_count == 0 or self._app_sum is None or self._vis_sum is None:
            return None
        K, D = self._app_sum.shape
        parts = np.zeros((K, D), np.float32)
        for k in range(K):
            w = self._vis_sum[k]
            if w > 1e-9:
                ak = self._app_sum[k] / w
            else:
                ak = self._app_sum[k]  # all-masked part → unweighted (shouldn't happen with seeding)
            n = np.linalg.norm(ak)
            parts[k] = ak / n if n > 1e-9 else ak
        return parts, self._vis_sum / max(self._app_count, 1)

    # --- State queries ---

    def is_confirmed(self, min_hits: int) -> bool:
        """Return True if track has >= min_hits consecutive hits."""
        return self.hit_streak >= min_hits

    def is_previously_confirmed(self, min_hits: int) -> bool:
        """Return True if track has ever accumulated >= min_hits total hits.
        Does NOT reset on a miss, unlike is_confirmed(). Added for Fix 1."""
        return self.hits >= min_hits

    def is_lost(self) -> bool:
        """Return True if the track missed at least one frame."""
        return self.time_since_update > 0

    def is_dead(self, max_age: int) -> bool:
        """Return True if track has been lost for more than max_age frames."""
        return self.time_since_update > max_age

    def is_in_lost_bank(self, max_age: int, bt2_lost_max_age: int) -> bool:
        """Return True if track is lost beyond max_age but within the extended lost bank."""
        return max_age < self.time_since_update <= (max_age + bt2_lost_max_age)

    def get_tlbr(self) -> np.ndarray:
        """Return current predicted bounding box as [x1, y1, x2, y2]."""
        return cxcyarh_to_xyxy(self.mean[:4])

    def get_state(self) -> dict:
        """Return track state as a dict for output Parquet row."""
        tlbr = self.get_tlbr()
        return {
            "track_id": self.track_id,
            "x1": float(tlbr[0]),
            "y1": float(tlbr[1]),
            "x2": float(tlbr[2]),
            "y2": float(tlbr[3]),
            "conf": float(self.conf),
            "src_det_idx": int(self.last_det_idx),
        }


# ---------------------------------------------------------------------------
# BoostTracker — per-frame update engine
# ---------------------------------------------------------------------------

class BoostTracker:
    """
    BoostTrack++ tracker with IoU-based matching and optional §3 appearance veto.

    This class manages the full set of active and lost tracks.

    Lifecycle:
        tracker = BoostTracker(max_age=30, min_hits=3, iou_thresh=0.3)
        for frame_id, dets in enumerate(frame_detections):
            active_tracks = tracker.update(dets)
            # active_tracks: list of confirmed Track objects for this frame
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 3,
        iou_thresh: float = 0.3,
        veto_enabled: bool = False,
        veto_floor: float = 0.75,
        veto_min_age: int = 10,
        oru_enabled: bool = False,
        oru_min_gap: int = 2,
        birth_gate_enabled: bool = False,
        birth_min_conf: float = 0.0,
        birth_min_h: float = 0.0,
        birth_edge_margin: float = 0.0,
        app_match_enabled: bool = False,
        app_match_lambda: float = 0.0,
        app_match_min_age: int = 10,
        bt2_enabled: bool = False,
        bt2_high_conf: float = 0.6,
        bt2_low_conf: float = 0.35,
        bt2_lost_max_age: int = 30,
        bt2_lost_iou_thresh: float = 0.5,
    ) -> None:
        """
        Args:
            max_age:      Frames a track can go without detection before being killed.
                          Higher = more robust to occlusion, but risks ghost tracks.
            min_hits:     Consecutive detections required before a track is output.
                          Higher = fewer false tracks, but later track start.
            iou_thresh:   Minimum IoU to accept a track-detection match.
                          Lower = more permissive matching (may cause ID switches).
            veto_enabled: Enable §3 in-tracker appearance veto (default False — byte-identical OFF).
            veto_floor:   Cosine similarity floor below which a match is vetoed (default 0.75).
            veto_min_age: Minimum contributing descriptor count before a track is veto-eligible
                          (maturity gate; default 10, reuses REID_APP_MIN_TRACK_AGE).
            oru_enabled:  Enable H4 OC-SORT Observation-centric Re-Update (default False —
                          byte-identical OFF). When True, re-acquisition after a coast gap corrects
                          the Kalman velocity estimate using both the last-seen and new observations.
            oru_min_gap:  Minimum coast gap (frames) before ORU fires (default 2). 1-frame misses
                          don't benefit significantly from ORU.
            bt2_enabled:  Enable Combination 1 ByteTrack-inspired two-stage association (default False).
            bt2_high_conf: High-confidence detection tier threshold (Pass 1).
            bt2_low_conf:  Low-confidence detection tier floor (Pass 2).
            bt2_lost_max_age: Additional coast frames for lost bank retention beyond max_age.
            bt2_lost_iou_thresh: Tighter IoU acceptance gate for low-conf lost-bank recovery.
        """
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_thresh = iou_thresh

        # Combination 1: BT2 configuration validation & initialization
        validate_bt2_config(
            enabled=bt2_enabled,
            high_conf=bt2_high_conf,
            low_conf=bt2_low_conf,
            lost_max_age=bt2_lost_max_age,
            lost_iou_thresh=bt2_lost_iou_thresh,
        )
        self.bt2_enabled = bt2_enabled
        self.bt2_high_conf = bt2_high_conf
        self.bt2_low_conf = bt2_low_conf
        self.bt2_lost_max_age = bt2_lost_max_age
        self.bt2_lost_iou_thresh = bt2_lost_iou_thresh

        self._tracks: List[Track] = []   # all live tracks (confirmed + tentative + lost)
        self._next_id: int = 1           # next track ID to assign (1-indexed)
        self._frame_count: int = 0       # frame counter for startup grace period

        # §3 in-tracker appearance veto
        self.veto_enabled = veto_enabled
        self.veto_floor = veto_floor
        self.veto_min_age = veto_min_age
        self._veto_count: int = 0  # total vetoes this run (for summary log)

        # H4 OC-SORT ORU
        self.oru_enabled = oru_enabled
        self.oru_min_gap = oru_min_gap

        # §9.4 birth gate (sliver suppression at spawn; all-inactive => byte-identical spawn loop)
        self.birth_gate_enabled = birth_gate_enabled
        self.birth_min_conf = birth_min_conf
        self.birth_min_h = birth_min_h
        self.birth_edge_margin = birth_edge_margin
        self._frame_wh: Optional[Tuple[int, int]] = None  # (W, H) from the last frame with pixels (edge gate)
        self._birth_suppressed: int = 0                    # total births blocked this run (summary log)

        # §9.3 appearance term in the MATCH assignment (default-OFF => geometry-only, byte-identical)
        self.app_match_enabled = app_match_enabled
        self.app_match_lambda = app_match_lambda
        self.app_match_min_age = app_match_min_age

    @property
    def tracks(self) -> List[Track]:
        """All currently alive tracks (confirmed + tentative + lost)."""
        return self._tracks

    def update(
        self,
        detections: List[Detection],
        frame_bgr: Optional[np.ndarray] = None,
        gmc: Optional[object] = None,
    ) -> List[Track]:
        """
        Main per-frame update. Called once per frame with all NMS-kept detections.

        Args:
            detections: List of Detection namedtuples for this frame.
            frame_bgr:  Optional raw BGR frame. Required if gmc is not None.
            gmc:        Optional ORB_GMC instance. If provided, its warp estimate
                        is applied to Kalman predicted positions before matching
                        (corrects for camera panning).

        Returns:
            List of confirmed Track objects for this frame (track_id, bbox, conf).
            Tentative tracks are tracked internally but not returned.
        """
        self._frame_count += 1

        # §9.4 birth gate: remember frame dims (for the edge sub-gate) from any frame with pixels.
        if frame_bgr is not None:
            self._frame_wh = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))

        # --- Step 1: Kalman predict all tracks ---
        for track in self._tracks:
            track.predict()

        # --- Step 2: GMC warp on predicted Kalman states (camera pan correction) ---
        if gmc is not None and frame_bgr is not None and len(self._tracks) > 0:
            # Get warp from current frame vs previous frame
            warp = gmc.apply(frame_bgr)
            if not np.allclose(warp, np.eye(2, 3)):  # skip if identity (first frame)
                # Warp each track's predicted mean (cx, cy components)
                stacked_means = np.array([t.mean for t in self._tracks])  # (N, 8)
                warped_means = warp_predicted_boxes(stacked_means, warp)
                for i, track in enumerate(self._tracks):
                    # Only update cx, cy (indices 0, 1) — leave ar, h, velocities intact
                    track.mean[0] = warped_means[i, 0]  # cx
                    track.mean[1] = warped_means[i, 1]  # cy
        elif gmc is not None and frame_bgr is not None:
            # No tracks yet — still call gmc.apply to advance its frame state
            gmc.apply(frame_bgr)

        # --- Step 3: Cascade matching ---
        # --- Step 3: Cascade or BT2 matching ---
        if not self.bt2_enabled:
            # Fix 1: Use is_previously_confirmed() instead of is_confirmed() for cascade pool assignment.
            confirmed_idx = [
                i for i, t in enumerate(self._tracks)
                if t.is_previously_confirmed(self.min_hits) and not t.is_dead(self.max_age)
            ]
            tentative_idx = [
                i for i, t in enumerate(self._tracks)
                if not t.is_previously_confirmed(self.min_hits) and not t.is_dead(self.max_age)
            ]

            # §9.3: appearance-cost callback for the assignment (geometry still gates acceptance). Built only
            # when enabled; reuses the SAME appearance math as the §3 veto (aggregate_track_parts +
            # masked_cosine_with_unmasked_fallback). A[i,j] = 1-cos for mature, non-abstaining pairs, else 0.
            app_cost_fn = self._build_app_cost_fn(detections) if (
                self.app_match_enabled and self.app_match_lambda > 0.0) else None

            matches, unmatched_tracks, unmatched_dets = cascade_match(
                tracks=self._tracks,
                detections=detections,
                iou_thresh=self.iou_thresh,
                confirmed_indices=confirmed_idx,
                tentative_indices=tentative_idx,
                app_cost_fn=app_cost_fn,
                app_lambda=self.app_match_lambda,
            )
        else:
            # Combination 1: ByteTrack-inspired two-stage confidence association + lost-track memory
            confirmed_idx = [
                i for i, t in enumerate(self._tracks)
                if t.is_previously_confirmed(self.min_hits) and t.time_since_update <= self.max_age
            ]
            tentative_idx = [
                i for i, t in enumerate(self._tracks)
                if not t.is_previously_confirmed(self.min_hits) and t.time_since_update <= self.max_age
            ]
            lost_bank_idx = [
                i for i, t in enumerate(self._tracks)
                if t.is_previously_confirmed(self.min_hits)
                and self.max_age < t.time_since_update <= (self.max_age + self.bt2_lost_max_age)
            ]

            app_cost_fn = self._build_app_cost_fn(detections) if (
                self.app_match_enabled and self.app_match_lambda > 0.0) else None

            matches, unmatched_tracks, unmatched_high_dets, unmatched_low_dets = bytetrack_two_stage_match(
                tracks=self._tracks,
                detections=detections,
                confirmed_indices=confirmed_idx,
                tentative_indices=tentative_idx,
                lost_bank_indices=lost_bank_idx,
                iou_thresh=self.iou_thresh,
                lost_iou_thresh=self.bt2_lost_iou_thresh,
                high_conf_thresh=self.bt2_high_conf,
                low_conf_thresh=self.bt2_low_conf,
                app_cost_fn=app_cost_fn,
                app_lambda=self.app_match_lambda,
            )
            # Under BT2, only unmatched high-confidence detections can spawn new tracks
            unmatched_dets = unmatched_high_dets

        # --- Step 3.5: §3 in-tracker appearance VETO (post-cascade, pre-update) ---
        # Veto matches where the detection's appearance is confidently different from
        # the track's running appearance. Vetoed det → unmatched (spawns new track).
        # Vetoed track → unmatched (coasts per max_age). Only when veto_enabled=True.
        if self.veto_enabled and matches:
            vetoed_match_indices = []
            for mi, (track_idx, det_idx) in enumerate(matches):
                trk = self._tracks[track_idx]
                det = detections[det_idx]
                # Maturity gate: only veto tracks with enough contributing descriptors
                if trk._app_count < self.veto_min_age:
                    continue
                trk_app = trk.running_appearance
                if trk_app is None or det.parts is None or det.vis is None:
                    continue  # abstain — no descriptor either side → motion decides
                # Normalize the raw per-detection embedding the SAME way the track side is: a single
                # detection is a 1-frame tracklet, so run it through aggregate_track_parts (per-part
                # L2-normalize). load_embeddings returns RAW (non-unit) part vectors (norm≈14); passing
                # them straight in makes masked/mean cosine return ‖det‖·cos (~14×), not a cosine, so the
                # floor never bites. This mirrors the §4b aflink path, which aggregates BOTH sides.
                det_app = aggregate_track_parts(det.parts[None, :, :], det.vis[None, :])
                cos, mode = masked_cosine_with_unmasked_fallback(trk_app, det_app)
                if mode == "abstain":
                    continue  # truly no descriptor → motion decides
                if cos < self.veto_floor:
                    _log.warning(
                        "[Tracker] VETO: frame=%d track_id=%d det_idx=%d "
                        "cos=%.4f mode=%s floor=%.4f",
                        self._frame_count, trk.track_id, det.det_idx,
                        cos, mode, self.veto_floor,
                    )
                    vetoed_match_indices.append(mi)
                    self._veto_count += 1
            # Remove vetoed matches (reverse order to keep indices valid)
            if vetoed_match_indices:
                for mi in sorted(vetoed_match_indices, reverse=True):
                    track_idx, det_idx = matches.pop(mi)
                    unmatched_tracks.append(track_idx)
                    # For track birth: only high-confidence detections may spawn a new track
                    if not self.bt2_enabled or float(detections[det_idx].conf) >= self.bt2_high_conf:
                        unmatched_dets.append(det_idx)

        # --- Step 4: Update matched tracks ---
        for track_idx, det_idx in matches:
            self._tracks[track_idx].update(
                detections[det_idx],
                oru_enabled=self.oru_enabled,
                oru_min_gap=self.oru_min_gap,
            )

        # --- Step 5: Mark unmatched tracks as missed ---
        for track_idx in unmatched_tracks:
            self._tracks[track_idx].mark_missed()

        # --- Step 6: Create new tracks for unmatched detections ---
        for det_idx in unmatched_dets:
            if self.bt2_enabled and float(detections[det_idx].conf) < self.bt2_high_conf:
                continue  # Never birth track from low-conf det
            if self.birth_gate_enabled and not self._birth_allowed(detections[det_idx]):
                self._birth_suppressed += 1
                continue  # §9.4: suppress a doomed ghost/edge/low-conf sliver seed
            new_track = Track(detection=detections[det_idx], track_id=self._next_id)
            self._next_id += 1
            self._tracks.append(new_track)

        # --- Step 7: Remove dead tracks (exceeded max_age / extended lifetime without a hit) ---
        if not self.bt2_enabled:
            alive_tracks = [t for t in self._tracks if not t.is_dead(self.max_age)]
        else:
            alive_tracks = [
                t for t in self._tracks
                if (
                    (t.is_previously_confirmed(self.min_hits) and t.time_since_update <= (self.max_age + self.bt2_lost_max_age))
                    or
                    (not t.is_previously_confirmed(self.min_hits) and t.time_since_update <= self.max_age)
                )
            ]
        killed = len(self._tracks) - len(alive_tracks)
        if killed > 0:
            _log.debug("[Tracker] Killed %d dead tracks (max_age=%d)", killed, self.max_age)
        self._tracks = alive_tracks

        # --- Return active (output) tracks ---
        # During startup (first min_hits frames), relax requirement to output
        # any track that has been seen at least once (helps early-frame coverage).
        # After startup, only confirmed tracks are output.
        if self._frame_count <= self.min_hits:
            # Startup grace: output all tracks that have at least 1 hit
            output = [t for t in self._tracks if t.time_since_update == 0]
        else:
            # Normal operation: only confirmed, actively-updating tracks
            if not self.bt2_enabled:
                output = [
                    t for t in self._tracks
                    if t.is_confirmed(self.min_hits) and t.time_since_update == 0
                ]
            else:
                # Under BT2: reactivated previously-confirmed tracks or confirmed tracks that updated this frame
                output = [
                    t for t in self._tracks
                    if (t.is_confirmed(self.min_hits) or t.is_previously_confirmed(self.min_hits))
                    and t.time_since_update == 0
                ]

        return output

    def _build_app_cost_fn(self, detections: List[Detection]):
        """§9.3: return ``fn(track_indices, det_indices) -> A[M,N]`` appearance cost for the assignment.

        A[m,n] = 1 - cos(track running appearance, det descriptor) for a MATURE track (>= app_match_min_age
        contributing descriptors) with a descriptor on both sides and a non-abstaining masked cosine; else 0
        (appearance says nothing → geometry decides that pair). Detection descriptors are aggregated the SAME
        way the §3 veto does (a 1-frame tracklet through aggregate_track_parts), so §3/§4b/§9.3 share ONE
        appearance implementation. Per-det descriptors are cached across the M×N pairs of this frame."""
        det_app_cache: dict = {}

        def _det_app(j: int):
            if j not in det_app_cache:
                d = detections[j]
                if d.parts is None or d.vis is None:
                    det_app_cache[j] = None
                else:
                    det_app_cache[j] = aggregate_track_parts(d.parts[None, :, :], d.vis[None, :])
            return det_app_cache[j]

        def app_cost_fn(track_indices: List[int], det_indices: List[int]) -> np.ndarray:
            A = np.zeros((len(track_indices), len(det_indices)), dtype=np.float32)
            for m, ti in enumerate(track_indices):
                trk = self._tracks[ti]
                if trk._app_count < self.app_match_min_age:
                    continue  # immature → appearance abstains for this track
                trk_app = trk.running_appearance
                if trk_app is None:
                    continue
                for n, dj in enumerate(det_indices):
                    da = _det_app(dj)
                    if da is None:
                        continue
                    cos, mode = masked_cosine_with_unmasked_fallback(trk_app, da)
                    if mode == "abstain":
                        continue
                    A[m, n] = 1.0 - cos
            return A

        return app_cost_fn

    def _birth_allowed(self, det: Detection) -> bool:
        """§9.4 birth gate: may this unmatched detection spawn a NEW track?

        Suppresses ghost/edge/low-conf sliver seeds. Each sub-gate is INACTIVE when its threshold is 0, so
        an all-zero config (or gate disabled) is byte-identical to the ungated spawn. The edge sub-gate needs
        frame dims (from a GMC frame); when unknown it is skipped rather than guessed."""
        if self.birth_min_conf > 0.0 and float(det.conf) < self.birth_min_conf:
            return False
        x1, y1, x2, y2 = (float(v) for v in det.tlbr)
        if self.birth_min_h > 0.0 and (y2 - y1) < self.birth_min_h:
            return False
        if self.birth_edge_margin > 0.0 and self._frame_wh is not None:
            m = self.birth_edge_margin
            W, H = self._frame_wh
            if x1 < m or y1 < m or x2 > (W - m) or y2 > (H - m):
                return False
        return True

    def get_all_track_ids(self) -> List[int]:
        """Return track IDs of all currently alive tracks (for debugging)."""
        return [t.track_id for t in self._tracks]

    def reset(self) -> None:
        """Reset tracker state (use before starting a new video or pass)."""
        self._tracks = []
        self._next_id = 1
        self._frame_count = 0

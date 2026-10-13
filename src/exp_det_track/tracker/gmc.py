# src/exp_det_track/tracker/gmc.py
"""
ORB-based Global Motion Compensation (GMC) for camera pan correction.

Purpose:
  Football cameras frequently pan to follow the ball. Without GMC, a camera
  pan causes all players' pixel positions to shift, which looks like player
  motion to the Kalman filter. This creates spurious velocity estimates and
  causes ID switches.

  ORB-GMC fixes this by estimating the affine warp between consecutive frames
  using ORB feature matching, then applying the inverse warp to the Kalman
  predicted positions before IoU matching. Result: the tracker sees "camera-
  stable" coordinates, preventing pan-induced ID switches.

Algorithm:
  1. Resize frame to 1/downscale for speed (default: half size)
  2. Detect ORB keypoints on the resized frame
  3. Match keypoints with previous frame using BFMatcher + ratio test
  4. Estimate affine warp using RANSAC (robust to player-motion outliers)
  5. Scale warp back to original resolution
  6. Return 2x3 affine matrix (or identity if estimation fails)

CPU-only: uses OpenCV (no CUDA dependency).

Adapted from BoT-SORT (MIT License):
  https://github.com/NirAharon/BoT-SORT

Default tuning (2025-06):
  downscale=4.0 → 1920px frame → 480px search space, ~35ms/frame vs ~120ms at 2.0.
  n_orb_features=300: sufficient at 480px; 500 was for 540px (ds=2.0).
"""

from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np

_log = logging.getLogger(__name__)


class ORB_GMC:
    """
    ORB-based Global Motion Compensation.

    Usage:
        gmc = ORB_GMC(downscale=2.0)
        warp = gmc.apply(frame)   # returns 2x3 float32 affine matrix
        # On first call, returns identity (no previous frame to compare)

    The returned warp matrix maps from current frame coords to previous frame
    coords — i.e., it compensates for camera motion.

    Thread safety: Not thread-safe. One instance per process / tracker pass.
    """

    def __init__(
        self,
        downscale: float = 4.0,
        n_orb_features: int = 300,
        fast_threshold: int = 20,
        ransac_thresh: float = 3.0,
        min_inliers: int = 10,
    ) -> None:
        """
        Args:
            downscale:      Frame downscale factor before ORB detection.
                            Higher = faster but less accurate.
                            Default: 4.0 (1920px → 480px, ~35ms/frame).
                            Use 2.0 for higher accuracy at cost of ~120ms/frame.
            n_orb_features: Max number of ORB keypoints to detect.
                            300 is sufficient at 480px (ds=4.0);
                            raise to 500 if using ds=2.0.
            fast_threshold: FAST corner detector threshold for ORB.
            ransac_thresh:  Pixel distance threshold for RANSAC inlier/outlier.
            min_inliers:    Minimum inlier count to accept the estimated warp.
                            Below this, returns identity (no compensation).
        """
        self._downscale = max(1, float(downscale))
        self._ransac_thresh = ransac_thresh
        self._min_inliers = min_inliers

        # ORB detector + BFMatcher with Hamming distance (for binary descriptors)
        self._detector = cv2.FastFeatureDetector_create(threshold=fast_threshold)
        self._extractor = cv2.ORB_create(nfeatures=n_orb_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        # Previous frame state
        self._prev_frame: Optional[np.ndarray] = None
        self._prev_keypoints: Optional[list] = None
        self._prev_descriptors: Optional[np.ndarray] = None

        # Track whether the first frame has been processed
        self._initialized: bool = False

        # --- GMC failure tracking ---
        # Counts consecutive frames where GMC fell back to identity.
        # A non-zero streak means the tracker is running blind (no pan correction).
        self._fail_streak: int = 0
        self._frame_counter: int = 0   # monotonic frame index for log context

    def apply(
        self,
        raw_frame: np.ndarray,
        detections: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Estimate the affine warp between this frame and the previous frame.

        Args:
            raw_frame:  Current frame as (H, W, 3) uint8 BGR image.
            detections: Optional (N, 4) array of detection boxes [x1,y1,x2,y2].
                        If provided, keypoints inside detection boxes are given
                        lower weight (players move independently from background).
                        Currently unused (kept for API compatibility).

        Returns:
            2x3 float32 affine matrix. Apply to Kalman predicted center
            coordinates to move them into camera-stable space.
            Returns identity on first call or if estimation fails.
        """
        # Monotonic frame index for log context (see _frame_counter docstring).
        self._frame_counter += 1

        # Convert to grayscale for feature detection
        if raw_frame.ndim == 3:
            gray = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = raw_frame.copy()  # already grayscale

        # Downscale for speed
        h, w = gray.shape[:2]
        ds = self._downscale
        if ds > 1.0:
            gray_small = cv2.resize(gray, (int(w / ds), int(h / ds)))
        else:
            gray_small = gray

        # --- First frame: store and return identity ---
        if not self._initialized:
            self._store_frame(gray_small)
            self._initialized = True
            return np.eye(2, 3, dtype=np.float32)  # identity warp

        # --- Detect ORB keypoints + compute descriptors ---
        keypoints = self._detector.detect(gray_small, None)
        keypoints, descriptors = self._extractor.compute(gray_small, keypoints)

        # --- Benign startup: no usable previous frame yet ---
        # The init (and reset) path stores a frame WITHOUT descriptors, so the
        # first comparison after start always lands here. This is expected, not
        # a failure — keep it quiet (DEBUG) so a WARNING always means a real
        # affine-estimation failure.
        if self._prev_descriptors is None or len(self._prev_keypoints) < self._min_inliers:
            _log.debug(
                "[GMC] No usable previous frame yet (frame=%d) — returning identity warp",
                self._frame_counter,
            )
            self._store_frame(gray_small, keypoints, descriptors)
            return np.eye(2, 3, dtype=np.float32)

        # --- Failure path 1/4: the current frame yielded too few features ---
        if descriptors is None or len(keypoints) < self._min_inliers:
            self._fail_streak += 1
            _log.warning(
                "[GMC] affine estimation failed (reason=too_few_features): "
                "%d keypoints — returning identity warp "
                "(frame=%d, consecutive failures=%d)",
                len(keypoints or []), self._frame_counter, self._fail_streak,
            )
            self._store_frame(gray_small, keypoints, descriptors)
            return np.eye(2, 3, dtype=np.float32)

        # --- Match descriptors using kNN (k=2) + Lowe ratio test ---
        matches_knn = self._matcher.knnMatch(
            self._prev_descriptors,
            descriptors,
            k=2,
        )
        good_matches = []
        for m_pair in matches_knn:
            if len(m_pair) < 2:
                continue
            m, n = m_pair
            # Lowe ratio test: keep matches where best match is significantly
            # better than second-best (0.75 is the standard ratio)
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)

        if len(good_matches) < self._min_inliers:
            self._fail_streak += 1
            _log.warning(
                "[GMC] affine estimation failed (reason=too_few_matches): "
                "%d good matches — returning identity warp "
                "(frame=%d, consecutive failures=%d)",
                len(good_matches), self._frame_counter, self._fail_streak,
            )
            self._store_frame(gray_small, keypoints, descriptors)
            return np.eye(2, 3, dtype=np.float32)

        # Extract matched point coordinates
        src_pts = np.float32(
            [self._prev_keypoints[m.queryIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)
        dst_pts = np.float32(
            [keypoints[m.trainIdx].pt for m in good_matches]
        ).reshape(-1, 1, 2)

        # --- Estimate affine warp using RANSAC ---
        warp_small, inlier_mask = cv2.estimateAffinePartial2D(
            src_pts,
            dst_pts,
            method=cv2.RANSAC,
            ransacReprojThreshold=self._ransac_thresh,
            maxIters=2000,
            confidence=0.99,
        )

        if warp_small is None:
            self._fail_streak += 1
            _log.warning(
                "[GMC] affine estimation failed (reason=ransac_failed): "
                "estimateAffinePartial2D returned None — returning identity warp "
                "(frame=%d, consecutive failures=%d)",
                self._frame_counter, self._fail_streak,
            )
            self._store_frame(gray_small, keypoints, descriptors)
            return np.eye(2, 3, dtype=np.float32)

        n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
        if n_inliers < self._min_inliers:
            self._fail_streak += 1
            _log.warning(
                "[GMC] affine estimation failed (reason=too_few_inliers): "
                "%d RANSAC inliers (min=%d) — returning identity warp "
                "(frame=%d, consecutive failures=%d)",
                n_inliers, self._min_inliers, self._frame_counter, self._fail_streak,
            )
            self._store_frame(gray_small, keypoints, descriptors)
            return np.eye(2, 3, dtype=np.float32)

        # --- Scale warp back to original resolution ---
        # The warp was estimated on the downscaled frame.
        # Translation components must be scaled up; rotation/scale components unchanged.
        warp = warp_small.copy().astype(np.float32)
        warp[0, 2] *= ds   # tx component (column 2, row 0)
        warp[1, 2] *= ds   # ty component (column 2, row 1)

        _log.debug("[GMC] Warp estimated: inliers=%d  tx=%.2f  ty=%.2f", n_inliers, warp[0, 2], warp[1, 2])

        # Successful estimation — clear the consecutive-failure streak.
        self._fail_streak = 0

        # Store current frame for next call
        self._store_frame(gray_small, keypoints, descriptors)
        return warp

    def reset(self) -> None:
        """Reset state (e.g., when starting a new video or new tracking pass)."""
        self._prev_frame = None
        self._prev_keypoints = None
        self._prev_descriptors = None
        self._initialized = False
        self._fail_streak = 0
        self._frame_counter = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _store_frame(
        self,
        frame: np.ndarray,
        keypoints: Optional[list] = None,
        descriptors: Optional[np.ndarray] = None,
    ) -> None:
        """Cache current frame's keypoints and descriptors for next call."""
        self._prev_frame = frame
        self._prev_keypoints = keypoints
        self._prev_descriptors = descriptors


# ---------------------------------------------------------------------------
# Apply warp to Kalman predicted centers
# ---------------------------------------------------------------------------

def warp_predicted_boxes(
    track_means: np.ndarray,
    warp: np.ndarray,
) -> np.ndarray:
    """
    Apply affine warp to an array of Kalman predicted [cx, cy, ar, h] states.

    Only the center (cx, cy) is warped. Aspect ratio and height are unchanged
    because camera panning is a 2D translation/rotation of pixel coordinates,
    not a scale change of object sizes.

    Args:
        track_means: (N, 8) Kalman state vectors [cx, cy, ar, h, vcx, vcy, var, vh].
        warp:        2x3 float32 affine matrix from ORB_GMC.apply().

    Returns:
        (N, 8) modified Kalman state vectors with warped (cx, cy).
    """
    if track_means.shape[0] == 0:
        return track_means

    # Extract center points: (N, 2)
    centers = track_means[:, :2].copy()  # cx, cy

    # Apply affine warp: p' = R * p + t
    R = warp[:2, :2]   # 2x2 rotation+scale
    t = warp[:2, 2]    # 2x1 translation

    # Vectorised: (N, 2) = (N, 2) @ R.T + t
    new_centers = centers @ R.T + t

    # Write back into a copy of the state array
    warped_means = track_means.copy()
    warped_means[:, 0] = new_centers[:, 0]  # cx
    warped_means[:, 1] = new_centers[:, 1]  # cy
    return warped_means

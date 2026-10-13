# src/exp_det_track/tracker/kalman_filter.py
"""
8-state Kalman filter for bounding box tracking.

State vector: [cx, cy, ar, h, vcx, vcy, var, vh]
  cx, cy  — bounding box center (pixels)
  ar      — aspect ratio (width / height)
  h       — height (pixels)
  vcx...  — corresponding velocities

Observation model: direct observation of [cx, cy, ar, h] (linear).
Motion model: constant velocity.

Adapted from BoT-SORT / Deep SORT lineage (MIT License).
BoT-SORT reference: https://github.com/NirAharon/BoT-SORT
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

# ---------------------------------------------------------------------------
# Chi-squared 0.95 quantile table (for Mahalanobis gating)
# Used to gate out detections that are too far from the predicted position.
# ---------------------------------------------------------------------------
CHI2INV95 = {
    1: 3.8415,
    2: 5.9915,
    3: 7.8147,
    4: 9.4877,
    5: 11.070,
    6: 12.592,
    7: 14.067,
    8: 15.507,
    9: 16.919,
}


class KalmanFilter:
    """
    Standard 8-state linear Kalman filter for bounding box tracking.

    State representation uses (cx, cy, ar, h) for the position component
    and their first-order velocities for the velocity component.

    This class is NOT aware of track IDs. Track state management lives in
    boosttrack.py. One KalmanFilter instance is shared across all tracks
    (stateless filter — state is passed in/out on every call).
    """

    # Relative uncertainty weights (from Deep SORT / BoT-SORT)
    _STD_WEIGHT_POSITION: float = 1.0 / 20.0
    _STD_WEIGHT_VELOCITY: float = 1.0 / 160.0

    def __init__(self) -> None:
        ndim = 4  # position dims: cx, cy, ar, h
        dt = 1.0  # time step (1 frame)

        # --- State transition matrix F: [pos, vel] -> [pos + vel*dt, vel] ---
        self._motion_mat = np.eye(2 * ndim, 2 * ndim)  # 8x8
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt  # pos[i] += vel[i] * dt

        # --- Observation matrix H: maps state -> measurement [cx, cy, ar, h] ---
        self._update_mat = np.eye(ndim, 2 * ndim)  # 4x8

    # ------------------------------------------------------------------
    # Public API: initiate, predict, update, gating_distance
    # ------------------------------------------------------------------

    def initiate(self, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Create a new Kalman state from a first detection measurement.

        Args:
            measurement: [cx, cy, ar, h] — bounding box in center format

        Returns:
            (mean, covariance): 8-vector mean and 8x8 covariance matrix.
            Velocity is initialised to zero. Uncertainty is proportional
            to bounding box height (larger boxes have more positional uncertainty).
        """
        mean_pos = measurement           # shape (4,)
        mean_vel = np.zeros_like(mean_pos)
        mean = np.concatenate([mean_pos, mean_vel])  # shape (8,)

        h = measurement[3]  # bounding box height used to scale uncertainty

        # Initial covariance: diagonal, position uncertainty larger than velocity
        std = [
            2 * self._STD_WEIGHT_POSITION * h,   # cx uncertainty
            2 * self._STD_WEIGHT_POSITION * h,   # cy uncertainty
            1e-2,                                  # ar uncertainty (scale-invariant)
            2 * self._STD_WEIGHT_POSITION * h,   # h uncertainty
            10 * self._STD_WEIGHT_VELOCITY * h,  # vcx uncertainty
            10 * self._STD_WEIGHT_VELOCITY * h,  # vcy uncertainty
            1e-5,                                  # var uncertainty
            10 * self._STD_WEIGHT_VELOCITY * h,  # vh uncertainty
        ]
        covariance = np.diag(np.square(std))  # shape (8, 8)
        return mean, covariance

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman predict step (time update).

        Propagates the state forward one frame using constant velocity model.
        Adds process noise Q proportional to bounding box size.

        Args:
            mean:       8-vector of current state.
            covariance: 8x8 covariance matrix.

        Returns:
            (predicted_mean, predicted_covariance)
        """
        h = mean[3]  # current height for scaling process noise

        # Process noise Q (diagonal): position noise grows with height
        std_pos = [
            self._STD_WEIGHT_POSITION * h,
            self._STD_WEIGHT_POSITION * h,
            1e-2,
            self._STD_WEIGHT_POSITION * h,
        ]
        std_vel = [
            self._STD_WEIGHT_VELOCITY * h,
            self._STD_WEIGHT_VELOCITY * h,
            1e-5,
            self._STD_WEIGHT_VELOCITY * h,
        ]
        motion_cov = np.diag(np.square(std_pos + std_vel))  # Q, shape (8,8)

        # Predict: x_pred = F * x,  P_pred = F * P * F^T + Q
        mean_pred = self._motion_mat @ mean
        cov_pred = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean_pred, cov_pred

    def project(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Project Kalman state into measurement space.

        Used in the update step to compute the innovation.

        Args:
            mean:       8-vector state.
            covariance: 8x8 covariance.

        Returns:
            (projected_mean, projected_covariance) in measurement space (4-dim).
        """
        h = mean[3]

        # Measurement noise R (diagonal)
        std_r = [
            self._STD_WEIGHT_POSITION * h,
            self._STD_WEIGHT_POSITION * h,
            1e-1,
            self._STD_WEIGHT_POSITION * h,
        ]
        innovation_cov = np.diag(np.square(std_r))  # R, shape (4,4)

        # S = H * P * H^T + R
        mean_proj = self._update_mat @ mean
        cov_proj = self._update_mat @ covariance @ self._update_mat.T + innovation_cov
        return mean_proj, cov_proj

    def update(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run Kalman update step (measurement update).

        Fuses predicted state with new detection measurement.

        Args:
            mean:        8-vector predicted state.
            covariance:  8x8 predicted covariance.
            measurement: 4-vector [cx, cy, ar, h] detection.

        Returns:
            (updated_mean, updated_covariance): posterior state.
        """
        # Project state into measurement space
        proj_mean, proj_cov = self.project(mean, covariance)

        # Kalman gain: K = P * H^T * S^{-1}
        # Rewritten as: S * K^T = H * P  (since P is symmetric: P^T = P)
        # cho_solve(S, H*P) returns S^{-1} * H * P with shape (4, 8)
        # Then K = (S^{-1} * H * P)^T has shape (8, 4)
        chol_factor, lower = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        kalman_gain = scipy.linalg.cho_solve(
            (chol_factor, lower),
            self._update_mat @ covariance,  # H @ P: shape (4, 8) — correct for cho_solve
            check_finite=False,
        ).T  # transpose (4, 8) -> (8, 4) = K

        # Innovation (residual): y = z - H * x_pred
        innovation = measurement - proj_mean  # shape (4,)

        # Update: x_post = x_pred + K * y
        new_mean = mean + innovation @ kalman_gain.T  # shape (8,)

        # Update: P_post = (I - K*H) * P
        new_cov = covariance - kalman_gain @ proj_cov @ kalman_gain.T  # shape (8,8)

        return new_mean, new_cov

    def gating_distance(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurements: np.ndarray,
        only_position: bool = False,
    ) -> np.ndarray:
        """
        Compute squared Mahalanobis distance between state and measurements.

        Used for gating: reject detections too far from the track's predicted
        position, preventing random far-away detections from hijacking tracks.

        Args:
            mean:         8-vector predicted state.
            covariance:   8x8 predicted covariance.
            measurements: (N, 4) array of candidate measurements [cx, cy, ar, h].
            only_position: If True, use only cx,cy dims (2-dim) for distance.

        Returns:
            (N,) array of squared Mahalanobis distances.
        """
        proj_mean, proj_cov = self.project(mean, covariance)

        if only_position:
            # Use only cx, cy (first 2 dims)
            proj_mean = proj_mean[:2]
            proj_cov = proj_cov[:2, :2]
            measurements = measurements[:, :2]

        # Cholesky solve: d^2 = (z - mu)^T * S^{-1} * (z - mu)
        chol_factor, lower = scipy.linalg.cho_factor(proj_cov, lower=True, check_finite=False)
        d = measurements - proj_mean  # shape (N, dim)
        # Solve S * z^T = d^T for z
        z = scipy.linalg.cho_solve(
            (chol_factor, lower),
            d.T,
            check_finite=False,
        )  # shape (dim, N)
        squared_maha = np.sum(d.T * z, axis=0)  # (N,)
        return squared_maha


# ---------------------------------------------------------------------------
# Coordinate conversion helpers (module-level, no class state needed)
# ---------------------------------------------------------------------------

def xywh_to_cxcyarh(xywh: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, w, h] to [cx, cy, ar, h].

    ar = w / h (aspect ratio). This is the Kalman state format.
    """
    x, y, w, h = xywh[..., 0], xywh[..., 1], xywh[..., 2], xywh[..., 3]
    cx = x + w / 2.0
    cy = y + h / 2.0
    ar = w / np.maximum(h, 1e-6)  # guard against h=0
    return np.stack([cx, cy, ar, h], axis=-1)


def xyxy_to_cxcyarh(xyxy: np.ndarray) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to [cx, cy, ar, h]."""
    x1, y1, x2, y2 = xyxy[..., 0], xyxy[..., 1], xyxy[..., 2], xyxy[..., 3]
    w = x2 - x1
    h = y2 - y1
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0
    ar = w / np.maximum(h, 1e-6)
    return np.stack([cx, cy, ar, h], axis=-1)


def cxcyarh_to_xyxy(cxcyarh: np.ndarray) -> np.ndarray:
    """Convert [cx, cy, ar, h] to [x1, y1, x2, y2]."""
    cx, cy, ar, h = (
        cxcyarh[..., 0],
        cxcyarh[..., 1],
        cxcyarh[..., 2],
        cxcyarh[..., 3],
    )
    w = ar * h
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return np.stack([x1, y1, x2, y2], axis=-1)

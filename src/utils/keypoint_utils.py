# src/utils/keypoint_utils.py
"""Utility functions for COCO 17-keypoint handling from YOLO26-Pose.

Backward-compatible with YOLO11-Pose: keypoint index order is identical
between YOLO11 and YOLO26 (both use standard COCO-17 skeleton).

Keypoints are stored as flat lists of 51 floats: 17 × (x, y, confidence).
Use `parse_keypoints()` to get a (17, 3) NumPy array, then the helper
functions for face-oriented analysis.

COCO keypoint index reference (YOLO11 = YOLO26, verified):
    0: nose            5: left_shoulder    10: right_wrist    15: left_ankle
    1: left_eye        6: right_shoulder   11: left_hip       16: right_ankle
    2: right_eye       7: left_elbow       12: right_hip
    3: left_ear        8: right_elbow      13: left_knee
    4: right_ear       9: left_wrist       14: right_knee

Face keypoints: indices 0-4 (nose, left_eye, right_eye, left_ear, right_ear).
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

# -----------------------------------------------------------------------
# COCO keypoint index constants
# -----------------------------------------------------------------------
NOSE = 0
LEFT_EYE = 1
RIGHT_EYE = 2
LEFT_EAR = 3
RIGHT_EAR = 4
LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6
LEFT_ELBOW = 7
RIGHT_ELBOW = 8
LEFT_WRIST = 9
RIGHT_WRIST = 10
LEFT_HIP = 11
RIGHT_HIP = 12
LEFT_KNEE = 13
RIGHT_KNEE = 14
LEFT_ANKLE = 15
RIGHT_ANKLE = 16

FACE_KEYPOINT_INDICES = [NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR]

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]


# -----------------------------------------------------------------------
# Parsing helpers
# -----------------------------------------------------------------------

def parse_keypoints(flat_kps: List[float]) -> np.ndarray:
    """Parse a flat 51-element list into a (17, 3) array of (x, y, conf).

    Args:
        flat_kps: List or array of exactly 51 floats as stored in the parquet.

    Returns:
        np.ndarray of shape (17, 3), dtype float32.
    """
    return np.array(flat_kps, dtype=np.float32).reshape(17, 3)


def get_face_keypoints(kps: np.ndarray) -> np.ndarray:
    """Extract face keypoints (nose, eyes, ears) from a (17, 3) array.

    Returns:
        np.ndarray of shape (5, 3) — [nose, left_eye, right_eye, left_ear, right_ear].
    """
    return kps[FACE_KEYPOINT_INDICES]


# -----------------------------------------------------------------------
# Facing / visibility helpers
# -----------------------------------------------------------------------

def is_facing_camera(kps: np.ndarray, min_conf: float = 0.4) -> bool:
    """Return True if the player is likely facing the camera.

    Logic: player is facing the camera if the *nose* OR at least one *eye*
    has keypoint confidence > min_conf.  Players facing away will have near-zero
    confidence on all three front-face keypoints.

    Args:
        kps:       (17, 3) keypoint array from `parse_keypoints()`.
        min_conf:  Minimum confidence threshold (default 0.4).

    Returns:
        bool — True if likely facing camera, False if facing away.
    """
    face_kps = get_face_keypoints(kps)  # (5, 3)
    nose_conf = float(face_kps[0, 2])
    eye_l_conf = float(face_kps[1, 2])
    eye_r_conf = float(face_kps[2, 2])
    return nose_conf > min_conf or eye_l_conf > min_conf or eye_r_conf > min_conf


def visible_face_keypoint_count(kps: np.ndarray, min_conf: float = 0.4) -> int:
    """Count how many face keypoints (0-4) exceed min_conf."""
    face_kps = get_face_keypoints(kps)
    return int(np.sum(face_kps[:, 2] > min_conf))


# -----------------------------------------------------------------------
# Head position / size estimators
# -----------------------------------------------------------------------

def estimate_head_center(
    kps: np.ndarray,
    min_conf: float = 0.4,
) -> Optional[Tuple[float, float]]:
    """Compute the centroid of all visible face keypoints.

    Uses nose + eyes for forward-facing players; ear + visible eye for
    profile views.  Returns None when no face keypoints are visible
    (e.g. player completely facing away, or confidence too low).

    Args:
        kps:      (17, 3) keypoint array.
        min_conf: Visibility threshold for individual keypoints.

    Returns:
        (cx, cy) tuple in pixel coordinates, or None.
    """
    face_kps = get_face_keypoints(kps)  # (5, 3)
    visible = face_kps[face_kps[:, 2] > min_conf]
    if len(visible) == 0:
        return None
    cx = float(np.mean(visible[:, 0]))
    cy = float(np.mean(visible[:, 1]))
    return (cx, cy)


def estimate_head_radius(
    kps: np.ndarray,
    bbox_h: float,
    min_conf: float = 0.4,
) -> float:
    """Estimate a crop radius for the head region.

    Primary estimate: if both eyes are visible, uses eye-span × 1.8.
    Fallback: bbox_height / 12  (face ≈ 1/6 of body height, half-box = H/12).

    Args:
        kps:      (17, 3) keypoint array.
        bbox_h:   Height of the player bounding box in pixels.
        min_conf: Confidence threshold for eye visibility.

    Returns:
        Radius in pixels (float).
    """
    face_kps = get_face_keypoints(kps)
    # offsets within the 5-element face_kps array: LEFT_EYE is index 1, RIGHT_EYE is index 2
    eye_l = face_kps[1]
    eye_r = face_kps[2]

    if eye_l[2] > min_conf and eye_r[2] > min_conf:
        eye_span = abs(float(eye_r[0]) - float(eye_l[0]))
        if eye_span > 3.0:  # at least 3 px between eyes
            return float(eye_span * 1.8)

    # Fallback: face is roughly 1/6 of body height, so half-box = bbox_h / 12
    return float(bbox_h / 12.0)


# -----------------------------------------------------------------------
# Shoulder-width helper (useful for body-size normalisation)
# -----------------------------------------------------------------------

def estimate_shoulder_width(kps: np.ndarray, min_conf: float = 0.3) -> Optional[float]:
    """Return shoulder width in pixels, or None if shoulders aren't visible.

    Args:
        kps:      (17, 3) keypoint array.
        min_conf: Confidence threshold.

    Returns:
        float width or None.
    """
    ls = kps[LEFT_SHOULDER]
    rs = kps[RIGHT_SHOULDER]
    if ls[2] > min_conf and rs[2] > min_conf:
        return float(abs(rs[0] - ls[0]))
    return None

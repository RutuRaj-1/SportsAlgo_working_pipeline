# src/exp_det_track/postprocess/match_calibrator.py
"""
Pairwise Match Calibrator and Calibrated Probability Scorer.
Re-exports the core MatchCalibrator from src.exp_det_track.match_calibrator.
"""
from __future__ import annotations

from src.exp_det_track.match_calibrator import (
    MatchCalibrator,
    MatchCalibratorConfig,
    AssociationDecision,
    FEATURE_NAMES,
)

__all__ = [
    "MatchCalibrator",
    "MatchCalibratorConfig",
    "AssociationDecision",
    "FEATURE_NAMES",
]

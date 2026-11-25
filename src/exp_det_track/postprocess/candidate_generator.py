# src/exp_det_track/postprocess/candidate_generator.py
"""
Candidate Edge Generation and Bounding Interface.
Re-exports the core CandidateGenerator from src.exp_det_track.candidate_generator.
"""
from __future__ import annotations

from src.exp_det_track.candidate_generator import (
    CandidateGenerator,
    TrackletTrajectorySummary,
    build_tracklet_summary,
    estimate_tracklet_velocity,
)

__all__ = [
    "CandidateGenerator",
    "TrackletTrajectorySummary",
    "build_tracklet_summary",
    "estimate_tracklet_velocity",
]

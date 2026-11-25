# src/exp_det_track/postprocess/multi_cue_fusion.py
"""
Multi-Cue Feature Engineering and Evidence Construction Interface.
Re-exports the core MultiCueFeatureExtractor from src.exp_det_track.multi_cue_fusion.
"""
from __future__ import annotations

from src.exp_det_track.multi_cue_fusion import (
    MultiCueFeatureExtractor,
    compute_bbox_iou,
)

__all__ = [
    "MultiCueFeatureExtractor",
    "compute_bbox_iou",
]

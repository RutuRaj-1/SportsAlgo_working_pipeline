# src/exp_det_track/multi_cue_fusion.py
"""
Multi-Cue Feature Engineering and Evidence Construction Interface for Long-Term Re-Identification.

Responsibilities:
  1. Extract and normalize appearance, motion, spatial, temporal, and quality cues.
  2. Compute cue-specific reliabilities in [0, 1]: r_app, r_motion, r_spatial, r_temporal.
  3. Enforce explicit representation of missing cues (no silent zero substitution for appearance).
  4. Build model-ready evidence vectors for calibrated match probability estimation.
  5. Preserve unmasked fallback visibility policy for Swin6 zero-filled vectors.

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 8.5, 8.6; Prompt 6 Specification.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.exp_det_track.candidate_generator import TrackletTrajectorySummary
from src.exp_det_track.contracts.schemas import CandidatePairRecord

_logger = logging.getLogger("sportsalgo.multi_cue_fusion")


def compute_bbox_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection over Union between two (x1, y1, x2, y2) bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter_area

    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


class MultiCueFeatureExtractor:
    """
    Constructs normalized multi-cue feature dictionaries, cue reliabilities, and missingness masks.
    """

    def __init__(self, fps: float = 25.0) -> None:
        self.fps = fps

    def compute_appearance_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
        exemplars_a: Optional[List[np.ndarray]] = None,
        exemplars_b: Optional[List[np.ndarray]] = None,
    ) -> Tuple[Dict[str, float], bool, Optional[str], float]:
        """
        Compute pairwise appearance evidence across Swin6 multi-exemplar galleries.

        Returns:
            (features_dict, appearance_available, missing_reason, r_app)
        """
        # If either gallery is empty or missing exemplars
        if not exemplars_a or not exemplars_b or len(exemplars_a) == 0 or len(exemplars_b) == 0:
            if (not exemplars_a or len(exemplars_a) == 0) and (not exemplars_b or len(exemplars_b) == 0):
                reason = "both_appearance_starved"
            elif not exemplars_a or len(exemplars_a) == 0:
                reason = "src_appearance_starved"
            else:
                reason = "dst_appearance_starved"

            features = {
                "cos_sim_anchor": float("nan"),
                "cos_sim_max": float("nan"),
                "cos_sim_mean": float("nan"),
                "cos_sim_min": float("nan"),
                "cos_sim_std": float("nan"),
                "num_comparisons": 0.0,
                "src_gallery_size": float(len(exemplars_a) if exemplars_a else 0),
                "dst_gallery_size": float(len(exemplars_b) if exemplars_b else 0),
                "src_anchor_quality": float(src.anchor_quality),
                "dst_anchor_quality": float(dst.anchor_quality),
            }
            return features, False, reason, 0.0

        # Both galleries have valid descriptors
        k_a = len(exemplars_a)
        k_b = len(exemplars_b)

        # Pairwise cosine similarity matrix
        sim_matrix = np.zeros((k_a, k_b), dtype=np.float32)
        for i, ea in enumerate(exemplars_a):
            norm_a = float(np.linalg.norm(ea))
            if norm_a <= 1e-6:
                continue
            for j, eb in enumerate(exemplars_b):
                norm_b = float(np.linalg.norm(eb))
                if norm_b <= 1e-6:
                    continue
                cos = float(np.dot(ea, eb) / (norm_a * norm_b))
                sim_matrix[i, j] = cos

        anchor_cos = float(sim_matrix[0, 0])
        max_cos = float(np.max(sim_matrix))
        mean_cos = float(np.mean(sim_matrix))
        min_cos = float(np.min(sim_matrix))
        std_cos = float(np.std(sim_matrix)) if (k_a * k_b) > 1 else 0.0

        # Cue reliability: function of anchor quality and gallery depth
        q_prod = max(0.0, src.anchor_quality * dst.anchor_quality)
        quality_factor = float(np.sqrt(q_prod))
        depth_factor = float(min(1.0, np.sqrt(min(k_a, k_b) / 3.0)))
        r_app = float(np.clip(quality_factor * depth_factor, 0.0, 1.0))

        features = {
            "cos_sim_anchor": round(anchor_cos, 4),
            "cos_sim_max": round(max_cos, 4),
            "cos_sim_mean": round(mean_cos, 4),
            "cos_sim_min": round(min_cos, 4),
            "cos_sim_std": round(std_cos, 4),
            "num_comparisons": float(k_a * k_b),
            "src_gallery_size": float(k_a),
            "dst_gallery_size": float(k_b),
            "src_anchor_quality": round(src.anchor_quality, 4),
            "dst_anchor_quality": round(dst.anchor_quality, 4),
        }
        return features, True, None, r_app

    def compute_spatial_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
        gap_frames: int,
    ) -> Tuple[Dict[str, float], float]:
        """
        Compute spatial displacement, predicted center error, and bounding box geometry consistency.

        Returns:
            (features_dict, r_spatial)
        """
        dx = dst.first_center[0] - src.last_center[0]
        dy = dst.first_center[1] - src.last_center[1]
        dist_px = float(np.sqrt(dx * dx + dy * dy))

        ref_scale = max(1.0, (src.mean_height + dst.mean_height) / 2.0)
        norm_dist = dist_px / ref_scale

        # Extrapolated prediction based on earlier tracklet velocity
        pred_dst_cx = src.last_center[0] + src.velocity_x * max(gap_frames, 0)
        pred_dst_cy = src.last_center[1] + src.velocity_y * max(gap_frames, 0)
        pred_error_px = float(np.sqrt((pred_dst_cx - dst.first_center[0]) ** 2 + (pred_dst_cy - dst.first_center[1]) ** 2))
        norm_pred_error = pred_error_px / ref_scale

        endpoint_iou = compute_bbox_iou(src.last_box, dst.first_box)

        # Dimension ratios in (0, 1]
        w_min = min(src.mean_width, dst.mean_width)
        w_max = max(src.mean_width, dst.mean_width)
        width_ratio = w_min / max(w_max, 1e-4)

        h_min = min(src.mean_height, dst.mean_height)
        h_max = max(src.mean_height, dst.mean_height)
        height_ratio = h_min / max(h_max, 1e-4)

        area_src = max(1.0, src.mean_width * src.mean_height)
        area_dst = max(1.0, dst.mean_width * dst.mean_height)
        area_ratio = min(area_src, area_dst) / max(area_src, area_dst)

        ar_src = src.mean_width / max(src.mean_height, 1e-4)
        ar_dst = dst.mean_width / max(dst.mean_height, 1e-4)
        aspect_ratio_diff = abs(ar_src - ar_dst)

        # Spatial reliability decreases smoothly with longer gap frames
        r_spatial = float(np.clip(np.exp(-gap_frames / 75.0), 0.0, 1.0))

        features = {
            "raw_pixel_distance": round(dist_px, 2),
            "normalized_pixel_distance": round(norm_dist, 4),
            "predicted_center_distance": round(pred_error_px, 2),
            "normalized_predicted_distance": round(norm_pred_error, 4),
            "endpoint_iou": round(endpoint_iou, 4),
            "width_ratio": round(width_ratio, 4),
            "height_ratio": round(height_ratio, 4),
            "area_ratio": round(area_ratio, 4),
            "aspect_ratio_diff": round(aspect_ratio_diff, 4),
        }
        return features, r_spatial

    def compute_motion_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
        gap_frames: int,
    ) -> Tuple[Dict[str, float], bool, Optional[str], float]:
        """
        Compute velocity consistency, direction cosine, and trajectory alignment.

        Returns:
            (features_dict, motion_available, missing_reason, r_motion)
        """
        if not src.motion_reliable or not dst.motion_reliable:
            reason = "unreliable_motion_estimate"
            features = {
                "src_speed": round(src.speed, 2),
                "dst_speed": round(dst.speed, 2),
                "speed_ratio": float("nan"),
                "direction_cosine": float("nan"),
                "displacement_direction_cosine": float("nan"),
            }
            return features, False, reason, 0.0

        s_min = min(src.speed, dst.speed)
        s_max = max(src.speed, dst.speed)
        speed_ratio = s_min / max(s_max, 1e-4)

        # Direction cosine between src velocity and dst velocity
        dot_v = src.velocity_x * dst.velocity_x + src.velocity_y * dst.velocity_y
        denom_v = (src.speed * dst.speed) + 1e-6
        dir_cos = float(np.clip(dot_v / denom_v, -1.0, 1.0))

        # Displacement vector from src terminus to dst start
        dx = dst.first_center[0] - src.last_center[0]
        dy = dst.first_center[1] - src.last_center[1]
        disp_dist = float(np.sqrt(dx * dx + dy * dy))

        if disp_dist > 1e-4 and src.speed > 1e-4:
            dot_disp = (src.velocity_x * dx + src.velocity_y * dy)
            disp_dir_cos = float(np.clip(dot_disp / (src.speed * disp_dist), -1.0, 1.0))
        else:
            disp_dir_cos = 1.0

        r_motion = float(np.clip(np.exp(-gap_frames / 50.0), 0.0, 1.0))

        features = {
            "src_speed": round(src.speed, 2),
            "dst_speed": round(dst.speed, 2),
            "speed_ratio": round(speed_ratio, 4),
            "direction_cosine": round(dir_cos, 4),
            "displacement_direction_cosine": round(disp_dir_cos, 4),
        }
        return features, True, None, r_motion

    def compute_temporal_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
        gap_frames: int,
    ) -> Tuple[Dict[str, float], float]:
        """
        Compute temporal duration, normalized gap, and decay factor.

        Returns:
            (features_dict, r_temporal)
        """
        gap_sec = gap_frames / self.fps if self.fps > 0 else 0.0
        t_min = min(src.duration_frames, dst.duration_frames)
        t_max = max(src.duration_frames, dst.duration_frames)
        dur_ratio = t_min / max(t_max, 1)

        decay_factor = float(np.exp(-gap_frames / 50.0))
        r_temporal = float(np.clip(np.exp(-gap_frames / 100.0), 0.0, 1.0))

        features = {
            "gap_frames": float(gap_frames),
            "gap_seconds": round(gap_sec, 4),
            "src_duration_frames": float(src.duration_frames),
            "dst_duration_frames": float(dst.duration_frames),
            "duration_ratio": round(dur_ratio, 4),
            "temporal_decay_factor": round(decay_factor, 4),
        }
        return features, r_temporal

    def compute_quality_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
    ) -> Dict[str, float]:
        """Compute single-tracklet and joint observation quality metrics."""
        joint_q = float(np.sqrt(max(0.0, src.mean_appearance_quality * dst.mean_appearance_quality)))
        return {
            "src_mean_quality": round(src.mean_appearance_quality, 4),
            "dst_mean_quality": round(dst.mean_appearance_quality, 4),
            "joint_appearance_quality": round(joint_q, 4),
            "src_mean_crop_height": round(src.mean_height, 2),
            "dst_mean_crop_height": round(dst.mean_height, 2),
        }

    def extract_cue_features(
        self,
        src: TrackletTrajectorySummary,
        dst: TrackletTrajectorySummary,
        exemplars_a: Optional[List[np.ndarray]] = None,
        exemplars_b: Optional[List[np.ndarray]] = None,
        candidate_eval: Optional[Dict[str, Any]] = None,
    ) -> CandidatePairRecord:
        """
        Extract complete multi-cue feature record for a directed tracklet pair.
        """
        gap_frames = dst.start_frame - src.end_frame
        gap_sec = gap_frames / self.fps if self.fps > 0 else 0.0
        candidate_id = f"{src.tracklet_key}__TO__{dst.tracklet_key}"

        app_feats, app_avail, app_reason, r_app = self.compute_appearance_features(
            src, dst, exemplars_a, exemplars_b
        )
        spatial_feats, r_spatial = self.compute_spatial_features(src, dst, gap_frames)
        motion_feats, motion_avail, motion_reason, r_motion = self.compute_motion_features(
            src, dst, gap_frames
        )
        temporal_feats, r_temporal = self.compute_temporal_features(src, dst, gap_frames)
        quality_feats = self.compute_quality_features(src, dst)

        cue_reliabilities = {
            "r_app": r_app,
            "r_motion": r_motion,
            "r_spatial": r_spatial,
            "r_temporal": r_temporal,
        }

        missing_cue_mask = {
            "appearance_missing": not app_avail,
            "motion_missing": not motion_avail,
            "spatial_missing": False,
            "temporal_missing": False,
        }

        # Inherit eligibility from candidate_eval if provided
        eligible = True
        cannot_link = False
        cannot_link_reason = None
        exclusion_reason = None
        cand_reason = "spatiotemporal_window"

        if candidate_eval is not None:
            eligible = bool(candidate_eval.get("eligible", True))
            cannot_link = bool(candidate_eval.get("cannot_link", False))
            cannot_link_reason = candidate_eval.get("cannot_link_reason")
            exclusion_reason = candidate_eval.get("exclusion_reason")
            cand_reason = candidate_eval.get("candidate_generation_reason", cand_reason)

        return CandidatePairRecord(
            candidate_id=candidate_id,
            sequence_id=src.sequence_id,
            source_tracklet_key=src.tracklet_key,
            target_tracklet_key=dst.tracklet_key,
            source_tracklet_id=src.tracklet_id,
            target_tracklet_id=dst.tracklet_id,
            gap_frames=gap_frames,
            gap_seconds=round(gap_sec, 4),
            candidate_generation_reason=cand_reason,
            appearance_available=app_avail,
            appearance_features=app_feats,
            motion_features=motion_feats,
            spatial_features=spatial_feats,
            temporal_features=temporal_feats,
            observation_quality_features=quality_feats,
            cue_reliabilities=cue_reliabilities,
            missing_cue_mask=missing_cue_mask,
            cannot_link=cannot_link,
            cannot_link_reason=cannot_link_reason,
            eligible=eligible,
            exclusion_reason=exclusion_reason,
        )

    def assemble_feature_vector(
        self,
        pair: CandidatePairRecord,
        impute_nan_for_model: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, bool]]:
        """
        Assemble normalized 1D feature array, reliability array, and missing-cue mask.

        Parameters:
            pair: CandidatePairRecord.
            impute_nan_for_model: If True, replaces NaNs with 0.0 for model scoring.
                                 If False, retains NaNs for unobserved cues.

        Returns:
            (features_1d, reliabilities_1d, missing_mask)
        """
        feats_list = [
            pair.appearance_features.get("cos_sim_anchor", float("nan")),
            pair.appearance_features.get("cos_sim_max", float("nan")),
            pair.appearance_features.get("cos_sim_mean", float("nan")),
            pair.appearance_features.get("cos_sim_min", float("nan")),
            pair.appearance_features.get("cos_sim_std", float("nan")),
            pair.spatial_features.get("normalized_pixel_distance", 0.0),
            pair.spatial_features.get("normalized_predicted_distance", 0.0),
            pair.spatial_features.get("endpoint_iou", 0.0),
            pair.spatial_features.get("height_ratio", 1.0),
            pair.spatial_features.get("width_ratio", 1.0),
            pair.spatial_features.get("area_ratio", 1.0),
            pair.motion_features.get("speed_ratio", float("nan")),
            pair.motion_features.get("direction_cosine", float("nan")),
            pair.motion_features.get("displacement_direction_cosine", float("nan")),
            pair.temporal_features.get("gap_frames", 1.0),
            pair.temporal_features.get("duration_ratio", 1.0),
            pair.observation_quality_features.get("joint_appearance_quality", 0.0),
        ]

        raw_vec = np.array(feats_list, dtype=np.float32)
        if impute_nan_for_model:
            raw_vec = np.nan_to_num(raw_vec, nan=0.0)

        rel_vec = np.array([
            pair.cue_reliabilities.get("r_app", 0.0),
            pair.cue_reliabilities.get("r_motion", 0.0),
            pair.cue_reliabilities.get("r_spatial", 0.0),
            pair.cue_reliabilities.get("r_temporal", 0.0),
        ], dtype=np.float32)

        return raw_vec, rel_vec, dict(pair.missing_cue_mask)


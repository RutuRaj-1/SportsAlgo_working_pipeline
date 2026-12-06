# src/exp_det_track/contracts/config_schema.py
"""
Configuration Specification and Hierarchy for Deep-EIoU Reliable Re-ID.

Defines typed, immutable configuration models strictly separating:
  1. Online Tracker Parameters (Deep-EIoU vs. BoostTracker)
  2. Tracker Internal Appearance Model (sports-trained OSNet or none)
  3. External Long-Term Re-ID Model (Swin-B 6-part BPBReID)
  4. Multi-Exemplar Memory Gallery Settings (K <= 5)
  5. Multi-Cue Association & Quality Weights
  6. Confidence Scorer, Calibration & Threshold Policy
  7. Global Constrained Reconciliation Settings
  8. Output & Manifest Provenance Paths

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 4, 6, 8, 11
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class DeepEIoUTrackerConfig:
    """Configuration for the online Deep-EIoU tracker."""
    tracker_name: str = "deep_eiou"
    tracker_version: str = "1.0.0"
    
    # EIoU Expansion parameters
    expansion_factor: float = 1.30          # iterative scale-up ratio for sports players
    scale_steps: int = 3                    # number of iterative expansion steps
    iou_threshold: float = 0.30             # minimum IoU match gate (maximum cost = 1 - 0.30 = 0.70)
    track_thresh: float = 0.60              # high-confidence detection threshold
    low_thresh: float = 0.10                # low-confidence detection recovery threshold
    scale_list: tuple = (1.0, 1.1, 1.2, 1.3)# explicit scale sequence (overrides steps if given)
    
    # Tracklet lifecycle
    max_age: int = 20                       # maximum coast frames before killing lost track
    min_hits: int = 3                       # hits required to promote tentative to confirmed
    tentative_max_misses: int = 0           # consecutive missed frames tolerated while Tentative (0=original strict drop)
    
    # Tracker-INTERNAL Appearance Model (Strictly separated from external Re-ID)
    internal_app_enabled: bool = False      # default-off; sports tracking can run purely on EIoU
    internal_app_backend: str = "osnet_x1_0"# internal feature extractor (e.g. OSNet-IBN)
    internal_app_checkpoint: str = ""       # path to internal model weights
    internal_app_lambda: float = 0.0        # weight of internal appearance in cost matrix
    
    # Camera Motion Compensation
    gmc_enabled: bool = False               # camera compensation warp toggle
    gmc_downscale: float = 2.0


@dataclass(frozen=True)
class ExternalReIDAppearanceConfig:
    """Configuration for the external long-term Re-ID appearance backend."""
    backend_name: str = "bpbreid_swin6_from_test2"
    checkpoint_path: str = "models/reid/swin6_from_test2_220294995.pth.tar"
    checkpoint_sha256: str = "cd35ec475d54ea6857100b21a719c8f0003058864fe23314cf3e4eaeb883b482"
    
    # Discovered & verified architecture parameters
    num_parts: int = 6                      # 6 body parts
    embed_dim_per_part: int = 512           # 512 dims per part
    total_dimension: int = 3072             # 6 * 512
    input_height: int = 384
    input_width: int = 128
    
    # Quality gating parameters
    min_crop_height: float = 96.0           # minimum detector box height for descriptor validity
    crop_gate_blur_min: float = 50.0        # minimum Laplacian variance
    crop_gate_trunc_max: float = 0.20       # maximum allowed frame truncation fraction
    multi_person_containment_max: float = 0.50
    
    # Part visibility masking
    part_vis_threshold: float = 0.20        # threshold below which part is masked out
    unmasked_fallback_enabled: bool = True  # unmasked mean cosine fallback on masked NaN


@dataclass(frozen=True)
class IdentityMemoryConfig:
    """Configuration for the multi-exemplar identity memory gallery."""
    max_exemplars: int = 5                  # K <= 5 qualified exemplars
    min_exemplar_quality: float = 0.40      # minimum q score to be eligible for gallery
    preferred_exemplar_quality: float = 0.65 # preferred q score for high-quality anchor
    freeze_on_ambiguity: bool = True        # freeze gallery when match confidence is marginal
    freeze_on_collision: bool = True        # freeze gallery during heavy multi-person overlap
    temporal_diversity_frames: int = 15     # minimum frame distance between stored exemplars
    redundancy_cosine_threshold: float = 0.96 # cosine threshold above which a candidate is redundant
    outlier_anchor_cosine_floor: float = 0.35 # cosine threshold below which a candidate is quarantined
    visibility_mode: str = "unmasked_fallback" # "unmasked_fallback" or "masked_visibility"
    selection_algorithm: str = "quality_diversity_medoid_v1"


@dataclass(frozen=True)
class AssociationPolicyConfig:
    """
    Calibrated match probability thresholds and operating policy bands.
    All thresholds are explicitly configurable policy values, not universal constants.
    """
    # Decision bands (initial policy values proposed in PRD § 8.6)
    auto_link_threshold: float = 0.98       # high-confidence auto-merge floor
    review_threshold: float = 0.80          # lower bound of ambiguous review band
    ambiguity_margin: float = 0.05          # delta required between top-1 and top-2 probabilities
    
    # Candidate generation bounds
    max_gap_frames: int = 150               # maximum temporal horizon (frames)
    max_speed_px_per_frame: float = 30.0    # maximum plausible pixel velocity
    cannot_link_enabled: bool = True        # hard co-presence exclusion toggle
    cannot_link_min_overlap: int = 1        # shared frames required to declare cannot-link


@dataclass(frozen=True)
class GlobalReconciliationConfig:
    """Configuration for offline constrained global reconciliation."""
    solver_type: str = "bipartite_hungarian" # "bipartite_hungarian" or "constrained_multicut"
    enforce_acyclic_components: bool = True # guarantee strict 1:1 path consistency
    dummy_node_cost: float = 0.50           # cost of leaving a tracklet unmatched
    max_chain_length: int = 20              # safety limit on merged tracklet component size


@dataclass(frozen=True)
class ReIDExperimentConfig:
    """Master configuration container for Experiment 05."""
    experiment_id: str = "exp05_deep_eiou_reid"
    sequence_id: str = "test_video"
    frozen_detections_path: str = "output/test_run/stage_2_nms_detections.parquet"
    frozen_embeddings_path: str = "data/experiments/c3_swin6_test1/pipeline/stage_2b_embeddings.parquet"
    
    # Sub-configs
    tracker: DeepEIoUTrackerConfig = field(default_factory=DeepEIoUTrackerConfig)
    appearance: ExternalReIDAppearanceConfig = field(default_factory=ExternalReIDAppearanceConfig)
    memory: IdentityMemoryConfig = field(default_factory=IdentityMemoryConfig)
    policy: AssociationPolicyConfig = field(default_factory=AssociationPolicyConfig)
    reconciliation: GlobalReconciliationConfig = field(default_factory=GlobalReconciliationConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        """Deterministic SHA-256 hash of resolved configuration JSON."""
        raw = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


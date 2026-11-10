# src/exp_det_track/postprocess/identity_memory.py
"""
Quality-Aware Multi-Exemplar Identity Memory and Anti-Poisoning Architecture.
Part of Prompt 5 — SportsAlgo Reliable Re-ID (exp/05-deep-eiou-reliable-reid)

Key Responsibilities:
  1. Maintain tracklet-scoped galleries of up to K=5 qualified, diverse appearance exemplars.
  2. Implement representative anchor selection (quality-weighted medoid).
  3. Balance visual quality, temporal diversity, feature diversity, and redundancy avoidance.
  4. Detect, flag, and quarantine suspicious/outlier observations relative to the tracklet anchor.
  5. Enforce safe admission and freeze semantics to prevent gallery poisoning.
  6. Support appearance-starved tracklets cleanly without inventing synthetic/zero descriptors.
  7. Preserve full Swin6 BPBReID provenance and unmasked visibility fallback metadata.
  8. Strictly isolate local tracklet galleries (no cross-tracklet merging in this phase).

Reference: SportsAlgo_ReID_PRD_Final.docx §§ 7, 8.3
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
import hashlib
import json
import logging
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.exp_det_track.contracts.schemas import (
    IdentityExemplarRecord,
    EmbeddingRecord,
    TrackletObservationRecord,
    make_tracklet_key,
    make_detection_key,
)
from src.exp_det_track.contracts.config_schema import IdentityMemoryConfig
from src.exp_det_track.postprocess.reid_appearance import part_cosines

_log = logging.getLogger("identity_memory")

SWIN6_CHECKPOINT_SHA256 = "ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0"
SWIN6_BACKEND = "bpbreid_swin6"
NUM_PARTS = 6
EMBED_DIM_PER_PART = 512
TOTAL_FEATURE_DIM = NUM_PARTS * EMBED_DIM_PER_PART


class GalleryStatus(str, Enum):
    """Lifecycle and operational readiness status of a tracklet appearance gallery."""
    READY = "READY"                         # >= 1 high-quality or >= 3 usable exemplars
    LIMITED = "LIMITED"                     # 1 <= N_valid < 3 valid exemplars
    APPEARANCE_STARVED = "APPEARANCE_STARVED" # 0 valid descriptors (far-side, h < 96px)
    INVALID = "INVALID"                     # defective observations or empty tracklet
    FROZEN = "FROZEN"                       # locked due to ambiguity, collision, or conflict
    REVIEW_REQUIRED = "REVIEW_REQUIRED"     # severe outlier / internal appearance jump


@dataclass
class TrackletAppearanceGallery:
    """
    Tracklet-scoped appearance memory gallery.
    Stores up to K=5 distinct, quality-filtered, and diverse appearance exemplars.
    """
    gallery_id: str
    sequence_id: str
    tracker_run_id: str
    tracker_name: str
    tracker_version: str
    tracklet_id: int
    exemplars: List[IdentityExemplarRecord] = field(default_factory=list)
    status: GalleryStatus = GalleryStatus.APPEARANCE_STARVED
    is_frozen: bool = False
    freeze_reason: Optional[str] = None
    total_observations: int = 0
    valid_descriptor_count: int = 0
    eligible_exemplar_count: int = 0
    selected_exemplar_count: int = 0
    coverage_ratio: float = 0.0
    mean_quality: float = 0.0
    anchor_exemplar_id: Optional[int] = None
    selection_diagnostics: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    @property
    def tracklet_key(self) -> str:
        return make_tracklet_key(self.sequence_id, self.tracklet_id)

    @property
    def has_exemplars(self) -> bool:
        return len(self.exemplars) > 0

    @property
    def anchor_exemplar(self) -> Optional[IdentityExemplarRecord]:
        for ex in self.exemplars:
            if ex.exemplar_id == self.anchor_exemplar_id or ex.selection_reason == "representative_anchor":
                return ex
        return self.exemplars[0] if self.exemplars else None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["status"] = self.status.value if isinstance(self.status, GalleryStatus) else str(self.status)
        return d


@dataclass
class ExemplarCandidate:
    """Internal candidate representation for gallery eligibility and diversity evaluation."""
    source_detection_key: str
    frame_id: int
    det_idx: int
    x1: float
    y1: float
    x2: float
    y2: float
    crop_h: float
    crop_w: float
    conf: float
    blur_var: float
    truncation_frac: float
    is_multi_person: bool
    embed_valid: bool
    embedding_parts: Optional[np.ndarray]   # (6, 512) float32 unit-normalized per part
    raw_embedding: Optional[List[float]]    # 3072 floats
    part_visibility: List[float]            # 6 floats
    q_app: float
    is_eligible: bool = True
    eligibility_reason: str = "ELIGIBLE"


class ExemplarSelector:
    """
    Deterministic exemplar selection algorithm balancing:
      1. Appearance quality (q_app).
      2. Temporal diversity (avoiding adjacent-frame duplicate crops).
      3. Feature diversity (maximizing coverage of valid body poses).
      4. Redundancy avoidance (rejecting near-identical features).
      5. Outlier quarantine (flagging observations severely divergent from the anchor).
    """

    def __init__(self, config: Optional[IdentityMemoryConfig] = None) -> None:
        self.config = config or IdentityMemoryConfig()

    def filter_eligible_candidates(
        self,
        candidates: Sequence[ExemplarCandidate],
    ) -> Tuple[List[ExemplarCandidate], List[Dict[str, Any]]]:
        """
        Apply hard validity gating and minimum quality filtering.
        """
        eligible: List[ExemplarCandidate] = []
        diagnostics: List[Dict[str, Any]] = []

        for c in candidates:
            diag_base = {
                "source_detection_key": c.source_detection_key,
                "frame_id": c.frame_id,
                "det_idx": c.det_idx,
                "q_app": c.q_app,
                "conf": c.conf,
                "crop_h": c.crop_h,
            }

            # Hard Check 1: embed_valid flag
            if not c.embed_valid or c.embedding_parts is None or c.raw_embedding is None:
                c.is_eligible = False
                c.eligibility_reason = "REJECTED_INVALID_EMBEDDING"
                diag_base.update({"disposition": "REJECTED", "reason": c.eligibility_reason})
                diagnostics.append(diag_base)
                continue

            # Hard Check 2: Numerical finiteness
            if not np.all(np.isfinite(c.embedding_parts)):
                c.is_eligible = False
                c.eligibility_reason = "REJECTED_NON_FINITE_TENSOR"
                diag_base.update({"disposition": "REJECTED", "reason": c.eligibility_reason})
                diagnostics.append(diag_base)
                continue

            # Hard Check 3: Non-zero norm
            norms = np.linalg.norm(c.embedding_parts, axis=1)
            if np.any(norms < 1e-6):
                c.is_eligible = False
                c.eligibility_reason = "REJECTED_ZERO_NORM"
                diag_base.update({"disposition": "REJECTED", "reason": c.eligibility_reason})
                diagnostics.append(diag_base)
                continue

            # Hard Check 4: Scale floor (96px)
            if c.crop_h < 96.0:
                c.is_eligible = False
                c.eligibility_reason = "REJECTED_BELOW_HEIGHT_FLOOR"
                diag_base.update({"disposition": "REJECTED", "reason": c.eligibility_reason})
                diagnostics.append(diag_base)
                continue

            # Check 5: Quality floor
            if c.q_app < self.config.min_exemplar_quality:
                c.is_eligible = False
                c.eligibility_reason = "REJECTED_QUALITY_FLOOR"
                diag_base.update({"disposition": "REJECTED", "reason": c.eligibility_reason})
                diagnostics.append(diag_base)
                continue

            c.is_eligible = True
            c.eligibility_reason = "ELIGIBLE"
            eligible.append(c)

        return eligible, diagnostics

    def select_exemplars(
        self,
        eligible_candidates: List[ExemplarCandidate],
        tracklet_key: str,
        duration_frames: int,
    ) -> Tuple[List[IdentityExemplarRecord], List[Dict[str, Any]]]:
        """
        Execute quality-weighted medoid anchor selection followed by diversity-driven gallery filling.
        Enforces maximum capacity K <= 5.
        """
        selected_records: List[IdentityExemplarRecord] = []
        diagnostics: List[Dict[str, Any]] = []

        if not eligible_candidates:
            return selected_records, diagnostics

        k_max = min(self.config.max_exemplars, 5)

        # -------------------------------------------------------------------
        # Step 1: Representative Anchor Selection (Quality-Weighted Medoid)
        # -------------------------------------------------------------------
        n_cand = len(eligible_candidates)
        if n_cand == 1:
            anchor_idx = 0
            anchor_cand = eligible_candidates[0]
            anchor_sim_to_peers = 1.0
        else:
            # Compute pairwise cosine similarity matrix across all eligible candidates
            cand_embs = [c.embedding_parts for c in eligible_candidates]
            peer_scores = np.zeros(n_cand, dtype=np.float32)

            for i in range(n_cand):
                sims = []
                weights = []
                for j in range(n_cand):
                    if i == j:
                        continue
                    p_cos = part_cosines(cand_embs[i], cand_embs[j])
                    sims.append(float(p_cos.mean()))
                    weights.append(eligible_candidates[j].q_app)

                weights_arr = np.array(weights, dtype=np.float32)
                sims_arr = np.array(sims, dtype=np.float32)
                w_sum = weights_arr.sum()
                if w_sum > 1e-6:
                    peer_scores[i] = float(np.sum(sims_arr * weights_arr) / w_sum)
                else:
                    peer_scores[i] = float(sims_arr.mean())

            # Combined anchor criterion: quality * peer_agreement
            anchor_rank_score = [
                (0.60 * peer_scores[i] + 0.40 * eligible_candidates[i].q_app,
                 eligible_candidates[i].q_app,
                 eligible_candidates[i].conf,
                 -eligible_candidates[i].frame_id)
                for i in range(n_cand)
            ]
            anchor_idx = int(np.argmax([s[0] for s in anchor_rank_score]))
            anchor_cand = eligible_candidates[anchor_idx]
            anchor_sim_to_peers = float(peer_scores[anchor_idx])

        # Record anchor
        anchor_record = self._build_exemplar_record(
            cand=anchor_cand,
            tracklet_key=tracklet_key,
            exemplar_id=0,
            selection_reason="representative_anchor",
            extra_meta={"anchor_peer_similarity": anchor_sim_to_peers},
        )
        selected_records.append(anchor_record)

        diagnostics.append({
            "source_detection_key": anchor_cand.source_detection_key,
            "frame_id": anchor_cand.frame_id,
            "det_idx": anchor_cand.det_idx,
            "q_app": anchor_cand.q_app,
            "conf": anchor_cand.conf,
            "crop_h": anchor_cand.crop_h,
            "disposition": "SELECTED",
            "reason": "representative_anchor",
            "similarity_to_anchor": 1.0,
            "min_temporal_dist": 0,
            "exemplar_id": 0,
        })

        if k_max == 1:
            return selected_records, diagnostics

        # -------------------------------------------------------------------
        # Step 2: Iterative Diversity Selection (Exemplars 1 to K-1)
        # -------------------------------------------------------------------
        selected_candidates: List[ExemplarCandidate] = [anchor_cand]
        selected_frames: List[int] = [anchor_cand.frame_id]
        selected_keys: Set[str] = {anchor_cand.source_detection_key}

        # Adaptive temporal gap: for shorter tracklets, scale gap down to allow K=5 diversity
        eff_temporal_gap = max(
            1,
            min(self.config.temporal_diversity_frames, max(1, duration_frames // (k_max * 2)))
        )

        remaining_indices = [i for i in range(n_cand) if i != anchor_idx]
        candidate_dispositions: Dict[str, Dict[str, Any]] = {}

        while len(selected_records) < k_max and remaining_indices:
            best_cand_idx = None
            best_composite_score = -1e9
            best_cand_sim_to_anchor = 0.0
            best_cand_min_dt = 0
            best_reason = ""

            # Evaluate each remaining candidate
            for idx in list(remaining_indices):
                c = eligible_candidates[idx]

                # 1. Similarity to representative anchor
                p_cos_anchor = part_cosines(c.embedding_parts, anchor_cand.embedding_parts)
                sim_to_anchor = float(p_cos_anchor.mean())

                # Outlier check: severe divergence from anchor triggers quarantine
                if sim_to_anchor < self.config.outlier_anchor_cosine_floor:
                    candidate_dispositions[c.source_detection_key] = {
                        "source_detection_key": c.source_detection_key,
                        "frame_id": c.frame_id,
                        "det_idx": c.det_idx,
                        "q_app": c.q_app,
                        "conf": c.conf,
                        "crop_h": c.crop_h,
                        "disposition": "QUARANTINED",
                        "reason": "QUARANTINED_OUTLIER_FROM_ANCHOR",
                        "similarity_to_anchor": sim_to_anchor,
                        "min_temporal_dist": min(abs(c.frame_id - sf) for sf in selected_frames),
                        "exemplar_id": -1,
                    }
                    remaining_indices.remove(idx)
                    continue

                # 2. Redundancy check against all already selected exemplars
                max_sim_to_selected = max(
                    float(part_cosines(c.embedding_parts, sc.embedding_parts).mean())
                    for sc in selected_candidates
                )

                if max_sim_to_selected > self.config.redundancy_cosine_threshold:
                    candidate_dispositions[c.source_detection_key] = {
                        "source_detection_key": c.source_detection_key,
                        "frame_id": c.frame_id,
                        "det_idx": c.det_idx,
                        "q_app": c.q_app,
                        "conf": c.conf,
                        "crop_h": c.crop_h,
                        "disposition": "REJECTED",
                        "reason": "REJECTED_REDUNDANT_FEATURE",
                        "similarity_to_anchor": sim_to_anchor,
                        "min_temporal_dist": min(abs(c.frame_id - sf) for sf in selected_frames),
                        "exemplar_id": -1,
                    }
                    remaining_indices.remove(idx)
                    continue

                # 3. Temporal distance check
                min_dt = min(abs(c.frame_id - sf) for sf in selected_frames)

                if min_dt < eff_temporal_gap:
                    # Note temporal proximity rejection, but keep in candidate_dispositions unless later selected
                    if c.source_detection_key not in candidate_dispositions:
                        candidate_dispositions[c.source_detection_key] = {
                            "source_detection_key": c.source_detection_key,
                            "frame_id": c.frame_id,
                            "det_idx": c.det_idx,
                            "q_app": c.q_app,
                            "conf": c.conf,
                            "crop_h": c.crop_h,
                            "disposition": "REJECTED",
                            "reason": "REJECTED_TEMPORAL_PROXIMITY",
                            "similarity_to_anchor": sim_to_anchor,
                            "min_temporal_dist": min_dt,
                            "exemplar_id": -1,
                        }
                    continue

                # 4. Composite diversity score
                # Rewards: quality (40%), feature novelty (35%), temporal separation (25%)
                norm_dt = min(1.0, float(min_dt) / max(1.0, float(duration_frames)))
                novelty = max(0.0, 1.0 - max_sim_to_selected)
                score = (
                    0.40 * c.q_app +
                    0.35 * novelty +
                    0.25 * norm_dt
                )

                if score > best_composite_score:
                    best_composite_score = score
                    best_cand_idx = idx
                    best_cand_sim_to_anchor = sim_to_anchor
                    best_cand_min_dt = min_dt
                    best_reason = "temporal_diversity" if norm_dt >= 0.5 else "appearance_diversity"

            if best_cand_idx is None:
                # No remaining candidate satisfied redundancy, temporal gap, and outlier bounds
                break

            chosen_cand = eligible_candidates[best_cand_idx]
            new_ex_id = len(selected_records)

            ex_rec = self._build_exemplar_record(
                cand=chosen_cand,
                tracklet_key=tracklet_key,
                exemplar_id=new_ex_id,
                selection_reason=best_reason,
                extra_meta={
                    "selection_score": float(best_composite_score),
                    "sim_to_anchor": float(best_cand_sim_to_anchor),
                    "min_temporal_dist": int(best_cand_min_dt),
                },
            )
            selected_records.append(ex_rec)
            selected_candidates.append(chosen_cand)
            selected_frames.append(chosen_cand.frame_id)
            selected_keys.add(chosen_cand.source_detection_key)

            candidate_dispositions[chosen_cand.source_detection_key] = {
                "source_detection_key": chosen_cand.source_detection_key,
                "frame_id": chosen_cand.frame_id,
                "det_idx": chosen_cand.det_idx,
                "q_app": chosen_cand.q_app,
                "conf": chosen_cand.conf,
                "crop_h": chosen_cand.crop_h,
                "disposition": "SELECTED",
                "reason": best_reason,
                "similarity_to_anchor": float(best_cand_sim_to_anchor),
                "min_temporal_dist": int(best_cand_min_dt),
                "exemplar_id": new_ex_id,
            }

            remaining_indices.remove(best_cand_idx)

        # Mark any remaining unselected candidates as GALLERY_FULL or NOT_SELECTED
        for idx in remaining_indices:
            c = eligible_candidates[idx]
            if c.source_detection_key not in candidate_dispositions:
                candidate_dispositions[c.source_detection_key] = {
                    "source_detection_key": c.source_detection_key,
                    "frame_id": c.frame_id,
                    "det_idx": c.det_idx,
                    "q_app": c.q_app,
                    "conf": c.conf,
                    "crop_h": c.crop_h,
                    "disposition": "REJECTED",
                    "reason": "REJECTED_GALLERY_FULL_OR_SUBOPTIMAL",
                    "similarity_to_anchor": float(part_cosines(c.embedding_parts, anchor_cand.embedding_parts).mean()),
                    "min_temporal_dist": min(abs(c.frame_id - sf) for sf in selected_frames),
                    "exemplar_id": -1,
                }

        # Add all candidate dispositions to diagnostics
        for d in candidate_dispositions.values():
            diagnostics.append(d)

        return selected_records, diagnostics

    def _build_exemplar_record(
        self,
        cand: ExemplarCandidate,
        tracklet_key: str,
        exemplar_id: int,
        selection_reason: str,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> IdentityExemplarRecord:
        """Construct standard IdentityExemplarRecord preserving full Swin6 provenance."""
        provenance = {
            "checkpoint_sha256": SWIN6_CHECKPOINT_SHA256,
            "embedding_backend": SWIN6_BACKEND,
            "visibility_mode": self.config.visibility_mode,
            "visibility_available": False,  # Explicitly preserve zero-filled limitation
            "visibility_source": "zero_filled_artifact",
            "selection_algorithm": self.config.selection_algorithm,
        }
        if extra_meta:
            provenance.update(extra_meta)

        return IdentityExemplarRecord(
            identity_or_tracklet_key=tracklet_key,
            exemplar_id=exemplar_id,
            source_detection_key=cand.source_detection_key,
            frame_id=cand.frame_id,
            part_count=NUM_PARTS,
            embedding_dimension=EMBED_DIM_PER_PART,
            embedding=cand.raw_embedding if cand.raw_embedding is not None else [],
            part_visibility=cand.part_visibility,
            crop_dimensions=(int(round(cand.crop_h)), int(round(cand.crop_w))),
            appearance_quality=float(cand.q_app),
            detector_confidence=float(cand.conf),
            blur_var=float(cand.blur_var),
            truncation_frac=float(cand.truncation_frac),
            is_multi_person=bool(cand.is_multi_person),
            selection_reason=selection_reason,
            gallery_update_provenance=provenance,
        )


class IdentityMemoryBank:
    """
    Manages multi-exemplar appearance galleries for confirmed player tracklets.
    Enforces anti-poisoning, freeze semantics, and capacity bounds (K <= 5).
    """

    def __init__(self, config: Optional[IdentityMemoryConfig] = None) -> None:
        self.config = config or IdentityMemoryConfig()
        self.selector = ExemplarSelector(self.config)
        self._galleries: Dict[str, TrackletAppearanceGallery] = {}
        self._frozen_tracklets: Dict[str, bool] = {}
        self._freeze_reasons: Dict[str, str] = {}
        self._diagnostics: List[Dict[str, Any]] = []

    def get_gallery(self, identity_or_tracklet_key: str) -> Optional[TrackletAppearanceGallery]:
        """Retrieve gallery by tracklet key."""
        return self._galleries.get(identity_or_tracklet_key)

    def get_exemplars(self, identity_or_tracklet_key: str) -> List[IdentityExemplarRecord]:
        """Retrieve list of selected exemplars (length <= 5)."""
        gal = self.get_gallery(identity_or_tracklet_key)
        return gal.exemplars if gal else []

    def is_frozen(self, identity_or_tracklet_key: str) -> bool:
        """Check if gallery updates are currently locked."""
        return self._frozen_tracklets.get(identity_or_tracklet_key, False)

    def freeze_identity(self, identity_or_tracklet_key: str, reason: str = "ambiguity_or_collision") -> None:
        """Freeze identity gallery to prevent poisoning during collisions or ambiguous association."""
        self._frozen_tracklets[identity_or_tracklet_key] = True
        self._freeze_reasons[identity_or_tracklet_key] = reason
        if identity_or_tracklet_key in self._galleries:
            gal = self._galleries[identity_or_tracklet_key]
            gal.is_frozen = True
            gal.freeze_reason = reason
            gal.status = GalleryStatus.FROZEN

    def unfreeze_identity(self, identity_or_tracklet_key: str) -> None:
        """Unlock gallery updates."""
        self._frozen_tracklets[identity_or_tracklet_key] = False
        self._freeze_reasons.pop(identity_or_tracklet_key, None)
        if identity_or_tracklet_key in self._galleries:
            gal = self._galleries[identity_or_tracklet_key]
            gal.is_frozen = False
            gal.freeze_reason = None
            # Restore status based on exemplar count
            if len(gal.exemplars) >= 3:
                gal.status = GalleryStatus.READY
            elif len(gal.exemplars) >= 1:
                gal.status = GalleryStatus.LIMITED
            else:
                gal.status = GalleryStatus.APPEARANCE_STARVED

    def build_gallery_for_tracklet(
        self,
        sequence_id: str,
        tracker_name: str,
        tracker_version: str,
        tracker_run_id: str,
        tracklet_id: int,
        observations: Sequence[Dict[str, Any]],
        quality_map: Dict[Tuple[int, int], Dict[str, Any]],
        embeddings_map: Dict[Tuple[int, int], Dict[str, Any]],
    ) -> TrackletAppearanceGallery:
        """
        Construct a quality-controlled multi-exemplar gallery for one confirmed tracklet.
        """
        tracklet_key = make_tracklet_key(sequence_id, tracklet_id)
        gallery_id = f"{sequence_id}:{tracker_name}:{tracker_run_id}:track_{tracklet_id}"

        total_obs = len(observations)
        if total_obs == 0:
            gal = TrackletAppearanceGallery(
                gallery_id=gallery_id,
                sequence_id=sequence_id,
                tracker_run_id=tracker_run_id,
                tracker_name=tracker_name,
                tracker_version=tracker_version,
                tracklet_id=tracklet_id,
                status=GalleryStatus.INVALID,
            )
            self._galleries[tracklet_key] = gal
            return gal

        frames = [int(o["frame_id"]) for o in observations]
        duration_frames = max(frames) - min(frames) + 1

        # Build candidate representations
        raw_candidates: List[ExemplarCandidate] = []
        valid_desc_count = 0
        q_sum = 0.0

        for obs in observations:
            fid = int(obs["frame_id"])
            didx = int(obs["det_idx"])
            key_pair = (fid, didx)

            det_key = make_detection_key(sequence_id, fid, didx)
            q_info = quality_map.get(key_pair, {})
            e_info = embeddings_map.get(key_pair, {})

            embed_valid = bool(e_info.get("embed_valid", False))
            raw_emb = e_info.get("embedding")
            part_vis = e_info.get("part_visibility", [0.0] * NUM_PARTS)
            q_app = float(q_info.get("q_app", 0.0))

            # Unpack and unit-normalize parts [6, 512]
            emb_parts = None
            if embed_valid and raw_emb is not None and len(raw_emb) == TOTAL_FEATURE_DIM:
                arr = np.array(raw_emb, dtype=np.float32).reshape(NUM_PARTS, EMBED_DIM_PER_PART)
                norms = np.linalg.norm(arr, axis=1, keepdims=True)
                norms[norms < 1e-6] = 1.0
                emb_parts = arr / norms
                valid_desc_count += 1
                q_sum += q_app

            cand = ExemplarCandidate(
                source_detection_key=det_key,
                frame_id=fid,
                det_idx=didx,
                x1=float(obs.get("x1", 0.0)),
                y1=float(obs.get("y1", 0.0)),
                x2=float(obs.get("x2", 0.0)),
                y2=float(obs.get("y2", 0.0)),
                crop_h=float(obs.get("y2", 0.0) - obs.get("y1", 0.0)),
                crop_w=float(obs.get("x2", 0.0) - obs.get("x1", 0.0)),
                conf=float(obs.get("detector_confidence", obs.get("conf", 1.0))),
                blur_var=float(q_info.get("blur_var", 0.0)),
                truncation_frac=float(q_info.get("truncation_frac", 0.0)),
                is_multi_person=bool(q_info.get("multi_person", False)),
                embed_valid=embed_valid,
                embedding_parts=emb_parts,
                raw_embedding=raw_emb,
                part_visibility=part_vis,
                q_app=q_app,
            )
            raw_candidates.append(cand)

        coverage_ratio = float(valid_desc_count / total_obs) if total_obs > 0 else 0.0
        mean_quality = float(q_sum / valid_desc_count) if valid_desc_count > 0 else 0.0

        # Filter eligible candidates
        eligible_candidates, filter_diags = self.selector.filter_eligible_candidates(raw_candidates)
        self._diagnostics.extend(filter_diags)

        # Select exemplars (K <= 5)
        selected_exemplars, selection_diags = self.selector.select_exemplars(
            eligible_candidates=eligible_candidates,
            tracklet_key=tracklet_key,
            duration_frames=duration_frames,
        )
        self._diagnostics.extend(selection_diags)

        # Determine status
        is_frozen = self.is_frozen(tracklet_key)
        freeze_reason = self._freeze_reasons.get(tracklet_key)

        if is_frozen:
            status = GalleryStatus.FROZEN
        elif len(selected_exemplars) >= 3 or (len(selected_exemplars) >= 1 and mean_quality >= 0.65):
            status = GalleryStatus.READY
        elif len(selected_exemplars) >= 1:
            status = GalleryStatus.LIMITED
        else:
            status = GalleryStatus.APPEARANCE_STARVED

        anchor_id = selected_exemplars[0].exemplar_id if selected_exemplars else None

        gallery = TrackletAppearanceGallery(
            gallery_id=gallery_id,
            sequence_id=sequence_id,
            tracker_run_id=tracker_run_id,
            tracker_name=tracker_name,
            tracker_version=tracker_version,
            tracklet_id=tracklet_id,
            exemplars=selected_exemplars,
            status=status,
            is_frozen=is_frozen,
            freeze_reason=freeze_reason,
            total_observations=total_obs,
            valid_descriptor_count=valid_desc_count,
            eligible_exemplar_count=len(eligible_candidates),
            selected_exemplar_count=len(selected_exemplars),
            coverage_ratio=round(coverage_ratio, 4),
            mean_quality=round(mean_quality, 4),
            anchor_exemplar_id=anchor_id,
            selection_diagnostics={
                "duration_frames": duration_frames,
                "anchor_selection_method": "quality_weighted_medoid",
                "max_capacity": self.config.max_exemplars,
                "temporal_gap_frames": self.config.temporal_diversity_frames,
            },
        )

        self._galleries[tracklet_key] = gallery
        return gallery

    def add_exemplar_if_eligible(
        self,
        identity_or_tracklet_key: str,
        embedding_rec: EmbeddingRecord,
        quality_score: float,
        blur_var: float,
        truncation_frac: float,
        is_multi_person: bool,
    ) -> bool:
        """
        Runtime admission interface for online exemplar updates.
        Enforces anti-poisoning: fails closed on freeze, collision, capacity overflow, or low quality.
        """
        # Anti-poisoning check 1: Frozen identity
        if self.is_frozen(identity_or_tracklet_key):
            _log.info("Admission rejected: identity %s is frozen.", identity_or_tracklet_key)
            return False

        gallery = self.get_gallery(identity_or_tracklet_key)
        if gallery is None:
            _log.warning("Admission rejected: gallery %s not registered.", identity_or_tracklet_key)
            return False

        # Anti-poisoning check 2: Capacity bound
        if len(gallery.exemplars) >= min(self.config.max_exemplars, 5):
            _log.info("Admission rejected: gallery %s at maximum capacity (%d).", identity_or_tracklet_key, len(gallery.exemplars))
            return False

        # Anti-poisoning check 3: Embedding validity
        if not embedding_rec.embed_valid or not embedding_rec.is_usable_descriptor():
            _log.info("Admission rejected: embedding invalid or zero-norm.")
            return False

        # Anti-poisoning check 4: Quality floor
        if quality_score < self.config.min_exemplar_quality:
            _log.info("Admission rejected: quality score %.3f below floor %.3f.", quality_score, self.config.min_exemplar_quality)
            return False

        # Anti-poisoning check 5: Multi-person overlap freeze
        if is_multi_person and self.config.freeze_on_collision:
            self.freeze_identity(identity_or_tracklet_key, reason="multi_person_collision_detected")
            _log.info("Gallery %s frozen due to multi-person collision.", identity_or_tracklet_key)
            return False

        # Anti-poisoning check 6: Duplicate detection key rejection
        det_key = embedding_rec.composite_key
        existing_keys = {ex.source_detection_key for ex in gallery.exemplars}
        if det_key in existing_keys:
            _log.info("Admission rejected: duplicate detection key %s in gallery.", det_key)
            return False

        # Construct new exemplar
        new_ex_id = len(gallery.exemplars)
        ex = IdentityExemplarRecord(
            identity_or_tracklet_key=identity_or_tracklet_key,
            exemplar_id=new_ex_id,
            source_detection_key=det_key,
            frame_id=embedding_rec.frame_id,
            part_count=embedding_rec.part_count,
            embedding_dimension=embedding_rec.embedding_dimension,
            embedding=embedding_rec.embedding if embedding_rec.embedding is not None else [],
            part_visibility=embedding_rec.part_visibility if embedding_rec.part_visibility is not None else [],
            crop_dimensions=(int(embedding_rec.crop_height), int(embedding_rec.crop_width)),
            appearance_quality=float(quality_score),
            detector_confidence=1.0,
            blur_var=float(blur_var),
            truncation_frac=float(truncation_frac),
            is_multi_person=bool(is_multi_person),
            selection_reason="runtime_online_admission",
            gallery_update_provenance={
                "checkpoint_sha256": embedding_rec.checkpoint_hash,
                "embedding_backend": embedding_rec.embedding_backend,
                "visibility_mode": self.config.visibility_mode,
            },
        )
        gallery.exemplars.append(ex)
        gallery.selected_exemplar_count = len(gallery.exemplars)
        return True

    def compute_gallery_similarity(
        self,
        gallery_a: Sequence[IdentityExemplarRecord],
        gallery_b: Sequence[IdentityExemplarRecord],
        method: str = "robust_trimmed_mean",
    ) -> Tuple[float, Dict[str, float]]:
        """
        Compute multi-exemplar cosine similarity between two galleries.
        Returns:
            (aggregate_similarity, sub_metric_dict)
            If either gallery is empty, returns (NaN, {'status': 'abstain_appearance_starved'}).
        """
        if not gallery_a or not gallery_b:
            return float("nan"), {"status": -1.0, "reason_starved": 1.0}

        # Unpack normalized part matrices: [K, 6, 512]
        embs_a = [
            np.array(ex.embedding, dtype=np.float32).reshape(NUM_PARTS, EMBED_DIM_PER_PART)
            for ex in gallery_a
        ]
        embs_b = [
            np.array(ex.embedding, dtype=np.float32).reshape(NUM_PARTS, EMBED_DIM_PER_PART)
            for ex in gallery_b
        ]

        # Unit normalize per part
        embs_a_norm = []
        for ea in embs_a:
            na = np.linalg.norm(ea, axis=1, keepdims=True)
            na[na < 1e-6] = 1.0
            embs_a_norm.append(ea / na)

        embs_b_norm = []
        for eb in embs_b:
            nb = np.linalg.norm(eb, axis=1, keepdims=True)
            nb[nb < 1e-6] = 1.0
            embs_b_norm.append(eb / nb)

        # Compute all pairwise cosines
        pairwise_sims: List[float] = []
        for ea in embs_a_norm:
            for eb in embs_b_norm:
                p_cos = part_cosines(ea, eb)
                pairwise_sims.append(float(p_cos.mean()))

        sims_arr = np.array(pairwise_sims, dtype=np.float32)

        mean_sim = float(sims_arr.mean())
        max_sim = float(sims_arr.max())  # best-of-K
        min_sim = float(sims_arr.min())

        # Anchor to anchor similarity (exemplar 0 vs exemplar 0)
        anchor_sim = float(part_cosines(embs_a_norm[0], embs_b_norm[0]).mean())

        # Trimmed mean (exclude top and bottom 10% if >= 5 pairs)
        if len(sims_arr) >= 5:
            sorted_sims = np.sort(sims_arr)
            trim_k = max(1, int(len(sorted_sims) * 0.10))
            trimmed_sim = float(sorted_sims[trim_k : -trim_k].mean())
        else:
            trimmed_sim = mean_sim

        # Select method
        if method == "best_of_k":
            agg_sim = max_sim
        elif method == "anchor_to_anchor":
            agg_sim = anchor_sim
        elif method == "mean":
            agg_sim = mean_sim
        else:  # robust_trimmed_mean
            agg_sim = trimmed_sim

        metrics = {
            "mean_pairwise_cosine": mean_sim,
            "max_pairwise_cosine": max_sim,
            "min_pairwise_cosine": min_sim,
            "trimmed_mean_cosine": trimmed_sim,
            "anchor_to_anchor_cosine": anchor_sim,
            "pair_count": float(len(sims_arr)),
        }
        return float(np.clip(agg_sim, -1.0, 1.0)), metrics

    def get_all_galleries(self) -> Dict[str, TrackletAppearanceGallery]:
        """Return all managed galleries."""
        return self._galleries

    def get_diagnostics(self) -> List[Dict[str, Any]]:
        """Return full log of exemplar candidate evaluations."""
        return self._diagnostics

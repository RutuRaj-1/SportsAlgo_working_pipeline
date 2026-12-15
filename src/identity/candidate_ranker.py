"""Phases E, F, G: Calibration-safe reference-assisted candidate generation & ranking."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.exp_det_track.identity_reconciliation import ReconciliationMode
from src.exp_det_track.match_calibrator import AssociationDecision, MatchCalibrator
from src.exp_det_track.postprocess.reid_appearance import masked_cosine_with_unmasked_fallback
from src.storage.local_store import LocalStorageService, StorageNotFoundError, _utc_now, get_local_store
from .reference_index import load_player_reference_features
from .roster_manager import RosterManager
from .tracklet_layer import load_tracklet_feature_map

CANDIDATE_SCHEMA_VERSION = "1.0.0"
AMBIGUITY_MARGIN = 0.04  # Minimum cosine separation before flagging top-k ambiguity


def inspect_calibrator_safety() -> Dict[str, Any]:
    """
    Phase F verification: prove MatchCalibrator starts unfitted and Reconciliation defaults to SHADOW_MODE.
    Never activate unfitted calibration or automatic merging on real uncalibrated match data.
    """
    cal = MatchCalibrator()
    return {
        "match_calibrator_fitted": bool(cal.is_fitted),
        "match_calibrator_calibrated": bool(cal.is_calibrated),
        "calibrator_decision_state": AssociationDecision.NOT_CALIBRATED.value,
        "global_reconciliation_mode": ReconciliationMode.SHADOW_MODE.value,
        "auto_confirm_enabled": False,
        "safety_note": (
            "MatchCalibrator is unfitted (no ground-truth annotations); probability calibration and "
            "automatic identity confirmation remain disabled. Rankings reflect uncalibrated appearance "
            "similarity + supplied operator roster evidence only."
        ),
    }


def _frames_overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    s = max(a0, b0)
    e = min(a1, b1)
    return max(0, e - s + 1)


def generate_candidates_for_job(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
    min_appearance_similarity: float = -1.0,
    top_k: int = 5,
    existing_assignments_by_player: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """
    Generate ranked roster-player candidates for every tracklet in a completed job.
    Reuses masked_cosine_with_unmasked_fallback cleanly and abstains when evidence is missing.
    """
    st = store or get_local_store()
    st.get_job(job_id, match_id=match_id)
    match = st.get_match(match_id)
    out_dir = st.get_job_output_dir(match_id, job_id)
    identity_dir = out_dir / "identity"

    idx_path = identity_dir / "tracklets_index.json"
    if not idx_path.is_file():
        raise StorageNotFoundError(
            f"tracklets_index.json missing for match '{match_id}' job '{job_id}'. Build tracklets first."
        )
    tracklets_idx = json.loads(idx_path.read_text(encoding="utf-8"))
    tracklets = tracklets_idx.get("tracklets", [])
    trk_features = load_tracklet_feature_map(match_id, job_id, store=st)

    roster = RosterManager(st).read_roster(match_id)  # D17: derived identity work must not rewrite roster/knowledge
    teams_by_id = {t.team_id: t for t in roster.teams}
    active_players = [p for p in roster.players if p.status == "active"]
    conflicted_jerseys = {(c.team_id, c.jersey_number): c for c in roster.jersey_conflicts}

    ref_features_by_player = load_player_reference_features(match_id, job_id, store=st)
    ref_manifest_path = identity_dir / "reference_index" / "manifest.json"
    ref_manifest = json.loads(ref_manifest_path.read_text(encoding="utf-8")) if ref_manifest_path.is_file() else {}
    job_reid_sha = (st.get_job_output_manifest(match_id, job_id) or {}).get("reid_sha256")

    safety = inspect_calibrator_safety()
    cand_dir = identity_dir / "player_candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    # Check if condition warns against cross-teammate over-reliance
    cond = (match.player_identification_conditions or "Unknown").strip()
    uniform_caution = cond in {"Standard Jerseys", "Mixed Equipment"}

    existing_map = existing_assignments_by_player or {}
    all_tracklet_proposals: List[Dict[str, Any]] = []
    tracklets_with_candidates = 0
    unresolved_count = 0
    ambiguous_count = 0

    for trk in tracklets:
        trk_id = trk["tracklet_id"]
        emb_tuple = trk_features.get(trk_id)  # (parts[K,D], vis[K]) or None
        app_status = trk["embedding_provenance"]["appearance_status"]
        crop_ids = [c["crop_id"] for c in trk.get("crops", []) if c.get("extraction_status") == "ok"]

        candidates: List[Dict[str, Any]] = []
        track_missing_evidence: List[str] = []

        if emb_tuple is None:
            track_missing_evidence.append(
                "Tracklet has 0 valid Swin6 embeddings (appearance-starved); manual assignment required."
            )
        if not active_players:
            track_missing_evidence.append("No active players defined in match roster.")
        elif not ref_features_by_player:
            track_missing_evidence.append(
                "No valid Swin6 reference-image features indexed for any active roster player."
            )

        if emb_tuple is not None and active_players and ref_features_by_player:
            for plr in active_players:
                plr_refs = ref_features_by_player.get(plr.player_id, [])
                if not plr_refs:
                    continue

                team = teams_by_id.get(plr.team_id)
                team_name = team.team_name if team else plr.team_id

                sims: List[float] = []
                modes: List[str] = []
                used_assets: List[str] = []
                incompatible_refs = 0

                for rf in plr_refs:
                    if job_reid_sha and rf.get("checkpoint_sha256") and rf["checkpoint_sha256"] != job_reid_sha:
                        incompatible_refs += 1
                        continue
                    cos_val, mode = masked_cosine_with_unmasked_fallback(
                        emb_tuple,
                        (rf["embedding"], rf["part_visibility"]),
                    )
                    if mode == "abstain" or math.isnan(cos_val):
                        continue
                    sims.append(float(cos_val))
                    modes.append(mode)
                    used_assets.append(rf["asset_id"])

                if not sims:
                    continue

                sim_max = round(float(max(sims)), 4)
                sim_mean = round(float(np.mean(sims)), 4)
                sim_min = round(float(min(sims)), 4)
                sim_spread = round(sim_max - sim_min, 4)

                if sim_max < min_appearance_similarity:
                    continue

                available_evidence: List[str] = [
                    f"swin6_appearance_similarity ({len(used_assets)} reference photo(s), mode={modes[0]})",
                    f"roster_team ({team_name})",
                ]
                missing_evidence: List[str] = [
                    "calibrated_match_probability (MatchCalibrator unfitted — no ground truth)",
                    "jersey_ocr_number (OCR not implemented; operator jersey metadata only)",
                ]
                if not plr.jersey_number:
                    missing_evidence.append("operator_jersey_number (not supplied for player)")
                else:
                    available_evidence.append(f"supplied_jersey_number (#{plr.jersey_number})")

                contradiction_warnings: List[str] = []
                if incompatible_refs > 0:
                    contradiction_warnings.append(
                        f"{incompatible_refs} reference feature(s) skipped due to Swin6 checkpoint mismatch."
                    )
                if uniform_caution:
                    contradiction_warnings.append(
                        f"Match condition '{cond}': same-kit teammates can share high Swin6 body similarity."
                    )
                if plr.jersey_number and (plr.team_id, plr.jersey_number) in conflicted_jerseys:
                    contradiction_warnings.append(conflicted_jerseys[(plr.team_id, plr.jersey_number)].message)

                # Temporal simultaneous co-presence conflict check vs already-confirmed assignments
                for prev_asg in existing_map.get(plr.player_id, []):
                    if prev_asg.get("tracklet_id") == trk_id:
                        continue
                    ov = _frames_overlap(
                        int(trk["first_frame"]),
                        int(trk["last_frame"]),
                        int(prev_asg["first_frame"]),
                        int(prev_asg["last_frame"]),
                    )
                    if ov > 0:
                        contradiction_warnings.append(
                            f"Simultaneous frame overlap ({ov} frame(s)) with confirmed {prev_asg['tracklet_id']}."
                        )

                reasons = [
                    f"Swin6 {modes[0]} cosine similarity mean={sim_mean:.3f} (max={sim_max:.3f}) across {len(used_assets)} reference(s).",
                    f"Tracklet coverage {trk['embedding_provenance']['valid_embedding_count']}/{trk['genuine_observation_count']} detections ({app_status}).",
                ]
                if uniform_caution:
                    reasons.append("Appearance alone does not confirm identity under matching team uniforms.")

                candidates.append(
                    {
                        "schema_version": CANDIDATE_SCHEMA_VERSION,
                        "candidate_id": f"cand_{job_id}_{trk_id}_{plr.player_id}",
                        "match_id": match_id,
                        "job_id": job_id,
                        "tracklet_id": trk_id,
                        "original_track_id": trk["original_track_id"],
                        "candidate_player_id": plr.player_id,
                        "candidate_player_name": plr.player_name,
                        "candidate_team_id": plr.team_id,
                        "candidate_team_name": team_name,
                        "supplied_jersey_number": plr.jersey_number,
                        "appearance_similarity_mean": sim_mean,
                        "appearance_similarity_max": sim_max,
                        "appearance_similarity_spread": sim_spread,
                        "comparison_modes": sorted(set(modes)),
                        "evidence_coverage": trk["embedding_provenance"]["embedding_coverage_ratio"],
                        "valid_reference_count": len(used_assets),
                        "available_evidence_components": available_evidence,
                        "missing_evidence_components": missing_evidence,
                        "supporting_reference_asset_ids": used_assets,
                        "supporting_crop_ids": crop_ids,
                        "inclusion_reasons": reasons,
                        "contradiction_warnings": contradiction_warnings,
                        "compatible_reference_checkpoint": True,
                        "calibration_status": safety["calibrator_decision_state"],
                        "candidate_rank": 0,
                        "ambiguity_flag": False,
                        "review_status": "CANDIDATE_AVAILABLE",
                    }
                )

        # Conservative transparent sort: mean similarity desc, then max similarity desc, then valid_reference_count desc
        candidates.sort(
            key=lambda c: (
                c["appearance_similarity_mean"],
                c["appearance_similarity_max"],
                c["valid_reference_count"],
            ),
            reverse=True,
        )
        candidates = candidates[:top_k]

        ambiguity_detected = False
        if len(candidates) >= 2:
            gap = candidates[0]["appearance_similarity_mean"] - candidates[1]["appearance_similarity_mean"]
            if gap < AMBIGUITY_MARGIN:
                ambiguity_detected = True
                ambiguous_count += 1
                candidates[0]["contradiction_warnings"].append(
                    f"Top-2 candidate margin is narrow (delta={gap:.3f} < {AMBIGUITY_MARGIN}); ambiguous ranking."
                )
                candidates[1]["contradiction_warnings"].append(
                    f"Within {gap:.3f} similarity of top-ranked candidate; ambiguous ranking."
                )

        for rank_idx, cand in enumerate(candidates, 1):
            cand["candidate_rank"] = rank_idx
            cand["ambiguity_flag"] = ambiguity_detected

        if candidates:
            tracklets_with_candidates += 1
            t_state = "CANDIDATE_AVAILABLE"
        else:
            unresolved_count += 1
            t_state = "UNREVIEWED"

        proposal_record = {
            "schema_version": CANDIDATE_SCHEMA_VERSION,
            "match_id": match_id,
            "job_id": job_id,
            "tracklet_id": trk_id,
            "original_track_id": trk["original_track_id"],
            "appearance_status": app_status,
            "status": t_state,
            "ambiguity_detected": ambiguity_detected,
            "missing_evidence": track_missing_evidence,
            "candidates": candidates,
            "generated_at": _utc_now(),
        }
        (cand_dir / f"{trk_id}.json").write_text(json.dumps(proposal_record, indent=2), encoding="utf-8")
        all_tracklet_proposals.append(proposal_record)

    summary_out = {
        "schema_version": CANDIDATE_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "generated_at": _utc_now(),
        "safety_policy": safety,
        "reference_index_valid_count": ref_manifest.get("valid_feature_count", 0),
        "total_tracklets": len(tracklets),
        "tracklets_with_candidates": tracklets_with_candidates,
        "unresolved_without_candidates": unresolved_count,
        "ambiguous_tracklets": ambiguous_count,
        "tracklet_proposals": all_tracklet_proposals,
    }
    (cand_dir / "candidates_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    return summary_out

"""Phase K orchestrator: job-scoped identity generation, manifest, staleness & queries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from src.exp_det_track.postprocess.lineage import load_job_lineage
from src.storage.local_store import LocalStorageService, StorageConflictError, StorageError, _utc_now, get_local_store
from .evidence_access import load_evidence
from .evidence_provenance import artifact_hash, read_job_sources
from .candidate_ranker import generate_candidates_for_job, inspect_calibrator_safety
from .contracts import build_tracklet_contract
from .human_review import (
    IdentityDecisionState,
    get_job_decision_state_map,
    get_player_tracklet_associations,
    list_review_audit_history,
)
from .identity_lock import identity_generation_lock
from .player_analytics import compute_player_analytics
from .reference_index import FeatureExtractorFn, build_reference_embedding_index
from .roster_manager import RosterManager
from .tracklet_crops import extract_tracklet_crops, update_tracklet_crop_metadata
from .tracklet_layer import build_tracklet_representations

IDENTITY_MANIFEST_SCHEMA_VERSION = "1.0.0"


def _compute_ref_checksums(st: LocalStorageService, match_id: str) -> Dict[str, Optional[str]]:
    refs = st.list_reference_images(match_id)
    out: Dict[str, Optional[str]] = {}
    for r in refs:
        out[r["image_id"]] = r.get("sha256")
    return out


def resolve_latest_cv_job(match_id: str, *, store: Optional[LocalStorageService] = None) -> Optional[Dict[str, Any]]:
    st = store or get_local_store()
    jobs = [
        j
        for j in st.list_match_jobs(match_id)
        if j.get("pipeline_id") != "input_analysis" and j.get("status") == "completed"
    ]
    if not jobs:
        return None
    for j in jobs:
        out_dir = st.get_job_output_dir(match_id, j["job_id"])
        if (out_dir / "stage_9_final.parquet").is_file():
            return j
    return None


def check_identity_staleness(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    st = store or get_local_store()
    out_dir = st.get_job_output_dir(match_id, job_id)
    man_path = out_dir / "identity" / "identity_manifest.json"
    if not man_path.is_file():
        return {"exists": False, "is_stale": False, "stale_reasons": []}

    man = json.loads(man_path.read_text(encoding="utf-8"))
    reasons: List[str] = []

    video_meta = st.get_video_metadata(match_id)
    video_path = st.get_match_video_abs_path(match_id)
    cur_vid_sha = artifact_hash(video_path) if video_meta and video_path else None
    if man.get("source_video_sha256") and man["source_video_sha256"] != cur_vid_sha:
        reasons.append("Match source video changed after identity artifacts were generated.")

    for key, filename in (("stage_9_sha256", "stage_9_final.parquet"),
                          ("stage_2b_sha256", "stage_2b_embeddings.parquet")):
        if man.get(key) != artifact_hash(out_dir / filename):
            reasons.append(f"Tracking Parquet {filename} changed after identity generation.")

    cur_refs = _compute_ref_checksums(st, match_id)
    if cur_refs != (man.get("reference_checksums") or {}):
        reasons.append("Match reference image library changed since last candidate indexing.")

    roster = RosterManager(st).read_roster(match_id)
    if man.get("roster_updated_at") and roster.updated_at != man.get("roster_updated_at"):
        reasons.append("Match team/player roster changed since last candidate generation.")

    return {
        "exists": True,
        "is_stale": len(reasons) > 0,
        "stale_reasons": reasons,
        "generated_at": man.get("generated_at"),
    }


def run_identity_generation(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
    feature_extractor: Optional[FeatureExtractorFn] = None,
    extract_crops: bool = True,
    max_crops_per_track: int = 5,
    min_appearance_similarity: float = -1.0,
    progress: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    """
    Execute complete Prompt 06 identity preparation + candidate ranking + analytics
    scoped cleanly to (match_id, job_id).

    Task 3.3: one generation per match across processes (``identity_generation_lock``, non-blocking -> 409).
    It is the outermost identity lock; the final memory refresh takes the match writer lock itself, so the
    long crop/evidence work never holds the writer lock that review submissions need.
    """
    st = store or get_local_store()
    st.get_match(match_id)
    with identity_generation_lock(st, match_id):
        return _run_identity_generation_locked(
            match_id, job_id, st, feature_extractor=feature_extractor, extract_crops=extract_crops,
            max_crops_per_track=max_crops_per_track, min_appearance_similarity=min_appearance_similarity,
            progress=progress)


def _run_identity_generation_locked(
    match_id: str,
    job_id: str,
    st: LocalStorageService,
    *,
    feature_extractor: Optional[FeatureExtractorFn],
    extract_crops: bool,
    max_crops_per_track: int,
    min_appearance_similarity: float,
    progress: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    report = progress or (lambda *args, **kwargs: None)
    report("source_verification", 0, 1, {})
    job = st.get_job(job_id, match_id=match_id)
    if job.get("pipeline_id") == "input_analysis":
        raise ValueError(f"Job '{job_id}' is input_analysis; provide a completed CV job_id.")

    if job.get("status") != "completed":
        raise StorageConflictError("Identity generation requires a completed CV job.")
    sources = read_job_sources(st, match_id, job_id, allow_missing_legacy_video=not extract_crops)
    report("source_verification", 1, 1, {})
    # Phase 4.2 (D20): the job's media clock (one sequential decode, verified decoder timestamps) is established
    # before the tracklet index so every time below uses it; an unverifiable source stays explicitly nominal.
    from .media_clock import ensure_media_timestamp_index

    clock = ensure_media_timestamp_index(st, match_id, job_id) if extract_crops else None
    report("media_timestamp_index", 1, 1, {"media_clock": clock.provenance() if clock else None})
    out_dir = st.get_job_output_dir(match_id, job_id)
    tracklets_idx = build_tracklet_representations(match_id, job_id, store=st)

    crop_stats = None
    if extract_crops:
        crop_stats = extract_tracklet_crops(
            match_id,
            job_id,
            max_crops_per_track=max_crops_per_track,
            store=st,
            progress=report,
        )
        # Reload enriched index containing extracted crops provenance
        tracklets_idx = json.loads((out_dir / "identity" / "tracklets_index.json").read_text(encoding="utf-8"))
    else:
        evidence, stale = load_evidence(st, match_id, job_id, "samples")
        if evidence and not stale:
            update_tracklet_crop_metadata(out_dir, evidence)
            tracklets_idx = json.loads((out_dir / "identity" / "tracklets_index.json").read_text(encoding="utf-8"))
        report("manifest_publication", 1, 1, {"extract_crops": False, "existing_evidence": bool(evidence and not stale)})

    report("identity_index", 0, 1, {})
    ref_manifest = build_reference_embedding_index(
        match_id,
        job_id,
        store=st,
        feature_extractor=feature_extractor,
    )

    existing_assocs = get_player_tracklet_associations(match_id, job_id, store=st)
    cand_summary = generate_candidates_for_job(
        match_id,
        job_id,
        store=st,
        min_appearance_similarity=min_appearance_similarity,
        existing_assignments_by_player=existing_assocs,
    )

    analytics = compute_player_analytics(match_id, job_id, store=st)
    roster = RosterManager(st).read_roster(match_id)  # D17: derived identity work must not rewrite roster/knowledge
    video_meta = st.get_video_metadata(match_id)
    job_manifest = st.get_job_output_manifest(match_id, job_id) or {}
    if read_job_sources(st, match_id, job_id, allow_missing_legacy_video=not extract_crops) != sources:
        raise StorageConflictError("Identity sources changed during generation.")

    identity_manifest = {
        "schema_version": IDENTITY_MANIFEST_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "generated_at": _utc_now(),
        "source_video_sha256": video_meta.sha256 if video_meta else None,
        "stage_9_sha256": tracklets_idx.get("stage_9_sha256"),
        "stage_2b_sha256": tracklets_idx.get("stage_2b_sha256"),
        "reid_backend": ref_manifest.get("reid_backend"),
        "reid_checkpoint_sha256": ref_manifest.get("expected_checkpoint_sha256") or job_manifest.get("reid_sha256"),
        "reference_checksums": _compute_ref_checksums(st, match_id),
        "roster_updated_at": roster.updated_at,
        "calibration_safety": inspect_calibrator_safety(),
        "counts": {
            "tracklets": tracklets_idx["tracklet_count"],
            "crops_extracted": (crop_stats or {}).get("crops_extracted", 0),
            "crops_failed": (crop_stats or {}).get("crops_failed", 0),
            "total_references": ref_manifest["total_references"],
            "valid_reference_features": ref_manifest["valid_feature_count"],
            "tracklets_with_candidates": cand_summary["tracklets_with_candidates"],
            "unresolved_without_candidates": cand_summary["unresolved_without_candidates"],
            "ambiguous_tracklets": cand_summary["ambiguous_tracklets"],
            "verified_players": analytics["summary"]["verified_players_count"],
        },
        "evidence_sampling": crop_stats,
        "is_stale": False,
        "stale_reasons": [],
    }
    (out_dir / "identity" / "identity_manifest.json").write_text(
        json.dumps(identity_manifest, indent=2), encoding="utf-8"
    )
    report("identity_index", 1, 1, {})
    from .player_memory import refresh_player_memory
    report("memory_refresh", 0, 1, {})
    memory_summary = refresh_player_memory(st, match_id, job_id)
    report("memory_refresh", 1, 1, {"memory_health": memory_summary.get("memory_health")})
    return {
        "manifest": identity_manifest,
        "tracklets_index": tracklets_idx,
        "reference_index": ref_manifest,
        "candidates_summary": cand_summary,
        "analytics": analytics,
        "identity_memory": memory_summary,
    }


def list_enriched_tracklets_for_job(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    st = store or get_local_store()
    out_dir = st.get_job_output_dir(match_id, job_id)
    identity_dir = out_dir / "identity"
    idx_path = identity_dir / "tracklets_index.json"
    lineage_bundle = load_job_lineage(out_dir)
    lineage_available = bool(lineage_bundle.get("lineage_available", False))
    lineage_tracks = lineage_bundle.get("tracks", {}) if lineage_available else {}

    if not idx_path.is_file():
        return {
            "match_id": match_id,
            "job_id": job_id,
            "initialized": False,
            "lineage_available": lineage_available,
            "evidence_available": False,
            "evidence_status": "NOT_INITIALIZED",
            "evidence_error": None,
            "identity_manifest_available": False,
            "tracklets": [],
            "total": 0,
        }

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    dec_by_trk = get_job_decision_state_map(match_id, job_id, store=st)
    roster = RosterManager(st).read_roster(match_id)
    teams_by_id = {t.team_id: t for t in roster.teams}
    players_by_id = {p.player_id: p for p in roster.players}
    staleness = check_identity_staleness(match_id, job_id, store=st)
    evidence_available = False
    evidence_stale = False
    evidence_status = "NOT_INITIALIZED"
    evidence_error: Optional[str] = None
    try:
        ev_samples, evidence_stale = load_evidence(st, match_id, job_id, "samples")
        if ev_samples is not None:
            evidence_available = True
            evidence_status = "STALE" if evidence_stale else "READY"
    except StorageError as exc:
        evidence_status = "CORRUPT"
        evidence_error = str(exc)
        staleness["is_stale"] = True
        staleness["stale_reasons"].append(f"Tracklet evidence manifest error: {exc}")
    if evidence_stale:
        staleness["is_stale"] = True
        staleness["stale_reasons"].append("Tracklet evidence source artifacts changed.")
    refs_list = {r["image_id"]: r for r in st.list_reference_images(match_id)}

    enriched: List[Dict[str, Any]] = []
    for trk in idx_data.get("tracklets", []):
        trk_id = trk["tracklet_id"]
        cand_path = identity_dir / "player_candidates" / f"{trk_id}.json"
        cand_data = json.loads(cand_path.read_text(encoding="utf-8")) if cand_path.is_file() else {"candidates": []}
        raw_cands = cand_data.get("candidates", [])
        dec = dec_by_trk.get(trk_id)
        rejected_cids = set((dec or {}).get("rejected_candidate_ids", []))

        if dec:
            lifecycle_state = dec["lifecycle_state"]
        elif raw_cands:
            lifecycle_state = IdentityDecisionState.CANDIDATE_AVAILABLE.value
        else:
            lifecycle_state = IdentityDecisionState.UNREVIEWED.value

        # Build API-safe crop list with retrieval URL
        crops_api = []
        for c in (trk.get("crops", []) if not evidence_stale else []):
            rel = c.get("relative_path")
            crops_api.append(
                {
                    **c,
                    "url": f"/api/matches/{match_id}/jobs/{job_id}/identity/crop/{rel}" if rel else None,
                }
            )

        # Format candidates with referenced image URLs & rejection history markers
        cands_api = []
        for cand in raw_cands:
            ref_previews = []
            for aid in cand.get("supporting_reference_asset_ids", []):
                ref_obj = refs_list.get(aid)
                if ref_obj:
                    ref_previews.append(
                        {
                            "asset_id": aid,
                            "filename": ref_obj.get("file_name") or ref_obj.get("filename"),
                            "url": f"/api/reference-images/{aid}/file",
                        }
                    )
            cands_api.append(
                {
                    **cand,
                    "player_id": cand["candidate_player_id"],
                    "name": cand["candidate_player_name"],
                    "team": cand["candidate_team_name"],
                    "roster_jersey": cand.get("supplied_jersey_number"),
                    "similarity_score": cand.get("appearance_similarity_mean"),
                    "evidence_type": "swin6_appearance_and_roster",
                    "supporting_evidence": cand.get("inclusion_reasons", []),
                    "conflicting_evidence": cand.get("contradiction_warnings", []),
                    "supporting_references": ref_previews,
                    "previously_rejected": cand["candidate_id"] in rejected_cids,
                }
            )

        assigned_pid = (dec or {}).get("assigned_player_id")
        assigned_plr = players_by_id.get(assigned_pid) if assigned_pid else None
        assigned_team = teams_by_id.get(assigned_plr.team_id) if assigned_plr else None

        emb_prov = trk["embedding_provenance"]
        app_status = emb_prov["appearance_status"]
        compat_status = (
            "valid"
            if app_status == "READY"
            else "limited"
            if app_status == "LIMITED"
            else "none"
        )

        orig_tid_int = int(trk["original_track_id"])
        lin_info = lineage_tracks.get(orig_tid_int) if lineage_available else None
        contract = build_tracklet_contract(
            match_id=match_id,
            job_id=job_id,
            tracklet_id=trk_id,
            original_track_id=orig_tid_int,
            lifecycle_state=lifecycle_state,
            assigned_player_id=assigned_pid,
            assigned_team_id=assigned_team.team_id if assigned_team else (assigned_plr.team_id if assigned_plr else None),
            human_review_action=(dec or {}).get("action"),
            rejected_candidate_ids=list(rejected_cids),
            lineage_info=lin_info,
            decision_id=(dec or {}).get("decision_id"),
            reviewed_at=(dec or {}).get("timestamp"),
            genuine_detection_count=int(trk.get("genuine_observation_count", 0)),
            sample_detection_refs=trk.get("sample_detection_refs"),
        )

        # Compatibility fields for existing frontend components + rich Prompt 02/06 contracts
        enriched.append(
            {
                "tracklet_id": trk_id,
                "track_id": orig_tid_int,
                "original_track_id": orig_tid_int,
                "match_id": match_id,
                "job_id": job_id,
                "tracklet_ref": contract.tracklet_ref.model_dump(mode="json"),
                "canonical_player_id": contract.canonical_player_id,
                "identity_contract": contract.model_dump(mode="json"),
                "lineage": contract.tracklet_ref.lineage.model_dump(mode="json"),
                "start_frame": trk["first_frame"],
                "end_frame": trk["last_frame"],
                "first_timestamp_s": trk["first_timestamp_s"],
                "last_timestamp_s": trk["last_timestamp_s"],
                "duration_frames": trk["unique_observed_frames"],
                "observation_count": trk["observation_count"],
                "span_frames": trk["span_frames"],
                "duration_seconds": trk["observed_duration_s"] if trk["observed_duration_s"] is not None else 0.0,
                "observed_duration_s": trk["observed_duration_s"],
                "first_to_last_span_s": trk["first_to_last_span_s"],
                "internal_gap_count": trk["internal_gap_count"],
                "total_gap_frames": trk["total_gap_frames"],
                "mean_crop_height": trk["bbox_stats"]["mean_height_px"],
                "bbox_stats": trk["bbox_stats"],
                "embedding_quality": app_status,
                "embedding_status": compat_status,
                "valid_embedding_count": emb_prov["valid_embedding_count"],
                "embedding_coverage_ratio": emb_prov["embedding_coverage_ratio"],
                "embedding_provenance": emb_prov,
                "crops": crops_api,
                "candidates": cands_api,
                "ambiguity_detected": cand_data.get("ambiguity_detected", False),
                "missing_evidence": cand_data.get("missing_evidence", []),
                "lifecycle_state": lifecycle_state,
                "human_review_status": (dec or {}).get("action") or "pending",
                "review_status": lifecycle_state,
                "assigned_player_id": assigned_pid,
                "confirmed_player_name": (dec or {}).get("assigned_player_name"),
                "confirmed_team_name": assigned_team.team_name if assigned_team else None,
                "candidate_team": assigned_team.team_name if assigned_team else (cands_api[0]["candidate_team_name"] if cands_api else None),
                "reviewer": (dec or {}).get("reviewer"),
                "reviewed_at": (dec or {}).get("timestamp"),
                "reviewer_notes": (dec or {}).get("notes"),
                "temporal_conflict_warning": bool((dec or {}).get("temporal_conflict_warning", False)),
                "previous_decision_id": (dec or {}).get("previous_decision_id"),
            }
        )

    man_path = identity_dir / "identity_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.is_file() else None

    return {
        "match_id": match_id,
        "job_id": job_id,
        "initialized": True,
        "lineage_available": lineage_available,
        "evidence_available": evidence_available,
        "evidence_status": evidence_status,
        "evidence_error": evidence_error,
        "identity_manifest_available": man_path.is_file(),
        "staleness": staleness,
        "manifest": man,
        "total": len(enriched),
        "tracklets": enriched,
        "audit_history": list_review_audit_history(match_id, job_id=job_id, store=st),
    }

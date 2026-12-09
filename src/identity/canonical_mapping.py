"""Canonical roster-backed player mapping workspace & chronological segment-gap helpers."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional

from src.storage.local_store import LocalStorageService, StorageError, StorageNotFoundError, get_local_store
from .evidence_access import load_evidence
from .human_review import IdentityDecisionState, get_job_decision_state_map
from .player_memory import PlayerIdentityMemory
from .reference_index import load_player_reference_features
from .roster_manager import RosterManager

CANONICAL_MAPPING_SCHEMA_VERSION = "1.0.0"


def compute_chronological_segment_gaps(
    segments: List[Dict[str, Any]],
    fps: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Compute observed inter-tracklet gaps across chronologically ordered tracklets.
    Prefers verified tracklet timestamps and falls back to nominal frame-to-FPS conversion.
    Explicitly labels every interval as an observed segment gap rather than confirmed occlusion.
    """
    ordered = sorted(
        segments,
        key=lambda item: (
            int(item.get("first_frame") or 0),
            int(item.get("last_frame") or 0),
            int(item.get("original_track_id") or 0),
        ),
    )
    gaps: List[Dict[str, Any]] = []
    for prev_seg, next_seg in zip(ordered, ordered[1:]):
        prev_end_f = int(prev_seg.get("last_frame") or 0)
        next_start_f = int(next_seg.get("first_frame") or 0)
        frame_gap = next_start_f - prev_end_f - 1

        prev_end_s = prev_seg.get("last_observed_s")
        if prev_end_s is None:
            prev_end_s = prev_seg.get("first_timestamp_s") if prev_seg.get("last_timestamp_s") is None else prev_seg.get("last_timestamp_s")
        next_start_s = next_seg.get("first_observed_s")
        if next_start_s is None:
            next_start_s = next_seg.get("first_timestamp_s")

        timestamp_source = "tracklet_timestamps"
        gap_seconds: Optional[float] = None
        if prev_end_s is not None and next_start_s is not None:
            gap_seconds = round(float(next_start_s) - float(prev_end_s), 3)
        elif fps and fps > 0 and math.isfinite(fps):
            timestamp_source = "nominal_fps_fallback"
            prev_end_s = round(prev_end_f / float(fps), 3)
            next_start_s = round(next_start_f / float(fps), 3)
            gap_seconds = round(float(next_start_s) - float(prev_end_s), 3)
        else:
            timestamp_source = "frame_only"

        gaps.append(
            {
                "from_tracklet_id": prev_seg.get("tracklet_id"),
                "from_track_id": prev_seg.get("original_track_id"),
                "to_tracklet_id": next_seg.get("tracklet_id"),
                "to_track_id": next_seg.get("original_track_id"),
                "from_end_frame": prev_end_f,
                "to_start_frame": next_start_f,
                "from_end_s": round(float(prev_end_s), 3) if prev_end_s is not None else None,
                "to_start_s": round(float(next_start_s), 3) if next_start_s is not None else None,
                "gap_frames": int(frame_gap),
                "gap_seconds": gap_seconds,
                "overlaps": bool(frame_gap < 0),
                "timestamp_source": timestamp_source,
                "gap_label": "TEMPORAL_OVERLAP" if frame_gap < 0 else "OBSERVED_SEGMENT_GAP",
                "note": (
                    "Adjacent tracklets overlap temporally; review frame overlap carefully."
                    if frame_gap < 0
                    else "Observed gap between verified tracklet segments (not necessarily confirmed camera occlusion or physical exit)."
                ),
            }
        )
    return gaps


def _canonical_source_label(action: Optional[str]) -> str:
    act = (action or "").strip().lower()
    if act == "confirm":
        return "HUMAN_CONFIRMED"
    if act == "reassign":
        return "HUMAN_REASSIGNED"
    if act == "manual_assign":
        return "MANUALLY_ASSIGNED"
    return act.upper() or "HUMAN_VERIFIED"


def summarize_canonical_tracklet_states(
    tracklets: List[Dict[str, Any]],
    dec_by_trk: Dict[str, Dict[str, Any]],
    cand_by_trk: Dict[str, Dict[str, Any]],
    active_player_ids: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Compute consistent tracklet-to-canonical mapping coverage & lifecycle breakdown."""
    total_trks = len(tracklets)
    eligible_trks = 0
    verified_mapped = 0
    rejected = 0
    unknown = 0
    deferred = 0
    candidate_available = 0
    unreviewed = 0
    reassigned = 0
    mapped_player_ids: set[str] = set()

    for trk in tracklets:
        trk_id = trk["tracklet_id"]
        emb_prov = trk.get("embedding_provenance") or {}
        if int(trk.get("genuine_observation_count") or 0) > 0 or emb_prov.get("appearance_status") != "UNAVAILABLE":
            eligible_trks += 1

        dec = dec_by_trk.get(trk_id)
        if dec:
            state = dec.get("lifecycle_state")
        elif trk_id in cand_by_trk and cand_by_trk[trk_id].get("candidates"):
            state = IdentityDecisionState.CANDIDATE_AVAILABLE.value
        else:
            state = IdentityDecisionState.UNREVIEWED.value

        if state in {IdentityDecisionState.CONFIRMED.value, IdentityDecisionState.MANUALLY_ASSIGNED.value}:
            pid = (dec or {}).get("assigned_player_id")
            if pid and (active_player_ids is None or pid in active_player_ids):
                verified_mapped += 1
                mapped_player_ids.add(pid)
                if (dec or {}).get("action") == "reassign":
                    reassigned += 1
            else:
                unreviewed += 1
        elif state == IdentityDecisionState.REJECTED.value:
            rejected += 1
        elif state == IdentityDecisionState.UNKNOWN.value:
            unknown += 1
        elif state == IdentityDecisionState.DEFERRED.value:
            deferred += 1
        elif state == IdentityDecisionState.CANDIDATE_AVAILABLE.value:
            candidate_available += 1
            unreviewed += 1
        else:
            unreviewed += 1

    # Always use total_trks as denominator fallback if no tracklet had embedding flags, while exposing both
    coverage_denom = eligible_trks if eligible_trks > 0 else total_trks
    coverage_ratio = round(verified_mapped / coverage_denom, 4) if coverage_denom > 0 else 0.0
    coverage_pct = round(coverage_ratio * 100.0, 2) if coverage_denom > 0 else 0.0
    unique_players = len(mapped_player_ids)
    tracklets_per_player = round(verified_mapped / unique_players, 2) if unique_players > 0 else 0.0

    return {
        "total_tracklets": total_trks,
        "eligible_tracklets": coverage_denom,
        "verified_mapped_tracklets": verified_mapped,
        "unassigned_tracklets": max(0, total_trks - verified_mapped),
        "pending_identity_review_tracklets": unreviewed,
        "candidate_available_tracklets": candidate_available,
        "rejected_tracklets": rejected,
        "deferred_tracklets": deferred,
        "unknown_tracklets": unknown,
        "reassigned_tracklets": reassigned,
        "unresolved_tracklets": max(0, total_trks - verified_mapped),
        "unique_verified_canonical_players": unique_players,
        "verified_tracklet_coverage": coverage_ratio,
        "verified_tracklet_coverage_pct": coverage_pct,
        "tracklets_per_canonical_player": tracklets_per_player,
    }


def _inspect_job_evidence_status(
    st: LocalStorageService,
    match_id: str,
    job_id: str,
) -> Dict[str, Any]:
    out_dir = st.get_job_output_dir(match_id, job_id)
    ev_available = False
    ev_stale = False
    ev_error: Optional[str] = None
    ev_status = "NOT_INITIALIZED"
    try:
        ev_obj, stale = load_evidence(st, match_id, job_id, "samples")
        if ev_obj is not None:
            ev_available = True
            ev_stale = bool(stale)
            ev_status = "STALE" if ev_stale else "READY"
    except StorageError as exc:
        ev_status = "CORRUPT"
        ev_error = str(exc)

    return {
        "stage_9_available": (out_dir / "stage_9_final.parquet").is_file(),
        "tracklets_index_available": (out_dir / "identity" / "tracklets_index.json").is_file(),
        "identity_manifest_available": (out_dir / "identity" / "identity_manifest.json").is_file(),
        "evidence_available": ev_available,
        "evidence_status": ev_status,
        "evidence_stale": ev_stale,
        "evidence_error": ev_error,
    }


def _resolve_canonical_state(
    *,
    stage_9_available: bool,
    tracklets_index_available: bool,
    evidence_status: str,
    roster_empty: bool,
    verified_mapped_tracklets: int,
) -> str:
    if not stage_9_available:
        return "STAGE_9_MISSING"
    if not tracklets_index_available:
        return "TRACKLET_INDEX_UNINITIALIZED"
    if evidence_status != "READY":
        return "EVIDENCE_UNAVAILABLE"
    if roster_empty:
        return "ROSTER_EMPTY"
    if verified_mapped_tracklets == 0:
        return "NO_CANONICAL_ASSIGNMENTS"
    return "READY"


def build_canonical_player_mapping_workspace(
    match_id: str,
    job_id: Optional[str],
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """
    Assemble the team-grouped Canonical Player Mapping view from authoritative
    roster records, Stage 9 tracklet representations, human review decisions,
    and identity memory status without modifying Parquet track IDs.
    """
    st = store or get_local_store()
    st.get_match(match_id)
    roster = RosterManager(st).get_roster(match_id)
    video_meta = st.get_video_metadata(match_id)
    fps = float(video_meta.fps) if (video_meta and video_meta.fps and video_meta.fps > 0) else None
    memory_summary = PlayerIdentityMemory(match_id, store=st).get_memory_summary()
    active_roster_count = sum(1 for p in roster.players if p.status == "active")
    roster_empty = active_roster_count == 0

    if not job_id:
        return {
            "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
            "match_id": match_id,
            "job_id": None,
            "match_exists": True,
            "job_exists": False,
            "initialized": False,
            "canonical_state": "STAGE_9_MISSING",
            "stage_9_available": False,
            "tracklets_index_available": False,
            "evidence_available": False,
            "evidence_status": "NOT_INITIALIZED",
            "evidence_stale": False,
            "evidence_error": None,
            "identity_manifest_available": False,
            "roster_empty": roster_empty,
            "fps": fps,
            "teams": [
                {
                    "team_id": t.team_id,
                    "team_name": t.team_name,
                    "side": t.side,
                    "kit_info": t.kit_info,
                    "players": [],
                }
                for t in roster.teams
            ],
            "players": [],
            "jersey_conflicts": [c.model_dump(mode="json") for c in roster.jersey_conflicts],
            "summary": {
                **summarize_canonical_tracklet_states([], {}, {}),
                "active_roster_players": active_roster_count,
            },
            "identity_memory": memory_summary,
        }

    st.get_job(job_id, match_id=match_id)
    out_dir = st.get_job_output_dir(match_id, job_id)
    ev_diag = _inspect_job_evidence_status(st, match_id, job_id)
    idx_path = out_dir / "identity" / "tracklets_index.json"
    if not idx_path.is_file():
        return {
            "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
            "match_id": match_id,
            "job_id": job_id,
            "match_exists": True,
            "job_exists": True,
            "initialized": False,
            "canonical_state": _resolve_canonical_state(
                stage_9_available=ev_diag["stage_9_available"],
                tracklets_index_available=False,
                evidence_status=ev_diag["evidence_status"],
                roster_empty=roster_empty,
                verified_mapped_tracklets=0,
            ),
            **ev_diag,
            "roster_empty": roster_empty,
            "fps": fps,
            "teams": [
                {
                    "team_id": t.team_id,
                    "team_name": t.team_name,
                    "side": t.side,
                    "kit_info": t.kit_info,
                    "players": [],
                }
                for t in roster.teams
            ],
            "players": [],
            "jersey_conflicts": [c.model_dump(mode="json") for c in roster.jersey_conflicts],
            "summary": {
                **summarize_canonical_tracklet_states([], {}, {}),
                "active_roster_players": active_roster_count,
            },
            "identity_memory": memory_summary,
        }

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    tracklets_list: List[Dict[str, Any]] = idx_data.get("tracklets", [])
    trk_by_id = {t["tracklet_id"]: t for t in tracklets_list}
    dec_by_trk = get_job_decision_state_map(match_id, job_id, store=st)
    cand_summary_path = out_dir / "identity" / "player_candidates" / "candidates_summary.json"
    cand_by_trk: Dict[str, Dict[str, Any]] = {}
    if cand_summary_path.is_file():
        cs = json.loads(cand_summary_path.read_text(encoding="utf-8"))
        cand_by_trk = {p["tracklet_id"]: p for p in cs.get("tracklet_proposals", [])}

    ref_features_by_player = load_player_reference_features(match_id, job_id, store=st)

    # Read optional analytics for exact union-of-frames player durations if available
    analytics_by_player: Dict[str, Dict[str, Any]] = {}
    analytics_path = out_dir / "identity" / "analytics" / "player_analytics.json"
    if analytics_path.is_file():
        try:
            an_data = json.loads(analytics_path.read_text(encoding="utf-8"))
            analytics_by_player = {p["player_id"]: p for p in an_data.get("per_player", [])}
        except Exception:
            analytics_by_player = {}

    grouped_trks: Dict[str, List[Dict[str, Any]]] = {}
    for trk_id, dec in dec_by_trk.items():
        if dec.get("lifecycle_state") not in {
            IdentityDecisionState.CONFIRMED.value,
            IdentityDecisionState.MANUALLY_ASSIGNED.value,
        }:
            continue
        pid = dec.get("assigned_player_id")
        if not pid or trk_id not in trk_by_id:
            continue
        t_meta = trk_by_id[trk_id]
        emb_prov = t_meta.get("embedding_provenance") or {}
        warnings: List[str] = []
        app_status = str(emb_prov.get("appearance_status") or "UNKNOWN")
        if app_status != "STRONG":
            warnings.append(f"Appearance quality: {app_status}")
        if emb_prov.get("visibility_mask_all_zero_warning"):
            warnings.append("Swin6 part visibility masks ALL_ZERO_UNAVAILABLE")
        if dec.get("temporal_conflict_warning"):
            warnings.append("Operator acknowledged temporal frame overlap on assignment")

        grouped_trks.setdefault(pid, []).append(
            {
                "tracklet_id": trk_id,
                "original_track_id": int(t_meta["original_track_id"]),
                "first_frame": int(t_meta["first_frame"]),
                "last_frame": int(t_meta["last_frame"]),
                "first_timestamp_s": t_meta.get("first_timestamp_s"),
                "last_timestamp_s": t_meta.get("last_timestamp_s"),
                "observed_duration_s": t_meta.get("observed_duration_s"),
                "genuine_observation_count": int(t_meta.get("genuine_observation_count") or 0),
                "unique_observed_frames": int(t_meta.get("unique_observed_frames") or 0),
                "appearance_status": app_status,
                "evidence_warnings": warnings,
                "lifecycle_state": dec.get("lifecycle_state"),
                "action": dec.get("action"),
                "canonical_source": _canonical_source_label(dec.get("action")),
                "review_id": dec.get("review_id"),
                "reviewer": dec.get("reviewer"),
                "timestamp": dec.get("timestamp"),
                "notes": dec.get("notes"),
                "crops": t_meta.get("crops") or [],
            }
        )

    teams_by_id = {t.team_id: t for t in roster.teams}
    all_player_cards: List[Dict[str, Any]] = []
    players_by_team: Dict[str, List[Dict[str, Any]]] = {t.team_id: [] for t in roster.teams}

    for plr in sorted(
        [p for p in roster.players if p.status == "active"],
        key=lambda item: (item.team_id, str(item.jersey_number or "zzz"), item.player_name),
    ):
        t_obj = teams_by_id.get(plr.team_id)
        team_name = t_obj.team_name if t_obj else plr.team_id
        segs = sorted(
            grouped_trks.get(plr.player_id, []),
            key=lambda s: (s["first_frame"], s["last_frame"], s["original_track_id"]),
        )
        seg_gaps = compute_chronological_segment_gaps(segs, fps=fps)
        an_p = analytics_by_player.get(plr.player_id) or {}
        if an_p:
            total_unique_frames = int(an_p.get("total_unique_observed_frames") or 0)
            observed_duration_s = an_p.get("observed_player_duration_s")
            overlap_pairs = list(an_p.get("overlapping_tracklet_pairs") or [])
        else:
            unique_frames = set()
            for s in segs:
                unique_frames.update(range(s["first_frame"], s["last_frame"] + 1))
            total_unique_frames = len(unique_frames) if segs else 0
            observed_duration_s = round(sum(float(s.get("observed_duration_s") or 0.0) for s in segs), 3) if segs else 0.0
            overlap_pairs = [
                {
                    "tracklet_a": g["from_tracklet_id"],
                    "tracklet_b": g["to_tracklet_id"],
                    "overlap_frames": abs(int(g["gap_frames"])),
                }
                for g in seg_gaps
                if g.get("overlaps")
            ]

        eligible_refs = len(ref_features_by_player.get(plr.player_id, []))
        jersey_tag = f"#{plr.jersey_number}" if plr.jersey_number else ""
        src_ids = [s["original_track_id"] for s in segs]
        summary_line = (
            f"{plr.player_name} {jersey_tag} -> Tracklets {src_ids}".strip()
            if segs
            else f"{plr.player_name} {jersey_tag} -> No linked tracklets yet".strip()
        )
        card = {
            "player_id": plr.player_id,
            "player_name": plr.player_name,
            "jersey_number": plr.jersey_number,
            "position": plr.position,
            "team_id": plr.team_id,
            "team_name": team_name,
            "reference_asset_ids": list(plr.reference_asset_ids),
            "reference_photo_count": len(plr.reference_asset_ids),
            "eligible_reference_count": eligible_refs,
            "reference_available": len(plr.reference_asset_ids) > 0,
            "identity_mapping_status": "VERIFIED_MAPPED" if len(segs) > 0 else "UNMAPPED",
            "associated_tracklets_count": len(segs),
            "associated_tracklet_ids": [s["tracklet_id"] for s in segs],
            "associated_original_track_ids": src_ids,
            "total_unique_observed_frames": total_unique_frames,
            "observed_player_duration_s": observed_duration_s,
            "overlapping_tracklet_pairs": overlap_pairs,
            "associated_tracklets": segs,
            "observed_segment_gaps": seg_gaps,
            "summary_line": summary_line,
        }
        all_player_cards.append(card)
        players_by_team.setdefault(plr.team_id, []).append(card)

    active_pids = {p.player_id for p in roster.players if p.status == "active"}
    summary = summarize_canonical_tracklet_states(
        tracklets_list,
        dec_by_trk,
        cand_by_trk,
        active_player_ids=active_pids,
    )
    summary["active_roster_players"] = len(active_pids)

    team_sections = [
        {
            "team_id": t.team_id,
            "team_name": t.team_name,
            "side": t.side,
            "kit_info": t.kit_info,
            "players": players_by_team.get(t.team_id, []),
        }
        for t in roster.teams
    ]

    canonical_state = _resolve_canonical_state(
        stage_9_available=ev_diag["stage_9_available"],
        tracklets_index_available=True,
        evidence_status=ev_diag["evidence_status"],
        roster_empty=roster_empty,
        verified_mapped_tracklets=int(summary.get("verified_mapped_tracklets") or 0),
    )

    return {
        "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "match_exists": True,
        "job_exists": True,
        "initialized": True,
        "canonical_state": canonical_state,
        **ev_diag,
        "roster_empty": roster_empty,
        "fps": fps,
        "teams": team_sections,
        "players": all_player_cards,
        "jersey_conflicts": [c.model_dump(mode="json") for c in roster.jersey_conflicts],
        "summary": summary,
        "identity_memory": memory_summary,
    }

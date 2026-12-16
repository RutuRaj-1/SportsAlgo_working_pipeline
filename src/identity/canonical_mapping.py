"""Canonical roster-backed player mapping workspace & chronological segment-gap helpers."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageError,
    StorageNotFoundError,
    _utc_now,
    get_local_store,
)
from .canonical_store import CanonicalLookup, canonical_lookup, display_label
from .evidence_access import load_evidence
from .evidence_provenance import artifact_hash
from .human_review import IdentityDecisionState, get_job_decision_state_map
from .player_memory import PlayerIdentityMemory
from .reference_index import load_player_reference_features
from .roster_manager import RosterManager
from .tracklet_layer import make_tracklet_id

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


def _inspect_job_reconciliation_status(
    st: LocalStorageService,
    match_id: str,
    job_id: str,
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """Phase 7A: one verified identity-memory snapshot per mapping operation (see ``_inspect_reconciliation_body``).

    The status read and every candidate page reuse one verification of the published memory instead of re-verifying
    its ~1,450 gallery dependency files on each call. Pages are pinned to one run ID; the snapshot is re-checked at the
    end and every page's canonical revision is compared. ``memory_snapshot.status`` is ``CONSISTENT`` or
    ``SOURCES_CHANGED_DURING_MAPPING`` (the result is then a historical snapshot and should be recomputed).
    """
    holder: Dict[str, Any] = {}
    try:
        status_out, by_trk = _inspect_reconciliation_body(st, match_id, job_id, holder)
    finally:
        cm = holder.get("cm")
        if cm is not None:
            cm.__exit__(None, None, None)
    snap = holder.get("snapshot")
    if snap is not None:
        revisions = sorted({str((c.get("canonical_reference") or {}).get("projection_revision"))
                            for rows in by_trk.values() for c in rows})
        consistent = snap.get("end_check") in ("UNCHANGED", "NOT_APPLICABLE") and len(revisions) <= 1
        status_out["memory_snapshot"] = {
            "status": "CONSISTENT" if consistent else "SOURCES_CHANGED_DURING_MAPPING",
            "memory_verifications": snap["verifications"], "memory_reuses": snap["reuses"],
            "end_check": snap["end_check"], "candidate_canonical_revisions": revisions,
        }
    return status_out, by_trk


def _inspect_reconciliation_body(
    st: LocalStorageService,
    match_id: str,
    job_id: str,
    holder: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
    """
    Read the latest ShadowReconciliationService run status and its unverified candidates grouped by
    source_tracklet_id.

    ``reconciliation_status`` is derived from the service's real ``run_health`` (see
    RECONCILIATION_HEALTH_TO_STATUS) and is one of NOT_RUN, READY, STALE, STALE_MEMORY_REVISION, CORRUPT
    or ERROR. Storage and parse failures are reported as CORRUPT/ERROR with ``reconciliation_error``;
    they are never presented as NOT_RUN. Candidates of CORRUPT/ERROR runs are withheld.
    """
    from .reconciliation import ShadowReconciliationService

    status_out: Dict[str, Any] = {
        "reconciliation_status": "NOT_RUN",
        "reconciliation_run_id": None,
        "reconciliation_mode": None,
        "last_reconciliation_at": None,
        "candidate_count": 0,
        "player_candidate_count": 0,
        "tracklet_candidate_count": 0,
        "exclusion_count": 0,
        "run_health": "UNINITIALIZED",
        "staleness_status": None,
        "reconciliation_error": None,
        "reconciliation_warnings": [],
    }

    def _failed(status: str, exc: BaseException) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]]]:
        status_out.update(
            reconciliation_status=status,
            reconciliation_run_id=status_out["reconciliation_run_id"] or _latest_reconciliation_run_id(st, match_id, job_id),
            run_health=status,
            staleness_status=status,
            reconciliation_error=f"{type(exc).__name__}: {exc}",
            candidate_count=0,
            player_candidate_count=0,
            tracklet_candidate_count=0,
        )
        return status_out, {}

    try:
        svc = ShadowReconciliationService(match_id, store=st)
        holder["cm"] = svc.memory.verified_snapshot()
        holder["snapshot"] = holder["cm"].__enter__()
        rec_status = svc.get_reconciliation_status(job_id)
    except _CORRUPT_ARTIFACT_ERRORS as exc:
        return _failed("CORRUPT", exc)
    except StorageError as exc:
        return _failed("ERROR", exc)

    if not rec_status.get("initialized"):
        return status_out, {}

    run_health = str(rec_status.get("run_health") or "")
    status_out.update(
        reconciliation_status=RECONCILIATION_HEALTH_TO_STATUS.get(run_health, "ERROR"),
        reconciliation_run_id=rec_status.get("reconciliation_run_id"),
        reconciliation_mode=rec_status.get("reconciliation_mode"),
        last_reconciliation_at=rec_status.get("last_updated"),
        candidate_count=int(rec_status.get("candidate_count") or 0),
        exclusion_count=int(rec_status.get("excluded_candidate_count") or 0),
        run_health=run_health or None,
        staleness_status=rec_status.get("staleness_status"),
        reconciliation_warnings=list(rec_status.get("warnings") or []),
        memory_revision=rec_status.get("memory_revision"),   # D21: the memory revision the run was built from
    )
    if status_out["reconciliation_status"] == "ERROR":
        status_out["reconciliation_error"] = f"Unrecognised reconciliation run_health '{run_health}'."
    if status_out["reconciliation_status"] in {"CORRUPT", "ERROR"}:
        if status_out["reconciliation_status"] == "CORRUPT":
            status_out["reconciliation_error"] = "; ".join(status_out["reconciliation_warnings"]) or "Corrupt reconciliation artifacts."
        status_out["candidate_count"] = 0
        return status_out, {}

    run_id = status_out["reconciliation_run_id"]
    # Phase 7A: each page re-parses and re-checksums the immutable run bundle, so read the whole run in one page
    # (sized from the run's own candidate count); the loop remains as a fallback. Every page is pinned to run_id.
    page_size = max(200, int(status_out["candidate_count"] or 0))
    try:
        cands_resp = svc.get_reconciliation_candidates(job_id, run_id=run_id, limit=page_size, offset=0)
        all_cands = list(cands_resp.get("candidates") or [])
        total_cands = int(cands_resp.get("total") or len(all_cands))
        # Load additional pages when total > page_size so long videos remain complete
        off = len(all_cands)
        while off < total_cands:
            page = svc.get_reconciliation_candidates(job_id, run_id=run_id, limit=page_size, offset=off)
            rows = page.get("candidates") or []
            if not rows:
                break
            all_cands.extend(rows)
            off += len(rows)
    except _CORRUPT_ARTIFACT_ERRORS as exc:
        return _failed("CORRUPT", exc)
    except StorageError as exc:
        return _failed("ERROR", exc)

    by_trk: Dict[str, List[Dict[str, Any]]] = {}
    player_cands = 0
    tracklet_cands = 0
    for c in all_cands:
        ctype = c.get("candidate_type")
        if ctype == "PLAYER_REAPPEARANCE_CANDIDATE":
            player_cands += 1
        elif ctype == "TRACKLET_REAPPEARANCE_CANDIDATE":
            tracklet_cands += 1
        src_tid = c.get("source_tracklet_id")
        if src_tid:
            by_trk.setdefault(src_tid, []).append(c)

    status_out.update(
        candidate_count=int(status_out["candidate_count"] or len(all_cands)),
        player_candidate_count=player_cands,
        tracklet_candidate_count=tracklet_cands,
    )
    return status_out, by_trk


# Real ShadowReconciliationService.get_reconciliation_status()["run_health"] values -> public status.
RECONCILIATION_HEALTH_TO_STATUS: Dict[str, str] = {
    "UNINITIALIZED": "NOT_RUN",
    "HEALTHY": "READY",
    "STALE_MEMORY_REVISION": "STALE_MEMORY_REVISION",
    "STALE_EVIDENCE_MANIFEST": "STALE",
    "STALE_ALGORITHM_VERSION": "STALE",
    "DEGRADED_MEMORY_NOT_READY": "STALE",
    "CORRUPT": "CORRUPT",
}

# Failures that mean a persisted reconciliation artifact exists but cannot be trusted: checksum/scope
# conflicts, a latest pointer naming a missing run, unparseable JSON, or missing required fields.
_CORRUPT_ARTIFACT_ERRORS = (StorageConflictError, StorageNotFoundError, ValueError, KeyError, OSError)


def _latest_reconciliation_run_id(st: LocalStorageService, match_id: str, job_id: str) -> Optional[str]:
    """Best-effort read of the latest-run pointer, used only to label a failed status."""
    try:
        ptr = st.safe_resolve(
            Path("matches") / match_id / "identity_reconciliation" / "latest_by_job" / f"{job_id}.json"
        )
        if not ptr.is_file():
            return None
        value = json.loads(ptr.read_bytes()).get("reconciliation_run_id")
        return str(value) if value else None
    except (StorageError, OSError, ValueError, AttributeError):
        return None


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


def _canonical_identity_block(lookup: CanonicalLookup, job_id: Optional[str]) -> Dict[str, Any]:
    """Additive Phase 5 view: canonical identities with members in this job (independent of roster binding)."""
    block: Dict[str, Any] = {**lookup.provenance(), "error": lookup.projection.get("error"),
                             "identities": [], "by_tracklet": {}, "counts": {
                                 "identities": 0, "provisional": 0, "verified": 0, "ambiguous": 0,
                                 "member_tracklets": 0, "unresolved_tracklets": 0}}
    if not lookup.available or not job_id:
        return block
    rows = (lookup.content.get("tracklets") or {}).get(job_id, [])
    for row in rows:
        if row.get("canonical_identity_id"):
            block["by_tracklet"][row["tracklet_id"]] = {
                "canonical_identity_id": row["canonical_identity_id"],
                "display_player_number": row["display_player_number"],
                "canonical_identity_state": row["state"],
            }
        else:
            block["counts"]["unresolved_tracklets"] += 1
    for record in lookup.content.get("identities", []):
        members = [m for m in record["members"] if m["job_id"] == job_id]
        if not members:
            continue
        block["identities"].append({
            "canonical_identity_id": record["canonical_identity_id"],
            "display_player_number": record["display_player_number"],
            "state": record["state"], "trusted": record.get("trusted", False),
            "roster_player_id": record.get("roster_player_id"),
            "bound_roster_player_ids": record.get("bound_roster_player_ids", []),
            "member_tracklet_ids": [m["tracklet_id"] for m in members],
            "member_original_track_ids": [m["source_track_id"] for m in members],
            "other_job_member_count": len(record["members"]) - len(members),
            "conflict_types": sorted({c["type"] for c in record.get("conflicts", [])}),
            "supporting_event_ids": record.get("supporting_event_ids", []),
            "segment_gaps": [g for g in record.get("segment_gaps", []) if g["job_id"] == job_id],
        })
        block["counts"]["identities"] += 1
        block["counts"][record["state"].lower()] += 1
        block["counts"]["member_tracklets"] += len(members)
    return block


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
    roster = RosterManager(st).read_roster(match_id)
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
            "source_video_sha256": video_meta.sha256 if video_meta else None,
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
            "last_updated": _utc_now(),
            "reconciliation_summary": {
                "reconciliation_status": "NOT_RUN",
                "reconciliation_run_id": None,
                "reconciliation_mode": None,
                "last_reconciliation_at": None,
                "candidate_count": 0,
                "player_candidate_count": 0,
                "tracklet_candidate_count": 0,
                "exclusion_count": 0,
                "run_health": "UNINITIALIZED",
                "staleness_status": None,
                "reconciliation_error": None,
                "reconciliation_warnings": [],
            },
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
    rec_summary, rec_cands_by_trk = _inspect_job_reconciliation_status(st, match_id, job_id)
    idx_path = out_dir / "identity" / "tracklets_index.json"
    if not idx_path.is_file():
        return {
            "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
            "match_id": match_id,
            "job_id": job_id,
            "source_video_sha256": video_meta.sha256 if video_meta else None,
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
            "last_updated": _utc_now(),
            "reconciliation_summary": rec_summary,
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

    canonical_block = _canonical_identity_block(canonical_lookup(st, match_id), job_id)
    identities_by_player: Dict[str, List[str]] = {}
    for ident in canonical_block["identities"]:
        if ident["state"] == "VERIFIED" and ident["roster_player_id"]:
            identities_by_player.setdefault(ident["roster_player_id"], []).append(ident["canonical_identity_id"])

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
            "canonical_identity_ids": identities_by_player.get(plr.player_id, []),
            "canonical_identity_states": {
                seg["tracklet_id"]: (canonical_block["by_tracklet"].get(seg["tracklet_id"]) or {}).get(
                    "canonical_identity_state", "UNKNOWN") for seg in segs},
        }
        all_player_cards.append(card)
        players_by_team.setdefault(plr.team_id, []).append(card)

    active_pids = {p.player_id for p in roster.players if p.status == "active"}
    merged_cand_by_trk = dict(cand_by_trk)
    for trk_id, rec_list in rec_cands_by_trk.items():
        if trk_id not in merged_cand_by_trk or not merged_cand_by_trk[trk_id].get("candidates"):
            merged_cand_by_trk[trk_id] = {"candidates": rec_list}
    summary = summarize_canonical_tracklet_states(
        tracklets_list,
        dec_by_trk,
        merged_cand_by_trk,
        active_player_ids=active_pids,
    )
    summary["active_roster_players"] = len(active_pids)
    multi_tracklet_players = sum(1 for card in all_player_cards if int(card.get("associated_tracklets_count") or 0) >= 2)
    reappearance_associations = sum(
        max(0, int(card.get("associated_tracklets_count") or 0) - 1)
        for card in all_player_cards
    )
    all_gaps = [g for card in all_player_cards for g in (card.get("observed_segment_gaps") or [])]
    positive_gaps = [g for g in all_gaps if not g.get("overlaps")]
    gaps_15_20s = [
        g
        for g in positive_gaps
        if g.get("gap_seconds") is not None and 15.0 <= float(g["gap_seconds"]) <= 20.0
    ]
    summary["multi_tracklet_players_count"] = multi_tracklet_players
    summary["reappearance_associations_count"] = reappearance_associations
    summary["reappearance_gaps_count"] = len(positive_gaps)
    summary["reappearance_15_20s_gaps_count"] = len(gaps_15_20s)
    summary["reconciliation_candidate_count"] = int(rec_summary.get("candidate_count") or 0)
    summary["canonical_identity_count"] = canonical_block["counts"]["identities"]
    summary["provisional_canonical_identities"] = canonical_block["counts"]["provisional"]
    summary["verified_canonical_identities"] = canonical_block["counts"]["verified"]
    summary["ambiguous_canonical_identities"] = canonical_block["counts"]["ambiguous"]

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
        "source_video_sha256": idx_data.get("source_video_sha256") or (video_meta.sha256 if video_meta else None),
        "match_exists": True,
        "job_exists": True,
        "initialized": True,
        "canonical_state": canonical_state,
        **ev_diag,
        "roster_empty": roster_empty,
        "fps": fps,
        "last_updated": _utc_now(),
        "reconciliation_summary": rec_summary,
        "teams": team_sections,
        "players": all_player_cards,
        "jersey_conflicts": [c.model_dump(mode="json") for c in roster.jersey_conflicts],
        "summary": summary,
        "identity_memory": memory_summary,
        "canonical_identities": canonical_block,
    }


def list_tracklet_associations_for_job(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """Return authoritative persisted tracklet -> canonical player associations for a job."""
    ws = build_canonical_player_mapping_workspace(match_id, job_id, store=store)
    canonical_by_trk = (ws.get("canonical_identities") or {}).get("by_tracklet") or {}
    associations: List[Dict[str, Any]] = []
    for card in ws.get("players", []):
        for seg in card.get("associated_tracklets", []):
            associations.append(
                {
                    "match_id": match_id,
                    "job_id": job_id,
                    "tracklet_id": seg["tracklet_id"],
                    "original_track_id": seg["original_track_id"],
                    "canonical_player_id": card["player_id"],
                    "player_name": card["player_name"],
                    "jersey_number": card.get("jersey_number"),
                    "team_id": card["team_id"],
                    "team_name": card["team_name"],
                    "verification_status": "VERIFIED",
                    "lifecycle_state": seg.get("lifecycle_state"),
                    "association_source": seg.get("canonical_source"),
                    "review_id": seg.get("review_id"),
                    "reviewer": seg.get("reviewer"),
                    "timestamp": seg.get("timestamp"),
                    "first_frame": seg.get("first_frame"),
                    "last_frame": seg.get("last_frame"),
                    "first_timestamp_s": seg.get("first_timestamp_s"),
                    "last_timestamp_s": seg.get("last_timestamp_s"),
                    "observed_duration_s": seg.get("observed_duration_s"),
                    "canonical_identity_id": (canonical_by_trk.get(seg["tracklet_id"]) or {}).get("canonical_identity_id"),
                    "display_player_number": (canonical_by_trk.get(seg["tracklet_id"]) or {}).get("display_player_number"),
                    "canonical_identity_state": (canonical_by_trk.get(seg["tracklet_id"]) or {}).get(
                        "canonical_identity_state", "UNKNOWN"),
                }
            )
    associations.sort(key=lambda item: (int(item.get("first_frame") or 0), int(item.get("original_track_id") or 0)))
    return {
        "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "canonical_state": ws.get("canonical_state"),
        "initialized": ws.get("initialized", False),
        "reconciliation_run_id": (ws.get("reconciliation_summary") or {}).get("reconciliation_run_id"),
        "total": len(associations),
        "associations": associations,
        "canonical_projection": {k: v for k, v in (ws.get("canonical_identities") or {}).items()
                                 if k in ("projection_status", "projection_source", "projection_revision",
                                          "persisted_status")},
    }


def get_canonical_player_detail(
    match_id: str,
    job_id: str,
    player_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """Return single canonical player detail, associated tracklets, reappearances, and review history."""
    st = store or get_local_store()
    ws = build_canonical_player_mapping_workspace(match_id, job_id, store=st)
    card = next((p for p in ws.get("players", []) if p["player_id"] == player_id), None)
    if card is None:
        raise StorageNotFoundError(f"Canonical player '{player_id}' not found in match '{match_id}'.")

    from .human_review import list_review_audit_history

    reviews = [
        ev
        for ev in list_review_audit_history(match_id, job_id=job_id, store=st)
        if ev.get("assigned_player_id") == player_id
    ]
    return {
        "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "canonical_state": ws.get("canonical_state"),
        "player": card,
        "reappearances": card.get("observed_segment_gaps") or [],
        "review_history": reviews,
        "reconciliation_summary": ws.get("reconciliation_summary"),
        "last_updated": ws.get("last_updated"),
    }


def resolve_overlay_identity_map(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """
    Build deterministic per-tracklet canonical overlay resolution for annotated_overlay.mp4.

    Phase 5: tracklet identity comes from the canonical identity store (persisted when READY, otherwise computed in
    memory; never written here). Every member of one canonical identity resolves to the same stable display
    number. VERIFIED shows the authorised roster player; PROVISIONAL shows ``P<n> (unverified)`` and never a name;
    AMBIGUOUS shows an explicit conflict and is never coloured or labelled as one trusted player; UNKNOWN keeps the
    raw tracklet label (with any unverified candidate suggestion, which is never upgraded). Original Stage 9 track
    IDs are kept in every entry. An identity_mapping_revision digest detects outdated MP4 overlays.
    """
    st = store or get_local_store()
    st.get_job(job_id, match_id=match_id)
    out_dir = st.get_job_output_dir(match_id, job_id)
    video_meta = st.get_video_metadata(match_id)
    roster = RosterManager(st).read_roster(match_id)
    teams_by_id = {t.team_id: t for t in roster.teams}
    players_by_id = {p.player_id: p for p in roster.players if p.status == "active"}
    dec_by_trk = get_job_decision_state_map(match_id, job_id, store=st)
    rec_summary, rec_cands_by_trk = _inspect_job_reconciliation_status(st, match_id, job_id)
    lookup = canonical_lookup(st, match_id)

    idx_path = out_dir / "identity" / "tracklets_index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.is_file() else {"tracklets": []}
    trk_by_id = {t["tracklet_id"]: t for t in idx_data.get("tracklets", [])}
    fps = (
        float(idx_data.get("fps_verified"))
        if idx_data.get("fps_verified")
        else (float(video_meta.fps) if video_meta and video_meta.fps else None)
    )

    # Legacy decisions-based resolution: used only when the canonical projection cannot be computed.
    legacy_verified: Dict[int, Dict[str, Any]] = {}
    for trk_id, dec in dec_by_trk.items():
        if dec.get("lifecycle_state") not in {
            IdentityDecisionState.CONFIRMED.value,
            IdentityDecisionState.MANUALLY_ASSIGNED.value,
        }:
            continue
        pid = dec.get("assigned_player_id")
        if not pid or pid not in players_by_id:
            continue
        t_meta = trk_by_id.get(trk_id) or {}
        orig_tid = int(dec.get("track_id") or t_meta.get("original_track_id") or 0)
        if orig_tid > 0:
            legacy_verified[orig_tid] = {"state": "VERIFIED", "roster_player_id": pid, "canonical_identity_id": None,
                                         "display_player_number": None, "group": f"player:{pid}"}

    canonical_by_tid: Dict[int, Dict[str, Any]] = {}
    if lookup.available:
        for row in (lookup.content.get("tracklets") or {}).get(job_id, []):
            if row.get("canonical_identity_id"):
                canonical_by_tid[int(row["source_track_id"])] = {**row, "group": row["canonical_identity_id"]}
        resolved_by_tid = canonical_by_tid
    else:
        resolved_by_tid = legacy_verified

    # Chronological segments per resolved group (same job) for reappearance badges and gaps. Extents come from the
    # tracklet index when present, else from the canonical member details (Stage 9 genuine observations).
    member_extent: Dict[str, Dict[str, Any]] = {}
    for record in lookup.content.get("identities", []) if lookup.available else []:
        for detail in record.get("member_details", []):
            if detail["job_id"] == job_id:
                member_extent[detail["tracklet_id"]] = detail
    segments_by_group: Dict[str, List[Dict[str, Any]]] = {}
    for orig_tid, res in resolved_by_tid.items():
        if res["state"] not in ("VERIFIED", "PROVISIONAL"):
            continue
        trk_id = make_tracklet_id(orig_tid)
        t_meta = trk_by_id.get(trk_id) or {}
        dec = dec_by_trk.get(trk_id) or {}
        extent = member_extent.get(trk_id) or {}
        segments_by_group.setdefault(res["group"], []).append(
            {
                "tracklet_id": trk_id,
                "original_track_id": orig_tid,
                "first_frame": int(t_meta.get("first_frame") or dec.get("first_frame") or extent.get("first_frame") or 0),
                "last_frame": int(t_meta.get("last_frame") or dec.get("last_frame") or extent.get("last_frame") or 0),
                "first_timestamp_s": t_meta.get("first_timestamp_s", extent.get("first_genuine_seconds")),
                "last_timestamp_s": t_meta.get("last_timestamp_s", extent.get("last_genuine_seconds")),
            }
        )
    reappear_info_by_tid: Dict[int, Dict[str, Any]] = {}
    for segs in segments_by_group.values():
        ordered = sorted(segs, key=lambda s: (s["first_frame"], s["last_frame"], s["original_track_id"]))
        gaps = compute_chronological_segment_gaps(ordered, fps=fps)
        total_segs = len(ordered)
        for seg_idx, seg in enumerate(ordered):
            prev_gap = gaps[seg_idx - 1] if seg_idx > 0 and (seg_idx - 1) < len(gaps) else None
            reappear_info_by_tid[seg["original_track_id"]] = {
                "segment_index": seg_idx + 1,
                "segment_total": total_segs,
                "is_reappearance": seg_idx > 0 and prev_gap is not None and not prev_gap.get("overlaps"),
                "gap_seconds": prev_gap.get("gap_seconds") if prev_gap else None,
                "prev_track_id": prev_gap.get("from_track_id") if prev_gap else None,
            }

    tracks_overlay: Dict[str, Dict[str, Any]] = {}
    # Static candidate proposals fallback if reconciliation hasn't run
    cand_summary_path = out_dir / "identity" / "player_candidates" / "candidates_summary.json"
    static_cand_by_trk: Dict[str, Dict[str, Any]] = {}
    if cand_summary_path.is_file():
        try:
            cs = json.loads(cand_summary_path.read_text(encoding="utf-8"))
            static_cand_by_trk = {p["tracklet_id"]: p for p in cs.get("tracklet_proposals", [])}
        except Exception:
            static_cand_by_trk = {}

    all_tids: set[int] = set(resolved_by_tid.keys())
    for t in idx_data.get("tracklets", []):
        all_tids.add(int(t["original_track_id"]))
    for tid_str, dec in dec_by_trk.items():
        if dec.get("track_id"):
            all_tids.add(int(dec["track_id"]))
    if lookup.available:
        all_tids.update(int(r["source_track_id"]) for r in (lookup.content.get("tracklets") or {}).get(job_id, []))

    verified_players: set[str] = set()
    for orig_tid in sorted(all_tids):
        trk_id = make_tracklet_id(orig_tid)
        res = resolved_by_tid.get(orig_tid)
        state = res["state"] if res else "UNKNOWN"
        number = res.get("display_player_number") if res else None
        canonical_fields = {
            "canonical_identity_id": res.get("canonical_identity_id") if res else None,
            "display_player_number": number,
            "canonical_identity_state": state,
        }
        dec = dec_by_trk.get(trk_id) or {}
        reapp = reappear_info_by_tid.get(orig_tid, {})
        reapp_fields = {
            "segment_index": reapp.get("segment_index", 1),
            "segment_total": reapp.get("segment_total", 1),
            "is_reappearance": bool(reapp.get("is_reappearance", False)),
            "gap_seconds": reapp.get("gap_seconds"),
            "prev_track_id": reapp.get("prev_track_id"),
        }
        if state == "VERIFIED" and res.get("roster_player_id") in players_by_id:
            pid = str(res["roster_player_id"])
            plr = players_by_id[pid]
            team = teams_by_id.get(plr.team_id)
            jersey = f"#{plr.jersey_number}" if plr.jersey_number else ""
            verified_players.add(pid)
            tracks_overlay[str(orig_tid)] = {
                "status": "VERIFIED",
                "track_id": orig_tid,
                "tracklet_id": trk_id,
                "canonical_player_id": pid,
                "display_name": f"{plr.player_name} {jersey}".strip(),
                "player_name": plr.player_name,
                "jersey_number": plr.jersey_number,
                "team_name": team.team_name if team else plr.team_id,
                "review_action": dec.get("action") if dec.get("assigned_player_id") == pid else "identity_membership",
                **reapp_fields,
                **canonical_fields,
                "display_label": display_label("VERIFIED", number, player_name=plr.player_name,
                                               jersey_number=plr.jersey_number, track_id=orig_tid),
            }
            continue
        if state == "PROVISIONAL":
            tracks_overlay[str(orig_tid)] = {
                "status": "PROVISIONAL",
                "track_id": orig_tid,
                "tracklet_id": trk_id,
                "roster_verified": False,
                **reapp_fields,
                **canonical_fields,
                "display_label": display_label("PROVISIONAL", number, track_id=orig_tid),
            }
            continue
        if state == "AMBIGUOUS":
            record = lookup.by_cid.get(res.get("canonical_identity_id")) or {}
            tracks_overlay[str(orig_tid)] = {
                "status": "AMBIGUOUS",
                "track_id": orig_tid,
                "tracklet_id": trk_id,
                "roster_verified": False,
                "conflict_types": sorted({c["type"] for c in record.get("conflicts", [])}),
                **canonical_fields,
                "display_label": display_label("AMBIGUOUS", number, track_id=orig_tid),
            }
            continue

        # Check non-verified candidate suggestions (Reconciliation > Static reference candidates)
        rec_list = rec_cands_by_trk.get(trk_id, [])
        top_rec = rec_list[0] if rec_list else None
        if top_rec and top_rec.get("decision_state") not in {"REJECTED_ASSOCIATION", "INELIGIBLE_EVIDENCE"}:
            cr = top_rec.get("canonical_resolution") or {}
            cand_label = (
                top_rec.get("target_player_name")
                or cr.get("resolved_player_name")
                or (
                    f"{top_rec.get('target_tracklet_id')} ({top_rec.get('temporal_gap_seconds')}s)"
                    if top_rec.get("target_tracklet_id")
                    else None
                )
            )
            if cand_label:
                tracks_overlay[str(orig_tid)] = {
                    "status": "CANDIDATE",
                    "track_id": orig_tid,
                    "tracklet_id": trk_id,
                    "candidate_label": str(cand_label),
                    "candidate_player_id": top_rec.get("target_player_id") or cr.get("resolved_player_id"),
                    "candidate_similarity": top_rec.get("appearance_similarity"),
                    "candidate_type": top_rec.get("candidate_type"),
                    "canonical_identity_state": "UNKNOWN",
                }
                continue

        st_prop = (static_cand_by_trk.get(trk_id) or {}).get("candidates") or []
        if st_prop:
            c0 = st_prop[0]
            tracks_overlay[str(orig_tid)] = {
                "status": "CANDIDATE",
                "track_id": orig_tid,
                "tracklet_id": trk_id,
                "candidate_label": str(c0.get("candidate_player_name") or c0.get("candidate_player_id")),
                "candidate_player_id": c0.get("candidate_player_id"),
                "candidate_similarity": c0.get("appearance_similarity_mean"),
                "candidate_type": "STATIC_REFERENCE",
                "canonical_identity_state": "UNKNOWN",
            }
            continue

        tracks_overlay[str(orig_tid)] = {
            "status": "UNKNOWN",
            "track_id": orig_tid,
            "tracklet_id": trk_id,
            "canonical_identity_state": "UNKNOWN",
            "display_label": display_label("UNKNOWN", None, track_id=orig_tid),
        }

    # Revision digest reflects every change to verified mappings, candidates/reconciliation run, or Stage 9 data.
    # Canonical identity fields enter the digest only for tracks that have a canonical identity.
    tracks_basis: Dict[str, Dict[str, Any]] = {}
    for k, v in tracks_overlay.items():
        item = {"s": v.get("status"), "p": v.get("canonical_player_id") or v.get("candidate_label"),
                "g": v.get("gap_seconds")}
        if v.get("canonical_identity_id"):
            item.update(c=v["canonical_identity_id"], n=v.get("display_player_number"))
        tracks_basis[k] = item
    rev_basis = {
        "match_id": match_id,
        "job_id": job_id,
        "stage_9_sha256": artifact_hash(out_dir / "stage_9_final.parquet"),
        "reconciliation_run_id": rec_summary.get("reconciliation_run_id"),
        "tracks": tracks_basis,
    }
    rev_hash = hashlib.sha256(json.dumps(rev_basis, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]
    counts = {status: sum(1 for v in tracks_overlay.values() if v["status"] == status)
              for status in ("VERIFIED", "PROVISIONAL", "AMBIGUOUS")}

    return {
        "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "source_video_sha256": idx_data.get("source_video_sha256") or (video_meta.sha256 if video_meta else None),
        "reconciliation_run_id": rec_summary.get("reconciliation_run_id"),
        # D21 render provenance: the memory revision and health of the run the candidates came from.
        "reconciliation_memory_revision": rec_summary.get("memory_revision"),
        "reconciliation_run_health": rec_summary.get("run_health"),
        "identity_mapping_revision": rev_hash,
        "verified_tracklets_count": counts["VERIFIED"],
        "verified_players_count": len(verified_players),
        "provisional_tracklets_count": counts["PROVISIONAL"],
        "ambiguous_tracklets_count": counts["AMBIGUOUS"],
        "canonical_identities_count": len({v["canonical_identity_id"] for v in tracks_overlay.values()
                                            if v.get("canonical_identity_id")}),
        "canonical_projection": {**lookup.provenance(), "error": lookup.projection.get("error")},
        # Phase 7A: provenance of the single verified memory snapshot used for every candidate page.
        "memory_snapshot": _overlay_snapshot(rec_summary, lookup),
        "tracks": tracks_overlay,
    }


def _overlay_snapshot(rec_summary: Dict[str, Any], lookup: Any) -> Optional[Dict[str, Any]]:
    snap = rec_summary.get("memory_snapshot")
    if snap is None:
        return None
    revisions = [r for r in snap["candidate_canonical_revisions"] if r != "None"]
    if revisions and revisions != [str(lookup.revision)]:
        return {**snap, "status": "SOURCES_CHANGED_DURING_MAPPING", "overlay_canonical_revision": lookup.revision}
    return {**snap, "overlay_canonical_revision": lookup.revision}


def build_identity_workspace_summary(
    match_id: str,
    job_id: Optional[str] = None,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """Consolidated job-scoped summary covering Stage 9 tracklets, canonical players, reappearances, memory, and reconciliation."""
    st = store or get_local_store()
    if not job_id:
        from .workflow import resolve_latest_cv_job

        latest = resolve_latest_cv_job(match_id, store=st)
        job_id = latest["job_id"] if latest else None

    ws = build_canonical_player_mapping_workspace(match_id, job_id, store=st)
    s = ws.get("summary") or {}
    rec = ws.get("reconciliation_summary") or {}
    mem = ws.get("identity_memory") or {}
    return {
        "schema_version": CANONICAL_MAPPING_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": ws.get("job_id"),
        "source_video_sha256": ws.get("source_video_sha256"),
        "canonical_state": ws.get("canonical_state"),
        "initialized": ws.get("initialized", False),
        "evidence_available": ws.get("evidence_available", False),
        "evidence_status": ws.get("evidence_status", "NOT_INITIALIZED"),
        "total_stage9_tracklets": int(s.get("total_tracklets") or 0),
        "total_canonical_players": int(s.get("active_roster_players") or 0),
        "human_verified_canonical_identities": int(s.get("unique_verified_canonical_players") or 0),
        "verified_mapped_tracklets": int(s.get("verified_mapped_tracklets") or 0),
        "unassigned_tracklets": int(s.get("unassigned_tracklets") or 0),
        "candidate_associations_awaiting_review": int(s.get("candidate_available_tracklets") or 0),
        "multi_tracklet_players_count": int(s.get("multi_tracklet_players_count") or 0),
        "reappearance_associations_count": int(s.get("reappearance_associations_count") or 0),
        "reappearance_gaps_count": int(s.get("reappearance_gaps_count") or 0),
        "reappearance_15_20s_gaps_count": int(s.get("reappearance_15_20s_gaps_count") or 0),
        "rejected_associations_count": int(s.get("rejected_tracklets") or 0),
        "memory_health": mem.get("memory_health", "UNINITIALIZED"),
        "memory_revision": mem.get("memory_revision"),
        "reconciliation_status": rec.get("reconciliation_status", "NOT_RUN"),
        "reconciliation_run_id": rec.get("reconciliation_run_id"),
        "reconciliation_mode": rec.get("reconciliation_mode"),
        "last_reconciliation_at": rec.get("last_reconciliation_at"),
        "last_updated": ws.get("last_updated"),
        "canonical_identity_count": int(s.get("canonical_identity_count") or 0),
        "provisional_canonical_identities": int(s.get("provisional_canonical_identities") or 0),
        "verified_canonical_identities": int(s.get("verified_canonical_identities") or 0),
        "ambiguous_canonical_identities": int(s.get("ambiguous_canonical_identities") or 0),
        "canonical_projection_status": (ws.get("canonical_identities") or {}).get("projection_status"),
        "canonical_projection_revision": (ws.get("canonical_identities") or {}).get("projection_revision"),
    }

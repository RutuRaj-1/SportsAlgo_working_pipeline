"""Phases H & I: Human identity review lifecycle, audit trail & multi-tracklet association."""

from __future__ import annotations

import json
import os
import uuid
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.storage.local_store import (
    LocalStorageService,
    StorageConflictError,
    StorageNotFoundError,
    StorageValidationError,
    _utc_now,
    get_local_store,
)
from .roster_manager import RosterManager
from src.pipeline.image_artifacts import atomic_write
from .identity_lock import REVIEW_MEMORY_LOCK, identity_write_section

REVIEW_SCHEMA_VERSION = "1.0.0"


def _serialized_review(func):
    """Serialise a review write across threads (REVIEW_MEMORY_LOCK) and processes (match writer lock, R2).

    The idempotency check, both audit appends, the decisions.json read-modify-write and the memory refresh run
    inside one critical section. A crash between those writes is NOT rolled back (transactional projection
    recovery is D5, Phases 5-6); the append-only match audit remains authoritative and memory detects it.
    """
    @wraps(func)
    def wrapped(match_id, *args, **kwargs):
        st = kwargs.get("store") or get_local_store()
        with identity_write_section(st, match_id):
            return func(match_id, *args, **kwargs)
    return wrapped


class IdentityDecisionState(str, Enum):
    UNREVIEWED = "UNREVIEWED"
    CANDIDATE_AVAILABLE = "CANDIDATE_AVAILABLE"
    CONFIRMED = "CONFIRMED"
    REJECTED = "REJECTED"
    MANUALLY_ASSIGNED = "MANUALLY_ASSIGNED"
    UNKNOWN = "UNKNOWN"
    DEFERRED = "DEFERRED"


VALID_REVIEW_ACTIONS = {
    "confirm",
    "reject",
    "manual_assign",
    "mark_unknown",
    "unresolved",  # backward-compatible alias for mark_unknown
    "defer",
    "reassign",
}

PLAYER_ASSIGNING_ACTIONS = {"confirm", "manual_assign", "reassign"}


def _audit_jsonl_path(store: LocalStorageService, match_id: str) -> Path:
    r_dir = store.safe_resolve(Path("matches") / store.validate_identifier(match_id, "match_id") / "reviews")
    r_dir.mkdir(parents=True, exist_ok=True)
    return r_dir / "audit_history.jsonl"


def list_review_audit_history(
    match_id: str,
    *,
    job_id: Optional[str] = None,
    track_id: Optional[int] = None,
    append_order: bool = False,
    store: Optional[LocalStorageService] = None,
) -> List[Dict[str, Any]]:
    st = store or get_local_store()
    st.get_match(match_id)
    p = _audit_jsonl_path(st, match_id)
    if not p.is_file():
        return []
    events: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if job_id and rec.get("job_id") != job_id:
            continue
        if track_id is not None and int(rec.get("track_id", -1)) != int(track_id):
            continue
        events.append(rec)
    if not append_order:
        events.reverse()
        events.sort(key=lambda r: r.get("timestamp") or "", reverse=True)
    return events


def get_job_decision_state_map(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Dict[str, Any]]:
    st = store or get_local_store()
    out_dir = st.get_job_output_dir(match_id, job_id)
    dec_path = out_dir / "identity" / "review_results" / "decisions.json"
    if not dec_path.is_file():
        return {}
    data = json.loads(dec_path.read_text(encoding="utf-8"))
    return data.get("by_tracklet", {})


def get_player_tracklet_associations(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Return confirmed/manually-assigned tracklets grouped cleanly per roster player_id."""
    st = store or get_local_store()
    by_trk = get_job_decision_state_map(match_id, job_id, store=st)
    idx_path = st.get_job_output_dir(match_id, job_id) / "identity" / "tracklets_index.json"
    trk_lookup: Dict[str, Dict[str, Any]] = {}
    if idx_path.is_file():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        trk_lookup = {t["tracklet_id"]: t for t in idx_data.get("tracklets", [])}

    roster = RosterManager(st).read_roster(match_id)
    teams_by_id = {t.team_id: t.team_name for t in roster.teams}
    players_by_id = {p.player_id: p for p in roster.players}

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for trk_id, dec in sorted(by_trk.items()):
        if dec.get("lifecycle_state") not in {
            IdentityDecisionState.CONFIRMED.value,
            IdentityDecisionState.MANUALLY_ASSIGNED.value,
        }:
            continue
        pid = dec.get("assigned_player_id")
        if not pid:
            continue
        t_meta = trk_lookup.get(trk_id, {})
        emb_prov = t_meta.get("embedding_provenance") or {}
        plr = players_by_id.get(pid)
        team_id = plr.team_id if plr else dec.get("assigned_team_id")
        action = str(dec.get("action") or "").strip().lower()
        canonical_source = (
            "HUMAN_CONFIRMED"
            if action == "confirm"
            else "HUMAN_REASSIGNED"
            if action == "reassign"
            else "MANUALLY_ASSIGNED"
        )
        warnings: List[str] = []
        app_status = str(emb_prov.get("appearance_status") or "UNKNOWN")
        if app_status not in {"STRONG", "UNKNOWN"}:
            warnings.append(f"Appearance quality: {app_status}")
        if emb_prov.get("visibility_mask_all_zero_warning"):
            warnings.append("ALL_ZERO_UNAVAILABLE")

        grouped.setdefault(pid, []).append(
            {
                "tracklet_id": trk_id,
                "original_track_id": dec.get("track_id"),
                "first_frame": t_meta.get("first_frame"),
                "last_frame": t_meta.get("last_frame"),
                "first_timestamp_s": t_meta.get("first_timestamp_s"),
                "last_timestamp_s": t_meta.get("last_timestamp_s"),
                "observed_duration_s": t_meta.get("observed_duration_s"),
                "genuine_observation_count": int(t_meta.get("genuine_observation_count") or 0),
                "appearance_status": app_status,
                "evidence_warnings": warnings,
                "lifecycle_state": dec.get("lifecycle_state"),
                "action": action,
                "canonical_source": canonical_source,
                "assigned_player_id": pid,
                "assigned_player_name": plr.player_name if plr else dec.get("assigned_player_name"),
                "assigned_team_id": team_id,
                "team_name": teams_by_id.get(team_id, team_id) if team_id else None,
                "review_id": dec.get("review_id"),
                "reviewer": dec.get("reviewer"),
                "timestamp": dec.get("timestamp"),
            }
        )
    for items in grouped.values():
        items.sort(key=lambda it: (int(it.get("first_frame") or 0), int(it.get("original_track_id") or 0), str(it.get("tracklet_id") or "")))
    return grouped


@_serialized_review
def submit_identity_decision(
    match_id: str,
    *,
    job_id: str,
    track_id: int,
    action: str,
    player_id: Optional[str] = None,
    candidate_id: Optional[str] = None,
    reviewer: str = "Analyst",
    notes: Optional[str] = None,
    acknowledge_overlap: bool = False,
    idempotency_key: Optional[str] = None,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """
    Validate and record an operator identity review decision with non-destructive audit history.
    Enforces:
      - Roster-player constraint on confirm / manual_assign / reassign (no arbitrary names).
      - Rejected candidate cannot silently become confirmed.
      - Reassigning an already confirmed identity requires explicit action='reassign'.
      - Simultaneous frame-overlapping tracklets for the same player raise conflict unless acknowledged.
    """
    st = store or get_local_store()
    st.get_match(match_id)
    st.get_job(job_id, match_id=match_id)
    if idempotency_key:
        request = [job_id, track_id, action.strip().lower(), player_id, candidate_id, reviewer, notes, acknowledge_overlap]
        for event in list_review_audit_history(match_id, store=st):
            if event.get("idempotency_key") == idempotency_key:
                if event.get("idempotency_request") != request:
                    raise StorageConflictError("Review idempotency key was used for another request.")
                from .player_memory import refresh_player_memory
                return {**event, "identity_memory": refresh_player_memory(st, match_id, job_id, review_id=event["review_id"])}

    norm_action = action.strip().lower()
    if norm_action not in VALID_REVIEW_ACTIONS:
        raise StorageValidationError(
            f"Unsupported review action '{action}'. Must be one of: {sorted(VALID_REVIEW_ACTIONS)}"
        )

    out_dir = st.get_job_output_dir(match_id, job_id)
    identity_dir = out_dir / "identity"
    idx_path = identity_dir / "tracklets_index.json"
    if not idx_path.is_file():
        raise StorageNotFoundError(
            f"Tracklet index not initialized for match '{match_id}' job '{job_id}'."
        )
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    tracklet = next(
        (t for t in idx_data.get("tracklets", []) if int(t["original_track_id"]) == int(track_id)),
        None,
    )
    if not tracklet:
        raise StorageNotFoundError(f"Track #{track_id} does not exist in job '{job_id}'.")

    trk_id = tracklet["tracklet_id"]
    cand_path = identity_dir / "player_candidates" / f"{trk_id}.json"
    cand_data = json.loads(cand_path.read_text(encoding="utf-8")) if cand_path.is_file() else {"candidates": []}

    rev_dir = identity_dir / "review_results"
    rev_dir.mkdir(parents=True, exist_ok=True)
    dec_path = rev_dir / "decisions.json"
    dec_store = json.loads(dec_path.read_text(encoding="utf-8")) if dec_path.is_file() else {"by_tracklet": {}}
    by_tracklet: Dict[str, Dict[str, Any]] = dec_store.get("by_tracklet", {})
    prev_dec = by_tracklet.get(trk_id)
    rejected_cands: List[str] = list((prev_dec or {}).get("rejected_candidate_ids", []))
    rejected_players: List[str] = list((prev_dec or {}).get("rejected_player_ids", []))

    prev_state = (prev_dec or {}).get("lifecycle_state")
    already_assigned = prev_state in {
        IdentityDecisionState.CONFIRMED.value,
        IdentityDecisionState.MANUALLY_ASSIGNED.value,
    }

    if already_assigned and norm_action in {"confirm", "manual_assign"}:
        raise StorageConflictError(
            f"Tracklet {trk_id} already has {prev_state} identity "
            f"({prev_dec.get('assigned_player_name')}). Use action='reassign' to change an existing assignment."
        )

    def _resolve_candidate(cid: str) -> Optional[Dict[str, Any]]:
        local_match = next(
            (c for c in cand_data.get("candidates", []) if c["candidate_id"] == cid),
            None,
        )
        if local_match is not None:
            return local_match
        try:
            from .reconciliation import ShadowReconciliationService

            detail = ShadowReconciliationService(match_id, store=st).get_reconciliation_candidate_detail(job_id, cid)
            rc = detail.get("candidate")
            if rc and rc.get("source_tracklet_id") == trk_id:
                return {
                    **rc,
                    "candidate_player_id": rc.get("target_player_id"),
                    "candidate_player_name": rc.get("target_player_name"),
                    "appearance_similarity_mean": rc.get("appearance_similarity", 0.0),
                }
        except (StorageNotFoundError, StorageConflictError, StorageValidationError):
            return None
        return None

    matched_cand: Optional[Dict[str, Any]] = None
    target_player = None
    overlap_conflicts: List[Dict[str, Any]] = []
    rejected_player_id = None

    if norm_action in PLAYER_ASSIGNING_ACTIONS:
        # Resolve candidate if provided
        if candidate_id:
            matched_cand = _resolve_candidate(candidate_id)
            if not matched_cand:
                raise StorageNotFoundError(f"Candidate '{candidate_id}' not found for tracklet '{trk_id}'.")

        resolved_player_id = player_id or (matched_cand.get("candidate_player_id") if matched_cand else None)
        if not resolved_player_id:
            raise StorageValidationError(
                f"Action '{norm_action}' requires an existing roster player_id (or valid candidate_id)."
            )

        roster_mgr = RosterManager(st)
        target_player = roster_mgr.get_player(match_id, resolved_player_id)
        if target_player.status != "active":
            raise StorageValidationError(
                f"Cannot assign archived player '{target_player.player_id}' ({target_player.player_name})."
            )

        # Prevent rejected candidate or cannot-link blocked player from silently becoming confirmed/assigned
        if norm_action in {"confirm", "manual_assign"}:
            if candidate_id and candidate_id in rejected_cands:
                raise StorageConflictError(
                    f"Candidate '{candidate_id}' was previously rejected for {trk_id}. "
                    "Use explicit 'reassign' if overriding prior rejection."
                )
            if resolved_player_id in rejected_players:
                raise StorageConflictError(
                    f"Player '{target_player.player_name}' was previously rejected for {trk_id}. "
                    "Use explicit 'reassign' if overriding prior rejection."
                )

        # Check simultaneous temporal overlap with other tracklets already assigned to target_player
        trk_by_id = {t["tracklet_id"]: t for t in idx_data.get("tracklets", [])}
        for other_trk_id, other_dec in by_tracklet.items():
            if other_trk_id == trk_id:
                continue
            if other_dec.get("lifecycle_state") not in {
                IdentityDecisionState.CONFIRMED.value,
                IdentityDecisionState.MANUALLY_ASSIGNED.value,
            }:
                continue
            if other_dec.get("assigned_player_id") != target_player.player_id:
                continue
            other_meta = trk_by_id.get(other_trk_id)
            if not other_meta:
                continue
            s = max(int(tracklet["first_frame"]), int(other_meta["first_frame"]))
            e = min(int(tracklet["last_frame"]), int(other_meta["last_frame"]))
            if e >= s:
                overlap_conflicts.append(
                    {
                        "conflicting_tracklet_id": other_trk_id,
                        "conflicting_track_id": other_meta["original_track_id"],
                        "overlap_start_frame": s,
                        "overlap_end_frame": e,
                        "overlap_frames": int(e - s + 1),
                    }
                )

        if overlap_conflicts and not acknowledge_overlap:
            c0 = overlap_conflicts[0]
            raise StorageConflictError(
                f"Temporal overlap conflict: {trk_id} (frames {tracklet['first_frame']}–{tracklet['last_frame']}) "
                f"overlaps {c0['overlap_frames']} frame(s) with {c0['conflicting_tracklet_id']} already assigned "
                f"to {target_player.player_name}."
            )

    if norm_action == "reject":
        if candidate_id:
            matched_cand = _resolve_candidate(candidate_id)
            if matched_cand and candidate_id not in rejected_cands:
                rejected_cands.append(candidate_id)
        rejected_player_id = (matched_cand or {}).get("candidate_player_id") or player_id
        if rejected_player_id and rejected_player_id not in rejected_players:
            rejected_players.append(rejected_player_id)

    # Determine resulting lifecycle state
    if norm_action == "confirm":
        new_state = IdentityDecisionState.CONFIRMED.value
    elif norm_action == "manual_assign":
        new_state = IdentityDecisionState.MANUALLY_ASSIGNED.value
    elif norm_action == "reassign":
        new_state = IdentityDecisionState.CONFIRMED.value if matched_cand else IdentityDecisionState.MANUALLY_ASSIGNED.value
    elif norm_action == "reject":
        new_state = IdentityDecisionState.REJECTED.value
    elif norm_action in {"mark_unknown", "unresolved"}:
        new_state = IdentityDecisionState.UNKNOWN.value
    else:
        new_state = IdentityDecisionState.DEFERRED.value

    # Persist backward-compatible active record in matches/<MATCH_ID>/reviews/
    rev_action_compat = (
        "confirm"
        if norm_action == "confirm"
        else "manual_assign"
        if norm_action in {"manual_assign", "reassign"}
        else "reject"
        if norm_action == "reject"
        else "unresolved"
    )
    saved_rec = st.save_review(
        match_id,
        track_id=int(track_id),
        action=rev_action_compat,
        candidate_id=candidate_id,
        assigned_player_id=target_player.player_id if target_player else None,
        assigned_player_name=target_player.player_name if target_player else None,
        confidence=float(matched_cand.get("appearance_similarity_mean", 0.0)) if matched_cand else 0.0,
        reviewer=reviewer,
        notes=notes,
    )

    now_ts = _utc_now()
    evidence_snapshot = {
        "tracklet_id": trk_id,
        "appearance_status": tracklet["embedding_provenance"]["appearance_status"],
        "valid_embedding_count": tracklet["embedding_provenance"]["valid_embedding_count"],
        "embedding_coverage_ratio": tracklet["embedding_provenance"]["embedding_coverage_ratio"],
        "crop_ids": [c["crop_id"] for c in tracklet.get("crops", [])],
        "candidate_snapshot": matched_cand,
        "temporal_overlap_conflicts": overlap_conflicts,
    }

    audit_entry = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "review_id": saved_rec.review_id,
        "match_id": match_id,
        "job_id": job_id,
        "tracklet_id": trk_id,
        "track_id": int(track_id),
        "action": norm_action,
        "lifecycle_state": new_state,
        "previous_decision_id": prev_dec.get("review_id") if prev_dec else None,
        "previous_lifecycle_state": prev_state,
        "previous_player_id": prev_dec.get("assigned_player_id") if prev_dec else None,
        "previous_player_name": prev_dec.get("assigned_player_name") if prev_dec else None,
        "assigned_player_id": target_player.player_id if target_player else None,
        "assigned_player_name": target_player.player_name if target_player else None,
        "assigned_team_id": target_player.team_id if target_player else None,
        "candidate_id": candidate_id,
        "rejected_player_id": rejected_player_id,
        "reviewer": reviewer,
        "notes": notes,
        "timestamp": now_ts,
        "evidence_snapshot": evidence_snapshot,
        "rejected_candidate_ids": rejected_cands,
        "rejected_player_ids": rejected_players,
        "temporal_conflict_warning": bool(overlap_conflicts),
    }
    if idempotency_key:
        audit_entry.update(idempotency_key=idempotency_key, idempotency_request=request)

    # Append to non-destructive immutable audit logs (both match-level and job-level)
    for log_path in (_audit_jsonl_path(st, match_id), rev_dir / "audit_history.jsonl"):
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(audit_entry) + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    # Update active decision state map for this job
    state_entry = audit_entry
    by_tracklet[trk_id] = state_entry
    dec_store = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "updated_at": now_ts,
        "by_tracklet": by_tracklet,
    }
    atomic_write(dec_path, json.dumps(dec_store, indent=2).encode())

    from .player_memory import refresh_player_memory
    return {**state_entry, "identity_memory": refresh_player_memory(st, match_id, job_id, review_id=saved_rec.review_id)}


# ---------------------------------------------------------------------------------------------------------------
# Phase 5 / D5: decisions.json is a derived projection of the authoritative match audit
# ---------------------------------------------------------------------------------------------------------------
def _decision_projection_status(existing: Optional[bytes], expected: Optional[Dict[str, Any]]) -> str:
    if expected is None:
        return "ORPHAN_PROJECTION_WITHOUT_HISTORY" if existing is not None else "ABSENT"
    if existing is None:
        return "MISSING"
    try:
        parsed = json.loads(existing)
    except ValueError:
        return "UNREADABLE_PROJECTION"
    return "CONSISTENT" if parsed == expected else "DIVERGENT"


def project_decisions_from_audit_rows(rows: List[Dict[str, Any]], match_id: str) -> Dict[str, Dict[str, Any]]:
    """Replay schema-1 review rows in append order exactly as ``submit_identity_decision`` writes decisions.json:
    one entry per tracklet (latest row wins, first-seen key order kept), ``updated_at`` = last applied row."""
    by_job: Dict[str, Dict[str, Any]] = {}
    seen: set = set()
    for row in rows:
        if str(row.get("schema_version", "1.0.0")).split(".")[0] != "1":
            continue
        review_id = row.get("review_id")
        if review_id in seen or row.get("match_id") != match_id or not row.get("job_id") or not row.get("tracklet_id"):
            continue
        seen.add(review_id)
        job = by_job.setdefault(row["job_id"], {"schema_version": REVIEW_SCHEMA_VERSION, "match_id": match_id,
                                                "job_id": row["job_id"], "updated_at": None, "by_tracklet": {}})
        job["by_tracklet"][row["tracklet_id"]] = row
        job["updated_at"] = row.get("timestamp")
    return by_job


def _read_audit_lines(raw: bytes) -> Dict[str, Any]:
    lines = raw.split(b"\n")
    rows, raw_lines, unreadable = [], [], []
    incomplete = False
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
            raw_lines.append(line)
        except ValueError as exc:
            if number == len(lines) and not raw.endswith(b"\n"):
                incomplete = True
            else:
                unreadable.append({"line": number, "error": f"{type(exc).__name__}: {exc}"[:200]})
    return {"rows": rows, "raw_lines": raw_lines, "unreadable": unreadable, "incomplete_trailing_line": incomplete}


def rebuild_decisions_from_audit(
    match_id: str,
    *,
    job_id: Optional[str] = None,
    repair: bool = False,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, Any]:
    """Verify (and with ``repair=True`` rebuild) each job's decisions.json from the authoritative match audit.

    Statuses per job: CONSISTENT, MISSING, DIVERGENT, UNREADABLE_PROJECTION, ORPHAN_PROJECTION_WITHOUT_HISTORY (a
    projection with no supporting audit rows: reported, never deleted) and the job-level audit mirror state
    (CONSISTENT, LAGGING, DIVERGENT, MISSING). Repair rewrites only MISSING/DIVERGENT/UNREADABLE projections and
    appends the missing suffix of a LAGGING mirror, under the identity writer lock after re-reading the audit.
    A malformed non-trailing audit line makes the history CORRUPT_AUTHORITATIVE_HISTORY and nothing is written. The
    match audit itself is never modified; an incomplete trailing line (an uncommitted append) is reported and ignored.
    """
    import hashlib
    from time import perf_counter

    start = perf_counter()
    st = store or get_local_store()
    st.get_match(match_id)
    clean = st.validate_identifier(match_id, "match_id")
    audit_path = st.safe_resolve(Path("matches") / clean / "reviews" / "audit_history.jsonl")

    def inspect() -> Dict[str, Any]:
        raw = audit_path.read_bytes() if audit_path.is_file() else b""
        parsed = _read_audit_lines(raw)
        report: Dict[str, Any] = {
            "match_id": match_id, "audit_sha256": hashlib.sha256(raw).hexdigest(), "audit_rows": len(parsed["rows"]),
            "incomplete_trailing_line": parsed["incomplete_trailing_line"], "unreadable_lines": parsed["unreadable"],
            "jobs": {}, "_raw": raw, "_parsed": parsed,
        }
        if parsed["unreadable"]:
            report["status"] = "CORRUPT_AUTHORITATIVE_HISTORY"
            return report
        projected = project_decisions_from_audit_rows(parsed["rows"], match_id)
        report["_projected"] = projected
        known_jobs = {job["job_id"] for job in st.list_match_jobs(match_id)}
        candidates = set(projected) | {j for j in known_jobs if (
            st.get_job_output_dir(match_id, j) / "identity" / "review_results" / "decisions.json").is_file()}
        for jid in sorted(candidates):
            if job_id and jid != job_id:
                continue
            if jid not in known_jobs:
                report["jobs"][jid] = {"status": "JOB_NOT_FOUND", "mirror_status": None}
                continue
            rev_dir = st.get_job_output_dir(match_id, jid) / "identity" / "review_results"
            dec_path, mirror_path = rev_dir / "decisions.json", rev_dir / "audit_history.jsonl"
            existing = dec_path.read_bytes() if dec_path.is_file() else None
            expected = projected.get(jid)
            entry = {"status": _decision_projection_status(existing, expected),
                     "tracklets": len((expected or {}).get("by_tracklet", {}))}
            job_lines = [line for line, row in zip(parsed["raw_lines"], parsed["rows"])
                         if row.get("job_id") == jid and str(row.get("schema_version", "1.0.0")).startswith("1")]
            mirror = [line for line in (mirror_path.read_bytes().split(b"\n") if mirror_path.is_file() else [])
                      if line.strip()]
            if not job_lines:
                entry["mirror_status"] = "NOT_APPLICABLE"
            elif not mirror_path.is_file():
                entry["mirror_status"] = "MISSING"
            elif mirror == job_lines:
                entry["mirror_status"] = "CONSISTENT"
            elif len(mirror) < len(job_lines) and mirror == job_lines[:len(mirror)]:
                entry["mirror_status"] = "LAGGING"
            else:
                entry["mirror_status"] = "DIVERGENT"
            entry["_mirror_suffix"] = job_lines[len(mirror):] if entry["mirror_status"] in ("LAGGING", "MISSING") else []
            report["jobs"][jid] = entry
        needs = [j for j, e in report["jobs"].items()
                 if e["status"] in ("MISSING", "DIVERGENT", "UNREADABLE_PROJECTION")
                 or e.get("mirror_status") in ("LAGGING", "MISSING")]
        report["status"] = "EMPTY" if not parsed["rows"] and not report["jobs"] else (
            "DIVERGENCE_DETECTED" if needs else "CONSISTENT")
        report["_needs"] = needs
        return report

    report = inspect()
    repaired: List[str] = []
    if repair and report.get("_needs"):
        with identity_write_section(st, match_id):
            report = inspect()  # re-read under the lock: never repair from a stale view
            for jid in report.get("_needs", []):
                entry = report["jobs"][jid]
                rev_dir = st.get_job_output_dir(match_id, jid) / "identity" / "review_results"
                rev_dir.mkdir(parents=True, exist_ok=True)
                if entry["status"] in ("MISSING", "DIVERGENT", "UNREADABLE_PROJECTION"):
                    atomic_write(rev_dir / "decisions.json",
                                 json.dumps(report["_projected"][jid], indent=2).encode())
                    entry["repaired"] = True
                if entry["_mirror_suffix"]:
                    with open(rev_dir / "audit_history.jsonl", "ab") as fh:
                        fh.write(b"".join(line + b"\n" for line in entry["_mirror_suffix"]))
                        fh.flush()
                        os.fsync(fh.fileno())
                    entry["mirror_repaired_rows"] = len(entry["_mirror_suffix"])
                repaired.append(jid)
            if repaired:
                report["status"] = "REPAIRED"
    for key in ("_raw", "_parsed", "_projected", "_needs"):
        report.pop(key, None)
    for entry in report["jobs"].values():
        entry.pop("_mirror_suffix", None)
    report["repaired_jobs"] = repaired
    report["seconds"] = perf_counter() - start
    return report

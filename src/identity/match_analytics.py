"""Phase 9B: read-only match analytics, tracklet identity inspection, revision-pinned exports and run diagnostics.

Everything here is side-effect free (one request-scoped ``read_snapshot``; nothing is generated, published or
cached across requests). It aggregates artifacts that already exist:

* Stage 9 observation index (``load_job_observations``) and the job media clock (D20);
* the verified evidence manifest (``TimelineContext.evidence``);
* the verified proposal run (machine, non-authoritative: groups, relationships, per-tracklet unresolved reasons);
* the canonical projection (``canonical_lookup``; human-authorised identities) and the append-only audit log;
* the disposition journal and group-review batch journals (review-session state, non-authoritative);
* ``diagnostics/tracking_metrics.json`` written by the CV pipeline (stage timings, peak GPU memory).

Semantics that must never be blurred (they are repeated in every response):

* Machine coverage (tracklets inside proposal groups) and human coverage (tracklets in canonical identities) are
  reported separately with their own denominators. A group count or an identity count is not a player count.
* Potential machine consolidation = sum over groups of (size - 1) for non-overlapping groups. It is hypothetical:
  it is not a confirmed reduction and not recognition accuracy.
* Reappearance gaps are genuine-observation gaps (first genuine of the later tracklet minus last genuine of the
  earlier one) bucketed with the evaluation strata (``evaluation.GAP_BUCKET_SPECS``). Candidate relationships,
  machine-selected links and human-reviewed identity gaps are separate series; no series is a success count.
* Similarities are UNCALIBRATED; real-match recognition accuracy is NOT_MEASURED.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from src.storage.local_store import (LocalStorageService, StorageError, StorageNotFoundError,
                                     StorageValidationError)

SCHEMA_VERSION = "1.0.0"
EXPORT_SCHEMA_VERSION = "1.0.0"
BENCHMARK_SCHEMA_VERSION = "1.0.0"
NOT_MEASURED = "NOT_MEASURED"
MAX_EXPORT_PAGE = 5000
DEFAULT_EXPORT_PAGE = 1000
LONG_GAP_LIMIT = 200

UNSUPPORTED_ANALYTICS = {
    "distance_travelled": "UNAVAILABLE: no camera calibration, homography or pitch model.",
    "speed": "UNAVAILABLE: image-space motion is not physical speed.",
    "pitch_heatmap": "UNAVAILABLE: image coordinates are not calibrated pitch coordinates.",
    "playing_time": "UNAVAILABLE: camera-visible (observed) duration is not playing time.",
    "possession": "UNAVAILABLE: no ball tracking or possession model.",
    "passing": "UNAVAILABLE: no event detection.",
    "expected_goals": "UNAVAILABLE: no event or shot model.",
    "formation": "UNAVAILABLE: no tactical model or calibrated positions.",
}

LIMITATIONS = [
    "Real-match recognition accuracy is NOT_MEASURED; no regression test validates recognition quality.",
    "Similarity scores are uncalibrated (MatchCalibrator NOT_CALIBRATED) and are not probabilities.",
    "Machine proposal groups are non-authoritative suggestions (shadow mode); only human review events are "
    "authoritative.",
    "Neither the number of proposal groups nor the number of canonical identities is the number of players.",
    "A 'not observed' gap means the tracker did not see the player; it does not mean the player left the pitch.",
    "Observed (camera-visible) duration is not playing time; coordinates are image pixels.",
]


# ---------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[Any, Optional[str]]:
    try:
        return fn(*args, **kwargs), None
    except (StorageError, OSError, ValueError, KeyError) as exc:
        return None, f"{type(exc).__name__}: {exc}"[:300]


def _pct(numerator: Optional[int], denominator: Optional[int]) -> Dict[str, Any]:
    """A ratio with its denominator; undefined (null) when the denominator is zero or unknown."""
    if numerator is None or not denominator:
        return {"value": None, "numerator": numerator, "denominator": denominator,
                "status": "UNDEFINED_EMPTY_DENOMINATOR" if denominator == 0 else "UNAVAILABLE"}
    return {"value": round(100.0 * numerator / denominator, 2), "numerator": numerator, "denominator": denominator,
            "status": "OK"}


def gap_buckets() -> List[Dict[str, Any]]:
    """The evaluation reappearance strata (half-open [low, high) seconds; the first bucket excludes 0)."""
    from .evaluation import GAP_BUCKET_SPECS

    return [{"bucket_id": b, "label": label, "low_seconds": low, "high_seconds": high,
             "boundary": ("(0, 2)" if b == "0_to_2_seconds" else
                          f"[{low:g}, {high:g})" if high is not None else f"[{low:g}, +inf)")}
            for b, label, low, high, _ in GAP_BUCKET_SPECS]


def _bucket_series(gaps: Iterable[Optional[float]]) -> Dict[str, Any]:
    from .evaluation import classify_gap_bucket

    counts = {b["bucket_id"]: 0 for b in gap_buckets()}
    excluded = 0
    total = 0
    for gap in gaps:
        total += 1
        bucket = classify_gap_bucket(gap)
        if bucket is None:
            excluded += 1
        else:
            counts[bucket] += 1
    return {"counts": counts, "count": total - excluded, "excluded_non_positive_or_missing": excluded}


def _scope(store: LocalStorageService, match_id: str, job_id: Optional[str],
           proposal_run_id: Optional[str]) -> Dict[str, Any]:
    """Resolve the job and proposal run exactly as the overview does, and load the shared read inputs once."""
    from .canonical_store import canonical_jobs, canonical_lookup
    from .grouping import GroupingProposalService
    from .identity_timelines import TimelineContext
    from .match_overview import _latest_job, latest_workflow_run_id, select_proposal_run

    store.get_match(match_id)
    eligible = canonical_jobs(store, match_id)
    if job_id is not None:
        store.get_job(job_id, match_id=match_id)
        if job_id not in eligible:
            raise StorageNotFoundError(f"Job '{job_id}' is not a completed CV job with Stage 9 output.")
    job = job_id or _latest_job(store, match_id)
    if job is None:
        raise StorageNotFoundError("NO_COMPLETED_CV_JOB: this match has no completed CV job with Stage 9 output.")
    service = GroupingProposalService(match_id, store=store)
    runs, runs_error = _safe(service.list_runs, job)
    runs = runs or []
    chosen = select_proposal_run(runs, latest_workflow_run_id(store, match_id, job), proposal_run_id)
    if proposal_run_id and not any(r["proposal_run_id"] == proposal_run_id for r in runs):
        raise StorageNotFoundError(f"Proposal run '{proposal_run_id}' does not belong to job '{job}'.")
    loaded, run_error = (service.load_run(chosen), None) if chosen else (None, None)
    freshness = service.freshness(chosen, loaded["manifest"]) if loaded else None
    tctx = TimelineContext(store, match_id)
    index = tctx.observations(job)
    evidence, ev_stale, ev_problem = tctx.evidence(job)
    lookup = canonical_lookup(store, match_id)
    return {"match_id": match_id, "job_id": job, "service": service, "runs": runs, "runs_error": runs_error,
            "proposal_run_id": chosen, "run": loaded, "run_error": run_error, "run_freshness": freshness,
            "tctx": tctx, "index": index, "evidence": evidence, "evidence_stale": ev_stale,
            "evidence_problem": ev_problem, "lookup": lookup}


def _file_sha(store: LocalStorageService, rel: str) -> str:
    path = store.safe_resolve(rel)
    return _sha(path.read_bytes()) if path.is_file() else _sha(b"")


def _source_fingerprint(store: LocalStorageService, sc: Dict[str, Any]) -> Dict[str, Any]:
    """Everything a revision-pinned export depends on. Two pages with the same fingerprint come from the same
    authoritative and machine state; a different fingerprint means the source changed during the export."""
    from .group_review import read_dispositions

    match_id = sc["match_id"]
    run = sc["run"]
    parts = {
        "match_id": match_id, "job_id": sc["job_id"],
        "stage_9_sha256": sc["index"].stage_9_sha256,
        "source_video_sha256": sc["index"].source_video_sha256,
        "canonical_revision": sc["lookup"].revision,
        "audit_history_sha256": _file_sha(store, f"matches/{match_id}/reviews/audit_history.jsonl"),
        "dispositions_sha256": read_dispositions(store, match_id)["sha256"],
        "proposal_run_id": sc["proposal_run_id"],
        "proposal_content_sha256": run["manifest"].get("content_sha256") if run else None,
        "proposal_run_freshness": (sc["run_freshness"] or {}).get("status"),
        "evidence_status_sha256": _sha(json.dumps({k: v.get("evidence_status") for k, v in sc["evidence"].items()},
                                                  sort_keys=True).encode()),
        "evidence_stale": sc["evidence_stale"],
    }
    return {**parts, "source_fingerprint": _sha(json.dumps(parts, sort_keys=True, default=str).encode())}


def _media_clock(sc: Dict[str, Any]) -> Dict[str, Any]:
    from .identity_timelines import _clock_block

    block = _clock_block(sc["index"])
    return {"status": block["status"], "verified": block["verified"], "note": block["note"]}


def _tracklet_seconds(sc: Dict[str, Any], tracklet_id: str) -> Tuple[Optional[float], Optional[float]]:
    """(first genuine seconds, last genuine seconds) of one tracklet on the job media clock."""
    obs = sc["index"].tracklets.get(tracklet_id)
    clock = sc["index"].clock
    if obs is None or obs.genuine_frames is None or obs.genuine_frames.size == 0 or clock is None:
        return None, None
    return (round(float(clock.seconds(int(obs.genuine_frames[0]))), 6),
            round(float(clock.seconds(int(obs.genuine_frames[-1]))), 6))


def _job_identities(sc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Active canonical identities with at least one member in the selected job."""
    job = sc["job_id"]
    return [r for r in (sc["lookup"].content or {}).get("identities", [])
            if any(m["job_id"] == job for m in r["members"])]


def _identity_gaps(sc: Dict[str, Any], record: Dict[str, Any]) -> List[Dict[str, Any]]:
    from .identity_timelines import _gaps, tracklet_timeline

    job = sc["job_id"]
    appearances = [tracklet_timeline(sc["tctx"], job, m["tracklet_id"], max_intervals=0)
                   for m in record["members"] if m["job_id"] == job]
    return _gaps(appearances, {job: sc["index"].clock})


# ---------------------------------------------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------------------------------------------
def match_analytics(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                    proposal_run_id: Optional[str] = None) -> Dict[str, Any]:
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _match_analytics(store, match_id, job_id=job_id, proposal_run_id=proposal_run_id)


def _match_analytics(store: LocalStorageService, match_id: str, *, job_id: Optional[str],
                     proposal_run_id: Optional[str]) -> Dict[str, Any]:
    from .group_review import list_batches, read_dispositions, review_queue

    sc = _scope(store, match_id, job_id, proposal_run_id)
    job, index, lookup = sc["job_id"], sc["index"], sc["lookup"]
    total = len(index.tracklets)
    ev_counts: Dict[str, int] = {}
    for tid in index.tracklets:
        status = (sc["evidence"].get(tid) or {}).get("evidence_status") or (
            sc["evidence_problem"] or "NOT_IN_EVIDENCE_MANIFEST")
        ev_counts[status] = ev_counts.get(status, 0) + 1
    evidence_available = bool(sc["evidence"])
    eligible = ev_counts.get("READY", 0) if evidence_available else None

    # Machine proposals (non-authoritative)
    content = (sc["run"] or {}).get("content") or {}
    groups = content.get("groups", [])
    membership: Dict[str, int] = {}
    for g in groups:
        for m in g["members"]:
            if m["job_id"] == job:
                membership[m["tracklet_id"]] = membership.get(m["tracklet_id"], 0) + 1
    overlapping = sorted(t for t, n in membership.items() if n > 1)
    in_groups = set(membership)
    unresolved_rows = content.get("unresolved", [])
    unresolved_reason = {r["tracklet_id"]: r.get("reason") for r in unresolved_rows if r.get("job_id") == job}
    group_sizes: Dict[int, int] = {}
    for g in groups:
        group_sizes[g["member_count"]] = group_sizes.get(g["member_count"], 0) + 1
    run_stale = (sc["run_freshness"] or {}).get("status") not in (None, "CURRENT")

    # Canonical (human-authorised)
    identities = _job_identities(sc)
    job_rows = (lookup.content.get("tracklets") or {}).get(job, []) if lookup.content else []
    associated = {r["tracklet_id"] for r in job_rows if r.get("canonical_identity_id")}
    state_counts: Dict[str, int] = {}
    for r in identities:
        state_counts[r["state"]] = state_counts.get(r["state"], 0) + 1
    membership_dist: Dict[int, int] = {}
    for r in identities:
        n = sum(1 for m in r["members"] if m["job_id"] == job)
        membership_dist[n] = membership_dist.get(n, 0) + 1
    open_issues = [i for i in (lookup.content or {}).get("issues", []) if str(i.get("status", "OPEN")).upper() == "OPEN"]
    conflicted = [r for r in identities if r.get("conflicts")]

    # Cross-tab: machine x canonical (each tracklet counted once; the four cells sum to the total)
    cross = {"MACHINE_GROUPED_AND_CANONICAL": 0, "MACHINE_GROUPED_ONLY": 0, "CANONICAL_ONLY": 0, "NEITHER": 0}
    for tid in index.tracklets:
        key = ("MACHINE_GROUPED_AND_CANONICAL" if tid in in_groups and tid in associated else
               "MACHINE_GROUPED_ONLY" if tid in in_groups else "CANONICAL_ONLY" if tid in associated else "NEITHER")
        cross[key] += 1

    # Reappearance series (genuine gaps only; never mixed with full-extent gaps)
    relationships = [r for r in content.get("relationships", [])
                     if str(r.get("earlier", "")).startswith(job + "/")]
    human_gaps: List[Dict[str, Any]] = []
    for r in identities:
        for g in _identity_gaps(sc, r):
            if g["gap_kind"] == "NOT_OBSERVED":
                human_gaps.append({**g, "canonical_identity_id": r["canonical_identity_id"],
                                   "display_player_number": r["display_player_number"], "state": r["state"]})
    long_rows: List[Dict[str, Any]] = []
    for rel in relationships:
        gap = rel.get("genuine_gap_seconds")
        if isinstance(gap, (int, float)) and gap >= 15:
            earlier = str(rel["earlier"]).split("/", 1)[-1]
            later = str(rel["later"]).split("/", 1)[-1]
            long_rows.append({"relationship_class": "MACHINE_SELECTED_LINK" if rel.get("decision") == "SELECTED"
                              else "CANDIDATE_RELATIONSHIP", "relationship_id": rel.get("relationship_id"),
                              "earlier_tracklet_id": earlier, "later_tracklet_id": later,
                              "earlier_last_genuine_seconds": _tracklet_seconds(sc, earlier)[1],
                              "later_first_genuine_seconds": _tracklet_seconds(sc, later)[0],
                              "genuine_gap_seconds": gap, "decision": rel.get("decision"),
                              "appearance_similarity": rel.get("appearance_similarity"),
                              "reasons": rel.get("reasons", [])})
    for g in human_gaps:
        if (g.get("genuine_gap_seconds") or 0) >= 15:
            long_rows.append({"relationship_class": "HUMAN_REVIEWED_IDENTITY_GAP", "relationship_id": None,
                              "canonical_identity_id": g["canonical_identity_id"],
                              "display_player_number": g["display_player_number"],
                              "earlier_tracklet_id": g["from_tracklet_id"], "later_tracklet_id": g["to_tracklet_id"],
                              "earlier_last_genuine_seconds": g["from_last_genuine_seconds"],
                              "later_first_genuine_seconds": g["to_first_genuine_seconds"],
                              "genuine_gap_seconds": g["genuine_gap_seconds"], "decision": "HUMAN_LINKED",
                              "appearance_similarity": None, "reasons": []})
    long_rows.sort(key=lambda r: (-(r["genuine_gap_seconds"] or 0), r["earlier_tracklet_id"], r["later_tracklet_id"]))

    # Review state (non-authoritative session state) and batches
    queue, queue_error = _safe(review_queue, store, match_id, sc["proposal_run_id"]) if sc["proposal_run_id"] else (None, None)
    journal = read_dispositions(store, match_id)
    by_action: Dict[str, int] = {}
    for rec in journal["records"]:
        if rec.get("job_id") == job:
            by_action[rec.get("action", "UNKNOWN")] = by_action.get(rec.get("action", "UNKNOWN"), 0) + 1
    batches = list_batches(store, match_id, job_id=job)
    batch_status: Dict[str, int] = {}
    for b in batches:
        batch_status[b.get("batch_status") or "UNKNOWN"] = batch_status.get(b.get("batch_status") or "UNKNOWN", 0) + 1

    # Consolidation
    potential = None if overlapping else sum(max(0, g["member_count"] - 1) for g in groups)
    reviewable = [r for r in identities if r["state"] in ("PROVISIONAL", "VERIFIED")]
    reviewed = sum(max(0, sum(1 for m in r["members"] if m["job_id"] == job) - 1) for r in reviewable)

    stage = _stage_durations(store, match_id, job)
    machine_unresolved = ((content.get("summary") or {}).get("unresolved_tracklets", len(unresolved_reason))
                          if content else None)
    return {
        "schema_version": SCHEMA_VERSION, "match_id": match_id, "job_id": job,
        "proposal_run_id": sc["proposal_run_id"],
        "proposal_run": ({"proposal_run_id": sc["proposal_run_id"], "mode": content.get("mode"),
                          "profile": (content.get("config") or {}).get("profile"),
                          "freshness": sc["run_freshness"], "authoritative": False,
                          "experimental": "MULTICUE" in str((content.get("config") or {}).get("profile") or "").upper()
                          or "multicue" in content}
                         if content else None),
        "canonical_revision": lookup.revision, "canonical_projection_status": lookup.status,
        "media_clock": _media_clock(sc), "provenance": _source_fingerprint(store, sc),
        "counts": {
            "source_tracklets": {"value": total, "definition": "Stage 9 tracklets of the job (original tracker IDs; "
                                                               "never renumbered)."},
            "evidence_eligible": {"value": eligible, "definition": "Tracklets with READY verified appearance evidence."},
            "evidence_ineligible": {"value": (total - eligible) if eligible is not None else None,
                                    "definition": "Source tracklets without READY evidence (any other status)."},
            "proposal_groups": {"value": len(groups) if content else None,
                                "definition": "Machine proposal groups in the selected run (non-authoritative)."},
            "tracklets_in_proposals": {"value": len(in_groups) if content else None,
                                       "definition": "Distinct tracklets inside at least one proposal group."},
            "machine_unresolved": {"value": machine_unresolved,
                                   "definition": "Tracklets the run left outside every group (with a reason code)."},
            "active_canonical_identities": {"value": len(identities),
                                            "definition": "Human-authorised canonical identities with a member in "
                                                          "this job (PROVISIONAL, VERIFIED or AMBIGUOUS)."},
            "canonically_associated_tracklets": {"value": len(associated),
                                                 "definition": "Tracklets that belong to a canonical identity."},
            "canonically_unresolved_tracklets": {"value": total - len(associated),
                                                 "definition": "Tracklets without a canonical identity (not a "
                                                               "count of different people)."},
            "machine_coverage": {**_pct(len(in_groups) if content else None, total),
                                 "definition": "tracklets_in_proposals / source_tracklets (automatic, unreviewed)."},
            "machine_coverage_of_eligible": {**_pct(len(in_groups) if content else None, eligible),
                                             "definition": "tracklets_in_proposals / evidence_eligible."},
            "canonical_coverage": {**_pct(len(associated), total),
                                   "definition": "canonically_associated_tracklets / source_tracklets "
                                                 "(human-confirmed)."},
            "pending_group_reviews": {"value": (queue or {}).get("pending_groups"),
                                      "definition": "Groups of the selected run that still need a review decision."},
            "open_conflicts": {"value": len(conflicted), "definition": "Identities with an open conflict "
                                                                       "(AMBIGUOUS; never auto-resolved)."},
            "active_cannot_links": {"value": len((lookup.content or {}).get("active_cannot_links", [])),
                                    "definition": "Explicit DIFFERENT_PERSON constraints in force."},
            "open_quality_issues": {"value": len(open_issues),
                                    "definition": "Open canonical review issues (e.g. RI1) in the projection."},
        },
        "distributions": {
            "resolution": {"rows": [{"key": k, "count": v} for k, v in cross.items()], "total": total,
                           "definition": "Each source tracklet counted once: machine grouping (selected run) x "
                                         "canonical association. Cells sum to source_tracklets."},
            "evidence_status": {"rows": [{"key": k, "count": v} for k, v in sorted(ev_counts.items())],
                                "total": total, "stale": sc["evidence_stale"], "problem": sc["evidence_problem"]},
            "proposal_group_size": {"rows": [{"key": str(k), "count": v} for k, v in sorted(group_sizes.items())],
                                    "total_groups": len(groups), "overlapping_tracklets": overlapping},
            "canonical_membership": {"rows": [{"key": str(k), "count": v} for k, v in sorted(membership_dist.items())],
                                     "total_identities": len(identities),
                                     "identities_by_state": dict(sorted(state_counts.items()))},
            "reappearance_gaps": {
                "buckets": gap_buckets(),
                "gap_definition": "genuine gap = first genuine observation of the later tracklet - last genuine "
                                  "observation of the earlier tracklet, on the job media clock. Full-extent "
                                  "(synthetic-inclusive) gaps are not used.",
                "series": {
                    "candidate_relationships": {**_bucket_series(r.get("genuine_gap_seconds") for r in relationships),
                                                "definition": "Every relationship the run considered (any decision). "
                                                              "A candidate is not a re-identification."},
                    "machine_selected_links": {**_bucket_series(r.get("genuine_gap_seconds") for r in relationships
                                                                if r.get("decision") == "SELECTED"),
                                               "definition": "Relationships the run selected into groups "
                                                             "(non-authoritative)."},
                    "human_reviewed_identity_gaps": {**_bucket_series(g["genuine_gap_seconds"] for g in human_gaps),
                                                     "definition": "NOT_OBSERVED gaps between consecutive members of "
                                                                   "human-authorised identities."},
                    "independently_evaluated": {"status": NOT_MEASURED,
                                                "definition": "Requires a FROZEN ground-truth evaluation run "
                                                              "(Evaluation page); not computed here."},
                },
            },
            "review_states": {"rows": [{"key": k, "count": v} for k, v in
                                       sorted(((queue or {}).get("review_state_counts") or {}).items())],
                              "error": queue_error, "authoritative": False},
            "dispositions": {"rows": [{"key": k, "count": v} for k, v in sorted(by_action.items())],
                             "journal_status": journal["status"], "authoritative": False,
                             "definition": "Review-session dispositions (exclude, reject, defer, ...). They never "
                                           "change identity membership."},
            "review_batches": {"rows": [{"key": k, "count": v} for k, v in sorted(batch_status.items())]},
            "stage_durations": stage,
            "unresolved_reasons": {"rows": [{"key": k, "count": v} for k, v in
                                            sorted(_count(unresolved_reason.values()).items())],
                                   "total": machine_unresolved, "source": "PROPOSAL_RUN" if content else None,
                                   "definition": "Machine reason codes from the selected proposal run."},
        },
        "consolidation": {
            "original_stage9_tracking_ids": total,
            "machine_proposal_groups": len(groups) if content else None,
            "tracklets_in_machine_groups": len(in_groups) if content else None,
            "potential_machine_consolidation": {
                "value": potential if content else None,
                "status": ("NO_PROPOSAL_RUN" if not content else
                           "NOT_COMPUTED_OVERLAPPING_GROUPS" if overlapping else
                           "HYPOTHETICAL_STALE_RUN" if run_stale else "HYPOTHETICAL"),
                "formula": "sum over proposal groups of (group_size - 1); groups must not overlap",
                "note": "Hypothetical: what accepting every machine group would merge. Not a confirmed reduction "
                        "and not recognition accuracy.",
            },
            "reviewed_consolidation": {
                "value": reviewed,
                "formula": "sum over PROVISIONAL and VERIFIED identities of (members in this job - 1)",
                "excluded_ambiguous_identities": state_counts.get("AMBIGUOUS", 0),
                "scope": f"job {job}; canonical revision {lookup.revision}",
            },
            "remaining_identity_units_after_review": total - reviewed,
            "remaining_identity_units_note": "Tracklets left after merging human-reviewed identities. This is not "
                                             "the number of football players.",
            "unresolved_tracklets": total - len(associated),
            "independently_established_player_count": "NOT_KNOWN",
        },
        "long_gap_relationships": {"total": len(long_rows), "rows": long_rows[:LONG_GAP_LIMIT],
                                   "truncated": len(long_rows) > LONG_GAP_LIMIT,
                                   "definition": "Relationships and reviewed identity gaps of at least 15 s "
                                                 "(15-20, 20-30 and >30 s strata)."},
        "unsupported_metrics": UNSUPPORTED_ANALYTICS,
        "recognition_accuracy": NOT_MEASURED,
        "limitations": LIMITATIONS,
    }


def _count(values: Iterable[Optional[str]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        key = v or "UNKNOWN"
        out[key] = out.get(key, 0) + 1
    return out


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def _stage_durations(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    """Recorded stage timings only: the CV pipeline's own per-stage timer and identity job wall-clock spans."""
    rows: List[Dict[str, Any]] = []
    metrics, err = _safe(store.get_job_tracking_metrics, match_id, job_id)
    execution = (metrics or {}).get("execution") or {}
    for stage, seconds in (execution.get("stage_timings_sec") or {}).items():
        rows.append({"key": stage, "seconds": seconds, "source": "CV_PIPELINE_STAGE_TIMER"})
    from . import generation_jobs

    jobs, jerr = _safe(generation_jobs.list_jobs, store, match_id)
    for j in jobs or []:
        cfg = j.get("configuration") or {}
        if cfg.get("job_id") not in (job_id, None) and cfg.get("source_job_id") not in (job_id, None):
            continue
        start, end = _parse_ts(j.get("started_at")), _parse_ts(j.get("completed_at"))
        if start and end and j.get("status") == "completed":
            rows.append({"key": f"{j.get('job_type')}:{j.get('identity_job_id') or j.get('job_id')}",
                         "seconds": round((end - start).total_seconds(), 3), "source": "IDENTITY_JOB_WALL_CLOCK"})
    return {"rows": rows, "cv_total_seconds": execution.get("total_duration_sec"),
            "peak_vram_mb": execution.get("peak_vram_mb"), "errors": [e for e in (err, jerr) if e],
            "definition": "Only recorded timings are shown; nothing is estimated."}


# ---------------------------------------------------------------------------------------------------------------
# Tracklet identity inspector
# ---------------------------------------------------------------------------------------------------------------
def inspect_tracklet(store: LocalStorageService, match_id: str, job_id: str, tracklet: str, *,
                     proposal_run_id: Optional[str] = None) -> Dict[str, Any]:
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _inspect_tracklet(store, match_id, job_id, tracklet, proposal_run_id=proposal_run_id)


def _inspect_tracklet(store: LocalStorageService, match_id: str, job_id: str, tracklet: str, *,
                      proposal_run_id: Optional[str]) -> Dict[str, Any]:
    from .group_review import list_batches, read_dispositions
    from .identity_events import read_identity_events
    from .identity_timelines import _clock_block, playback_window, representative_evidence, tracklet_timeline
    from .roster_manager import RosterManager
    from .tracklet_layer import make_tracklet_id

    tid = make_tracklet_id(int(tracklet)) if str(tracklet).isdigit() else str(tracklet)
    store.validate_identifier(tid, "tracklet_id")
    sc = _scope(store, match_id, job_id, proposal_run_id)
    timeline = tracklet_timeline(sc["tctx"], job_id, tid, max_intervals=200)
    if timeline["observation_status"] == "NOT_IN_STAGE_9":
        raise StorageNotFoundError(f"Tracklet '{tid}' does not exist in job '{job_id}' (Stage 9).")
    findings: List[Dict[str, Any]] = []

    def finding(code: str, source: str, detail: Any = None) -> None:
        findings.append({"code": code, "source": source, "detail": detail})

    evidence = representative_evidence(sc["tctx"], match_id, job_id, tid, limit=6)
    if evidence["evidence_status"] != "READY":
        finding("NO_ELIGIBLE_APPEARANCE_EVIDENCE", "EVIDENCE_MANIFEST", evidence["evidence_status"])
    if evidence.get("stale"):
        finding("EVIDENCE_STALE", "EVIDENCE_MANIFEST")
    if timeline.get("observation_status") == "GENUINE_FLAG_UNAVAILABLE":
        finding("GENUINE_FLAG_UNAVAILABLE", "STAGE_9")

    # Lineage (as recorded on canonical members / identity events; never reconstructed here)
    lookup = sc["lookup"]
    resolution = lookup.resolution(job_id, tid) or {}
    record = lookup.identity_of(job_id, tid)
    lineage = None
    if record:
        lineage = next((m.get("lineage") for m in record["members"] if m["tracklet_id"] == tid
                        and m["job_id"] == job_id), None)
    events = [e for e in read_identity_events(store, match_id).events
              if (e.subject and e.subject.job_id == job_id and e.subject.tracklet_id == tid)
              or (e.object_tracklet and e.object_tracklet.job_id == job_id and e.object_tracklet.tracklet_id == tid)]
    if lineage is None:
        lineage = next((getattr(e.subject, "lineage", None) for e in events
                        if e.subject and e.subject.tracklet_id == tid), None)
        lineage = lineage.model_dump(mode="json") if hasattr(lineage, "model_dump") else lineage
    event_rows = [{"event_id": e.event_id, "event_type": e.event_type.value, "reviewer": e.reviewer,
                   "timestamp": e.timestamp, "subject_tracklet_id": e.subject.tracklet_id if e.subject else None,
                   "object_tracklet_id": e.object_tracklet.tracklet_id if e.object_tracklet else None,
                   "canonical_identity_id": e.canonical_identity_id, "roster_player_id": e.roster_player_id,
                   "revokes_event_id": e.revokes_event_id, "notes": e.notes} for e in events]
    revoked = set((lookup.content or {}).get("revoked_event_ids", []))
    for row in event_rows:
        row["revoked"] = row["event_id"] in revoked
        if row["event_type"] == "reject" and not row["revoked"]:
            finding("REJECTED_BY_REVIEWER", "AUDIT_LOG", row["event_id"])

    cannot_links = [c for c in (lookup.content or {}).get("active_cannot_links", [])
                    if any(t.get("job_id") == job_id and t.get("tracklet_id") == tid for t in c.get("tracklets", []))]
    for c in cannot_links:
        other = [t["tracklet_id"] for t in c["tracklets"] if t.get("tracklet_id") != tid]
        finding("CANNOT_LINK", "AUDIT_LOG", {"event_id": c.get("event_id"), "other_tracklets": other})

    # Machine proposal view
    content = (sc["run"] or {}).get("content") or {}
    groups = [g for g in content.get("groups", []) if any(m["tracklet_id"] == tid and m["job_id"] == job_id
                                                          for m in g["members"])]
    unresolved = next((u for u in content.get("unresolved", []) if u.get("tracklet_id") == tid
                       and u.get("job_id") == job_id), None)
    key = f"{job_id}/{tid}"
    rels = [r for r in content.get("relationships", []) if r.get("earlier") == key or r.get("later") == key]
    rels.sort(key=lambda r: (r.get("decision") != "SELECTED", -(r.get("appearance_similarity") or 0)))
    if content:
        if unresolved:
            finding(f"MACHINE_UNRESOLVED:{unresolved.get('reason')}", "PROPOSAL_RUN",
                    unresolved.get("relationship_decisions"))
        if not groups and not unresolved:
            finding("NOT_IN_PROPOSAL_RUN", "PROPOSAL_RUN")
        if (sc["run_freshness"] or {}).get("status") != "CURRENT":
            finding("PROPOSAL_RUN_STALE", "PROPOSAL_RUN", (sc["run_freshness"] or {}).get("changed_dependencies"))
    else:
        finding("NO_PROPOSAL_RUN", "PROPOSAL_RUN")
    issues = []
    for g in groups:
        for m in g["members"]:
            if m["tracklet_id"] == tid:
                issues.extend(m.get("review_issues") or [])
    for i in issues:
        finding("OPEN_REVIEW_ISSUE", "PROPOSAL_RUN", i)
    for i in (lookup.content or {}).get("issues", []):
        if any(t.get("tracklet_id") == tid for t in (i.get("tracklets") or [])) or i.get("tracklet_id") == tid:
            finding("CANONICAL_REVIEW_ISSUE", "CANONICAL_PROJECTION", i)

    # Review-session dispositions (non-authoritative)
    dispositions = [{k: r.get(k) for k in ("disposition_id", "action", "proposal_run_id", "proposal_label",
                                           "relationship_id", "reviewer", "recorded_at", "notes")}
                    for r in read_dispositions(store, match_id)["records"]
                    if r.get("job_id") == job_id and r.get("tracklet_id") == tid]
    for d in dispositions:
        finding(f"DISPOSITION:{d['action']}", "DISPOSITION_JOURNAL", d["disposition_id"])
    batches = [{k: b.get(k) for k in ("batch_id", "batch_status", "created_at", "stop_reason")}
               for b in list_batches(store, match_id, job_id=job_id)
               if tid in ((b.get("plan") or {}).get("selected_tracklet_ids") or [])
               or any(tid in (op.get("tracklets") or []) for op in b.get("operations", []) if isinstance(op, dict))]

    canonical = {"state": resolution.get("state", "UNKNOWN"),
                 "canonical_identity_id": resolution.get("canonical_identity_id"),
                 "display_player_number": resolution.get("display_player_number"),
                 "canonical_revision": lookup.revision, "identity": None}
    if record:
        players = {p.player_id: p for p in RosterManager(store).read_roster(match_id).players}
        player = players.get(record.get("roster_player_id"))
        canonical["identity"] = {
            "canonical_identity_id": record["canonical_identity_id"],
            "display_player_number": record["display_player_number"], "state": record["state"],
            "member_tracklet_ids": [m["tracklet_id"] for m in record["members"] if m["job_id"] == job_id],
            "member_count": len(record["members"]),
            "roster_binding": ({"player_id": player.player_id, "player_name": player.player_name,
                                "jersey_number": player.jersey_number, "team_id": player.team_id} if player else None),
            "conflicts": record.get("conflicts", []), "warnings": record.get("warnings", []),
        }
        finding("MEMBER_OF_CANONICAL_IDENTITY", "CANONICAL_PROJECTION",
                {"canonical_identity_id": record["canonical_identity_id"],
                 "display_player_number": record["display_player_number"], "state": record["state"]})
        if record.get("conflicts"):
            finding("IDENTITY_AMBIGUOUS", "CANONICAL_PROJECTION", sorted({c["type"] for c in record["conflicts"]}))
    elif content:
        finding("CANONICALLY_UNRESOLVED", "CANONICAL_PROJECTION")

    return {
        "schema_version": SCHEMA_VERSION, "match_id": match_id, "job_id": job_id, "tracklet_id": tid,
        "local_tracking": {"source_track_id": timeline.get("source_track_id"), "source_stage": "stage_9",
                           "note": "Local tracker IDs are job-scoped and never renumbered."},
        "lineage": lineage or {"lineage_available": False, "note": "No lineage recorded for this tracklet."},
        "timeline": timeline,
        "evidence": evidence,
        "proposal": {"proposal_run_id": sc["proposal_run_id"], "freshness": sc["run_freshness"],
                     "authoritative": False,
                     "groups": [{"proposal_group_id": g["proposal_group_id"], "proposal_label": g["proposal_label"],
                                 "status": g["status"], "kind": g["kind"], "member_count": g["member_count"],
                                 "role": next((m["role"] for m in g["members"] if m["tracklet_id"] == tid), None)}
                                for g in groups],
                     "unresolved": unresolved,
                     "relationships_total": len(rels),
                     "relationships": [{k: r.get(k) for k in ("relationship_id", "earlier", "later", "decision",
                                                              "reasons", "appearance_similarity", "margin",
                                                              "genuine_gap_seconds", "candidate_id", "candidate_rank",
                                                              "visibility_mask_status", "used_unmasked_fallback",
                                                              "retrieval_path")}
                                       | {"score_semantics": "UNCALIBRATED_SIMILARITY (not a probability)"}
                                       for r in rels[:50]]},
        "reconciliation_candidates_route": f"/api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/"
                                           f"candidates?tracklet_id={tid}",
        "canonical": canonical,
        "cannot_links": cannot_links,
        "review_events": event_rows,
        "dispositions": dispositions,
        "review_batches": batches,
        "findings": findings,
        "explanation_policy": "Findings list only reason codes recorded by the backend artifacts named in "
                              "'source'. When no finding explains a state, none is invented.",
        "media_clock": _clock_block(sc["index"]),
        "playback": playback_window(match_id, timeline),
    }


# ---------------------------------------------------------------------------------------------------------------
# Revision-pinned exports
# ---------------------------------------------------------------------------------------------------------------
_PATH_LIKE = re.compile(r"([A-Za-z]:[\\/])|(\\\\)|(/home/)|(/Users/)|(sportsalgo_local)", re.IGNORECASE)


def _clean(value: Any) -> Any:
    """Exports never carry filesystem paths: any string that looks like one is withheld."""
    if isinstance(value, str) and _PATH_LIKE.search(value):
        return "[withheld: filesystem path]"
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _ds_match_summary(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    analytics = _match_analytics(store, sc["match_id"], job_id=sc["job_id"], proposal_run_id=sc["proposal_run_id"])
    rows = []
    for key, item in analytics["counts"].items():
        rows.append({"section": "counts", "metric": key, "value": item.get("value"),
                     "numerator": item.get("numerator"), "denominator": item.get("denominator"),
                     "definition": item.get("definition")})
    cons = analytics["consolidation"]
    for key in ("original_stage9_tracking_ids", "machine_proposal_groups", "tracklets_in_machine_groups",
                "remaining_identity_units_after_review", "unresolved_tracklets", "independently_established_player_count"):
        rows.append({"section": "consolidation", "metric": key, "value": cons[key], "numerator": None,
                     "denominator": None, "definition": cons.get("remaining_identity_units_note")
                     if key == "remaining_identity_units_after_review" else None})
    for key in ("potential_machine_consolidation", "reviewed_consolidation"):
        rows.append({"section": "consolidation", "metric": key, "value": cons[key]["value"], "numerator": None,
                     "denominator": None, "definition": f"{cons[key]['formula']} ({cons[key].get('status', 'REVIEWED')})"})
    rows.append({"section": "evaluation", "metric": "real_match_recognition_accuracy", "value": NOT_MEASURED,
                 "numerator": None, "denominator": None, "definition": "Requires an independent FROZEN evaluation."})
    return rows


def _ds_canonical_identities(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .identity_timelines import _gaps, observation_metrics, tracklet_timeline
    from .roster_manager import RosterManager

    players = {p.player_id: p for p in RosterManager(store).read_roster(sc["match_id"]).players}
    rows = []
    for record in (sc["lookup"].content or {}).get("identities", []):
        if filters.get("canonical_identity_ids") and record["canonical_identity_id"] not in filters["canonical_identity_ids"]:
            continue
        members = [(m["job_id"], m["tracklet_id"]) for m in record["members"]]
        apps = [tracklet_timeline(sc["tctx"], j, t, max_intervals=0) for j, t in members]
        gaps = _gaps(apps, {j: sc["tctx"].observations(j).clock for j, _ in members})
        metrics = observation_metrics(sc["tctx"], members, apps, gaps)
        per_job = metrics["per_job"].get(sc["job_id"]) or {}
        player = players.get(record.get("roster_player_id"))
        rows.append({
            "canonical_identity_id": record["canonical_identity_id"],
            "display_player_number": record["display_player_number"],
            "display_label": f"P{record['display_player_number']}", "state": record["state"],
            "roster_verified": record["state"] == "VERIFIED" and bool(record.get("roster_player_id")),
            "roster_player_id": record.get("roster_player_id"),
            "roster_player_name": player.player_name if player else None,
            "roster_jersey_number": player.jersey_number if player else None,
            "member_tracklet_count": len(members),
            "member_tracklet_ids": ";".join(t for _, t in members),
            "jobs": ";".join(sorted({j for j, _ in members})),
            "genuine_observation_count": metrics["genuine_observation_count"],
            "first_genuine_seconds": metrics["first_genuine_seconds"],
            "last_genuine_seconds": metrics["last_genuine_seconds"],
            "appearance_interval_count": per_job.get("genuine_interval_count"),
            "tracklet_appearance_count": metrics["tracklet_appearance_count"],
            "reappearance_count": metrics["reappearance_count"],
            "observed_visible_seconds": metrics["genuine_visible_seconds"],
            "longest_unobserved_gap_seconds": metrics["longest_unobserved_gap_seconds"],
            "conflict_types": ";".join(sorted({c["type"] for c in record.get("conflicts", [])})),
            "warning_count": len(record.get("warnings", [])),
            "supporting_event_count": len(record.get("supporting_event_ids", [])),
            "allocating_event_id": record.get("allocating_event_id"),
            "media_clock_status": per_job.get("media_clock_status"),
        })
    return rows


def _ds_tracklet_mapping(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    job = sc["job_id"]
    content = (sc["run"] or {}).get("content") or {}
    group_of: Dict[str, Dict[str, Any]] = {}
    for g in content.get("groups", []):
        for m in g["members"]:
            if m["job_id"] == job:
                group_of.setdefault(m["tracklet_id"], g)
    unresolved = {u["tracklet_id"]: u.get("reason") for u in content.get("unresolved", []) if u.get("job_id") == job}
    clock = sc["index"].clock
    rows = []
    for tid in sorted(sc["index"].tracklets):
        obs = sc["index"].tracklets[tid]
        first, last = _tracklet_seconds(sc, tid)
        res = sc["lookup"].resolution(job, tid) or {}
        g = group_of.get(tid)
        rows.append({
            "job_id": job, "tracklet_id": tid, "source_track_id": obs.source_track_id,
            "first_frame": obs.first_frame, "last_frame": obs.last_frame,
            "first_extent_seconds": round(float(clock.seconds(obs.first_frame)), 6) if clock else None,
            "last_extent_seconds": round(float(clock.seconds(obs.last_frame)), 6) if clock else None,
            "first_genuine_seconds": first, "last_genuine_seconds": last,
            "genuine_observation_count": int(obs.genuine_frames.size) if obs.genuine_frames is not None else None,
            "synthetic_row_count": obs.synthetic_count,
            "evidence_status": (sc["evidence"].get(tid) or {}).get("evidence_status") or sc["evidence_problem"]
            or "NOT_IN_EVIDENCE_MANIFEST",
            "proposal_run_id": sc["proposal_run_id"],
            "proposal_group_label": g["proposal_label"] if g else None,
            "proposal_group_id": g["proposal_group_id"] if g else None,
            "proposal_group_status": g["status"] if g else None,
            "machine_unresolved_reason": unresolved.get(tid),
            "canonical_state": res.get("state", "UNKNOWN"),
            "canonical_identity_id": res.get("canonical_identity_id"),
            "display_player_number": res.get("display_player_number"),
            "roster_player_id": res.get("roster_player_id"),
        })
    return rows


def _ds_appearance_intervals(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .identity_timelines import tracklet_timeline

    start, end = filters.get("start_seconds"), filters.get("end_seconds")
    rows = []
    for record in (sc["lookup"].content or {}).get("identities", []):
        if filters.get("canonical_identity_ids") and record["canonical_identity_id"] not in filters["canonical_identity_ids"]:
            continue
        for m in record["members"]:
            tl = tracklet_timeline(sc["tctx"], m["job_id"], m["tracklet_id"], max_intervals=10 ** 9)
            for i, iv in enumerate(tl.get("genuine_intervals") or []):
                s, e = iv.get("start_seconds"), iv.get("end_seconds")
                if start is not None and (e is None or e < start):
                    continue
                if end is not None and (s is None or s > end):
                    continue
                rows.append({"canonical_identity_id": record["canonical_identity_id"],
                             "display_player_number": record["display_player_number"], "state": record["state"],
                             "job_id": m["job_id"], "tracklet_id": m["tracklet_id"], "interval_index": i,
                             "observation_kind": "GENUINE", "start_frame": iv.get("start_frame"),
                             "end_frame": iv.get("end_frame"), "start_seconds": s, "end_seconds": e,
                             "duration_seconds": iv.get("duration_seconds"),
                             "observation_count": iv.get("frame_count")})
    rows.sort(key=lambda r: (r["display_player_number"] or 0, r["start_seconds"] or 0, r["tracklet_id"]))
    return rows


def _ds_proposal_groups(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .group_review import list_batches, read_dispositions, group_review_state

    content = (sc["run"] or {}).get("content") or {}
    journal = read_dispositions(store, sc["match_id"])["records"]
    batches = list_batches(store, sc["match_id"], proposal_run_id=sc["proposal_run_id"]) if content else []
    stale = (sc["run_freshness"] or {}).get("status") != "CURRENT"
    rows = []
    for g in content.get("groups", []):
        state = group_review_state(g, sc["proposal_run_id"], journal, batches, sc["lookup"])
        rows.append({"proposal_run_id": sc["proposal_run_id"], "proposal_group_id": g["proposal_group_id"],
                     "proposal_label": g["proposal_label"], "kind": g["kind"], "machine_status": g["status"],
                     "effective_status": "STALE" if stale else g["status"], "member_count": g["member_count"],
                     "tracklet_ids": ";".join(m["tracklet_id"] for m in g["members"]),
                     "review_state": state.get("review_state"), "authoritative": False,
                     "review_flags": ";".join(str(f) for f in g.get("review_flags", []))})
    return rows


def _ds_proposal_relationships(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .evaluation import classify_gap_bucket

    content = (sc["run"] or {}).get("content") or {}
    rows = []
    for r in content.get("relationships", []):
        rows.append({"proposal_run_id": sc["proposal_run_id"], "relationship_id": r.get("relationship_id"),
                     "earlier_tracklet_id": str(r.get("earlier", "")).split("/", 1)[-1],
                     "later_tracklet_id": str(r.get("later", "")).split("/", 1)[-1],
                     "decision": r.get("decision"), "appearance_similarity": r.get("appearance_similarity"),
                     "margin": r.get("margin"), "genuine_gap_seconds": r.get("genuine_gap_seconds"),
                     "full_extent_gap_seconds": r.get("full_extent_gap_seconds"),
                     "genuine_gap_bucket": classify_gap_bucket(r.get("genuine_gap_seconds")),
                     "candidate_rank": r.get("candidate_rank"), "retrieval_path": r.get("retrieval_path"),
                     "visibility_mask_status": r.get("visibility_mask_status"),
                     "used_unmasked_fallback": r.get("used_unmasked_fallback"),
                     "reasons": " | ".join(str(x) for x in r.get("reasons", [])),
                     "score_semantics": "UNCALIBRATED_SIMILARITY (not a probability)"})
    return rows


def _ds_unresolved(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    return [r for r in _ds_tracklet_mapping(store, sc, filters) if not r["canonical_identity_id"]]


def _ds_review_history(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .group_review import list_batches, read_dispositions
    from .identity_events import read_identity_events

    revoked = set((sc["lookup"].content or {}).get("revoked_event_ids", []))
    rows: List[Dict[str, Any]] = []
    for e in read_identity_events(store, sc["match_id"]).events:
        rows.append({"record_kind": "IDENTITY_EVENT", "authoritative": True, "id": e.event_id,
                     "type": e.event_type.value, "job_id": e.job_id, "reviewer": e.reviewer,
                     "timestamp": e.timestamp,
                     "subject_tracklet_id": e.subject.tracklet_id if e.subject else None,
                     "object_tracklet_id": e.object_tracklet.tracklet_id if e.object_tracklet else None,
                     "canonical_identity_id": e.canonical_identity_id,
                     "other_canonical_identity_id": e.other_canonical_identity_id,
                     "roster_player_id": e.roster_player_id, "revokes_event_id": e.revokes_event_id,
                     "revoked": e.event_id in revoked, "acknowledge_conflict": e.acknowledge_conflict,
                     "notes": e.notes})
    for d in read_dispositions(store, sc["match_id"])["records"]:
        rows.append({"record_kind": "DISPOSITION", "authoritative": False, "id": d.get("disposition_id"),
                     "type": d.get("action"), "job_id": d.get("job_id"), "reviewer": d.get("reviewer"),
                     "timestamp": d.get("recorded_at"), "subject_tracklet_id": d.get("tracklet_id"),
                     "object_tracklet_id": None, "proposal_run_id": d.get("proposal_run_id"),
                     "proposal_label": d.get("proposal_label"), "relationship_id": d.get("relationship_id"),
                     "notes": d.get("notes")})
    for b in list_batches(store, sc["match_id"]):
        rows.append({"record_kind": "REVIEW_BATCH", "authoritative": False, "id": b.get("batch_id"),
                     "type": b.get("batch_status"), "job_id": b.get("job_id"), "reviewer": b.get("reviewer"),
                     "timestamp": b.get("created_at"), "operation_count": len(b.get("operations", [])),
                     "stop_reason": b.get("stop_reason"),
                     "event_ids": [op.get("event_id") for op in b.get("operations", []) if isinstance(op, dict)]})
    return rows


def _ds_stage_timings(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    st = _stage_durations(store, sc["match_id"], sc["job_id"])
    rows = [{"stage": r["key"], "seconds": r["seconds"], "source": r["source"]} for r in st["rows"]]
    rows.append({"stage": "cv_pipeline_total", "seconds": st["cv_total_seconds"], "source": "CV_PIPELINE_STAGE_TIMER"})
    rows.append({"stage": "peak_gpu_memory_mb", "seconds": None, "source": "CV_PIPELINE",
                 "value": st["peak_vram_mb"] if st["peak_vram_mb"] is not None else NOT_MEASURED})
    return rows


def _ds_video_outputs(store: LocalStorageService, sc: Dict[str, Any], filters: Dict[str, Any]) -> List[Dict]:
    from .match_overview import job_video_outputs

    data = job_video_outputs(store, sc["match_id"], sc["job_id"])
    rows = []
    for v in data["videos"]:
        rows.append({"render_id": v.get("render_id"), "mode": v.get("mode"), "created_at": v.get("created_at"),
                     "integrity_status": v.get("integrity_status"), "is_current": v.get("is_current"),
                     "freshness": (v.get("freshness") or {}).get("status"),
                     "changed_dependencies": ";".join((v.get("freshness") or {}).get("changed_dependencies") or []),
                     "proposal_run_id": v.get("proposal_run_id"), "canonical_revision": v.get("canonical_revision"),
                     "media_timing": (v.get("media_timing") or {}).get("timing"),
                     "duration_seconds": (v.get("output") or {}).get("duration_seconds"),
                     "frame_count": (v.get("output") or {}).get("frame_count"),
                     "bytes": (v.get("output") or {}).get("bytes"), "sha256": (v.get("output") or {}).get("sha256"),
                     "download_url": v.get("download_url"), "authoritative": False})
    return rows


EXPORT_DATASETS: Dict[str, Dict[str, Any]] = {
    "match_summary": {"build": _ds_match_summary, "formats": ["json", "csv"],
                      "description": "Match counts, coverage, consolidation and evaluation status."},
    "canonical_identities": {"build": _ds_canonical_identities, "formats": ["csv", "json"],
                             "description": "Canonical identity register (human-authorised identities)."},
    "tracklet_mapping": {"build": _ds_tracklet_mapping, "formats": ["csv", "json"],
                         "description": "Every Stage 9 tracklet with its machine group and canonical identity."},
    "appearance_intervals": {"build": _ds_appearance_intervals, "formats": ["csv", "json"],
                             "description": "Genuine appearance intervals of canonical identities (media clock)."},
    "proposal_groups": {"build": _ds_proposal_groups, "formats": ["csv", "json"],
                        "description": "Machine proposal groups of the selected run (non-authoritative)."},
    "proposal_relationships": {"build": _ds_proposal_relationships, "formats": ["csv", "json"],
                               "description": "Relationship decisions of the selected run (uncalibrated scores)."},
    "unresolved_tracklets": {"build": _ds_unresolved, "formats": ["csv"],
                             "description": "Tracklets without a canonical identity, with machine reason codes."},
    "review_history": {"build": _ds_review_history, "formats": ["json"],
                       "description": "Append-only identity events, dispositions and review batches."},
    "stage_timings": {"build": _ds_stage_timings, "formats": ["csv", "json"],
                      "description": "Recorded processing-stage timings."},
    "video_outputs": {"build": _ds_video_outputs, "formats": ["csv", "json"],
                      "description": "Registered annotated-video outputs (download through the API)."},
}


def export_catalog() -> Dict[str, Any]:
    return {"export_schema_version": EXPORT_SCHEMA_VERSION,
            "datasets": [{"dataset": k, "formats": v["formats"], "description": v["description"]}
                         for k, v in EXPORT_DATASETS.items()],
            "max_page_size": MAX_EXPORT_PAGE}


def export_dataset(store: LocalStorageService, match_id: str, dataset: str, *, job_id: Optional[str] = None,
                   proposal_run_id: Optional[str] = None, limit: int = DEFAULT_EXPORT_PAGE, offset: int = 0,
                   canonical_identity_ids: Optional[Sequence[str]] = None, start_seconds: Optional[float] = None,
                   end_seconds: Optional[float] = None) -> Dict[str, Any]:
    from .read_snapshot import read_snapshot

    if dataset not in EXPORT_DATASETS:
        raise StorageValidationError(f"Unknown export dataset '{dataset}'. Known: {sorted(EXPORT_DATASETS)}.")
    if not 1 <= int(limit) <= MAX_EXPORT_PAGE or int(offset) < 0:
        raise StorageValidationError(f"limit must be 1..{MAX_EXPORT_PAGE} and offset >= 0.")
    filters = {"canonical_identity_ids": list(canonical_identity_ids or []) or None,
               "start_seconds": start_seconds, "end_seconds": end_seconds}
    with read_snapshot():
        sc = _scope(store, match_id, job_id, proposal_run_id)
        records = EXPORT_DATASETS[dataset]["build"](store, sc, filters)
        provenance = _source_fingerprint(store, sc)
        content = (sc["run"] or {}).get("content") or {}
        page = [_clean(r) for r in records[offset: offset + limit]]
    selection = ("SELECTED_PLAYERS" if filters["canonical_identity_ids"] else
                 "SELECTED_TIME_INTERVAL" if start_seconds is not None or end_seconds is not None else "ALL_RECORDS")
    columns: List[str] = []
    for r in records:
        for k in r:
            if k not in columns:
                columns.append(k)
    return {
        "export_schema_version": EXPORT_SCHEMA_VERSION, "dataset": dataset, "generated_at": _utc_now(),
        "scope": {"match_id": match_id, "job_id": sc["job_id"], "proposal_run_id": sc["proposal_run_id"],
                  "canonical_revision": sc["lookup"].revision, "record_selection": selection,
                  "filters": {k: v for k, v in filters.items() if v is not None},
                  "revision_kind": "CURRENT" if (sc["run_freshness"] or {}).get("status") in (None, "CURRENT")
                  else "STALE_PROPOSAL_RUN"},
        "provenance": {
            **provenance,
            "proposal_algorithm_version": content.get("algorithm_version"),
            "proposal_profile": (content.get("config") or {}).get("profile"),
            "proposal_config_fingerprint": ((sc["run"] or {}).get("manifest") or {}).get("config_fingerprint"),
            "experimental_profile": "multicue" in content,
            "media_clock": _media_clock(sc),
            "recognition_evaluation": NOT_MEASURED,
            "calibration": "NOT_CALIBRATED (similarities are not probabilities)",
        },
        "limitations": LIMITATIONS,
        "columns": columns, "total": len(records), "limit": int(limit), "offset": int(offset), "records": page,
        "complete": offset + len(page) >= len(records),
        "pinning": "Every page carries provenance.source_fingerprint. A client must abort if it changes between "
                   "pages (the source changed); pages are never mixed across revisions.",
    }


# ---------------------------------------------------------------------------------------------------------------
# Phase 10 run diagnostics (benchmark snapshot from existing measurements)
# ---------------------------------------------------------------------------------------------------------------
def run_diagnostics(store: LocalStorageService, match_id: str, job_id: Optional[str] = None,
                    proposal_run_id: Optional[str] = None) -> Dict[str, Any]:
    """Benchmark-schema snapshot of one processed job. Every value comes from an existing artifact; anything not
    recorded is NOT_MEASURED (never estimated)."""
    from .read_snapshot import read_snapshot

    with read_snapshot():
        sc = _scope(store, match_id, job_id, proposal_run_id)
        meta = store.get_video_metadata(match_id)
        metrics, _ = _safe(store.get_job_tracking_metrics, match_id, sc["job_id"])
        metrics = metrics or {}
        execution = metrics.get("execution") or {}
        summary = metrics.get("summary") or {}
        detection = metrics.get("detection") or {}
        analytics = _match_analytics(store, match_id, job_id=sc["job_id"], proposal_run_id=sc["proposal_run_id"])
        content = (sc["run"] or {}).get("content") or {}
        run_summary = content.get("summary") or {}
        multicue = content.get("multicue") or {}
        from .match_overview import job_video_outputs

        videos, _ = _safe(job_video_outputs, store, match_id, sc["job_id"])

    def m(value: Any) -> Any:
        return NOT_MEASURED if value is None else value

    renders = [{"render_id": v.get("render_id"), "mode": v.get("mode"),
                "render_total_seconds": m((v.get("render_metrics") or {}).get("total_seconds")),
                "output_bytes": m((v.get("output") or {}).get("bytes")),
                "duration_seconds": m((v.get("output") or {}).get("duration_seconds"))}
               for v in (videos or {}).get("videos", [])]
    counts = analytics["counts"]
    return {
        "benchmark_schema_version": BENCHMARK_SCHEMA_VERSION, "generated_at": _utc_now(),
        "match_id": match_id, "job_id": sc["job_id"], "proposal_run_id": sc["proposal_run_id"],
        "source_video": {"duration_seconds": m(getattr(meta, "duration_s", None)),
                         "frame_count": m(getattr(meta, "frame_count", None)),
                         "width": m(getattr(meta, "width", None)), "height": m(getattr(meta, "height", None)),
                         "nominal_fps": m(getattr(meta, "fps", None)),
                         "sha256": getattr(meta, "sha256", None)},
        "media_clock": _media_clock(sc),
        "detection": {"total_detections": m(detection.get("total_detections") or detection.get("detection_count")),
                      "raw": detection or NOT_MEASURED},
        "tracking": {"stage9_tracklets": counts["source_tracklets"]["value"],
                     "final_track_count": m(summary.get("final_track_count")),
                     "synthetic_backfill_pct": m(summary.get("final_synthetic_backfill_pct"))},
        "evidence": {"eligible": m(counts["evidence_eligible"]["value"]),
                     "ineligible": m(counts["evidence_ineligible"]["value"])},
        "stage_timings_seconds": analytics["distributions"]["stage_durations"]["rows"],
        "cv_total_seconds": m(execution.get("total_duration_sec")),
        "reconciliation": {"candidate_relationships": m(run_summary.get("candidate_relationships")),
                           "selected_relationships": m(run_summary.get("selected_relationships")),
                           "relationship_decisions": run_summary.get("relationship_decisions") or NOT_MEASURED},
        "proposals": {"proposal_groups": m(counts["proposal_groups"]["value"]),
                      "machine_associated_tracklets": m(counts["tracklets_in_proposals"]["value"]),
                      "unresolved_by_reason": run_summary.get("unresolved_by_reason") or NOT_MEASURED},
        "historical_retrieval": ({"retrieval_paths": _count(r.get("retrieval_path") for r in content.get("relationships", [])),
                                  "summary": multicue.get("summary") if isinstance(multicue, dict) else None}
                                 if multicue else "NOT_APPLICABLE_PROFILE"),
        "renders": renders,
        "resources": {"peak_gpu_memory_mb": m(execution.get("peak_vram_mb")),
                      "peak_cpu_ram_mb": NOT_MEASURED,
                      "note": "The CV worker records peak GPU memory (torch.cuda.max_memory_allocated); CPU RAM is "
                              "not instrumented. Phase 10 must sample it externally."},
        "review": {"pending_group_reviews": m(counts["pending_group_reviews"]["value"]),
                   "active_canonical_identities": counts["active_canonical_identities"]["value"]},
        "frontend_responsiveness": NOT_MEASURED,
        "recognition_accuracy": NOT_MEASURED,
    }


__all__ = ["EXPORT_DATASETS", "export_catalog", "export_dataset", "gap_buckets", "inspect_tracklet",
           "match_analytics", "run_diagnostics"]

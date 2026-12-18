"""Phase 8C: match-level identity dashboard and video discovery (read-only).

Machine proposal coverage and canonical (human-authorised) association coverage are reported separately. A proposal
group count is never a player count, similarities are never probabilities, and recognition accuracy stays
NOT_MEASURED unless an independent frozen evaluation reports it.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from src.storage.local_store import LocalStorageService, StorageError, StorageNotFoundError

SCHEMA_VERSION = "1.0.0"


def _safe(fn, *args, **kwargs) -> Tuple[Any, Optional[str]]:
    try:
        return fn(*args, **kwargs), None
    except (StorageError, OSError, ValueError, KeyError) as exc:
        return None, f"{type(exc).__name__}: {exc}"[:300]


# ---------------------------------------------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------------------------------------------
def source_video_info(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    meta = store.get_video_metadata(match_id)
    path = store.get_match_video_abs_path(match_id)
    available = bool(path and path.is_file())
    if meta is None:
        return {"available": False, "reason": "NO_VIDEO_UPLOADED"}
    data = meta.model_dump(mode="json")
    return {"available": available, "url": f"/api/matches/{match_id}/source-video" if available else None,
            "original_filename": data.get("original_filename"), "sha256": data.get("sha256"),
            "fps": data.get("fps"), "frame_count": data.get("frame_count"), "duration_s": data.get("duration_s"),
            "width": data.get("width"), "height": data.get("height"), "file_size_bytes": data.get("file_size_bytes"),
            "byte_range_requests": True, "reason": None if available else "SOURCE_VIDEO_FILE_MISSING"}


def job_video_outputs(store: LocalStorageService, match_id: str, job_id: str, *, with_freshness: bool = True
                      ) -> Dict[str, Any]:
    """Registered outputs of one job with current/historical semantics. Freshness is computed once per distinct
    (mode, proposal run, render config) in this request, not once per output."""
    from .video_outputs import RenderRequest, _job_root, load_render, overlay_for_mode

    root = _job_root(store, match_id, job_id)
    rows: List[Dict[str, Any]] = []
    if root.is_dir():
        cache: Dict[str, Any] = {}
        for folder in sorted(root.iterdir()):
            if not (folder.is_dir() and folder.name.startswith("rv_") and (folder / "provenance.json").is_file()):
                continue
            p, err = _safe(load_render, store, match_id, job_id, folder.name)
            if p is None:
                rows.append({"render_id": folder.name, "integrity_status": "UNREADABLE", "error": err})
                continue
            deps = p["dependencies"]
            row = {k: p.get(k) for k in ("render_id", "mode", "created_at", "publication_status", "integrity_status")}
            row.update(proposal_run_id=deps.get("proposal_run_id"), canonical_revision=deps.get("canonical_revision"),
                       render_config=deps.get("render_config"),
                       output={k: p["output"].get(k) for k in ("codec", "width", "height", "frame_count",
                                                               "duration_seconds", "bytes", "sha256", "audio", "fps")},
                       # 9B (additive): provenance the comparison player needs to decide synchronisation honestly.
                       match_id=p.get("match_id"), job_id=p.get("job_id"),
                       source_video_sha256=deps.get("source_video_sha256"), stage_9_sha256=deps.get("stage_9_sha256"),
                       renderer_version=deps.get("renderer_version"),
                       media_timing=p.get("media_timing"),
                       render_metrics={k: (p.get("metrics") or {}).get(k) for k in ("render_seconds", "encode_seconds",
                                                                                     "total_seconds")},
                       download_url=f"/api/matches/{match_id}/jobs/{job_id}/videos/{p['render_id']}/download",
                       provenance_url=f"/api/matches/{match_id}/jobs/{job_id}/videos/{p['render_id']}")
            if with_freshness:
                key = json.dumps([p["mode"], deps.get("proposal_run_id"), deps.get("render_config")], sort_keys=True)
                if key not in cache:
                    request = RenderRequest(mode=p["mode"], proposal_run_id=deps.get("proposal_run_id"),
                                            **deps["render_config"])
                    cache[key] = _safe(overlay_for_mode, store, match_id, job_id, request)
                result, err = cache[key]
                if result is None:
                    row["freshness"] = {"status": "STALE", "changed_dependencies": ["UNRESOLVABLE"], "error": err}
                else:
                    current = result[1]
                    changed = sorted(k for k in set(deps) | set(current) if k != "proposal_run_freshness"
                                     and deps.get(k) != current.get(k))
                    if current.get("proposal_run_freshness") == "STALE":
                        changed.append("proposal_run_freshness")
                    row["freshness"] = {"status": "STALE" if changed else "CURRENT", "changed_dependencies": changed}
            rows.append(row)
    rows.sort(key=lambda r: (r.get("created_at") or "", r["render_id"]))
    current_by_slot: Dict[str, str] = {}
    for row in rows:
        if row.get("integrity_status") == "VERIFIED" and (row.get("freshness") or {}).get("status") == "CURRENT":
            current_by_slot[json.dumps([row["mode"], row.get("proposal_run_id")])] = row["render_id"]
    for row in rows:
        slot = json.dumps([row.get("mode"), row.get("proposal_run_id")])
        row["is_current"] = current_by_slot.get(slot) == row["render_id"]
        row["output_role"] = "CURRENT" if row["is_current"] else "HISTORICAL"
    modes = {}
    for mode in ("RAW", "PROPOSED", "CANONICAL"):
        of_mode = [r for r in rows if r.get("mode") == mode]
        current = [r["render_id"] for r in of_mode if r["is_current"]]
        modes[mode] = {"status": ("CURRENT" if current else "STALE_ONLY" if of_mode else "NOT_RENDERED")
                       if with_freshness else ("RENDERED" if of_mode else "NOT_RENDERED"),
                       "current_render_ids": current, "output_count": len(of_mode)}
    legacy = store.get_job_output_dir(match_id, job_id) / "annotated_overlay.mp4"
    from .canonical_store import load_job_observations

    obs, _ = _safe(load_job_observations, store, match_id, job_id)
    clock = (obs.clock_provenance or {}) if obs is not None else {}
    return {"job_id": job_id, "videos": rows, "modes": modes, "freshness_checked": with_freshness,
            # 9B (additive): the job's frame -> seconds clock and source identity, for source-vs-render comparison.
            "media_clock": {"status": clock.get("status") or "UNAVAILABLE",
                            "classification": clock.get("classification"),
                            "nominal_fps": clock.get("nominal_fps"),
                            "verified": bool(obs is not None and obs.clock is not None and obs.clock.verified)},
            "source_video_sha256": obs.source_video_sha256 if obs is not None else None,
            "stage_9_sha256": obs.stage_9_sha256 if obs is not None else None,
            "legacy_annotated_overlay": ({"available": True, "download_url":
                                          f"/api/matches/{match_id}/jobs/{job_id}/annotated-video/download",
                                          "note": "Legacy Phase 7A route (single overwrite-in-place file)."}
                                         if legacy.is_file() else {"available": False})}


def match_videos(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                 with_freshness: bool = True) -> Dict[str, Any]:
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _match_videos(store, match_id, job_id=job_id, with_freshness=with_freshness)


def _match_videos(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                  with_freshness: bool = True) -> Dict[str, Any]:
    from .canonical_store import canonical_jobs

    store.get_match(match_id)
    jobs = canonical_jobs(store, match_id)
    if job_id is not None:
        store.get_job(job_id, match_id=match_id)
        jobs = [job_id]
    return {"match_id": match_id, "source_video": source_video_info(store, match_id),
            "jobs": [job_video_outputs(store, match_id, j, with_freshness=with_freshness) for j in jobs],
            "note": "Only registered outputs are served (by render ID); new renders never overwrite earlier ones."}


# ---------------------------------------------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------------------------------------------
def _latest_job(store: LocalStorageService, match_id: str) -> Optional[str]:
    from .canonical_store import canonical_jobs

    eligible = set(canonical_jobs(store, match_id))
    jobs = [j for j in store.list_match_jobs(match_id) if j["job_id"] in eligible]
    jobs.sort(key=lambda j: (j.get("completed_at") or j.get("created_at") or "", j["job_id"]))
    return jobs[-1]["job_id"] if jobs else None


def select_proposal_run(runs: List[Dict[str, Any]], workflow_run_id: Optional[str],
                        requested: Optional[str]) -> Optional[str]:
    """The dashboard's proposal run: the requested one; else the latest workflow's run if CURRENT; else the latest
    CURRENT unassisted run (else the latest CURRENT run). Shared by the overview and the analytics (9B)."""
    if requested is not None:
        return requested
    current_runs = [r for r in runs if (r.get("freshness") or {}).get("status") == "CURRENT"]
    if workflow_run_id and workflow_run_id in {r["proposal_run_id"] for r in current_runs}:
        return workflow_run_id
    unassisted = [r for r in current_runs if r.get("mode") == "UNASSISTED"] or current_runs
    return unassisted[-1]["proposal_run_id"] if unassisted else None


def latest_workflow_run_id(store: LocalStorageService, match_id: str, job: Optional[str]) -> Optional[str]:
    """Proposal run of the latest workflow of ``job`` (read-only)."""
    from .workflows import list_workflows

    records = [r for r in list_workflows(store, match_id) if not job or r.get("source_job_id") in (job, None)]
    records.sort(key=lambda w: (w.get("created_at") or "", w.get("workflow_id") or ""))
    return ((records[-1].get("outputs") or {}).get("proposal_run_id")) if records else None


def match_overview(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                   proposal_run_id: Optional[str] = None, include_video_freshness: bool = True) -> Dict[str, Any]:
    """One read snapshot for the whole dashboard: each run's freshness and each overlay dependency set is computed
    once per request (request-scoped memo; never a global cache)."""
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _match_overview(store, match_id, job_id=job_id, proposal_run_id=proposal_run_id,
                               include_video_freshness=include_video_freshness)


def _match_overview(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                    proposal_run_id: Optional[str] = None, include_video_freshness: bool = True) -> Dict[str, Any]:
    from .canonical_store import canonical_jobs, canonical_lookup
    from .group_review import list_batches, review_queue
    from .grouping import GroupingProposalService
    from .identity_timelines import TimelineContext
    from .identity_transactions import identity_projection_status
    from .workflows import list_workflows, status_view

    match = store.get_match(match_id)
    all_jobs = store.list_match_jobs(match_id)
    eligible = canonical_jobs(store, match_id)
    if job_id is not None:
        store.get_job(job_id, match_id=match_id)
        if job_id not in eligible:
            raise StorageNotFoundError(f"Job '{job_id}' is not a completed CV job with Stage 9 output.")
    job = job_id or _latest_job(store, match_id)
    overview: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "match_id": match_id,
        "match": {k: getattr(match, k, None) for k in ("name", "match_date", "venue", "team_a", "team_b",
                                                       "competition_format", "created_at")},
        "source_video": source_video_info(store, match_id),
        "cv_jobs": [{k: j.get(k) for k in ("job_id", "status", "pipeline_id", "created_at", "completed_at")}
                    | {"tracklets_available": j["job_id"] in eligible}
                    for j in all_jobs if j.get("pipeline_id") != "input_analysis"],
        "selected_job_id": job,
        "job_selection": "REQUESTED" if job_id else ("LATEST_COMPLETED_CV_JOB" if job else "NO_COMPLETED_CV_JOB"),
        "semantics": {
            "machine_vs_canonical": "Machine proposal coverage and human-authorised canonical coverage are separate; "
                                    "a proposal group count is not a player count.",
            "scores": "UNCALIBRATED_SIMILARITY (MatchCalibrator NOT_CALIBRATED); never probabilities.",
            "accuracy": "NOT_MEASURED unless an independent frozen evaluation reports it.",
        },
    }
    lookup = canonical_lookup(store, match_id)
    content = lookup.content or {}
    identities = content.get("identities", [])
    by_state: Dict[str, int] = {}
    for r in identities:
        by_state[r["state"]] = by_state.get(r["state"], 0) + 1
    overview["canonical"] = {
        "canonical_revision": lookup.revision, "projection_source": lookup.source,
        "projection_status": lookup.status, "persisted_status": lookup.projection.get("persisted_status"),
        "human_authorised_identity_count": len(identities), "identities_by_state": by_state,
        "verified_roster_identity_count": by_state.get("VERIFIED", 0),
        "ambiguous_identities": [{"canonical_identity_id": r["canonical_identity_id"],
                                  "display_player_number": r["display_player_number"],
                                  "conflict_types": sorted({c["type"] for c in r["conflicts"]})}
                                 for r in identities if r["state"] == "AMBIGUOUS"],
        "active_cannot_links": len(content.get("active_cannot_links", [])),
        "retired_or_superseded_allocations": (content.get("summary") or {}).get("retired_or_superseded_allocations"),
    }
    status, err = _safe(identity_projection_status, store, match_id, include_memory=False)
    overview["projection_consistency"] = ({"status": status["status"],
                                           "lagging_projections": status["lagging_projections"],
                                           "audit_log": status["audit_log"],
                                           "canonical": status["canonical"],
                                           "decisions_status": status["decisions"]["status"],
                                           "memory_checked": False,
                                           "recovery_route": f"POST /api/matches/{match_id}/identity/recovery"}
                                          if status else {"status": "UNAVAILABLE", "error": err})
    workflows = []
    for record in list_workflows(store, match_id):
        if job and record.get("source_job_id") not in (job, None):
            continue
        view, _ = _safe(status_view, store, record)
        if view:
            workflows.append(view)
    workflows.sort(key=lambda w: (w.get("created_at") or "", w.get("workflow_id")))
    latest = workflows[-1] if workflows else None
    overview["workflow"] = ({k: latest.get(k) for k in ("workflow_id", "status", "stage", "processing_profile",
                                                        "outputs_freshness", "review_readiness", "failure",
                                                        "retry_eligible", "completed_stages", "updated_at")}
                            | {"proposal_run_id": (latest.get("outputs") or {}).get("proposal_run_id"),
                               "render_id": (latest.get("outputs") or {}).get("render_id")}
                            if latest else {"status": "NONE"})
    overview["workflow_count"] = len(workflows)
    if job is None:
        overview.update(tracklets=None, machine_proposals=None, review=None, videos=None,
                        evaluation=None)
        return overview

    tctx = TimelineContext(store, match_id)
    index = tctx.observations(job)
    evidence, stale, problem = tctx.evidence(job)
    ev_counts: Dict[str, int] = {}
    for row in evidence.values():
        ev_counts[row["evidence_status"]] = ev_counts.get(row["evidence_status"], 0) + 1
    job_rows = (content.get("tracklets") or {}).get(job, [])
    associated = sum(1 for r in job_rows if r.get("canonical_identity_id"))
    total = len(index.tracklets)
    overview["tracklets"] = {
        "total": total, "observation_status": index.status,
        "evidence_eligible": ev_counts.get("READY", 0) if evidence else None,
        "evidence_ineligible": (total - ev_counts.get("READY", 0)) if evidence else None,
        "evidence_status_counts": ev_counts, "evidence_stale": stale if evidence else None,
        "evidence_problem": problem,
        "canonically_associated": associated, "canonically_unresolved": total - associated,
        "synthetic_flag_available": index.has_synthetic_flag,
    }

    service = GroupingProposalService(match_id, store=store)
    runs, err = _safe(service.list_runs, job)
    runs = runs or []
    current_runs = [r for r in runs if (r.get("freshness") or {}).get("status") == "CURRENT"]
    chosen = select_proposal_run(runs, ((latest or {}).get("outputs") or {}).get("proposal_run_id"), proposal_run_id)
    chosen_row = next((r for r in runs if r["proposal_run_id"] == chosen), None)
    if proposal_run_id and chosen_row is None:
        raise StorageNotFoundError(f"Proposal run '{proposal_run_id}' does not belong to job '{job}'.")
    summary = (chosen_row or {}).get("summary") or {}
    suspicious = None
    if chosen_row and (chosen_row.get("config") or {}).get("extended"):
        loaded, _ = _safe(service.load_run, chosen)
        quality = ((loaded or {}).get("content") or {}).get("tracklet_quality") or {}
        suspicious = {}
        for q in quality.values():
            suspicious[q.get("status", "UNKNOWN")] = suspicious.get(q.get("status", "UNKNOWN"), 0) + 1
    overview["machine_proposals"] = {
        "authoritative": False, "runs_error": err,
        "runs": [{"proposal_run_id": r["proposal_run_id"], "mode": r.get("mode"),
                  "profile": (r.get("config") or {}).get("profile"), "created_at": r.get("created_at"),
                  "freshness": (r.get("freshness") or {}).get("status"),
                  "integrity_status": r.get("integrity_status")} for r in runs],
        "current_proposal_run_ids": [r["proposal_run_id"] for r in current_runs],
        "selected_proposal_run_id": chosen,
        "selected_run_freshness": ((chosen_row or {}).get("freshness") or {}).get("status"),
        "proposal_group_count": summary.get("proposal_groups"),
        "groups_by_status": summary.get("groups_by_status"),
        "review_required_group_count": (summary.get("groups_by_status") or {}).get("REVIEW_REQUIRED"),
        "machine_associated_tracklets": summary.get("machine_associated_tracklets"),
        "machine_unresolved_tracklets": summary.get("unresolved_tracklets"),
        "unresolved_by_reason": summary.get("unresolved_by_reason"),
        "suspicious_tracklet_counts": suspicious if suspicious is not None else "NOT_COMPUTED_FOR_RUN",
        "note": "Proposal groups are machine suggestions (SHADOW_MODE); their count is not the number of players.",
    }
    queue = None
    if chosen:
        queue, qerr = _safe(review_queue, store, match_id, chosen)
    batches = list_batches(store, match_id, job_id=job)
    overview["review"] = {
        "selected_proposal_run_id": chosen,
        "review_state_counts": (queue or {}).get("review_state_counts"),
        "pending_group_reviews": (queue or {}).get("pending_groups"),
        "batches": {"total": len(batches),
                    "by_status": {s: sum(1 for b in batches if b.get("batch_status") == s)
                                  for s in sorted({b.get("batch_status") for b in batches})},
                    "needing_attention": [b["batch_id"] for b in batches if b.get("batch_status") not in
                                          ("COMMITTED", "ALREADY_COMMITTED")]},
    }
    videos, verr = _safe(job_video_outputs, store, match_id, job, with_freshness=include_video_freshness)
    overview["videos"] = ({"modes": videos["modes"], "freshness_checked": videos["freshness_checked"],
                           "outputs": [{k: v.get(k) for k in ("render_id", "mode", "proposal_run_id", "is_current",
                                                              "freshness", "integrity_status", "download_url")}
                                       for v in videos["videos"]],
                           "legacy_annotated_overlay": videos["legacy_annotated_overlay"]}
                          if videos else {"error": verr})
    overview["evaluation"] = _evaluation_status(store, match_id, job)
    return overview


def _evaluation_status(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    from .evaluation import ReIDEvaluationService
    from .ground_truth import GroundTruthAnnotationService

    datasets, derr = _safe(GroundTruthAnnotationService(match_id, store=store).list_datasets, job_id=job_id)
    runs, rerr = _safe(ReIDEvaluationService(match_id, store=store).list_evaluations, job_id=job_id)
    datasets, runs = datasets or [], runs or []
    return {"ground_truth_datasets": len(datasets),
            "frozen_datasets": sum(1 for d in datasets if str(d.get("status", "")).upper() == "FROZEN"),
            "evaluation_runs": len(runs), "errors": [e for e in (derr, rerr) if e],
            "real_match_reid_accuracy": "NOT_MEASURED",
            "note": "Evaluation runs on pilot/partial ground truth report INSUFFICIENT_GROUND_TRUTH; no real-match "
                    "accuracy is claimed here."}


__all__ = ["job_video_outputs", "match_overview", "match_videos", "source_video_info"]

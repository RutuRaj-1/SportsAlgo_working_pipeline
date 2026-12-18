"""Phase 8C: canonical and proposal timelines, observation metrics and evidence views (read-only).

Every function here is side-effect free: it reads the canonical projection (``CanonicalIdentityStore.current``), the
verified proposal run, the cached Stage 9 observation index and the verified evidence manifest. Nothing is generated
or written on a read.

Semantics (documented in the Phase 9A API reference):

* **Genuine observations** are Stage 9 rows with ``is_synthetic == False``. Backfilled/interpolated rows extend the
  *full tracklet extent* but never count as visibility.
* **Genuine interval**: a maximal run of consecutive genuine frame ids. Its duration is ``t(end + 1) - t(start)``
  on the job's media clock (D20; verified decoder PTS, or a flagged nominal clock), i.e. the time those frames are
  on screen. **Visible duration** is the sum over the union of members' genuine intervals (no double counting).
* **Gap** between consecutive appearances: ``first genuine(next) - last genuine(previous)``. A gap of at most two
  frame periods is a ``TRACKLET_BOUNDARY`` (tracker hand-over); a longer one is ``NOT_OBSERVED``: the player was not
  visible to the tracker, which is **not** a confirmed physical disappearance and is not playing time.
* Coordinates are image pixels. Distance, speed, pitch position, possession and playing time are UNAVAILABLE: the
  pipeline has no camera calibration, homography or pitch model.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from src.storage.local_store import LocalStorageService, StorageError, StorageNotFoundError, StorageValidationError

from .canonical_store import CanonicalIdentityStore, JobObservationIndex, load_job_observations
from .tracklet_layer import make_tracklet_id

SCHEMA_VERSION = "1.0.0"
STAGE9 = "stage_9_final.parquet"
DEFAULT_MAX_INTERVALS = 200
HANDOVER_PERIODS = 2.0
UNSUPPORTED_METRICS = {
    "distance_travelled_m": "UNAVAILABLE: no camera calibration, homography or pitch model in the pipeline outputs.",
    "speed_kmh": "UNAVAILABLE: no metric pitch coordinates; image-space motion is not speed.",
    "pitch_coordinates": "UNAVAILABLE: no camera calibration or homography.",
    "playing_time": "UNAVAILABLE: camera-visible duration is not playing time (the camera does not see every player "
                    "all the time).",
    "possession": "UNAVAILABLE: no ball-to-player association with verified identities.",
    "tactical_statistics": "UNAVAILABLE: not implemented.",
}


class TimelineContext:
    """Request-scoped cache of observation indexes, evidence manifests and stage 9 reads (one verification each)."""

    def __init__(self, store: LocalStorageService, match_id: str):
        self.store, self.match_id = store, match_id
        self._obs: Dict[str, JobObservationIndex] = {}
        self._evidence: Dict[str, Tuple[Any, bool, Optional[str]]] = {}

    def observations(self, job_id: str) -> JobObservationIndex:
        if job_id not in self._obs:
            self._obs[job_id] = load_job_observations(self.store, self.match_id, job_id)
        return self._obs[job_id]

    def evidence(self, job_id: str) -> Tuple[Dict[str, Any], bool, Optional[str]]:
        """(tracklet_id -> TrackletEvidence dict, stale, problem). Verified by ``load_evidence``; never generated."""
        if job_id not in self._evidence:
            from .evidence_access import load_evidence

            try:
                manifest, stale = load_evidence(self.store, self.match_id, job_id, "samples")
                rows = {t.tracklet_id: t.model_dump(mode="json") for t in manifest.tracklets} if manifest else {}
                self._evidence[job_id] = (rows, bool(stale), None if manifest else "EVIDENCE_NOT_GENERATED")
            except (StorageError, OSError, ValueError) as exc:
                self._evidence[job_id] = ({}, True, f"EVIDENCE_UNVERIFIABLE: {type(exc).__name__}")
        return self._evidence[job_id]


# ---------------------------------------------------------------------------------------------------------------
# Interval and time helpers
# ---------------------------------------------------------------------------------------------------------------
def _finite(value: float) -> Optional[float]:
    return round(float(value), 6) if value is not None and math.isfinite(value) else None


def _frame_period(clock: Any, frame: int) -> Optional[float]:
    if clock is None:
        return None
    nxt, cur = clock.seconds(frame + 1), clock.seconds(frame)
    if math.isfinite(nxt) and math.isfinite(cur) and nxt > cur:
        return nxt - cur
    prev = clock.seconds(frame - 1)
    if math.isfinite(prev) and math.isfinite(cur) and cur > prev:
        return cur - prev
    return (1.0 / clock.fps) if getattr(clock, "fps", None) else None


def _end_time(clock: Any, frame: int) -> Optional[float]:
    """Presentation end of ``frame``: t(frame + 1), or t(frame) + one period at the end of the video."""
    if clock is None:
        return None
    nxt = clock.seconds(frame + 1)
    if math.isfinite(nxt):
        return nxt
    period = _frame_period(clock, frame)
    cur = clock.seconds(frame)
    return cur + period if period is not None and math.isfinite(cur) else None


def coalesce(frames: np.ndarray) -> List[Tuple[int, int]]:
    """Maximal runs of consecutive frame ids from a sorted unique array."""
    if frames is None or frames.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(frames) != 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [frames.size - 1]))
    return [(int(frames[s]), int(frames[e])) for s, e in zip(starts, ends)]


def interval_rows(intervals: Sequence[Tuple[int, int]], clock: Any) -> List[Dict[str, Any]]:
    rows = []
    for start, end in intervals:
        t0 = clock.seconds(start) if clock is not None else float("nan")
        t1 = _end_time(clock, end)
        rows.append({"start_frame": start, "end_frame": end, "frame_count": end - start + 1,
                     "start_seconds": _finite(t0), "end_seconds": _finite(t1),
                     "duration_seconds": _finite(t1 - t0) if t1 is not None and math.isfinite(t0) else None})
    return rows


def _duration(rows: Iterable[Dict[str, Any]]) -> Optional[float]:
    values = [r["duration_seconds"] for r in rows]
    return round(sum(values), 6) if values and all(v is not None for v in values) else None


def _clock_block(index: JobObservationIndex) -> Dict[str, Any]:
    clock = index.clock
    return {"status": clock.status if clock is not None else "UNAVAILABLE",
            "verified": bool(clock is not None and clock.verified), "provenance": index.clock_provenance,
            "note": None if clock is not None and clock.verified else
            "Times use a NOMINAL_FPS_UNVERIFIED clock (no verified decoder-PTS index for this job)."}


def tracklet_timeline(tctx: TimelineContext, job_id: str, tracklet_id: str, *,
                      max_intervals: int = DEFAULT_MAX_INTERVALS) -> Dict[str, Any]:
    """One tracklet's full extent vs genuine observations, with bounded genuine intervals."""
    index = tctx.observations(job_id)
    obs = index.tracklets.get(tracklet_id)
    if obs is None:
        return {"job_id": job_id, "tracklet_id": tracklet_id, "observation_status": "NOT_IN_STAGE_9"}
    clock = index.clock
    genuine = obs.genuine_frames
    row: Dict[str, Any] = {
        "job_id": job_id, "tracklet_id": tracklet_id, "source_track_id": obs.source_track_id,
        "observation_status": "AVAILABLE" if genuine is not None else "GENUINE_FLAG_UNAVAILABLE",
        "full_extent": {"first_frame": obs.first_frame, "last_frame": obs.last_frame,
                        "first_seconds": _finite(clock.seconds(obs.first_frame)) if clock else None,
                        "last_seconds": _finite(clock.seconds(obs.last_frame)) if clock else None,
                        "row_count": obs.row_count, "synthetic_row_count": obs.synthetic_count},
    }
    if genuine is None or genuine.size == 0:
        row.update(genuine_observation_count=0 if genuine is not None else None, genuine_intervals=[],
                   genuine_interval_count=0, intervals_truncated=False, first_genuine_frame=None,
                   last_genuine_frame=None, first_genuine_seconds=None, last_genuine_seconds=None,
                   genuine_visible_seconds=None if genuine is None else 0.0)
        return row
    intervals = coalesce(genuine)
    rows = interval_rows(intervals, clock)
    row.update(genuine_observation_count=int(genuine.size), genuine_interval_count=len(rows),
               genuine_intervals=rows[:max_intervals], intervals_truncated=len(rows) > max_intervals,
               first_genuine_frame=int(genuine[0]), last_genuine_frame=int(genuine[-1]),
               first_genuine_seconds=_finite(clock.seconds(int(genuine[0]))) if clock else None,
               last_genuine_seconds=_finite(clock.seconds(int(genuine[-1]))) if clock else None,
               genuine_visible_seconds=_duration(rows))
    return row


def _gaps(appearances: List[Dict[str, Any]], clock_by_job: Dict[str, Any]) -> List[Dict[str, Any]]:
    gaps = []
    by_job: Dict[str, List[Dict[str, Any]]] = {}
    for a in appearances:
        if a.get("first_genuine_frame") is not None:
            by_job.setdefault(a["job_id"], []).append(a)
    for job_id, items in by_job.items():
        clock = clock_by_job.get(job_id)
        items.sort(key=lambda a: (a["first_genuine_frame"], a["tracklet_id"]))
        for prev, nxt in zip(items, items[1:]):
            gap = None
            if prev.get("last_genuine_seconds") is not None and nxt.get("first_genuine_seconds") is not None:
                gap = round(nxt["first_genuine_seconds"] - prev["last_genuine_seconds"], 6)
            period = _frame_period(clock, prev["last_genuine_frame"]) if clock is not None else None
            if gap is None:
                kind = "UNKNOWN"
            elif gap <= 0:
                kind = "OVERLAP"
            elif period is not None and gap <= HANDOVER_PERIODS * period + 1e-9:
                kind = "TRACKLET_BOUNDARY"
            else:
                kind = "NOT_OBSERVED"
            gaps.append({"job_id": job_id, "from_tracklet_id": prev["tracklet_id"], "to_tracklet_id": nxt["tracklet_id"],
                         "from_last_genuine_frame": prev["last_genuine_frame"],
                         "to_first_genuine_frame": nxt["first_genuine_frame"],
                         "from_last_genuine_seconds": prev.get("last_genuine_seconds"),
                         "to_first_genuine_seconds": nxt.get("first_genuine_seconds"),
                         "genuine_gap_seconds": gap, "gap_kind": kind})
    return gaps


def observation_metrics(tctx: TimelineContext, members: Sequence[Tuple[str, str]],
                        appearances: List[Dict[str, Any]], gaps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Observation-based metrics over the union of the members' genuine frames (per job; no double counting)."""
    per_job: Dict[str, Dict[str, Any]] = {}
    for job_id in sorted({j for j, _ in members}):
        index = tctx.observations(job_id)
        arrays = [index.tracklets[t].genuine_frames for j, t in members
                  if j == job_id and t in index.tracklets and index.tracklets[t].genuine_frames is not None]
        union = np.unique(np.concatenate(arrays)) if arrays else np.asarray([], dtype=np.int64)
        rows = interval_rows(coalesce(union), index.clock)
        per_job[job_id] = {
            "genuine_observation_count": int(union.size), "genuine_interval_count": len(rows),
            "genuine_visible_seconds": _duration(rows) if rows else 0.0,
            "first_genuine_seconds": rows[0]["start_seconds"] if rows else None,
            "last_genuine_seconds": _finite(index.clock.seconds(int(union[-1]))) if rows and index.clock else None,
            "media_clock_status": index.clock.status if index.clock else "UNAVAILABLE",
            "overlapping_member_frames": int(sum(a.size for a in arrays) - union.size),
        }
    unobserved = [g for g in gaps if g["gap_kind"] == "NOT_OBSERVED"]
    single = len(per_job) == 1
    head = next(iter(per_job.values())) if single else {}
    return {
        "definition": "union of genuine (non-synthetic) Stage 9 observations of the member tracklets; durations on "
                      "the job media clock (D20); synthetic rows excluded",
        "tracklet_appearance_count": len(appearances),
        "reappearance_count": len(unobserved),
        "tracklet_boundary_count": sum(1 for g in gaps if g["gap_kind"] == "TRACKLET_BOUNDARY"),
        "longest_unobserved_gap_seconds": max((g["genuine_gap_seconds"] for g in unobserved), default=None),
        "genuine_observation_count": sum(v["genuine_observation_count"] for v in per_job.values()),
        "genuine_visible_seconds": head.get("genuine_visible_seconds") if single else None,
        "first_genuine_seconds": head.get("first_genuine_seconds") if single else None,
        "last_genuine_seconds": head.get("last_genuine_seconds") if single else None,
        "per_job": per_job,
        "multi_job_note": None if single else "Members span several CV jobs; times are per job and not summed.",
        "unsupported_metrics": UNSUPPORTED_METRICS,
        "coordinate_space": "IMAGE_PIXELS",
    }


def representative_evidence(tctx: TimelineContext, match_id: str, job_id: str, tracklet_id: str,
                            limit: int = 3) -> Dict[str, Any]:
    rows, stale, problem = tctx.evidence(job_id)
    item = rows.get(tracklet_id)
    if item is None:
        return {"evidence_status": problem or "NOT_IN_EVIDENCE_MANIFEST", "samples": [], "stale": stale}
    prefix = f"/api/matches/{match_id}/jobs/{job_id}/identity/crop/"
    samples = [{k: s.get(k) for k in ("sample_id", "frame_id", "timestamp_seconds", "timestamp_source", "bbox", "slot",
                                       "crop_width", "crop_height", "visibility_mask_status", "detector_confidence")}
               | {"url": None if stale else prefix + s["crop_relative_path"]} for s in item["samples"][:limit]]
    return {"evidence_status": item["evidence_status"], "evidence_eligible": item["evidence_status"] == "READY",
            "crop_count": item["crop_count"], "samples": samples, "stale": stale,
            "note": "Crops are served only from the verified evidence manifest; stale evidence has no URLs and "
                    "ineligible tracklets have no fabricated crops." if stale or item["evidence_status"] != "READY"
            else None}


def playback_window(match_id: str, row: Dict[str, Any], *, pad_seconds: float = 1.0) -> Dict[str, Any]:
    start, end = row.get("first_genuine_seconds"), row.get("last_genuine_seconds")
    return {"source_video_url": f"/api/matches/{match_id}/source-video",
            "start_seconds": round(max(0.0, start - pad_seconds), 3) if start is not None else None,
            "end_seconds": round(end + pad_seconds, 3) if end is not None else None,
            "seek_seconds": start,
            "clip_generation": "NOT_REQUIRED: seek the source video (HTTP byte ranges supported); reads never "
                               "generate clip files."}


# ---------------------------------------------------------------------------------------------------------------
# Canonical identity timeline
# ---------------------------------------------------------------------------------------------------------------
def _resolve_identity(projection: Dict[str, Any], cid: str) -> Tuple[List[str], Optional[Dict[str, Any]], Dict]:
    content = projection["content"]
    allocations = {a["canonical_identity_id"]: a for a in content["allocations"]}
    if cid not in allocations:
        raise StorageNotFoundError(f"Canonical identity '{cid}' not found.")
    chain = [cid]
    while allocations[chain[-1]]["status"] == "SUPERSEDED":
        chain.append(allocations[chain[-1]]["superseded_by_canonical_identity_id"])
    record = next((r for r in content["identities"] if r["canonical_identity_id"] == chain[-1]), None)
    return chain, record, allocations


def canonical_timeline(store: LocalStorageService, match_id: str, canonical_identity_id: str, *,
                       max_intervals: int = DEFAULT_MAX_INTERVALS) -> Dict[str, Any]:
    from .identity_events import read_identity_events
    from .roster_manager import RosterManager

    projection = CanonicalIdentityStore(match_id, store=store).current()
    chain, record, allocations = _resolve_identity(projection, canonical_identity_id)
    base = {"schema_version": SCHEMA_VERSION, "timeline_kind": "CANONICAL_IDENTITY", "authoritative": True,
            "match_id": match_id, "requested_canonical_identity_id": canonical_identity_id,
            "resolved_canonical_identity_id": chain[-1] if record else None, "alias_chain": chain,
            "canonical_revision": projection["revision"], "projection_source": projection["source"],
            "persisted_status": projection.get("persisted_status")}
    if record is None:
        return {**base, "identity": None, "allocation_status": allocations[chain[-1]]["status"],
                "allocation": allocations[chain[-1]]}
    tctx = TimelineContext(store, match_id)
    members = [(m["job_id"], m["tracklet_id"]) for m in record["members"]]
    appearances = []
    for job_id, tid in members:
        row = tracklet_timeline(tctx, job_id, tid, max_intervals=max_intervals)
        detail = next((d for d in record["member_details"] if (d["job_id"], d["tracklet_id"]) == (job_id, tid)), {})
        row.update(joined_by_event_id=detail.get("joined_by_event_id"),
                   supporting_event_ids=detail.get("supporting_event_ids", []),
                   representative_evidence=representative_evidence(tctx, match_id, job_id, tid),
                   playback=playback_window(match_id, row))
        appearances.append(row)
    appearances.sort(key=lambda a: (a["job_id"], a.get("first_genuine_frame") if a.get("first_genuine_frame")
                                    is not None else 10 ** 12, a["tracklet_id"]))
    clocks = {j: tctx.observations(j).clock for j in {j for j, _ in members}}
    gaps = _gaps(appearances, clocks)
    metrics = observation_metrics(tctx, members, appearances, gaps)
    players = {p.player_id: p for p in RosterManager(store).read_roster(match_id).players}
    player = players.get(record.get("roster_player_id"))
    event_ids = set(record["supporting_event_ids"]) | {record.get("allocating_event_id")}
    for conflict in record["conflicts"]:
        event_ids |= set(conflict.get("conflicting_event_ids") or []) | set(conflict.get("supporting_event_ids") or [])
    events = [{"event_id": e.event_id, "event_type": e.event_type.value, "reviewer": e.reviewer,
               "timestamp": e.timestamp, "subject_tracklet_id": e.subject.tracklet_id,
               "object_tracklet_id": e.object_tracklet.tracklet_id if e.object_tracklet else None,
               "acknowledge_conflict": e.acknowledge_conflict, "notes": e.notes}
              for e in read_identity_events(store, match_id).events if e.event_id in event_ids]
    first_job = appearances[0]["job_id"] if appearances else None
    return {
        **base,
        "identity": {
            "canonical_identity_id": record["canonical_identity_id"],
            "display_player_number": record["display_player_number"], "state": record["state"],
            "trusted": record.get("trusted"), "roster_player_id": record.get("roster_player_id"),
            "roster_binding": ({"player_id": player.player_id, "player_name": player.player_name,
                                "jersey_number": player.jersey_number, "team_id": player.team_id} if player else None),
            "bound_roster_player_ids": record.get("bound_roster_player_ids", []),
            "aliases": record.get("aliases", []), "history": record.get("history", []),
            "allocating_event_id": record.get("allocating_event_id"),
            "conflicts": record["conflicts"], "warnings": record.get("warnings", []),
            "temporal_validation_status": record.get("temporal_validation_status"),
            "member_count": len(members),
        },
        "first_genuine_observation": ({k: appearances[0].get(k) for k in ("job_id", "tracklet_id",
                                       "first_genuine_frame", "first_genuine_seconds")} if appearances else None),
        "last_genuine_observation": (lambda last: {k: last.get(k) for k in ("job_id", "tracklet_id",
                                     "last_genuine_frame", "last_genuine_seconds")})(
            max(appearances, key=lambda a: (a.get("last_genuine_frame") or -1))) if appearances else None,
        "appearances": appearances,
        "gaps": gaps,
        "disappearance_intervals": [g for g in gaps if g["gap_kind"] == "NOT_OBSERVED"],
        "metrics": metrics,
        "supporting_events": events,
        "media_clock": _clock_block(tctx.observations(first_job)) if first_job else None,
        "observations_url": f"/api/matches/{match_id}/canonical-identities/{record['canonical_identity_id']}/observations",
    }


def identity_metrics_summary(store: LocalStorageService, match_id: str, *, limit: int = 100, offset: int = 0
                             ) -> Dict[str, Any]:
    """Per-identity observation metrics for every active canonical identity (paged; read-only)."""
    projection = CanonicalIdentityStore(match_id, store=store).current()
    content = projection["content"]
    tctx = TimelineContext(store, match_id)
    rows = []
    identities = content["identities"]
    for record in identities[offset: offset + limit]:
        members = [(m["job_id"], m["tracklet_id"]) for m in record["members"]]
        appearances = [tracklet_timeline(tctx, j, t, max_intervals=0) for j, t in members]
        gaps = _gaps(appearances, {j: tctx.observations(j).clock for j, _ in members})
        metrics = observation_metrics(tctx, members, appearances, gaps)
        metrics.pop("unsupported_metrics", None)
        rows.append({"canonical_identity_id": record["canonical_identity_id"],
                     "display_player_number": record["display_player_number"], "state": record["state"],
                     "roster_player_id": record.get("roster_player_id"), "metrics": metrics})
    return {"match_id": match_id, "canonical_revision": projection["revision"], "total": len(identities),
            "limit": limit, "offset": offset, "identities": rows, "unsupported_metrics": UNSUPPORTED_METRICS}


# ---------------------------------------------------------------------------------------------------------------
# Bounded observation pages (image-space bounding-box trajectory)
# ---------------------------------------------------------------------------------------------------------------
def observation_page(store: LocalStorageService, match_id: str, members: Sequence[Tuple[str, str]], *,
                     limit: int = 500, offset: int = 0, include_synthetic: bool = False, stride: int = 1
                     ) -> Dict[str, Any]:
    if not (1 <= limit <= 5000) or offset < 0 or not (1 <= stride <= 300):
        raise StorageValidationError("limit must be 1..5000, offset >= 0 and stride 1..300.")
    tctx = TimelineContext(store, match_id)
    rows: List[Dict[str, Any]] = []
    for job_id in sorted({j for j, _ in members}):
        index = tctx.observations(job_id)
        wanted = {index.tracklets[t].source_track_id: t for j, t in members if j == job_id and t in index.tracklets}
        if not wanted:
            continue
        path = store.get_job_output_dir(match_id, job_id) / STAGE9
        names = set(pq.read_schema(path).names)
        cols = [c for c in ("frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "is_synthetic") if c in names]
        table = pq.read_table(path, columns=cols, filters=[("track_id", "in", sorted(wanted))])
        data = table.to_pydict()
        clock = index.clock
        for i in range(table.num_rows):
            synthetic = bool(data["is_synthetic"][i]) if "is_synthetic" in data and data["is_synthetic"][i] is not None \
                else None
            if synthetic and not include_synthetic:
                continue
            frame = int(data["frame_id"][i])
            x1, y1, x2, y2 = (float(data[k][i]) for k in ("x1", "y1", "x2", "y2"))
            rows.append({"job_id": job_id, "tracklet_id": wanted[int(data["track_id"][i])], "frame_id": frame,
                         "seconds": _finite(clock.seconds(frame)) if clock else None,
                         "bbox": [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)],
                         "center": [round((x1 + x2) / 2, 2), round((y1 + y2) / 2, 2)],
                         "bottom_center": [round((x1 + x2) / 2, 2), round(y2, 2)],
                         "confidence": float(data["conf"][i]) if "conf" in data and data["conf"][i] is not None else None,
                         "is_synthetic": synthetic})
    rows.sort(key=lambda r: (r["job_id"], r["frame_id"], r["tracklet_id"]))
    if stride > 1:
        rows = rows[::stride]
    return {"coordinate_space": "IMAGE_PIXELS", "include_synthetic": include_synthetic, "stride": stride,
            "total": len(rows), "limit": limit, "offset": offset, "observations": rows[offset: offset + limit],
            "note": "Image-space boxes only; no pitch coordinates, distance or speed."}


def canonical_observations(store: LocalStorageService, match_id: str, canonical_identity_id: str, **kw
                           ) -> Dict[str, Any]:
    projection = CanonicalIdentityStore(match_id, store=store).current()
    chain, record, _ = _resolve_identity(projection, canonical_identity_id)
    if record is None:
        raise StorageNotFoundError(f"Canonical identity '{canonical_identity_id}' is not active.")
    page = observation_page(store, match_id, [(m["job_id"], m["tracklet_id"]) for m in record["members"]], **kw)
    return {"match_id": match_id, "canonical_identity_id": chain[-1], "canonical_revision": projection["revision"],
            **page}


# ---------------------------------------------------------------------------------------------------------------
# Proposal group timeline (machine, never authoritative)
# ---------------------------------------------------------------------------------------------------------------
def _relationship_explanation(rel: Dict[str, Any], extended: bool) -> Dict[str, Any]:
    keep = ("relationship_id", "earlier", "later", "decision", "reasons", "appearance_similarity", "margin",
            "genuine_gap_seconds", "full_extent_gap_seconds", "candidate_id", "candidate_rank",
            "reconciliation_ambiguity_flag", "visibility_mask_status", "used_unmasked_fallback", "valid_sample_count",
            "prototype_count", "feature_space_compatible", "evidence_available", "retrieval_path", "human_constraint")
    row = {k: rel.get(k) for k in keep if k in rel}
    row["earlier_tracklet_id"] = str(rel.get("earlier", "")).split("/", 1)[-1]
    row["later_tracklet_id"] = str(rel.get("later", "")).split("/", 1)[-1]
    if extended:
        for k in ("cues", "fusion", "fused_score", "cue_breakdown", "missing_cues", "reliability"):
            if k in rel:
                row[k] = rel[k]
    else:
        row["cues"] = {"appearance": {"available": rel.get("appearance_similarity") is not None,
                                      "score": rel.get("appearance_similarity"),
                                      "flags": [f for f in ("UNMASKED_APPEARANCE_SIMILARITY",) if
                                                rel.get("used_unmasked_fallback")]},
                       "other_cues": "NOT_USED_BY_PROFILE (appearance-only grouping)"}
    row["score_semantics"] = "UNCALIBRATED_SIMILARITY (not a probability)"
    return row


def proposal_timeline(store: LocalStorageService, match_id: str, proposal_run_id: str, group_id: str, *,
                      max_intervals: int = DEFAULT_MAX_INTERVALS) -> Dict[str, Any]:
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _proposal_timeline(store, match_id, proposal_run_id, group_id, max_intervals=max_intervals)


def _proposal_timeline(store: LocalStorageService, match_id: str, proposal_run_id: str, group_id: str, *,
                       max_intervals: int = DEFAULT_MAX_INTERVALS) -> Dict[str, Any]:
    from .canonical_store import canonical_lookup
    from .group_review import group_review_state, list_batches, read_dispositions
    from .grouping import GroupingProposalService

    service = GroupingProposalService(match_id, store=store)
    loaded = service.load_run(proposal_run_id)
    content = loaded["content"]
    group = next((g for g in content["groups"] if g["proposal_group_id"] == group_id
                  or g["proposal_label"] == group_id), None)
    if group is None:
        raise StorageNotFoundError(f"Proposal group '{group_id}' not found in run '{proposal_run_id}'.")
    freshness = service.freshness(proposal_run_id, loaded["manifest"])
    extended = "multicue" in content
    quality = content.get("tracklet_quality") or {}
    tctx = TimelineContext(store, match_id)
    lookup = canonical_lookup(store, match_id)
    members = []
    for m in group["members"]:
        row = tracklet_timeline(tctx, m["job_id"], m["tracklet_id"], max_intervals=max_intervals)
        current = lookup.resolution(m["job_id"], m["tracklet_id"]) or {}
        row.update(role=m["role"], machine_label=group["proposal_label"],
                   canonical_identity_id_at_proposal=m.get("canonical_identity_id"),
                   current_canonical_identity_id=current.get("canonical_identity_id"),
                   current_canonical_state=current.get("state", "UNKNOWN"),
                   review_issues=m.get("review_issues", []),
                   quality=(quality.get(m["tracklet_id"]) if extended else None),
                   quality_source=("PROPOSAL_RUN" if extended else
                                   "NOT_COMPUTED_FOR_RUN: GET /jobs/{job_id}/identity/tracklet-quality"),
                   representative_evidence=representative_evidence(tctx, match_id, m["job_id"], m["tracklet_id"]),
                   playback=playback_window(match_id, row))
        members.append(row)
    members.sort(key=lambda a: (a.get("first_genuine_frame") if a.get("first_genuine_frame") is not None
                                else 10 ** 12, a["tracklet_id"]))
    clocks = {j: tctx.observations(j).clock for j in {m["job_id"] for m in members}}
    gaps = _gaps(members, clocks)
    journal = read_dispositions(store, match_id)
    state = group_review_state(group, proposal_run_id, journal["records"],
                               list_batches(store, match_id, proposal_run_id=proposal_run_id), lookup)
    stale = freshness["status"] != "CURRENT"
    return {
        "schema_version": SCHEMA_VERSION, "timeline_kind": "MACHINE_PROPOSAL", "authoritative": False,
        "match_id": match_id, "job_id": content["job_id"], "proposal_run_id": proposal_run_id,
        "proposal_group_id": group["proposal_group_id"], "proposal_label": group["proposal_label"],
        "proposal_mode": content["mode"], "kind": group["kind"], "machine_status": group["status"],
        "effective_status": "STALE" if stale else group["status"], "freshness": freshness,
        "parameter_status": content.get("parameter_status"), "calibration_status": content.get("calibration_status"),
        "profile": (content.get("config") or {}).get("profile"), "extended_multicue": extended,
        "review_flags": group.get("review_flags", []),
        "reliability_dependencies": group.get("reliability_dependencies", []),
        "members": members, "gaps": gaps,
        "human_linked_members": [m["tracklet_id"] for m in members if m["role"] == "AUTHORITATIVE_MEMBER"],
        "proposed_extensions": [m["tracklet_id"] for m in members if m["role"] != "AUTHORITATIVE_MEMBER"
                                and group["kind"] != "MACHINE_GROUP"],
        "supporting_relationships": [_relationship_explanation(r, extended) for r in group["supporting_relationships"]],
        "competing_relationships": [_relationship_explanation(r, extended)
                                    for r in group.get("competing_relationships", [])],
        "human_established_relationships": group.get("human_established_relationships", []),
        "review_state": state,
        "media_clock": _clock_block(tctx.observations(content["job_id"])),
        "acceptance": {"allowed": not stale,
                       "reason": None if not stale else "STALE_PROPOSAL: regenerate proposals before accepting.",
                       "plan_route": f"POST /api/matches/{match_id}/identity/review/plan"},
        "note": "Machine proposal timeline: G-labels are run-scoped and never player numbers; scores are "
                "uncalibrated similarities, not probabilities.",
    }


# ---------------------------------------------------------------------------------------------------------------
# Tracklet evidence view
# ---------------------------------------------------------------------------------------------------------------
def tracklet_evidence_view(store: LocalStorageService, match_id: str, job_id: str, tracklet: str, *,
                           max_intervals: int = 50) -> Dict[str, Any]:
    from .canonical_store import canonical_lookup

    tid = make_tracklet_id(int(tracklet)) if str(tracklet).isdigit() else str(tracklet)
    store.validate_identifier(tid, "tracklet_id")
    tctx = TimelineContext(store, match_id)
    timeline = tracklet_timeline(tctx, job_id, tid, max_intervals=max_intervals)
    if timeline["observation_status"] == "NOT_IN_STAGE_9":
        raise StorageNotFoundError(f"Tracklet '{tid}' does not exist in job '{job_id}' (Stage 9).")
    lookup = canonical_lookup(store, match_id)
    resolution = lookup.resolution(job_id, tid) or {}
    return {
        "match_id": match_id, **timeline,
        "evidence": representative_evidence(tctx, match_id, job_id, tid, limit=5),
        "canonical": {"state": resolution.get("state", "UNKNOWN"),
                      "canonical_identity_id": resolution.get("canonical_identity_id"),
                      "display_player_number": resolution.get("display_player_number"),
                      "canonical_revision": lookup.revision},
        "media_clock": _clock_block(tctx.observations(job_id)),
        "playback": playback_window(match_id, timeline),
        "quality": {"source": "GET /api/matches/{match_id}/jobs/{job_id}/identity/tracklet-quality",
                    "note": "Quality diagnostics are computed on request by that route (UNCALIBRATED_HEURISTIC)."},
        "candidate_comparison": {"route": f"/api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/candidates"
                                          f"?tracklet_id={tid}",
                                 "note": "Ranked reconciliation candidates with similarity evidence (read-only)."},
        "observations_url": f"/api/matches/{match_id}/jobs/{job_id}/tracklets/{tid}/observations",
    }


__all__ = ["UNSUPPORTED_METRICS", "canonical_observations", "canonical_timeline", "coalesce",
           "identity_metrics_summary", "interval_rows", "observation_page", "proposal_timeline",
           "tracklet_evidence_view", "tracklet_timeline"]

"""Phase 6: event-first identity transactions, torn-log protection and the identity event service (D5).

Authority and commit point
--------------------------
The match-scoped, append-only identity audit (``matches/<m>/reviews/audit_history.jsonl``) is the only authority for
identity decisions. A decision is *committed* when one complete, newline-terminated JSON record has been appended to
it and ``fsync`` has returned (``durable_append``). Everything else is a derived projection, published afterwards
and rebuildable from the log:

1. ``decisions.json`` + job audit mirror per job (``rebuild_decisions_from_audit``) and the legacy review record view
   (``reviews/<review_id>.json``);
2. the persistent canonical identity projection (``CanonicalIdentityStore.rebuild``);
3. identity memory (``refresh_player_memory``: decision-only refresh or full rebuild, Task 2.4 rules);
4. reconciliation runs are not rewritten: a changed memory revision already makes them ``STALE_MEMORY_REVISION``.

These are several independent filesystem writes, not one atomic transaction. If a process dies after the commit
point, the event stays committed; every projection records the history it was built from (audit checksum / last
event / last review) so a lagging projection is reported (``identity_projection_status``) and repaired by retrying
the request (idempotent), by ``POST /identity/recovery`` or by the startup recovery. A failed projection after the
commit is reported as ``commit_status=COMMITTED`` + ``projection_status=RECOVERY_REQUIRED``, never as a failed write.

Torn-log policy
---------------
Before every append the log is inspected (``inspect_audit_bytes``):

* ``INTACT`` / ``EMPTY``: append.
* ``UNTERMINATED_COMPLETE_FINAL_RECORD``: the last record is complete JSON but its newline is missing. Every reader
  already treats it as a record; the writer terminates it with ``\\n`` (no byte is removed) and then appends.
* ``TORN_FINAL_RECORD``: the trailing bytes are not a complete record. They can never be a committed event (the
  commit point needs the whole newline-terminated record). Mutations are refused with
  ``AUTHORITATIVE_LOG_RECOVERY_REQUIRED`` until an operator runs the explicit recovery
  (``quarantine_torn_audit_tail``), which preserves the exact bytes in ``reviews/quarantine/`` and only then cuts them.
* ``CORRUPT_INTERIOR_RECORD``: a malformed record before the end. Nothing is written; no automatic recovery exists.

Identity event service
----------------------
``submit_identity_event`` writes schema-2 events (link / cannot-link / assign / merge / split / revoke). The request
is validated against the Phase 5 projection by *simulating* the candidate event on the exact log bytes, outside the
writer lock; under the lock the log checksum and every projection input are re-verified before the append (otherwise
the attempt is recomputed). Positive operations (link, merge, assign) are refused when an affected identity would be
AMBIGUOUS; split and revoke are refused when they would add a conflict; cannot-link is always recorded and any
contradiction it reveals is reported (the identity becomes AMBIGUOUS, never auto-resolved). ``acknowledge_conflict``
only acknowledges warnings (synthetic-only overlap, unverified cross-job alignment, missing temporal evidence); it
never overrides a hard conflict. The event ID is derived from the match and the idempotency key, so a retry or a
concurrent duplicate can never add a second equivalent event.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, ValidationError

from src.storage.local_store import (
    LocalStorageService,
    StorageError,
    StorageNotFoundError,
    _utc_now,
    get_local_store,
)

from .contracts import TrackletRef
from .identity_events import IdentityEvent, IdentityEventType, parse_identity_event
from .identity_lock import identity_write_section
from .rolling_memory import json_bytes
from .tracklet_layer import make_tracklet_id

IDENTITY_EVENT_API_ROUTE = "POST /api/matches/{match_id}/identity/events"
EVENT_ID_PREFIX = "ide_"
QUARANTINE_DIR = "quarantine"
WRITABLE_LOG_STATES = {"EMPTY", "INTACT", "UNTERMINATED_COMPLETE_FINAL_RECORD"}
SUPPORTED_EVENT_TYPES = (
    IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS,
    IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER, IdentityEventType.MERGE_IDENTITIES,
    IdentityEventType.SPLIT_IDENTITY, IdentityEventType.REVOKE,
)
POSITIVE_EVENT_TYPES = {IdentityEventType.LINK_TRACKLETS, IdentityEventType.MERGE_IDENTITIES,
                        IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER}
ACKNOWLEDGEABLE_WARNINGS = {"FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY", "CROSS_JOB_ALIGNMENT_UNVERIFIED",
                            "TEMPORAL_EVIDENCE_UNAVAILABLE"}
MAX_ATTEMPTS = 4


class IdentityTransactionError(StorageError):
    """A refused identity mutation with a stable machine-readable code (nothing was appended)."""

    def __init__(self, code: str, message: str, *, http_status: int = 409, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.http_status = http_status
        self.details = details or {}

    def as_detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), "committed": False, **self.details}


# ---------------------------------------------------------------------------------------------------------------
# Authoritative log: inspection, durable append, torn-tail recovery
# ---------------------------------------------------------------------------------------------------------------
def audit_log_path(store: LocalStorageService, match_id: str) -> Path:
    """Path of the authoritative log (never creates directories: safe for read paths)."""
    clean = store.validate_identifier(match_id, "match_id")
    return store.safe_resolve(Path("matches") / clean / "reviews" / "audit_history.jsonl")


def _record_id(row: Dict[str, Any]) -> Optional[str]:
    return row.get("event_id") or row.get("review_id")


def inspect_audit_bytes(raw: bytes) -> Dict[str, Any]:
    """Structural integrity of the authoritative log. Never modifies anything."""
    sha = hashlib.sha256(raw).hexdigest()
    report: Dict[str, Any] = {"status": "EMPTY" if not raw else "INTACT", "sha256": sha, "bytes": len(raw),
                              "records": 0, "last_event_id": None, "problem": None}
    if not raw:
        report["rows"] = []
        return report
    terminated = raw.endswith(b"\n")
    body, tail = (raw, b"") if terminated else (raw[: raw.rfind(b"\n") + 1], raw[raw.rfind(b"\n") + 1:])
    rows: List[Dict[str, Any]] = []
    offset = 0
    for number, line in enumerate(body.split(b"\n")[:-1], start=1):
        start = offset
        offset += len(line) + 1
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("record is not a JSON object")
        except (ValueError, UnicodeDecodeError) as exc:
            report.update(status="CORRUPT_INTERIOR_RECORD", problem={
                "line": number, "byte_offset": start, "error": f"{type(exc).__name__}: {exc}"[:200]})
            report["rows"] = rows
            return report
        rows.append(row)
    if tail:
        try:
            row = json.loads(tail)
            if not isinstance(row, dict):
                raise ValueError("record is not a JSON object")
            rows.append(row)
            report.update(status="UNTERMINATED_COMPLETE_FINAL_RECORD",
                          problem={"byte_offset": len(body), "tail_bytes": len(tail)})
        except (ValueError, UnicodeDecodeError) as exc:
            report.update(status="TORN_FINAL_RECORD", problem={
                "byte_offset": len(body), "tail_bytes": len(tail),
                "tail_sha256": hashlib.sha256(tail).hexdigest(), "error": f"{type(exc).__name__}: {exc}"[:200]})
    report["rows"] = rows
    report["records"] = len(rows)
    report["last_event_id"] = _record_id(rows[-1]) if rows else None
    return report


def read_audit_log(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    path = audit_log_path(store, match_id)
    raw = path.read_bytes() if path.is_file() else b""
    return {**inspect_audit_bytes(raw), "raw": raw, "path": path}


def public_log_state(log: Dict[str, Any]) -> Dict[str, Any]:
    return {key: log[key] for key in ("status", "sha256", "bytes", "records", "last_event_id", "problem")}


def ensure_log_writable(log: Dict[str, Any]) -> None:
    if log["status"] in WRITABLE_LOG_STATES:
        return
    recoverable = log["status"] == "TORN_FINAL_RECORD"
    raise IdentityTransactionError(
        "AUTHORITATIVE_LOG_RECOVERY_REQUIRED",
        f"The identity audit log is {log['status']}; identity mutations are blocked until it is recovered. "
        + ("Run POST /api/matches/{match_id}/identity/recovery with action=quarantine_torn_audit_tail."
           if recoverable else "No automatic recovery exists for a malformed interior record; inspect it manually."),
        http_status=409,
        details={"audit_log": public_log_state(log), "automatic_recovery_available": False,
                 "explicit_recovery_action": "quarantine_torn_audit_tail" if recoverable else None},
    )


def durable_append(path: Path, data: bytes, *, terminate_existing: bool = False) -> None:
    """Append bytes and fsync: the commit point of an identity decision."""
    path.parent.mkdir(parents=True, exist_ok=True)
    created = not path.exists()
    with open(path, "ab") as fh:
        fh.write((b"\n" if terminate_existing else b"") + data)
        fh.flush()
        os.fsync(fh.fileno())
    if created and os.name != "nt":  # make the new directory entry durable (not possible on Windows)
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def encode_record(row: Dict[str, Any]) -> bytes:
    data = json.dumps(row).encode("utf-8")
    if b"\n" in data:  # json.dumps escapes control characters; this guards the record-boundary invariant
        raise ValueError("Identity record encoding produced a newline.")
    return data + b"\n"


def append_authoritative_record(store: LocalStorageService, match_id: str, row: Dict[str, Any], *,
                                expected_sha256: str) -> Dict[str, Any]:
    """Append one record (commit point) after re-verifying the log under the writer lock.

    ``expected_sha256`` is the checksum of the log the caller validated against; a different log means another
    writer committed first and the caller must revalidate (``StaleAuditLog``)."""
    with identity_write_section(store, match_id):
        log = read_audit_log(store, match_id)
        ensure_log_writable(log)
        if log["sha256"] != expected_sha256:
            raise StaleAuditLog(log)
        data = encode_record(row)
        terminate = log["status"] == "UNTERMINATED_COMPLETE_FINAL_RECORD"
        start = perf_counter()
        durable_append(log["path"], data, terminate_existing=terminate)
        new_raw = log["raw"] + (b"\n" if terminate else b"") + data
        return {"audit_sequence": log["records"] + 1, "audit_sha256_before": log["sha256"],
                "audit_sha256_after": hashlib.sha256(new_raw).hexdigest(), "audit_bytes_after": len(new_raw),
                "append_seconds": round(perf_counter() - start, 6),
                "log_repair": "NEWLINE_TERMINATED_COMPLETE_FINAL_RECORD" if terminate else None}


class StaleAuditLog(Exception):
    def __init__(self, log: Dict[str, Any]):
        super().__init__("Identity audit log changed since validation.")
        self.log = log


def quarantine_torn_audit_tail(store: LocalStorageService, match_id: str, *, expected_audit_sha256: str,
                               reviewer: str) -> Dict[str, Any]:
    """Explicit operator recovery for ``TORN_FINAL_RECORD``: preserve the exact trailing bytes, then cut them.

    Only an incomplete, non-newline-terminated, unparseable tail is ever removed (it cannot be a committed event).
    The original bytes are written (and fsynced) to ``reviews/quarantine/`` before the log is truncated."""
    with identity_write_section(store, match_id):
        log = read_audit_log(store, match_id)
        if log["status"] != "TORN_FINAL_RECORD":
            raise IdentityTransactionError(
                "NO_TORN_TAIL_TO_RECOVER" if log["status"] in WRITABLE_LOG_STATES else "MANUAL_RECOVERY_REQUIRED",
                f"Audit log status is {log['status']}; quarantine_torn_audit_tail only applies to TORN_FINAL_RECORD.",
                http_status=409, details={"audit_log": public_log_state(log)})
        if log["sha256"] != expected_audit_sha256:
            raise IdentityTransactionError("STALE_AUDIT_CHECKSUM", "The audit log changed; re-read its status first.",
                                           http_status=409, details={"audit_log": public_log_state(log)})
        raw, cut = log["raw"], log["problem"]["byte_offset"]
        tail = raw[cut:]
        qdir = log["path"].parent / QUARANTINE_DIR
        qdir.mkdir(parents=True, exist_ok=True)
        stamp = _utc_now().replace(":", "").replace("-", "")
        base = f"torn_tail_{stamp}_{hashlib.sha256(tail).hexdigest()[:16]}"
        record = {
            "schema_version": "1.0.0", "match_id": match_id, "policy": "QUARANTINE_TORN_FINAL_RECORD",
            "reason": "Trailing bytes were not a complete newline-terminated record (never committed).",
            "original_audit_sha256": log["sha256"], "original_audit_bytes": len(raw), "truncated_at_byte": cut,
            "tail_sha256": hashlib.sha256(tail).hexdigest(), "tail_bytes": len(tail),
            "tail_base64": base64.b64encode(tail).decode("ascii"), "recovered_by": reviewer, "recovered_at": _utc_now(),
            "recovered_audit_sha256": hashlib.sha256(raw[:cut]).hexdigest(),
        }
        for name, payload in ((base + ".bin", tail), (base + ".json", json.dumps(record, indent=2).encode())):
            with open(qdir / name, "xb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        with open(log["path"], "r+b") as fh:
            fh.truncate(cut)
            fh.flush()
            os.fsync(fh.fileno())
        after = read_audit_log(store, match_id)
        return {"action": "quarantine_torn_audit_tail", "quarantine_record": f"reviews/{QUARANTINE_DIR}/{base}.json",
                "quarantined_bytes": len(tail), "audit_log_before": public_log_state(log),
                "audit_log_after": public_log_state(after)}


# ---------------------------------------------------------------------------------------------------------------
# Derived projections after the commit point (each step can fail independently; the event stays committed)
# ---------------------------------------------------------------------------------------------------------------
def _project_decisions_step(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    from .human_review import rebuild_decisions_from_audit

    report = rebuild_decisions_from_audit(match_id, repair=True, store=store)
    if report["status"] == "CORRUPT_AUTHORITATIVE_HISTORY":
        raise RuntimeError("Authoritative history is corrupt; decisions.json not rebuilt.")
    return {"status": report["status"], "repaired_jobs": report.get("repaired_jobs", []),
            "seconds": round(report.get("seconds", 0.0), 6)}


def _project_canonical_step(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    from .canonical_store import CanonicalIdentityStore

    result = CanonicalIdentityStore(match_id, store=store).rebuild()
    return {"outcome": result["outcome"], "revision": result["revision"], "seconds": round(result["seconds"], 6),
            "build_seconds": round(result.get("build_seconds", 0.0), 6)}


def _project_memory_step(store: LocalStorageService, match_id: str, job_id: Optional[str]) -> Dict[str, Any]:
    from .player_memory import refresh_player_memory

    summary = refresh_player_memory(store, match_id, job_id)
    health = summary.get("memory_health")
    if health in ("NEEDS_REBUILD", "CORRUPT"):
        raise RuntimeError(f"Identity memory refresh failed ({health}); a rebuild marker was recorded.")
    refresh = summary.get("refresh") or {}
    return {"memory_health": health, "initialized": bool(summary.get("initialized")),
            "memory_revision": summary.get("memory_revision"), "refresh_path": refresh.get("refresh_path"),
            "refresh_reason": refresh.get("reason"), "gallery_rebuilt": refresh.get("gallery_rebuilt"),
            "confirmed_prototype_count": summary.get("confirmed_prototype_count"),
            "seconds": round(summary.get("update_seconds", 0.0), 6), "summary": summary}


def publish_identity_projections(store: LocalStorageService, match_id: str, *, job_id: Optional[str] = None,
                                 include_memory: bool = True) -> Dict[str, Any]:
    """Bring every derived projection in line with the committed log (idempotent; safe to repeat)."""
    start = perf_counter()
    steps: Dict[str, Any] = {}
    errors: List[Dict[str, str]] = []
    plan = [("decisions", lambda: _project_decisions_step(store, match_id)),
            ("canonical", lambda: _project_canonical_step(store, match_id))]
    if include_memory:
        plan.append(("memory", lambda: _project_memory_step(store, match_id, job_id)))
    for name, step in plan:
        try:
            steps[name] = step()
        except Exception as exc:  # the event is committed: report, never raise
            steps[name] = {"status": "FAILED"}
            errors.append({"projection": name, "error": f"{type(exc).__name__}: {exc}"[:300]})
    return {"status": "CONSISTENT" if not errors else "RECOVERY_REQUIRED", "steps": steps, "errors": errors,
            "seconds": round(perf_counter() - start, 6)}


def identity_projection_status(store: LocalStorageService, match_id: str, *, include_memory: bool = True) -> Dict[str, Any]:
    """Read-only provenance check of every derived projection against the authoritative log."""
    from .canonical_store import CanonicalIdentityStore
    from .human_review import rebuild_decisions_from_audit

    store.get_match(match_id)
    log = read_audit_log(store, match_id)
    out: Dict[str, Any] = {"match_id": match_id, "audit_log": public_log_state(log)}
    decisions = rebuild_decisions_from_audit(match_id, repair=False, store=store)
    out["decisions"] = {"status": decisions["status"],
                        "jobs": {j: {k: v for k, v in e.items() if not k.startswith("_")}
                                 for j, e in decisions["jobs"].items()}}
    cstore = CanonicalIdentityStore(match_id, store=store)
    loaded = cstore.load()
    canonical = {"status": loaded["status"], "revision": loaded.get("revision"), "error": loaded.get("error")}
    if loaded.get("content"):
        canonical.update(last_event_id=loaded["content"].get("last_event_id"),
                         event_count=loaded["content"].get("event_count"),
                         event_log_sha256=(loaded["content"].get("dependencies") or {}).get("event_log_sha256"))
    canonical["current_revision"] = cstore.revision_of(cstore.dependencies())
    out["canonical"] = canonical
    if include_memory:
        from .player_memory import PlayerIdentityMemory

        manifest, health = PlayerIdentityMemory(match_id, store=store)._load()
        out["memory"] = {"memory_health": health,
                         "memory_revision": manifest.get("memory_revision") if manifest else None,
                         "built_from_audit_sha256": (manifest or {}).get("inputs", {}).get("review"),
                         "last_review_id": (manifest or {}).get("last_review_id")}
    lagging = []
    if log["status"] not in WRITABLE_LOG_STATES:
        overall = "AUTHORITATIVE_LOG_RECOVERY_REQUIRED"
    else:
        if decisions["status"] == "DIVERGENCE_DETECTED":
            lagging.append("decisions")
        if canonical["status"] in ("STALE", "CORRUPT") or (canonical["status"] == "NOT_BUILT" and log["records"]):
            lagging.append("canonical")
        if include_memory and out["memory"]["memory_health"] in ("STALE", "NEEDS_REBUILD", "CORRUPT"):
            lagging.append("memory")
        overall = "RECOVERY_REQUIRED" if lagging else "CONSISTENT"
    out["status"], out["lagging_projections"] = overall, lagging
    return out


# ---------------------------------------------------------------------------------------------------------------
# Identity event submission (schema 2.0.0)
# ---------------------------------------------------------------------------------------------------------------
class TrackletInput(BaseModel):
    """A tracklet reference: ``tracklet_id`` (``trk_0015``) and/or ``source_track_id`` (15). ``job_id`` defaults to
    the request job; a different job is only meaningful for merge/split references to cross-job identities."""

    tracklet_id: Optional[str] = Field(None, min_length=1, max_length=64)
    source_track_id: Optional[int] = Field(None, ge=0)
    job_id: Optional[str] = Field(None, min_length=1, max_length=64)


class IdentityEventSubmission(BaseModel):
    event_type: IdentityEventType
    job_id: str = Field(..., min_length=1, max_length=64, description="Source CV job (required, D8).")
    idempotency_key: str = Field(..., min_length=8, max_length=128)
    reviewer: str = Field(..., min_length=1, max_length=120)
    subject: Optional[TrackletInput] = None
    object: Optional[TrackletInput] = None
    canonical_identity_id: Optional[str] = Field(None, max_length=64)
    other_canonical_identity_id: Optional[str] = Field(None, max_length=64)
    roster_player_id: Optional[str] = Field(None, max_length=64)
    departing_members: List[TrackletInput] = Field(default_factory=list)
    revokes_event_id: Optional[str] = Field(None, max_length=128)
    acknowledge_conflict: bool = False
    expected_canonical_revision: Optional[str] = Field(None, max_length=64)
    candidate_id: Optional[str] = Field(None, max_length=128)
    reconciliation_run_id: Optional[str] = Field(None, max_length=128)
    notes: Optional[str] = Field(None, max_length=2000)


def event_id_for(match_id: str, idempotency_key: str) -> str:
    return EVENT_ID_PREFIX + hashlib.sha256(f"{match_id}\x00{idempotency_key}".encode()).hexdigest()[:24]


def request_fingerprint(submission: IdentityEventSubmission) -> str:
    material = submission.model_dump(mode="json", exclude={"idempotency_key", "expected_canonical_revision"})
    return hashlib.sha256(json_bytes(material)).hexdigest()


def _fail(code: str, message: str, status: int = 409, **details: Any) -> IdentityTransactionError:
    return IdentityTransactionError(code, message, http_status=status, details=details)


def _conflict_key(conflict: Dict[str, Any]) -> str:
    return json.dumps({k: conflict.get(k) for k in ("type", "tracklets", "roster_player_ids", "roster_player_id",
                                                     "conflicting_event_ids")}, sort_keys=True)


def _warning_key(warning: Dict[str, Any]) -> str:
    return json.dumps({k: warning.get(k) for k in ("type", "tracklets")}, sort_keys=True)


def _node(ref: TrackletRef) -> Tuple[str, str]:
    return ref.job_id, ref.tracklet_id


class _Context:
    """Validation inputs pinned to one exact log snapshot."""

    def __init__(self, store: LocalStorageService, match_id: str):
        from .canonical_store import CanonicalIdentityStore, canonical_jobs

        self.store, self.match_id = store, match_id
        self.cstore = CanonicalIdentityStore(match_id, store=store)
        self.log = read_audit_log(store, match_id)
        self.deps = self.cstore.dependencies()
        self.revision = self.cstore.revision_of(self.deps)
        if self.deps["event_log_sha256"] != self.log["sha256"]:
            raise StaleAuditLog(self.log)
        loaded = self.cstore.load(check_current=False)
        if loaded["status"] == "READY" and loaded["revision"] == self.revision:
            self.before = loaded["content"]
        else:
            # Phase 8C: reuse an in-memory projection already computed for exactly these dependencies (the revision
            # is the checksum of every input, and the projection is a pure function of them).
            from . import canonical_store as _cs

            key = (str(store.root), match_id, self.revision)
            with _cs._EPHEMERAL_LOCK:
                cached = _cs._EPHEMERAL.get(key)
            if cached is None:
                cached = self.cstore.compute(self.deps, raw=self.log["raw"])
                with _cs._EPHEMERAL_LOCK:
                    _cs._EPHEMERAL[key] = cached
                    while len(_cs._EPHEMERAL) > 16:
                        _cs._EPHEMERAL.popitem(last=False)
            self.before = cached
        self.jobs = canonical_jobs(store, match_id)
        self.universe = {(job, row["tracklet_id"]): row for job, rows in (self.before.get("tracklets") or {}).items()
                         for row in rows}
        self.by_cid = {r["canonical_identity_id"]: r for r in self.before["identities"]}
        self.allocations = {a["canonical_identity_id"]: a for a in self.before["allocations"]}

    def simulate(self, event: IdentityEvent) -> Dict[str, Any]:
        return self.cstore.compute(self.deps, raw=self.log["raw"], extra_events=[event])

    # -- reference resolution ---------------------------------------------------------------------------------
    def ref(self, item: Optional[TrackletInput], default_job: str, role: str) -> TrackletRef:
        if item is None or (item.tracklet_id is None and item.source_track_id is None):
            raise _fail("TRACKLET_REFERENCE_REQUIRED", f"'{role}' needs tracklet_id or source_track_id.", 422)
        job = item.job_id or default_job
        if job not in self.jobs:
            raise _fail("JOB_NOT_ELIGIBLE", f"Job '{job}' is not a completed CV job of this match with Stage 9 output.",
                        404 if job not in {j["job_id"] for j in self.store.list_match_jobs(self.match_id)} else 409,
                        job_id=job)
        tid = item.tracklet_id or make_tracklet_id(int(item.source_track_id))
        row = self.universe.get((job, tid))
        if row is None:
            raise _fail("TRACKLET_NOT_FOUND", f"Tracklet '{tid}' does not exist in job '{job}' (Stage 9).", 404,
                        job_id=job, tracklet_id=tid, role=role)
        if item.source_track_id is not None and int(item.source_track_id) != int(row["source_track_id"]):
            raise _fail("TRACKLET_REFERENCE_MISMATCH", f"source_track_id {item.source_track_id} does not match {tid}.",
                        422, job_id=job, tracklet_id=tid, role=role)
        return TrackletRef(job_id=job, tracklet_id=tid, source_track_id=int(row["source_track_id"]))

    def active_identity(self, cid: Optional[str], role: str) -> Dict[str, Any]:
        if not cid:
            raise _fail("CANONICAL_IDENTITY_REQUIRED", f"'{role}' is required for this event type.", 422)
        alloc = self.allocations.get(cid)
        if alloc is None:
            raise _fail("CANONICAL_IDENTITY_NOT_FOUND", f"Canonical identity '{cid}' does not exist.", 404,
                        canonical_identity_id=cid)
        current = cid
        while self.allocations[current]["status"] == "SUPERSEDED":
            current = self.allocations[current]["superseded_by_canonical_identity_id"]
        if current not in self.by_cid:
            raise _fail("CANONICAL_IDENTITY_NOT_ACTIVE", f"Canonical identity '{cid}' is retired.", 409,
                        canonical_identity_id=cid, allocation_status=self.allocations[current]["status"])
        return self.by_cid[current]

    def member_in_job(self, identity: Dict[str, Any], job_id: str, role: str) -> TrackletRef:
        members = [m for m in identity["members"] if m["job_id"] == job_id]
        if not members:
            raise _fail("JOB_SCOPE_MISMATCH", f"Identity {identity['canonical_identity_id']} has no member in job "
                        f"'{job_id}'; give '{role}' explicitly.", 422)
        first = min(members, key=lambda m: m["tracklet_id"])
        return TrackletRef(**first)


def _build_event(ctx: _Context, sub: IdentityEventSubmission, event_id: str, fingerprint: str) -> IdentityEvent:
    et, job = sub.event_type, sub.job_id
    fields: Dict[str, Any] = {}
    if et in (IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS):
        subject = ctx.ref(sub.subject, job, "subject")
        obj = ctx.ref(sub.object, job, "object")
        if subject.job_id != job or obj.job_id != job:
            raise _fail("CROSS_JOB_PAIR_UNSUPPORTED", "Tracklet links are job-scoped: both tracklets must belong to "
                        f"job '{job}'. Use merge_identities for cross-job identities.", 422)
        if _node(subject) == _node(obj):
            raise _fail("SELF_RELATION", "A tracklet cannot be related to itself.", 422)
        fields.update(subject=subject, object_tracklet=obj)
    elif et == IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER:
        identity = ctx.active_identity(sub.canonical_identity_id, "canonical_identity_id")
        if not sub.roster_player_id:
            raise _fail("ROSTER_PLAYER_REQUIRED", "assign_identity_to_roster requires roster_player_id.", 422)
        from .roster_manager import RosterManager

        roster = RosterManager(ctx.store).read_roster(ctx.match_id)
        player = next((p for p in roster.players if p.player_id == sub.roster_player_id), None)
        if player is None:
            raise _fail("ROSTER_PLAYER_NOT_FOUND", f"Roster player '{sub.roster_player_id}' does not exist.", 404)
        if player.status != "active":
            raise _fail("ROSTER_PLAYER_NOT_ACTIVE", f"Roster player '{sub.roster_player_id}' is archived.", 409)
        subject = ctx.ref(sub.subject, job, "subject") if sub.subject else ctx.member_in_job(identity, job, "subject")
        if subject.job_id != job or _node(subject) not in {(m["job_id"], m["tracklet_id"]) for m in identity["members"]}:
            raise _fail("SUBJECT_NOT_IDENTITY_MEMBER", "The subject must be a member of the identity in the request "
                        "job.", 422)
        fields.update(subject=subject, canonical_identity_id=identity["canonical_identity_id"],
                      roster_player_id=player.player_id)
    elif et == IdentityEventType.MERGE_IDENTITIES:
        a = ctx.active_identity(sub.canonical_identity_id, "canonical_identity_id")
        b = ctx.active_identity(sub.other_canonical_identity_id, "other_canonical_identity_id")
        if a["canonical_identity_id"] == b["canonical_identity_id"]:
            raise _fail("MERGE_SAME_IDENTITY", "Both references resolve to the same canonical identity.", 409,
                        canonical_identity_id=a["canonical_identity_id"])
        subject = ctx.ref(sub.subject, job, "subject") if sub.subject else ctx.member_in_job(a, job, "subject")
        if sub.object:
            obj = ctx.ref(sub.object, job, "object")
        else:
            obj = TrackletRef(**min(b["members"], key=lambda m: (m["job_id"] != job, m["job_id"], m["tracklet_id"])))
        fields.update(subject=subject, object_tracklet=obj, canonical_identity_id=a["canonical_identity_id"],
                      other_canonical_identity_id=b["canonical_identity_id"])
    elif et == IdentityEventType.SPLIT_IDENTITY:
        identity = ctx.active_identity(sub.canonical_identity_id, "canonical_identity_id")
        if not sub.departing_members:
            raise _fail("DEPARTING_MEMBERS_REQUIRED", "split_identity requires departing_members.", 422)
        departing = [ctx.ref(item, job, "departing_members") for item in sub.departing_members]
        if len({_node(r) for r in departing}) != len(departing):
            raise _fail("DUPLICATE_DEPARTING_MEMBER", "departing_members contains a duplicate.", 422)
        in_job = [r for r in departing if r.job_id == job]
        if not in_job:
            raise _fail("JOB_SCOPE_MISMATCH", f"At least one departing member must belong to job '{job}'.", 422)
        subject = ctx.ref(sub.subject, job, "subject") if sub.subject else in_job[0]
        fields.update(subject=subject, canonical_identity_id=identity["canonical_identity_id"],
                      departing_members=departing)
    elif et == IdentityEventType.REVOKE:
        if not sub.revokes_event_id:
            raise _fail("REVOKE_TARGET_REQUIRED", "revoke requires revokes_event_id.", 422)
        target_row = next((row for row in ctx.log["rows"] if _record_id(row) == sub.revokes_event_id), None)
        if target_row is None:
            raise _fail("REVOKE_TARGET_NOT_FOUND", f"Event '{sub.revokes_event_id}' is not in the audit log.", 404)
        try:
            target = parse_identity_event(target_row)
        except (ValueError, KeyError, TypeError):
            raise _fail("REVOKE_TARGET_UNREADABLE", "The target event cannot be parsed.", 409) from None
        if target.event_type.value in {"confirm", "reject", "manual_assign", "reassign", "mark_unknown", "defer"}:
            raise _fail("REVOKE_TARGET_LEGACY_REVIEW", "Legacy review decisions are corrected with a new review "
                        "action (POST /reviews), not revoke.", 409)
        if target.event_type == IdentityEventType.REVOKE:
            raise _fail("REVOKE_TARGET_NOT_SUPPORTED", "A revoke cannot be revoked; submit the original decision "
                        "again instead.", 409)
        if target.job_id != job:
            raise _fail("REVOKE_SCOPE_MISMATCH", f"Event '{target.event_id}' belongs to job '{target.job_id}'.", 422)
        if target.event_id in set(ctx.before.get("revoked_event_ids") or []):
            raise _fail("ALREADY_REVOKED", f"Event '{target.event_id}' is already revoked.", 409)
        subject = ctx.ref(sub.subject, job, "subject") if sub.subject else target.subject
        fields.update(subject=subject, revokes_event_id=target.event_id)
    else:
        raise _fail("UNSUPPORTED_EVENT_TYPE", f"Event type '{et.value}' is not written by this endpoint; legacy "
                    "review actions use POST /reviews.", 422)
    try:
        return IdentityEvent(
            event_id=event_id, event_type=et, match_id=ctx.match_id, job_id=job,
            acknowledge_conflict=sub.acknowledge_conflict, reviewer=sub.reviewer, notes=sub.notes,
            timestamp=_utc_now(), idempotency_key=sub.idempotency_key, candidate_id=sub.candidate_id,
            reconciliation_run_id=sub.reconciliation_run_id,
            evidence_snapshot={"request_sha256": fingerprint, "api_route": IDENTITY_EVENT_API_ROUTE,
                               "pre_event_canonical_revision": ctx.revision, "pre_event_audit_sha256": ctx.log["sha256"],
                               "client_expected_canonical_revision": sub.expected_canonical_revision},
            **fields,
        )
    except ValidationError as exc:
        raise _fail("INVALID_EVENT", f"Event failed schema validation: {exc.errors()[0].get('msg')}", 422) from None


def _affected(ctx: _Context, event: IdentityEvent, after: Dict[str, Any]) -> Dict[str, Any]:
    nodes = {_node(event.subject)}
    if event.object_tracklet is not None:
        nodes.add(_node(event.object_tracklet))
    nodes |= {_node(r) for r in event.departing_members}
    cids = {c for c in (event.canonical_identity_id, event.other_canonical_identity_id) if c}
    if event.revokes_event_id:
        target = next((parse_identity_event(r) for r in ctx.log["rows"] if _record_id(r) == event.revokes_event_id))
        nodes.add(_node(target.subject))
        if target.object_tracklet is not None:
            nodes.add(_node(target.object_tracklet))
        nodes |= {_node(r) for r in target.departing_members}
        cids |= {c for c in (target.canonical_identity_id, target.other_canonical_identity_id) if c}
    for record in ctx.before["identities"]:
        if record["canonical_identity_id"] in cids:
            nodes |= {(m["job_id"], m["tracklet_id"]) for m in record["members"]}
    for record in ctx.before["identities"]:
        if any((m["job_id"], m["tracklet_id"]) in nodes for m in record["members"]):
            cids.add(record["canonical_identity_id"])
    after_records = [r for r in after["identities"]
                     if any((m["job_id"], m["tracklet_id"]) in nodes for m in r["members"])]
    before_status = {a["canonical_identity_id"]: a["status"] for a in ctx.before["allocations"]}
    changed_allocations = [a for a in after["allocations"] if before_status.get(a["canonical_identity_id"]) != a["status"]]
    affected_ids = sorted(cids | {r["canonical_identity_id"] for r in after_records}
                          | {a["canonical_identity_id"] for a in changed_allocations})
    return {"nodes": nodes, "after_records": after_records, "canonical_identity_ids": affected_ids}


def _identity_summary(record: Dict[str, Any]) -> Dict[str, Any]:
    return {"canonical_identity_id": record["canonical_identity_id"],
            "display_player_number": record["display_player_number"], "state": record["state"],
            "roster_player_id": record.get("roster_player_id"), "trusted": record.get("trusted"),
            "members": record["members"], "conflicts": record["conflicts"], "warnings": record.get("warnings", []),
            "aliases": record.get("aliases", [])}


def _validate_outcome(ctx: _Context, event: IdentityEvent, after: Dict[str, Any]) -> Dict[str, Any]:
    issues = [i for i in after["issues"] if i.get("event_id") == event.event_id]
    if issues:
        reason = issues[0]["reason"]
        if reason == "SPLIT_BLOCKED_STILL_CONNECTED":
            raise _fail("SPLIT_BLOCKED_BY_ACTIVE_RELATIONSHIP", "The departing members stay connected to the remaining "
                        "members through an active relationship (for example a shared roster binding). Revoke or "
                        "change that relationship first.", 409, projection_issues=issues)
        raise _fail("EVENT_NOT_APPLICABLE", f"The event cannot be applied: {reason}.", 409, projection_issues=issues)
    affected = _affected(ctx, event, after)
    before_conflicts = {_conflict_key(c) for r in ctx.before["identities"] for c in r["conflicts"]}
    new_conflicts = [c for r in after["identities"] for c in r["conflicts"] if _conflict_key(c) not in before_conflicts]
    before_warnings = {_warning_key(w) for r in ctx.before["identities"] for w in r.get("warnings", [])}
    new_warnings = [w for r in affected["after_records"] for w in r.get("warnings", [])
                    if _warning_key(w) not in before_warnings]
    ambiguous = [r for r in affected["after_records"] if r["state"] == "AMBIGUOUS"]
    et = event.event_type
    if et in POSITIVE_EVENT_TYPES and (ambiguous or new_conflicts):
        raise _fail("IDENTITY_CONFLICT", f"{et.value} would create or extend an AMBIGUOUS identity; it was not "
                    "recorded. acknowledge_conflict cannot override a hard conflict.", 409,
                    new_conflicts=new_conflicts,
                    resulting_identities=[_identity_summary(r) for r in ambiguous])
    if et in (IdentityEventType.SPLIT_IDENTITY, IdentityEventType.REVOKE) and new_conflicts:
        raise _fail("IDENTITY_CONFLICT", f"{et.value} would introduce a new identity conflict; it was not recorded.",
                    409, new_conflicts=new_conflicts)
    unacknowledged = [w for w in new_warnings if w.get("type") in ACKNOWLEDGEABLE_WARNINGS]
    if et in POSITIVE_EVENT_TYPES and unacknowledged and not event.acknowledge_conflict:
        raise _fail("ACKNOWLEDGEMENT_REQUIRED", "The resulting identity has temporal warnings that need explicit "
                    "acknowledgement (acknowledge_conflict=true); they are recorded with the event.", 409,
                    warnings=unacknowledged)
    return {**affected, "new_conflicts": new_conflicts, "new_warnings": new_warnings}


def _find_by_key(rows: Sequence[Dict[str, Any]], key: str) -> Optional[Dict[str, Any]]:
    return next((row for row in rows if row.get("idempotency_key") == key), None)


def _state_for(store: LocalStorageService, match_id: str, identity_ids: Sequence[str],
               nodes: Sequence[Tuple[str, str]]) -> Dict[str, Any]:
    """Resulting state from the persisted projection when it is current, otherwise a side-effect-free computation."""
    from .canonical_store import CanonicalIdentityStore

    projection = CanonicalIdentityStore(match_id, store=store).current()
    content = projection["content"]
    by_cid = {r["canonical_identity_id"]: r for r in content["identities"]}
    alloc = {a["canonical_identity_id"]: a for a in content["allocations"]}
    rows = {(job, row["tracklet_id"]): row for job, items in content["tracklets"].items() for row in items}
    identities, allocations = [], []
    seen = set()
    for cid in identity_ids:
        if cid in by_cid and cid not in seen:
            identities.append(_identity_summary(by_cid[cid]))
            seen.add(cid)
        elif cid in alloc:
            allocations.append({k: alloc[cid][k] for k in ("canonical_identity_id", "display_player_number", "status",
                                                           "superseded_by_canonical_identity_id",
                                                           "retired_by_event_id")})
    return {"canonical_revision": projection["revision"], "canonical_projection_source": projection["source"],
            "canonical_persisted_status": projection["persisted_status"],
            "identities": identities, "inactive_allocations": allocations,
            "tracklets": [{"job_id": j, **{k: rows[(j, t)].get(k) for k in (
                "tracklet_id", "source_track_id", "state", "canonical_identity_id", "display_player_number",
                "roster_player_id")}} for j, t in sorted(nodes) if (j, t) in rows]}


def _response(store: LocalStorageService, match_id: str, row: Dict[str, Any], *, commit: Optional[Dict[str, Any]],
              projections: Dict[str, Any], replay: bool, validation: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    event = parse_identity_event(row)
    nodes = {_node(event.subject)} | ({_node(event.object_tracklet)} if event.object_tracklet else set()) | \
        {_node(r) for r in event.departing_members}
    ids = list((validation or {}).get("canonical_identity_ids") or [])
    try:
        state = _state_for(store, match_id, ids, sorted((validation or {}).get("nodes") or nodes))
        if not ids:
            state = _state_for(store, match_id, sorted({t["canonical_identity_id"] for t in state["tracklets"]
                                                        if t.get("canonical_identity_id")}),
                               sorted(nodes))
    except (StorageError, OSError, ValueError, KeyError) as exc:
        state = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    memory = (projections.get("steps") or {}).get("memory") or {}
    canonical = (projections.get("steps") or {}).get("canonical") or {}
    return {
        "ok": True,
        "commit_status": "ALREADY_COMMITTED" if replay else "COMMITTED",
        "idempotent_replay": replay,
        "event_id": event.event_id,
        "event_type": event.event_type.value,
        "match_id": match_id,
        "job_id": event.job_id,
        "idempotency_key": event.idempotency_key,
        "event": row,
        "commit": commit,
        "affected_canonical_identity_ids": ids or [i["canonical_identity_id"] for i in state.get("identities", [])],
        "resulting_state": state,
        "canonical_revision": canonical.get("revision") or state.get("canonical_revision"),
        "memory_revision": memory.get("memory_revision"),
        "memory_health": memory.get("memory_health"),
        "new_conflicts": (validation or {}).get("new_conflicts", []),
        "new_warnings": (validation or {}).get("new_warnings", []),
        "projection_status": projections["status"],
        "projection_recovery_required": projections["status"] not in ("CONSISTENT", "DEFERRED"),
        "projections": {k: {kk: vv for kk, vv in v.items() if kk != "summary"} for k, v in projections["steps"].items()},
        "projection_errors": projections["errors"],
    }


DEFERRED_PROJECTIONS: Dict[str, Any] = {"status": "DEFERRED", "steps": {}, "errors": []}


def validate_identity_event(match_id: str, submission: IdentityEventSubmission, *,
                            store: Optional[LocalStorageService] = None) -> Dict[str, Any]:
    """Phase 8C dry run (``POST /identity/events/validate``): exactly the validation of ``submit_identity_event``
    against the current log snapshot, without appending anything. Refusals raise the same coded errors; an accepted
    submission returns the simulated affected identities. Never writes; the simulated result is not authoritative."""
    st = store or get_local_store()
    st.get_match(match_id)
    try:
        st.get_job(submission.job_id, match_id=match_id)
    except StorageNotFoundError:
        raise _fail("JOB_NOT_FOUND", f"Job '{submission.job_id}' does not belong to match '{match_id}'.", 404) from None
    if submission.event_type not in SUPPORTED_EVENT_TYPES:
        raise _fail("UNSUPPORTED_EVENT_TYPE", f"Event type '{submission.event_type.value}' is not written by this "
                    "endpoint; legacy review actions use POST /reviews.", 422)
    fingerprint = request_fingerprint(submission)
    for _ in range(MAX_ATTEMPTS):
        try:
            ctx = _Context(st, match_id)
        except StaleAuditLog:
            continue
        existing = _find_by_key(ctx.log["rows"], submission.idempotency_key)
        if existing is not None:
            recorded = (existing.get("evidence_snapshot") or {}).get("request_sha256")
            return {"valid": recorded == fingerprint, "would_commit": False,
                    "outcome": "ALREADY_COMMITTED" if recorded == fingerprint else "IDEMPOTENCY_KEY_REUSED",
                    "event_id": _record_id(existing), "canonical_revision": ctx.revision}
        if submission.expected_canonical_revision and submission.expected_canonical_revision != ctx.revision:
            raise _fail("STALE_CANONICAL_REVISION", "The canonical projection changed since the operator view was "
                        "loaded; reload and resubmit.", 409,
                        expected_canonical_revision=submission.expected_canonical_revision,
                        current_canonical_revision=ctx.revision)
        event = _build_event(ctx, submission, event_id_for(match_id, submission.idempotency_key), fingerprint)
        after = ctx.simulate(event)
        validation = _validate_outcome(ctx, event, after)
        return {"valid": True, "would_commit": True, "outcome": "VALID", "authoritative": False,
                "event_type": event.event_type.value, "canonical_revision": ctx.revision,
                "affected_canonical_identity_ids": [cid for cid in validation["canonical_identity_ids"]
                                                    if any(r["canonical_identity_id"] == cid for r in ctx.before["identities"])],
                "simulated_identities": [{k: v for k, v in _identity_summary(r).items() if k != "canonical_identity_id"}
                                         | {"existing_canonical_identity_id": r["canonical_identity_id"]
                                            if r["canonical_identity_id"] in ctx.by_cid else None}
                                         for r in validation["after_records"]],
                "new_conflicts": validation["new_conflicts"], "new_warnings": validation["new_warnings"]}
    raise _fail("WRITE_CONTENTION", "Identity inputs kept changing during validation. Retry.", 503)


def submit_identity_event(match_id: str, submission: IdentityEventSubmission, *,
                          store: Optional[LocalStorageService] = None,
                          publish_projections: bool = True) -> Tuple[int, Dict[str, Any]]:
    """Validate, commit (event-first) and project one schema-2 identity event. Returns (HTTP status, body).

    ``publish_projections=False`` (Phase 8C group-review batches only) commits the event but leaves the projection
    refresh to the caller, which publishes once after its last event; the response then reports
    ``projection_status=DEFERRED``. The commit point and validation are identical."""
    st = store or get_local_store()
    st.get_match(match_id)
    try:
        st.get_job(submission.job_id, match_id=match_id)
    except StorageNotFoundError:
        raise _fail("JOB_NOT_FOUND", f"Job '{submission.job_id}' does not belong to match '{match_id}'.", 404) from None
    if submission.event_type not in SUPPORTED_EVENT_TYPES:
        raise _fail("UNSUPPORTED_EVENT_TYPE", f"Event type '{submission.event_type.value}' is not written by this "
                    "endpoint; legacy review actions use POST /reviews.", 422)
    fingerprint = request_fingerprint(submission)
    event_id = event_id_for(match_id, submission.idempotency_key)
    started = perf_counter()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            ctx = _Context(st, match_id)
        except StaleAuditLog:
            continue
        except StorageError as exc:
            if "changed while" in str(exc):
                continue
            raise
        ensure_log_writable(ctx.log)
        existing = _find_by_key(ctx.log["rows"], submission.idempotency_key)
        if existing is not None:
            return _replay(st, match_id, existing, fingerprint, publish_projections=publish_projections)
        if submission.expected_canonical_revision and submission.expected_canonical_revision != ctx.revision:
            raise _fail("STALE_CANONICAL_REVISION", "The canonical projection changed since the operator view was "
                        "loaded; reload and resubmit.", 409, expected_canonical_revision=submission.expected_canonical_revision,
                        current_canonical_revision=ctx.revision)
        event = _build_event(ctx, submission, event_id, fingerprint)
        validation = _validate_outcome(ctx, event, ctx.simulate(event))
        row = event.model_dump(mode="json")
        try:
            with identity_write_section(st, match_id):
                if ctx.cstore.dependencies() != ctx.deps:  # roster / Stage 9 / log changed after validation
                    continue
                commit = append_authoritative_record(st, match_id, row, expected_sha256=ctx.log["sha256"])
        except StaleAuditLog:
            continue
        commit.update(attempts=attempt, validate_and_commit_seconds=round(perf_counter() - started, 6))
        projections = (publish_identity_projections(st, match_id, job_id=event.job_id) if publish_projections
                       else DEFERRED_PROJECTIONS)
        return 201, _response(st, match_id, row, commit=commit, projections=projections, replay=False,
                              validation=validation)
    raise _fail("WRITE_CONTENTION", "Identity inputs kept changing during validation; nothing was recorded. Retry.",
                503)


def _replay(st: LocalStorageService, match_id: str, existing: Dict[str, Any],
            fingerprint: str, *, publish_projections: bool = True) -> Tuple[int, Dict[str, Any]]:
    recorded = (existing.get("evidence_snapshot") or {}).get("request_sha256")
    if recorded != fingerprint:
        raise _fail("IDEMPOTENCY_KEY_REUSED", "This idempotency key was already used for a different request.", 409,
                    original_event_id=_record_id(existing))
    projections = (publish_identity_projections(st, match_id, job_id=existing.get("job_id")) if publish_projections
                   else DEFERRED_PROJECTIONS)
    return 200, _response(st, match_id, existing, commit=None, projections=projections, replay=True, validation=None)


def recover_match_identity(store: LocalStorageService, match_id: str, *, action: str, reviewer: str,
                           expected_audit_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Explicit recovery entry point (``POST /identity/recovery``)."""
    store.get_match(match_id)
    if action == "rebuild_projections":
        log = read_audit_log(store, match_id)
        ensure_log_writable(log)
        return {"action": action, "audit_log": public_log_state(log),
                "projections": publish_identity_projections(store, match_id),
                "status_after": identity_projection_status(store, match_id)}
    if action == "quarantine_torn_audit_tail":
        if not expected_audit_sha256:
            raise _fail("EXPECTED_AUDIT_CHECKSUM_REQUIRED", "quarantine_torn_audit_tail requires expected_audit_sha256 "
                        "(from GET /identity/projection-status).", 422)
        result = quarantine_torn_audit_tail(store, match_id, expected_audit_sha256=expected_audit_sha256,
                                            reviewer=reviewer)
        result["projections"] = publish_identity_projections(store, match_id)
        return result
    raise _fail("UNSUPPORTED_RECOVERY_ACTION", f"Unknown recovery action '{action}'.", 422)

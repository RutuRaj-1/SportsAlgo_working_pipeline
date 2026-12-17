"""Phase 8C: group-level Human Review of machine grouping proposals.

Machine proposal groups (``identity_proposals``, Phase 7B/8A) are never authoritative. This module turns an explicit
human decision about one group into authoritative identity events **only** through the Phase 6 event-first
transaction service (``identity_transactions.submit_identity_event``); it has no event writer of its own.

* **Review plan** (``build_review_plan``): the exact operations a decision would commit, validated as a whole. Every
  planned event is simulated together against one pinned canonical snapshot, so a group whose members are pairwise
  compatible but globally conflicting (transitive cannot-link, genuine co-presence, roster bindings) is refused.
  A selection that the chosen relationships do not connect is reported as disconnected components; no bridging link
  is ever invented (a human may add one explicitly through ``additional_links``).
* **Batch** (``commit_group_review``): one durable execution journal per idempotency key
  (``matches/<m>/identity_review/batches/<grb_…>.json``). Operations are committed one by one, each with a
  deterministic idempotency key, so a batch is **not** atomic: an interrupted batch is reported as
  PARTIALLY_COMMITTED and resumes on an exact retry. Unrelated identity changes between operations trigger a full
  revalidation before anything else is committed. Committed events are never silently revoked.
* **Dispositions** (``record_disposition``): non-authoritative review state (exclude a member, reject or defer a
  relationship or a whole proposal, reopen) in an append-only journal (``identity_review/dispositions.jsonl``).
  Rejection and deferral never create negative identity evidence; DIFFERENT_PERSON is an explicit authoritative
  ``cannot_link_tracklets`` event committed through the transaction service.

Lock order: ``identity_review_batches`` (held for one batch execution) is outermost; it is never acquired while an
identity writer, generation or REVIEW_MEMORY lock is held.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field, field_validator

from src.storage.local_store import LocalStorageService, StorageError, StorageNotFoundError, _utc_now, get_local_store
from src.storage.process_lock import interprocess_lock

from .identity_events import IdentityEventType, parse_identity_event
from .identity_lock import identity_lock_path
from .identity_transactions import (
    ACKNOWLEDGEABLE_WARNINGS,
    IdentityEventSubmission,
    IdentityTransactionError,
    StaleAuditLog,
    _Context,
    _build_event,
    _conflict_key,
    _fail,
    _find_by_key,
    _record_id,
    _state_for,
    _warning_key,
    durable_append,
    ensure_log_writable,
    event_id_for,
    publish_identity_projections,
    read_audit_log,
    request_fingerprint,
    submit_identity_event,
)
from .rolling_memory import json_bytes
from .tracklet_layer import make_tracklet_id

SCHEMA_VERSION = "1.0.0"
REVIEW_DIR = "identity_review"
BATCH_DIR = "batches"
DISPOSITIONS_FILE = "dispositions.jsonl"
BATCH_PREFIX = "grb_"
DISPOSITION_PREFIX = "rdp_"
BATCH_LOCK = "identity_review_batches"
DISPOSITION_LOCK = "identity_review_dispositions"
MAX_REVALIDATIONS = 4

PLAN_COMMITTABLE = {"READY"}
TERMINAL_BATCH = {"COMMITTED", "ALREADY_COMMITTED", "RECOVERY_REQUIRED"}
DISPOSITION_ACTIONS = {
    "EXCLUDE_MEMBER": "tracklet", "RESTORE_MEMBER": "tracklet",
    "REJECT_RELATIONSHIP": "relationship", "DEFER_RELATIONSHIP": "relationship", "RESTORE_RELATIONSHIP": "relationship",
    "REJECT_PROPOSAL": "group", "DEFER_PROPOSAL": "group", "REOPEN_PROPOSAL": "group",
    "DIFFERENT_PERSON_RECORDED": "relationship_or_pair",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tid(value: str) -> str:
    """Accept ``trk_0015``, ``15`` or ``job/trk_0015`` (job-scoped key) and return ``trk_0015``."""
    value = str(value).strip()
    if "/" in value:
        value = value.split("/", 1)[1]
    return make_tracklet_id(int(value)) if value.isdigit() else value


class GroupReviewOutcome(Exception):
    """A batch result that is returned to the client as-is (status + body), including refusals."""

    def __init__(self, http_status: int, body: Dict[str, Any]):
        super().__init__(body.get("batch_status") or body.get("code"))
        self.http_status, self.body = http_status, body


# ---------------------------------------------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------------------------------------------
class GroupReviewRequest(BaseModel):
    """What the operator intends. Without ``proposal_run_id`` the plan is a MANUAL link set (``additional_links``)."""

    job_id: str = Field(..., min_length=1, max_length=64)
    proposal_run_id: Optional[str] = Field(None, max_length=64)
    proposal_group_id: Optional[str] = Field(None, max_length=64)
    selected_tracklet_ids: Optional[List[str]] = Field(None, max_length=500)
    excluded_tracklet_ids: List[str] = Field(default_factory=list, max_length=500)
    selected_relationship_ids: Optional[List[str]] = Field(None, max_length=2000)
    additional_links: List[Tuple[str, str]] = Field(default_factory=list, max_length=200)
    canonical_identity_id: Optional[str] = Field(None, max_length=64, description="Existing identity to extend.")
    acknowledge_warnings: bool = Field(False, description="Acknowledge synthetic-only overlap / unverified alignment "
                                                          "warnings. Never overrides a hard conflict.")

    @field_validator("selected_tracklet_ids", "excluded_tracklet_ids")
    @classmethod
    def _norm_ids(cls, value):
        return None if value is None else sorted({_tid(v) for v in value})

    @field_validator("additional_links")
    @classmethod
    def _norm_links(cls, value):
        out = set()
        for a, b in value:
            a, b = _tid(a), _tid(b)
            if a == b:
                raise ValueError("additional_links cannot relate a tracklet to itself.")
            out.add(tuple(sorted((a, b))))
        return sorted(out)

    def semantic(self) -> Dict[str, Any]:
        return self.model_dump(mode="json")


class GroupReviewCommit(GroupReviewRequest):
    reviewer: str = Field(..., min_length=1, max_length=120)
    idempotency_key: str = Field(..., min_length=8, max_length=128)
    expected_canonical_revision: str = Field(..., min_length=8, max_length=64)
    expected_proposal_content_sha256: Optional[str] = Field(None, max_length=64)
    notes: Optional[str] = Field(None, max_length=1500)

    def fingerprint(self) -> str:
        return _sha(json_bytes(self.model_dump(mode="json", exclude={"idempotency_key"})))


class DispositionRequest(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=64)
    proposal_run_id: str = Field(..., min_length=4, max_length=64)
    proposal_group_id: str = Field(..., min_length=1, max_length=64)
    action: str
    tracklet_id: Optional[str] = Field(None, max_length=64)
    relationship_id: Optional[str] = Field(None, max_length=64)
    reviewer: str = Field(..., min_length=1, max_length=120)
    idempotency_key: str = Field(..., min_length=8, max_length=128)
    notes: Optional[str] = Field(None, max_length=2000)

    @field_validator("action")
    @classmethod
    def _action(cls, value):
        value = str(value).upper()
        if value not in DISPOSITION_ACTIONS or value == "DIFFERENT_PERSON_RECORDED":
            raise ValueError(f"action must be one of {sorted(a for a in DISPOSITION_ACTIONS if a != 'DIFFERENT_PERSON_RECORDED')}.")
        return value


class DifferentPersonRequest(BaseModel):
    job_id: str = Field(..., min_length=1, max_length=64)
    tracklet_a: str = Field(..., min_length=1, max_length=64)
    tracklet_b: str = Field(..., min_length=1, max_length=64)
    reviewer: str = Field(..., min_length=1, max_length=120)
    idempotency_key: str = Field(..., min_length=8, max_length=120)
    expected_canonical_revision: Optional[str] = Field(None, max_length=64)
    proposal_run_id: Optional[str] = Field(None, max_length=64)
    proposal_group_id: Optional[str] = Field(None, max_length=64)
    relationship_id: Optional[str] = Field(None, max_length=64)
    notes: Optional[str] = Field(None, max_length=1500)


# ---------------------------------------------------------------------------------------------------------------
# Storage paths
# ---------------------------------------------------------------------------------------------------------------
def _review_root(store: LocalStorageService, match_id: str) -> Path:
    return store.safe_resolve(Path("matches") / store.validate_identifier(match_id, "match_id") / REVIEW_DIR)


def batch_id_for(match_id: str, idempotency_key: str) -> str:
    return BATCH_PREFIX + _sha(f"{match_id}\x00group-review\x00{idempotency_key}".encode())[:24]


def _batch_path(store: LocalStorageService, match_id: str, batch_id: str) -> Path:
    clean = store.validate_identifier(batch_id, "batch_id")
    if not clean.startswith(BATCH_PREFIX):
        raise _fail("INVALID_BATCH_ID", "Group review batch IDs start with 'grb_'.", 422)
    return _review_root(store, match_id) / BATCH_DIR / f"{clean}.json"


def _write_batch(store: LocalStorageService, record: Dict[str, Any]) -> None:
    from src.pipeline.image_artifacts import atomic_write

    record["updated_at"] = _utc_now()
    atomic_write(_batch_path(store, record["match_id"], record["batch_id"]), json_bytes(record))


def load_batch(store: LocalStorageService, match_id: str, batch_id: str) -> Dict[str, Any]:
    store.get_match(match_id)
    path = _batch_path(store, match_id, batch_id)
    if not path.is_file():
        raise _fail("BATCH_NOT_FOUND", f"Group review batch '{batch_id}' not found.", 404)
    try:
        record = json.loads(path.read_bytes())
    except (OSError, ValueError) as exc:
        raise _fail("BATCH_UNREADABLE", f"Group review batch '{batch_id}' is unreadable: {exc}", 409) from None
    if record.get("match_id") != match_id or record.get("batch_id") != batch_id:
        raise _fail("BATCH_SCOPE_MISMATCH", "Group review batch scope mismatch.", 409)
    return record


def list_batches(store: LocalStorageService, match_id: str, *, proposal_run_id: Optional[str] = None,
                 job_id: Optional[str] = None, reconcile: bool = True) -> List[Dict[str, Any]]:
    """Batch journals; with ``reconcile`` each operation whose event is already in the audit counts as committed
    (in memory only: a read never rewrites a journal), so an interrupted batch shows its real progress."""
    rows = _list_batch_files(store, match_id, proposal_run_id=proposal_run_id, job_id=job_id)
    if reconcile and rows:
        keys = {r.get("idempotency_key"): _record_id(r) for r in read_audit_log(store, match_id)["rows"]}
        for record in rows:
            for op in record.get("operations", []):
                if op.get("status") not in ("COMMITTED", "ALREADY_COMMITTED") and op.get("idempotency_key") in keys:
                    op.update(status="COMMITTED", event_id=keys[op["idempotency_key"]], recovered_from_audit=True)
            if record.get("batch_status") == "IN_PROGRESS":
                done = _batch_committed_events(record)
                record["batch_status"] = ("PARTIALLY_COMMITTED" if done and len(done) < len(record["operations"])
                                          else "COMMITTED_PROJECTIONS_PENDING" if done
                                          else "INTERRUPTED_BEFORE_FIRST_COMMIT")
    return rows


def _list_batch_files(store: LocalStorageService, match_id: str, *, proposal_run_id: Optional[str] = None,
                      job_id: Optional[str] = None) -> List[Dict[str, Any]]:
    store.get_match(match_id)
    root = _review_root(store, match_id) / BATCH_DIR
    rows: List[Dict[str, Any]] = []
    if not root.is_dir():
        return rows
    for path in sorted(root.glob(f"{BATCH_PREFIX}*.json")):
        try:
            record = json.loads(path.read_bytes())
        except (OSError, ValueError):
            rows.append({"batch_id": path.stem, "batch_status": "UNREADABLE"})
            continue
        source = record.get("plan", {}).get("source") or {}
        if proposal_run_id and source.get("proposal_run_id") != proposal_run_id:
            continue
        if job_id and record.get("job_id") != job_id:
            continue
        rows.append(record)
    rows.sort(key=lambda r: (r.get("created_at") or "", r.get("batch_id")))
    return rows


# ---------------------------------------------------------------------------------------------------------------
# Disposition journal (non-authoritative)
# ---------------------------------------------------------------------------------------------------------------
def _dispositions_path(store: LocalStorageService, match_id: str) -> Path:
    return _review_root(store, match_id) / DISPOSITIONS_FILE


def read_dispositions(store: LocalStorageService, match_id: str) -> Dict[str, Any]:
    """All complete disposition records (an incomplete final line is reported, never repaired on read)."""
    path = _dispositions_path(store, match_id)
    if not path.is_file():
        return {"records": [], "status": "EMPTY", "sha256": _sha(b"")}
    raw = path.read_bytes()
    records, torn = [], False
    lines = raw.split(b"\n")
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            torn = True if index == len(lines) - 1 else torn
            if index != len(lines) - 1:
                return {"records": records, "status": "CORRUPT", "sha256": _sha(raw)}
    return {"records": records, "status": "TORN_FINAL_RECORD" if torn else "INTACT", "sha256": _sha(raw)}


def _proposal(store: LocalStorageService, match_id: str, run_id: str) -> Tuple[Any, Dict[str, Any]]:
    from .grouping import GroupingProposalService

    service = GroupingProposalService(match_id, store=store)
    try:
        loaded = service.load_run(run_id)
    except StorageNotFoundError:
        raise _fail("PROPOSAL_RUN_NOT_FOUND", f"Proposal run '{run_id}' not found.", 404,
                    proposal_run_id=run_id) from None
    except StorageError as exc:
        raise _fail("PROPOSAL_RUN_UNREADABLE", str(exc), 409, proposal_run_id=run_id) from None
    return service, loaded


def _find_group(content: Dict[str, Any], group_id: Optional[str]) -> Dict[str, Any]:
    if not group_id:
        raise _fail("PROPOSAL_GROUP_REQUIRED", "proposal_group_id is required with proposal_run_id.", 422)
    for group in content["groups"]:
        if group["proposal_group_id"] == group_id or group["proposal_label"] == group_id:
            return group
    raise _fail("PROPOSAL_GROUP_NOT_FOUND", f"Group '{group_id}' is not in run '{content['proposal_run_id']}'.", 404,
                proposal_group_id=group_id)


def _group_relationships(group: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rels = {r["relationship_id"]: {**r, "role": "SUPPORTING"} for r in group.get("supporting_relationships", [])}
    for r in group.get("competing_relationships", []):
        rels.setdefault(r["relationship_id"], {**r, "role": "COMPETING"})
    for r in group.get("human_established_relationships", []) or []:
        if r.get("relationship_id"):
            rels.setdefault(r["relationship_id"], {**r, "role": "HUMAN_ESTABLISHED"})
    return rels


def record_disposition(store: LocalStorageService, match_id: str, req: DispositionRequest, *,
                       linked_event_id: Optional[str] = None, action_override: Optional[str] = None
                       ) -> Tuple[int, Dict[str, Any]]:
    """Append one non-authoritative disposition (idempotent per key). Never touches the identity audit."""
    store.get_match(match_id)
    _, loaded = _proposal(store, match_id, req.proposal_run_id)
    content = loaded["content"]
    if content["job_id"] != req.job_id:
        raise _fail("JOB_SCOPE_MISMATCH", f"Proposal run '{req.proposal_run_id}' belongs to job "
                    f"'{content['job_id']}', not '{req.job_id}'.", 409)
    group = _find_group(content, req.proposal_group_id)
    action = action_override or req.action
    target = DISPOSITION_ACTIONS[action]
    tracklet = _tid(req.tracklet_id) if req.tracklet_id else None
    members = {m["tracklet_id"] for m in group["members"]}
    rels = _group_relationships(group)
    if target == "tracklet":
        if not tracklet:
            raise _fail("TRACKLET_REFERENCE_REQUIRED", f"{action} requires tracklet_id.", 422)
        if tracklet not in members:
            raise _fail("TRACKLET_NOT_GROUP_MEMBER", f"{tracklet} is not a member of {group['proposal_label']}.", 422)
    if target == "relationship":
        if not req.relationship_id:
            raise _fail("RELATIONSHIP_REFERENCE_REQUIRED", f"{action} requires relationship_id.", 422)
        if req.relationship_id not in rels:
            raise _fail("RELATIONSHIP_NOT_IN_GROUP", f"Relationship '{req.relationship_id}' is not a supporting or "
                        f"competing relationship of {group['proposal_label']}.", 422)
    disposition_id = DISPOSITION_PREFIX + _sha(f"{match_id}\x00{req.idempotency_key}".encode())[:24]
    request_sha = _sha(json_bytes({**req.model_dump(mode="json", exclude={"idempotency_key"}), "action": action,
                                   "linked_event_id": linked_event_id}))
    row = {"schema_version": SCHEMA_VERSION, "disposition_id": disposition_id, "match_id": match_id,
           "job_id": req.job_id, "proposal_run_id": req.proposal_run_id,
           "proposal_group_id": group["proposal_group_id"], "proposal_label": group["proposal_label"],
           "proposal_content_sha256": loaded["manifest"]["content_sha256"], "action": action,
           "tracklet_id": tracklet if target == "tracklet" else None,
           "relationship_id": req.relationship_id if target in ("relationship", "relationship_or_pair") else None,
           "linked_event_id": linked_event_id, "reviewer": req.reviewer, "notes": req.notes,
           "idempotency_key": req.idempotency_key, "request_sha256": request_sha, "recorded_at": _utc_now(),
           "authoritative": False}
    lock = identity_lock_path(store, match_id, DISPOSITION_LOCK)
    with interprocess_lock(lock, timeout=30.0, label=f"identity review dispositions ({match_id})"):
        journal = read_dispositions(store, match_id)
        if journal["status"] in ("CORRUPT", "TORN_FINAL_RECORD"):
            raise _fail("DISPOSITION_JOURNAL_RECOVERY_REQUIRED", "The disposition journal has an unreadable record; "
                        "nothing was recorded.", 409, journal_status=journal["status"])
        existing = next((r for r in journal["records"] if r.get("disposition_id") == disposition_id), None)
        if existing is not None:
            if existing.get("request_sha256") != request_sha:
                raise _fail("IDEMPOTENCY_KEY_REUSED", "This idempotency key was already used for a different "
                            "disposition.", 409, original_disposition_id=disposition_id)
            return 200, {"ok": True, "outcome": "ALREADY_RECORDED", "disposition": existing, "authoritative": False}
        durable_append(_dispositions_path(store, match_id), (json.dumps(row, sort_keys=True) + "\n").encode())
    return 201, {"ok": True, "outcome": "RECORDED", "disposition": row, "authoritative": False,
                 "note": "Dispositions are review-session state only; they never create, remove or veto identity "
                         "membership. DIFFERENT_PERSON is a separate authoritative cannot-link event."}


def _batch_committed_events(batch: Dict[str, Any]) -> List[str]:
    return [op["event_id"] for op in batch.get("operations", []) if op.get("status") in ("COMMITTED", "ALREADY_COMMITTED")]


def group_review_state(group: Dict[str, Any], run_id: str, dispositions: Sequence[Dict[str, Any]],
                       batches: Sequence[Dict[str, Any]], lookup: Optional[Any] = None) -> Dict[str, Any]:
    """Projected (non-authoritative) review state of one proposal group from its journal and batches."""
    gid = group["proposal_group_id"]
    rows = [d for d in dispositions if d.get("proposal_run_id") == run_id and d.get("proposal_group_id") == gid]
    excluded: Dict[str, bool] = {}
    rel_state: Dict[str, str] = {}
    group_state: Optional[str] = None
    different: List[str] = []
    for d in rows:
        a = d["action"]
        if a == "EXCLUDE_MEMBER":
            excluded[d["tracklet_id"]] = True
        elif a == "RESTORE_MEMBER":
            excluded[d["tracklet_id"]] = False
        elif a == "REJECT_RELATIONSHIP":
            rel_state[d["relationship_id"]] = "REJECTED"
        elif a == "DEFER_RELATIONSHIP":
            rel_state[d["relationship_id"]] = "DEFERRED"
        elif a == "RESTORE_RELATIONSHIP":
            rel_state.pop(d["relationship_id"], None)
        elif a == "REJECT_PROPOSAL":
            group_state = "REJECTED"
        elif a == "DEFER_PROPOSAL":
            group_state = "DEFERRED"
        elif a == "REOPEN_PROPOSAL":
            group_state = None
        elif a == "DIFFERENT_PERSON_RECORDED" and d.get("linked_event_id"):
            different.append(d["linked_event_id"])
    own = [b for b in batches if (b.get("plan", {}).get("source") or {}).get("proposal_run_id") == run_id
           and (b.get("plan", {}).get("source") or {}).get("proposal_group_id") == gid]
    committed = [b for b in own if b.get("batch_status") in TERMINAL_BATCH]
    partial = [b for b in own if b.get("batch_status") not in TERMINAL_BATCH and _batch_committed_events(b)]
    if committed:
        state = "ACCEPTED"
    elif partial:
        state = "PARTIALLY_ACCEPTED"
    elif group_state:
        state = group_state
    elif rows or own:
        state = "IN_REVIEW"
    else:
        state = "UNREVIEWED"
    canonical = None
    if lookup is not None and getattr(lookup, "available", False):
        cids = {(lookup.resolution(m["job_id"], m["tracklet_id"]) or {}).get("canonical_identity_id")
                for m in group["members"]}
        canonical = ("ALL_MEMBERS_IN_ONE_IDENTITY" if len(cids) == 1 and None not in cids else
                     "NONE" if cids == {None} else "PARTIAL_OR_SPLIT")
    return {"review_state": state, "pending": state not in ("ACCEPTED", "REJECTED"),
            "excluded_tracklet_ids": sorted(t for t, v in excluded.items() if v),
            "rejected_relationship_ids": sorted(r for r, s in rel_state.items() if s == "REJECTED"),
            "deferred_relationship_ids": sorted(r for r, s in rel_state.items() if s == "DEFERRED"),
            "different_person_event_ids": different, "disposition_count": len(rows),
            "last_disposition_at": rows[-1]["recorded_at"] if rows else None,
            "batches": [{"batch_id": b["batch_id"], "batch_status": b.get("batch_status"),
                         "committed_event_ids": _batch_committed_events(b)} for b in own],
            "canonical_membership": canonical, "authoritative": False}


def review_queue(store: LocalStorageService, match_id: str, proposal_run_id: str) -> Dict[str, Any]:
    """Every group of a run with its review state: unresolved and partially reviewed groups survive restarts."""
    from .read_snapshot import read_snapshot

    with read_snapshot():
        return _review_queue(store, match_id, proposal_run_id)


def _review_queue(store: LocalStorageService, match_id: str, proposal_run_id: str) -> Dict[str, Any]:
    from .canonical_store import canonical_lookup

    service, loaded = _proposal(store, match_id, proposal_run_id)
    content = loaded["content"]
    freshness = service.freshness(proposal_run_id, loaded["manifest"])
    journal = read_dispositions(store, match_id)
    batches = list_batches(store, match_id, proposal_run_id=proposal_run_id)
    lookup = canonical_lookup(store, match_id)
    rows, counts = [], {}
    for group in content["groups"]:
        state = group_review_state(group, proposal_run_id, journal["records"], batches, lookup)
        counts[state["review_state"]] = counts.get(state["review_state"], 0) + 1
        rows.append({"proposal_group_id": group["proposal_group_id"], "proposal_label": group["proposal_label"],
                     "kind": group["kind"], "machine_status": group["status"], "member_count": group["member_count"],
                     "tracklet_ids": [m["tracklet_id"] for m in group["members"]], **state})
    return {"match_id": match_id, "job_id": content["job_id"], "proposal_run_id": proposal_run_id,
            "proposal_mode": content["mode"], "freshness": freshness, "journal_status": journal["status"],
            "review_state_counts": dict(sorted(counts.items())),
            "pending_groups": sum(1 for r in rows if r["pending"]), "groups": rows, "authoritative": False}


# ---------------------------------------------------------------------------------------------------------------
# Review plan
# ---------------------------------------------------------------------------------------------------------------
class _UF:
    def __init__(self):
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _member_row(ctx: _Context, job_id: str, tid: str) -> Dict[str, Any]:
    row = ctx.universe.get((job_id, tid)) or {}
    return {"tracklet_id": tid, "source_track_id": row.get("source_track_id"),
            "canonical_identity_id": row.get("canonical_identity_id"),
            "display_player_number": row.get("display_player_number"), "canonical_state": row.get("state", "UNKNOWN")}


def _submission(job_id: str, a: str, b: str, *, key: str, reviewer: str, notes: Optional[str],
                acknowledge: bool, candidate_id: Optional[str], reconciliation_run_id: Optional[str]
                ) -> IdentityEventSubmission:
    return IdentityEventSubmission(
        event_type=IdentityEventType.LINK_TRACKLETS, job_id=job_id, idempotency_key=key, reviewer=reviewer,
        subject={"tracklet_id": a}, object={"tracklet_id": b}, acknowledge_conflict=acknowledge,
        candidate_id=candidate_id, reconciliation_run_id=reconciliation_run_id, notes=notes)


def _op_key(batch_key_hash: str, index: int) -> str:
    return f"grb:{batch_key_hash}:op{index:03d}"


def _simulate(ctx: _Context, submissions: Sequence[IdentityEventSubmission]) -> Tuple[List[Any], Dict[str, Any]]:
    events = []
    for sub in submissions:
        events.append(_build_event(ctx, sub, event_id_for(ctx.match_id, sub.idempotency_key), request_fingerprint(sub)))
    after = ctx.cstore.compute(ctx.deps, raw=ctx.log["raw"], extra_events=events) if events else ctx.before
    return events, after


def _evaluate(ctx: _Context, events: Sequence[Any], after: Dict[str, Any], job_id: str, selected: Sequence[str],
              acknowledge: bool) -> Dict[str, Any]:
    """Validate the complete resulting component (not pairwise compatibility)."""
    ids = {e.event_id for e in events}
    issues = [i for i in after.get("issues", []) if i.get("event_id") in ids]
    nodes = {(job_id, t) for t in selected}
    records = [r for r in after["identities"] if any((m["job_id"], m["tracklet_id"]) in nodes for m in r["members"])]
    before_conflicts = {_conflict_key(c) for r in ctx.before["identities"] for c in r["conflicts"]}
    before_warnings = {_warning_key(w) for r in ctx.before["identities"] for w in r.get("warnings", [])}
    new_conflicts = [c for r in records for c in r["conflicts"] if _conflict_key(c) not in before_conflicts]
    new_warnings = [w for r in records for w in r.get("warnings", []) if _warning_key(w) not in before_warnings]
    ambiguous = [r for r in records if r["state"] == "AMBIGUOUS"]
    covered = len(records) == 1 and nodes <= {(m["job_id"], m["tracklet_id"]) for m in records[0]["members"]}
    unacknowledged = [w for w in new_warnings if w.get("type") in ACKNOWLEDGEABLE_WARNINGS and not acknowledge]
    if issues:
        status = "BLOCKED"
    elif ambiguous or new_conflicts:
        status = "BLOCKED"
    elif events and not covered:
        status = "BLOCKED"
    elif unacknowledged:
        status = "ACKNOWLEDGEMENT_REQUIRED"
    else:
        status = "READY" if events else "NOTHING_TO_COMMIT"
    result = records[0] if len(records) == 1 else None
    return {"status": status, "projection_issues": issues, "new_conflicts": new_conflicts,
            "new_warnings": new_warnings, "unacknowledged_warnings": unacknowledged,
            "ambiguous_identities": [r["display_player_number"] for r in ambiguous],
            "selection_covered_by_one_identity": covered, "result_record": result,
            "result_records": records}


def build_review_plan(store: LocalStorageService, match_id: str, req: GroupReviewRequest, *,
                      ctx: Optional[_Context] = None, reviewer: str = "PLAN_PREVIEW", key_hash: str = "preview",
                      notes: Optional[str] = None) -> Dict[str, Any]:
    """Side-effect-free plan for one review decision, validated as a complete resulting identity."""
    store.get_match(match_id)
    try:
        store.get_job(req.job_id, match_id=match_id)
    except StorageNotFoundError:
        raise _fail("JOB_NOT_FOUND", f"Job '{req.job_id}' does not belong to match '{match_id}'.", 404) from None
    if ctx is None:
        for _ in range(4):
            try:
                ctx = _Context(store, match_id)
                break
            except StaleAuditLog:
                continue
        else:
            raise _fail("WRITE_CONTENTION", "Identity inputs kept changing while the plan was built. Retry.", 503)
    job = req.job_id
    if job not in ctx.jobs:
        raise _fail("JOB_NOT_ELIGIBLE", f"Job '{job}' is not a completed CV job with Stage 9 output.", 409)

    source: Dict[str, Any] = {"match_id": match_id, "job_id": job, "kind": "MANUAL"}
    group: Optional[Dict[str, Any]] = None
    group_state: Dict[str, Any] = {}
    rels: Dict[str, Dict[str, Any]] = {}
    freshness = None
    recon_run = None
    if req.proposal_run_id:
        service, loaded = _proposal(store, match_id, req.proposal_run_id)
        content = loaded["content"]
        if content["job_id"] != job:
            raise _fail("JOB_SCOPE_MISMATCH", f"Proposal run '{req.proposal_run_id}' belongs to job "
                        f"'{content['job_id']}', not '{job}'.", 409)
        group = _find_group(content, req.proposal_group_id)
        freshness = service.freshness(req.proposal_run_id, loaded["manifest"])
        recon_run = content["dependencies"].get("reconciliation_run_id")
        rels = _group_relationships(group)
        journal = read_dispositions(store, match_id)
        group_state = group_review_state(group, req.proposal_run_id, journal["records"],
                                         list_batches(store, match_id, proposal_run_id=req.proposal_run_id))
        source.update(kind="PROPOSAL_GROUP", proposal_run_id=req.proposal_run_id,
                      proposal_group_id=group["proposal_group_id"], proposal_label=group["proposal_label"],
                      proposal_mode=content["mode"], proposal_kind=group["kind"], machine_status=group["status"],
                      review_flags=group.get("review_flags", []),
                      proposal_content_sha256=loaded["manifest"]["content_sha256"],
                      reconciliation_run_id=recon_run, proposal_freshness=freshness)
    elif req.proposal_group_id:
        raise _fail("PROPOSAL_RUN_REQUIRED", "proposal_group_id needs proposal_run_id.", 422)

    # -- selection ------------------------------------------------------------------------------------------------
    members = [m["tracklet_id"] for m in group["members"]] if group else []
    persisted_exclusions = set(group_state.get("excluded_tracklet_ids", []))
    excluded: Dict[str, str] = {}
    if req.selected_tracklet_ids is not None:
        selected = list(req.selected_tracklet_ids)
        for t in members:
            if t not in selected:
                excluded[t] = "NOT_SELECTED"
    else:
        selected = [t for t in members if t not in persisted_exclusions and t not in req.excluded_tracklet_ids]
        for t in members:
            if t in req.excluded_tracklet_ids:
                excluded[t] = "EXCLUDED_IN_REQUEST"
            elif t in persisted_exclusions:
                excluded[t] = "EXCLUDED_BY_DISPOSITION"
    unknown = [t for t in req.excluded_tracklet_ids if group and t not in members]
    if unknown:
        raise _fail("TRACKLET_NOT_GROUP_MEMBER", f"Excluded tracklets are not group members: {unknown}.", 422)
    if group:
        outside = [t for t in selected if t not in members]
        if outside:
            raise _fail("TRACKLET_NOT_GROUP_MEMBER", f"Selected tracklets are not members of "
                        f"{group['proposal_label']}: {outside}. Add tracklets outside the proposal only through "
                        "explicit additional_links.", 422)
    human_added = sorted({t for pair in req.additional_links for t in pair} - set(selected))
    selected = sorted(set(selected) | set(human_added))
    for t in selected:
        if (job, t) not in ctx.universe:
            raise _fail("TRACKLET_NOT_FOUND", f"Tracklet '{t}' does not exist in job '{job}' (Stage 9).", 404,
                        tracklet_id=t)

    anchor: Optional[Dict[str, Any]] = None
    if req.canonical_identity_id:
        anchor = ctx.active_identity(req.canonical_identity_id, "canonical_identity_id")

    # -- relationships --------------------------------------------------------------------------------------------
    sel = set(selected)
    rejected_ids = set(group_state.get("rejected_relationship_ids", []))
    deferred_ids = set(group_state.get("deferred_relationship_ids", []))
    if req.selected_relationship_ids is not None:
        missing = [r for r in req.selected_relationship_ids if r not in rels]
        if missing:
            raise _fail("RELATIONSHIP_NOT_IN_GROUP", f"Relationships are not part of this proposal group: {missing}.",
                        422)
    chosen: List[Dict[str, Any]] = []
    not_chosen: List[Dict[str, Any]] = []
    for rid, rel in sorted(rels.items(), key=lambda i: (i[1]["role"] != "SUPPORTING", i[0])):
        a, b = _tid(rel["earlier"]), _tid(rel["later"])
        row = {"relationship_id": rid, "role": rel["role"], "earlier": a, "later": b,
               "appearance_similarity": rel.get("appearance_similarity"), "margin": rel.get("margin"),
               "genuine_gap_seconds": rel.get("genuine_gap_seconds"), "decision": rel.get("decision"),
               "candidate_id": rel.get("candidate_id"), "source": "PROPOSAL"}
        if req.selected_relationship_ids is not None:
            wanted = rid in req.selected_relationship_ids
            reason = "NOT_SELECTED_BY_OPERATOR"
        else:
            wanted = rel["role"] == "SUPPORTING" and rid not in rejected_ids and rid not in deferred_ids
            reason = ("REJECTED_BY_DISPOSITION" if rid in rejected_ids else "DEFERRED_BY_DISPOSITION"
                      if rid in deferred_ids else "COMPETING_RELATIONSHIP" if rel["role"] == "COMPETING"
                      else "NOT_SELECTED")
        if wanted and not (a in sel and b in sel):
            wanted, reason = False, "ENDPOINT_NOT_SELECTED"
            if req.selected_relationship_ids is not None:
                raise _fail("RELATIONSHIP_ENDPOINT_NOT_SELECTED", f"Relationship {rid} joins {a} and {b}; both must "
                            "be selected.", 422, relationship_id=rid)
        (chosen if wanted else not_chosen).append(row if wanted else {**row, "reason": reason})
    proposal_pairs = {tuple(sorted((r["earlier"], r["later"]))) for r in chosen}
    for a, b in req.additional_links:
        if (a, b) not in proposal_pairs:
            chosen.append({"relationship_id": None, "role": "HUMAN_ADDED", "earlier": a, "later": b,
                           "source": "HUMAN_ADDED", "candidate_id": None})

    # -- connectivity (existing canonical memberships count as connected; nothing is bridged) -------------------
    uf = _UF()
    for t in selected:
        uf.find(t)
    by_identity: Dict[str, List[str]] = {}
    for t in selected:
        cid = (ctx.universe.get((job, t)) or {}).get("canonical_identity_id")
        if cid:
            by_identity.setdefault(cid, []).append(t)
    for ts in by_identity.values():
        for t in ts[1:]:
            uf.union(ts[0], t)
    for r in chosen:
        uf.union(r["earlier"], r["later"])
    anchor_node = None
    if anchor is not None:
        anchor_members = [m["tracklet_id"] for m in anchor["members"] if m["job_id"] == job]
        anchor_node = f"identity:{anchor['canonical_identity_id']}"
        uf.find(anchor_node)
        for t in selected:
            if t in anchor_members:
                uf.union(anchor_node, t)
    comps: Dict[str, List[str]] = {}
    for t in selected + ([anchor_node] if anchor_node else []):
        comps.setdefault(uf.find(t), []).append(t)
    components = sorted((sorted(c) for c in comps.values()), key=lambda c: c[0])

    # -- operations ---------------------------------------------------------------------------------------------
    ops: List[Dict[str, Any]] = []
    submissions: List[IdentityEventSubmission] = []
    for r in chosen:
        a, b = r["earlier"], r["later"]
        ca = (ctx.universe.get((job, a)) or {}).get("canonical_identity_id")
        cb = (ctx.universe.get((job, b)) or {}).get("canonical_identity_id")
        if ca and ca == cb:
            r["status"] = "ALREADY_SATISFIED"
            continue
        r["status"] = "WILL_LINK"
        index = len(ops)
        key = _op_key(key_hash, index)
        tag = (f"[group-review batch-op {index + 1}; {source.get('proposal_run_id') or 'manual'} "
               f"{source.get('proposal_label') or ''} {r.get('relationship_id') or 'human-added link'}]").replace("  ", " ")
        sub = _submission(job, a, b, key=key, reviewer=reviewer, notes=(f"{tag} {notes}" if notes else tag)[:2000],
                          acknowledge=req.acknowledge_warnings, candidate_id=r.get("candidate_id"),
                          reconciliation_run_id=recon_run if r["source"] == "PROPOSAL" else None)
        submissions.append(sub)
        effect = ("MERGES_IDENTITIES" if ca and cb else "EXTENDS_IDENTITY" if (ca or cb) else "LINKS_UNASSIGNED")
        ops.append({"index": index, "event_type": "link_tracklets", "subject_tracklet_id": a, "object_tracklet_id": b,
                    "relationship_id": r.get("relationship_id"), "relationship_source": r["source"],
                    "existing_identities": [c for c in (ca, cb) if c], "effect": effect,
                    "idempotency_key": key, "status": "PLANNED"})

    # -- status ----------------------------------------------------------------------------------------------------
    constraints = ["COMPLETE_SOURCE_JOB_REFERENCES", "GENUINE_FRAME_CO_PRESENCE", "TRANSITIVE_CANNOT_LINK",
                   "ROSTER_BINDING_CONFLICT", "ROSTER_REJECTION", "EXISTING_CANONICAL_MEMBERSHIP",
                   "STALE_REVISION", "WHOLE_COMPONENT_SIMULATION"]
    evaluation: Dict[str, Any] = {"status": None, "new_conflicts": [], "new_warnings": [], "projection_issues": [],
                                  "result_record": None}
    plan_status: str
    if group is not None and freshness and freshness["status"] != "CURRENT":
        plan_status = "STALE_PROPOSAL"
    elif len(selected) < 2 and not anchor:
        plan_status = "INVALID_SELECTION"
    elif len(components) > 1:
        plan_status = "DISCONNECTED_SELECTION"
    else:
        events, after = _simulate(ctx, submissions)
        evaluation = _evaluate(ctx, events, after, job, selected, req.acknowledge_warnings)
        plan_status = evaluation["status"]
        if plan_status == "READY" and anchor is not None and evaluation["result_record"] is not None:
            anchor_nodes = {(m["job_id"], m["tracklet_id"]) for m in anchor["members"]}
            if not anchor_nodes <= {(m["job_id"], m["tracklet_id"]) for m in evaluation["result_record"]["members"]}:
                plan_status = "BLOCKED"
    record = evaluation.get("result_record")
    existing = sorted({c for t in selected for c in [(ctx.universe.get((job, t)) or {}).get("canonical_identity_id")]
                       if c} | ({anchor["canonical_identity_id"]} if anchor else set()),
                      key=lambda c: ctx.by_cid[c]["display_player_number"] if c in ctx.by_cid else 10 ** 9)
    allocation = ("NEW_IDENTITY" if not existing else "EXTENDS_EXISTING" if len(existing) == 1 else "MERGES_EXISTING")
    survivor = ctx.by_cid.get(existing[0]) if existing else None
    competing = [r for r in not_chosen if r["role"] == "COMPETING"]
    unresolved = [r for r in not_chosen if r["role"] != "COMPETING"]
    plan_core = {"source": source, "canonical_revision": ctx.revision, "selected": selected,
                 "excluded": excluded, "operations": [(o["subject_tracklet_id"], o["object_tracklet_id"],
                                                       o["relationship_id"]) for o in ops],
                 "acknowledge_warnings": req.acknowledge_warnings,
                 "canonical_identity_id": req.canonical_identity_id}
    plan_id = "rpl_" + _sha(json_bytes(plan_core))[:24]
    return {
        "plan_id": plan_id, "schema_version": SCHEMA_VERSION, "authoritative": False,
        "plan_status": plan_status, "committable": plan_status in PLAN_COMMITTABLE,
        "source": source, "canonical_revision": ctx.revision, "audit_records": ctx.log["records"],
        "selection": {
            "selected_tracklets": [_member_row(ctx, job, t) | {"source": "HUMAN_ADDED" if t in human_added
                                                              else "PROPOSAL" if group else "MANUAL"}
                                   for t in selected],
            "excluded_tracklets": [{"tracklet_id": t, "reason": why} for t, why in sorted(excluded.items())],
            "proposal_members": members,
            "persisted_exclusions": sorted(persisted_exclusions),
        },
        "relationships": {"selected": chosen, "competing": competing, "not_selected": unresolved},
        "components": [[t for t in c if not t.startswith("identity:")] for c in components],
        "component_count": len(components),
        "existing_canonical_memberships": [_member_row(ctx, job, t) for t in selected
                                           if (ctx.universe.get((job, t)) or {}).get("canonical_identity_id")],
        "operations": ops,
        "resulting_identity": {
            "allocation": allocation,
            "canonical_identity_id": survivor["canonical_identity_id"] if survivor else None,
            "display_player_number": survivor["display_player_number"] if survivor else None,
            "note": ("A new canonical identity ID and display number are allocated by the first committed event."
                     if allocation == "NEW_IDENTITY" else "The earliest-allocated identity keeps its ID and number."),
            "simulated_state": record["state"] if record else None,
            "simulated_member_tracklet_ids": [m["tracklet_id"] for m in record["members"]] if record else None,
            "simulated_conflicts": record["conflicts"] if record else [],
            "simulated_warnings": record.get("warnings", []) if record else [],
            "trusted_after_commit": bool(record and record.get("trusted")),
        },
        "validation": {"constraints_checked": constraints, "status": plan_status,
                       "blocking_conflicts": evaluation.get("new_conflicts", []),
                       "projection_issues": evaluation.get("projection_issues", []),
                       "new_warnings": evaluation.get("new_warnings", []),
                       "unacknowledged_warnings": evaluation.get("unacknowledged_warnings", []),
                       "ambiguous_identities": evaluation.get("ambiguous_identities", []),
                       "note": ("Validated by simulating every planned event together on one pinned canonical "
                                "snapshot; pairwise compatibility alone is never sufficient.")},
        "unresolved_after_commit": {"relationships": unresolved, "competing_relationships": competing,
                                    "excluded_tracklets": sorted(excluded),
                                    "note": "Not selected, rejected or deferred relationships stay unresolved; they "
                                            "are never recorded as negative identity evidence."},
        "review_state": group_state or None,
        "commit": {"route": f"POST /api/matches/{match_id}/identity/review/batches",
                   "requires": ["reviewer", "idempotency_key", "expected_canonical_revision"]
                   + (["expected_proposal_content_sha256"] if group else [])},
        "_submissions": submissions,
    }


def public_plan(plan: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in plan.items() if not k.startswith("_")}


# ---------------------------------------------------------------------------------------------------------------
# Batch execution
# ---------------------------------------------------------------------------------------------------------------
def _deps_sans_log(deps: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in deps.items() if k != "event_log_sha256"}


def _fresh_context(store: LocalStorageService, match_id: str) -> _Context:
    for _ in range(6):
        try:
            return _Context(store, match_id)
        except StaleAuditLog:
            continue
    raise _fail("WRITE_CONTENTION", "Identity inputs kept changing. Retry the same batch.", 503)


def _snapshot_inputs(store: LocalStorageService, match_id: str) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
    """(audit log, canonical dependencies, revision) for one consistent log snapshot, without a projection."""
    from .canonical_store import CanonicalIdentityStore

    cstore = CanonicalIdentityStore(match_id, store=store)
    for _ in range(6):
        log = read_audit_log(store, match_id)
        deps = cstore.dependencies()
        if deps["event_log_sha256"] == log["sha256"]:
            return log, deps, cstore.revision_of(deps)
    raise _fail("WRITE_CONTENTION", "Identity inputs kept changing. Retry the same batch.", 503)


def _reconcile_ops(store: LocalStorageService, match_id: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """Mark operations whose event is already in the audit (e.g. a crash after the append) as COMMITTED."""
    log = read_audit_log(store, match_id)
    for op in record["operations"]:
        if op["status"] in ("COMMITTED", "ALREADY_COMMITTED"):
            continue
        row = _find_by_key(log["rows"], op["idempotency_key"])
        if row is not None:
            op.update(status="COMMITTED", event_id=_record_id(row), recovered_from_audit=True)
    return log


def _revalidate(store: LocalStorageService, match_id: str, record: Dict[str, Any], ctx: _Context
                ) -> Dict[str, Any]:
    """Simulate the remaining operations on the CURRENT state and check the complete intended identity."""
    remaining = [IdentityEventSubmission.model_validate(op["submission"]) for op in record["operations"]
                 if op["status"] not in ("COMMITTED", "ALREADY_COMMITTED")]
    try:
        events, after = _simulate(ctx, remaining)
    except IdentityTransactionError as exc:
        return {"ok": False, "reason": exc.code, "detail": exc.as_detail()}
    selected = [t["tracklet_id"] for t in record["plan"]["selection"]["selected_tracklets"]]
    evaluation = _evaluate(ctx, events, after, record["job_id"], selected,
                           bool(record["request"].get("acknowledge_warnings")))
    ok = evaluation["status"] in ("READY", "NOTHING_TO_COMMIT") and evaluation["selection_covered_by_one_identity"]
    return {"ok": ok, "reason": None if ok else ("INTENDED_IDENTITY_NO_LONGER_VALID"
                                                 if evaluation["status"] == "BLOCKED" else evaluation["status"]),
            "canonical_revision": ctx.revision, "new_conflicts": evaluation["new_conflicts"],
            "projection_issues": evaluation["projection_issues"], "checked_at": _utc_now()}


def _affected_outputs(store: LocalStorageService, match_id: str, job_id: str) -> Dict[str, Any]:
    """Freshness of the job's videos and proposal runs after a review (reporting only; never renders)."""
    from .grouping import GroupingProposalService
    from .video_outputs import list_outputs

    out: Dict[str, Any] = {}
    try:
        out["video_outputs"] = [{k: v.get(k) for k in ("render_id", "mode", "proposal_run_id", "freshness",
                                                       "integrity_status", "created_at")}
                                for v in list_outputs(store, match_id, job_id)]
    except (StorageError, OSError, ValueError) as exc:
        out["video_outputs_error"] = f"{type(exc).__name__}: {exc}"[:300]
    try:
        out["proposal_runs"] = [{k: r.get(k) for k in ("proposal_run_id", "mode", "freshness")}
                                for r in GroupingProposalService(match_id, store=store).list_runs(job_id)]
    except (StorageError, OSError, ValueError) as exc:
        out["proposal_runs_error"] = f"{type(exc).__name__}: {exc}"[:300]
    out["render_hint"] = {"route": f"POST /api/matches/{match_id}/jobs/{job_id}/videos",
                          "body": {"mode": "CANONICAL"},
                          "note": "Rendering is never started automatically after a review; request it explicitly "
                                  "when the review session is complete."}
    return out


def _batch_view(store: LocalStorageService, record: Dict[str, Any], *, replay: bool,
                include_outputs: bool = True) -> Dict[str, Any]:
    job = record["job_id"]
    selected = [t["tracklet_id"] for t in record["plan"]["selection"]["selected_tracklets"]]
    try:
        state = _state_for(store, record["match_id"], [], [(job, t) for t in selected])
        cids = sorted({t["canonical_identity_id"] for t in state["tracklets"] if t.get("canonical_identity_id")})
        state = _state_for(store, record["match_id"], cids, [(job, t) for t in selected])
    except (StorageError, OSError, ValueError, KeyError) as exc:
        state = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    ops = record["operations"]
    view = {
        "ok": record["batch_status"] in TERMINAL_BATCH,
        "batch_id": record["batch_id"], "batch_status": record["batch_status"],
        "idempotent_replay": replay, "atomic": False,
        "match_id": record["match_id"], "job_id": job, "idempotency_key": record["idempotency_key"],
        "reviewer": record["reviewer"], "plan_id": record["plan"]["plan_id"], "source": record["plan"]["source"],
        "operations": [{k: v for k, v in op.items() if k != "submission"} for op in ops],
        "committed_event_ids": _batch_committed_events(record),
        "pending_operation_count": sum(1 for op in ops if op["status"] not in ("COMMITTED", "ALREADY_COMMITTED")),
        "refused_operation": next((op for op in ops if op["status"] == "REFUSED"), None),
        "stop_reason": record.get("stop_reason"),
        "revalidations": record.get("revalidations", []),
        "expected_canonical_revision": record["expected_canonical_revision"],
        "canonical_revision_after": record.get("canonical_revision_after"),
        "projection_status": record.get("projection_status"),
        "projection_errors": record.get("projection_errors", []),
        "resulting_state": state,
        "created_at": record.get("created_at"), "updated_at": record.get("updated_at"),
        "semantics": ("Operations are committed one at a time through the event-first transaction service; the "
                      "batch is durable and resumable, not atomic. Retry with the same idempotency_key to resume."),
    }
    if include_outputs:
        view["affected"] = _affected_outputs(store, record["match_id"], job)
    return view


def _finish(store: LocalStorageService, record: Dict[str, Any], newly_committed: int) -> None:
    ops = record["operations"]
    if all(op["status"] in ("COMMITTED", "ALREADY_COMMITTED") for op in ops):
        projections = publish_identity_projections(store, record["match_id"], job_id=record["job_id"])
        record["projection_status"] = projections["status"]
        record["projection_errors"] = projections["errors"]
        ctx_deps = None
        try:
            from .canonical_store import CanonicalIdentityStore

            cstore = CanonicalIdentityStore(record["match_id"], store=store)
            ctx_deps = cstore.revision_of(cstore.dependencies())
        except (StorageError, OSError, ValueError):
            pass
        record["canonical_revision_after"] = ctx_deps
        if projections["status"] != "CONSISTENT":
            record["batch_status"] = "RECOVERY_REQUIRED"
        elif newly_committed == 0 and record.get("batch_status") in TERMINAL_BATCH | {"ALREADY_COMMITTED"}:
            record["batch_status"] = "ALREADY_COMMITTED"
        else:
            record["batch_status"] = "COMMITTED"
        record["completed_at"] = record.get("completed_at") or _utc_now()


def _execute(store: LocalStorageService, match_id: str, record: Dict[str, Any]) -> int:
    """Commit pending operations one by one. Returns the number of events newly appended by this call."""
    newly = 0
    _reconcile_ops(store, match_id, record)
    for op in record["operations"]:
        if op["status"] in ("COMMITTED", "ALREADY_COMMITTED"):
            continue
        submission = IdentityEventSubmission.model_validate(op["submission"])
        for _ in range(MAX_REVALIDATIONS + 1):
            # Cheap check first (audit rows + dependency checksums, no projection); a full context is built only
            # when something other than this batch changed.
            log, deps, revision = _snapshot_inputs(store, match_id)
            ensure_log_writable(log)
            own = set(_batch_committed_events(record))
            baseline = record["baseline"]
            since = log["rows"][baseline["audit_records"]:]
            unrelated = [_record_id(r) for r in since if _record_id(r) not in own]
            if unrelated or _deps_sans_log(deps) != baseline["dependencies"]:
                ctx = _fresh_context(store, match_id)
                revision = ctx.revision
                check = _revalidate(store, match_id, record, ctx)
                check["unrelated_event_ids"] = unrelated[:20]
                record.setdefault("revalidations", []).append(check)
                if not check["ok"]:
                    record["batch_status"] = "STALE_REVIEW_PLAN"
                    record["stop_reason"] = {"code": "STALE_REVIEW_PLAN", "reason": check["reason"],
                                             "detail": "Unrelated identity changes invalidated the remaining "
                                                       "operations; nothing further was committed."}
                    _write_batch(store, record)
                    return newly
                record["baseline"] = {"audit_records": ctx.log["records"],
                                      "dependencies": _deps_sans_log(ctx.deps)}
                record["baseline_own_events"] = sorted(own)
                _write_batch(store, record)
            op["status"] = "SUBMITTING"
            op["submitted_at"] = _utc_now()
            _write_batch(store, record)
            payload = submission.model_copy(update={"expected_canonical_revision": revision})
            try:
                code, body = submit_identity_event(match_id, payload, store=store, publish_projections=False)
            except IdentityTransactionError as exc:
                if exc.code in ("STALE_CANONICAL_REVISION", "WRITE_CONTENTION"):
                    op["status"] = "PENDING"
                    continue
                op.update(status="REFUSED", refusal=exc.as_detail())
                record["batch_status"] = "PARTIALLY_COMMITTED" if _batch_committed_events(record) else "REFUSED"
                record["stop_reason"] = {"code": exc.code, "operation_index": op["index"]}
                _write_batch(store, record)
                return newly
            op.update(status="COMMITTED" if code == 201 else "ALREADY_COMMITTED", event_id=body["event_id"],
                      committed_at=_utc_now(), audit_sequence=(body.get("commit") or {}).get("audit_sequence"))
            if code == 201:
                newly += 1
            # The batch's own append is not an unrelated change: advance the baseline past it.
            log = read_audit_log(store, match_id)
            mine = set(_batch_committed_events(record))
            if all(_record_id(r) in mine for r in log["rows"][record["baseline"]["audit_records"]:]):
                record["baseline"]["audit_records"] = log["records"]
            _write_batch(store, record)
            break
        else:
            record["batch_status"] = "PARTIALLY_COMMITTED" if _batch_committed_events(record) else "REFUSED"
            record["stop_reason"] = {"code": "WRITE_CONTENTION", "operation_index": op["index"]}
            _write_batch(store, record)
            return newly
    _finish(store, record, newly)
    _write_batch(store, record)
    return newly


def _http_status(record: Dict[str, Any], newly: int) -> int:
    status = record["batch_status"]
    if status in ("COMMITTED", "RECOVERY_REQUIRED"):
        return 201 if newly else 200
    if status == "ALREADY_COMMITTED":
        return 200
    return 409


def commit_group_review(store: LocalStorageService, match_id: str, req: GroupReviewCommit
                        ) -> Tuple[int, Dict[str, Any]]:
    """Plan, journal and execute one group review decision. Returns (HTTP status, batch view)."""
    store = store or get_local_store()
    store.get_match(match_id)
    batch_id = batch_id_for(match_id, req.idempotency_key)
    key_hash = _sha(f"{match_id}\x00{req.idempotency_key}".encode())[:24]
    fingerprint = req.fingerprint()
    lock = identity_lock_path(store, match_id, BATCH_LOCK)
    with interprocess_lock(lock, timeout=120.0, label=f"identity review batches ({match_id})"):
        path = _batch_path(store, match_id, batch_id)
        if path.is_file():
            record = load_batch(store, match_id, batch_id)
            if record["request_sha256"] != fingerprint:
                raise _fail("IDEMPOTENCY_KEY_REUSED", "This idempotency key was already used for a different group "
                            "review request.", 409, batch_id=batch_id)
            was_complete = record["batch_status"] in TERMINAL_BATCH
            if was_complete:
                _reconcile_ops(store, match_id, record)
                if record["batch_status"] == "RECOVERY_REQUIRED":
                    _finish(store, record, 0)
                    _write_batch(store, record)
                record["batch_status"] = ("ALREADY_COMMITTED" if record["batch_status"] != "RECOVERY_REQUIRED"
                                          else record["batch_status"])
                return 200, _batch_view(store, record, replay=True)
            if record["batch_status"] == "STALE_REVIEW_PLAN":
                return 409, _batch_view(store, record, replay=True)
            record.setdefault("resume_attempts", []).append(_utc_now())
            newly = _execute(store, match_id, record)
            return _http_status(record, newly), _batch_view(store, record, replay=True)

        ctx = _fresh_context(store, match_id)
        ensure_log_writable(ctx.log)
        if req.expected_canonical_revision != ctx.revision:
            raise GroupReviewOutcome(409, {
                "ok": False, "batch_status": "STALE_REVIEW_PLAN", "code": "STALE_CANONICAL_REVISION",
                "message": "The canonical projection changed since the plan was loaded; rebuild the plan.",
                "expected_canonical_revision": req.expected_canonical_revision,
                "current_canonical_revision": ctx.revision, "committed_event_ids": []})
        plan = build_review_plan(store, match_id, req, ctx=ctx, reviewer=req.reviewer, key_hash=key_hash,
                                 notes=req.notes)
        source = plan["source"]
        if source.get("proposal_run_id"):
            if not req.expected_proposal_content_sha256:
                raise _fail("EXPECTED_PROPOSAL_CHECKSUM_REQUIRED", "expected_proposal_content_sha256 is required to "
                            "accept a proposal group.", 422)
            if req.expected_proposal_content_sha256 != source["proposal_content_sha256"] \
                    or plan["plan_status"] == "STALE_PROPOSAL":
                raise GroupReviewOutcome(409, {
                    "ok": False, "batch_status": "STALE_REVIEW_PLAN", "code": "STALE_PROPOSAL",
                    "message": "The proposal run is stale or its content differs from the reviewed one; it cannot "
                               "be accepted authoritatively. Regenerate proposals and review again.",
                    "proposal_freshness": source.get("proposal_freshness"),
                    "plan": public_plan(plan), "committed_event_ids": []})
        if plan["plan_status"] == "NOTHING_TO_COMMIT":
            return 200, {"ok": True, "batch_status": "NOTHING_TO_COMMIT", "batch_id": None, "committed_event_ids": [],
                         "plan": public_plan(plan),
                         "message": "Every selected relationship is already satisfied by the canonical store."}
        if not plan["committable"]:
            raise GroupReviewOutcome(409, {
                "ok": False, "batch_status": "REFUSED", "code": f"PLAN_{plan['plan_status']}",
                "message": "The review plan is not committable; nothing was recorded.",
                "plan": public_plan(plan), "committed_event_ids": []})
        submissions = plan["_submissions"]
        record = {
            "schema_version": SCHEMA_VERSION, "batch_id": batch_id, "match_id": match_id, "job_id": req.job_id,
            "idempotency_key": req.idempotency_key, "request_sha256": fingerprint,
            "request": req.model_dump(mode="json"), "reviewer": req.reviewer,
            "expected_canonical_revision": req.expected_canonical_revision,
            "plan": public_plan(plan), "batch_status": "IN_PROGRESS",
            "baseline": {"audit_records": ctx.log["records"], "dependencies": _deps_sans_log(ctx.deps)},
            "start_audit_sha256": ctx.log["sha256"],
            "operations": [{**op, "status": "PENDING", "event_id": event_id_for(match_id, op["idempotency_key"]),
                            "submission": sub.model_dump(mode="json")}
                           for op, sub in zip(plan["operations"], submissions)],
            "created_at": _utc_now(),
        }
        _write_batch(store, record)   # durable execution plan before the first authoritative append
        newly = _execute(store, match_id, record)
        return _http_status(record, newly), _batch_view(store, record, replay=False)


def batch_status_view(store: LocalStorageService, match_id: str, batch_id: str) -> Dict[str, Any]:
    """Read-only: the journal reconciled against the audit (an interrupted batch reports PARTIALLY_COMMITTED)."""
    record = load_batch(store, match_id, batch_id)
    _reconcile_ops(store, match_id, record)   # in-memory only; nothing is written on a read
    if record["batch_status"] == "IN_PROGRESS":
        done = _batch_committed_events(record)
        record["batch_status"] = ("PARTIALLY_COMMITTED" if done and len(done) < len(record["operations"])
                                  else "INTERRUPTED_BEFORE_FIRST_COMMIT" if not done else "COMMITTED_PROJECTIONS_PENDING")
        record["stop_reason"] = record.get("stop_reason") or {"code": "INTERRUPTED",
                                                              "detail": "Retry the same request to resume."}
    return _batch_view(store, record, replay=False, include_outputs=False)


# ---------------------------------------------------------------------------------------------------------------
# DIFFERENT_PERSON (authoritative cannot-link through the transaction service)
# ---------------------------------------------------------------------------------------------------------------
def record_different_person(store: LocalStorageService, match_id: str, req: DifferentPersonRequest
                            ) -> Tuple[int, Dict[str, Any]]:
    submission = IdentityEventSubmission(
        event_type=IdentityEventType.CANNOT_LINK_TRACKLETS, job_id=req.job_id, idempotency_key=req.idempotency_key,
        reviewer=req.reviewer, subject={"tracklet_id": _tid(req.tracklet_a)},
        object={"tracklet_id": _tid(req.tracklet_b)}, expected_canonical_revision=req.expected_canonical_revision,
        notes=(f"[DIFFERENT_PERSON {req.proposal_run_id or ''} {req.proposal_group_id or ''} "
               f"{req.relationship_id or ''}] {req.notes or ''}").strip()[:2000])
    code, body = submit_identity_event(match_id, submission, store=store)
    disposition = None
    if req.proposal_run_id and req.proposal_group_id:
        try:
            _, disposition = record_disposition(store, match_id, DispositionRequest(
                job_id=req.job_id, proposal_run_id=req.proposal_run_id, proposal_group_id=req.proposal_group_id,
                action="REJECT_PROPOSAL", relationship_id=req.relationship_id, reviewer=req.reviewer,
                idempotency_key=f"dp:{req.idempotency_key}", notes=req.notes),
                linked_event_id=body["event_id"], action_override="DIFFERENT_PERSON_RECORDED")
        except IdentityTransactionError as exc:
            disposition = {"ok": False, "error": exc.as_detail(),
                           "note": "The authoritative cannot-link event is committed; only the review-queue pointer "
                                   "failed. Retry with the same idempotency_key."}
    return code, {**body, "decision": "DIFFERENT_PERSON", "disposition": disposition}


__all__ = ["DifferentPersonRequest", "DispositionRequest", "GroupReviewCommit", "GroupReviewOutcome",
           "GroupReviewRequest", "batch_id_for", "batch_status_view", "build_review_plan", "commit_group_review",
           "group_review_state", "list_batches", "load_batch", "public_plan", "read_dispositions",
           "record_different_person", "record_disposition", "review_queue"]

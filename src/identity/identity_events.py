"""Versioned identity event schema, backward-compatible audit reader and canonical ID allocation ledger.

The match-level review audit (``matches/<match_id>/reviews/audit_history.jsonl``) is the single
authoritative identity event log. Rows written by ``human_review.submit_identity_decision`` (schema 1.x)
are read unchanged and mapped onto :class:`IdentityEvent` (schema 2.0.0). Phase 1 defines contracts only:
nothing here writes to storage, and the canonical identity store that projects membership is Phase 5.

Canonical ID allocation semantics (event-backed, deterministic, rebuildable):

1. A persistent canonical identity is allocated by exactly one event. Its ID is
   ``allocate_canonical_identity_id(match_id, allocating_event_id)``; it is never derived from members.
2. ``display_player_number`` is allocated 1, 2, 3, ... in event-log order and is never reused, even after
   a merge or retirement.
3. Adding tracklets to an identity, or binding/rebinding it to a roster player, changes neither the ID
   nor the display number.
4. Merge: the identity allocated earliest (lowest display number) survives. The absorbed identity keeps
   its record with ``superseded_by_*`` set; its ID and number are retired, not reused.
5. Split: the source identity keeps its ID, number and roster binding. The departing members receive a
   new identity allocated by the split event.
6. Retire (all support revoked): the identity's ID and number are retired, not reused.

Replaying the same event log therefore reproduces identical IDs and numbers after a restart.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator

from src.storage.local_store import LocalStorageService
from .contracts import TrackletRef, allocate_canonical_identity_id

IDENTITY_EVENT_SCHEMA_VERSION = "2.0.0"
SUPPORTED_EVENT_SCHEMA_MAJORS = {1, 2}


class IdentityEventType(str, Enum):
    # Legacy review actions (schema 1.x rows) – tracklet <-> roster player decisions
    CONFIRM = "confirm"
    REJECT = "reject"
    MANUAL_ASSIGN = "manual_assign"
    REASSIGN = "reassign"
    MARK_UNKNOWN = "mark_unknown"
    DEFER = "defer"
    # Phase 1 schema 2.0.0 additions – canonical identity operations (written from Phase 6)
    LINK_TRACKLETS = "link_tracklets"
    CANNOT_LINK_TRACKLETS = "cannot_link_tracklets"
    ASSIGN_IDENTITY_TO_ROSTER = "assign_identity_to_roster"
    MERGE_IDENTITIES = "merge_identities"
    SPLIT_IDENTITY = "split_identity"
    REVOKE = "revoke"


ROSTER_BINDING_EVENTS = {
    IdentityEventType.CONFIRM,
    IdentityEventType.MANUAL_ASSIGN,
    IdentityEventType.REASSIGN,
    IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER,
}
PAIR_EVENTS = {IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS}
# Legacy aliases accepted from schema 1.x rows
LEGACY_ACTION_ALIASES = {"unresolved": IdentityEventType.MARK_UNKNOWN.value}


class IdentityEvent(BaseModel):
    """One immutable row of the identity event log."""

    schema_version: str = IDENTITY_EVENT_SCHEMA_VERSION
    source_schema_version: str = IDENTITY_EVENT_SCHEMA_VERSION
    event_id: str
    event_type: IdentityEventType
    match_id: str
    job_id: str
    subject: TrackletRef
    object_tracklet: Optional[TrackletRef] = None
    lifecycle_state: Optional[str] = None
    roster_player_id: Optional[str] = None
    previous_roster_player_id: Optional[str] = None
    rejected_roster_player_id: Optional[str] = None
    canonical_identity_id: Optional[str] = None
    other_canonical_identity_id: Optional[str] = None
    departing_members: List[TrackletRef] = Field(default_factory=list)
    candidate_id: Optional[str] = None
    reconciliation_run_id: Optional[str] = None
    revokes_event_id: Optional[str] = None
    previous_event_id: Optional[str] = None
    acknowledge_conflict: bool = False
    reviewer: str = "Analyst"
    notes: Optional[str] = None
    timestamp: str
    idempotency_key: Optional[str] = None
    evidence_snapshot: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_event(self) -> "IdentityEvent":
        et = self.event_type
        if self.subject.job_id != self.job_id:
            raise ValueError("Event subject tracklet must belong to the event job.")
        if et in PAIR_EVENTS:
            if self.object_tracklet is None:
                raise ValueError(f"{et.value} requires object_tracklet.")
            if (self.object_tracklet.job_id, self.object_tracklet.tracklet_id) == (
                self.subject.job_id, self.subject.tracklet_id,
            ):
                raise ValueError(f"{et.value} cannot relate a tracklet to itself.")
        if et in ROSTER_BINDING_EVENTS and not self.roster_player_id:
            raise ValueError(f"{et.value} requires roster_player_id.")
        if et == IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER and not self.canonical_identity_id:
            raise ValueError("assign_identity_to_roster requires canonical_identity_id.")
        if et == IdentityEventType.MERGE_IDENTITIES and not (
            self.canonical_identity_id and self.other_canonical_identity_id
        ):
            raise ValueError("merge_identities requires canonical_identity_id and other_canonical_identity_id.")
        if et == IdentityEventType.SPLIT_IDENTITY and not (self.canonical_identity_id and self.departing_members):
            raise ValueError("split_identity requires canonical_identity_id and departing_members.")
        if et == IdentityEventType.REVOKE and not self.revokes_event_id:
            raise ValueError("revoke requires revokes_event_id.")
        return self


def _schema_major(version: Any) -> int:
    try:
        return int(str(version).split(".")[0])
    except (TypeError, ValueError):
        raise ValueError(f"Unparseable identity event schema_version {version!r}.")


def parse_identity_event(row: Dict[str, Any]) -> IdentityEvent:
    """Parse one audit row. Schema 1.x review rows are mapped without loss of the fields they carry."""
    major = _schema_major(row.get("schema_version", "1.0.0"))
    if major not in SUPPORTED_EVENT_SCHEMA_MAJORS:
        raise ValueError(f"Unsupported identity event schema major version {major}.")
    if major == 2:
        return IdentityEvent.model_validate(row)

    action = str(row.get("action") or "").strip().lower()
    action = LEGACY_ACTION_ALIASES.get(action, action)
    job_id = str(row["job_id"])
    snapshot = row.get("evidence_snapshot") or {}
    rejected_ids = list(row.get("rejected_candidate_ids") or [])
    rejected_players = list(row.get("rejected_player_ids") or [])
    return IdentityEvent(
        schema_version=IDENTITY_EVENT_SCHEMA_VERSION,
        source_schema_version=str(row.get("schema_version", "1.0.0")),
        event_id=str(row["review_id"]),
        event_type=IdentityEventType(action),
        match_id=str(row["match_id"]),
        job_id=job_id,
        subject=TrackletRef(job_id=job_id, tracklet_id=str(row["tracklet_id"]), source_track_id=int(row["track_id"])),
        lifecycle_state=row.get("lifecycle_state"),
        roster_player_id=row.get("assigned_player_id"),
        previous_roster_player_id=row.get("previous_player_id"),
        rejected_roster_player_id=row.get("rejected_player_id"),
        candidate_id=row.get("candidate_id"),
        reconciliation_run_id=(snapshot.get("candidate_snapshot") or {}).get("reconciliation_run_id"),
        previous_event_id=row.get("previous_decision_id"),
        acknowledge_conflict=bool(row.get("temporal_conflict_warning", False)),
        reviewer=str(row.get("reviewer") or "Analyst"),
        notes=row.get("notes"),
        timestamp=str(row["timestamp"]),
        idempotency_key=row.get("idempotency_key"),
        evidence_snapshot={
            **snapshot,
            "legacy_rejected_candidate_ids": rejected_ids,
            "legacy_rejected_player_ids": rejected_players,
        },
    )


@dataclass
class IdentityEventLog:
    """Parsed identity event log in append order, with rows that could not be used reported explicitly."""

    events: List[IdentityEvent]
    skipped: List[Dict[str, Any]]
    digest: str
    total_lines: int


def parse_identity_event_log(raw: bytes) -> IdentityEventLog:
    """Parse identity-event-log bytes (append order). Unknown types, unsupported schema majors and an incomplete
    trailing line are reported in ``skipped`` rather than silently dropped."""
    events: List[IdentityEvent] = []
    skipped: List[Dict[str, Any]] = []
    lines = raw.split(b"\n")
    total = 0
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        total += 1
        try:
            events.append(parse_identity_event(json.loads(line)))
        except (ValueError, KeyError, TypeError) as exc:
            trailing = line_no == len(lines) and not raw.endswith(b"\n")
            skipped.append({
                "line": line_no,
                "reason": "INCOMPLETE_TRAILING_LINE" if trailing else "UNREADABLE_OR_UNSUPPORTED_EVENT",
                "error": f"{type(exc).__name__}: {exc}"[:300],
            })
    return IdentityEventLog(events=events, skipped=skipped, digest=hashlib.sha256(raw).hexdigest(), total_lines=total)


def read_identity_events(store: LocalStorageService, match_id: str) -> IdentityEventLog:
    """Read ``reviews/audit_history.jsonl`` in append order without modifying it (see parse_identity_event_log)."""
    clean = store.validate_identifier(match_id, "match_id")
    path = store.safe_resolve(Path("matches") / clean / "reviews" / "audit_history.jsonl")
    if not path.is_file():
        return IdentityEventLog(events=[], skipped=[], digest=hashlib.sha256(b"").hexdigest(), total_lines=0)
    return parse_identity_event_log(path.read_bytes())


# ---------------------------------------------------------------------------
# Canonical identity allocation ledger (pure; no membership logic – that is Phase 5)
# ---------------------------------------------------------------------------
@dataclass
class IdentityAllocation:
    canonical_identity_id: str
    display_player_number: int
    allocated_by_event_id: str
    superseded_by_canonical_identity_id: Optional[str] = None
    superseded_by_event_id: Optional[str] = None
    retired_by_event_id: Optional[str] = None
    history: List[Dict[str, str]] = field(default_factory=list)

    @property
    def active(self) -> bool:
        return self.superseded_by_canonical_identity_id is None and self.retired_by_event_id is None


class CanonicalIdentityLedger:
    """Deterministic allocation of canonical identity IDs and display numbers from event-log order.

    Every operation is keyed by the event that causes it, so replaying the same events (for example
    after a restart) yields identical results, and re-applying an already applied event is a no-op.
    """

    def __init__(self, match_id: str) -> None:
        if not match_id:
            raise ValueError("match_id is required.")
        self.match_id = match_id
        self._by_id: Dict[str, IdentityAllocation] = {}
        self._by_event: Dict[str, str] = {}
        self._applied_ops: Dict[str, str] = {}
        self._next_number = 1

    # -- queries -----------------------------------------------------------
    def get(self, canonical_identity_id: str) -> IdentityAllocation:
        try:
            return self._by_id[canonical_identity_id]
        except KeyError:
            raise KeyError(f"Unknown canonical identity '{canonical_identity_id}'.") from None

    def resolve(self, canonical_identity_id: str) -> str:
        """Follow merge supersession to the currently active surviving identity."""
        seen = set()
        current = self.get(canonical_identity_id)
        while current.superseded_by_canonical_identity_id is not None:
            if current.canonical_identity_id in seen:
                raise ValueError("Cycle in canonical identity supersession.")
            seen.add(current.canonical_identity_id)
            current = self.get(current.superseded_by_canonical_identity_id)
        return current.canonical_identity_id

    def allocations(self) -> List[IdentityAllocation]:
        return sorted(self._by_id.values(), key=lambda a: a.display_player_number)

    # -- operations --------------------------------------------------------
    def allocate(self, event_id: str) -> IdentityAllocation:
        """Allocate a new identity for the given founding event (idempotent per event)."""
        if event_id in self._by_event:
            return self._by_id[self._by_event[event_id]]
        cid = allocate_canonical_identity_id(self.match_id, event_id)
        alloc = IdentityAllocation(
            canonical_identity_id=cid,
            display_player_number=self._next_number,
            allocated_by_event_id=event_id,
            history=[{"op": "allocate", "event_id": event_id}],
        )
        self._next_number += 1
        self._by_id[cid] = alloc
        self._by_event[event_id] = cid
        return alloc

    def merge(self, cid_a: str, cid_b: str, event_id: str) -> IdentityAllocation:
        """Merge two active identities; the earliest-allocated (lowest display number) survives."""
        if self._applied_ops.get(event_id) == "merge":
            return self.get(self.resolve(cid_a))
        a, b = self.get(cid_a), self.get(cid_b)
        if not (a.active and b.active):
            raise ValueError("Only active canonical identities can be merged.")
        if a.canonical_identity_id == b.canonical_identity_id:
            raise ValueError("Cannot merge a canonical identity with itself.")
        survivor, absorbed = (a, b) if a.display_player_number < b.display_player_number else (b, a)
        absorbed.superseded_by_canonical_identity_id = survivor.canonical_identity_id
        absorbed.superseded_by_event_id = event_id
        absorbed.history.append({"op": "merged_into", "event_id": event_id,
                                 "canonical_identity_id": survivor.canonical_identity_id})
        survivor.history.append({"op": "absorbed", "event_id": event_id,
                                 "canonical_identity_id": absorbed.canonical_identity_id})
        self._applied_ops[event_id] = "merge"
        return survivor

    def split(self, cid: str, event_id: str) -> IdentityAllocation:
        """Split departing members out of an active identity; the source keeps its ID and number."""
        source = self.get(cid)
        if self._applied_ops.get(event_id) == "split":
            return self._by_id[self._by_event[event_id]]
        if not source.active:
            raise ValueError("Only an active canonical identity can be split.")
        new = self.allocate(event_id)
        new.history.append({"op": "split_from", "event_id": event_id, "canonical_identity_id": cid})
        source.history.append({"op": "split_out", "event_id": event_id,
                               "canonical_identity_id": new.canonical_identity_id})
        self._applied_ops[event_id] = "split"
        return new

    def retire(self, cid: str, event_id: str) -> IdentityAllocation:
        """Retire an identity whose support was fully revoked; its ID and number are never reused."""
        alloc = self.get(cid)
        if alloc.retired_by_event_id == event_id:
            return alloc
        if not alloc.active:
            raise ValueError("Only an active canonical identity can be retired.")
        alloc.retired_by_event_id = event_id
        alloc.history.append({"op": "retire", "event_id": event_id})
        return alloc


# ---------------------------------------------------------------------------
# Task 2.3: pairwise tracklet decision projection (reader side; events are written from Phase 6)
# ---------------------------------------------------------------------------
PAIRWISE_EVENT_TYPES = {IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS}
TRACKLET_PAIR_CONSTRAINT = "TRACKLET_TRACKLET"


def tracklet_pair_key(a: TrackletRef, b: TrackletRef) -> tuple:
    """Order-independent, job-scoped identity of a tracklet pair: A->B and B->A are the same pair."""
    return tuple(sorted(((a.job_id, a.tracklet_id), (b.job_id, b.tracklet_id))))


@dataclass
class TrackletRelationProjection:
    """Active pairwise decisions derived from the event log. Rebuildable; never authoritative by itself.

    ``links``         pairs with >= 1 active link_tracklets event and no active cannot_link_tracklets event
    ``cannot_links``  pairs with >= 1 active cannot_link_tracklets event and no active link event
    ``conflicts``     pairs with both kinds active (never resolved by event order; needs a human)
    ``issues``        events that could not be applied, with an explicit reason
    """

    links: List[Dict[str, Any]]
    cannot_links: List[Dict[str, Any]]
    conflicts: List[Dict[str, Any]]
    issues: List[Dict[str, Any]]
    revoked_event_ids: List[str]

    def as_manifest_collections(self) -> Dict[str, Any]:
        return {"tracklet_links": self.links, "decision_conflicts": self.conflicts,
                "decision_projection_issues": self.issues}


def project_tracklet_relations(
    events: List[IdentityEvent],
    match_id: str,
    resolve: Optional[Any] = None,
) -> TrackletRelationProjection:
    """Project link / cannot-link / revoke events into active pairwise relations.

    Rules: events are applied in log order; the first occurrence of an event_id wins. A pair is job-scoped
    (cross-job pairs are not supported and are reported). ``revoke`` withdraws exactly one earlier pairwise
    event of the same match and job whose pair includes the revoke's subject; repeated revokes are no-ops.
    Independent supporting events keep a relation active. Contradictory active relations become conflicts.
    ``resolve(ref) -> bool`` optionally verifies that a TrackletRef exists in the job's evidence.
    """
    seen: Dict[str, IdentityEvent] = {}
    order: Dict[str, int] = {}
    support: Dict[tuple, Dict[str, List[str]]] = {}
    revoked: Dict[str, str] = {}
    issues: List[Dict[str, Any]] = []

    def issue(event: IdentityEvent, reason: str, **extra: Any) -> None:
        issues.append({"event_id": event.event_id, "event_type": event.event_type.value, "job_id": event.job_id,
                       "reason": reason, **extra})

    for position, event in enumerate(events):
        if event.event_id in seen:
            issue(event, "DUPLICATE_EVENT_ID")
            continue
        seen[event.event_id] = event
        order[event.event_id] = position
        if event.match_id != match_id:
            issue(event, "MATCH_SCOPE_MISMATCH")
            continue
        if event.event_type in PAIRWISE_EVENT_TYPES:
            obj = event.object_tracklet
            if obj.job_id != event.job_id:
                issue(event, "UNSUPPORTED_CROSS_JOB_PAIR")
                continue
            if resolve is not None and not (resolve(event.subject) and resolve(obj)):
                issue(event, "UNRESOLVED_TRACKLET_REFERENCE")
                continue
            pair = tracklet_pair_key(event.subject, obj)
            kind = "link" if event.event_type == IdentityEventType.LINK_TRACKLETS else "cannot_link"
            support.setdefault(pair, {"link": [], "cannot_link": []})[kind].append(event.event_id)
        elif event.event_type == IdentityEventType.REVOKE:
            target_id = event.revokes_event_id
            target = seen.get(target_id) if target_id != event.event_id else None
            if target is None or order[target_id] >= position:
                issue(event, "REVOKE_TARGET_NOT_FOUND", revokes_event_id=target_id)
                continue
            if target.event_type not in PAIRWISE_EVENT_TYPES:
                issue(event, "REVOKE_TARGET_NOT_SUPPORTED_IN_TASK_2_3", revokes_event_id=target_id,
                      target_event_type=target.event_type.value)
                continue
            if target.match_id != event.match_id or target.job_id != event.job_id:
                issue(event, "REVOKE_SCOPE_MISMATCH", revokes_event_id=target_id)
                continue
            target_pair = tracklet_pair_key(target.subject, target.object_tracklet)
            if (event.subject.job_id, event.subject.tracklet_id) not in target_pair:
                issue(event, "REVOKE_SUBJECT_MISMATCH", revokes_event_id=target_id)
                continue
            if target_id in revoked:
                issue(event, "REVOKE_DUPLICATE", revokes_event_id=target_id, first_revoked_by=revoked[target_id])
                continue
            kind = "link" if target.event_type == IdentityEventType.LINK_TRACKLETS else "cannot_link"
            entry = support.get(target_pair, {}).get(kind, [])
            if target_id in entry:
                entry.remove(target_id)
            revoked[target_id] = event.event_id
        elif event.event_type in {IdentityEventType.MERGE_IDENTITIES, IdentityEventType.SPLIT_IDENTITY,
                                  IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER}:
            issue(event, "DEFERRED_TO_CANONICAL_STORE_PHASE_5")
        elif event.source_schema_version.split(".")[0] != "1":
            # Schema-2 roster decisions have no writer yet (Phase 6) and are not projected here.
            issue(event, "SCHEMA2_ROSTER_EVENT_NOT_PROJECTED")

    def describe(pair: tuple, ids: List[str]) -> Dict[str, Any]:
        (job_a, trk_a), (job_b, trk_b) = pair
        first = seen[ids[0]]
        return {"constraint_type": TRACKLET_PAIR_CONSTRAINT, "job_id": job_a, "tracklet_id": trk_a,
                "other_job_id": job_b, "other_tracklet_id": trk_b, "event_ids": list(ids),
                "review_id": first.event_id, "timestamp": first.timestamp, "reviewer": first.reviewer,
                "reason": first.notes}

    links, cannot_links, conflicts = [], [], []
    for pair in sorted(support):
        link_ids = sorted(support[pair]["link"], key=order.__getitem__)
        cannot_ids = sorted(support[pair]["cannot_link"], key=order.__getitem__)
        if link_ids and cannot_ids:
            conflicts.append({**describe(pair, link_ids + cannot_ids), "relation": "CONFLICT",
                              "link_event_ids": link_ids, "cannot_link_event_ids": cannot_ids})
        elif link_ids:
            links.append({**describe(pair, link_ids), "relation": "ACCEPTED_LINK"})
        elif cannot_ids:
            cannot_links.append({**describe(pair, cannot_ids), "relation": "CANNOT_LINK"})
    return TrackletRelationProjection(links=links, cannot_links=cannot_links, conflicts=conflicts,
                                      issues=issues, revoked_event_ids=sorted(revoked, key=order.__getitem__))

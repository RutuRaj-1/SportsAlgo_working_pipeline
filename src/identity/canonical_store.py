"""Phase 5: persistent match-scoped canonical player identity store.

The store is a *rebuildable projection* of the authoritative identity event log
(``matches/<m>/reviews/audit_history.jsonl``). It is never an independent authority and never writes events.

Allocation (Phase 1, unchanged): IDs come from ``allocate_canonical_identity_id(match_id, allocating key)`` and display
numbers from the ``CanonicalIdentityLedger`` in event-log order. Neither is derived from members, so growth, roster
binding, rebuilds and restarts keep them. Membership is recomputed after every event from the *active* human edges:

* ``link_tracklets`` (same job only), ``merge_identities`` and roster bindings. A roster binding is the latest legacy
  ``confirm``/``manual_assign``/``reassign`` row of a tracklet (``reject``/``mark_unknown``/``defer`` remove it, the
  same latest-wins rule as ``decisions.json``) or an ``assign_identity_to_roster`` event. Tracklets bound to the same
  active roster player share a component. Bindings to players that are not active are reported and not applied.
* ``revoke`` withdraws one earlier link / cannot-link / assign / merge / split event (same match and job, subject must
  be part of the target). Legacy review rows are corrected with later review rows, not ``revoke``.
* ``split_identity`` suppresses every active link/merge edge between the departing members and the remaining members
  at that moment, so an obsolete edge cannot rejoin them. If they stay connected (for example both sides are bound to
  the same roster player), the split is refused with ``SPLIT_BLOCKED_STILL_CONNECTED``. Revoking the split restores the
  suppressed edges. Roster bindings follow the human events that support them.

A component qualifies as an identity when it has >= 2 tracklets or a tracklet plus a roster player. After each event:
an identity whose members all left retires; an identity whose members span several components stays with its home
part (the part holding its bound roster player, else its earliest-joined member; for a split, the earliest-joined
*remaining* member); other parts get identities allocated by that event (split if they came from an identity); two
identities in one component merge into the earliest-allocated one (absorbed IDs are kept as aliases). Extra
allocations caused by the same event use the keys ``<event_id>#2``, ``#3``, ... in a deterministic order.

Validation of the final components (never resolved automatically; any conflict makes the identity AMBIGUOUS):
active cannot-link inside a component (including transitive ones), two different roster players, a tracklet bound
to a player it was rejected for, and exact genuine-frame co-presence of two members (Stage 9 rows with
``is_synthetic == False``). Acknowledgement flags are recorded but never clear a conflict. Overlap of full extents
caused only by synthetic rows is a warning. Without a synthetic flag a full-extent overlap is treated as a conflict.
Cross-job frame comparison is only made when both jobs come from the same source video; otherwise the pair is
reported as ``CROSS_JOB_ALIGNMENT_UNVERIFIED``. The 30 s rolling window is not an identity constraint.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

from src.exp_det_track.identity_reconciliation import ComponentConflictValidator
from src.pipeline.image_artifacts import atomic_write
from src.storage.local_store import LocalStorageService, StorageConflictError, StorageError, _utc_now, get_local_store

from .contracts import CanonicalIdentity, CanonicalIdentityState, TrackletIdentityResolution, TrackletRef
from .evidence_provenance import STAGE9, artifact_hash
from .identity_events import (
    CanonicalIdentityLedger,
    IdentityEvent,
    IdentityEventType,
    parse_identity_event_log,
)
from .identity_lock import identity_write_section
from .media_clock import MEDIA_TIMESTAMPS, resolve_media_clock
from .rolling_memory import json_bytes
from .roster_manager import RosterManager
from .tracklet_layer import make_tracklet_id

CANONICAL_STORE_SCHEMA_VERSION = "1.0.0"
CANONICAL_PROJECTION_ALGORITHM_VERSION = "1.0.0"
CANONICAL_DIR = "identity_canonical"
IDENTITIES_FILE = "identities.json"
MANIFEST_FILE = "manifest.json"
ACTIVE_FILE = "active.json"

LEGACY_BINDING_TYPES = {IdentityEventType.CONFIRM, IdentityEventType.MANUAL_ASSIGN, IdentityEventType.REASSIGN}
LEGACY_REVIEW_TYPES = LEGACY_BINDING_TYPES | {
    IdentityEventType.REJECT, IdentityEventType.MARK_UNKNOWN, IdentityEventType.DEFER,
}
REVOCABLE_TYPES = {
    IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS,
    IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER, IdentityEventType.MERGE_IDENTITIES, IdentityEventType.SPLIT_IDENTITY,
}
BOUND_LIFECYCLE_STATES = {None, "CONFIRMED", "MANUALLY_ASSIGNED"}


# ---------------------------------------------------------------------------------------------------------------
# Stage 9 observation index (one read per job per source checksum; shared by every component check)
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TrackletObservations:
    job_id: str
    tracklet_id: str
    source_track_id: int
    first_frame: int
    last_frame: int
    row_count: int
    synthetic_count: int
    genuine_frames: Optional[np.ndarray]  # sorted unique frame ids; None when the job has no synthetic flag


@dataclass
class JobObservationIndex:
    job_id: str
    status: str
    stage_9_sha256: Optional[str]
    source_video_sha256: Optional[str]
    has_synthetic_flag: bool
    tracklets: Dict[str, TrackletObservations] = field(default_factory=dict)
    clock: Any = None
    clock_provenance: Optional[Dict[str, Any]] = None


_OBS_CACHE: "OrderedDict[Tuple[str, str], Tuple[str, bool, Dict[str, TrackletObservations]]]" = OrderedDict()
_OBS_LOCK = threading.Lock()
_OBS_CACHE_SIZE = 8


def _read_stage9_observations(path: Path, sha: str) -> Tuple[str, bool, Dict[str, TrackletObservations]]:
    key = (str(path), sha)
    with _OBS_LOCK:
        if key in _OBS_CACHE:
            _OBS_CACHE.move_to_end(key)
            return _OBS_CACHE[key]
    names = pq.read_schema(path).names
    has_flag = "is_synthetic" in names
    table = pq.read_table(path, columns=["track_id", "frame_id", *(["is_synthetic"] if has_flag else [])])
    tids = np.asarray(table.column("track_id").to_numpy(), dtype=np.int64)
    fids = np.asarray(table.column("frame_id").to_numpy(), dtype=np.int64)
    if has_flag:
        flag = table.column("is_synthetic").to_pylist()
        genuine_mask = np.asarray([value is False for value in flag], dtype=bool)
    else:
        genuine_mask = None
    order = np.lexsort((fids, tids))
    tids, fids = tids[order], fids[order]
    if genuine_mask is not None:
        genuine_mask = genuine_mask[order]
    tracklets: Dict[str, TrackletObservations] = {}
    if tids.size:
        bounds = np.flatnonzero(np.diff(tids)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [tids.size]))
        for s, e in zip(starts.tolist(), ends.tolist()):
            tid = int(tids[s])
            frames = fids[s:e]
            genuine = np.unique(frames[genuine_mask[s:e]]) if genuine_mask is not None else None
            synthetic = int((~genuine_mask[s:e]).sum()) if genuine_mask is not None else 0
            tracklet_id = make_tracklet_id(tid)
            tracklets[tracklet_id] = TrackletObservations(
                job_id="", tracklet_id=tracklet_id, source_track_id=tid, first_frame=int(frames.min()),
                last_frame=int(frames.max()), row_count=int(e - s), synthetic_count=synthetic, genuine_frames=genuine,
            )
    result = ("AVAILABLE" if has_flag else "AVAILABLE_NO_SYNTHETIC_FLAG", has_flag, tracklets)
    with _OBS_LOCK:
        _OBS_CACHE[key] = result
        while len(_OBS_CACHE) > _OBS_CACHE_SIZE:
            _OBS_CACHE.popitem(last=False)
    return result


def _job_source_video(store: LocalStorageService, match_id: str, job_id: str) -> Optional[str]:
    path = store.get_job_output_dir(match_id, job_id) / "effective_config.json"
    try:
        value = json.loads(path.read_text(encoding="utf-8")).get("source_video_sha256")
        return str(value) if value else None
    except (OSError, ValueError, AttributeError):
        return None


def load_job_observations(store: LocalStorageService, match_id: str, job_id: str, *,
                          with_clock: bool = True) -> JobObservationIndex:
    """Read-only Stage 9 observation index for one job (cached per Stage 9 checksum)."""
    path = store.get_job_output_dir(match_id, job_id) / STAGE9
    sha = artifact_hash(path)
    source = _job_source_video(store, match_id, job_id)
    if sha is None:
        return JobObservationIndex(job_id, "UNAVAILABLE_NO_STAGE9", None, source, False)
    try:
        status, has_flag, tracklets = _read_stage9_observations(path, sha)
    except (OSError, ValueError, KeyError) as exc:
        return JobObservationIndex(job_id, f"UNAVAILABLE_STAGE9_UNREADABLE: {type(exc).__name__}", sha, source, False)
    clock = resolve_media_clock(store, match_id, job_id) if with_clock else None
    return JobObservationIndex(
        job_id=job_id, status=status, stage_9_sha256=sha, source_video_sha256=source, has_synthetic_flag=has_flag,
        tracklets={tid: TrackletObservations(job_id, *(getattr(obs, f) for f in (
            "tracklet_id", "source_track_id", "first_frame", "last_frame", "row_count", "synthetic_count",
            "genuine_frames"))) for tid, obs in tracklets.items()},
        clock=clock, clock_provenance=clock.provenance() if clock is not None else None,
    )


def canonical_jobs(store: LocalStorageService, match_id: str) -> List[str]:
    """Completed CV jobs of the match whose Stage 9 output exists (the canonical tracklet universe), sorted."""
    jobs = []
    for job in store.list_match_jobs(match_id):
        if job.get("status") != "completed" or job.get("pipeline_id") == "input_analysis":
            continue
        if (store.get_job_output_dir(match_id, job["job_id"]) / STAGE9).is_file():
            jobs.append(job["job_id"])
    return sorted(jobs)


# ---------------------------------------------------------------------------------------------------------------
# Event replay
# ---------------------------------------------------------------------------------------------------------------
def _tnode(job_id: str, tracklet_id: str) -> str:
    return f"T|{job_id}|{tracklet_id}"


def _pnode(player_id: str) -> str:
    return f"P|{player_id}"


def _is_tracklet(node: str) -> bool:
    return node.startswith("T|")


def _split_tnode(node: str) -> Tuple[str, str]:
    _, job_id, tracklet_id = node.split("|", 2)
    return job_id, tracklet_id


class _Replay:
    """Applies the identity event log in order and keeps the ledger allocation in step with membership."""

    def __init__(self, match_id: str, universe: Dict[Tuple[str, str], int], active_players: Dict[str, Any]):
        self.match_id = match_id
        self.universe = universe
        self.players = active_players
        self.ledger = CanonicalIdentityLedger(match_id)
        self.seen: Dict[str, IdentityEvent] = {}
        self.position: Dict[str, int] = {}
        self.edges: Dict[str, Dict[str, Any]] = {}          # link / merge / roster_assign edges keyed by event id
        self.cannot: Dict[str, Tuple[str, str]] = {}
        self.binding: Dict[str, Tuple[str, str]] = {}       # tracklet node -> (player_id, event_id) latest review
        self.review_state: Dict[str, Dict[str, Any]] = {}
        self.rejections: Dict[str, Dict[str, str]] = {}      # tracklet node -> {player_id: reject event id}
        self.revoked: Dict[str, str] = {}
        self.suppressed: Dict[str, Set[str]] = {}            # split event id -> suppressed edge event ids
        self.members: Dict[str, Dict[str, int]] = {}         # active cid -> {tracklet node: join sequence}
        self.bound_player: Dict[str, Optional[str]] = {}
        self.join_event: Dict[Tuple[str, str], str] = {}     # (cid, tracklet node) -> event that joined it
        self.allocation_event: Dict[str, str] = {}           # allocation key -> real event id
        self.aliases: Dict[str, List[str]] = {}
        self.issues: List[Dict[str, Any]] = []
        self._seq = 0

    # -- helpers -----------------------------------------------------------------------------------------------
    def issue(self, event: IdentityEvent, reason: str, **extra: Any) -> None:
        self.issues.append({"event_id": event.event_id, "event_type": event.event_type.value,
                            "job_id": event.job_id, "reason": reason, **extra})

    def resolved(self, ref: Optional[TrackletRef]) -> bool:
        return ref is not None and self.universe.get((ref.job_id, ref.tracklet_id)) == int(ref.source_track_id)

    def active_cid(self, event: IdentityEvent, cid: Optional[str]) -> Optional[str]:
        try:
            current = self.ledger.resolve(cid)
        except (KeyError, ValueError):
            self.issue(event, "UNKNOWN_CANONICAL_IDENTITY", canonical_identity_id=cid)
            return None
        if current not in self.members:
            self.issue(event, "CANONICAL_IDENTITY_NOT_ACTIVE", canonical_identity_id=cid)
            return None
        return current

    def suppressed_edges(self) -> Set[str]:
        out: Set[str] = set()
        for split_id, edge_ids in self.suppressed.items():
            if split_id not in self.revoked:
                out |= edge_ids
        return out

    def active_edges(self) -> List[Dict[str, Any]]:
        suppressed = self.suppressed_edges()
        edges = [edge for eid, edge in self.edges.items() if eid not in self.revoked and eid not in suppressed]
        edges.extend({"kind": "roster_review", "event_id": eid, "a": node, "b": _pnode(pid)}
                     for node, (pid, eid) in self.binding.items())
        return edges

    @staticmethod
    def components(edges: Iterable[Dict[str, Any]]) -> List[frozenset]:
        parent: Dict[str, str] = {}

        def find(x: str) -> str:
            parent.setdefault(x, x)
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for edge in edges:
            ra, rb = find(edge["a"]), find(edge["b"])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        groups: Dict[str, Set[str]] = {}
        for node in list(parent):
            groups.setdefault(find(node), set()).add(node)
        qualifying = []
        for nodes in groups.values():
            tracklets = sum(1 for n in nodes if _is_tracklet(n))
            if tracklets >= 2 or (tracklets >= 1 and len(nodes) > tracklets):
                qualifying.append(frozenset(nodes))
        return sorted(qualifying, key=lambda c: min(n for n in c if _is_tracklet(n)))

    def number(self, cid: str) -> int:
        return self.ledger.get(cid).display_player_number

    # -- allocation --------------------------------------------------------------------------------------------
    def reallocate(self, event: IdentityEvent, *, split_source: Optional[str] = None,
                   departing: Optional[Set[str]] = None) -> None:
        comps = self.components(self.active_edges())
        node_comp = {node: i for i, comp in enumerate(comps) for node in comp}
        keys = iter([event.event_id] + [f"{event.event_id}#{k}" for k in range(2, 10_000)])
        home: Dict[str, int] = {}
        for cid in sorted(self.members, key=self.number):
            members = self.members[cid]
            parts = sorted({node_comp[t] for t in members if t in node_comp})
            if not parts:
                self.ledger.retire(cid, event.event_id)
                continue
            pid = self.bound_player.get(cid)
            anchored = [i for i in parts if pid and _pnode(pid) in comps[i]]
            pool = [t for t in members if t in node_comp]
            if cid == split_source and departing:
                remaining = [t for t in pool if t not in departing]
                pool = remaining or pool
                anchored = []
            if anchored:
                home[cid] = anchored[0]
            else:
                home[cid] = node_comp[min(pool, key=lambda t: (members[t], t))]
        claims: Dict[int, List[str]] = {}
        for cid in sorted(home, key=self.number):
            claims.setdefault(home[cid], []).append(cid)

        new_members: Dict[str, Dict[str, int]] = {}
        new_bound: Dict[str, Optional[str]] = {}
        for i, comp in enumerate(comps):
            tracklets = sorted(n for n in comp if _is_tracklet(n))
            claimants = claims.get(i, [])
            kept: Dict[str, int] = {}
            if claimants:
                cid = claimants[0]
                kept = {t: s for t, s in self.members[cid].items() if t in comp}
                for other in claimants[1:]:
                    key = next(keys)
                    self.ledger.merge(cid, other, key)
                    self.allocation_event[key] = event.event_id
                    self.aliases.setdefault(cid, []).append(other)
                    self.aliases[cid].extend(self.aliases.pop(other, []))
            else:
                donors = sorted({c for c, m in self.members.items() if any(t in m for t in tracklets)},
                                key=self.number)
                key = next(keys)
                alloc = (self.ledger.split(self.ledger.resolve(donors[0]), key) if donors
                         else self.ledger.allocate(key))
                self.allocation_event[key] = event.event_id
                cid = alloc.canonical_identity_id
                previous = {t: s for c in donors for t, s in self.members[c].items() if t in comp}
                for t in sorted(previous, key=lambda t: (previous[t], t)):
                    self._seq += 1
                    kept[t] = self._seq
                for t in kept:
                    self.join_event.setdefault((cid, t), event.event_id)
            for t in tracklets:
                if t not in kept:
                    self._seq += 1
                    kept[t] = self._seq
                    self.join_event[(cid, t)] = event.event_id
            new_members[cid] = kept
            players = sorted(n[2:] for n in comp if not _is_tracklet(n))
            new_bound[cid] = players[0] if len(players) == 1 else None
        self.members, self.bound_player = new_members, new_bound

    # -- event application -------------------------------------------------------------------------------------
    def apply(self, event: IdentityEvent, position: int) -> None:
        eid = event.event_id
        if eid in self.seen:
            self.issue(event, "DUPLICATE_EVENT_ID")
            return
        self.seen[eid] = event
        self.position[eid] = position
        if event.match_id != self.match_id:
            self.issue(event, "MATCH_SCOPE_MISMATCH")
            return
        et = event.event_type
        if et in LEGACY_REVIEW_TYPES:
            self._apply_review(event)
        elif et in (IdentityEventType.LINK_TRACKLETS, IdentityEventType.CANNOT_LINK_TRACKLETS):
            self._apply_pair(event)
        elif et == IdentityEventType.ASSIGN_IDENTITY_TO_ROSTER:
            self._apply_assign(event)
        elif et == IdentityEventType.MERGE_IDENTITIES:
            self._apply_merge(event)
        elif et == IdentityEventType.SPLIT_IDENTITY:
            self._apply_split(event)
        elif et == IdentityEventType.REVOKE:
            self._apply_revoke(event)
        else:  # pragma: no cover - every IdentityEventType is handled above
            self.issue(event, "UNSUPPORTED_EVENT_TYPE")

    def _apply_review(self, event: IdentityEvent) -> None:
        if not self.resolved(event.subject):
            self.issue(event, "UNRESOLVED_TRACKLET_REFERENCE")
            return
        node = _tnode(event.job_id, event.subject.tracklet_id)
        self.review_state[node] = {"lifecycle_state": event.lifecycle_state, "action": event.event_type.value,
                                   "event_id": event.event_id}
        pid = event.roster_player_id
        if event.event_type in LEGACY_BINDING_TYPES and pid and event.lifecycle_state in BOUND_LIFECYCLE_STATES:
            if pid not in self.players:
                self.binding.pop(node, None)
                self.issue(event, "ROSTER_PLAYER_NOT_ACTIVE", roster_player_id=pid)
            else:
                self.binding[node] = (pid, event.event_id)
                self.rejections.get(node, {}).pop(pid, None)
        else:
            self.binding.pop(node, None)
            if event.event_type == IdentityEventType.REJECT:
                snapshot = (event.evidence_snapshot or {}).get("candidate_snapshot") or {}
                rejected = event.rejected_roster_player_id or snapshot.get("candidate_player_id")
                if rejected:
                    self.rejections.setdefault(node, {})[str(rejected)] = event.event_id
        self.reallocate(event)

    def _apply_pair(self, event: IdentityEvent) -> None:
        obj = event.object_tracklet
        if obj.job_id != event.job_id:
            self.issue(event, "UNSUPPORTED_CROSS_JOB_PAIR")
            return
        if not (self.resolved(event.subject) and self.resolved(obj)):
            self.issue(event, "UNRESOLVED_TRACKLET_REFERENCE")
            return
        a, b = sorted((_tnode(event.job_id, event.subject.tracklet_id), _tnode(obj.job_id, obj.tracklet_id)))
        if event.event_type == IdentityEventType.LINK_TRACKLETS:
            self.edges[event.event_id] = {"kind": "link", "event_id": event.event_id, "a": a, "b": b,
                                          "acknowledge_conflict": bool(event.acknowledge_conflict)}
            self.reallocate(event)
        else:
            self.cannot[event.event_id] = (a, b)

    def _apply_assign(self, event: IdentityEvent) -> None:
        cid = self.active_cid(event, event.canonical_identity_id)
        if cid is None:
            return
        node = _tnode(event.job_id, event.subject.tracklet_id)
        if not self.resolved(event.subject) or node not in self.members[cid]:
            self.issue(event, "SUBJECT_NOT_IDENTITY_MEMBER", canonical_identity_id=cid)
            return
        if event.roster_player_id not in self.players:
            self.issue(event, "ROSTER_PLAYER_NOT_ACTIVE", roster_player_id=event.roster_player_id)
            return
        self.edges[event.event_id] = {"kind": "roster_assign", "event_id": event.event_id, "a": node,
                                      "b": _pnode(event.roster_player_id)}
        self.reallocate(event)

    def _apply_merge(self, event: IdentityEvent) -> None:
        cid_a = self.active_cid(event, event.canonical_identity_id)
        cid_b = self.active_cid(event, event.other_canonical_identity_id)
        if cid_a is None or cid_b is None:
            return
        if cid_a == cid_b:
            self.issue(event, "MERGE_SAME_IDENTITY", canonical_identity_id=cid_a)
            return
        a = _tnode(event.job_id, event.subject.tracklet_id)
        if not self.resolved(event.subject) or a not in self.members[cid_a]:
            self.issue(event, "SUBJECT_NOT_IDENTITY_MEMBER", canonical_identity_id=cid_a)
            return
        if event.object_tracklet is not None:
            b = _tnode(event.object_tracklet.job_id, event.object_tracklet.tracklet_id)
            if not self.resolved(event.object_tracklet) or b not in self.members[cid_b]:
                self.issue(event, "OBJECT_NOT_IDENTITY_MEMBER", canonical_identity_id=cid_b)
                return
        else:
            b = min(self.members[cid_b])
        self.edges[event.event_id] = {"kind": "merge", "event_id": event.event_id, "a": min(a, b), "b": max(a, b),
                                      "acknowledge_conflict": bool(event.acknowledge_conflict)}
        self.reallocate(event)

    def _apply_split(self, event: IdentityEvent) -> None:
        cid = self.active_cid(event, event.canonical_identity_id)
        if cid is None:
            return
        members = self.members[cid]
        departing = set()
        for ref in event.departing_members:
            node = _tnode(ref.job_id, ref.tracklet_id)
            if not self.resolved(ref) or node not in members:
                self.issue(event, "DEPARTING_MEMBER_NOT_IN_IDENTITY", canonical_identity_id=cid,
                           tracklet_id=ref.tracklet_id, departing_job_id=ref.job_id)
                return
            departing.add(node)
        remaining = set(members) - departing
        if not remaining:
            self.issue(event, "SPLIT_WOULD_EMPTY_SOURCE", canonical_identity_id=cid)
            return
        suppressed = self.suppressed_edges()
        crossing = {eid for eid, edge in self.edges.items()
                    if eid not in self.revoked and eid not in suppressed and edge["kind"] in ("link", "merge")
                    and ((edge["a"] in departing and edge["b"] in remaining)
                         or (edge["b"] in departing and edge["a"] in remaining))}
        self.suppressed[event.event_id] = crossing
        comps = self.components(self.active_edges())
        node_comp = {node: i for i, comp in enumerate(comps) for node in comp}
        if any(node_comp.get(d) is not None and node_comp.get(d) == node_comp.get(r)
               for d in departing for r in remaining):
            del self.suppressed[event.event_id]
            self.issue(event, "SPLIT_BLOCKED_STILL_CONNECTED", canonical_identity_id=cid)
            return
        self.reallocate(event, split_source=cid, departing=departing)

    def _apply_revoke(self, event: IdentityEvent) -> None:
        target_id = event.revokes_event_id
        target = self.seen.get(target_id) if target_id != event.event_id else None
        if target is None or self.position[target_id] >= self.position[event.event_id]:
            self.issue(event, "REVOKE_TARGET_NOT_FOUND", revokes_event_id=target_id)
            return
        if target.event_type in LEGACY_REVIEW_TYPES:
            self.issue(event, "REVOKE_TARGET_LEGACY_REVIEW_USE_REVIEW_ACTION", revokes_event_id=target_id)
            return
        if target.event_type not in REVOCABLE_TYPES:
            self.issue(event, "REVOKE_TARGET_NOT_SUPPORTED", revokes_event_id=target_id,
                       target_event_type=target.event_type.value)
            return
        if target.match_id != event.match_id or target.job_id != event.job_id:
            self.issue(event, "REVOKE_SCOPE_MISMATCH", revokes_event_id=target_id)
            return
        involved = {(target.subject.job_id, target.subject.tracklet_id)}
        if target.object_tracklet is not None:
            involved.add((target.object_tracklet.job_id, target.object_tracklet.tracklet_id))
        involved |= {(ref.job_id, ref.tracklet_id) for ref in target.departing_members}
        if (event.subject.job_id, event.subject.tracklet_id) not in involved:
            self.issue(event, "REVOKE_SUBJECT_MISMATCH", revokes_event_id=target_id)
            return
        if target_id in self.revoked:
            self.issue(event, "REVOKE_DUPLICATE", revokes_event_id=target_id, first_revoked_by=self.revoked[target_id])
            return
        if target_id not in self.edges and target_id not in self.cannot and target_id not in self.suppressed:
            self.issue(event, "REVOKE_TARGET_NOT_APPLIED", revokes_event_id=target_id)
            return
        self.revoked[target_id] = event.event_id
        if target_id not in self.cannot:
            self.reallocate(event)


# ---------------------------------------------------------------------------------------------------------------
# Validation of the final components
# ---------------------------------------------------------------------------------------------------------------
def _path_events(adjacency: Dict[str, List[Tuple[str, str]]], start: str, goal: str) -> List[str]:
    """Event IDs on one shortest active-edge path between two nodes (explains a transitive conflict)."""
    previous: Dict[str, Tuple[str, str]] = {}
    queue, seen = deque([start]), {start}
    while queue:
        node = queue.popleft()
        if node == goal:
            break
        for nxt, eid in sorted(adjacency.get(node, [])):
            if nxt not in seen:
                seen.add(nxt)
                previous[nxt] = (node, eid)
                queue.append(nxt)
    path: List[str] = []
    node = goal
    while node in previous:
        node, eid = previous[node]
        path.append(eid)
    return list(reversed(path))


def _ref_dict(node: str) -> Dict[str, str]:
    job_id, tracklet_id = _split_tnode(node)
    return {"job_id": job_id, "tracklet_id": tracklet_id}


def _temporal_checks(tracklets: List[str], observations: Optional[Dict[str, JobObservationIndex]],
                     adjacency, edge_ack: Dict[str, bool]) -> Tuple[List[Dict], List[Dict], str]:
    conflicts: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    if observations is None:
        return conflicts, [{"type": "TEMPORAL_VALIDATION_UNAVAILABLE", "reason": "NO_OBSERVATION_INDEX"}], \
            "UNAVAILABLE"
    status = "VERIFIED"
    for i, a in enumerate(tracklets):
        for b in tracklets[i + 1:]:
            (ja, ta), (jb, tb) = _split_tnode(a), _split_tnode(b)
            pair = {"tracklets": [_ref_dict(a), _ref_dict(b)]}
            ia, ib = observations.get(ja), observations.get(jb)
            oa = ia.tracklets.get(ta) if ia else None
            ob = ib.tracklets.get(tb) if ib else None
            if oa is None or ob is None:
                warnings.append({"type": "TEMPORAL_EVIDENCE_UNAVAILABLE", **pair})
                status = "PARTIAL"
                continue
            if ja != jb and not (ia.source_video_sha256 and ia.source_video_sha256 == ib.source_video_sha256):
                warnings.append({"type": "CROSS_JOB_ALIGNMENT_UNVERIFIED", **pair})
                status = "PARTIAL"
                continue
            start, end = max(oa.first_frame, ob.first_frame), min(oa.last_frame, ob.last_frame)
            if start > end:
                continue
            path = _path_events(adjacency, a, b)
            acknowledged = any(edge_ack.get(eid) for eid in path)
            if oa.genuine_frames is None or ob.genuine_frames is None:
                conflicts.append({"type": "FULL_EXTENT_OVERLAP_GENUINE_UNVERIFIED", **pair,
                                  "overlap_start_frame": start, "overlap_end_frame": end,
                                  "supporting_event_ids": path, "acknowledged": acknowledged})
                continue
            common = np.intersect1d(oa.genuine_frames, ob.genuine_frames, assume_unique=True)
            if common.size:
                conflicts.append({"type": "GENUINE_CO_PRESENCE", **pair, "co_present_frame_count": int(common.size),
                                  "first_co_present_frame": int(common[0]), "last_co_present_frame": int(common[-1]),
                                  "supporting_event_ids": path, "acknowledged": acknowledged})
            else:
                warnings.append({"type": "FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY", **pair,
                                 "overlap_start_frame": start, "overlap_end_frame": end})
    return conflicts, warnings, status


def _member_detail(node: str, universe, observations, join_event: str, incident: List[str]) -> Dict[str, Any]:
    job_id, tracklet_id = _split_tnode(node)
    detail: Dict[str, Any] = {"job_id": job_id, "tracklet_id": tracklet_id,
                              "source_track_id": universe[(job_id, tracklet_id)], "joined_by_event_id": join_event,
                              "supporting_event_ids": incident}
    index = (observations or {}).get(job_id)
    obs = index.tracklets.get(tracklet_id) if index else None
    if obs is not None:
        detail.update(first_frame=obs.first_frame, last_frame=obs.last_frame)
        if obs.genuine_frames is not None:
            genuine = obs.genuine_frames
            detail.update(genuine_observation_count=int(genuine.size),
                          first_genuine_frame=int(genuine[0]) if genuine.size else None,
                          last_genuine_frame=int(genuine[-1]) if genuine.size else None)
            clock = index.clock
            if clock is not None and genuine.size:
                first_s, last_s = clock.seconds(int(genuine[0])), clock.seconds(int(genuine[-1]))
                detail.update(first_genuine_seconds=round(first_s, 6) if np.isfinite(first_s) else None,
                              last_genuine_seconds=round(last_s, 6) if np.isfinite(last_s) else None,
                              media_clock_status=clock.status)
    return detail


def _segment_gaps(details: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Chronological genuine-observation gaps between consecutive members of one job (not limited to 30 s)."""
    gaps = []
    by_job: Dict[str, List[Dict[str, Any]]] = {}
    for d in details:
        if d.get("first_genuine_frame") is not None:
            by_job.setdefault(d["job_id"], []).append(d)
    for job_id, items in sorted(by_job.items()):
        items.sort(key=lambda d: (d["first_genuine_frame"], d["tracklet_id"]))
        for prev, nxt in zip(items, items[1:]):
            gap = None
            if prev.get("last_genuine_seconds") is not None and nxt.get("first_genuine_seconds") is not None:
                gap = round(nxt["first_genuine_seconds"] - prev["last_genuine_seconds"], 6)
            gaps.append({"job_id": job_id, "from_tracklet_id": prev["tracklet_id"], "to_tracklet_id": nxt["tracklet_id"],
                         "from_last_genuine_frame": prev["last_genuine_frame"],
                         "to_first_genuine_frame": nxt["first_genuine_frame"], "genuine_gap_seconds": gap})
    return gaps


def project_canonical_identities(
    match_id: str,
    events: Sequence[IdentityEvent],
    *,
    universe: Dict[Tuple[str, str], int],
    active_players: Dict[str, Any],
    observations: Optional[Dict[str, JobObservationIndex]] = None,
    skipped: Sequence[Dict[str, Any]] = (),
    projection_revision: str = "UNPUBLISHED",
    dependencies: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Pure, deterministic projection of the event log into canonical identities (no I/O, no writes)."""
    replay = _Replay(match_id, universe, active_players)
    for position, event in enumerate(events):
        replay.apply(event, position)

    edges = replay.active_edges()
    comps = replay.components(edges)
    node_comp = {node: i for i, comp in enumerate(comps) for node in comp}
    adjacency: Dict[str, List[Tuple[str, str]]] = {}
    edge_ack = {}
    for edge in edges:
        adjacency.setdefault(edge["a"], []).append((edge["b"], edge["event_id"]))
        adjacency.setdefault(edge["b"], []).append((edge["a"], edge["event_id"]))
        edge_ack[edge["event_id"]] = bool(edge.get("acknowledge_conflict"))
    order = replay.position
    active_cannot = {eid: pair for eid, pair in replay.cannot.items() if eid not in replay.revoked}

    identities: List[Dict[str, Any]] = []
    member_of: Dict[str, Dict[str, Any]] = {}
    for cid in sorted(replay.members, key=replay.number):
        members = replay.members[cid]
        comp = comps[node_comp[next(iter(members))]]
        tracklets = sorted(members)
        players = sorted(n[2:] for n in comp if not _is_tracklet(n))
        comp_edges = [e for e in edges if e["a"] in comp]
        conflicts: List[Dict[str, Any]] = []

        # Cannot-link constraints (ComponentConflictValidator over integer node ids, then every violation listed).
        index = {node: k for k, node in enumerate(tracklets)}
        hard = {tuple(sorted((index[a], index[b]))) for a, b in active_cannot.values() if a in index and b in index}
        ok, _, _ = ComponentConflictValidator.validate_merge(list(index.values()), list(index.values()), hard)
        if not ok:
            for eid, (a, b) in sorted(active_cannot.items(), key=lambda item: order[item[0]]):
                if a in index and b in index:
                    conflicts.append({"type": "CANNOT_LINK_VIOLATION", "tracklets": [_ref_dict(a), _ref_dict(b)],
                                      "conflicting_event_ids": [eid],
                                      "supporting_event_ids": _path_events(adjacency, a, b)})
        if len(players) > 1:
            conflicts.append({"type": "ROSTER_BINDING_CONFLICT", "roster_player_ids": players,
                              "supporting_event_ids": sorted((e["event_id"] for e in comp_edges
                                                              if not _is_tracklet(e["b"])), key=order.get)})
        for node in tracklets:
            for pid, reject_id in sorted(replay.rejections.get(node, {}).items()):
                if pid in players:
                    conflicts.append({"type": "ROSTER_REJECTION_VIOLATION", "tracklets": [_ref_dict(node)],
                                      "roster_player_id": pid, "conflicting_event_ids": [reject_id],
                                      "supporting_event_ids": _path_events(adjacency, node, _pnode(pid))})
        temporal_conflicts, warnings, temporal_status = _temporal_checks(tracklets, observations, adjacency, edge_ack)
        conflicts.extend(temporal_conflicts)

        if conflicts:
            state = CanonicalIdentityState.AMBIGUOUS
        elif len(players) == 1:
            state = CanonicalIdentityState.VERIFIED
        else:
            state = CanonicalIdentityState.PROVISIONAL
        alloc = replay.ledger.get(cid)
        supporting = sorted({e["event_id"] for e in comp_edges}, key=order.get)
        refs = [TrackletRef(job_id=j, tracklet_id=t, source_track_id=universe[(j, t)])
                for j, t in (_split_tnode(n) for n in tracklets)]
        core = CanonicalIdentity(
            canonical_identity_id=cid, match_id=match_id, display_player_number=alloc.display_player_number,
            state=state, roster_player_id=players[0] if state == CanonicalIdentityState.VERIFIED else None,
            members=refs, allocated_by_event_id=alloc.allocated_by_event_id, supporting_event_ids=supporting,
            conflicts=conflicts, projection_revision=projection_revision,
        )
        details = [_member_detail(n, universe, observations, replay.join_event.get((cid, n)),
                                  sorted({eid for nxt, eid in adjacency.get(n, [])}, key=order.get))
                   for n in tracklets]
        record = {
            **core.model_dump(mode="json"),
            "allocating_event_id": replay.allocation_event.get(alloc.allocated_by_event_id,
                                                               alloc.allocated_by_event_id),
            "bound_roster_player_ids": players,
            "aliases": [{"canonical_identity_id": a, "display_player_number": replay.number(a),
                         "superseded_by_event_id": replay.ledger.get(a).superseded_by_event_id}
                        for a in sorted(replay.aliases.get(cid, []), key=replay.number)],
            "relationships": [{"kind": e["kind"], "event_id": e["event_id"], "a": _ref_dict(e["a"]),
                               **({"b": _ref_dict(e["b"])} if _is_tracklet(e["b"]) else
                                  {"roster_player_id": e["b"][2:]})}
                              for e in sorted(comp_edges, key=lambda e: order[e["event_id"]])],
            "member_details": details,
            "segment_gaps": _segment_gaps(details),
            "temporal_validation_status": temporal_status,
            "warnings": warnings,
            "trusted": state in (CanonicalIdentityState.PROVISIONAL, CanonicalIdentityState.VERIFIED),
            "history": list(alloc.history),
        }
        identities.append(record)
        for node in tracklets:
            member_of[node] = record

    tracklet_rows: Dict[str, List[Dict[str, Any]]] = {}
    for (job_id, tracklet_id), source_track_id in sorted(universe.items()):
        node = _tnode(job_id, tracklet_id)
        record = member_of.get(node)
        state = CanonicalIdentityState(record["state"]) if record else CanonicalIdentityState.UNKNOWN
        resolution = TrackletIdentityResolution(
            match_id=match_id,
            tracklet=TrackletRef(job_id=job_id, tracklet_id=tracklet_id, source_track_id=source_track_id),
            state=state,
            canonical_identity_id=record["canonical_identity_id"] if record else None,
            display_player_number=record["display_player_number"] if record else None,
            roster_player_id=record["roster_player_id"] if record else None,
            projection_revision=projection_revision,
        )
        review = replay.review_state.get(node) or {}
        tracklet_rows.setdefault(job_id, []).append({
            "tracklet_id": tracklet_id, "source_track_id": source_track_id, "state": resolution.state.value,
            "canonical_identity_id": resolution.canonical_identity_id,
            "display_player_number": resolution.display_player_number,
            "roster_player_id": resolution.roster_player_id,
            "review_lifecycle_state": review.get("lifecycle_state"), "review_event_id": review.get("event_id"),
        })

    allocations = [{"canonical_identity_id": a.canonical_identity_id, "display_player_number": a.display_player_number,
                    "allocated_by_event_id": a.allocated_by_event_id,
                    "allocating_event_id": replay.allocation_event.get(a.allocated_by_event_id, a.allocated_by_event_id),
                    "status": "ACTIVE" if a.active else ("SUPERSEDED" if a.superseded_by_canonical_identity_id
                                                         else "RETIRED"),
                    "superseded_by_canonical_identity_id": a.superseded_by_canonical_identity_id,
                    "superseded_by_event_id": a.superseded_by_event_id, "retired_by_event_id": a.retired_by_event_id,
                    "history": list(a.history)} for a in replay.ledger.allocations()]
    by_state = {s.value: 0 for s in CanonicalIdentityState if s != CanonicalIdentityState.UNKNOWN}
    for record in identities:
        by_state[record["state"]] += 1
    member_count = sum(len(r["members"]) for r in identities)
    return {
        "schema_version": CANONICAL_STORE_SCHEMA_VERSION,
        "algorithm_version": CANONICAL_PROJECTION_ALGORITHM_VERSION,
        "match_id": match_id,
        "projection_revision": projection_revision,
        "dependencies": dependencies,
        "history_status": "INCOMPLETE_UNREADABLE_EVENTS" if skipped else "COMPLETE",
        "event_count": len(events),
        "last_event_id": events[-1].event_id if events else None,
        "summary": {
            "source_tracklets": len(universe), "identities": len(identities),
            "identities_by_state": by_state, "identity_member_tracklets": member_count,
            "unresolved_tracklets": len(universe) - member_count,
            "conflicted_identities": by_state["AMBIGUOUS"],
            "conflicts": sum(len(r["conflicts"]) for r in identities),
            "retired_or_superseded_allocations": sum(1 for a in allocations if a["status"] != "ACTIVE"),
            "projection_issues": len(replay.issues), "unreadable_events": len(skipped),
        },
        "identities": identities,
        "allocations": allocations,
        "tracklets": tracklet_rows,
        "active_cannot_links": [{"event_id": eid, "tracklets": [_ref_dict(a), _ref_dict(b)]}
                                for eid, (a, b) in sorted(active_cannot.items(), key=lambda i: order[i[0]])],
        "revoked_event_ids": sorted(replay.revoked, key=order.get),
        "split_suppressed_edges": {sid: sorted(ids, key=order.get) for sid, ids in
                                   sorted(replay.suppressed.items(), key=lambda i: order[i[0]])},
        "issues": replay.issues,
        "unreadable_events": list(skipped),
    }


# ---------------------------------------------------------------------------------------------------------------
# Persistent store
# ---------------------------------------------------------------------------------------------------------------
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_revision(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


_EPHEMERAL: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()
_EPHEMERAL_LOCK = threading.Lock()


class CanonicalIdentityStore:
    """Persisted, checksummed, immutable revisions of the canonical projection plus an ``active.json`` pointer."""

    def __init__(self, match_id: str, *, store: Optional[LocalStorageService] = None):
        self.store = store or get_local_store()
        self.store.get_match(match_id)
        self.match_id = self.store.validate_identifier(match_id, "match_id")
        self.relative = Path("matches") / self.match_id / CANONICAL_DIR
        self.root = self.store.safe_resolve(self.relative)
        self.audit = self.store.safe_resolve(Path("matches") / self.match_id / "reviews" / "audit_history.jsonl")

    # -- inputs -------------------------------------------------------------------------------------------------
    def _active_players(self) -> Dict[str, Any]:
        return {p.player_id: p for p in RosterManager(self.store).read_active_players(self.match_id)}

    def dependencies(self) -> Dict[str, Any]:
        """Every authoritative input of the projection (cheap: checksums are cached by file stat)."""
        players = self._active_players()
        jobs = {}
        for job_id in canonical_jobs(self.store, self.match_id):
            out = self.store.get_job_output_dir(self.match_id, job_id)
            jobs[job_id] = {"stage_9_sha256": artifact_hash(out / STAGE9),
                            "media_timestamps_sha256": artifact_hash(out / MEDIA_TIMESTAMPS),
                            "source_video_sha256": _job_source_video(self.store, self.match_id, job_id)}
        return {
            "schema_version": CANONICAL_STORE_SCHEMA_VERSION,
            "algorithm_version": CANONICAL_PROJECTION_ALGORITHM_VERSION,
            "match_id": self.match_id,
            "event_log_sha256": artifact_hash(self.audit) or _sha(b""),
            "roster_sha256": _sha(json_bytes({pid: p.model_dump(mode="json") for pid, p in sorted(players.items())})),
            "jobs": jobs,
        }

    @staticmethod
    def revision_of(dependencies: Dict[str, Any]) -> str:
        return _sha(json_bytes(dependencies))

    def compute(self, dependencies: Optional[Dict[str, Any]] = None, *, raw: Optional[bytes] = None,
                extra_events: Sequence[IdentityEvent] = ()) -> Dict[str, Any]:
        """Compute the projection for the current inputs in memory. Raises if the event log changes meanwhile.

        Phase 6: ``raw`` pins the exact log bytes a writer validated, and ``extra_events`` appends not-yet-committed
        candidate events to simulate their effect (the result is never published; its revision is ``SIMULATED``)."""
        deps = dependencies or self.dependencies()
        revision = self.revision_of(deps) if not extra_events else "SIMULATED"
        if raw is None:
            raw = self.audit.read_bytes() if self.audit.is_file() else b""
        if _sha(raw) != deps["event_log_sha256"]:
            raise StorageConflictError("Identity event log changed while the canonical projection was computed.")
        log = parse_identity_event_log(raw)
        if extra_events:
            log.events = [*log.events, *extra_events]
        observations = {jid: load_job_observations(self.store, self.match_id, jid) for jid in deps["jobs"]}
        for jid, obs in observations.items():
            if obs.stage_9_sha256 != deps["jobs"][jid]["stage_9_sha256"]:
                raise StorageConflictError(f"Stage 9 of job '{jid}' changed while the canonical projection was computed.")
        universe = {(jid, tid): obs.source_track_id for jid, index in observations.items()
                    for tid, obs in index.tracklets.items()}
        content = project_canonical_identities(
            self.match_id, log.events, universe=universe, active_players=self._active_players(),
            observations=observations, skipped=log.skipped, projection_revision=revision,
            dependencies=deps if not extra_events else None,
        )
        content["observation_sources"] = {
            jid: {"status": obs.status, "stage_9_sha256": obs.stage_9_sha256, "has_synthetic_flag": obs.has_synthetic_flag,
                  "source_video_sha256": obs.source_video_sha256, "tracklets": len(obs.tracklets),
                  "media_clock": obs.clock_provenance}
            for jid, obs in sorted(observations.items())
        }
        return content

    # -- read path (side-effect free) ---------------------------------------------------------------------------
    def load(self, *, check_current: bool = True) -> Dict[str, Any]:
        """Verified read of the published projection: NOT_BUILT, CORRUPT, STALE or READY. Never writes."""
        pointer_path = self.root / ACTIVE_FILE
        if not pointer_path.is_file():
            return {"status": "NOT_BUILT", "revision": None, "content": None, "error": None}
        try:
            pointer = json.loads(pointer_path.read_bytes())
            revision = pointer["revision"]
            if not _is_revision(revision):
                raise ValueError("Active pointer names an invalid revision.")
            directory = self.root / revision
            manifest_bytes = (directory / MANIFEST_FILE).read_bytes()
            if _sha(manifest_bytes) != pointer["manifest_sha256"]:
                raise ValueError("Canonical manifest checksum mismatch.")
            manifest = json.loads(manifest_bytes)
            content_bytes = (directory / IDENTITIES_FILE).read_bytes()
            if _sha(content_bytes) != manifest["content_sha256"] or manifest["content_sha256"] != pointer["content_sha256"]:
                raise ValueError("Canonical identities checksum mismatch.")
            content = json.loads(content_bytes)
            if content.get("projection_revision") != revision or manifest.get("revision") != revision \
                    or content.get("match_id") != self.match_id:
                raise ValueError("Canonical projection scope or revision mismatch.")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return {"status": "CORRUPT", "revision": None, "content": None, "error": f"{type(exc).__name__}: {exc}"}
        status = "READY"
        if check_current and self.revision_of(self.dependencies()) != revision:
            status = "STALE"
        return {"status": status, "revision": revision, "content": content, "manifest": manifest, "error": None}

    def current(self) -> Dict[str, Any]:
        """Projection for the current inputs without writing: the published one when READY, otherwise an in-memory
        (EPHEMERAL) computation. ``persisted_status`` tells callers whether a rebuild is pending."""
        loaded = self.load()
        if loaded["status"] == "READY":
            return {**loaded, "source": "PERSISTED", "persisted_status": "READY"}
        deps = self.dependencies()
        revision = self.revision_of(deps)
        key = (str(self.store.root), self.match_id, revision)
        with _EPHEMERAL_LOCK:
            cached = _EPHEMERAL.get(key)
        if cached is None:
            cached = self.compute(deps)
            with _EPHEMERAL_LOCK:
                _EPHEMERAL[key] = cached
                while len(_EPHEMERAL) > 16:
                    _EPHEMERAL.popitem(last=False)
        return {"status": "READY", "source": "EPHEMERAL", "persisted_status": loaded["status"],
                "persisted_error": loaded.get("error"), "revision": revision, "content": cached, "error": None}

    def list_revisions(self) -> List[str]:
        if not self.root.is_dir():
            return []
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and _is_revision(p.name))

    # -- write path ----------------------------------------------------------------------------------------------
    def rebuild(self, *, max_attempts: int = 3) -> Dict[str, Any]:
        """Compute outside the lock, revalidate every dependency under ``identity_write_section``, then publish
        identities -> manifest -> active pointer. Identical inputs reuse the published revision without writing."""
        start = perf_counter()
        for attempt in range(1, max_attempts + 1):
            deps = self.dependencies()
            revision = self.revision_of(deps)
            loaded = self.load(check_current=False)
            if loaded["status"] == "READY" and loaded["revision"] == revision:
                return {"outcome": "UNCHANGED", "revision": revision, "attempts": attempt,
                        "seconds": perf_counter() - start, "summary": loaded["content"]["summary"]}
            build_start = perf_counter()
            try:
                content = self.compute(deps)
            except StorageConflictError:
                continue
            build_seconds = perf_counter() - build_start
            with identity_write_section(self.store, self.match_id):
                if self.dependencies() != deps:
                    continue
                written = self._publish(revision, deps, content, build_seconds)
            return {"outcome": "PUBLISHED", "revision": revision, "attempts": attempt,
                    "seconds": perf_counter() - start, "build_seconds": build_seconds, **written,
                    "summary": content["summary"]}
        raise StorageConflictError("Canonical identity inputs kept changing; projection not published.")

    def _publish(self, revision: str, deps: Dict[str, Any], content: Dict[str, Any], build_seconds: float):
        directory = self.root / revision
        directory.mkdir(parents=True, exist_ok=True)
        content_bytes = json_bytes(content)
        content_sha = _sha(content_bytes)
        identities_path, manifest_path = directory / IDENTITIES_FILE, directory / MANIFEST_FILE
        reused = identities_path.is_file() and _sha(identities_path.read_bytes()) == content_sha
        if not reused:
            atomic_write(identities_path, content_bytes)
        manifest_bytes = None
        if manifest_path.is_file():
            try:
                existing = manifest_path.read_bytes()
                parsed = json.loads(existing)
                if parsed.get("revision") == revision and parsed.get("content_sha256") == content_sha:
                    manifest_bytes = existing
            except (OSError, ValueError):
                manifest_bytes = None
        if manifest_bytes is None:
            manifest_bytes = json_bytes({
                "schema_version": CANONICAL_STORE_SCHEMA_VERSION, "match_id": self.match_id, "revision": revision,
                "dependencies": deps, "content_sha256": content_sha, "content_bytes": len(content_bytes),
                # Operational metadata; not part of the semantic content hash.
                "created_at": _utc_now(), "build_seconds": round(build_seconds, 6), "summary": content["summary"],
            })
            atomic_write(manifest_path, manifest_bytes)
        atomic_write(self.root / ACTIVE_FILE, json_bytes({
            "schema_version": CANONICAL_STORE_SCHEMA_VERSION, "match_id": self.match_id, "revision": revision,
            "content_sha256": content_sha, "manifest_sha256": _sha(manifest_bytes), "published_at": _utc_now(),
        }))
        return {"content_sha256": content_sha, "content_bytes": len(content_bytes), "revision_reused": reused}


# ---------------------------------------------------------------------------------------------------------------
# Read-side lookup helpers and labels
# ---------------------------------------------------------------------------------------------------------------
class CanonicalLookup:
    """Tracklet -> identity lookups over one projection content."""

    def __init__(self, projection: Optional[Dict[str, Any]]):
        self.projection = projection or {}
        content = self.projection.get("content") or {}
        self.content = content
        self.revision = self.projection.get("revision")
        self.status = self.projection.get("status", "UNAVAILABLE")
        self.source = self.projection.get("source")
        self.by_cid = {r["canonical_identity_id"]: r for r in content.get("identities", [])}
        self.by_tracklet = {(job_id, row["tracklet_id"]): row
                            for job_id, rows in (content.get("tracklets") or {}).items() for row in rows}
        self.verified_by_player: Dict[str, List[Dict[str, Any]]] = {}
        for record in content.get("identities", []):
            for pid in record.get("bound_roster_player_ids") or []:
                self.verified_by_player.setdefault(pid, []).append(record)

    @property
    def available(self) -> bool:
        return bool(self.content)

    def resolution(self, job_id: str, tracklet_id: str) -> Optional[Dict[str, Any]]:
        return self.by_tracklet.get((job_id, tracklet_id))

    def identity_of(self, job_id: str, tracklet_id: str) -> Optional[Dict[str, Any]]:
        row = self.resolution(job_id, tracklet_id)
        return self.by_cid.get(row["canonical_identity_id"]) if row and row.get("canonical_identity_id") else None

    def provenance(self) -> Dict[str, Any]:
        return {"projection_status": self.status, "projection_source": self.source,
                "projection_revision": self.revision,
                "persisted_status": self.projection.get("persisted_status")}


def display_label(state: str, number: Optional[int], *, player_name: Optional[str] = None,
                  jersey_number: Optional[str] = None, track_id: Optional[int] = None) -> str:
    """Stable human-readable label. PROVISIONAL never shows a roster name; AMBIGUOUS never looks like one player."""
    if state == "VERIFIED" and number is not None:
        jersey = f" #{jersey_number}" if jersey_number else ""
        return f"{player_name or 'Player'}{jersey} | P{number}"
    if state == "PROVISIONAL" and number is not None:
        return f"P{number} (unverified)"
    if state == "AMBIGUOUS" and number is not None:
        return f"P{number}? CONFLICT (unresolved)"
    return f"#{track_id} unresolved" if track_id is not None else "unresolved"


def canonical_lookup(store: LocalStorageService, match_id: str) -> CanonicalLookup:
    """Side-effect-free lookup for read paths; failures are reported, never raised into public responses."""
    try:
        return CanonicalLookup(CanonicalIdentityStore(match_id, store=store).current())
    except (StorageError, OSError, ValueError, KeyError) as exc:
        return CanonicalLookup({"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"})


# ---------------------------------------------------------------------------------------------------------------
# Startup / explicit recovery
# ---------------------------------------------------------------------------------------------------------------
def recover_identity_projections(store: Optional[LocalStorageService] = None, *, repair: bool = True,
                                 match_ids: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Detect (and with ``repair``) fix derived identity projections after a crash.

    * ``decisions.json`` of every job is compared with the authoritative audit (``rebuild_decisions_from_audit``)
      and rewritten only when missing or divergent and the audit supports it.
    * A canonical projection is rebuilt only where one was already published (``active.json`` or a revision
      directory exists) and it is now STALE, CORRUPT or missing its pointer. Matches that never had a canonical
      projection are not migrated.
    * Phase 6: the authoritative log integrity is reported (a torn or corrupt log is never repaired here; mutations stay
      blocked until the explicit recovery), and a published identity memory built from an older log is refreshed.
    """
    from .human_review import rebuild_decisions_from_audit

    st = store or get_local_store()
    outcomes = []
    ids = list(match_ids) if match_ids is not None else [m["match_id"] for m in st.list_matches()]
    for match_id in ids:
        entry: Dict[str, Any] = {"match_id": match_id}
        try:
            from .identity_transactions import public_log_state, read_audit_log

            entry["audit_log"] = public_log_state(read_audit_log(st, match_id))
        except (StorageError, OSError, ValueError) as exc:
            entry["audit_log"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        try:
            entry["decisions"] = rebuild_decisions_from_audit(match_id, repair=repair, store=st)
        except (StorageError, OSError, ValueError) as exc:
            entry["decisions"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        try:
            cstore = CanonicalIdentityStore(match_id, store=st)
            if (cstore.root / ACTIVE_FILE).is_file() or cstore.list_revisions():
                state = cstore.load()
                entry["canonical_before"] = state["status"]
                if repair and state["status"] != "READY":
                    result = cstore.rebuild()
                    entry["canonical"] = {k: result[k] for k in ("outcome", "revision", "seconds")}
            else:
                entry["canonical_before"] = "NOT_BUILT"
        except (StorageError, OSError, ValueError) as exc:
            entry["canonical"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        try:
            entry["memory"] = _recover_memory(st, match_id, repair)
        except (StorageError, OSError, ValueError, KeyError) as exc:
            entry["memory"] = {"status": "ERROR", "error": f"{type(exc).__name__}: {exc}"}
        outcomes.append(entry)
    return outcomes


def _recover_memory(store: LocalStorageService, match_id: str, repair: bool) -> Dict[str, Any]:
    """Phase 6: refresh identity memory only when a published memory projection exists and was built from an older
    authoritative log (its recorded audit checksum differs). Cheap provenance check: never verifies the gallery
    dependencies at startup and never initialises memory for a match that has none."""
    from .player_memory import PlayerIdentityMemory, refresh_player_memory

    memory = PlayerIdentityMemory(match_id, store=store)
    if not memory.active.is_file():
        return {"status": "NOT_BUILT"}
    pointer = json.loads(memory.active.read_bytes())
    manifest = json.loads((memory._directory(pointer["memory_scope_id"]) / "manifest.json").read_bytes())
    recorded = (manifest.get("inputs") or {}).get("review")
    current = artifact_hash(store.safe_resolve(Path("matches") / match_id / "reviews" / "audit_history.jsonl"))
    if recorded == current:
        return {"status": "CURRENT_WITH_AUDIT"}
    if not repair:
        return {"status": "LAGS_AUDIT"}
    summary = refresh_player_memory(store, match_id, manifest.get("active_job_id"))
    return {"status": "REFRESHED", "memory_health": summary.get("memory_health"),
            "refresh_path": (summary.get("refresh") or {}).get("refresh_path")}

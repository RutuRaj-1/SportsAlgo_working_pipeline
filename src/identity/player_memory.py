"""Rebuildable, human-reviewed player memory for a match and verified feature space."""

import hashlib
import io
import json
import logging
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from src.exp_det_track.contracts.config_schema import IdentityMemoryConfig
from src.exp_det_track.postprocess.identity_memory import exemplar_peer_scores
from src.exp_det_track.postprocess.reid_appearance import part_cosines
from src.pipeline.image_artifacts import atomic_write
from src.storage import StorageConflictError, StorageError, StorageNotFoundError, get_local_store
from src.storage.local_store import _utc_now

from .evidence_access import output_directory
from .evidence_contracts import EVIDENCE_MANIFEST
from .evidence_provenance import artifact_hash
from .human_review import PLAYER_ASSIGNING_ACTIONS, REVIEW_MEMORY_LOCK, list_review_audit_history
from .identity_events import TRACKLET_PAIR_CONSTRAINT, project_tracklet_relations, read_identity_events
from .memory_sources import (
    REFERENCE_INDEX, confined_artifact, evidence_jobs, feature_space, load_static_references, load_tracklet_evidence,
)
from .rolling_memory import MemoryPolicy, json_bytes, replay_evidence
from .roster_manager import RosterManager

LOGGER = logging.getLogger(__name__)
RESEARCH_POLICY = IdentityMemoryConfig()
COLLECTIONS = ("static_references", "confirmed_prototypes", "quarantine", "cannot_link", "replay_samples")
# Task 2.3 pairwise decision collections. Always written by new rebuilds; included in the revision digest only
# when present, so manifests written before Task 2.3 still verify (they hold no such decisions).
RELATION_COLLECTIONS = ("tracklet_links", "decision_conflicts", "decision_projection_issues")


def _collections_for_digest(manifest):
    return {**{key: manifest[key] for key in COLLECTIONS},
            **{key: manifest[key] for key in RELATION_COLLECTIONS if key in manifest}}


def decision_state_revision(manifest):
    """Digest of the effective identity decision state (all cannot-links, accepted links, conflicts).

    Independent of appearance-gallery content, so a changed constraint is visible even when no prototype moves.
    """
    return _digest({"cannot_link": manifest.get("cannot_link", []),
                    "tracklet_links": manifest.get("tracklet_links", []),
                    "decision_conflicts": manifest.get("decision_conflicts", [])})


def _digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def _read(path):
    return json.loads(path.read_bytes())


def _decision_projection(events):
    latest, cannot_link, transitions = {}, [], []
    seen = set()
    for position, event in enumerate(events):
        event_id = event["review_id"]
        if event_id in seen:
            continue
        seen.add(event_id)
        key = (event["job_id"], event["tracklet_id"])
        previous = latest.get(key)
        if previous and previous.get("assigned_player_id") and (
            event.get("assigned_player_id") != previous["assigned_player_id"]
            or event["action"] not in PLAYER_ASSIGNING_ACTIONS
        ):
            transitions.append({"type": "REVOKED", "job_id": key[0], "tracklet_id": key[1],
                                "review_id": event_id, "player_id": previous["assigned_player_id"]})
        if event["action"] == "reassign":
            transitions.append({"type": "REASSIGNED", "job_id": key[0], "tracklet_id": key[1],
                                "review_id": event_id, "player_id": event.get("assigned_player_id")})
        same_player = previous and previous.get("assigned_player_id") == event.get("assigned_player_id")
        event = {**event, "admission_order": previous["admission_order"] if same_player else position}
        latest[key] = event
        rejected = (event.get("rejected_player_id")
                    or ((event.get("evidence_snapshot") or {}).get("candidate_snapshot") or {}).get("candidate_player_id"))
        if event["action"] == "reject" and rejected:
            cannot_link.append({"job_id": key[0], "tracklet_id": key[1], "player_id": rejected,
                                "review_id": event_id, "timestamp": event["timestamp"], "reason": event.get("notes"),
                                "evidence": (event.get("evidence_snapshot") or {}).get("crop_ids", [])})
    confirmed = {key: value for key, value in latest.items() if value["action"] in PLAYER_ASSIGNING_ACTIONS
                 and value["lifecycle_state"] in {"CONFIRMED", "MANUALLY_ASSIGNED"}
                 and value.get("assigned_player_id")}
    return confirmed, cannot_link, transitions


def _quality(item):
    return (-item["sharpness_measure"], -item["detector_confidence"], -item["bbox_height"],
            item["frame_id"], item["sample_id"])


def _select_prototypes(groups, policy):
    prototypes, quarantine = [], []
    for player_id in sorted(groups):
        accepted = []
        seen_crops = set()
        for group in groups[player_id]:
            ordered = sorted(group, key=lambda pair: _quality(pair[0]))
            scores = exemplar_peer_scores([feature[0] for _, feature in ordered], [1] * len(ordered))
            medoid = int(np.argmax(scores))
            anchor_first = [ordered[medoid], *ordered[:medoid], *ordered[medoid + 1:]]
            for item, feature in anchor_first:
                vector = feature[0]
                similarities = [float(part_cosines(vector, existing[1][0]).mean()) for existing in accepted]
                crop = item["crop_sha256"]
                if crop in seen_crops:
                    reason = "DUPLICATE_CROP"
                elif similarities and similarities[0] < RESEARCH_POLICY.outlier_anchor_cosine_floor:
                    reason = "PROTECTED_ANCHOR_OUTLIER"
                elif similarities and max(similarities) > RESEARCH_POLICY.redundancy_cosine_threshold:
                    reason = "REDUNDANT_EXEMPLAR"
                elif len(accepted) >= policy.max_confirmed_prototypes:
                    reason = "PROTOTYPE_CAPACITY"
                else:
                    selection = "PROTECTED_MEDOID" if not accepted else "DIVERSE_CONFIRMED_EXEMPLAR"
                    accepted.append(({**item, "admission_decision": "ADMITTED", "prototype_selection": selection}, feature))
                    seen_crops.add(crop)
                    continue
                quarantine.append({**item, "reason": reason})
        prototypes.extend(accepted)
    return prototypes, quarantine


class PlayerIdentityMemory:
    """Production interface for review projection, media replay and verified prototypes."""

    def __init__(self, match_id, *, store=None):
        self.store = store or get_local_store()
        self.store.get_match(match_id)
        self.match_id = match_id
        self.relative = Path("matches") / match_id / "identity_memory"
        self.root = self.store.safe_resolve(self.relative)
        self.active = self.root / "active.json"

    def _roster(self):
        return {player.player_id: player for player in RosterManager(self.store).read_active_players(self.match_id)}

    def _state(self):
        """Inputs to the projection. Files are read only and never treated as identity decisions."""
        roster = self._roster()
        assets = {item["image_id"]: item for item in self.store.list_reference_images(self.match_id)}
        jobs = {}
        for job in self.store.list_match_jobs(self.match_id):
            if job["status"] == "completed" and job["pipeline_id"] != "input_analysis":
                output = output_directory(self.store, self.match_id, job["job_id"])
                jobs[job["job_id"]] = {
                    name: artifact_hash(confined_artifact(output, name))
                    for name in (EVIDENCE_MANIFEST, REFERENCE_INDEX, "pipeline_manifest.json", "effective_config.json")
                }
        video = self.store.get_match_video_abs_path(self.match_id)
        audit = self.store.safe_resolve(self.relative.parent / "reviews" / "audit_history.jsonl")
        revision = {
            "video": artifact_hash(video) if video else None, "review": artifact_hash(audit),
            "roster": _digest({pid: player.model_dump(mode="json") for pid, player in roster.items()}),
            "references": _digest({aid: {key: asset.get(key) for key in ("category", "sha256", "file_path")}
                                   for aid, asset in assets.items()}),
            "jobs": jobs,
        }
        return roster, assets, revision

    def _directory(self, scope):
        if not isinstance(scope, str) or len(scope) != 64 or any(char not in "0123456789abcdef" for char in scope):
            raise StorageConflictError("Invalid memory scope")
        return confined_artifact(self.root, scope)

    def _append_events(self, rows, revision):
        path = confined_artifact(self.root, "memory_events.jsonl")
        known = set()
        if path.is_file():
            with path.open("rb") as stream:
                for line in stream:
                    try:
                        known.add(json.loads(line)["event_id"])
                    except (ValueError, KeyError):
                        LOGGER.warning("Ignoring an incomplete memory event. Human reviews remain authoritative.")
                size = stream.tell()
                if size:
                    stream.seek(-1, os.SEEK_END)
                    incomplete_line = stream.read(1) != b"\n"
                else:
                    incomplete_line = False
        else:
            incomplete_line = False
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as stream:
            if incomplete_line:
                stream.write(b"\n")
            for row in rows:
                event_id = _digest({"match_id": self.match_id, **row})
                if event_id in known:
                    continue
                known.add(event_id)
                stream.write(json_bytes({**row, "match_id": self.match_id, "event_id": event_id,
                                         "revision": revision, "timestamp": _utc_now()}) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())

    def rebuild_from_review_history(self, job_id=None, *, policy=None):
        with REVIEW_MEMORY_LOCK:
            return self._rebuild(job_id, policy)

    def _rebuild(self, job_id, policy):
        start = perf_counter()
        players, assets, inputs = self._state()
        jobs = evidence_jobs(self.store, self.match_id)
        if job_id is not None:
            self.store.get_job(job_id, match_id=self.match_id)
        candidates = [(jid, output, evidence, feature_space(output, evidence) if not error else None)
                      for jid, output, evidence, error in jobs]
        target = next((candidate for candidate in reversed(candidates)
                       if candidate[0] == job_id or (job_id is None and candidate[3])), None)
        if target is None or target[3] is None or inputs["video"] != target[2].sources.source_video_sha256:
            if target is not None:
                self._append_events([{"type": "INCOMPATIBLE_OR_STALE_SOURCE", "job_id": target[0]}], None)
            return {"initialized": False, "memory_health": "UNVERIFIED_FEATURE_SPACE" if target else "UNINITIALIZED"}
        jid, _, _, space = target
        scope = _digest({"match_id": self.match_id, "video": inputs["video"], "feature_space": space})
        directory = self._directory(scope)
        try:
            previous = self._load_manifest(directory)
        except (OSError, ValueError, KeyError, StorageConflictError):
            previous = None
        if policy is None:
            settings = dict(previous["policy"]) if previous else {}
            configured = self.store.get_job(jid, match_id=self.match_id)["configuration_snapshot"] or {}
            window = configured.get("identity_memory_short_window_seconds")
            if window is not None:
                settings["identity_memory_short_window_seconds"] = window
            policy = MemoryPolicy.model_validate(settings)
        compatible = [candidate for candidate in candidates if candidate[3] == space
                      and candidate[2].sources.source_video_sha256 == inputs["video"]]
        active_jobs = {job[0] for job in compatible}
        history = list_review_audit_history(self.match_id, store=self.store, append_order=True)
        # Schema-1 review rows keep the original projection unchanged; schema-2 identity events are projected
        # separately (Task 2.3) and can never enter the roster-backed gallery path.
        legacy_history = [row for row in history if str(row.get("schema_version", "1.0.0")).split(".")[0] == "1"]
        confirmed, cannot_link, events = _decision_projection(legacy_history)
        known_tracklets = {(job, track.tracklet_id): track.source_track_id
                           for job, _, evidence, _ in candidates for track in evidence.tracklets}
        event_log = read_identity_events(self.store, self.match_id)
        relations = project_tracklet_relations(
            event_log.events, self.match_id,
            resolve=lambda ref: known_tracklets.get((ref.job_id, ref.tracklet_id)) == ref.source_track_id,
        )
        cannot_link = cannot_link + relations.cannot_links
        relation_issues = relations.issues + [dict(item) for item in event_log.skipped]
        if previous and (
            any(previous["inputs"].get(key) != inputs[key] for key in ("roster", "references", "jobs"))
            or not self._dependencies_current(previous["dependencies"])
        ):
            events.append({"type": "PROJECTION_STALE", "job_id": jid,
                           "previous_revision": previous["memory_revision"]})
        samples = []
        quarantine = []
        groups = {}
        references = {}
        dependencies = {}
        for other, output, evidence, _ in compatible:
            verified = {tracklet for (job, tracklet), review in confirmed.items()
                        if job == other and review["assigned_player_id"] in players}
            loaded, rejected = load_tracklet_evidence(output, evidence, verified, dependencies)
            quarantine.extend(rejected)
            tracks_with_samples = set()
            for item, feature in loaded:
                key = (other, item["tracklet_id"])
                review = confirmed.get(key)
                player = players.get(review["assigned_player_id"]) if review else None
                if player and feature is not None:
                    item.update(canonical_player_id=player.player_id, player_id=player.player_id,
                                team_id=player.team_id, review_id=review["review_id"])
                    if (review.get("evidence_snapshot") or {}).get("temporal_overlap_conflicts"):
                        quarantine.append({**item, "reason": "CONFIRMED_TEMPORAL_CONFLICT"})
                    else:
                        group_key = (review["admission_order"], player.player_id)
                        groups.setdefault(group_key, []).append((item, feature))
                else:
                    quarantine.append({**item, "reason": "INACTIVE_PLAYER" if review else "UNVERIFIED_ASSOCIATION"})
                tracks_with_samples.add(item["tracklet_id"])
                if item["timestamp_seconds"] is not None:
                    samples.append(item)
            for track in evidence.tracklets:
                if track.tracklet_id not in tracks_with_samples:
                    review = confirmed.get((other, track.tracklet_id)) or {}
                    quarantine.append({"job_id": other, "tracklet_id": track.tracklet_id,
                                       "review_id": review.get("review_id"), "player_id": review.get("assigned_player_id"),
                                       "reason": track.evidence_status if not track.samples else "NO_VALID_SOURCE_SAMPLE",
                                       "evidence_rejections": track.rejected_observation_counts})
            for record, feature in load_static_references(
                self.store, output, self.match_id, other, players, assets, space, dependencies,
            ):
                references[record["asset_id"]] = (record, feature)
        for other, _, evidence, _ in candidates:
            if other not in active_jobs:
                events.append({"type": "INCOMPATIBLE_OR_STALE_SOURCE", "job_id": other})
                quarantine.extend({"job_id": other, "tracklet_id": track.tracklet_id,
                                   "reason": "INCOMPATIBLE_OR_STALE_SOURCE"} for track in evidence.tracklets)

        by_player = {}
        for (_, player_id), group in sorted(groups.items()):
            by_player.setdefault(player_id, []).append(group)
        confirmed_gallery, withheld = _select_prototypes(by_player, policy)
        quarantine.extend(withheld)
        collections = {
            "static_references": [pair[0] for pair in references.values()],
            "confirmed_prototypes": [pair[0] for pair in confirmed_gallery],
            "quarantine": quarantine, "cannot_link": cannot_link,
            "replay_samples": samples,
            "tracklet_links": relations.links, "decision_conflicts": relations.conflicts,
            "decision_projection_issues": relation_issues,
        }
        for key, kind in (("static_references", "REFERENCE_IMPORTED"), ("confirmed_prototypes", "PROTOTYPE_ADMITTED"),
                          ("quarantine", "QUARANTINED"), ("cannot_link", "CANNOT_LINK"),
                          ("tracklet_links", "TRACKLET_LINK"), ("decision_conflicts", "DECISION_CONFLICT")):
            events.extend(self._event(kind, item) for item in collections[key])
        cache = replay_evidence(samples, self.match_id, jid, policy, None, "RETROSPECTIVE")
        arrays = [pair[1] for pair in (*references.values(), *confirmed_gallery)]
        npz = io.BytesIO()
        np.savez_compressed(npz, embedding=np.asarray([pair[0] for pair in arrays], np.float32).reshape(-1, 6, 512),
                            part_visibility=np.asarray([pair[1] for pair in arrays], np.float32).reshape(-1, 6))
        blob = npz.getvalue()
        blob_hash = hashlib.sha256(blob).hexdigest()
        dependencies = {path.relative_to(self.store.root).as_posix(): digest for path, digest in dependencies.items()}
        revision = _digest([scope, jid, inputs, dependencies, policy.model_dump(), blob_hash, collections])
        if self._state()[2] != inputs or not self._dependencies_current(dependencies):
            raise StorageConflictError("Identity memory sources changed during rebuild.")
        blob_path = directory / f"{blob_hash}.npz"
        if artifact_hash(blob_path) != blob_hash:
            atomic_write(blob_path, blob)
        events.append({"type": "REBUILT", "job_id": jid, "memory_revision": revision})
        self._append_events(events, revision)
        statistics = {
            **cache.get_memory_statistics(), "stored_feature_count": len(arrays),
            "short_term_feature_reference_count": cache.get_memory_statistics()["stored_feature_count"],
            "distinct_tracklets": len({(item["job_id"], item["tracklet_id"]) for item in samples}),
            "persistent_gallery_bytes": len(blob), "quarantine_bytes": len(json_bytes(quarantine)),
            "rebuild_seconds": perf_counter() - start,
        }
        manifest = {
            "schema_version": "1.0.0", "match_id": self.match_id, "source_video_sha256": inputs["video"],
            "memory_scope_id": scope, "memory_revision": revision, "feature_space": space, "policy": policy.model_dump(),
            "last_review_id": (history[-1].get("review_id") or history[-1].get("event_id")) if history else None,
            "active_job_id": jid,
            "compatible_job_ids": sorted(active_jobs),
            "created_at": previous["created_at"] if previous else _utc_now(), "last_updated": _utc_now(),
            "inputs": inputs, "dependencies": dependencies, "gallery_sha256": blob_hash,
            "statistics": statistics, "short_term": cache.snapshot_state(), **collections,
        }
        manifest["decision_state_revision"] = decision_state_revision(manifest)
        atomic_write(directory / "manifest.json", json_bytes(manifest))
        atomic_write(self.active, json_bytes({"memory_scope_id": scope, "memory_revision": revision}))
        atomic_write(self.root / "rebuild_needed.json", json_bytes({"revision": revision}))
        return self._summary(manifest, "READY")

    @staticmethod
    def _event(kind, item):
        return {"type": kind, **{key: item[key] for key in (
            "job_id", "tracklet_id", "player_id", "review_id", "sample_id", "asset_id", "reason",
            "source_sha256", "feature_sha256", "crop_sha256",
        ) if key in item}}

    def _dependencies_current(self, dependencies):
        return all(artifact_hash(self.store.safe_resolve(path)) == digest for path, digest in dependencies.items())

    def _load_manifest(self, directory):
        path = confined_artifact(directory, "manifest.json")
        if not path.is_file():
            return None
        manifest = _read(path)
        if (manifest["schema_version"] != "1.0.0" or manifest["match_id"] != self.match_id
                or manifest["memory_scope_id"] != directory.name):
            raise StorageConflictError("Identity memory manifest scope or version is invalid.")
        revision = _digest([directory.name, manifest["active_job_id"], manifest["inputs"], manifest["dependencies"],
                            manifest["policy"], manifest["gallery_sha256"],
                            _collections_for_digest(manifest)])
        if revision != manifest["memory_revision"]:
            raise StorageConflictError("Identity memory projection checksum failed.")
        return manifest

    def _load(self):
        if not self.active.is_file():
            return None, "NEEDS_REBUILD" if (self.root / "rebuild_needed.json").exists() else "UNINITIALIZED"
        try:
            pointer = _read(confined_artifact(self.root, "active.json"))
            directory = self._directory(pointer["memory_scope_id"])
            manifest = self._load_manifest(directory)
            if not manifest or pointer["memory_revision"] != manifest["memory_revision"]:
                return None, "NEEDS_REBUILD"
            blob = confined_artifact(directory, manifest["gallery_sha256"] + ".npz")
            if artifact_hash(blob) != manifest["gallery_sha256"]:
                return manifest, "CORRUPT"
            marker = self.root / "rebuild_needed.json"
            current = self._state()[2]
            if marker.is_file() and _read(marker).get("revision") != manifest["memory_revision"]:
                return manifest, "NEEDS_REBUILD"
            if current != manifest["inputs"] or not self._dependencies_current(manifest["dependencies"]):
                return manifest, "STALE"
            return manifest, "READY"
        except (OSError, KeyError, ValueError, StorageConflictError):
            return None, "CORRUPT"

    def _summary(self, manifest, health):
        if not manifest:
            return {"initialized": False, "memory_health": health, "staleness_status": health,
                    "memory_warnings": [health] if health != "UNINITIALIZED" else []}
        gallery = manifest["confirmed_prototypes"]
        return {
            "initialized": True, "memory_scope_id": manifest["memory_scope_id"], "memory_health": health,
            "staleness_status": "CURRENT" if health == "READY" else health,
            "memory_warnings": [] if health == "READY" else [health],
            "memory_revision": manifest["memory_revision"], "last_updated": manifest["last_updated"],
            "short_term_window_seconds": manifest["policy"]["identity_memory_short_window_seconds"],
            "short_term_entry_count": manifest["statistics"]["entry_count"],
            "short_term_bytes": manifest["statistics"]["short_term_bytes"],
            "confirmed_player_count": len({item["player_id"] for item in gallery}),
            "confirmed_prototype_count": len(gallery), "static_reference_count": len(manifest["static_references"]),
            "quarantined_count": len(manifest["quarantine"]), "cannot_link_count": len(manifest["cannot_link"]),
            "tracklet_cannot_link_count": sum(item.get("constraint_type") == TRACKLET_PAIR_CONSTRAINT
                                              for item in manifest["cannot_link"]),
            "tracklet_link_count": len(manifest.get("tracklet_links", [])),
            "decision_conflict_count": len(manifest.get("decision_conflicts", [])),
            "decision_projection_issue_count": len(manifest.get("decision_projection_issues", [])),
            "decision_state_revision": decision_state_revision(manifest),
            "visibility_mask_status": sorted({item["visibility_mask_status"]
                                              for item in gallery + manifest["static_references"]}),
            "statistics": manifest["statistics"],
        }

    def get_memory_summary(self, player_id=None):
        manifest, health = self._load()
        summary = self._summary(manifest, health)
        if player_id is None:
            return summary
        self.store.validate_identifier(player_id, "player_id")
        player = self._roster().get(player_id)
        if not player:
            raise StorageNotFoundError("Active roster player not found.")
        manifest = manifest or {}
        return {"initialized": summary["initialized"], "memory_health": health, "player_id": player_id,
                "team_id": player.team_id, "last_updated": summary.get("last_updated"),
                "reference_prototype_count": sum(item["player_id"] == player_id for item in manifest.get("static_references", [])),
                "confirmed_prototype_count": sum(item["player_id"] == player_id for item in manifest.get("confirmed_prototypes", [])),
                "eligible_evidence_count": sum(item.get("canonical_player_id") == player_id for item in manifest.get("replay_samples", [])),
                "quarantined_count": sum(item.get("player_id") == player_id for item in manifest.get("quarantine", []))}

    def _ready(self):
        manifest, health = self._load()
        if health != "READY":
            raise StorageConflictError(f"Identity memory is {health}. Rebuild from review history before use.")
        return manifest

    def get_recent_tracklets(self, job_id, *, as_of_timestamp=None, mode="CAUSAL"):
        self.store.get_job(job_id, match_id=self.match_id)
        manifest = self._ready()
        if job_id not in manifest["compatible_job_ids"]:
            raise StorageConflictError("Job does not share this identity memory feature space.")
        cache = replay_evidence(manifest["replay_samples"], self.match_id, job_id,
                                MemoryPolicy.model_validate(manifest["policy"]), as_of_timestamp, mode)
        return {"mode": mode, "as_of_timestamp": as_of_timestamp, "tracklets": cache.get_recent_tracklets(),
                **cache.get_memory_statistics()}

    def get_retrospective_evidence(self, job_id):
        manifest = self._ready()
        if job_id not in manifest["compatible_job_ids"]:
            raise StorageConflictError("Job does not share this identity memory feature space.")
        samples = [item for item in manifest["replay_samples"] if item["job_id"] == job_id]
        return {"mode": "RETROSPECTIVE", "samples": sorted(samples, key=lambda item: (
            item["timestamp_seconds"], item["frame_id"], item["sample_id"]))}

    def get_player_prototypes(self, player_id, *, expected_feature_space):
        """Internal consumers must supply their feature space. Public diagnostics never call this."""
        manifest = self._ready()
        if expected_feature_space != manifest["feature_space"]:
            raise StorageConflictError("Incompatible player memory feature space.")
        if player_id not in self._roster():
            raise StorageNotFoundError("Active roster player not found.")
        directory = self._directory(manifest["memory_scope_id"])
        path = confined_artifact(directory, manifest["gallery_sha256"] + ".npz")
        references = manifest["static_references"]
        confirmed = manifest["confirmed_prototypes"]
        with np.load(path, allow_pickle=False) as gallery:
            embeddings, visibility = gallery["embedding"], gallery["part_visibility"]
        if (embeddings.shape != (len(references) + len(confirmed), 6, 512)
                or visibility.shape != (len(embeddings), 6)
                or embeddings.dtype != np.float32 or visibility.dtype != np.float32
                or not np.isfinite(embeddings).all() or not np.isfinite(visibility).all()):
            raise StorageConflictError("Invalid identity memory array contract.")
        return [{"collection": "STATIC_REFERENCE" if idx < len(references) else "CONFIRMED_TRACKLET",
                 **item, "embedding": embeddings[idx], "part_visibility": visibility[idx]}
                for idx, item in enumerate(references + confirmed) if item["player_id"] == player_id]

    def get_cannot_link_history(self, constraint_type=None):
        """All cannot-link records. Tracklet->roster-player records (legacy rejects) carry ``player_id`` and no
        ``constraint_type``; tracklet<->tracklet records carry ``constraint_type == "TRACKLET_TRACKLET"``."""
        records = self._ready()["cannot_link"]
        if constraint_type is None:
            return records
        return [item for item in records if item.get("constraint_type", "TRACKLET_PLAYER") == constraint_type]

    def get_tracklet_relations(self):
        """Active pairwise decisions projected from identity events (read-only, rebuildable)."""
        manifest = self._ready()
        return {
            "tracklet_links": manifest.get("tracklet_links", []),
            "tracklet_cannot_links": [item for item in manifest["cannot_link"]
                                      if item.get("constraint_type") == TRACKLET_PAIR_CONSTRAINT],
            "decision_conflicts": manifest.get("decision_conflicts", []),
            "decision_projection_issues": manifest.get("decision_projection_issues", []),
            "decision_state_revision": decision_state_revision(manifest),
        }


def refresh_player_memory(store, match_id, job_id, *, review_id=None):
    """Preserve a saved review on refresh failure and make the recovery state durable."""
    started = perf_counter()
    try:
        memory = PlayerIdentityMemory(match_id, store=store)
        summary = memory.rebuild_from_review_history(job_id)
        summary["update_seconds"] = perf_counter() - started
        return summary
    except Exception:
        LOGGER.exception("Identity memory rebuild failed for job %s; persisted review remains authoritative", job_id)
        try:
            marker = store.safe_resolve(Path("matches") / match_id / "identity_memory" / "rebuild_needed.json")
            atomic_write(marker, json_bytes({"review_id": review_id, "job_id": job_id, "timestamp": _utc_now()}))
        except (OSError, StorageError):
            LOGGER.exception("Could not write rebuild marker; review checksum still invalidates old memory")
        return {"initialized": False, "memory_health": "NEEDS_REBUILD"}

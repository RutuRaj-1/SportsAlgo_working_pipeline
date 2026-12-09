"""Bounded job-scoped media-time replay of player evidence references."""

import json
import math
from collections import OrderedDict
from typing import Literal

from pydantic import BaseModel, Field


class MemoryPolicy(BaseModel):
    identity_memory_short_window_seconds: float = Field(30, gt=0, le=600, allow_inf_nan=False)
    max_short_entries: int = Field(256, ge=1, le=5000)
    short_term_max_bytes: int = Field(1_048_576, ge=256, le=16_777_216)
    max_confirmed_prototypes: int = Field(5, ge=1, le=5)


def json_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class RollingAppearanceMemory:
    def __init__(self, match_id: str, job_id: str, policy: MemoryPolicy | None = None):
        self.match_id = match_id
        self.job_id = job_id
        self.policy = policy or MemoryPolicy()
        self.watermark = 0.0
        self.entries = OrderedDict()
        self.sizes = {}
        self.bytes = 0

    def _remove(self, key):
        self.bytes -= self.sizes.pop(key)
        del self.entries[key]

    def expire_before(self, current_media_timestamp: float):
        if not math.isfinite(current_media_timestamp) or current_media_timestamp < 0:
            raise ValueError("Media timestamp must be finite and nonnegative")
        self.watermark = max(self.watermark, current_media_timestamp)
        while self.entries:
            key, entry = next(iter(self.entries.items()))
            if not self._expired(entry["last_seen_timestamp"]):
                break
            self._remove(key)

    def _expired(self, timestamp):
        return self.watermark - timestamp > self.policy.identity_memory_short_window_seconds + 1e-9

    def add_or_update_tracklet(self, sample: dict):
        if (sample["match_id"], sample["job_id"]) != (self.match_id, self.job_id):
            raise ValueError("Evidence belongs to a different cache")
        timestamp = sample["timestamp_seconds"]
        self.expire_before(timestamp)
        if self._expired(timestamp):
            return
        key = sample["tracklet_id"]
        previous = self.entries.get(key, {})
        samples = {item["sample_id"]: item for item in previous.get("samples", [])}
        samples[sample["sample_id"]] = sample
        ordered = sorted(samples.values(), key=lambda entry: (entry["timestamp_seconds"], entry["frame_id"], entry["sample_id"]))[-5:]
        first, last = ordered[0], ordered[-1]
        entry = {
            "match_id": self.match_id, "job_id": self.job_id, "tracklet_id": key,
            "first_seen_frame": first["frame_id"], "last_seen_frame": last["frame_id"],
            "first_seen_timestamp": first["timestamp_seconds"], "last_seen_timestamp": last["timestamp_seconds"],
            "canonical_player_id": last.get("canonical_player_id"), "samples": ordered,
        }
        if key in self.entries:
            self._remove(key)
        self.entries[key] = entry
        self.sizes[key] = len(json_bytes(entry))
        self.bytes += self.sizes[key]
        if entry["last_seen_timestamp"] != self.watermark:
            self.entries = OrderedDict(sorted(self.entries.items(), key=lambda item: (
                item[1]["last_seen_timestamp"], item[0])))
        while len(self.entries) > self.policy.max_short_entries or self.bytes > self.policy.short_term_max_bytes:
            self._remove(next(iter(self.entries)))

    def get_recent_tracklets(self):
        return list(reversed(self.entries.values()))

    def snapshot_state(self):
        return {"match_id": self.match_id, "job_id": self.job_id, "policy": self.policy.model_dump(),
                "watermark": self.watermark, "entries": self.get_recent_tracklets()}

    @classmethod
    def restore_state(cls, state):
        cache = cls(state["match_id"], state["job_id"], MemoryPolicy.model_validate(state["policy"]))
        samples = (sample for entry in state["entries"] for sample in entry["samples"])
        for sample in sorted(samples, key=lambda item: (item["timestamp_seconds"], item["frame_id"], item["sample_id"])):
            cache.add_or_update_tracklet(sample)
        cache.expire_before(state["watermark"])
        return cache

    def clear_job_scope(self):
        self.entries.clear()
        self.sizes.clear()
        self.bytes = 0
        self.watermark = 0.0

    def get_memory_statistics(self):
        return {"entry_count": len(self.entries), "short_term_bytes": self.bytes,
                "stored_feature_count": sum(len(entry["samples"]) for entry in self.entries.values())}


def replay_evidence(samples, match_id: str, job_id: str, policy: MemoryPolicy,
                    as_of_timestamp: float | None, mode: Literal["CAUSAL", "RETROSPECTIVE"]):
    if mode not in {"CAUSAL", "RETROSPECTIVE"} or (mode == "CAUSAL" and as_of_timestamp is None):
        raise ValueError("CAUSAL replay requires as_of_timestamp")
    cache = RollingAppearanceMemory(match_id, job_id, policy)
    if as_of_timestamp is not None and (not math.isfinite(as_of_timestamp) or as_of_timestamp < 0):
        raise ValueError("Media timestamp must be finite and nonnegative")
    for sample in sorted(samples, key=lambda item: (item["timestamp_seconds"], item["frame_id"], item["sample_id"])):
        if sample["job_id"] != job_id:
            continue
        if as_of_timestamp is not None and sample["timestamp_seconds"] > as_of_timestamp:
            break
        if mode == "CAUSAL":
            sample = {key: value for key, value in sample.items() if key not in {"player_id", "team_id", "review_id"}}
            sample["canonical_player_id"] = None
        cache.add_or_update_tracklet(sample)
    if as_of_timestamp is not None:
        cache.expire_before(as_of_timestamp)
    return cache

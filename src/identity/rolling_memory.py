"""Bounded job-scoped media-time replay of player evidence references."""

import bisect
import json
import math
from collections import OrderedDict
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field


class MemoryPolicy(BaseModel):
    # Validate defaults so the float window always serialises as 30.0. Without this a fresh policy dumped 30 while a
    # policy re-read from a manifest dumped 30.0, making the memory revision depend on whether a previous manifest
    # existed (D14, found by the Task 2.4 equivalence tests).
    model_config = ConfigDict(validate_default=True)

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


class GenuineRetentionIndex:
    """Per-tracklet genuine (non-synthetic) Stage 9 observation intervals used to anchor rolling-memory retention.

    Built from Stage 9 rows with ``is_synthetic == False`` only, so synthetic backfill can never extend how long a
    tracklet's appearance evidence stays in the rolling cache. Frames are converted to seconds with the job's
    nominal FPS, the same convention as ``tracklets_index.json``.

    Consecutive genuine intervals whose gap is <= the rolling window form one *retention segment*. Evidence
    captured inside a segment stays retained until ``segment_end + window`` (inclusive, 1e-9 tolerance), i.e.
    until the window has elapsed since the tracklet's last genuine observation of that segment. A tracklet that
    disappears for longer than the window *within* itself starts a new segment, exactly as a causal observer
    would see it, so retention never depends on observations after the current time.
    """

    def __init__(self, intervals_by_tracklet: Dict[str, Sequence[Tuple[int, int]]], fps, window_seconds: float):
        """``fps`` is either a positive nominal FPS (frame / fps) or a ``media_clock.MediaClock`` (Phase 4.2, D20:
        frame -> authoritative media seconds, so retention uses the same clock as every other identity consumer)."""
        from .media_clock import MediaClock

        if isinstance(fps, MediaClock):
            self.clock = fps
        else:
            if fps is None or not math.isfinite(fps) or fps <= 0:
                raise ValueError("A finite positive FPS is required for genuine-observation retention.")
            self.clock = MediaClock.nominal(float(fps), "RETENTION_NOMINAL_FPS")
        if not math.isfinite(window_seconds) or window_seconds <= 0:
            raise ValueError("A finite positive rolling window is required.")
        self.fps = self.clock.fps
        self.window_seconds = float(window_seconds)
        self._starts: Dict[str, List[int]] = {}
        self._intervals: Dict[str, List[Tuple[int, int]]] = {}
        self._segment_end: Dict[str, List[int]] = {}
        for tracklet_id, intervals in intervals_by_tracklet.items():
            ordered = sorted((int(a), int(b)) for a, b in intervals)
            if not ordered:
                continue
            for (a0, a1), (b0, _) in zip(ordered, ordered[1:]):
                if b0 <= a1:
                    raise ValueError(f"Genuine intervals of {tracklet_id} overlap or are unsorted.")
            if any(a < 0 or b < a for a, b in ordered):
                raise ValueError(f"Invalid genuine interval for {tracklet_id}.")
            seg_end = [0] * len(ordered)
            end = ordered[-1][1]
            for i in range(len(ordered) - 1, -1, -1):
                if i < len(ordered) - 1 and (self.clock.seconds(ordered[i + 1][0])
                                             - self.clock.seconds(ordered[i][1])) > self.window_seconds + 1e-9:
                    end = ordered[i][1]
                seg_end[i] = end
            self._starts[tracklet_id] = [a for a, _ in ordered]
            self._intervals[tracklet_id] = ordered
            self._segment_end[tracklet_id] = seg_end

    @classmethod
    def from_genuine_frames(cls, frames_by_tracklet: Dict[str, Sequence[int]], fps, window_seconds: float):
        """Compress genuine frame ids into runs of consecutive frames."""
        intervals: Dict[str, List[Tuple[int, int]]] = {}
        for tracklet_id, frames in frames_by_tracklet.items():
            runs: List[Tuple[int, int]] = []
            for f in sorted(set(int(x) for x in frames)):
                if runs and f == runs[-1][1] + 1:
                    runs[-1] = (runs[-1][0], f)
                else:
                    runs.append((f, f))
            intervals[tracklet_id] = runs
        return cls(intervals, fps, window_seconds)

    def __contains__(self, tracklet_id: str) -> bool:
        return tracklet_id in self._starts

    def _interval_index(self, tracklet_id: str, frame_id: int) -> Optional[int]:
        starts = self._starts.get(tracklet_id)
        if not starts:
            return None
        i = bisect.bisect_right(starts, int(frame_id)) - 1
        if i < 0 or int(frame_id) > self._intervals[tracklet_id][i][1]:
            return None
        return i

    def retention_segment_end_seconds(self, tracklet_id: str, frame_id: int) -> Optional[float]:
        """Last genuine observation (s) of the retention segment containing ``frame_id``; None if not genuine."""
        i = self._interval_index(tracklet_id, frame_id)
        return None if i is None else self.clock.seconds(self._segment_end[tracklet_id][i])

    def last_genuine_observation_seconds(self, tracklet_id: str, as_of_seconds: float) -> Optional[float]:
        """Latest genuine observation (s) at or before ``as_of_seconds`` (causally known); None if none yet."""
        starts = self._starts.get(tracklet_id)
        if not starts:
            return None
        frame = self.clock.frame_at_or_before(as_of_seconds)
        i = bisect.bisect_right(starts, frame) - 1
        if i < 0:
            return None
        return self.clock.seconds(min(self._intervals[tracklet_id][i][1], frame))

    def final_genuine_observation_seconds(self, tracklet_id: str) -> Optional[float]:
        intervals = self._intervals.get(tracklet_id)
        return None if not intervals else self.clock.seconds(intervals[-1][1])

    def first_genuine_observation_seconds(self, tracklet_id: str) -> Optional[float]:
        intervals = self._intervals.get(tracklet_id)
        return None if not intervals else self.clock.seconds(intervals[0][0])

    def genuine_frame_extent(self, tracklet_id: str) -> Optional[Tuple[int, int]]:
        intervals = self._intervals.get(tracklet_id)
        return None if not intervals else (intervals[0][0], intervals[-1][1])


class RetentionAnchoredRollingMemory(RollingAppearanceMemory):
    """RollingAppearanceMemory whose time expiry is anchored on genuine tracklet observations (Task 2.2).

    Appearance samples, the 5-sample limit, the entry cap and the byte budget are unchanged. Differences:

    * Time expiry: an entry expires when ``watermark - retention_anchor > window`` where the anchor is the end
      of the genuine retention segment containing its latest evidence sample (not the crop capture time).
      Tracklets without usable genuine data fall back to the crop capture time (the pre-2.2 rule) and are
      reported in ``fallback_tracklets``.
    * Capacity eviction removes the entry whose genuine observation known at the current watermark is oldest
      (ties: crop time, tracklet id). Evicted entries are only re-created by a later evidence sample.
    * Returned entries carry ``last_evidence_timestamp`` (crop capture time, provenance) and
      ``last_genuine_observation_timestamp`` (known at the watermark, never a future value).
    """

    def __init__(self, match_id: str, job_id: str, policy: MemoryPolicy | None, retention: GenuineRetentionIndex):
        super().__init__(match_id, job_id, policy)
        self.retention = retention
        self._anchor: Dict[str, float] = {}
        self._anchor_source: Dict[str, str] = {}
        self.time_expired = 0
        self.capacity_evicted = 0
        self.fallback_tracklets: set = set()
        self.inconsistent_tracklets: set = set()
        self.retained_beyond_last_crop: set = set()
        self.peak_entries = 0
        self.peak_bytes = 0

    def _remove(self, key, reason="REPLACED"):
        super()._remove(key)
        if reason != "REPLACED":
            self._anchor.pop(key, None)
            self._anchor_source.pop(key, None)
        if reason == "TIME":
            self.time_expired += 1
        elif reason == "CAPACITY":
            self.capacity_evicted += 1

    def _entry_expired(self, key) -> bool:
        return self.watermark - self._anchor[key] > self.policy.identity_memory_short_window_seconds + 1e-9

    def expire_before(self, current_media_timestamp: float):
        if not math.isfinite(current_media_timestamp) or current_media_timestamp < 0:
            raise ValueError("Media timestamp must be finite and nonnegative")
        self.watermark = max(self.watermark, current_media_timestamp)
        for key in [k for k in self.entries if self._entry_expired(k)]:
            self._remove(key, "TIME")

    def _known_anchor(self, key) -> float:
        known = self.retention.last_genuine_observation_seconds(key, self.watermark)
        if known is None or self._anchor_source.get(key) != "GENUINE_OBSERVATION":
            return self.entries[key]["last_seen_timestamp"]
        return max(known, self.entries[key]["last_seen_timestamp"])

    def add_or_update_tracklet(self, sample: dict):
        if (sample["match_id"], sample["job_id"]) != (self.match_id, self.job_id):
            raise ValueError("Evidence belongs to a different cache")
        timestamp = sample["timestamp_seconds"]
        self.expire_before(timestamp)
        if self._expired(timestamp):
            return
        key = sample["tracklet_id"]
        segment_end = self.retention.retention_segment_end_seconds(key, sample["frame_id"])
        if segment_end is None:
            (self.inconsistent_tracklets if key in self.retention else self.fallback_tracklets).add(key)
            anchor, source = timestamp, "EVIDENCE_SAMPLE_FALLBACK"
        else:
            anchor, source = max(segment_end, timestamp), "GENUINE_OBSERVATION"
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
            "retention_anchor_source": source,
        }
        if key in self.entries:
            super()._remove(key)
        self.entries[key] = entry
        self.sizes[key] = len(json_bytes(entry))
        self.bytes += self.sizes[key]
        if previous:  # same live entry: the anchor never moves backwards and a genuine anchor is kept
            anchor = max(anchor, self._anchor.get(key, anchor))
            if self._anchor_source.get(key) == "GENUINE_OBSERVATION":
                source = "GENUINE_OBSERVATION"
                entry["retention_anchor_source"] = source
                self.bytes -= self.sizes[key]
                self.sizes[key] = len(json_bytes(entry))
                self.bytes += self.sizes[key]
        self._anchor[key] = anchor
        self._anchor_source[key] = source
        while len(self.entries) > self.policy.max_short_entries or self.bytes > self.policy.short_term_max_bytes:
            victim = min(self.entries, key=lambda k: (self._known_anchor(k), self.entries[k]["last_seen_timestamp"], k))
            self._remove(victim, "CAPACITY")
        self.peak_entries = max(self.peak_entries, len(self.entries))
        self.peak_bytes = max(self.peak_bytes, self.bytes)

    def get_recent_tracklets(self):
        window = self.policy.identity_memory_short_window_seconds
        out = []
        for key in sorted(self.entries, key=lambda k: (self._known_anchor(k), self.entries[k]["last_seen_timestamp"], k),
                          reverse=True):
            entry = self.entries[key]
            if self.watermark - entry["last_seen_timestamp"] > window + 1e-9:
                self.retained_beyond_last_crop.add(key)
            known = self.retention.last_genuine_observation_seconds(key, self.watermark)
            out.append({**entry, "last_evidence_timestamp": entry["last_seen_timestamp"],
                        "last_genuine_observation_timestamp": (
                            known if self._anchor_source[key] == "GENUINE_OBSERVATION" else None)})
        return out

    def get_retention_statistics(self):
        return {
            "retention_anchor": "GENUINE_TRACKLET_OBSERVATION",
            "time_expired_entries": self.time_expired,
            "capacity_evicted_entries": self.capacity_evicted,
            "tracklets_retained_beyond_last_crop": len(self.retained_beyond_last_crop),
            "tracklets_missing_genuine_endpoint": len(self.fallback_tracklets),
            "tracklets_with_inconsistent_genuine_endpoint": len(self.inconsistent_tracklets),
            "peak_entries": self.peak_entries,
            "peak_bytes": self.peak_bytes,
        }


def _new_cache(match_id, job_id, policy, retention):
    if retention is None:
        return RollingAppearanceMemory(match_id, job_id, policy)
    return RetentionAnchoredRollingMemory(match_id, job_id, policy, retention)


def replay_evidence(samples, match_id: str, job_id: str, policy: MemoryPolicy,
                    as_of_timestamp: float | None, mode: Literal["CAUSAL", "RETROSPECTIVE"],
                    retention: Optional[GenuineRetentionIndex] = None):
    """Reference replay from scratch. ``retention=None`` keeps the original crop-time expiry unchanged."""
    if mode not in {"CAUSAL", "RETROSPECTIVE"} or (mode == "CAUSAL" and as_of_timestamp is None):
        raise ValueError("CAUSAL replay requires as_of_timestamp")
    cache = _new_cache(match_id, job_id, policy, retention)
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


def _replay_sort_key(item):
    return item["timestamp_seconds"], item["frame_id"], item["sample_id"]


class ChronologicalRollingReplay:
    """Advance one RollingAppearanceMemory through media time for a sequence of query cutoffs.

    ``advance_to(t)`` returns exactly the state that ``replay_evidence(samples, ..., as_of_timestamp=t, mode)``
    would build from scratch, but applies each evidence sample once across all non-decreasing cutoffs instead of
    replaying the whole prefix per query. Capacity, byte-budget and window policies are the unchanged
    RollingAppearanceMemory ones. A decreasing cutoff is still answered correctly by rebuilding from the start
    (counted in ``rewinds``) rather than returning a later state.
    """

    def __init__(self, samples, match_id: str, job_id: str, policy: MemoryPolicy,
                 mode: Literal["CAUSAL", "RETROSPECTIVE"], retention: Optional[GenuineRetentionIndex] = None):
        if mode not in {"CAUSAL", "RETROSPECTIVE"}:
            raise ValueError("mode must be CAUSAL or RETROSPECTIVE")
        self.match_id, self.job_id, self.policy, self.mode = match_id, job_id, policy, mode
        self.retention = retention
        self._samples = sorted((s for s in samples if s["job_id"] == job_id), key=_replay_sort_key)
        self.samples_applied = 0
        self.advance_calls = 0
        self.rewinds = 0
        self._reset()

    def _reset(self):
        self.cache = _new_cache(self.match_id, self.job_id, self.policy, self.retention)
        self._position = 0
        self._as_of = None

    def advance_to(self, as_of_timestamp: float):
        if as_of_timestamp is None or not math.isfinite(as_of_timestamp) or as_of_timestamp < 0:
            raise ValueError("Media timestamp must be finite and nonnegative")
        self.advance_calls += 1
        if self._as_of is not None and as_of_timestamp < self._as_of:
            self.rewinds += 1
            self._reset()
        while self._position < len(self._samples):
            sample = self._samples[self._position]
            if sample["timestamp_seconds"] > as_of_timestamp:
                break
            if self.mode == "CAUSAL":
                sample = {key: value for key, value in sample.items() if key not in {"player_id", "team_id", "review_id"}}
                sample["canonical_player_id"] = None
            self.cache.add_or_update_tracklet(sample)
            self._position += 1
            self.samples_applied += 1
        self.cache.expire_before(as_of_timestamp)
        self._as_of = as_of_timestamp
        return self.cache.get_recent_tracklets()

    def get_statistics(self):
        stats = {"strategy": "CHRONOLOGICAL_SWEEP", "evidence_samples": len(self._samples),
                 "samples_applied": self.samples_applied, "advance_calls": self.advance_calls,
                 "rewinds": self.rewinds}
        if isinstance(self.cache, RetentionAnchoredRollingMemory):
            stats.update(self.cache.get_retention_statistics())
        else:
            stats["retention_anchor"] = "EVIDENCE_SAMPLE_TIMESTAMP"
        return stats

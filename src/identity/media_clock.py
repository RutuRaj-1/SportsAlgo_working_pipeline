"""Authoritative per-job media clock (Phase 4.2, D20).

One sequential decode pass (the frame numbering of Stage 1 ``_FrameDecodeThread``, Stage 2b and evidence
extraction: ``read()`` from frame 0, never a seek) records the decoder presentation time of every frame into
``outputs/<job>/identity/media_timestamps.json``. Every identity consumer converts frame ids to media seconds with
the same :class:`MediaClock`, so tracklet extents, genuine-observation retention, rolling-memory replay, query
cutoffs and gaps share one time base.

Validation: every timestamp finite, strictly increasing, frame count equal to the recorded video frame count, the
index bound to this match, job and recorded source-video SHA-256/size. A valid index gives status
``DECODER_PTS_VERIFIED`` (classification ``CONSTANT_FRAME_RATE`` if every interval is within 0.5 ms of the median,
else ``VARIABLE_FRAME_RATE``). Without a valid index (missing, wrong source, failed validation, undecodable video)
the clock falls back to ``frame / nominal fps`` with status ``NOMINAL_FPS_UNVERIFIED`` and an explicit reason; that
status is recorded in memory and run provenance and surfaced as a warning — it is never presented as verified.
The time origin is the first frame's timestamp (the raw origin is kept for provenance). Values are stored in
milliseconds rounded to 1e-6 ms, so content and checksums are deterministic.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2

from src.pipeline.image_artifacts import atomic_write

MEDIA_TIMESTAMPS = "identity/media_timestamps.json"
SCHEMA_VERSION = "1.0.0"
VERIFIED = "DECODER_PTS_VERIFIED"
NOMINAL = "NOMINAL_FPS_UNVERIFIED"
INSUFFICIENT = "INSUFFICIENT_TIMESTAMP_PROVENANCE"
CFR_TOLERANCE_MS = 0.5


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


class MediaClock:
    """frame id -> media seconds (and the inverse lookup) on one time base."""

    def __init__(self, *, status: str, seconds_by_frame: Optional[Sequence[float]] = None, fps: Optional[float] = None,
                 classification: str = "UNKNOWN", index_sha256: Optional[str] = None, reason: Optional[str] = None,
                 origin_seconds: float = 0.0):
        self.status = status
        self.origin_seconds = float(origin_seconds)  # raw decoder time of frame 0 (provenance)
        self.classification = classification
        self.index_sha256 = index_sha256
        self.reason = reason
        self.fps = float(fps) if fps and math.isfinite(float(fps)) and float(fps) > 0 else None
        self._times: Optional[List[float]] = list(seconds_by_frame) if seconds_by_frame is not None else None
        if self._times is None and self.fps is None:
            raise ValueError("A media clock needs a verified timestamp index or a positive nominal fps.")

    @classmethod
    def nominal(cls, fps: float, reason: str = "NO_TIMESTAMP_INDEX") -> "MediaClock":
        return cls(status=NOMINAL, fps=fps, classification="UNKNOWN", reason=reason)

    @property
    def verified(self) -> bool:
        return self.status == VERIFIED

    def seconds(self, frame_id: int) -> float:
        frame_id = int(frame_id)
        if self._times is None:
            return frame_id / self.fps if frame_id >= 0 else float("nan")
        return self._times[frame_id] if 0 <= frame_id < len(self._times) else float("nan")

    def frame_at_or_before(self, seconds: float) -> int:
        """Largest frame whose media time is <= ``seconds`` (1e-9 s tolerance); -1 if none."""
        if self._times is None:
            return math.floor(seconds * self.fps + 1e-9)
        return bisect.bisect_right(self._times, seconds + 1e-9) - 1

    def provenance(self) -> Dict[str, Any]:
        return {"status": self.status, "classification": self.classification, "index_sha256": self.index_sha256,
                "nominal_fps": self.fps, "reason": self.reason, "schema_version": SCHEMA_VERSION}


def build_media_timestamp_index(store, match_id: str, job_id: str) -> Dict[str, Any]:
    """Decode the match video once sequentially and publish the validated per-frame timestamp index."""
    output = store.get_job_output_dir(match_id, job_id)
    meta = store.get_video_metadata(match_id)
    video = store.get_match_video_abs_path(match_id)
    capture = cv2.VideoCapture(str(video)) if video else None
    raw: List[float] = []
    backend = None
    try:
        if capture is not None and capture.isOpened():
            backend = capture.getBackendName()
            while True:
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    break
                raw.append(float(capture.get(cv2.CAP_PROP_POS_MSEC)))
    finally:
        if capture is not None:
            capture.release()
    reasons: List[str] = []
    expected = int(meta.frame_count) if meta and meta.frame_count else None
    if not raw:
        reasons.append("VIDEO_NOT_DECODABLE")
    if raw and not all(math.isfinite(v) for v in raw):
        reasons.append("NON_FINITE_TIMESTAMPS")
    finite = [v for v in raw if math.isfinite(v)]
    repeated = sum(1 for a, b in zip(finite, finite[1:]) if b == a)
    backward = sum(1 for a, b in zip(finite, finite[1:]) if b < a)
    if repeated:
        reasons.append("REPEATED_TIMESTAMPS")
    if backward:
        reasons.append("BACKWARD_TIMESTAMPS")
    if expected is not None and raw and len(raw) != expected:
        reasons.append("FRAME_COUNT_MISMATCH")
    origin = raw[0] if raw and math.isfinite(raw[0]) else 0.0
    normalized = [round(v - origin, 6) if math.isfinite(v) else None for v in raw]
    intervals = [b - a for a, b in zip(normalized, normalized[1:]) if a is not None and b is not None]
    fps = float(meta.fps) if meta and meta.fps else None
    deviation = [abs(t / 1000.0 - i / fps) for i, t in enumerate(normalized) if t is not None] if fps else []
    median = sorted(intervals)[len(intervals) // 2] if intervals else None
    classification = "UNKNOWN"
    if intervals:
        classification = ("CONSTANT_FRAME_RATE" if max(abs(i - median) for i in intervals) <= CFR_TOLERANCE_MS
                          else "VARIABLE_FRAME_RATE")
    content = {
        "schema_version": SCHEMA_VERSION, "match_id": match_id, "job_id": job_id,
        "source_video_sha256": meta.sha256 if meta else None,
        "source_video_size_bytes": video.stat().st_size if video and video.is_file() else None,
        "decoder": {"library": "opencv", "opencv_version": cv2.__version__, "backend": backend,
                    "property": "CAP_PROP_POS_MSEC", "frame_numbering": "sequential_read_from_0"},
        "frame_count": len(raw), "expected_frame_count": expected, "origin_raw_ms": round(origin, 6),
        "timestamps_ms": normalized, "classification": classification,
        "validation": {"finite": "NON_FINITE_TIMESTAMPS" not in reasons, "repeated": repeated, "backward": backward,
                       "interval_ms": ({"min": round(min(intervals), 6), "median": round(median, 6),
                                        "max": round(max(intervals), 6)} if intervals else None),
                       "max_abs_deviation_from_nominal_s": round(max(deviation), 6) if deviation else None,
                       "reasons": reasons},
        "status": VERIFIED if not reasons else INSUFFICIENT,
    }
    content["content_sha256"] = hashlib.sha256(_canonical(content)).hexdigest()
    if content["status"] == VERIFIED:  # only a verified index is published; failures are reported, not stored
        atomic_write(output / MEDIA_TIMESTAMPS, _canonical(content))
    return content


def load_media_timestamp_index(store, match_id: str, job_id: str) -> Optional[Dict[str, Any]]:
    path = store.get_job_output_dir(match_id, job_id) / MEDIA_TIMESTAMPS
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_bytes())
    except ValueError:
        return {"status": INSUFFICIENT, "validation": {"reasons": ["INDEX_UNREADABLE"]}}


def resolve_media_clock(store, match_id: str, job_id: str, fps_hint: Optional[float] = None) -> Optional[MediaClock]:
    """The job's clock: a verified decoder-PTS index if one is bound to this exact source, else an explicitly flagged
    nominal clock. Returns None only when neither an index nor a positive fps exists."""
    meta = store.get_video_metadata(match_id)
    fps = fps_hint or (float(meta.fps) if meta and meta.fps else None)
    index = load_media_timestamp_index(store, match_id, job_id)
    reason = "NO_TIMESTAMP_INDEX"
    if index is not None:
        body = {k: v for k, v in index.items() if k != "content_sha256"}
        video = store.get_match_video_abs_path(match_id)
        if index.get("content_sha256") != hashlib.sha256(_canonical(body)).hexdigest():
            reason = "INDEX_CHECKSUM_MISMATCH"
        elif (index.get("match_id"), index.get("job_id")) != (match_id, job_id):
            reason = "INDEX_SCOPE_MISMATCH"
        elif (not meta or index.get("source_video_sha256") != meta.sha256
              or index.get("source_video_size_bytes") != (video.stat().st_size if video and video.is_file() else None)):
            reason = "INDEX_SOURCE_MISMATCH"
        elif index.get("status") != VERIFIED:
            reason = "INDEX_" + "_".join(index.get("validation", {}).get("reasons") or ["UNVERIFIED"])
        else:
            return MediaClock(status=VERIFIED, seconds_by_frame=[t / 1000.0 for t in index["timestamps_ms"]],
                              fps=fps, classification=index["classification"], index_sha256=index["content_sha256"],
                              origin_seconds=index.get("origin_raw_ms", 0.0) / 1000.0)
    return MediaClock.nominal(fps, reason) if fps else None


def ensure_media_timestamp_index(store, match_id: str, job_id: str) -> Optional[MediaClock]:
    """Build the index if no verified index is bound to this source; return the resolved clock. When the build
    cannot verify the timestamps, the returned clock is nominal and its reason names the failed checks."""
    clock = resolve_media_clock(store, match_id, job_id)
    if clock is None or not clock.verified:
        built = build_media_timestamp_index(store, match_id, job_id)
        clock = resolve_media_clock(store, match_id, job_id)
        if clock is not None and not clock.verified and built.get("status") != VERIFIED:
            clock.reason = "INDEX_BUILD_" + "_".join(built["validation"]["reasons"] or ["UNVERIFIED"])
    return clock


def evidence_timestamp_mismatches(evidence, clock: MediaClock, tolerance_s: float = 1e-3) -> Dict[str, int]:
    """Compare evidence capture timestamps (raw decoder time) with the clock's time of the same frame."""
    checked = mismatched = 0
    if clock is None or not clock.verified:
        return {"checked": 0, "mismatched": 0}
    for track in evidence.tracklets:
        for sample in track.samples:
            if sample.timestamp_seconds is None or sample.timestamp_source != "decoder_pts":
                continue
            checked += 1
            if abs((sample.timestamp_seconds - clock.origin_seconds) - clock.seconds(sample.frame_id)) > tolerance_s:
                mismatched += 1
    return {"checked": checked, "mismatched": mismatched}


__all__ = ["evidence_timestamp_mismatches", "INSUFFICIENT", "MEDIA_TIMESTAMPS", "MediaClock", "NOMINAL", "VERIFIED", "build_media_timestamp_index",
           "ensure_media_timestamp_index", "load_media_timestamp_index", "resolve_media_clock"]

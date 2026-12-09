"""Full-frame thumbnails captured before detector preprocessing."""

import math
from pathlib import Path
from time import perf_counter
from typing import Literal

import cv2
from pydantic import BaseModel, Field, model_validator

from .image_artifacts import atomic_write, write_jpeg

CONTEXT_MANIFEST = "context_snapshots/manifest.json"


def scheduled_frames(frame_count: int, fps: float, interval: float) -> list[int]:
    if not all(math.isfinite(value) and value > 0 for value in (fps, interval)):
        raise ValueError("Snapshot FPS and sampling interval must be positive and finite")
    stride = fps * interval
    if stride <= 1:
        return list(range(frame_count))
    return [frame for step in range(math.ceil(frame_count / stride) + 1)
            if (frame := math.floor(step * stride + 0.5)) < frame_count]


class Snapshot(BaseModel):
    snapshot_id: str
    frame_id: int = Field(ge=0)
    timestamp_seconds: float | None = Field(None, ge=0)
    timestamp_source: Literal["decoder_pts", "nominal_fps_estimate"] | None = None
    relative_path: str | None = None
    sha256: str | None = Field(None, pattern=r"^[a-f0-9]{64}$")
    file_size_bytes: int = Field(0, ge=0)
    original_width: int | None = Field(None, gt=0)
    original_height: int | None = Field(None, gt=0)
    thumbnail_width: int | None = Field(None, gt=0, le=480)
    thumbnail_height: int | None = Field(None, gt=0)
    capture_status: Literal["SAVED", "WRITE_FAILED", "FRAME_NOT_DECODED"]

    @model_validator(mode="after")
    def check_image(self):
        if self.snapshot_id != f"frame_{self.frame_id:06d}":
            raise ValueError("Snapshot ID does not match its frame")
        if self.capture_status == "SAVED":
            if self.relative_path != f"context_snapshots/{self.snapshot_id}.jpg" or not all(
                (self.sha256, self.file_size_bytes, self.original_width, self.original_height,
                 self.thumbnail_width, self.thumbnail_height, self.timestamp_source)
            ) or self.timestamp_seconds is None:
                raise ValueError("Incomplete snapshot image metadata")
        elif self.relative_path or self.sha256 or self.file_size_bytes:
            raise ValueError("Failed snapshot advertises an image")
        return self


class ContextManifest(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    match_id: str
    job_id: str
    source_video_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_fps: float = Field(gt=0, allow_inf_nan=False)
    frame_count: int = Field(gt=0)
    duration_seconds: float = Field(gt=0)
    sampling_interval_seconds: float = Field(gt=0, allow_inf_nan=False)
    sampling_method: Literal["nominal_fps_round_half_up"] = "nominal_fps_round_half_up"
    total_scheduled_snapshots: int = Field(ge=1)
    successful_snapshots: int = Field(ge=0)
    failed_snapshots: int = Field(ge=0)
    sampling_seconds: float = Field(ge=0)
    image_size_bytes: int = Field(ge=0)
    snapshots: list[Snapshot]

    @model_validator(mode="after")
    def check_schedule(self):
        if (
            [item.frame_id for item in self.snapshots] !=
            scheduled_frames(self.frame_count, self.source_fps, self.sampling_interval_seconds)
            or len(self.snapshots) != self.total_scheduled_snapshots
            or sum(item.capture_status == "SAVED" for item in self.snapshots) != self.successful_snapshots
            or self.successful_snapshots + self.failed_snapshots != len(self.snapshots)
            or sum(item.file_size_bytes for item in self.snapshots) != self.image_size_bytes
        ):
            raise ValueError("Snapshot schedule or totals do not match")
        return self


class ContextSampler:
    def __init__(self, output: Path, match_id: str, job_id: str, video_sha: str,
                 fps: float, frame_count: int, interval: float):
        self.output = output
        self.schedule = dict.fromkeys(scheduled_frames(frame_count, fps, interval))
        self.metadata = dict(match_id=match_id, job_id=job_id, source_video_sha256=video_sha,
                             source_fps=fps, frame_count=frame_count, duration_seconds=frame_count / fps,
                             sampling_interval_seconds=interval)
        self.seconds = 0.0

    def __call__(self, frame_id, frame, pts_seconds):
        if frame_id not in self.schedule:
            return
        start = perf_counter()
        snapshot_id = f"frame_{frame_id:06d}"
        path = f"context_snapshots/{snapshot_id}.jpg"
        height, width = frame.shape[:2]
        target_w = min(480, width)
        target_h = max(1, round(height * target_w / width))
        timestamp = pts_seconds if pts_seconds is not None else frame_id / self.metadata["source_fps"]
        timing = dict(timestamp_seconds=timestamp,
                      timestamp_source="decoder_pts" if pts_seconds is not None else "nominal_fps_estimate")
        try:
            image = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA) if width > 480 else frame
            sha, size = write_jpeg(self.output / path, image, 85)
            entry = Snapshot(snapshot_id=snapshot_id, frame_id=frame_id, capture_status="SAVED",
                             relative_path=path, sha256=sha, file_size_bytes=size,
                             original_width=width, original_height=height,
                             thumbnail_width=target_w, thumbnail_height=target_h, **timing)
        except (OSError, cv2.error):
            entry = Snapshot(snapshot_id=snapshot_id, frame_id=frame_id, capture_status="WRITE_FAILED",
                             original_width=width, original_height=height, **timing)
        self.schedule[frame_id] = entry
        self.seconds += perf_counter() - start

    def finish(self) -> ContextManifest:
        snapshots = [entry or Snapshot(snapshot_id=f"frame_{fid:06d}", frame_id=fid,
                                       capture_status="FRAME_NOT_DECODED")
                     for fid, entry in self.schedule.items()]
        successes = sum(item.capture_status == "SAVED" for item in snapshots)
        report = ContextManifest(**self.metadata, snapshots=snapshots, sampling_seconds=self.seconds,
                                 image_size_bytes=sum(item.file_size_bytes for item in snapshots),
                                 total_scheduled_snapshots=len(snapshots), successful_snapshots=successes,
                                 failed_snapshots=len(snapshots) - successes)
        atomic_write(self.output / CONTEXT_MANIFEST, report.model_dump_json(indent=2).encode())
        return report

"""Stable job-scoped contracts for Prompt 03 and downstream evidence consumers."""

from collections import Counter
import math
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from .tracklet_layer import make_tracklet_id

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
ImageSize = Annotated[int, Field(gt=0)]
Slot = Literal["early", "middle", "late", "extra_1", "extra_2"]
Visibility = Literal["AVAILABLE", "ALL_ZERO_UNAVAILABLE", "INVALID_UNAVAILABLE"]

EVIDENCE_MANIFEST = "identity/evidence_samples/manifest.json"
CONTACT_MANIFEST_ROOT = "identity/tracklet_contact_sheets"


def contact_manifest_path(evidence_sha256: str) -> str:
    return f"{CONTACT_MANIFEST_ROOT}/manifests/{evidence_sha256}.json"


class EvidencePolicy(BaseModel):
    version: Literal["1.0.0"] = "1.0.0"
    max_crops_per_track: int = Field(5, ge=1, le=5)
    min_frame_separation: int = Field(5, ge=1)
    min_bbox_height: int = Field(96, ge=2)
    min_detector_confidence: float = Field(0.35, ge=0, le=1)
    min_sharpness: float = Field(50, ge=0, allow_inf_nan=False)
    minimum_extra_cosine_distance: float = Field(0.10, gt=0, le=2)
    candidates_per_region: int = Field(4, ge=1, le=12)
    tracklets_per_contact_sheet: int = Field(40, ge=1, le=40)
    preview_max_dim: int | None = Field(None, ge=2)


class EvidenceSources(BaseModel):
    source_video_sha256: Digest
    stage_9_sha256: Digest
    stage_2b_sha256: Digest | None = None
    swin6_checkpoint_sha256: Digest | None = None
    feature_provenance_status: Literal["VERIFIED", "NOT_PRODUCED", "UNVERIFIED"]

    @model_validator(mode="after")
    def check_feature_provenance(self):
        if self.feature_provenance_status == "VERIFIED" and not (
            self.stage_2b_sha256 and self.swin6_checkpoint_sha256
        ):
            raise ValueError("Verified features require artifact and checkpoint hashes")
        return self


class EvidenceSample(BaseModel):
    sample_id: str
    tracklet_id: str
    frame_id: int = Field(ge=0)
    timestamp_seconds: float | None = Field(None, ge=0)
    timestamp_source: Literal["decoder_pts", "nominal_fps_estimate"] | None = None
    bbox: tuple[float, float, float, float]
    src_det_idx: int = Field(ge=0)
    source_track_id: int
    crop_relative_path: str
    crop_sha256: Digest
    file_size_bytes: ImageSize
    crop_width: ImageSize
    crop_height: ImageSize
    stored_width: ImageSize
    stored_height: ImageSize
    detector_confidence: float = Field(ge=0, le=1)
    bbox_height: float = Field(gt=0)
    sharpness_measure: float = Field(ge=0, allow_inf_nan=False)
    embedding_valid: Literal[True] = True
    visibility_mask_status: Visibility
    slot: Slot
    selection_reason: Literal["TEMPORAL_REGION", "APPEARANCE_DIVERSITY"]

    @model_validator(mode="after")
    def check_path(self):
        if self.tracklet_id != make_tracklet_id(self.source_track_id):
            raise ValueError("Sample tracklet does not match source track")
        if self.crop_relative_path != f"tracklets/{self.tracklet_id}/crops/{self.crop_sha256}/{self.slot}.jpg":
            raise ValueError("Sample path does not match its tracklet and checksum")
        x1, y1, x2, y2 = self.bbox
        if (not all(map(math.isfinite, self.bbox)) or not (0 <= x1 < x2 and 0 <= y1 < y2)
                or y2 - y1 != self.bbox_height or (self.timestamp_seconds is None) != (self.timestamp_source is None)):
            raise ValueError("Sample geometry or timestamp provenance is inconsistent")
        return self


class TrackletEvidence(BaseModel):
    tracklet_id: str
    source_track_id: int
    evidence_status: Literal["READY", "NO_GENUINE_OBSERVATIONS", "NO_ELIGIBLE_OBSERVATIONS"]
    crop_count: int = Field(ge=0, le=5)
    samples: list[EvidenceSample]
    rejected_observation_counts: dict[str, Annotated[int, Field(ge=1)]]

    @model_validator(mode="after")
    def check_samples(self):
        if (
            self.tracklet_id != make_tracklet_id(self.source_track_id)
            or self.crop_count != len(self.samples)
            or bool(self.samples) != (self.evidence_status == "READY")
            or any(sample.tracklet_id != self.tracklet_id for sample in self.samples)
            or len({sample.frame_id for sample in self.samples}) != self.crop_count
            or len({sample.slot for sample in self.samples}) != self.crop_count
        ):
            raise ValueError("Tracklet evidence has inconsistent samples")
        return self


# D19 (Phase 4.1): how crop pixels were read. Manifests written before 4.1 carry no field and default to the
# defective frame-index seek; they stay readable but are never reused as corrected evidence.
ExtractionAlgorithm = Literal["frame_index_seek_v1", "sequential_decode_v2"]
CURRENT_EXTRACTION_ALGORITHM = "sequential_decode_v2"


class EvidenceManifest(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    match_id: str
    job_id: str
    sources: EvidenceSources
    extraction_algorithm: ExtractionAlgorithm = "frame_index_seek_v1"
    policy: EvidencePolicy
    tracklet_count: int = Field(ge=0)
    crop_count: int = Field(ge=0)
    candidates_examined: int = Field(ge=0)
    sampling_seconds: float = Field(ge=0)
    extraction_seconds: float = Field(ge=0)
    crop_size_bytes: int = Field(ge=0)
    rejected_observation_counts: dict[str, int]
    tracklets: list[TrackletEvidence]

    @model_validator(mode="after")
    def check_totals(self):
        rejection_counts = Counter()
        for track in self.tracklets:
            rejection_counts.update(track.rejected_observation_counts)
            frames = sorted(sample.frame_id for sample in track.samples)
            if any(right - left < self.policy.min_frame_separation for left, right in zip(frames, frames[1:])):
                raise ValueError("Evidence samples violate minimum frame separation")
            if any(sample.bbox_height < self.policy.min_bbox_height
                   or sample.detector_confidence < self.policy.min_detector_confidence
                   or sample.sharpness_measure < self.policy.min_sharpness for sample in track.samples):
                raise ValueError("Evidence samples violate the quality policy")
        if (
            self.tracklet_count != len({track.tracklet_id for track in self.tracklets})
            or self.tracklet_count != len(self.tracklets)
            or self.crop_count != sum(track.crop_count for track in self.tracklets)
            or self.crop_size_bytes != sum(sample.file_size_bytes for track in self.tracklets for sample in track.samples)
            or any(track.crop_count > self.policy.max_crops_per_track for track in self.tracklets)
            or (self.crop_count and self.sources.feature_provenance_status != "VERIFIED")
            or self.rejected_observation_counts != dict(rejection_counts)
            or self.candidates_examined < self.crop_count
        ):
            raise ValueError("Evidence totals or feature provenance do not match")
        return self


class ContactPage(BaseModel):
    page_number: int = Field(ge=1)
    relative_path: str
    sha256: Digest
    file_size_bytes: ImageSize
    tracklet_ids: list[str] = Field(min_length=1, max_length=40)
    missing_sample_ids: list[str]


class ContactManifest(BaseModel):
    schema_version: Literal["1.0.0"] = "1.0.0"
    match_id: str
    job_id: str
    evidence_manifest_sha256: Digest
    tracklets_per_page: int = Field(ge=1, le=40)
    tracklet_count: int = Field(ge=0)
    total_pages: int = Field(ge=0)
    image_size_bytes: int = Field(ge=0)
    generation_seconds: float = Field(ge=0)
    pages: list[ContactPage]

    @model_validator(mode="after")
    def check_pages(self):
        ids = [tid for page in self.pages for tid in page.tracklet_ids]
        if (
            len(ids) != self.tracklet_count or len(set(ids)) != self.tracklet_count
            or len(self.pages) != self.total_pages
            or sum(page.file_size_bytes for page in self.pages) != self.image_size_bytes
            or any(page.page_number != number
                   or page.relative_path != f"tracklet_contact_sheets/{page.sha256}/page_{number:04d}.jpg"
                   or len(page.tracklet_ids) > self.tracklets_per_page
                   for number, page in enumerate(self.pages, 1))
        ):
            raise ValueError("Contact sheet pages do not match the manifest")
        return self

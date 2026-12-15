"""CPU-only checks for sampling, provenance and evidence-serving contracts."""

import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from src import api_router
from src.detection.detector_adapter import detect_video_batched
from src.identity.contact_sheets import write_contact_sheets
from src.identity.evidence_contracts import EVIDENCE_MANIFEST, ContactManifest, EvidenceManifest, EvidencePolicy, contact_manifest_path
from src.identity.evidence_provenance import artifact_hash
from src.identity.tracklet_crops import _feature_rows, extract_tracklet_crops, iter_requested_frames
from src.pipeline.context_snapshots import CONTEXT_MANIFEST, ContextManifest, ContextSampler, scheduled_frames
from src.pipeline.job_config import PipelineParametersInput
from src.storage import LocalStorageService
from src.storage.schemas import JobStatus


@pytest.mark.parametrize("count,fps,interval,expected", [
    (9049, 30, 20, list(range(0, 9001, 600))),
    (600, 30, 20, [0]),
    (1, 120, 20, [0]),
    (100, 29.97, 1, [0, 30, 60, 90]),
    (5, 0.2, 1, [0, 1, 2, 3, 4]),
])
def test_context_schedule(count, fps, interval, expected):
    assert scheduled_frames(count, fps, interval) == expected


def test_invalid_sampling_parameters():
    with pytest.raises(ValidationError):
        PipelineParametersInput(context_snapshot_interval_seconds=0)
    with pytest.raises(ValueError):
        scheduled_frames(20, float("nan"), 20)


def test_context_from_detector_decode_without_extra_reads(tmp_path, monkeypatch, record_property):
    from src.detection import detector_adapter

    frames = np.zeros((8, 16, 3), dtype=np.uint8)
    counts = {"open": 0, "read": 0}

    class Capture:
        def __init__(self, _):
            counts["open"] += 1

        def read(self):
            counts["read"] += 1
            return counts["read"] <= 9049, frames

        def get(self, _):
            return (counts["read"] - 1) * 1000 / 30

        def release(self):
            pass

    class Detector:
        def detect(self, batch, **_):
            return [[] for _ in batch]

    monkeypatch.setattr(detector_adapter.cv2, "VideoCapture", Capture)
    sampler = ContextSampler(tmp_path, "match_a", "job_a", "a" * 64, 30, 9049, 20)
    decoded = [fid for fid, _ in detect_video_batched(Detector(), "unused.mp4", batch_size=8, on_frame=sampler)]
    manifest = sampler.finish()
    assert counts == {"open": 1, "read": 9050}
    assert decoded == list(range(9049))
    assert manifest.successful_snapshots == 16
    assert [item.timestamp_seconds for item in manifest.snapshots] == list(range(0, 301, 20))
    assert manifest.snapshots[0].thumbnail_width == 16
    assert all(artifact_hash(tmp_path / item.relative_path) == item.sha256 for item in manifest.snapshots)
    assert ContextManifest.model_validate_json((tmp_path / CONTEXT_MANIFEST).read_bytes()) == manifest
    assert not list(tmp_path.rglob("*.tmp"))
    record_property("snapshot_seconds", manifest.sampling_seconds)
    record_property("snapshot_bytes", manifest.image_size_bytes)


def test_context_failed_write_and_missing_decodes(tmp_path, monkeypatch):
    from src.pipeline import context_snapshots

    def fail(*_):
        raise OSError("disk write failed")

    monkeypatch.setattr(context_snapshots, "write_jpeg", fail)
    sampler = ContextSampler(tmp_path, "match_a", "job_a", "a" * 64, 30, 1000, 20)
    sampler(0, np.zeros((24, 640, 3), dtype=np.uint8), None)
    report = sampler.finish()
    assert [item.capture_status for item in report.snapshots] == ["WRITE_FAILED", "FRAME_NOT_DECODED"]
    assert report.failed_snapshots == 2
    with pytest.raises(ValidationError):
        ContextManifest.model_validate({**report.model_dump(), "failed_snapshots": 1})


@pytest.fixture
def evidence_job(tmp_path, monkeypatch):
    # Use a small real MP4 for accurate seek, frame and image-quality behavior.
    video = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25, (160, 144))
    for fid in range(51):
        rng = np.random.default_rng(fid)
        frame = rng.integers(0, 255, (144, 160, 3), dtype=np.uint8)
        if fid == 31:
            frame.fill(0)
        writer.write(frame)
    writer.release()
    store = LocalStorageService(tmp_path / "store")
    match = store.create_match(name="Sampling", team_a="A", team_b="B", match_date=None, venue=None,
                               competition_format="League", player_identification_conditions="Standard Jerseys")
    mid, jid = match.match_id, "job_evidence"
    store.save_uploaded_video_stream(mid, stream=io.BytesIO(video.read_bytes()), original_filename="sample.mp4")
    assert store.get_video_metadata(mid).sha256
    store.create_job(mid, pipeline_id="deep_eiou_swin6", pipeline_name="test", configuration={"reid_sha256": "a" * 64},
                     job_id=jid, status=JobStatus.COMPLETED)
    output = store.get_job_output_dir(mid, jid)

    def row(fid, track=1, **overrides):
        return {"track_id": track, "frame_id": fid, "src_det_idx": track, "is_synthetic": False, "conf": 0.9,
                "x1": 10, "y1": 10, "x2": 70, "y2": 125, **overrides}

    rows = [row(fid) for fid in (0, 2, 7, 10, 15, 20, 25, 30, 31, 35, 40, 50)]
    rows += [row(1, is_synthetic=True), row(3, x1=-1), row(4, conf=0.1), row(5, y2=40),
             row(6), row(8, track=2, is_synthetic=True), row(9, track=3)]
    pd.DataFrame(rows).to_parquet(output / "stage_9_final.parquet")
    embeddings = []
    for item in rows:
        fid, index = item["frame_id"], item["src_det_idx"]
        vector = np.zeros(3072, np.float32)
        vector[fid] = 1
        embeddings.append({"frame_id": fid, "det_idx": index if fid != 6 else 99, "embed_valid": fid != 9,
                           "embed_skip_reason": "", "embedding": vector, "part_visibility": np.zeros(6, np.float32)})
    pd.DataFrame(embeddings[::-1]).to_parquet(output / "stage_2b_embeddings.parquet")
    sha = store.get_video_metadata(mid).sha256
    files = ["stage_9_final.parquet", "stage_2b_embeddings.parquet"]
    manifest = {"match_id": mid, "job_id": jid, "source_video_sha256": sha,
                "reid_sha256": "a" * 64, "artifacts": [
                    {"relative_path": name, "sha256": artifact_hash(output / name)} for name in files
                ]}
    import json
    (output / "pipeline_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(api_router, "get_local_store", lambda: store)
    return store, mid, jid, output


def test_ambiguous_or_malformed_features_cannot_displace_valid_candidates(tmp_path):
    vector = np.ones(3072, np.float32)
    keys = {(1, 1): [((1, 0), (0.9,))], (2, 1): [((1, 0), (0.8,))], (3, 1): [((1, 0), (0.95,))]}
    rows = [(1, 1, vector), (1, 1, vector), (2, 1, vector), (3, 1, np.zeros_like(vector)), (3, 2, vector)]
    path = tmp_path / "features.parquet"
    for order in (rows, rows[::-1]):
        pd.DataFrame([{"frame_id": fid, "det_idx": idx, "embed_valid": True,
                       "embedding": value, "part_visibility": np.zeros(6, dtype=np.float32)}
                      for fid, idx, value in order]).to_parquet(path)
        indexed, valid = _feature_rows(path, keys, 1)
        assert indexed.keys() == valid == {(2, 1)}


def test_crop_frames_are_read_sequentially_without_substitution():
    """Replaces the former seek-guard test (D19 removed frame-index seeking): frames are reached only by read(),
    counted from 0, and a frame the decoder cannot produce is reported as missing, never substituted."""
    class Capture:
        def __init__(self, available):
            self.available, self.reads = available, 0

        def set(self, *_):
            raise AssertionError("evidence extraction must never seek")

        def read(self):
            self.reads += 1
            if self.reads > self.available:
                return False, None
            return True, np.full((4, 4, 3), self.reads - 1, np.uint8)

        def get(self, _):
            return (self.reads - 1) * 40.0

    capture = Capture(available=7)
    out = list(iter_requested_frames(capture, [6, 2, 2, 9]))
    assert [fid for fid, _, _ in out] == [2, 6, 9]
    assert int(out[0][1][0, 0, 0]) == 2 and int(out[1][1][0, 0, 0]) == 6
    assert out[2][1] is None  # beyond the stream: missing, not the last decodable frame
    assert out[1][2] == 0.24 and capture.reads == 8


def test_quality_gates_determinism_reuse_and_contact_pages(evidence_job, monkeypatch, record_property):
    store, mid, jid, output = evidence_job
    monkeypatch.setattr("src.identity.reference_index._get_swin6_runtime",
                        lambda *_: pytest.fail("crop extraction must not load Swin6"))
    checksums = {name: artifact_hash(output / name) for name in ("stage_9_final.parquet", "stage_2b_embeddings.parquet")}
    policy = EvidencePolicy(candidates_per_region=6, tracklets_per_contact_sheet=2)
    first = extract_tracklet_crops(mid, jid, store=store, policy=policy)
    path = output / EVIDENCE_MANIFEST
    evidence = EvidenceManifest.model_validate_json(path.read_bytes())
    track, synthetic, invalid = evidence.tracklets
    assert synthetic.evidence_status == "NO_GENUINE_OBSERVATIONS"
    assert invalid.evidence_status == "NO_ELIGIBLE_OBSERVATIONS"
    assert {sample.slot for sample in track.samples} == {"early", "middle", "late", "extra_1", "extra_2"}
    assert {sample.visibility_mask_status for sample in track.samples} == {"ALL_ZERO_UNAVAILABLE"}
    frame_ids = sorted(sample.frame_id for sample in track.samples)
    assert all(right - left >= policy.min_frame_separation for left, right in zip(frame_ids, frame_ids[1:]))
    assert all(sample.src_det_idx == 1 and sample.embedding_valid for sample in track.samples)
    assert not set(frame_ids) & {1, 3, 4, 5, 6, 31}
    for flag in ("SYNTHETIC_OBSERVATION", "CROP_OUT_OF_BOUNDS", "LOW_RESOLUTION", "LOW_DETECTOR_CONFIDENCE",
                 "INVALID_EMBEDDING", "BLURRY"):
        assert track.rejected_observation_counts[flag] > 0
    assert evidence.sources.feature_provenance_status == "VERIFIED"
    pages = ContactManifest.model_validate_json((output / contact_manifest_path(artifact_hash(path))).read_bytes())
    assert [page.tracklet_ids for page in pages.pages] == [["trk_0001", "trk_0002"], ["trk_0003"]]
    assert all((output / "identity" / page.relative_path).is_file() for page in pages.pages)
    original_images = sorted(output.rglob("*.jpg"))
    extract_tracklet_crops(mid, jid, store=store, policy=policy)
    repeated = EvidenceManifest.model_validate_json(path.read_bytes())
    assert evidence.tracklets == repeated.tracklets
    assert sorted(output.rglob("*.jpg")) == original_images
    assert {name: artifact_hash(output / name) for name in checksums} == checksums
    (output / "identity" / track.samples[0].crop_relative_path).unlink()
    missing = write_contact_sheets(output, repeated, artifact_hash(path))
    assert missing.pages[0].missing_sample_ids == [track.samples[0].sample_id]
    for key, value in first.items():
        if key not in {"match_id", "job_id"}:
            record_property(key, value)


def test_api_uninitialized_owned_images_pagination_and_staleness(evidence_job):
    store, mid, jid, output = evidence_job
    assert not api_router.get_context_snapshots(mid, jid)["initialized"]
    assert not api_router.get_evidence_samples(mid, jid, 0, 1)["initialized"]
    assert not api_router.get_evidence_contact_sheets(mid, jid, 0, 1)["initialized"]
    sha = store.get_video_metadata(mid).sha256
    sampler = ContextSampler(output, mid, jid, sha, 25, 51, 20)
    sampler(0, np.zeros((300, 600, 3), dtype=np.uint8), 0)
    sampler.finish()
    snapshot = api_router.get_context_snapshots(mid, jid)["snapshots"][0]
    assert snapshot["thumbnail_width"] == 480
    assert Path(api_router.serve_media_file(snapshot["url"].removeprefix("/api/media/")).path).is_file()
    extract_tracklet_crops(mid, jid, store=store)
    samples = api_router.get_evidence_samples(mid, jid, 0, 1)
    assert samples["total"] == 3
    assert len(samples["tracklets"]) == 1
    assert api_router.get_evidence_samples(mid, jid, 1, 1)["tracklets"][0]["tracklet_id"] == "trk_0002"
    sample = samples["tracklets"][0]["samples"][0]
    assert Path(api_router.serve_tracklet_crop(mid, jid, sample["crop_relative_path"]).path).is_file()
    sheet = api_router.get_evidence_contact_sheets(mid, jid, 0, 1)["pages"][0]
    assert Path(api_router.serve_tracklet_crop(mid, jid, sheet["relative_path"]).path).is_file()
    with pytest.raises(HTTPException):
        api_router.serve_tracklet_crop(mid, jid, "../context_snapshots/frame_000000.jpg")
    with pytest.raises(HTTPException):
        api_router.get_context_snapshots(mid, "../job_evidence")
    with pytest.raises(HTTPException) as unknown:
        api_router.get_context_snapshots(mid, "job_unknown")
    assert unknown.value.status_code == 404
    stage2 = output / "stage_2b_embeddings.parquet"
    with stage2.open("ab") as stream:
        stream.write(b"stale")
    assert api_router.get_evidence_samples(mid, jid, 0, 1)["is_stale"]
    with pytest.raises(HTTPException) as stale:
        api_router.serve_tracklet_crop(mid, jid, sample["crop_relative_path"])
    assert stale.value.status_code == 409
    with store.get_match_video_abs_path(mid).open("ab") as stream:
        stream.write(b"stale")
    assert api_router.get_context_snapshots(mid, jid)["is_stale"]

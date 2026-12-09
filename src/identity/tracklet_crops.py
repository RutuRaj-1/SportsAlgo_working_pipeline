"""Build bounded, quality-gated crop galleries from verified tracking artifacts."""

from collections import Counter
from dataclasses import dataclass
import hashlib
import heapq
import json
import math
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import pandas as pd

from src.config import REID_CROP_GATE_BLUR_VAR_MIN, REID_MIN_BBOX_H
from src.pipeline.image_artifacts import atomic_write, encode_jpeg, write_image_bytes
from src.storage.local_store import StorageConflictError, StorageValidationError, get_local_store

from .contact_sheets import write_contact_sheets
from .evidence_contracts import (
    EVIDENCE_MANIFEST, EvidenceManifest, EvidencePolicy, EvidenceSample, TrackletEvidence,
)
from .evidence_provenance import STAGE2B, STAGE9, read_job_sources
from .tracklet_layer import make_tracklet_id

CROP_SCHEMA_VERSION = "1.0.0"
REGIONS = ("early", "middle", "late")


@dataclass
class Candidate:
    frame_id: int
    det_idx: int
    bbox: tuple[float, float, float, float]
    confidence: float
    vector: np.ndarray
    visibility: str
    region: int
    sharpness: float = 0
    timestamp: float | None = None
    timestamp_source: str | None = None
    jpeg: bytes = b""
    width: int = 0
    height: int = 0
    stored_width: int = 0
    stored_height: int = 0

    @property
    def bbox_height(self) -> float:
        return self.bbox[3] - self.bbox[1]


def _feature_rows(path: Path, keys: dict, limit: int) -> tuple[dict, set]:
    """Use only exact, unique and valid Stage 2b detection keys."""
    groups = {}
    valid = set()
    counts = Counter()
    columns = ["frame_id", "det_idx", "embed_valid", "embedding", "part_visibility"]
    # Stream row batches so the full appearance artifact is not loaded as a dataframe.
    from pyarrow.parquet import ParquetFile

    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=2048, columns=["frame_id", "det_idx"]):
            counts.update(key for key in zip(*[column.to_pylist() for column in batch.columns]) if key in keys)
        for batch in parquet.iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                key = (row["frame_id"], row["det_idx"])
                if counts[key] != 1 or not row["embed_valid"]:
                    continue
                vector = np.asarray(row["embedding"], dtype=np.float32)
                if vector.shape != (3072,) or not np.isfinite(vector).all():
                    continue
                norm = float(np.linalg.norm(vector))
                if not math.isfinite(norm) or norm <= 0:
                    continue
                mask = np.asarray(row["part_visibility"], dtype=np.float32)
                if mask.shape != (6,) or not np.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
                    visibility = "INVALID_UNAVAILABLE"
                elif not mask.any():
                    visibility = "ALL_ZERO_UNAVAILABLE"
                else:
                    visibility = "AVAILABLE"
                valid.add(key)
                feature = vector / norm
                for group, priority in keys[key]:
                    heap = groups.setdefault(group, [])
                    item = (priority, key, feature, visibility)
                    if len(heap) < limit:
                        heapq.heappush(heap, item)
                    elif priority > heap[0][0]:
                        heapq.heapreplace(heap, item)
    return ({key: (vector, visibility) for heap in groups.values()
             for _, key, vector, visibility in heap}, valid)


def _plan_tracks(rows, policy: EvidencePolicy, width: int, height: int):
    plans = {}
    keys = {}
    for track_id, group in rows.groupby("track_id", sort=True):
        genuine = group[group["is_synthetic"].eq(False)]
        rejected = Counter()
        if len(genuine) < len(group):
            rejected["SYNTHETIC_OBSERVATION"] = len(group) - len(genuine)
        observations = [[], [], []]
        if not genuine.empty:
            first, last = genuine.frame_id.min(), genuine.frame_id.max()
            for row in genuine.itertuples(index=False):
                bbox = (row.x1, row.y1, row.x2, row.y2)
                x1, y1, x2, y2 = bbox
                if not all(map(math.isfinite, bbox)) or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    rejected["CROP_OUT_OF_BOUNDS"] += 1
                elif y2 - y1 < policy.min_bbox_height or x2 - x1 < 2:
                    rejected["LOW_RESOLUTION"] += 1
                elif not math.isfinite(row.conf) or not policy.min_detector_confidence <= row.conf <= 1:
                    rejected["LOW_DETECTOR_CONFIDENCE"] += 1
                elif row.src_det_idx < 0:
                    rejected["MISSING_DETECTION_REF"] += 1
                else:
                    region = min(2, 3 * (int(row.frame_id) - first) // (last - first + 1))
                    observations[region].append(row)
                    key = (int(row.frame_id), int(row.src_det_idx))
                    priority = (row.conf, y2 - y1, -key[0], -key[1])
                    # A detection shared by old tracks uses the same verified vector.
                    keys.setdefault(key, []).append(((int(track_id), region), priority))
        plans[int(track_id)] = (not genuine.empty, observations, rejected)
    return plans, keys


def _shortlist(observations, features, valid_keys, limit, rejected):
    output = []
    for region, rows in enumerate(observations):
        ranked = sorted(rows, key=lambda row: (-row.conf, -(row.y2 - row.y1), row.frame_id, row.src_det_idx))
        count = 0
        for row in ranked:
            key = (int(row.frame_id), int(row.src_det_idx))
            feature = features.get(key)
            if key not in valid_keys:
                rejected["INVALID_EMBEDDING"] += 1
            elif feature is None or count >= limit:
                rejected["OUTSIDE_BOUNDED_SHORTLIST"] += 1
            else:
                vector, visibility = feature
                output.append(Candidate(*key, (row.x1, row.y1, row.x2, row.y2), row.conf,
                                        vector, visibility, region))
                count += 1
    return output


def _read_frame(capture, frame_id):
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id):
        return None
    ok, frame = capture.read()
    if not ok or frame is None or not frame.size or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame_id + 1:
        return None
    return frame


def _evaluate_crop(candidate, frame, capture, fps, policy):
    x1, y1, x2, y2 = candidate.bbox
    left, top, right, bottom = math.floor(x1), math.floor(y1), math.ceil(x2), math.ceil(y2)
    height, width = frame.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        return "CROP_OUT_OF_BOUNDS"
    crop = frame[top:bottom, left:right]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    candidate.sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if candidate.sharpness < policy.min_sharpness:
        return "BLURRY"
    candidate.height, candidate.width = crop.shape[:2]
    preview_max_dim = policy.preview_max_dim or 480
    if max(crop.shape[:2]) > preview_max_dim:
        scale = preview_max_dim / max(crop.shape[:2])
        crop = cv2.resize(crop, (max(1, round(candidate.width * scale)), max(1, round(candidate.height * scale))),
                          interpolation=cv2.INTER_AREA)
    pts = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
    if math.isfinite(pts) and (pts > 0 or (pts == 0 and candidate.frame_id == 0)):
        candidate.timestamp, candidate.timestamp_source = pts, "decoder_pts"
    elif fps > 0 and math.isfinite(fps):
        candidate.timestamp, candidate.timestamp_source = candidate.frame_id / fps, "nominal_fps_estimate"
    candidate.stored_height, candidate.stored_width = crop.shape[:2]
    try:
        candidate.jpeg = encode_jpeg(crop, 92)
    except (OSError, cv2.error):
        return "JPEG_ENCODE_FAILED"
    return None


def _quality_order(candidate):
    return (-candidate.sharpness, -candidate.confidence, -candidate.bbox_height,
            candidate.frame_id, candidate.det_idx)


def _select(eligible, policy, rejected):
    selected = []
    ranked = sorted(eligible, key=_quality_order)

    def separated(candidate):
        return all(abs(candidate.frame_id - other.frame_id) >= policy.min_frame_separation
                   for _, other in selected)

    def distinct(candidate):
        return all(candidate.jpeg != other.jpeg for _, other in selected)

    region_order = (0, 2, 1) if policy.max_crops_per_track == 2 else range(len(REGIONS))
    for region in region_order:
        if len(selected) == policy.max_crops_per_track:
            break
        choice = next((item for item in ranked if item.region == region and separated(item) and distinct(item)), None)
        if choice is not None:
            selected.append((REGIONS[region], choice))

    for slot in ("extra_1", "extra_2"):
        if not selected or len(selected) == policy.max_crops_per_track:
            break
        distances = [(min(1 - float(item.vector @ other.vector) for _, other in selected), item)
                     for item in ranked if separated(item) and distinct(item)]
        if not distances:
            break
        distance, choice = min(distances, key=lambda pair: (-pair[0], _quality_order(pair[1])))
        if distance < policy.minimum_extra_cosine_distance:
            break
        selected.append((slot, choice))

    selected_ids = {item.frame_id for _, item in selected}
    for item in eligible:
        if item.frame_id not in selected_ids:
            if not separated(item):
                rejected["INSUFFICIENT_TEMPORAL_DIVERSITY"] += 1
            elif not distinct(item):
                rejected["DUPLICATE_CROP"] += 1
            elif len(selected) == policy.max_crops_per_track:
                rejected["CROP_LIMIT"] += 1
            else:
                rejected["INSUFFICIENT_APPEARANCE_DIVERSITY"] += 1
    return selected


def _write_sample(output, tid, track_id, slot, candidate):
    sha = hashlib.sha256(candidate.jpeg).hexdigest()
    relative = f"tracklets/{tid}/crops/{sha}/{slot}.jpg"
    write_image_bytes(output / "identity" / relative, candidate.jpeg, sha)
    return EvidenceSample(
        sample_id=f"crp_{tid}_{slot}_f{candidate.frame_id}", tracklet_id=tid,
        frame_id=candidate.frame_id, timestamp_seconds=candidate.timestamp,
        timestamp_source=candidate.timestamp_source, bbox=candidate.bbox, src_det_idx=candidate.det_idx,
        source_track_id=track_id, crop_relative_path=relative, crop_sha256=sha,
        file_size_bytes=len(candidate.jpeg), crop_width=candidate.width, crop_height=candidate.height,
        stored_width=candidate.stored_width, stored_height=candidate.stored_height,
        detector_confidence=candidate.confidence, bbox_height=candidate.bbox_height,
        sharpness_measure=candidate.sharpness, visibility_mask_status=candidate.visibility, slot=slot,
        selection_reason="APPEARANCE_DIVERSITY" if slot.startswith("extra") else "TEMPORAL_REGION",
    )


def _review_metadata(manifest, track):
    return [{
        **sample.model_dump(mode="json"), "schema_version": CROP_SCHEMA_VERSION,
        "match_id": manifest.match_id, "job_id": manifest.job_id,
        "crop_id": sample.sample_id, "original_track_id": sample.source_track_id,
        "relative_path": sample.crop_relative_path, "video_timestamp_s": sample.timestamp_seconds,
        "original_bbox": dict(zip(("x1", "y1", "x2", "y2"), sample.bbox)),
        "source_video_sha256": manifest.sources.source_video_sha256, "extraction_status": "ok",
    } for sample in track.samples]


def update_tracklet_crop_metadata(output, manifest):
    path = output / "identity" / "tracklets_index.json"
    if not path.is_file():
        return
    index = json.loads(path.read_text(encoding="utf-8"))
    by_id = {track.tracklet_id: track for track in manifest.tracklets}
    for item in index["tracklets"]:
        track = by_id[item["tracklet_id"]]
        item["crops"] = _review_metadata(manifest, track)
        item["evidence_status"] = track.evidence_status
        summary = output / "identity" / "tracklets" / track.tracklet_id / "summary.json"
        if summary.is_file():
            atomic_write(summary, json.dumps(item, indent=2).encode())
    index["crops_extracted_count"] = manifest.crop_count
    index["crops_failed_count"] = sum(manifest.rejected_observation_counts.get(reason, 0) for reason in (
        "FRAME_DECODE_FAILED", "JPEG_ENCODE_FAILED", "JPEG_WRITE_FAILED",
    ))
    atomic_write(path, json.dumps(index, indent=2).encode())


def extract_tracklet_crops(match_id, job_id, *, max_crops_per_track=5, preview_max_dim=None,
                           policy=None, store=None):
    """Replace the existing early/middle/late gallery with traceable evidence samples."""
    started = perf_counter()
    store = store or get_local_store()
    sources = read_job_sources(store, match_id, job_id)
    output = store.get_job_output_dir(match_id, job_id)
    configuration = store.get_job(job_id, match_id=match_id).get("configuration_snapshot") or {}
    policy = policy or EvidencePolicy(
        max_crops_per_track=max_crops_per_track, preview_max_dim=preview_max_dim,
        min_bbox_height=configuration.get("min_crop_height") or REID_MIN_BBOX_H,
        min_sharpness=REID_CROP_GATE_BLUR_VAR_MIN,
    )
    rows = pd.read_parquet(output / STAGE9, columns=[
        "track_id", "frame_id", "src_det_idx", "is_synthetic", "conf", "x1", "y1", "x2", "y2",
    ])
    if rows.duplicated(["track_id", "frame_id"]).any():
        raise StorageValidationError("DUPLICATE_TRACK_FRAME_CONFLICT in evidence source")
    capture = cv2.VideoCapture(str(store.get_match_video_abs_path(match_id)))
    tracks = []
    total_examined = 0
    image_seconds = 0.0
    try:
        if not capture.isOpened():
            raise StorageValidationError("Could not open source video for tracklet evidence.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        plans, keys = _plan_tracks(rows, policy, int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                   int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        verified = sources.feature_provenance_status == "VERIFIED"
        features, valid_keys = (_feature_rows(output / STAGE2B, keys, policy.candidates_per_region)
                                if verified else ({}, set()))
        for track_id, (genuine, observations, rejected) in plans.items():
            if not verified:
                count = sum(map(len, observations))
                if count:
                    rejected["FEATURE_PROVENANCE_" + sources.feature_provenance_status] += count
                observations = []
            shortlist = _shortlist(observations, features, valid_keys, policy.candidates_per_region, rejected)
            total_examined += len(shortlist)
            eligible = []
            for candidate in sorted(shortlist, key=lambda item: item.frame_id):
                before = perf_counter()
                frame = _read_frame(capture, candidate.frame_id)
                reason = "FRAME_DECODE_FAILED" if frame is None else _evaluate_crop(candidate, frame, capture, fps, policy)
                del frame
                image_seconds += perf_counter() - before
                if reason:
                    rejected[reason] += 1
                else:
                    eligible.append(candidate)
            samples = []
            tid = make_tracklet_id(track_id)
            for slot, candidate in _select(eligible, policy, rejected):
                before = perf_counter()
                try:
                    samples.append(_write_sample(output, tid, track_id, slot, candidate))
                except OSError:
                    rejected["JPEG_WRITE_FAILED"] += 1
                image_seconds += perf_counter() - before
            status = "READY" if samples else "NO_ELIGIBLE_OBSERVATIONS" if genuine else "NO_GENUINE_OBSERVATIONS"
            tracks.append(TrackletEvidence(tracklet_id=tid, source_track_id=track_id, evidence_status=status,
                                          crop_count=len(samples), samples=samples, rejected_observation_counts=dict(rejected)))
    finally:
        capture.release()
    if read_job_sources(store, match_id, job_id) != sources:
        raise StorageConflictError("Evidence sources changed during extraction.")
    totals = Counter()
    for track in tracks:
        totals.update(track.rejected_observation_counts)
    manifest = EvidenceManifest(
        match_id=match_id, job_id=job_id, sources=sources, policy=policy, tracklets=tracks,
        tracklet_count=len(tracks), crop_count=sum(track.crop_count for track in tracks),
        candidates_examined=total_examined, extraction_seconds=image_seconds,
        sampling_seconds=perf_counter() - started,
        crop_size_bytes=sum(sample.file_size_bytes for track in tracks for sample in track.samples),
        rejected_observation_counts=dict(totals),
    )
    manifest_path = output / EVIDENCE_MANIFEST
    data = manifest.model_dump_json(indent=2).encode()
    contacts = write_contact_sheets(output, manifest, hashlib.sha256(data).hexdigest())
    atomic_write(manifest_path, data)
    update_tracklet_crop_metadata(output, manifest)
    return {"match_id": match_id, "job_id": job_id, "tracklets_processed": len(tracks),
            "crops_extracted": manifest.crop_count, "crops_failed": sum(totals.get(reason, 0) for reason in (
                "FRAME_DECODE_FAILED", "JPEG_ENCODE_FAILED", "JPEG_WRITE_FAILED",
            )), "evidence_manifest": EVIDENCE_MANIFEST, "candidates_examined": total_examined,
            "crop_size_bytes": manifest.crop_size_bytes, "sampling_seconds": manifest.sampling_seconds,
            "extraction_seconds": manifest.extraction_seconds, "contact_pages": contacts.total_pages,
            "contact_size_bytes": contacts.image_size_bytes, "rejected_observation_counts": dict(totals)}

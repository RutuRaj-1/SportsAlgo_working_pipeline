"""Render paginated evidence previews using local tracklet and frame IDs."""

import hashlib
from time import perf_counter

import cv2
import numpy as np

from src.pipeline.image_artifacts import atomic_write, encode_jpeg, write_image_bytes

from .evidence_contracts import ContactManifest, ContactPage, contact_manifest_path
from .evidence_provenance import artifact_hash


def _label(canvas, label, x, y, scale=0.39):
    cv2.putText(canvas, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 240, 240), 1, cv2.LINE_AA)


def write_contact_sheets(output, evidence, manifest_hash):
    start = perf_counter()
    pages = []
    per_page = evidence.policy.tracklets_per_contact_sheet
    columns, block_w, block_h = 4, 456, 142
    for offset in range(0, len(evidence.tracklets), per_page):
        tracks = evidence.tracklets[offset:offset + per_page]
        canvas = np.full(((len(tracks) + columns - 1) // columns * block_h,
                          min(columns, len(tracks)) * block_w, 3), 32, dtype=np.uint8)
        missing = []
        for index, track in enumerate(tracks):
            row, column = divmod(index, columns)
            x, y = column * block_w, row * block_h
            cv2.rectangle(canvas, (x + 2, y + 2), (x + block_w - 3, y + block_h - 3), (58, 58, 58), 1)
            _label(canvas, f"{track.tracklet_id}   {track.evidence_status}", x + 8, y + 17)
            for number, sample in enumerate(track.samples):
                left = x + 9 + number * 89
                path = output / "identity" / sample.crop_relative_path
                image = cv2.imread(str(path)) if artifact_hash(path) == sample.crop_sha256 else None
                if image is None:
                    missing.append(sample.sample_id)
                    _label(canvas, "MISSING", left, y + 66)
                else:
                    height, width = image.shape[:2]
                    scale = min(82 / width, 83 / height, 1)
                    thumb = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                                       interpolation=cv2.INTER_AREA)
                    th, tw = thumb.shape[:2]
                    canvas[y + 22:y + 22 + th, left:left + tw] = thumb
                _label(canvas, f"f{sample.frame_id} | PASS", left, y + 117, 0.35)
                flag = {"AVAILABLE": "MASK AVAILABLE", "ALL_ZERO_UNAVAILABLE": "MASK ALL ZERO",
                        "INVALID_UNAVAILABLE": "MASK INVALID"}[sample.visibility_mask_status]
                _label(canvas, flag, left, y + 132, 0.31)
        number = len(pages) + 1
        data = encode_jpeg(canvas, 85)
        sha = hashlib.sha256(data).hexdigest()
        relative = f"tracklet_contact_sheets/{sha}/page_{number:04d}.jpg"
        write_image_bytes(output / "identity" / relative, data, sha)
        pages.append(ContactPage(page_number=number, relative_path=relative, sha256=sha, file_size_bytes=len(data),
                                 tracklet_ids=[track.tracklet_id for track in tracks], missing_sample_ids=missing))
    manifest = ContactManifest(
        match_id=evidence.match_id, job_id=evidence.job_id, evidence_manifest_sha256=manifest_hash,
        tracklets_per_page=per_page, tracklet_count=evidence.tracklet_count, total_pages=len(pages),
        image_size_bytes=sum(page.file_size_bytes for page in pages), generation_seconds=perf_counter() - start,
        pages=pages,
    )
    atomic_write(output / contact_manifest_path(manifest_hash), manifest.model_dump_json(indent=2).encode())
    return manifest

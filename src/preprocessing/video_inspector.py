"""Bounded deterministic video integrity verification, frame sampling, and contact sheet builder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from src.storage.local_store import LocalStorageService
from src.storage.schemas import VideoMetadata

from .input_schemas import (
    FindingSeverity,
    SampledFrameInspection,
    SamplingConfig,
    ValidationFinding,
    VideoAnalysisResult,
)


def _decode_fourcc(fourcc_val: float) -> Optional[str]:
    val = int(fourcc_val or 0)
    if val <= 0:
        return None
    chars = "".join([chr((val >> (8 * i)) & 0xFF) for i in range(4)])
    cleaned = "".join(c for c in chars if 32 <= ord(c) < 127).strip()
    return cleaned or None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _select_sample_indices(frame_count: int, max_samples: int) -> List[int]:
    """Deterministic representative frame selection covering start, early, middle, late, end."""
    if frame_count <= 0:
        return [0]
    if frame_count <= max_samples:
        return list(range(frame_count))
    indices = np.linspace(0, frame_count - 1, num=max_samples, dtype=int)
    # Preserve order while deduplicating any rounding repeats
    seen = set()
    ordered: List[int] = []
    for idx in indices.tolist():
        if idx not in seen:
            seen.add(idx)
            ordered.append(idx)
    return ordered


def _build_contact_sheet(
    thumbnails: List[tuple[int, Optional[float], np.ndarray]],
    dest_path: Path,
) -> Optional[str]:
    if not thumbnails:
        return None

    cell_w = 320
    cell_h = 180
    cols = min(4, len(thumbnails))
    rows = (len(thumbnails) + cols - 1) // cols

    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    canvas[:] = (15, 23, 42)

    for slot, (frame_idx, ts_s, thumb) in enumerate(thumbnails):
        r = slot // cols
        c = slot % cols
        resized = cv2.resize(thumb, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        label = f"F{frame_idx}" + (f" ({ts_s:.2f}s)" if ts_s is not None else "")
        cv2.rectangle(resized, (0, 0), (cell_w, 24), (8, 13, 22), -1)
        cv2.putText(
            resized,
            label,
            (8, 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (16, 185, 129),
            1,
            cv2.LINE_AA,
        )
        y0, y1 = r * cell_h, (r + 1) * cell_h
        x0, x1 = c * cell_w, (c + 1) * cell_w
        canvas[y0:y1, x0:x1] = resized

    cv2.imwrite(str(dest_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "contact_sheet.jpg"


def inspect_video(
    store: LocalStorageService,
    match_id: str,
    video_meta: Optional[VideoMetadata],
    run_dir: Path,
    sampling_config: Optional[SamplingConfig] = None,
) -> VideoAnalysisResult:
    """
    Resolve active match video via LocalStorageService, verify container/codec/decode,
    sample bounded representative frames, write previews & contact sheet, and release resources.
    """
    cfg = sampling_config or SamplingConfig()
    sampled_dir = run_dir / "sampled_frames"
    sampled_dir.mkdir(parents=True, exist_ok=True)

    if video_meta is None:
        return VideoAnalysisResult(
            match_id=match_id,
            video_present=False,
            file_exists=False,
            readable=False,
            probing_status="missing_video",
            sampling_config=cfg,
            findings=[
                ValidationFinding(
                    code="VIDEO_NOT_UPLOADED",
                    severity=FindingSeverity.BLOCKING,
                    category="video",
                    message="No active match video is registered in input/video/video_metadata.json.",
                    blocks_video_processing=True,
                    recommended_action="Upload a match video before starting computer vision processing.",
                )
            ],
        )

    try:
        video_path = store.safe_resolve(video_meta.relative_path)
    except Exception as exc:
        return VideoAnalysisResult(
            match_id=match_id,
            video_present=True,
            file_exists=False,
            readable=False,
            original_filename=video_meta.original_filename,
            stored_filename=video_meta.stored_filename,
            relative_path=video_meta.relative_path,
            probing_status="path_error",
            probing_error=str(exc),
            sampling_config=cfg,
            findings=[
                ValidationFinding(
                    code="VIDEO_PATH_UNSAFE",
                    severity=FindingSeverity.BLOCKING,
                    category="video",
                    message=f"Active video path could not be resolved safely: {exc}",
                    blocks_video_processing=True,
                )
            ],
        )

    if not video_path.is_file():
        return VideoAnalysisResult(
            match_id=match_id,
            video_present=True,
            file_exists=False,
            readable=False,
            original_filename=video_meta.original_filename,
            stored_filename=video_meta.stored_filename,
            relative_path=video_meta.relative_path,
            sha256=video_meta.sha256,
            probing_status="file_missing",
            sampling_config=cfg,
            findings=[
                ValidationFinding(
                    code="VIDEO_FILE_MISSING",
                    severity=FindingSeverity.BLOCKING,
                    category="video",
                    message=f"Active video file '{video_meta.relative_path}' is missing on disk.",
                    blocks_video_processing=True,
                    recommended_action="Re-upload the match video file.",
                )
            ],
        )

    actual_size = video_path.stat().st_size
    actual_sha = _sha256_file(video_path) if actual_size > 0 else None
    container = video_path.suffix.lower().lstrip(".") or None

    cap: Optional[cv2.VideoCapture] = None
    codec_fourcc: Optional[str] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[float] = None
    duration_s: Optional[float] = None
    probing_error: Optional[str] = None
    probing_status = "failed"
    readable = False

    sampled_frames: List[SampledFrameInspection] = []
    thumbnails: List[tuple[int, Optional[float], np.ndarray]] = []
    quality_warnings: List[str] = []
    findings: List[ValidationFinding] = []

    try:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            probing_error = "OpenCV VideoCapture could not open video container."
        else:
            raw_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            codec_fourcc = _decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

            frame_count = raw_frames if raw_frames > 0 else None
            fps = round(raw_fps, 4) if raw_fps > 0 else None
            width = raw_w if raw_w > 0 else None
            height = raw_h if raw_h > 0 else None
            if width and height:
                aspect_ratio = round(width / height, 3)
            if frame_count and fps:
                duration_s = round(frame_count / fps, 2)

            target_indices = _select_sample_indices(raw_frames, cfg.max_sampled_frames)

            for idx in target_indices:
                if raw_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue

                fh_h, fh_w = frame.shape[:2]
                if width is None:
                    width, height = fh_w, fh_h
                    aspect_ratio = round(fh_w / max(fh_h, 1), 3)

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                brightness = round(float(np.mean(gray)), 2)
                sharpness = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

                exp_warn: Optional[str] = None
                if brightness < 35.0:
                    exp_warn = f"Dark/underexposed frame (mean brightness {brightness}/255)"
                elif brightness > 225.0:
                    exp_warn = f"Overexposed/bright frame (mean brightness {brightness}/255)"

                blur_warn: Optional[str] = None
                if sharpness < 35.0:
                    blur_warn = f"Low sharpness indicator (Laplacian variance {sharpness})"

                ts_s = round(idx / fps, 3) if fps else None

                # Downscale thumbnail immediately for bounded memory
                scale = min(1.0, cfg.max_preview_width / max(fh_w, 1))
                thumb = (
                    cv2.resize(
                        frame,
                        (max(1, int(fh_w * scale)), max(1, int(fh_h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                    if scale < 1.0
                    else frame.copy()
                )
                del frame, gray

                rel_preview = f"sampled_frames/frame_{idx:06d}.jpg"
                cv2.imwrite(
                    str(sampled_dir / f"frame_{idx:06d}.jpg"),
                    thumb,
                    [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality],
                )
                thumbnails.append((idx, ts_s, thumb))

                sampled_frames.append(
                    SampledFrameInspection(
                        frame_index=idx,
                        timestamp_s=ts_s,
                        width=fh_w,
                        height=fh_h,
                        sharpness_laplacian_var=sharpness,
                        mean_brightness=brightness,
                        exposure_warning=exp_warn,
                        blur_warning=blur_warn,
                        decode_status="ok",
                        preview_relative_path=rel_preview,
                    )
                )

            if len(sampled_frames) > 0:
                readable = True
                probing_status = (
                    "verified"
                    if (fps is not None and width is not None and height is not None)
                    else "partial_metadata"
                )
            else:
                probing_error = "Container opened, but zero frames could be decoded."
    except Exception as exc:
        probing_error = str(exc)
    finally:
        if cap is not None:
            cap.release()

    contact_sheet_rel = (
        _build_contact_sheet(thumbnails, run_dir / "contact_sheet.jpg")
        if thumbnails
        else None
    )

    if not readable:
        findings.append(
            ValidationFinding(
                code="VIDEO_UNREADABLE_OR_CORRUPT",
                severity=FindingSeverity.BLOCKING,
                category="video",
                message=probing_error or "Uploaded video could not decode any readable frames.",
                blocks_video_processing=True,
                recommended_action="Verify video encoding (H.264/MP4 recommended) and upload a valid video file.",
            )
        )
    else:
        if fps is None:
            quality_warnings.append("Video FPS could not be reliably probed from container header.")
        if frame_count is None:
            quality_warnings.append("Total frame count unavailable from container header.")
        if height is not None and height < 480:
            quality_warnings.append(
                f"Low video height ({height}px) may reduce far-field crop resolution (<96px gate)."
            )
        dark_frames = sum(1 for sf in sampled_frames if sf.exposure_warning)
        blur_frames = sum(1 for sf in sampled_frames if sf.blur_warning)
        if dark_frames > 0:
            quality_warnings.append(
                f"{dark_frames} of {len(sampled_frames)} sampled frame(s) triggered exposure warnings."
            )
        if blur_frames > 0:
            quality_warnings.append(
                f"{blur_frames} of {len(sampled_frames)} sampled frame(s) triggered low-sharpness warnings."
            )
        for qw in quality_warnings:
            findings.append(
                ValidationFinding(
                    code="VIDEO_QUALITY_NOTICE",
                    severity=FindingSeverity.WARNING,
                    category="video",
                    message=qw,
                    blocks_video_processing=False,
                )
            )

    if actual_sha and video_meta.sha256 and actual_sha != video_meta.sha256:
        findings.append(
            ValidationFinding(
                code="VIDEO_CHECKSUM_MISMATCH",
                severity=FindingSeverity.BLOCKING,
                category="video",
                message="Video SHA-256 on disk does not match stored video_metadata.json checksum.",
                blocks_video_processing=True,
            )
        )
        readable = False

    return VideoAnalysisResult(
        match_id=match_id,
        video_present=True,
        file_exists=True,
        readable=readable,
        original_filename=video_meta.original_filename,
        stored_filename=video_meta.stored_filename,
        relative_path=video_meta.relative_path,
        container_format=container,
        codec_fourcc=codec_fourcc,
        file_size_bytes=actual_size,
        sha256=actual_sha,
        fps=fps,
        frame_count=frame_count,
        duration_s=duration_s,
        width=width,
        height=height,
        aspect_ratio=aspect_ratio,
        probing_status=probing_status,
        probing_error=probing_error,
        decode_verified_count=len(sampled_frames),
        sampled_frame_count=len(sampled_frames),
        sampling_config=cfg,
        sampled_frames=sampled_frames,
        contact_sheet_relative_path=contact_sheet_rel,
        quality_warnings=quality_warnings,
        findings=findings,
    )

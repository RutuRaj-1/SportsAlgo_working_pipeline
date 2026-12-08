"""Reference image inspection, preview generation, and image-level quality metrics."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from src.storage.local_store import LocalStorageService
from src.storage.schemas import MatchManifest, ReferenceAssetRecord, ReferenceManifest

from .input_schemas import (
    AssetIntegrityReport,
    FindingSeverity,
    ReferenceAnalysisResult,
    ReferenceItemInspection,
    ValidationFinding,
)


def _detect_magic_format(data: bytes) -> Optional[str]:
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def _expected_format_for_ext(ext: str) -> Optional[str]:
    low = ext.lower()
    if low in {".jpg", ".jpeg"}:
        return "JPEG"
    if low == ".png":
        return "PNG"
    if low == ".webp":
        return "WEBP"
    return None


def _classify_group(asset: ReferenceAssetRecord, match: MatchManifest) -> str:
    cat = asset.category or ""
    if "bib" in cat.lower():
        return "bibs"
    if cat in {"Jersey front photographs", "Jersey back photographs", "Shorts and kit photographs"}:
        return "kits"
    if cat in {"Individual player photographs", "Face close-ups"}:
        return "players"
    if cat == "Team group photographs":
        if asset.team and asset.team == match.team_a:
            return "team_a"
        if asset.team and asset.team == match.team_b:
            return "team_b"
        return "kits"
    return "other"


def inspect_references(
    store: LocalStorageService,
    match: MatchManifest,
    ref_manifest: ReferenceManifest,
    integrity: AssetIntegrityReport,
    run_dir: Path,
) -> ReferenceAnalysisResult:
    """
    Analyze all uploaded reference images for existence, readability, dimensions,
    format, image-level brightness/sharpness, whole-image RGB mean, and metadata gaps.
    """
    previews_dir = run_dir / "reference_previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    dup_lookup: Dict[str, List[str]] = {}
    for dg in integrity.duplicate_groups:
        for aid in dg.asset_ids:
            dup_lookup[aid] = [other for other in dg.asset_ids if other != aid]

    counts_by_group: Dict[str, int] = {
        "team_a": 0,
        "team_b": 0,
        "kits": 0,
        "bibs": 0,
        "players": 0,
        "other": 0,
    }
    counts_by_category: Dict[str, int] = {}
    counts_by_team: Dict[str, int] = {}

    items: List[ReferenceItemInspection] = []
    findings: List[ValidationFinding] = []
    readable_count = 0
    invalid_or_missing_count = 0

    for asset in ref_manifest.assets:
        norm_group = _classify_group(asset, match)
        counts_by_group[norm_group] = counts_by_group.get(norm_group, 0) + 1
        counts_by_category[asset.category] = counts_by_category.get(asset.category, 0) + 1
        team_key = asset.team or "Unassigned"
        counts_by_team[team_key] = counts_by_team.get(team_key, 0) + 1

        metadata_warnings: List[str] = []
        quality_warnings: List[str] = []

        if not asset.team or asset.team == "Unassigned":
            metadata_warnings.append("No team association provided.")
        if not (asset.description or "").strip():
            metadata_warnings.append("No operator description provided.")
        if asset.category in {"Individual player photographs", "Face close-ups"} and not (asset.player_name or "").strip():
            metadata_warnings.append("Individual player photograph missing player name.")
        if (asset.jersey_number or "").strip() and not (asset.player_name or "").strip():
            metadata_warnings.append(f"Jersey #{asset.jersey_number} provided without player name.")

        try:
            ref_path = store.safe_resolve(asset.relative_path)
        except Exception as exc:
            invalid_or_missing_count += 1
            findings.append(
                ValidationFinding(
                    code="REFERENCE_PATH_ERROR",
                    severity=FindingSeverity.WARNING,
                    category="reference_integrity",
                    asset_id=asset.asset_id,
                    message=f"Reference asset '{asset.original_filename}' path resolution failed: {exc}",
                )
            )
            items.append(
                ReferenceItemInspection(
                    asset_id=asset.asset_id,
                    original_filename=asset.original_filename,
                    relative_path=asset.relative_path,
                    category=asset.category,
                    bucket=asset.bucket,
                    normalized_group=norm_group,
                    team=asset.team,
                    player_name=asset.player_name,
                    jersey_number=asset.jersey_number,
                    description=asset.description,
                    tags=asset.tags,
                    file_exists=False,
                    readable=False,
                    file_size_bytes=asset.file_size_bytes,
                    sha256=asset.sha256,
                    metadata_warnings=metadata_warnings,
                    quality_warnings=["Unsafe or unresolvable file path."],
                    integrity_status="invalid",
                )
            )
            continue

        if not ref_path.is_file():
            invalid_or_missing_count += 1
            findings.append(
                ValidationFinding(
                    code="REFERENCE_MISSING_FILE",
                    severity=FindingSeverity.WARNING,
                    category="reference_integrity",
                    asset_id=asset.asset_id,
                    message=f"Reference file missing on disk: {asset.original_filename} ({asset.asset_id}).",
                    recommended_action="Re-upload or remove the missing reference record.",
                )
            )
            items.append(
                ReferenceItemInspection(
                    asset_id=asset.asset_id,
                    original_filename=asset.original_filename,
                    relative_path=asset.relative_path,
                    category=asset.category,
                    bucket=asset.bucket,
                    normalized_group=norm_group,
                    team=asset.team,
                    player_name=asset.player_name,
                    jersey_number=asset.jersey_number,
                    description=asset.description,
                    tags=asset.tags,
                    file_exists=False,
                    readable=False,
                    file_size_bytes=asset.file_size_bytes,
                    sha256=asset.sha256,
                    metadata_warnings=metadata_warnings,
                    quality_warnings=["Missing file on disk."],
                    integrity_status="missing",
                )
            )
            continue

        raw_bytes = ref_path.read_bytes()
        actual_size = len(raw_bytes)
        actual_sha = hashlib.sha256(raw_bytes).hexdigest() if actual_size > 0 else None
        magic_fmt = _detect_magic_format(raw_bytes)
        ext_expected = _expected_format_for_ext(Path(asset.original_filename).suffix)

        if magic_fmt and ext_expected and magic_fmt != ext_expected:
            quality_warnings.append(
                f"Filename extension ({Path(asset.original_filename).suffix}) does not match file signature ({magic_fmt})."
            )
            findings.append(
                ValidationFinding(
                    code="REFERENCE_EXTENSION_MISMATCH",
                    severity=FindingSeverity.WARNING,
                    category="reference_integrity",
                    asset_id=asset.asset_id,
                    message=f"'{asset.original_filename}' has extension {Path(asset.original_filename).suffix} but {magic_fmt} content.",
                )
            )

        arr = np.frombuffer(raw_bytes, dtype=np.uint8) if actual_size > 0 else np.empty(0, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR) if arr.size > 0 else None

        if img is None or img.size == 0:
            invalid_or_missing_count += 1
            quality_warnings.append("Image bytes could not be decoded cleanly.")
            findings.append(
                ValidationFinding(
                    code="REFERENCE_CORRUPT_IMAGE",
                    severity=FindingSeverity.WARNING,
                    category="reference_integrity",
                    asset_id=asset.asset_id,
                    message=f"Reference image '{asset.original_filename}' ({asset.asset_id}) is corrupt or unreadable.",
                    recommended_action="Replace or remove the corrupted reference image.",
                )
            )
            items.append(
                ReferenceItemInspection(
                    asset_id=asset.asset_id,
                    original_filename=asset.original_filename,
                    relative_path=asset.relative_path,
                    category=asset.category,
                    bucket=asset.bucket,
                    normalized_group=norm_group,
                    team=asset.team,
                    player_name=asset.player_name,
                    jersey_number=asset.jersey_number,
                    description=asset.description,
                    tags=asset.tags,
                    file_exists=True,
                    readable=False,
                    image_format=magic_fmt,
                    mime_type=asset.mime_type,
                    file_size_bytes=actual_size,
                    sha256=actual_sha,
                    metadata_warnings=metadata_warnings,
                    quality_warnings=quality_warnings,
                    integrity_status="corrupt",
                )
            )
            continue

        readable_count += 1
        h, w = img.shape[:2]
        aspect_ratio = round(w / max(h, 1), 3)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        brightness = round(float(np.mean(gray)), 2)
        contrast = round(float(np.std(gray)), 2)
        lap_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)

        # BGR -> RGB whole-image average (explicitly non-clothing)
        rgb_mean = [int(round(v)) for v in cv2.mean(img)[:3][::-1]]

        if brightness < 35.0:
            exposure_flag = "underexposed"
            quality_warnings.append(f"Low mean image brightness ({brightness}/255).")
        elif brightness > 225.0:
            exposure_flag = "overexposed"
            quality_warnings.append(f"High mean image brightness ({brightness}/255).")
        else:
            exposure_flag = "normal"

        if lap_var < 35.0:
            sharpness_flag = "low_sharpness"
            quality_warnings.append(f"Low Laplacian sharpness indicator ({lap_var}).")
        else:
            sharpness_flag = "acceptable"

        if w < 128 or h < 128:
            quality_warnings.append(f"Low resolution image ({w}x{h}px) may limit fine visual inspection.")

        # Normalized preview JPEG (never altering original reference file)
        preview_rel = f"reference_previews/{asset.asset_id}_preview.jpg"
        preview_path = previews_dir / f"{asset.asset_id}_preview.jpg"
        max_dim = 480
        scale = min(1.0, max_dim / max(w, h))
        preview_img = (
            cv2.resize(img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            if scale < 1.0
            else img
        )
        cv2.imwrite(str(preview_path), preview_img, [cv2.IMWRITE_JPEG_QUALITY, 85])

        dup_ids = dup_lookup.get(asset.asset_id, [])
        if dup_ids:
            quality_warnings.append(f"Identical image bytes shared with asset(s): {', '.join(dup_ids)}.")

        integrity_status = (
            "extension_mismatch"
            if (magic_fmt and ext_expected and magic_fmt != ext_expected)
            else ("duplicate" if dup_ids else "valid")
        )

        items.append(
            ReferenceItemInspection(
                asset_id=asset.asset_id,
                original_filename=asset.original_filename,
                relative_path=asset.relative_path,
                preview_relative_path=preview_rel,
                category=asset.category,
                bucket=asset.bucket,
                normalized_group=norm_group,
                team=asset.team,
                player_name=asset.player_name,
                jersey_number=asset.jersey_number,
                description=asset.description,
                tags=asset.tags,
                file_exists=True,
                readable=True,
                width=w,
                height=h,
                aspect_ratio=aspect_ratio,
                image_format=magic_fmt or ext_expected,
                mime_type=asset.mime_type,
                file_size_bytes=actual_size,
                sha256=actual_sha,
                mean_brightness=brightness,
                contrast_std=contrast,
                sharpness_laplacian_var=lap_var,
                exposure_flag=exposure_flag,
                sharpness_flag=sharpness_flag,
                image_level_rgb_mean=rgb_mean,
                duplicate_of_asset_ids=dup_ids,
                metadata_warnings=metadata_warnings,
                quality_warnings=quality_warnings,
                integrity_status=integrity_status,
            )
        )

    for dg in integrity.duplicate_groups:
        findings.append(
            ValidationFinding(
                code="DUPLICATE_REFERENCE_FILES",
                severity=FindingSeverity.WARNING,
                category="reference_integrity",
                message=f"Duplicate image content detected across {', '.join(dg.original_filenames)} ({', '.join(dg.asset_ids)}).",
                recommended_action="Review duplicate photographs and keep only intentionally distinct references.",
            )
        )

    return ReferenceAnalysisResult(
        match_id=match.match_id,
        total_references=len(ref_manifest.assets),
        readable_references=readable_count,
        invalid_or_missing_references=invalid_or_missing_count,
        counts_by_group=counts_by_group,
        counts_by_category=counts_by_category,
        counts_by_team=counts_by_team,
        duplicate_groups=integrity.duplicate_groups,
        items=items,
        findings=findings,
    )

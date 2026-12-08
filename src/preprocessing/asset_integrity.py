"""Asset integrity checks across video and reference manifests."""

from __future__ import annotations

import datetime
import hashlib
from pathlib import Path
from typing import Dict, List

from src.storage.local_store import LocalStorageService
from src.storage.schemas import ReferenceManifest, VideoMetadata

from .input_schemas import (
    AssetIntegrityIssue,
    AssetIntegrityReport,
    DuplicateGroup,
    FindingSeverity,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def check_asset_integrity(
    store: LocalStorageService,
    match_id: str,
    video_meta: VideoMetadata | None,
    ref_manifest: ReferenceManifest,
) -> AssetIntegrityReport:
    """Inspect physical file existence, size, and SHA-256 integrity without modifying originals."""
    issues: List[AssetIntegrityIssue] = []
    video_ok = False

    if video_meta is None:
        issues.append(
            AssetIntegrityIssue(
                issue_type="VIDEO_MISSING",
                severity=FindingSeverity.BLOCKING,
                asset_kind="video",
                message="No match video has been uploaded yet.",
            )
        )
    else:
        try:
            video_path = store.safe_resolve(video_meta.relative_path)
            if not video_path.is_file():
                issues.append(
                    AssetIntegrityIssue(
                        issue_type="VIDEO_FILE_NOT_FOUND",
                        severity=FindingSeverity.BLOCKING,
                        asset_kind="video",
                        relative_path=video_meta.relative_path,
                        message=f"Video file referenced by metadata is missing on disk: {video_meta.relative_path}",
                    )
                )
            elif video_path.stat().st_size == 0:
                issues.append(
                    AssetIntegrityIssue(
                        issue_type="VIDEO_EMPTY_FILE",
                        severity=FindingSeverity.BLOCKING,
                        asset_kind="video",
                        relative_path=video_meta.relative_path,
                        message="Video file exists on disk but has zero bytes.",
                    )
                )
            else:
                actual_sha = _sha256_file(video_path)
                if video_meta.sha256 and actual_sha != video_meta.sha256:
                    issues.append(
                        AssetIntegrityIssue(
                            issue_type="VIDEO_CHECKSUM_MISMATCH",
                            severity=FindingSeverity.BLOCKING,
                            asset_kind="video",
                            relative_path=video_meta.relative_path,
                            message="Active match video SHA-256 checksum does not match video_metadata.json.",
                        )
                    )
                else:
                    video_ok = True
        except Exception as exc:
            issues.append(
                AssetIntegrityIssue(
                    issue_type="VIDEO_PATH_INVALID",
                    severity=FindingSeverity.BLOCKING,
                    asset_kind="video",
                    relative_path=video_meta.relative_path if video_meta else None,
                    message=f"Failed resolving active match video: {exc}",
                )
            )

    missing_count = 0
    corrupt_count = 0
    valid_refs = 0
    by_sha: Dict[str, List[tuple[str, str]]] = {}

    for asset in ref_manifest.assets:
        try:
            ref_path = store.safe_resolve(asset.relative_path)
        except Exception as exc:
            corrupt_count += 1
            issues.append(
                AssetIntegrityIssue(
                    issue_type="REFERENCE_PATH_INVALID",
                    severity=FindingSeverity.WARNING,
                    asset_kind="reference_image",
                    asset_id=asset.asset_id,
                    relative_path=asset.relative_path,
                    message=f"Invalid reference asset path: {exc}",
                )
            )
            continue

        if not ref_path.is_file():
            missing_count += 1
            issues.append(
                AssetIntegrityIssue(
                    issue_type="REFERENCE_FILE_MISSING",
                    severity=FindingSeverity.WARNING,
                    asset_kind="reference_image",
                    asset_id=asset.asset_id,
                    relative_path=asset.relative_path,
                    message=f"Reference image '{asset.original_filename}' ({asset.asset_id}) is missing from storage.",
                )
            )
            continue

        data_size = ref_path.stat().st_size
        if data_size == 0:
            corrupt_count += 1
            issues.append(
                AssetIntegrityIssue(
                    issue_type="REFERENCE_EMPTY_FILE",
                    severity=FindingSeverity.WARNING,
                    asset_kind="reference_image",
                    asset_id=asset.asset_id,
                    relative_path=asset.relative_path,
                    message=f"Reference image '{asset.original_filename}' is empty (0 bytes).",
                )
            )
            continue

        actual_sha = _sha256_file(ref_path)
        if asset.sha256 and actual_sha != asset.sha256:
            corrupt_count += 1
            issues.append(
                AssetIntegrityIssue(
                    issue_type="REFERENCE_CHECKSUM_MISMATCH",
                    severity=FindingSeverity.WARNING,
                    asset_kind="reference_image",
                    asset_id=asset.asset_id,
                    relative_path=asset.relative_path,
                    message=f"Checksum mismatch for reference asset '{asset.original_filename}' ({asset.asset_id}).",
                )
            )
            continue

        valid_refs += 1
        by_sha.setdefault(actual_sha, []).append((asset.asset_id, asset.original_filename))

    dup_groups: List[DuplicateGroup] = []
    for sha, entries in by_sha.items():
        if len(entries) > 1:
            dup_groups.append(
                DuplicateGroup(
                    sha256=sha,
                    asset_ids=[e[0] for e in entries],
                    original_filenames=[e[1] for e in entries],
                )
            )

    return AssetIntegrityReport(
        checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        video_ok=video_ok,
        total_reference_assets=len(ref_manifest.assets),
        valid_reference_assets=valid_refs,
        missing_files_count=missing_count,
        corrupt_or_invalid_count=corrupt_count,
        duplicate_groups=dup_groups,
        issues=issues,
    )

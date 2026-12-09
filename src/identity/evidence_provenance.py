"""Verify job-bound source checksums without repeatedly hashing unchanged files."""

import json
from functools import lru_cache
from pathlib import Path

from src.pipeline.model_registry import compute_sha256
from src.storage.local_store import StorageConflictError

from .evidence_contracts import EvidenceSources

STAGE9 = "stage_9_final.parquet"
STAGE2B = "stage_2b_embeddings.parquet"


@lru_cache(maxsize=128)
def _hash_at_version(path: Path, version: tuple[int, ...]) -> str:
    return compute_sha256(path)


def artifact_hash(path: Path) -> str | None:
    try:
        stat = path.stat()
        return _hash_at_version(path, (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    except FileNotFoundError:
        return None


def read_job_sources(store, match_id: str, job_id: str, *,
                     allow_missing_legacy_video: bool = False) -> EvidenceSources | None:
    job = store.get_job(job_id, match_id=match_id)
    output = store.get_job_output_dir(match_id, job_id)
    manifest = store.get_job_output_manifest(match_id, job_id) or {}
    configuration = job.get("configuration_snapshot") or {}
    config_path = output / "effective_config.json"
    effective = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    if (
        manifest.get("match_id", match_id) != match_id or manifest.get("job_id", job_id) != job_id
        or effective.get("match_id", match_id) != match_id
    ):
        raise StorageConflictError("Pipeline provenance belongs to a different job or match.")

    metadata = store.get_video_metadata(match_id)
    video_path = store.get_match_video_abs_path(match_id)
    video_hash = artifact_hash(video_path) if video_path else None
    expected_video = {source["source_video_sha256"] for source in (manifest, effective, configuration)
                      if source.get("source_video_sha256")}
    legacy_index_only = allow_missing_legacy_video and not expected_video and not metadata and not video_hash
    if not legacy_index_only and (
        not video_hash or not metadata or metadata.sha256 != video_hash or expected_video - {video_hash}
    ):
        raise StorageConflictError("Source video no longer matches the tracking job.")

    stage_hashes = {name: artifact_hash(output / name) for name in (STAGE9, STAGE2B)}
    registered = {}
    for item in manifest.get("artifacts", []):
        name = item.get("relative_path")
        if name not in stage_hashes:
            continue
        digest = item.get("sha256")
        if name in registered or not digest or digest != stage_hashes[name]:
            raise StorageConflictError("A tracking artifact no longer matches its pipeline manifest.")
        registered[name] = digest
    if not stage_hashes[STAGE9]:
        raise StorageConflictError("Final tracking artifact is missing.")

    checkpoint_hashes = {source["reid_sha256"] for source in (manifest, effective, configuration)
                         if source.get("reid_sha256")}
    if len(checkpoint_hashes) > 1:
        raise StorageConflictError("Swin6 checkpoint provenance is inconsistent.")
    if legacy_index_only:
        return None
    checkpoint = manifest.get("reid_sha256")
    verified = (bool(expected_video) and manifest.get("match_id") == match_id and manifest.get("job_id") == job_id
                and STAGE9 in registered and STAGE2B in registered
                and isinstance(checkpoint, str) and len(checkpoint) == 64
                and all(char in "0123456789abcdef" for char in checkpoint))
    status = "VERIFIED" if verified else "UNVERIFIED" if stage_hashes[STAGE2B] else "NOT_PRODUCED"
    return EvidenceSources(source_video_sha256=video_hash, stage_9_sha256=stage_hashes[STAGE9],
                           stage_2b_sha256=stage_hashes[STAGE2B],
                           swin6_checkpoint_sha256=checkpoint if verified else None,
                           feature_provenance_status=status)

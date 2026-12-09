"""Job ownership, manifest validation and stale-source checks for evidence reads."""

from functools import lru_cache
import hashlib
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from src.pipeline.context_snapshots import CONTEXT_MANIFEST, ContextManifest
from src.storage import StorageConflictError, StorageNotFoundError, StorageValidationError

from .evidence_contracts import EVIDENCE_MANIFEST, ContactManifest, EvidenceManifest, contact_manifest_path
from .evidence_provenance import artifact_hash, read_job_sources


def output_directory(store, match_id, job_id):
    store.get_job(job_id, match_id=match_id)
    return store.safe_resolve(Path("matches") / match_id / "outputs" / job_id)


@lru_cache(maxsize=24)
def _parse_manifest(path, model, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise StorageConflictError("Evidence manifest changed during the request.")
    return model.model_validate_json(data)


def _read_manifest(output, relative, model, match_id, job_id, checksum=None):
    path = output / relative
    if not path.resolve().is_relative_to(output):
        raise StorageValidationError("Evidence manifest escapes the job output directory.")
    checksum = checksum or artifact_hash(path)
    if checksum is None:
        return None
    try:
        parsed = _parse_manifest(path, model, checksum)
    except ValidationError as exc:
        raise StorageConflictError("Stored evidence manifest is invalid.") from exc
    if parsed.match_id != match_id or parsed.job_id != job_id:
        raise StorageConflictError("Evidence manifest belongs to a different job.")
    return parsed


def load_evidence(store, match_id, job_id, kind):
    output = output_directory(store, match_id, job_id)
    if kind == "context":
        manifest = _read_manifest(output, CONTEXT_MANIFEST, ContextManifest, match_id, job_id)
        if manifest is None:
            return None, False
        pipeline = store.get_job_output_manifest(match_id, job_id) or {}
        registered = [item.get("sha256") for item in pipeline.get("artifacts", [])
                      if item.get("relative_path") == CONTEXT_MANIFEST]
        if registered and registered != [artifact_hash(output / CONTEXT_MANIFEST)]:
            raise StorageConflictError("Context manifest checksum does not match.")
        video = store.get_match_video_abs_path(match_id)
        metadata = store.get_video_metadata(match_id)
        stale = (not video or not metadata or metadata.sha256 != manifest.source_video_sha256
                 or artifact_hash(video) != manifest.source_video_sha256)
        return manifest, stale

    path = output / EVIDENCE_MANIFEST
    if not path.resolve().is_relative_to(output):
        raise StorageValidationError("Evidence manifest escapes the job output directory.")
    evidence_sha = artifact_hash(path)
    if evidence_sha is None:
        return None, False
    evidence = _read_manifest(output, EVIDENCE_MANIFEST, EvidenceManifest, match_id, job_id, evidence_sha)
    try:
        stale = read_job_sources(store, match_id, job_id) != evidence.sources
    except StorageConflictError:
        stale = True
    if kind == "samples":
        return evidence, stale

    contacts = _read_manifest(output, contact_manifest_path(evidence_sha), ContactManifest, match_id, job_id)
    if contacts is None:
        return None, False
    if contacts.evidence_manifest_sha256 != evidence_sha:
        raise StorageConflictError("Contact sheets do not match the current evidence manifest.")
    ids = [track.tracklet_id for track in evidence.tracklets]
    if [tid for page in contacts.pages for tid in page.tracklet_ids] != ids:
        raise StorageConflictError("Contact sheet tracklets do not match the evidence manifest.")
    return contacts, stale


def validate_image_path(relative):
    if (
        "\\" in relative or any(part in {"", ".", ".."} for part in relative.split("/"))
        or PurePosixPath(relative).suffix.lower() not in {".jpg", ".jpeg", ".png"}
    ):
        raise StorageValidationError("Invalid job image path.")


def managed_image(store, match_id, job_id, kind, relative):
    validate_image_path(relative)
    manifest, stale = load_evidence(store, match_id, job_id, kind)
    if manifest is None:
        raise StorageNotFoundError("Job evidence has not been initialized.")
    if stale:
        raise StorageConflictError("Job evidence is stale.")
    if kind == "context":
        indexed = {item.relative_path: item.sha256 for item in manifest.snapshots if item.relative_path}
    elif kind == "contacts":
        indexed = {f"identity/{page.relative_path}": page.sha256 for page in manifest.pages}
    else:
        indexed = {f"identity/{sample.crop_relative_path}": sample.crop_sha256
                   for track in manifest.tracklets for sample in track.samples}
    if relative not in indexed:
        raise StorageNotFoundError("Image is not indexed by the job evidence manifest.")
    image = store.resolve_job_output_artifact(match_id, job_id, relative)
    if artifact_hash(image) != indexed[relative]:
        raise StorageConflictError("Job evidence image checksum does not match.")
    return image


def managed_image_kind(relative):
    parts = relative.split("/")
    if parts[0] == "context_snapshots":
        return "context"
    if parts[:2] == ["identity", "tracklet_contact_sheets"]:
        return "contacts"
    if len(parts) >= 6 and parts[:2] == ["identity", "tracklets"] and parts[3] == "crops":
        return "samples"
    return None

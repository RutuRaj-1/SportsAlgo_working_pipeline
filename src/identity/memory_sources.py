"""Verified references and exact Stage 9/2b joins for player memory."""

import json

import numpy as np
import pyarrow.parquet as pq

from src.config import REID_CROP_GATE_BLUR_VAR_MIN, REID_MIN_BBOX_H, REID_SWIN_BACKENDS
from src.exp_det_track.postprocess.identity_memory import NUM_PARTS, EMBED_DIM_PER_PART, TOTAL_FEATURE_DIM
from src.storage import StorageConflictError

from .evidence_access import load_evidence, output_directory
from .evidence_contracts import EVIDENCE_MANIFEST
from .evidence_provenance import STAGE2B, STAGE9, artifact_hash

REFERENCE_INDEX = "identity/reference_index/manifest.json"


def normalize_feature(values, visibility):
    vector = np.asarray(values, dtype=np.float32)
    if vector.shape not in {(TOTAL_FEATURE_DIM,), (NUM_PARTS, EMBED_DIM_PER_PART)}:
        return None
    parts = vector.reshape(NUM_PARTS, EMBED_DIM_PER_PART)
    norms = np.linalg.norm(parts, axis=1)
    if not np.isfinite(norms).all() or (norms < 1e-6).any():
        return None
    mask = np.asarray(visibility, dtype=np.float32)
    if mask.shape != (NUM_PARTS,) or not np.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        status = "INVALID_UNAVAILABLE"
        mask = np.zeros(NUM_PARTS, np.float32)
    else:
        status = "AVAILABLE" if mask.any() else "ALL_ZERO_UNAVAILABLE"
    return parts / norms[:, None], mask, status


def confined_artifact(output, relative):
    path = (output / relative).resolve()
    if not path.is_relative_to(output):
        raise StorageConflictError("Identity memory source escapes its output directory.")
    return path


def feature_space(output, evidence):
    """A historical manifest with unspecified producer preprocessing is unverified."""
    if evidence.sources.feature_provenance_status != "VERIFIED":
        return None
    schema = pq.read_schema(confined_artifact(output, STAGE2B))
    metadata = schema.metadata or {}
    raw = metadata.get(b"sportsalgo.feature_space")
    backend = metadata.get(b"sportsalgo.backend", b"").decode()
    checkpoint = metadata.get(b"sportsalgo.checkpoint_sha256", b"").decode()
    if (raw is None or backend not in REID_SWIN_BACKENDS
            or checkpoint != evidence.sources.swin6_checkpoint_sha256):
        return None
    settings = json.loads(raw)
    required = {"input_h", "input_w", "aspect_preserve", "imagenet_normalized",
                "preprocessing_version", "feature_extraction_version"}
    if (settings.keys() != required or not settings["imagenet_normalized"]
            or not all(isinstance(settings[key], int) and settings[key] > 0 for key in ("input_h", "input_w"))):
        return None
    field = schema.field("embedding")
    dtype = str(field.type.value_type)
    dimension = int((field.metadata or {}).get(b"size", TOTAL_FEATURE_DIM))
    if dtype not in {"halffloat", "float", "float16", "float32"} or dimension != TOTAL_FEATURE_DIM:
        return None
    return {"checkpoint_sha256": checkpoint, "backend": backend, "embedding_dimension": dimension,
            "source_embedding_dtype": "float16" if dtype in {"halffloat", "float16"} else "float32",
            "embedding_dtype": "float32", "preprocessing": settings,
            "evidence_schema_version": evidence.schema_version}


def evidence_jobs(store, match_id):
    jobs = []
    for job in reversed(store.list_match_jobs(match_id)):
        if job["status"] != "completed" or job["pipeline_id"] == "input_analysis":
            continue
        jid = job["job_id"]
        out = output_directory(store, match_id, jid)
        if not confined_artifact(out, EVIDENCE_MANIFEST).is_file():
            continue
        evidence, stale = load_evidence(store, match_id, jid, "samples")
        if evidence is None:
            continue
        if stale:
            jobs.append((jid, out, evidence, "STALE_SOURCE"))
            continue
        contacts, _ = load_evidence(store, match_id, jid, "contacts")
        jobs.append((jid, out, evidence, None if contacts else "UNVERIFIED_EVIDENCE_MANIFEST"))
    return jobs


def _genuine_detections(output, keys):
    genuine = {}
    duplicate = set()
    with pq.ParquetFile(confined_artifact(output, STAGE9)) as parquet:
        for batch in parquet.iter_batches(columns=["track_id", "frame_id", "src_det_idx", "is_synthetic"]):
            for track, frame, det, synthetic in zip(*(col.to_pylist() for col in batch.columns)):
                key = (track, frame)
                if key not in keys:
                    continue
                if key in genuine:
                    duplicate.add(key)
                genuine[key] = det if synthetic is False else None
    return {key for key, det in genuine.items() if key not in duplicate and det == keys[key]}


def load_tracklet_evidence(output, manifest, verified_tracks, dependencies):
    """Read existing pixels by digest and stream Stage 2b; retain only confirmed vectors."""
    manifest_path = confined_artifact(output, EVIDENCE_MANIFEST)
    manifest_sha = artifact_hash(manifest_path)
    dependencies[manifest_path] = manifest_sha
    samples = {(sample.source_track_id, sample.frame_id): sample for track in manifest.tracklets for sample in track.samples}
    genuine = _genuine_detections(output, {key: sample.src_det_idx for key, sample in samples.items()})
    indexed = {}
    rejected = []
    for key, sample in samples.items():
        item = sample.model_dump(mode="json")
        item.update(match_id=manifest.match_id, job_id=manifest.job_id, canonical_player_id=None,
                    source_video_sha256=manifest.sources.source_video_sha256,
                    checkpoint_sha256=manifest.sources.swin6_checkpoint_sha256,
                    stage_2b_sha256=manifest.sources.stage_2b_sha256, evidence_manifest_sha256=manifest_sha)
        crop = confined_artifact(output, "identity/" + sample.crop_relative_path)
        dependencies[crop] = artifact_hash(crop)
        if key not in genuine or dependencies[crop] != sample.crop_sha256:
            rejected.append({**item, "reason": "INVALID_GENUINE_SOURCE_OR_CROP"})
        elif sample.bbox_height < REID_MIN_BBOX_H or sample.sharpness_measure < REID_CROP_GATE_BLUR_VAR_MIN:
            rejected.append({**item, "reason": "MEMORY_QUALITY_FLOOR"})
        else:
            indexed.setdefault((sample.frame_id, sample.src_det_idx), []).append(item)

    result = {}
    seen = set()
    path = confined_artifact(output, STAGE2B)
    dependencies[path] = artifact_hash(path)
    stage9 = confined_artifact(output, STAGE9)
    dependencies[stage9] = artifact_hash(stage9)
    if (dependencies[path] != manifest.sources.stage_2b_sha256
            or dependencies[stage9] != manifest.sources.stage_9_sha256):
        raise StorageConflictError("Stage 2b or Stage 9 changed while reading identity memory sources.")
    with pq.ParquetFile(path) as parquet:
        columns = ["frame_id", "det_idx", "embed_valid", "embedding", "part_visibility"]
        has_crop_gate = "crop_flagged" in parquet.schema_arrow.names
        if has_crop_gate:
            columns.append("crop_flagged")
        flagged_keys = set()
        for batch in parquet.iter_batches(batch_size=256, columns=columns):
            frames, indexes, valid, vectors, masks = batch.columns[:5]
            for i, key in enumerate(zip(frames.to_pylist(), indexes.to_pylist())):
                if key not in indexed:
                    continue
                if key in seen:
                    result.pop(key, None)
                    continue
                seen.add(key)
                if has_crop_gate and batch.column(5)[i].as_py():
                    flagged_keys.add(key)
                    continue
                feature = normalize_feature(vectors[i].as_py(), masks[i].as_py()) if valid[i].as_py() else None
                if feature is None:
                    continue
                parts, visibility, status = feature
                result[key] = [
                    ({**item, "visibility_mask_status": status},
                     (parts, visibility) if item["tracklet_id"] in verified_tracks else None)
                    for item in indexed[key]
                ]
    for key in sorted(indexed.keys() - result.keys()):
        reason = "STAGE_2B_CROP_FLAG" if key in flagged_keys else "INVALID_OR_AMBIGUOUS_STAGE_2B_KEY"
        rejected.extend({**item, "reason": reason} for item in indexed[key])
    return [item for group in result.values() for item in group], rejected


def load_static_references(store, output, match_id, job_id, players, assets, space, dependencies):
    references = []
    manifest = confined_artifact(output, REFERENCE_INDEX)
    digest = artifact_hash(manifest)
    if not digest:
        return references
    dependencies[manifest] = digest
    index = json.loads(manifest.read_bytes())
    if (index.get("match_id"), index.get("job_id")) != (match_id, job_id):
        raise StorageConflictError("Reference index scope does not match the CV job.")
    for entry in index["records"]:
        player = players.get(entry.get("player_id"))
        asset_id = entry.get("asset_id")
        asset = assets.get(asset_id)
        if (not entry.get("embed_valid") or not player or not asset
                or asset.get("category") != "Individual player photographs"
                or [owner.player_id for owner in players.values() if asset_id in owner.reference_asset_ids] != [player.player_id]
                or entry.get("team_id") != player.team_id
                or entry.get("model_backend") != space["backend"]
                or entry.get("checkpoint_sha256") != space["checkpoint_sha256"]
                or entry.get("preprocessing") != space["preprocessing"]
                or entry.get("embedding_dim") != space["embedding_dimension"]
                or entry.get("suitability") not in {"suitable_full_body", "partial_body"}):
            continue
        source = store.safe_resolve(asset["file_path"])
        feature = confined_artifact(output, f"identity/reference_index/player_features/{asset_id}.npz")
        dependencies[source], dependencies[feature] = artifact_hash(source), artifact_hash(feature)
        if (not dependencies[source] or dependencies[source] != entry.get("source_sha256")
                or not dependencies[feature] or dependencies[feature] != entry.get("feature_sha256")):
            continue
        with np.load(feature, allow_pickle=False) as arrays:
            if arrays["embedding"].dtype != np.float32:
                continue
            normalized = normalize_feature(arrays["embedding"], arrays["part_visibility"])
        if normalized:
            parts, mask, status = normalized
            references.append(({
                "match_id": match_id, "job_id": job_id, "player_id": player.player_id,
                "team_id": player.team_id, "asset_id": asset_id, "source_sha256": dependencies[source],
                "feature_sha256": dependencies[feature], "preprocessing": space["preprocessing"],
                "checkpoint_sha256": space["checkpoint_sha256"], "reference_manifest_sha256": digest,
                "suitability": entry["suitability"], "visibility_mask_status": status,
            }, (parts, mask)))
    return references

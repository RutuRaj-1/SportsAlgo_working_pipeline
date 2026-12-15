"""Phase D: Reference-image suitability classification & Swin6 feature indexing."""

from __future__ import annotations

import io
import json
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from src import config as cv_cfg
from src.exp_det_track.stage_2b_embed import _extract_parts_and_visibility, _load_prtreid_model, _preprocess_crop
from src.pipeline.model_registry import compute_sha256, resolve_verified_reid
from src.pipeline.feature_space import swin6_preprocessing
from src.pipeline.image_artifacts import atomic_write
from .evidence_provenance import artifact_hash
from src.storage.local_store import (
    LocalStorageService,
    StorageValidationError,
    _utc_now,
    get_local_store,
)
from .roster_manager import PlayerRecord, RosterManager

REF_INDEX_SCHEMA_VERSION = "1.0.0"

# Cache loaded Swin6 inference model per (reid_backend, checkpoint_sha256) inside process
_SWIN_CACHE_LOCK = threading.Lock()
_SWIN_MODEL_CACHE: Dict[str, Tuple[Any, int, int, Any, str, str]] = {}

FeatureExtractorFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray]]


def classify_reference_suitability(
    ref_record: Dict[str, Any],
    *,
    linked_player: Optional[PlayerRecord],
    abs_path: Optional[Path],
) -> Tuple[str, bool, Optional[str], Dict[str, Any]]:
    """
    Classify whether an uploaded reference asset can legally and technically produce
    a Swin6 body-appearance Re-ID descriptor for a specific roster player.

    Returns: (suitability_category, eligible_for_swin6, skip_reason, image_metrics)
    """
    category = str(ref_record.get("category") or "")
    metrics: Dict[str, Any] = {"width": None, "height": None, "readable": False}

    if abs_path is None or not abs_path.is_file() or abs_path.stat().st_size == 0:
        return "corrupt_or_missing", False, "reference_file_missing_or_empty", metrics

    img = cv2.imread(str(abs_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return "corrupt_or_missing", False, "reference_image_decode_failed", metrics

    h, w = img.shape[:2]
    metrics = {"width": int(w), "height": int(h), "aspect_ratio": round(w / max(h, 1), 3), "readable": True}

    if category == "Face close-ups":
        return "face_closeup", False, "face_closeup_unsupported_by_body_swin6", metrics

    if category == "Training bib references":
        return "bib_reference", False, "bib_reference_is_group_or_kit_context_not_player_body", metrics

    if category in {
        "Team group photographs",
        "Jersey front photographs",
        "Jersey back photographs",
        "Shorts and kit photographs",
        "Other match references",
    }:
        return "team_or_kit_reference", False, "team_or_kit_reference_not_individual_player_body", metrics

    if linked_player is None:
        return "unlinked_player_photo", False, "no_roster_player_linked_to_reference", metrics

    if h < 48 or w < 24:
        return "corrupt_or_missing", False, f"reference_resolution_too_small ({w}x{h})", metrics

    # Distinguish full-body vs partial-body portrait using observable aspect ratio & height
    if h >= 96 and (w / max(h, 1)) <= 0.85:
        return "suitable_full_body", True, None, metrics

    return "partial_body", True, None, metrics


def _get_swin6_runtime(requested_backend: Optional[str]) -> Tuple[Any, int, int, Any, str, str]:
    import torch

    reid_info = resolve_verified_reid(requested_backend)
    if reid_info is None:
        raise FileNotFoundError("No verified local Swin6/BPBReID checkpoint is available on disk.")

    backend = str(reid_info["backend"])
    sha = str(reid_info["sha256"])
    repo_root = Path(__file__).resolve().parents[2]
    model_path = (repo_root / reid_info["relative_path"]).resolve()
    hrnet_path = (repo_root / "models" / "reid" / "hrnetv2_w32_imagenet_pretrained.pth").resolve()

    cache_key = f"{backend}:{sha}"
    with _SWIN_CACHE_LOCK:
        if cache_key in _SWIN_MODEL_CACHE:
            return _SWIN_MODEL_CACHE[cache_key]

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Ensure src.config resolves matching backend during model load
        prev_backend = getattr(cv_cfg, "REID_BACKEND", None)
        cv_cfg.REID_BACKEND = backend
        try:
            model, num_parts, embed_dim = _load_prtreid_model(model_path, hrnet_path, device)
        finally:
            if prev_backend is not None:
                cv_cfg.REID_BACKEND = prev_backend

        model.eval()
        bundle = (model, num_parts, embed_dim, device, backend, sha)
        _SWIN_MODEL_CACHE[cache_key] = bundle
        return bundle


def _extract_swin6_descriptor(
    img_bgr: np.ndarray,
    *,
    requested_backend: Optional[str],
) -> Tuple[np.ndarray, np.ndarray, str, str, int, int]:
    import torch

    model, num_parts, embed_dim, device, backend, ckpt_sha = _get_swin6_runtime(requested_backend)
    chw = _preprocess_crop(img_bgr, int(cv_cfg.REID_INPUT_H), int(cv_cfg.REID_INPUT_W))
    tensor = torch.from_numpy(chw[None, ...]).to(device)
    with torch.no_grad():
        out = model(tensor)
        emb_t, vis_t = _extract_parts_and_visibility(out, num_parts, embed_dim)

    emb = emb_t[0].detach().float().cpu().numpy()  # [K, D]
    vis = vis_t[0].detach().float().cpu().numpy()  # [K]
    # L2-normalize each part consistently with reid_appearance.aggregate_track_parts
    for k in range(emb.shape[0]):
        n = float(np.linalg.norm(emb[k]))
        if n > 1e-9:
            emb[k] = emb[k] / n
    return emb.astype(np.float32), vis.astype(np.float32), backend, ckpt_sha, num_parts, embed_dim


def build_reference_embedding_index(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
    feature_extractor: Optional[FeatureExtractorFn] = None,
    requested_reid_backend: Optional[str] = None,
    expected_checkpoint_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build or refresh the match/job-scoped Swin6 reference feature index under:
      outputs/<JOB_ID>/identity/reference_index/manifest.json + player_features/<ASSET_ID>.npz
    """
    st = store or get_local_store()
    job = st.get_job(job_id, match_id=match_id)
    out_dir = st.get_job_output_dir(match_id, job_id)
    job_manifest = st.get_job_output_manifest(match_id, job_id) or {}

    job_cfg = job.get("configuration_snapshot") or {}
    target_backend = requested_reid_backend or job_manifest.get("reid_backend") or job_cfg.get("reid_backend")
    job_ckpt_sha = expected_checkpoint_sha256 or job_manifest.get("reid_sha256") or job_cfg.get("reid_sha256")

    roster = RosterManager(st).read_roster(match_id)  # D17: derived identity work must not rewrite roster/knowledge
    # Map reference asset_id -> linked active PlayerRecord (explicit linkage preferred)
    asset_to_player: Dict[str, PlayerRecord] = {}
    player_by_name_team: Dict[Tuple[str, str], PlayerRecord] = {}
    team_name_by_id = {t.team_id: t.team_name for t in roster.teams}
    for plr in roster.players:
        if plr.status != "active":
            continue
        for aid in plr.reference_asset_ids:
            asset_to_player[aid] = plr
        tname = team_name_by_id.get(plr.team_id, "").lower()
        player_by_name_team[(plr.player_name.lower(), tname)] = plr

    refs = st.list_reference_images(match_id)
    ref_idx_dir = out_dir / "identity" / "reference_index"
    feat_dir = ref_idx_dir / "player_features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = ref_idx_dir / "manifest.json"

    prev_records: Dict[str, Dict[str, Any]] = {}
    if manifest_path.is_file():
        try:
            old_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            for item in old_m.get("records", []):
                if item.get("asset_id"):
                    prev_records[item["asset_id"]] = item
        except Exception:
            prev_records = {}

    # Verify Swin6 runtime compatibility upfront (unless custom extractor injected for tests)
    swin_error: Optional[str] = None
    verified_reid_meta: Optional[Dict[str, Any]] = None
    if feature_extractor is None:
        try:
            verified_reid_meta = resolve_verified_reid(target_backend)
            if verified_reid_meta is None:
                swin_error = "No verified local Swin6/BPBReID checkpoint available on disk."
            elif job_ckpt_sha and str(verified_reid_meta["sha256"]) != str(job_ckpt_sha):
                swin_error = (
                    f"Checkpoint mismatch: job used {str(job_ckpt_sha)[:12]} while runtime resolved "
                    f"{str(verified_reid_meta['sha256'])[:12]}. Incompatible embeddings refused."
                )
        except Exception as exc:
            swin_error = str(exc)

    records_out: List[Dict[str, Any]] = []
    valid_count = 0
    invalidated_count = 0
    preprocessing = swin6_preprocessing(cv_cfg.REID_INPUT_H, cv_cfg.REID_INPUT_W, cv_cfg.REID_RESIZE_ASPECT_PRESERVE)

    for ref in refs:
        aid = ref["image_id"]
        rel_path = ref.get("file_path") or ""
        try:
            abs_path = st.safe_resolve(rel_path) if rel_path else None
        except Exception:
            abs_path = None

        src_sha = compute_sha256(abs_path) if (abs_path and abs_path.is_file() and abs_path.stat().st_size > 0) else ref.get("sha256")
        linked_player = asset_to_player.get(aid)
        if linked_player is None and ref.get("player_name"):
            pname_low = str(ref["player_name"]).strip().lower()
            t_low = str(ref.get("team") or "").strip().lower()
            linked_player = player_by_name_team.get((pname_low, t_low))
            if linked_player is None:
                # Try name match alone only if unique across active roster
                matches_name = [p for p in roster.players if p.status == "active" and p.player_name.lower() == pname_low]
                if len(matches_name) == 1:
                    linked_player = matches_name[0]

        suitability, eligible, skip_reason, img_metrics = classify_reference_suitability(
            ref, linked_player=linked_player, abs_path=abs_path
        )

        # Invalidate previous cached feature if source sha, linked player, team, or checkpoint changed
        prev = prev_records.get(aid)
        npz_path = feat_dir / f"{aid}.npz"
        expected_ckpt = (verified_reid_meta or {}).get("sha256") or job_ckpt_sha
        cache_usable = False
        if (
            prev
            and prev.get("embed_valid")
            and eligible
            and prev.get("source_sha256") == src_sha
            and prev.get("player_id") == (linked_player.player_id if linked_player else None)
            and prev.get("team_id") == (linked_player.team_id if linked_player else None)
            and (not expected_ckpt or prev.get("checkpoint_sha256") == expected_ckpt)
            and npz_path.is_file()
            and prev.get("preprocessing") == preprocessing
            and prev.get("feature_sha256") == artifact_hash(npz_path)
        ):
            cache_usable = True
        elif prev and prev.get("embed_valid") and npz_path.is_file():
            # Cleanly invalidate old derived feature when underlying asset or player linkage changed
            invalidated_count += 1
            try:
                npz_path.unlink()
            except Exception:
                pass

        if cache_usable and prev:
            valid_count += 1
            records_out.append(prev)
            continue

        base_rec = {
            "schema_version": REF_INDEX_SCHEMA_VERSION,
            "feature_id": f"rfeat_{aid}",
            "match_id": match_id,
            "job_id": job_id,
            "asset_id": aid,
            "original_filename": ref.get("file_name") or ref.get("filename"),
            "category": ref.get("category"),
            "player_id": linked_player.player_id if linked_player else None,
            "player_name": linked_player.player_name if linked_player else ref.get("player_name"),
            "team_id": linked_player.team_id if linked_player else None,
            "source_sha256": src_sha,
            "suitability": suitability,
            "image_metrics": img_metrics,
            "model_backend": None,
            "checkpoint_sha256": expected_ckpt,
            "preprocessing": preprocessing,
            "num_parts": 0,
            "embedding_dim": 0,
            "part_visibility": None,
            "embed_valid": False,
            "skip_reason": skip_reason,
            "feature_relative_path": None,
            "created_at": _utc_now(),
        }

        if not eligible:
            records_out.append(base_rec)
            continue

        if swin_error is not None:
            base_rec["skip_reason"] = f"swin6_unavailable: {swin_error}"
            records_out.append(base_rec)
            continue

        # Run Swin6 extraction (or injected deterministic test extractor)
        try:
            assert abs_path is not None
            img_bgr = cv2.imread(str(abs_path), cv2.IMREAD_COLOR)
            if img_bgr is None or img_bgr.size == 0:
                raise ValueError("reference_image_unreadable")

            if feature_extractor is not None:
                emb, vis = feature_extractor(img_bgr)
                emb = np.asarray(emb, dtype=np.float32)
                vis = np.asarray(vis, dtype=np.float32)
                backend = str(target_backend or "bpbreid_swin6_candidate")
                ckpt_sha = str(expected_ckpt or "test_ckpt_sha")
                num_parts = int(emb.shape[0])
                part_dim = int(emb.shape[1])
            else:
                emb, vis, backend, ckpt_sha, num_parts, part_dim = _extract_swin6_descriptor(
                    img_bgr, requested_backend=target_backend
                )

            if job_ckpt_sha and ckpt_sha != str(job_ckpt_sha):
                raise StorageValidationError(
                    f"Checkpoint mismatch ({ckpt_sha[:12]} != {str(job_ckpt_sha)[:12]})."
                )

            if not np.all(np.isfinite(emb)) or np.any(np.linalg.norm(emb, axis=1) < 1e-6):
                raise ValueError("extracted_zero_or_nonfinite_descriptor")

            buffer = io.BytesIO()
            np.savez_compressed(buffer, embedding=emb, part_visibility=vis)
            atomic_write(npz_path, buffer.getvalue())
            base_rec.update(
                {
                    "model_backend": backend,
                    "checkpoint_sha256": ckpt_sha,
                    "num_parts": num_parts,
                    "embedding_dim": int(num_parts * part_dim),
                    "part_visibility": [round(float(v), 4) for v in vis.tolist()],
                    "embed_valid": True,
                    "skip_reason": None,
                    "feature_relative_path": f"reference_index/player_features/{aid}.npz",
                    "feature_sha256": artifact_hash(npz_path),
                }
            )
            valid_count += 1
        except Exception as exc:
            base_rec["skip_reason"] = f"extraction_failed: {exc}"
        records_out.append(base_rec)

    manifest_out = {
        "schema_version": REF_INDEX_SCHEMA_VERSION,
        "match_id": match_id,
        "job_id": job_id,
        "generated_at": _utc_now(),
        "reid_backend": target_backend,
        "expected_checkpoint_sha256": job_ckpt_sha,
        "swin6_runtime_error": swin_error,
        "total_references": len(records_out),
        "valid_feature_count": valid_count,
        "invalidated_stale_count": invalidated_count,
        "records": records_out,
    }
    atomic_write(manifest_path, json.dumps(manifest_out, indent=2).encode())
    return manifest_out


def load_player_reference_features(
    match_id: str,
    job_id: str,
    *,
    store: Optional[LocalStorageService] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Load valid Swin6 reference descriptors grouped by player_id."""
    st = store or get_local_store()
    out_dir = st.get_job_output_dir(match_id, job_id)
    ref_idx_dir = out_dir / "identity" / "reference_index"
    manifest_path = ref_idx_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_player: Dict[str, List[Dict[str, Any]]] = {}
    for rec in manifest.get("records", []):
        if not rec.get("embed_valid") or not rec.get("player_id") or not rec.get("feature_relative_path"):
            continue
        npz_path = out_dir / "identity" / rec["feature_relative_path"]
        if not npz_path.is_file():
            continue
        with np.load(npz_path) as data:
            emb = np.asarray(data["embedding"], dtype=np.float32)
            vis = np.asarray(data["part_visibility"], dtype=np.float32) if "part_visibility" in data else np.zeros(emb.shape[0], dtype=np.float32)
        by_player.setdefault(rec["player_id"], []).append(
            {
                "asset_id": rec["asset_id"],
                "player_id": rec["player_id"],
                "team_id": rec.get("team_id"),
                "suitability": rec.get("suitability"),
                "checkpoint_sha256": rec.get("checkpoint_sha256"),
                "embedding": emb,
                "part_visibility": vis,
            }
        )
    return by_player

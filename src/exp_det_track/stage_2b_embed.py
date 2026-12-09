# src/exp_det_track/stage_2b_embed.py
# Stage 2b: per-detection ReID embedding precompute (PRODUCER ONLY).
# Reads NMS-kept detections, crops full-res frames, runs PRTreID part-based inference,
# writes stage_2b_embeddings.parquet keyed (frame_id, det_idx).
# Model is loaded ONCE, freed before return — must not stay resident into Stage 3/4.

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import torch  # must precede pandas — torch DLLs conflict with pandas/numpy MKL on Windows if loaded after
import cv2
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.pipeline.feature_space import swin6_preprocessing
from src.config import (
    PIPELINE_FORCE_RERUN,
    REID_EMBED_ENABLED,
    REID_BACKEND,
    REID_MODEL_PATH,
    REID_HRNET_PATH,
    REID_WEIGHT_REGISTRY,
    REID_BACKEND_WEIGHT,
    REID_SWIN_BACKENDS,
    REID_INPUT_H,
    REID_INPUT_W,
    REID_RESIZE_ASPECT_PRESERVE,
    REID_EMBED_DIM,
    REID_NUM_PARTS,
    REID_BATCH_SIZE,
    REID_MIN_BBOX_H,
    REID_CROP_CONTEXT_MARGIN,
    REID_USE_FP16,
    VRAM_CAP_GB,
    VRAM_SAFETY_MARGIN_GB,
    REID_CROP_GATE_ENABLED,
    REID_CROP_GATE_BLUR_VAR_MIN,
    REID_CROP_GATE_TRUNC_FRAC_MAX,
    REID_CROP_GATE_MIN_HEIGHT,
    REID_CROP_GATE_IOU_THRESH,
    REID_CROP_GATE_CONTAINMENT_THRESH,
    REID_CROP_GATE_BACKGROUND_ENABLED,
)
from src.exp_det_track.stage_2_nms import load_nms_detections
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    vram_report,
)

_log = pipeline_logger(__name__)

STAGE_OUTPUT_FILENAME = "stage_2b_embeddings.parquet"

# Zenodo MD5s — locked in REID_BUILD_SPEC.md
_MD5_EXPECTED = {
    "prtreid-soccernet-baseline.pth.tar": "9633825232bc89f23a94522c5561650e",
    "hrnetv2_w32_imagenet_pretrained.pth": "58ea12b0420aa3adaa2f74114c9f9721",
}

_ZENODO_URLS = {
    "prtreid-soccernet-baseline.pth.tar":
        "https://zenodo.org/records/10653453/files/prtreid-soccernet-baseline.pth.tar",
    "hrnetv2_w32_imagenet_pretrained.pth":
        "https://zenodo.org/records/10604211/files/hrnetv2_w32_imagenet_pretrained.pth",
}


# ---------------------------------------------------------------------------
# MD5 helpers
# ---------------------------------------------------------------------------

def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_or_download(path: Path, url: str, expected_md5: str) -> None:
    """Verify MD5 of an existing file; download first if missing. LOUD-FAIL on mismatch."""
    if path.exists():
        _log.info("[Stage 2b] Verifying MD5: %s", path.name)
        actual = _md5_file(path)
        if actual != expected_md5:
            raise RuntimeError(
                f"[Stage 2b] MD5 MISMATCH for {path}: expected={expected_md5} got={actual}. "
                "Delete the file and re-download."
            )
        _log.info("[Stage 2b] MD5 OK: %s (%s)", path.name, actual)
        return

    _log.info("[Stage 2b] Downloading %s → %s", url, path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _progress(count, block_size, total_size):
        if total_size > 0 and count % 500 == 0:
            pct = min(100.0, count * block_size * 100.0 / total_size)
            _log.info("[Stage 2b]   ... %.1f%%", pct)

    urllib.request.urlretrieve(url, str(path), reporthook=_progress)
    _log.info("[Stage 2b] Download complete: %s", path)

    actual = _md5_file(path)
    if actual != expected_md5:
        path.unlink(missing_ok=True)
        raise RuntimeError(
            f"[Stage 2b] MD5 MISMATCH after download: {path.name}: "
            f"expected={expected_md5} got={actual}. File deleted."
        )
    _log.info("[Stage 2b] MD5 verified post-download: %s (%s)", path.name, actual)


def _sha256_full(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_head(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def _verify_size_sha(path: Path, size: int, sha256_head: str, sha256_full: Optional[str] = None) -> None:
    """Integrity check for a weight file by exact byte size + sha256 head/full. LOUD-FAIL on mismatch.
    Used for the BPBReID arms (no Zenodo MD5; size+sha are the integrity constants we hold)."""
    if not path.exists():
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: weight file not found: {path}. "
            "Run scripts/setup_reid_weights.py to pull + verify it."
        )
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: size mismatch for {path.name}: expected={size} got={actual_size}."
        )
    if sha256_full:
        actual_full = _sha256_full(path)
        if actual_full.lower() != sha256_full.lower():
            raise RuntimeError(
                f"[Stage 2b] LOUD-FAIL: sha256 full mismatch for {path.name}: "
                f"expected={sha256_full} got={actual_full}."
            )
        _log.info("[Stage 2b] Integrity OK: %s (size=%d sha256_full=%s)", path.name, actual_size, actual_full)
    else:
        actual_sha = _sha256_head(path)
        if actual_sha.lower() != sha256_head.lower():
            raise RuntimeError(
                f"[Stage 2b] LOUD-FAIL: sha256 head mismatch for {path.name}: "
                f"expected={sha256_head} got={actual_sha}."
            )
        _log.info("[Stage 2b] Integrity OK: %s (size=%d sha256_head=%s)", path.name, actual_size, actual_sha)


def _load_nms_from_dir(nms_dir: Path) -> pd.DataFrame:
    """Standalone-path NMS loader: read stage_2 NMS from an EXPLICIT run dir and return the
    kept rows (same filter as stage_2_nms.load_nms_detections). LOUD-FAIL if missing."""
    from src.exp_det_track.stage_2_nms import STAGE_OUTPUT_FILENAME as _NMS_FILE
    nms_path = nms_dir / _NMS_FILE
    if not nms_path.exists():
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: --from-run NMS detections not found: {nms_path}. "
            "Point --from-run at a completed run's pipeline dir (must contain stage_2 NMS)."
        )
    df = pd.read_parquet(nms_path)
    kept = df[df["nms_kept"]].drop(columns=["nms_kept"]).reset_index(drop=True)
    _log.info("[Stage 2b] Loaded %d NMS-kept detections from %s (standalone --from-run)", len(kept), nms_path)
    return kept


# ---------------------------------------------------------------------------
# Model load + probe
# ---------------------------------------------------------------------------
# BPBreID/PRTreID forward() returns:
#   embeddings_dict, visibility_dict, id_cls_scores, team_cls_scores, role_cls_scores,
#   pixels_cls_scores, spatial_features, masks
# embeddings_dict['parts']       → [N, K, D]  (per-part embedding)
# visibility_dict['parts']       → [N, K]     (per-part visibility score)
# K = num_parts, D = embed_dim (dim_reduce_output in config)
_PRTREID_PARTS_KEY = "parts"


def _infer_arch_from_checkpoint(model_path: Path):
    """
    Inspect checkpoint to return (num_parts, embed_dim, bpbreid_cfg).
    Strategy (in priority order):
      1. Read embedded 'config' object from checkpoint (most reliable).
      2. Fall back to state_dict key inspection.
    The checkpoint may have a 'module.' prefix (DataParallel) — handled transparently.
    """
    import torch
    ckpt = torch.load(str(model_path), map_location="cpu", weights_only=False)

    # 1. Try embedded config (prtreid saves the full yacs CfgNode)
    embedded_cfg = ckpt.get("config")
    if embedded_cfg is not None and hasattr(embedded_cfg, "model"):
        bpb = embedded_cfg.model.bpbreid
        num_parts = int(bpb.masks.parts_num)
        embed_dim = int(bpb.dim_reduce_output)
        _log.info(
            "[Stage 2b] Arch from embedded config: num_parts=%d  embed_dim=%d  "
            "learnable_attention=%s  pooling=%s",
            num_parts, embed_dim, bpb.learnable_attention_enabled, bpb.pooling,
        )
        return num_parts, embed_dim, embedded_cfg

    # 2. Fall back to state_dict inspection
    _log.warning("[Stage 2b] No embedded config in checkpoint; falling back to state_dict inspection.")
    sd = ckpt.get("state_dict", ckpt)

    num_parts = 0
    embed_dim = 0
    for k, v in sd.items():
        # 'pixel_classifier.classifier.weight' → [num_parts+1, in_ch, 1, 1]
        # Avoid matching 'pixel_classifier.bn.*' (shape[0] is feature dim, not parts)
        if "pixel_classifier.classifier" in k and "weight" in k and hasattr(v, "shape") and v.ndim >= 1:
            num_parts = int(v.shape[0]) - 1
            _log.info("[Stage 2b] Inferred num_parts=%d from '%s' shape %s", num_parts, k, tuple(v.shape))
        if "parts_after_pooling_dim_reduce" in k and "weight" in k and hasattr(v, "shape") and v.ndim == 2:
            embed_dim = int(v.shape[0])
            _log.info("[Stage 2b] Inferred embed_dim=%d from '%s' shape %s", embed_dim, k, tuple(v.shape))

    if num_parts <= 0:
        _log.warning("[Stage 2b] Could not infer num_parts — defaulting to 1.")
        num_parts = 1
    if embed_dim <= 0:
        _log.warning("[Stage 2b] Could not infer embed_dim — defaulting to 256.")
        embed_dim = 256

    return num_parts, embed_dim, None


def _load_prtreid_model(
    model_path: Path,
    hrnet_path: Path,
    device: "torch.device",
) -> Tuple[object, int, int]:
    """
    Load BPBreID (HRNet-W32 backbone) inference-only (eval, no_grad).
    Returns (model, num_parts, embed_dim).
    role/team/id head layers are discarded on load (expected, ignored).
    """
    import torch
    from prtreid.models import build_model
    from prtreid.utils import load_pretrained_weights
    from prtreid.scripts.default_config import get_default_config

    _log.info("[Stage 2b] Loading PRTreID/BPBreID model (eval, no_grad)")
    _log.info("[Stage 2b]   checkpoint: %s", model_path)
    _log.info("[Stage 2b]   hrnet:      %s", hrnet_path)

    # Step 1: inspect checkpoint to resolve architecture before building
    _log.info("[Stage 2b] Inspecting checkpoint for num_parts / embed_dim / arch config ...")
    num_parts, embed_dim, embedded_cfg = _infer_arch_from_checkpoint(model_path)
    _log.info("[Stage 2b] Resolved: num_parts=%d  embed_dim=%d", num_parts, embed_dim)

    # Step 2: build config matching the checkpoint architecture
    # If the checkpoint has an embedded config, use it as the authoritative source.
    # Only override hrnet_pretrained_path and pretrained flag (runtime-only settings).
    if embedded_cfg is not None:
        cfg = embedded_cfg
        cfg.model.pretrained = False
        cfg.model.bpbreid.hrnet_pretrained_path = str(hrnet_path.parent) + "/"
        _log.info("[Stage 2b] Using embedded checkpoint config (authoritative)")
    else:
        cfg = get_default_config()
        cfg.model.name = "bpbreid"
        cfg.model.pretrained = False
        cfg.model.bpbreid.backbone = "hrnet32"
        cfg.model.bpbreid.masks.parts_num = num_parts
        cfg.model.bpbreid.dim_reduce_output = embed_dim
        cfg.model.bpbreid.hrnet_pretrained_path = str(hrnet_path.parent) + "/"
        cfg.model.bpbreid.learnable_attention_enabled = False
        cfg.model.bpbreid.pooling = "gwap"
        cfg.model.bpbreid.normalization = "identity"
        cfg.model.bpbreid.last_stride = 1
        _log.info("[Stage 2b] Using inferred config (no embedded config in checkpoint)")

    # Step 2b: Swin-B arms — register the timm swin backbone in prtreid's factory before build.
    # Gated on the checkpoint's own backbone, so the HRNet arms (prtreid/duke5/occduke8) never
    # import timm and the default/OFF path is untouched.
    if getattr(cfg.model.bpbreid, "backbone", None) == "swin_b":
        from src.exp_det_track.reid_swin_backbone import register_swin_b
        register_swin_b()
        _log.info("[Stage 2b] Registered swin_b backbone in prtreid factory (Swin-B arm)")

    # Step 3: build model
    model = build_model(
        name            = "bpbreid",
        loss            = "part_based",
        pretrained      = False,
        num_classes     = 1,        # placeholder; id/role/team heads discarded on load
        use_gpu         = (device.type == "cuda"),
        pooling         = cfg.model.bpbreid.pooling,
        normalization   = cfg.model.bpbreid.normalization,
        last_stride     = cfg.model.bpbreid.last_stride,
        config          = cfg,
    )

    # Step 4: load weights (incompatible layers silently discarded — expected for role/team heads)
    _log.info("[Stage 2b] Loading checkpoint weights (role/team heads will be discarded — expected) ...")
    load_pretrained_weights(model, str(model_path))

    model = model.to(device)
    model.eval()

    # Step 5: probe forward pass to confirm output shape and resolve actual dims
    _log.info("[Stage 2b] Probe forward pass to confirm output dims ...")
    probe = torch.zeros(1, 3, REID_INPUT_H, REID_INPUT_W, device=device)
    with torch.no_grad():
        probe_out = model(probe)

    probe_num_parts, probe_embed_dim = _parse_probe_output(probe_out)
    _log.info(
        "[Stage 2b] Probe confirmed: num_parts=%d  embed_dim=%d",
        probe_num_parts, probe_embed_dim,
    )

    if probe_num_parts != num_parts or probe_embed_dim != embed_dim:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: Checkpoint inspection inferred (num_parts={num_parts}, "
            f"embed_dim={embed_dim}) but probe got ({probe_num_parts}, {probe_embed_dim}). "
            "Inspect the checkpoint and config."
        )

    _log.info(
        "[Stage 2b] Model ready. Pin in .env: REID_NUM_PARTS=%d  REID_EMBED_DIM=%d",
        num_parts, embed_dim,
    )

    # Validate against config pins (if already set by operator)
    if REID_NUM_PARTS != 0 and REID_NUM_PARTS != num_parts:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: REID_NUM_PARTS={REID_NUM_PARTS} (config) "
            f"!= {num_parts} (model). Fix REID_NUM_PARTS in .env."
        )
    if REID_EMBED_DIM != 0 and REID_EMBED_DIM != embed_dim:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: REID_EMBED_DIM={REID_EMBED_DIM} (config) "
            f"!= {embed_dim} (model). Fix REID_EMBED_DIM in .env."
        )

    return model, num_parts, embed_dim


def _parse_probe_output(probe_out) -> Tuple[int, int]:
    """
    Parse (num_parts, embed_dim) from the model's probe output.
    BPBreID forward() returns a tuple:
      (embeddings_dict, visibility_dict, id_cls_scores, ...)
    embeddings_dict['parts'] → shape [B, K, D]
    """
    if not isinstance(probe_out, (tuple, list)) or len(probe_out) < 2:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: Expected BPBreID tuple output (>=2 elements); "
            f"got {type(probe_out)} with {len(probe_out) if hasattr(probe_out, '__len__') else '?'} elements."
        )
    embeddings_dict = probe_out[0]
    if not isinstance(embeddings_dict, dict) or _PRTREID_PARTS_KEY not in embeddings_dict:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: embeddings output[0] should be dict with '{_PRTREID_PARTS_KEY}' key. "
            f"Got type={type(embeddings_dict)}, keys={list(embeddings_dict.keys()) if isinstance(embeddings_dict, dict) else '?'}."
        )
    parts_emb = embeddings_dict[_PRTREID_PARTS_KEY]
    if parts_emb.ndim != 3:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: embeddings['parts'] should be (B, K, D); got ndim={parts_emb.ndim} shape={tuple(parts_emb.shape)}."
        )
    return int(parts_emb.shape[1]), int(parts_emb.shape[2])


def _extract_parts_and_visibility(
    model_out,
    num_parts: int,
    embed_dim: int,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    Extract (embeddings, visibility) from BPBreID forward() output.
    model_out: (embeddings_dict, visibility_dict, ...)
    Returns:
      embeddings: (B, num_parts, embed_dim) float32
      visibility: (B, num_parts) float32
    LOUD-FAIL on dim mismatch — no silent reshape.
    """
    embeddings_dict = model_out[0]  # dict with 'parts' → [B, K, D]
    visibility_dict = model_out[1]  # dict with 'parts' → [B, K]

    emb = embeddings_dict[_PRTREID_PARTS_KEY]  # [B, K, D]
    vis = visibility_dict.get(_PRTREID_PARTS_KEY)  # [B, K] or None

    # Assert dims — LOUD-FAIL, no silent reshape (spec requirement)
    if emb.shape[1] != num_parts or emb.shape[2] != embed_dim:
        raise RuntimeError(
            f"[Stage 2b] DIM-MISMATCH: LOUD-FAIL. "
            f"Expected embeddings['parts'] shape (B, {num_parts}, {embed_dim}) "
            f"but got {tuple(emb.shape)}. No silent reshape."
        )

    if vis is None:
        _log.warning(
            "[Stage 2b] visibility_scores['parts'] is None — using uniform ones. "
            "This is unexpected for BPBreID with learnable attention."
        )
        vis = emb.new_ones(emb.shape[0], num_parts)
    elif vis.shape[1] != num_parts:
        raise RuntimeError(
            f"[Stage 2b] DIM-MISMATCH: visibility_scores['parts'] shape {tuple(vis.shape)} "
            f"does not match num_parts={num_parts}."
        )

    return emb.float(), vis.float()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def clamp_crop_box(x1, y1, x2, y2, frame_w: int, frame_h: int):
    """Clamp a float detection box to int frame bounds, expanding by REID_CROP_CONTEXT_MARGIN first (1c).

    SINGLE SOURCE for the producer crop geometry — Stage-2b and Stage-5b both call this, so the two
    producers can never drift apart on what pixels get embedded.

    The margin is a fraction of each box DIMENSION, added on all four sides, then clamped to the frame.
    Margin 0.0 (default) reproduces the tight-box cut EXACTLY (int() truncation and all), so the shipped
    path stays byte-identical. Callers apply the REID_MIN_BBOX_H gate on the RAW box BEFORE calling, so a
    margin can never promote a below-height detection past that gate.
    """
    if REID_CROP_CONTEXT_MARGIN > 0.0:
        bw = x2 - x1
        bh = y2 - y1
        x1 = x1 - REID_CROP_CONTEXT_MARGIN * bw
        y1 = y1 - REID_CROP_CONTEXT_MARGIN * bh
        x2 = x2 + REID_CROP_CONTEXT_MARGIN * bw
        y2 = y2 + REID_CROP_CONTEXT_MARGIN * bh
    cx1 = max(0, int(x1))
    cy1 = max(0, int(y1))
    cx2 = min(frame_w, int(x2))
    cy2 = min(frame_h, int(y2))
    return cx1, cy1, cx2, cy2


def _preprocess_crop(crop_bgr: np.ndarray, h: int, w: int) -> np.ndarray:
    """
    Resize BGR crop to (h, w), normalize with ImageNet stats.
    Returns float32 array (3, h, w) ready for torch.

    Two geometries, selected by REID_RESIZE_ASPECT_PRESERVE (C1 aspect arm, 1d):
      False (DEFAULT) -- direct resize (torchreid test transform: no padding, stretch to target).
                         BYTE-IDENTICAL to the pre-1d path.
      True            -- scale by min(h/ch, w/cw) so the aspect ratio is preserved, then centre-pad to
                         (h, w). The pad is written in the NORMALIZED domain as 0.0, which IS the
                         ImageNet mean colour -- neutral to the backbone, unlike a black border.
    """
    if not REID_RESIZE_ASPECT_PRESERVE:
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0    # BGR→RGB, [0,1]
        normalized = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD     # ImageNet norm
        return normalized.transpose(2, 0, 1)                     # (H,W,C) → (C,H,W)

    ch, cw = crop_bgr.shape[:2]
    # Guard a degenerate crop: fall back to the stretch path rather than divide by zero.
    if ch <= 0 or cw <= 0:
        resized = cv2.resize(crop_bgr, (w, h), interpolation=cv2.INTER_LINEAR)
        rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
        normalized = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        return normalized.transpose(2, 0, 1)

    scale = min(h / ch, w / cw)
    new_h = max(1, min(h, int(round(ch * scale))))
    new_w = max(1, min(w, int(round(cw * scale))))
    resized = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    rgb = resized[:, :, ::-1].astype(np.float32) / 255.0
    normalized = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
    chw = normalized.transpose(2, 0, 1)

    # Centre-paste onto a mean-colour canvas (0.0 in normalized space == ImageNet mean).
    canvas = np.zeros((3, h, w), dtype=np.float32)
    y0 = (h - new_h) // 2
    x0 = (w - new_w) // 2
    canvas[:, y0:y0 + new_h, x0:x0 + new_w] = chw
    return canvas


# ---------------------------------------------------------------------------
# G1 crop-quality gate — per-crop MEASUREMENT lives in the torch-free sibling module
# postprocess/crop_gate.py (cv2+numpy only) so it imports without a GPU and the smoke can
# exercise the exact shipped function. Stage 2b only calls crop_gate_measure(); the Stage-6
# DROP + per-track floor lives in reid_appearance.build_track_appearance.
# ---------------------------------------------------------------------------
from src.exp_det_track.postprocess.crop_gate import crop_gate_measure


# ---------------------------------------------------------------------------
# Main stage run()
# ---------------------------------------------------------------------------

def run(
    video_path: str,
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    nms_dir: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    """
    Stage 2b: compute per-detection part-based ReID embeddings.

    REID_EMBED_ENABLED=False → skip with INFO log; pipeline unchanged.
    Enabled + weights missing → LOUD FAIL (no silent skip).
    Model freed + VRAM cleared before return.

    Backend (config REID_BACKEND): 'prtreid' (default, unchanged), 'bpbreid_duke5' (5-part),
    'bpbreid_occduke8' (8-part). num_parts/embed_dim are read from each checkpoint's embedded
    config; the output schema is K/D-parametric.

    Standalone path (shared-detection arm runs): pass nms_dir (read an EXISTING run's stage_2 NMS)
    and out_dir (write embeddings to a named experiment folder) to run Stage 2b ALONE without
    re-running detect/track. Both None → normal pipeline behavior (byte-identical).
    """
    base_dir = Path(out_dir) if out_dir is not None else get_checkpoint_dir(exp_id)
    base_dir.mkdir(parents=True, exist_ok=True)
    out_path  = base_dir / STAGE_OUTPUT_FILENAME

    # --- Gate: disabled ---
    if not REID_EMBED_ENABLED:
        _log.info(
            "[Stage 2b] REID_EMBED_ENABLED=False — stage SKIPPED. "
            "Set REID_EMBED_ENABLED=1 and provide weights to enable."
        )
        return out_path  # may not exist yet; callers must guard

    # --- Checkpoint skip ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 2b] Checkpoint found — skipping. Delete %s to re-run.", out_path)
        return out_path

    # --- Resolve + verify weight paths per REID_BACKEND (before any CUDA init) ---
    checkpoint_sha = ""
    hrnet_path = Path(REID_HRNET_PATH)
    if REID_BACKEND == "prtreid":
        # PRTreID (arm A, DEFAULT) — UNCHANGED path: Zenodo MD5 whitelist + verify/download.
        model_path = Path(REID_MODEL_PATH)
        model_name = model_path.name
        hrnet_name = hrnet_path.name

        if model_name not in _MD5_EXPECTED:
            raise RuntimeError(
                f"[Stage 2b] LOUD-FAIL: Unknown weight file '{model_name}'. "
                f"Expected one of: {list(_MD5_EXPECTED)}"
            )

        for path, name, url in [
            (model_path, model_name, _ZENODO_URLS[model_name]),
            (hrnet_path, hrnet_name, _ZENODO_URLS.get(hrnet_name, "")),
        ]:
            if not path.exists() and not url:
                raise RuntimeError(
                    f"[Stage 2b] LOUD-FAIL: Weight file not found and no download URL: {path}"
                )
            expected_md5 = _MD5_EXPECTED.get(name, "")
            if expected_md5:
                _verify_or_download(path, url, expected_md5)
            elif not path.exists():
                raise RuntimeError(f"[Stage 2b] LOUD-FAIL: Weight file not found: {path}")
    elif REID_BACKEND in REID_BACKEND_WEIGHT:
        # BPBReID arms — integrity by size + sha256 head from the registry.
        reg  = REID_WEIGHT_REGISTRY[REID_BACKEND_WEIGHT[REID_BACKEND]]
        model_path = Path(reg["path"])
        _log.info("[Stage 2b] REID_BACKEND=%s  model=%s", REID_BACKEND, model_path)
        if REID_BACKEND in REID_SWIN_BACKENDS:
            checkpoint_sha = reg.get("sha256_full") or _sha256_full(model_path)
        _verify_size_sha(model_path, reg["size"], reg["sha256_head"], reg.get("sha256_full"))
        if REID_BACKEND not in REID_SWIN_BACKENDS:
            # HRNet-backbone arms (duke5/occduke8) require the shared HRNet weight; Swin-B arms do not.
            hreg = REID_WEIGHT_REGISTRY["hrnet"]
            _verify_size_sha(hrnet_path, hreg["size"], hreg["sha256_head"])
    else:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: unknown REID_BACKEND='{REID_BACKEND}'. "
            f"Expected one of: {list(REID_BACKEND_WEIGHT)}"
        )

    # --- CUDA / device setup ---
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log.info("[Stage 2b] Using device: %s", device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        vram_info = vram_report(batch_size=0, img_size=REID_INPUT_H)
        vram_free_gb = vram_info["free_gb"]
        vram_cap = min(vram_free_gb, VRAM_CAP_GB) - VRAM_SAFETY_MARGIN_GB
        _log.info("[Stage 2b] VRAM headroom for ReID: %.1f GB", vram_cap)
        if vram_cap <= 0:
            raise RuntimeError(
                f"[Stage 2b] LOUD-FAIL: Insufficient VRAM for ReID model. "
                f"free={vram_free_gb:.1f}GB cap={VRAM_CAP_GB}GB margin={VRAM_SAFETY_MARGIN_GB}GB"
            )

    # --- Load NMS-kept detections (standalone --from-run reads an explicit run dir) ---
    _log.info("[Stage 2b] Loading NMS-kept detections ...")
    nms_df = _load_nms_from_dir(Path(nms_dir)) if nms_dir is not None else load_nms_detections(exp_id)
    n_kept = len(nms_df)
    _log.info("[Stage 2b] NMS-kept rows: %d", n_kept)
    if n_kept == 0:
        raise RuntimeError("[Stage 2b] LOUD-FAIL: No NMS-kept detections found.")

    # Build per-frame lookup: frame_id → list of (row_order, det_idx, x1, y1, x2, y2)
    # row_order is the output row index so we can store results in order
    frame_dets: dict = {}
    for row_i, row in enumerate(nms_df.itertuples(index=False)):
        fid = int(row.frame_id)
        frame_dets.setdefault(fid, []).append(
            (row_i, int(row.det_idx), float(row.x1), float(row.y1), float(row.x2), float(row.y2))
        )

    needed_frames = set(frame_dets.keys())
    _log.info("[Stage 2b] Frames with kept dets: %d / unique frames in NMS", len(needed_frames))

    # --- Load ReID model (eval, no grad) ---
    _log.info("[Stage 2b] Loading %s model ...", REID_BACKEND)
    t_load = time.perf_counter()
    try:
        model, num_parts, embed_dim = _load_prtreid_model(model_path, hrnet_path, device)
    except Exception as exc:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: Model load failed: {exc}. "
            f"Cannot proceed. Check the {REID_BACKEND} checkpoint + HRNet backbone paths."
        ) from exc
    _log.info("[Stage 2b] Model loaded in %.2fs  num_parts=%d  embed_dim=%d", time.perf_counter() - t_load, num_parts, embed_dim)

    if device.type == "cuda":
        vram_report(batch_size=REID_BATCH_SIZE, img_size=REID_INPUT_H)

    # --- Allocate result arrays ---
    emb_len = num_parts * embed_dim
    result_embeddings   = np.zeros((n_kept, emb_len),  dtype=np.float32)
    result_visibility   = np.zeros((n_kept, num_parts), dtype=np.float32)
    result_valid        = np.zeros(n_kept, dtype=bool)
    result_skip_reason  = np.empty(n_kept, dtype=object)
    result_skip_reason[:] = ""

    # --- G1 crop-quality gate: per-crop measurement arrays (only when the gate is ON) ---
    # When OFF these stay None and NO gate columns are written => output byte-identical (C1).
    # Sentinels for rows we never crop (below-height / oob): flagged=False, badness/blur/trunc = -1.0
    # (== "not measured"; these rows are already embed_valid=False so the Stage-6 floor never reads them).
    if REID_CROP_GATE_ENABLED:
        result_crop_flagged  = np.zeros(n_kept, dtype=bool)
        result_crop_badness  = np.full(n_kept, -1.0, dtype=np.float32)
        result_crop_multi    = np.zeros(n_kept, dtype=bool)
        result_crop_blur     = np.full(n_kept, -1.0, dtype=np.float32)
        result_crop_trunc    = np.full(n_kept, -1.0, dtype=np.float32)
        result_crop_minsize  = np.zeros(n_kept, dtype=bool)
        _log.info(
            "[Stage 2b][CROP-GATE] REID_CROP_GATE_ENABLED=1 — measuring per-crop quality flags "
            "(multi-person iou>=%.2f OR containment>=%.2f · blur_var<%.1f · trunc>%.2f · h<%d). "
            "Producer only MEASURES; the Stage-6 consumer DROPS + applies the per-track min-kept floor. "
            "background arm: %s.",
            REID_CROP_GATE_IOU_THRESH, REID_CROP_GATE_CONTAINMENT_THRESH, REID_CROP_GATE_BLUR_VAR_MIN,
            REID_CROP_GATE_TRUNC_FRAC_MAX, REID_CROP_GATE_MIN_HEIGHT,
            "STUB (unmeasured)" if REID_CROP_GATE_BACKGROUND_ENABLED else "OFF",
        )
    else:
        result_crop_flagged = result_crop_badness = result_crop_multi = None
        result_crop_blur = result_crop_trunc = result_crop_minsize = None

    # --- Video decode + crop + batch inference ---
    video_path_obj = Path(video_path)
    if not video_path_obj.exists():
        raise FileNotFoundError(f"[Stage 2b] Source video not found: {video_path}")

    cap = cv2.VideoCapture(str(video_path_obj))
    if not cap.isOpened():
        raise RuntimeError(f"[Stage 2b] Cannot open video: {video_path}")

    t_start = time.perf_counter()
    n_below_height = 0
    n_crop_oob     = 0
    n_nan           = 0
    n_valid         = 0

    # Batch buffer: list of (row_order, preprocessed_chw)
    pending_batch: list = []   # [(row_i, chw_array)]

    def _flush_batch(batch: list) -> None:
        nonlocal n_nan, n_valid
        if not batch:
            return
        batch_idxs = [bi for bi, _ in batch]
        imgs_np    = np.stack([chw for _, chw in batch], axis=0)   # (B, C, H, W)

        t_inf = torch.from_numpy(imgs_np).to(device, dtype=torch.float32)

        with torch.no_grad():
            model_out = model(t_inf)

        emb_t, vis_t = _extract_parts_and_visibility(model_out, num_parts, embed_dim)

        # Check for NaN
        nan_mask = torch.isnan(emb_t).any(dim=(1, 2))  # (B,)
        for local_i, (row_i, _) in enumerate(batch):
            if nan_mask[local_i].item():
                result_valid[row_i]       = False
                result_skip_reason[row_i] = "model_nan"
                n_nan += 1
                _log.warning("[Stage 2b] NaN in embedding: row_i=%d", row_i)
                continue
            emb_flat = emb_t[local_i].cpu().float().numpy().reshape(-1)    # (num_parts*embed_dim,)
            vis_flat = vis_t[local_i].cpu().float().numpy().reshape(-1)[:num_parts]
            result_embeddings[row_i]  = emb_flat
            result_visibility[row_i]  = vis_flat
            result_valid[row_i]       = True
            result_skip_reason[row_i] = ""
            n_valid += 1

    frame_idx = -1
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx not in needed_frames:
            continue

        frame_h, frame_w = frame_bgr.shape[:2]

        for row_i, det_idx, x1, y1, x2, y2 in frame_dets[frame_idx]:
            box_h = y2 - y1

            # Min-height gate
            if box_h < REID_MIN_BBOX_H:
                result_valid[row_i]       = False
                result_skip_reason[row_i] = "below_min_height"
                n_below_height += 1
                continue

            # Clamp box to frame (+ 1c context margin when enabled); reject if result is degenerate
            cx1, cy1, cx2, cy2 = clamp_crop_box(x1, y1, x2, y2, frame_w, frame_h)
            if cx2 <= cx1 or cy2 <= cy1:
                result_valid[row_i]       = False
                result_skip_reason[row_i] = "crop_oob"
                n_crop_oob += 1
                continue

            crop = frame_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                result_valid[row_i]       = False
                result_skip_reason[row_i] = "crop_oob"
                n_crop_oob += 1
                continue

            # --- G1 crop-quality gate: measure (do NOT drop here — the Stage-6 floor drops) ---
            if REID_CROP_GATE_ENABLED:
                # frame_boxes: all NMS-kept dets in this frame as (det_idx, raw_float_box) — matches A1's
                # multi-person substrate (raw NMS boxes incl. below-height ones); self excluded by det_idx.
                frame_boxes = [(d, (bx1, by1, bx2, by2))
                               for (_ri, d, bx1, by1, bx2, by2) in frame_dets[frame_idx]]
                g = crop_gate_measure(
                    crop_bgr=crop,
                    self_box=(float(cx1), float(cy1), float(cx2), float(cy2)),
                    self_det_idx=det_idx,
                    frame_boxes=frame_boxes,
                    frame_w=frame_w,
                    frame_h=frame_h,
                )
                result_crop_flagged[row_i] = g["flagged"]
                result_crop_badness[row_i] = g["badness"]
                result_crop_multi[row_i]   = g["multi_person"]
                result_crop_blur[row_i]    = g["blur_var"]
                result_crop_trunc[row_i]   = g["trunc_frac"]
                result_crop_minsize[row_i] = g["min_size"]

            chw = _preprocess_crop(crop, REID_INPUT_H, REID_INPUT_W)
            pending_batch.append((row_i, chw))

            if len(pending_batch) >= REID_BATCH_SIZE:
                _flush_batch(pending_batch)
                pending_batch.clear()

        # Heartbeat every 200 frames
        if frame_idx % 200 == 0:
            elapsed = time.perf_counter() - t_start
            _log.info(
                "[Stage 2b] Progress: frame=%d  valid=%d  skip_height=%d  skip_oob=%d  nan=%d  elapsed=%.1fs",
                frame_idx, n_valid, n_below_height, n_crop_oob, n_nan, elapsed,
            )

    cap.release()

    # Flush remaining batch
    if pending_batch:
        _flush_batch(pending_batch)
        pending_batch.clear()

    elapsed = time.perf_counter() - t_start
    total_skipped = n_below_height + n_crop_oob + n_nan
    _log.info(
        "[Stage 2b] Inference complete: total=%d  valid=%d  "
        "skip_below_height=%d  skip_oob=%d  nan=%d  elapsed=%.2fs",
        n_kept, n_valid, n_below_height, n_crop_oob, n_nan, elapsed,
    )
    if total_skipped > 0:
        _log.warning(
            "[Stage 2b] SKIP SUMMARY: %d/%d rows skipped (%.1f%%) — "
            "below_min_height=%d  crop_oob=%d  model_nan=%d",
            total_skipped, n_kept, 100.0 * total_skipped / max(n_kept, 1),
            n_below_height, n_crop_oob, n_nan,
        )

    # --- G1 crop-quality gate: loud aggregate summary (per-track counts are logged Stage-6, where
    #     track_id exists). This is producer-side MEASUREMENT only; nothing is dropped here. ---
    if REID_CROP_GATE_ENABLED:
        embedded = result_valid  # only embed-valid rows carry a measured flag
        n_measured = int(embedded.sum())
        n_flagged  = int((result_crop_flagged & embedded).sum())
        n_multi    = int((result_crop_multi   & embedded).sum())
        n_blur     = int(((result_crop_blur >= 0) & (result_crop_blur < REID_CROP_GATE_BLUR_VAR_MIN) & embedded).sum())
        n_trunc    = int(((result_crop_trunc  > REID_CROP_GATE_TRUNC_FRAC_MAX) & embedded).sum())
        n_size     = int((result_crop_minsize & embedded).sum())
        frac = 100.0 * n_flagged / max(n_measured, 1)
        _log.warning(
            "[Stage 2b][CROP-GATE] MEASURED %d embed-valid crops: FLAGGED=%d (%.1f%%) — "
            "multi_person=%d  blur=%d  truncation=%d  min_size=%d. "
            "(A1 expected multi-person 2.8-9.4%%.) These are NOT dropped here; the Stage-6 consumer "
            "drops them per track under the REID_CROP_GATE_MIN_KEPT floor.",
            n_measured, n_flagged, frac, n_multi, n_blur, n_trunc, n_size,
        )

    # --- Free model before returning (must not stay resident into Stage 3/4) ---
    _log.info("[Stage 2b] Freeing ReID model and GPU cache ...")
    import gc
    del model
    gc.collect()
    if "torch" in sys.modules:
        import torch as _torch
        if _torch.cuda.is_available():
            _torch.cuda.empty_cache()
    _log.info("[Stage 2b] ReID model freed.")

    # --- Post-model VRAM snapshot (must not show ReID allocation) ---
    if device.type == "cuda":
        vram_report(batch_size=0, img_size=REID_INPUT_H)

    # --- Build output DataFrame with pyarrow-typed columns ---
    dtype_emb = np.float16 if REID_USE_FP16 else np.float32
    dtype_vis = np.float16 if REID_USE_FP16 else np.float32

    # For invalid rows, embeddings are zero (np.zeros stays 0.0)
    emb_fp = result_embeddings.astype(dtype_emb)   # (N, num_parts*embed_dim)
    vis_fp = result_visibility.astype(dtype_vis)   # (N, num_parts)

    pa_fields = [
        pa.field("frame_id",         pa.int64()),
        pa.field("det_idx",          pa.int64()),
        pa.field("embedding",        pa.list_(pa.field("item", pa.float16())), metadata={"size": str(emb_len)}),
        pa.field("part_visibility",  pa.list_(pa.field("item", pa.float16())), metadata={"size": str(num_parts)}),
        pa.field("embed_valid",      pa.bool_()),
        pa.field("embed_skip_reason", pa.string()),
    ]

    pa_columns = {
        "frame_id":          pa.array(nms_df["frame_id"].values, type=pa.int64()),
        "det_idx":           pa.array(nms_df["det_idx"].values,  type=pa.int64()),
        # pyarrow's float16 builder requires np.float16 instances; .tolist() yields
        # Python floats and raises "Expected np.float16 instance". Pass the numpy
        # float16 rows directly (list() of the 2-D array → list of 1-D float16 arrays).
        "embedding":         pa.array(
            list(emb_fp),
            type=pa.list_(pa.field("item", pa.float16())),
        ),
        "part_visibility":   pa.array(
            list(vis_fp),
            type=pa.list_(pa.field("item", pa.float16())),
        ),
        "embed_valid":       pa.array(result_valid.tolist(),        type=pa.bool_()),
        "embed_skip_reason": pa.array(result_skip_reason.tolist(),  type=pa.string()),
    }

    # --- G1 crop-quality gate: APPEND measurement columns ONLY when the gate is ON. When OFF the
    #     schema + columns above are untouched => output byte-identical (C1). The Stage-6 consumer
    #     keys on `crop_flagged` (drop candidate) + `crop_badness` (least-bad ranking for the floor);
    #     the component columns are for loud accounting / owner retune. ---
    if REID_CROP_GATE_ENABLED:
        pa_fields += [
            pa.field("crop_flagged",       pa.bool_()),
            pa.field("crop_badness",       pa.float32()),
            pa.field("crop_multi_person",  pa.bool_()),
            pa.field("crop_blur_var",      pa.float32()),
            pa.field("crop_trunc_frac",    pa.float32()),
            pa.field("crop_min_size",      pa.bool_()),
        ]
        pa_columns.update({
            "crop_flagged":      pa.array(result_crop_flagged.tolist(), type=pa.bool_()),
            "crop_badness":      pa.array(result_crop_badness,          type=pa.float32()),
            "crop_multi_person": pa.array(result_crop_multi.tolist(),   type=pa.bool_()),
            "crop_blur_var":     pa.array(result_crop_blur,             type=pa.float32()),
            "crop_trunc_frac":   pa.array(result_crop_trunc,            type=pa.float32()),
            "crop_min_size":     pa.array(result_crop_minsize.tolist(), type=pa.bool_()),
        })

    pa_schema = pa.schema(pa_fields, metadata={
        b"sportsalgo.feature_space": json.dumps(
            swin6_preprocessing(REID_INPUT_H, REID_INPUT_W, REID_RESIZE_ASPECT_PRESERVE),
            sort_keys=True,
        ).encode(),
        b"sportsalgo.backend": REID_BACKEND.encode(),
        b"sportsalgo.checkpoint_sha256": checkpoint_sha.encode(),
    })
    pa_table = pa.table(pa_columns, schema=pa_schema)

    # Uniqueness check before write
    df_check = pa_table.select(["frame_id", "det_idx"]).to_pandas()
    dupes = df_check.duplicated().sum()
    if dupes > 0:
        raise RuntimeError(
            f"[Stage 2b] LOUD-FAIL: {dupes} duplicate (frame_id, det_idx) keys in output. "
            "This is a bug in the NMS input or row ordering logic."
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa_table, str(out_path))

    # Schema validation (column existence + non-empty) — after write so table is still intact
    from src.exp_det_track.utils import validate_schema as _validate_schema, STAGE_SCHEMAS
    if "stage_2b" in STAGE_SCHEMAS:
        _validate_schema(pa_table.to_pandas(), "stage_2b")

    size_mb = out_path.stat().st_size / 1e6
    _log.info(
        "[Stage 2b] Written: %s  rows=%d  valid=%d  size=%.1f MB  "
        "num_parts=%d  embed_dim=%d",
        out_path, n_kept, n_valid, size_mb, num_parts, embed_dim,
    )
    _log.info(
        "[Stage 2b] Pin these in .env: REID_NUM_PARTS=%d  REID_EMBED_DIM=%d",
        num_parts, embed_dim,
    )

    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Stage 2b: ReID embedding precompute")
    parser.add_argument("--video",  required=True, help="Path to source video")
    parser.add_argument("--exp-id", default=None,  help="Experiment ID (default: from config)")
    parser.add_argument("--force",  action="store_true", help="Force re-run even if checkpoint exists")
    args = parser.parse_args()

    out = run(video_path=args.video, exp_id=args.exp_id, force_rerun=args.force or None)
    print(f"Stage 2b complete -> {out}")

# scripts/probe_bpbreid/probe_lib.py
# THROWAWAY probe harness — FINDINGS §13 / NEXT_STEPS #7 BPBReID interim probe.
# Self-contained. Imports (does NOT copy-edit) Stage 2b logic. Zero edits to the
# core pipeline. Nothing here is imported by src/.
#
# Method-reuse from src/exp_det_track/stage_2b_embed.py:
#   _infer_arch_from_checkpoint, _parse_probe_output,
#   _extract_parts_and_visibility, _preprocess_crop
# The shipped _load_prtreid_model validates against config pins
# (REID_NUM_PARTS/REID_EMBED_DIM = 1/256 for the sports model) and uses the
# config's fixed input size — both wrong for the 5/8-part probe checkpoints — so
# we keep the IMPORTABLE pieces and write a thin LOCAL load wrapper here that
# mirrors it minus the sports-config pins. The source is NOT edited.

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch  # before pandas (Windows MKL DLL ordering, as Stage 2b notes)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Importable, side-effect-free helpers from the shipped stage (method reuse).
from src.exp_det_track.stage_2b_embed import (  # noqa: E402
    _infer_arch_from_checkpoint,
    _parse_probe_output,
    _extract_parts_and_visibility,
    _preprocess_crop,
)

PARTS_KEY = "parts"


# ---------------------------------------------------------------------------
# Local model load wrapper (mirrors stage_2b._load_prtreid_model, minus the
# sports-only config-pin validation and the config-fixed input size).
# ---------------------------------------------------------------------------

def load_bpbreid_model(model_path: Path, hrnet_path: Path, device: torch.device):
    """
    Load a BPBReID checkpoint inference-only (eval, no_grad) using its OWN
    embedded yacs config (authoritative for num_parts/embed_dim/input size).
    Returns (model, num_parts, embed_dim, in_h, in_w, cfg).
    """
    from prtreid.models import build_model
    from prtreid.utils import load_pretrained_weights

    num_parts, embed_dim, cfg = _infer_arch_from_checkpoint(model_path)
    if cfg is None:
        raise RuntimeError(f"[probe] {model_path.name}: no embedded config; refusing to guess.")

    in_h = int(cfg.data.height)
    in_w = int(cfg.data.width)

    cfg.model.pretrained = False
    cfg.model.bpbreid.hrnet_pretrained_path = str(hrnet_path.parent) + "/"

    model = build_model(
        name          = "bpbreid",
        loss          = "part_based",
        pretrained    = False,
        num_classes   = 1,            # id/role/team heads discarded on load (expected)
        use_gpu       = (device.type == "cuda"),
        pooling       = cfg.model.bpbreid.pooling,
        normalization = cfg.model.bpbreid.normalization,
        last_stride   = cfg.model.bpbreid.last_stride,
        config        = cfg,
    )
    load_pretrained_weights(model, str(model_path))
    model = model.to(device).eval()

    # Probe forward — confirm (K, D) against config (LOUD on mismatch).
    probe = torch.zeros(1, 3, in_h, in_w, device=device)
    with torch.no_grad():
        out = model(probe)
    pk, pd = _parse_probe_output(out)
    if pk != num_parts or pd != embed_dim:
        raise RuntimeError(
            f"[probe] {model_path.name}: config says (K={num_parts}, D={embed_dim}) "
            f"but probe forward gave (K={pk}, D={pd})."
        )
    return model, num_parts, embed_dim, in_h, in_w, cfg


# ---------------------------------------------------------------------------
# Per-track aggregation (visibility-weighted mean over a track's frames).
# ---------------------------------------------------------------------------

def aggregate_single_vector(embeddings: np.ndarray, visibilities: np.ndarray) -> np.ndarray:
    """
    Arm A (1-part) aggregate — EXACTLY as s8_verify_b2_baseline.phase3_job2:
    visibility-weighted mean over frames, then L2-normalize. Returns (D,).
    embeddings: (n_frames, D)   visibilities: (n_frames, 1)
    """
    vw = np.clip(visibilities.flatten(), 0, 1)
    if vw.sum() < 1e-9:
        vw = np.ones(len(vw))
    agg = np.average(embeddings, axis=0, weights=vw)
    n = np.linalg.norm(agg)
    return agg / n if n > 1e-9 else agg


def aggregate_parts(embeddings: np.ndarray, visibilities: np.ndarray):
    """
    Multi-part aggregate (arms B/C). Per part k: visibility-weighted mean over the
    track's frames of that part's embedding, then L2-normalize per part.
    embeddings:   (n_frames, K, D)
    visibilities: (n_frames, K)
    Returns:
      parts_agg: (K, D) per-part L2-normalized track embedding
      parts_vis: (K,)   per-part track visibility (mean over frames, continuous)
    """
    vis = np.clip(visibilities, 0, 1)              # (n, K)
    K, D = embeddings.shape[1], embeddings.shape[2]
    parts_agg = np.zeros((K, D), dtype=np.float32)
    for k in range(K):
        w = vis[:, k]
        if w.sum() < 1e-9:
            w = np.ones(len(w))
        ak = np.average(embeddings[:, k, :], axis=0, weights=w)
        n = np.linalg.norm(ak)
        parts_agg[k] = ak / n if n > 1e-9 else ak
    parts_vis = vis.mean(axis=0)                   # (K,)
    return parts_agg, parts_vis


# ---------------------------------------------------------------------------
# Pairwise similarity.
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def part_visibility_sim(
    qa: np.ndarray, qv: np.ndarray,
    ga: np.ndarray, gv: np.ndarray,
    vis_thresh: float = 0.5,
) -> Optional[float]:
    """
    Mirror BPBReID's TEST distance with testing_binary_visibility_score=True
    (mask_filtering_threshold=0.5): binarize per-part visibility, keep only
    MUTUALLY-visible parts, average per-part cosine over them ('mean' combine).
    Returns SIMILARITY = mean_k(cos_k) over mutually-visible parts (higher = closer),
    parity with arm A's cosine. None when no part is mutually visible.
      qa,ga: (K, D) per-part L2-normalized embeddings
      qv,gv: (K,)   per-part track visibility (continuous; binarized here)
    """
    mq = qv > vis_thresh
    mg = gv > vis_thresh
    mutual = mq & mg
    if not mutual.any():
        return None
    cos_k = np.sum(qa[mutual] * ga[mutual], axis=1)   # per-part cosine (unit vecs)
    return float(cos_k.mean())

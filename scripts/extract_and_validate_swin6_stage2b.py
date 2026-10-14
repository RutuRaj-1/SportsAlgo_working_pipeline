#!/usr/bin/env python3
"""
scripts/extract_and_validate_swin6_stage2b.py
Extract and validate genuine Swin6 embeddings for the full video (Phase 5).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Configure environment BEFORE importing config
os.environ["REID_EMBED_ENABLED"] = "1"
os.environ["REID_BACKEND"] = "bpbreid_swin6_candidate"
os.environ["REID_BATCH_SIZE"] = "32"
os.environ["VRAM_SAFETY_MARGIN_GB"] = "1.0"
os.environ["VRAM_CAP_GB"] = "8.0"
os.environ["PIPELINE_FORCE_RERUN"] = "1"

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.config import REID_WEIGHT_REGISTRY
from src.exp_det_track import stage_2b_embed


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def main():
    video_path = _REPO_ROOT / "test_video.mp4"
    nms_dir = _REPO_ROOT / "data" / "experiments" / "exp_test_local" / "pipeline"
    out_dir = _REPO_ROOT / "data" / "experiments" / "c3_swin6_test1" / "pipeline"
    report_path = _REPO_ROOT / "docs" / "reports" / "branch3_embedding_validation.json"

    print("=================================================================")
    print("PHASE 5: STAGE 2B SWIN6 EMBEDDING EXTRACTION")
    print("=================================================================")
    print(f"Video Path:    {video_path}")
    print(f"NMS Dir:       {nms_dir}")
    print(f"Output Dir:    {out_dir}")
    print(f"CUDA Device:   {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=================================================================")

    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    out_pq = stage_2b_embed.run(
        video_path=str(video_path),
        nms_dir=nms_dir,
        out_dir=out_dir,
        force_rerun=True,
    )
    duration = time.perf_counter() - t0
    print(f"[Stage 2b] Completed extraction in {duration:.2f}s -> {out_pq}")

    # =========================================================================
    # Validation Suite
    # =========================================================================
    print("\nRunning comprehensive embedding validation suite...")
    assert out_pq.exists(), f"Output parquet {out_pq} does not exist!"

    df_nms = pd.read_parquet(nms_dir / "stage_2_nms_detections.parquet")
    kept_nms = df_nms[df_nms["nms_kept"] == True].copy()
    n_kept_nms = len(kept_nms)

    emb_table = pq.read_table(out_pq)
    df_emb = emb_table.to_pandas()
    n_emb = len(df_emb)

    print(f"NMS total rows: {len(df_nms)}, NMS kept rows: {n_kept_nms}")
    print(f"Embedding table rows: {n_emb}")
    assert n_emb == n_kept_nms, f"Row count mismatch: expected {n_kept_nms}, got {n_emb}"

    # 1. Key Alignment & Uniqueness
    nms_keys = list(zip(kept_nms["frame_id"].astype(int), kept_nms["det_idx"].astype(int)))
    emb_keys = list(zip(df_emb["frame_id"].astype(int), df_emb["det_idx"].astype(int)))

    nms_key_set = set(nms_keys)
    emb_key_set = set(emb_keys)

    assert len(nms_keys) == len(nms_key_set), "Duplicate keys in NMS kept detections!"
    assert len(emb_keys) == len(emb_key_set), "Duplicate keys in Embedding output!"
    assert nms_key_set == emb_key_set, "Set of (frame_id, det_idx) keys do not match exactly!"
    assert nms_keys == emb_keys, "Order of keys between NMS kept detections and Embedding table mismatch!"
    print(" [PASS] Key alignment & 1:1 bijection verified.")

    # 2. Dimensions & Validity
    n_valid = int(df_emb["embed_valid"].sum())
    valid_rows = df_emb[df_emb["embed_valid"]].copy()
    print(f"Embed valid rows: {n_valid} / {n_emb} ({n_valid/n_emb*100:.1f}%)")
    assert n_valid > 0, "No valid embeddings produced!"

    # Check embedding vector dimensions and finite values
    first_emb = valid_rows["embedding"].iloc[0]
    first_vis = valid_rows["part_visibility"].iloc[0]
    assert len(first_emb) == 3072, f"Expected embedding length 3072, got {len(first_emb)}"
    assert len(first_vis) == 6, f"Expected visibility length 6, got {len(first_vis)}"
    print(f" [PASS] Dimensions verified: embedding={len(first_emb)} (6x512), visibility={len(first_vis)} (6).")

    # Sample check across valid embeddings
    all_lengths_emb = df_emb["embedding"].apply(len)
    all_lengths_vis = df_emb["part_visibility"].apply(len)
    assert (all_lengths_emb == 3072).all(), "Not all embeddings have length 3072!"
    assert (all_lengths_vis == 6).all(), "Not all visibility vectors have length 6!"
    print(" [PASS] Uniform embedding and visibility vector lengths across all rows.")

    # Check finite values in valid rows
    valid_embs = np.stack(valid_rows["embedding"].values)
    valid_viss = np.stack(valid_rows["part_visibility"].values)

    assert np.isfinite(valid_embs).all(), "Non-finite values found in valid embeddings!"
    assert np.isfinite(valid_viss).all(), "Non-finite values found in valid visibility vectors!"
    assert (valid_viss >= 0.0).all(), "Negative visibility values found!"
    print(" [PASS] Finite and non-negative values verified across all valid embeddings.")

    # Check skipped reasons
    skip_counts = df_emb[~df_emb["embed_valid"]]["embed_skip_reason"].value_counts().to_dict()
    print(f"Skip reasons breakdown: {skip_counts}")

    out_hash = sha256_file(out_pq)
    print(f"Output Parquet SHA256: {out_hash}")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 5 - Stage 2b Swin6 Embedding Extraction",
        "video_path": str(video_path),
        "nms_source": str(nms_dir / "stage_2_nms_detections.parquet"),
        "output_parquet": str(out_pq),
        "output_sha256": out_hash,
        "duration_seconds": round(duration, 2),
        "total_nms_rows": len(df_nms),
        "kept_nms_rows": n_kept_nms,
        "embedding_rows": n_emb,
        "embed_valid_rows": n_valid,
        "embed_valid_percent": round(n_valid / n_emb * 100, 2),
        "num_parts": 6,
        "embed_dim": 512,
        "total_embedding_dim": 3072,
        "part_visibility_dim": 6,
        "skip_reasons": skip_counts,
        "all_valid_finite": True,
        "key_alignment_verified": True,
        "status": "PASSED",
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Validation report saved to: {report_path}")
    print("=================================================================")
    print("PHASE 5 COMPLETE: SUCCESS")
    print("=================================================================")


if __name__ == "__main__":
    main()

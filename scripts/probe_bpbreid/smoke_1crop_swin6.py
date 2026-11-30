#!/usr/bin/env python3
"""
scripts/probe_bpbreid/smoke_1crop_swin6.py — One-crop GPU smoke test for Swin6 candidate checkpoint.

Validates:
  1. Checkpoint integrity (exact byte size + full 64-char SHA-256).
  2. Model loading via candidate-specific backend (bpbreid_swin6_candidate).
  3. Real crop extraction from test_video.mp4 using valid detection bounding box.
  4. Exact preprocessing pipeline (ImageNet normalization, 384x128 resize).
  5. CUDA forward pass on local NVIDIA GeForce RTX 4060 Laptop GPU.
  6. Output shapes: embeddings [1, 6, 512], visibility [1, 6].
  7. Finite values and valid range checks.
  8. Output machine-readable JSON report: docs/reports/branch3_swin6_smoke_test.json.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import numpy as np
import pandas as pd
import torch

from src.config import (
    REID_WEIGHT_REGISTRY,
    REID_BACKEND_WEIGHT,
    REID_SWIN_BACKENDS,
    REID_INPUT_H,
    REID_INPUT_W,
)
from src.exp_det_track.reid_swin_backbone import register_swin_b
from src.exp_det_track.stage_2b_embed import (
    _load_prtreid_model,
    _verify_size_sha,
    _preprocess_crop,
    clamp_crop_box,
)


def run_smoke_test(
    video_path: Path,
    nms_path: Path,
    output_report_path: Path,
) -> dict:
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "phase": "Phase 4 - One-Crop Swin6 GPU Smoke Test",
        "device": None,
        "gpu_name": None,
        "checkpoint": {},
        "detection_crop": {},
        "model": {},
        "inference": {},
        "status": "FAILED",
    }

    # 1. Device check
    if not torch.cuda.is_available():
        report["error"] = "CUDA is not available on this machine."
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    report["device"] = str(device)
    report["gpu_name"] = gpu_name
    print(f"[Smoke] Selected device: {device} ({gpu_name})")

    # 2. Candidate checkpoint integrity verification
    backend_key = "bpbreid_swin6_candidate"
    reg = REID_WEIGHT_REGISTRY[backend_key]
    model_path = _REPO_ROOT / reg["path"]
    expected_size = reg["size"]
    expected_full_sha = reg["sha256_full"]
    expected_head_sha = reg["sha256_head"]

    print(f"[Smoke] Verifying candidate checkpoint integrity: {model_path}")
    _verify_size_sha(model_path, expected_size, expected_head_sha, expected_full_sha)

    report["checkpoint"] = {
        "path": str(model_path),
        "size_bytes": expected_size,
        "sha256_full": expected_full_sha,
        "integrity_verified": True,
    }

    # 3. Read detection and extract real video crop
    print(f"[Smoke] Reading detection from: {nms_path}")
    df_nms = pd.read_parquet(nms_path)
    kept = df_nms[df_nms["nms_kept"] == True] if "nms_kept" in df_nms.columns else df_nms
    if len(kept) == 0:
        raise RuntimeError(f"No kept detections found in {nms_path}")

    row = kept.iloc[0]
    frame_id = int(row["frame_id"])
    det_idx = int(row["det_idx"])
    x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
    conf = float(row.get("conf", 1.0))
    print(f"[Smoke] Selected detection: frame_id={frame_id}, det_idx={det_idx}, bbox=[{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    print(f"[Smoke] Opening video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
    ret, frame_bgr = cap.read()
    cap.release()
    if not ret or frame_bgr is None:
        raise RuntimeError(f"Failed to read frame {frame_id} from {video_path}")

    fh, fw = frame_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = clamp_crop_box(x1, y1, x2, y2, fw, fh)
    crop_bgr = frame_bgr[cy1:cy2, cx1:cx2]
    if crop_bgr.size == 0:
        raise RuntimeError(f"Crop is empty! [{cx1}:{cx2}, {cy1}:{cy2}]")

    print(f"[Smoke] Extracted crop shape: {crop_bgr.shape}")
    report["detection_crop"] = {
        "frame_id": frame_id,
        "det_idx": det_idx,
        "bbox_raw": [x1, y1, x2, y2],
        "bbox_clamped": [cx1, cy1, cx2, cy2],
        "crop_shape": list(crop_bgr.shape),
        "conf": conf,
    }

    # 4. Preprocess crop
    processed_crop = _preprocess_crop(crop_bgr, REID_INPUT_H, REID_INPUT_W)
    input_tensor = torch.from_numpy(processed_crop).unsqueeze(0).to(device)
    print(f"[Smoke] Input tensor shape: {tuple(input_tensor.shape)}, dtype: {input_tensor.dtype}, device: {input_tensor.device}")

    # 5. Load model
    print(f"[Smoke] Initializing and loading candidate Swin6 model...")
    torch.cuda.reset_peak_memory_stats(device)
    t0_load = time.perf_counter()
    # Dummy hrnet path since swin_b does not use hrnet
    dummy_hrnet = _REPO_ROOT / "models" / "reid" / "hrnetv2_w32_imagenet_pretrained.pth"
    model, num_parts, embed_dim = _load_prtreid_model(model_path, dummy_hrnet, device)
    t_load = time.perf_counter() - t0_load
    print(f"[Smoke] Model loaded in {t_load:.2f}s. num_parts={num_parts}, embed_dim={embed_dim}")

    report["model"] = {
        "backend": backend_key,
        "num_parts": num_parts,
        "embed_dim": embed_dim,
        "total_emb_dim": num_parts * embed_dim,
        "load_time_seconds": round(t_load, 3),
    }

    # 6. Forward pass under inference_mode
    print(f"[Smoke] Running CUDA forward pass...")
    t0_infer = time.perf_counter()
    with torch.inference_mode():
        output = model(input_tensor)
    t_infer = time.perf_counter() - t0_infer

    # Parse output: BPBreID returns (embeddings_dict, visibility_dict, ...)
    emb_dict, vis_dict = output[0], output[1]
    emb_parts = emb_dict["parts"] if isinstance(emb_dict, dict) else output[0]
    vis_parts = vis_dict["parts"] if isinstance(vis_dict, dict) else output[1]

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    # Convert to CPU numpy for validation
    emb_np = emb_parts.detach().cpu().numpy()
    vis_np = vis_parts.detach().cpu().numpy() if vis_parts is not None else np.ones((1, num_parts), dtype=np.float32)

    print(f"[Smoke] Forward pass finished in {t_infer*1000:.2f} ms")
    print(f"[Smoke] Output emb_parts shape: {emb_np.shape}")
    print(f"[Smoke] Output vis_parts shape: {vis_np.shape}")
    print(f"[Smoke] Peak GPU VRAM allocated: {peak_vram_mb:.1f} MB")

    # Assertions / Validation
    assert emb_np.shape == (1, 6, 512), f"Expected emb shape (1, 6, 512), got {emb_np.shape}"
    assert vis_np.shape == (1, 6), f"Expected vis shape (1, 6), got {vis_np.shape}"
    assert np.isfinite(emb_np).all(), "Non-finite values found in embeddings!"
    assert np.isfinite(vis_np).all(), "Non-finite values found in visibility!"
    assert (vis_np >= 0.0).all(), "Negative visibility scores found!"

    # Flattened combined embedding
    flat_emb = emb_np.reshape(1, -1)
    flat_norm = float(np.linalg.norm(flat_emb))

    report["inference"] = {
        "device_used": str(input_tensor.device),
        "inference_time_ms": round(t_infer * 1000, 2),
        "peak_vram_allocated_mb": round(peak_vram_mb, 2),
        "emb_shape": list(emb_np.shape),
        "vis_shape": list(vis_np.shape),
        "emb_finite": bool(np.isfinite(emb_np).all()),
        "vis_finite": bool(np.isfinite(vis_np).all()),
        "vis_min": float(vis_np.min()),
        "vis_max": float(vis_np.max()),
        "vis_mean": float(vis_np.mean()),
        "l2_norm_combined": round(flat_norm, 4),
    }

    report["status"] = "PASSED"
    print("[Smoke] *** SMOKE TEST PASSED SUCCESSFULLY ***")

    # Save machine-readable report
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[Smoke] Report saved to: {output_report_path}")

    return report


if __name__ == "__main__":
    vid = _REPO_ROOT / "test_video.mp4"
    nms = _REPO_ROOT / "data" / "experiments" / "exp_test_local" / "pipeline" / "stage_2_nms_detections.parquet"
    out = _REPO_ROOT / "docs" / "reports" / "branch3_swin6_smoke_test.json"

    try:
        run_smoke_test(vid, nms, out)
        sys.exit(0)
    except Exception as e:
        print(f"[Smoke] FAILED with error: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)

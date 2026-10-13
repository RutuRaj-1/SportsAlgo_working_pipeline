#!/usr/bin/env python3
"""
scripts/preflight_check.py — verify deps + pipeline modules load before a full run.

Run on the pod (venv active) BEFORE the first pipeline run to catch missing deps,
broken ops, or absent weights WITHOUT burning a full GPU run.

    python scripts/preflight_check.py                  # CUDA missing => WARN (local CPU dry-check)
    python scripts/preflight_check.py --require-cuda    # CUDA missing => FAIL (use on the pod)
    python scripts/preflight_check.py --skip-reid       # skip prtreid/Stage-2b checks

Exit code 0 = all required checks passed; non-zero = at least one FAIL.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

_RESULTS: list[tuple[str, str, str]] = []  # (name, status, detail); status in OK/WARN/FAIL


def _emit(name: str, status: str, detail: str = "") -> None:
    tag = {"OK": "[ OK ]", "WARN": "[WARN]", "FAIL": "[FAIL]"}[status]
    line = f"{tag}  {name}"
    if detail:
        line += f"  —  {detail}"
    print(line, flush=True)
    _RESULTS.append((name, status, detail))


def check(name: str, fn, *, fatal: bool = True) -> None:
    """Run fn(); OK on return, else WARN/FAIL depending on `fatal`."""
    try:
        detail = fn() or ""
        _emit(name, "OK", str(detail))
    except Exception as e:  # noqa: BLE001 — preflight must catch everything
        _emit(name, "FAIL" if fatal else "WARN", f"{type(e).__name__}: {e}")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def _core_imports() -> str:
    import torch, torchvision, cv2, numpy, pandas, pyarrow, scipy, ultralytics  # noqa: F401
    return (f"torch {torch.__version__} | tv {torchvision.__version__} | "
            f"cv2 {cv2.__version__} | np {numpy.__version__} | pd {pandas.__version__} | "
            f"pa {pyarrow.__version__} | ultralytics {ultralytics.__version__}")


def _boto3_import() -> str:
    import boto3  # noqa: F401
    return f"boto3 {boto3.__version__}"


def _torchvision_nms() -> str:
    """Stage 2 uses torchvision.ops.nms — the classic torch/torchvision mismatch break."""
    import torch
    import torchvision
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=torch.float32)
    scores = torch.tensor([0.9, 0.8, 0.7])
    keep = torchvision.ops.nms(boxes, scores, 0.5)
    if keep.numel() < 1:
        raise RuntimeError("nms returned empty")
    return f"nms kept {keep.numel()} boxes"


def _torch_numpy_bridge() -> str:
    """torch 2.2 built against NumPy 1.x breaks if NumPy 2.x is installed
    ('_ARRAY_API not found'); torch.from_numpy()/.numpy() then fail. Stage 2b calls
    torch.from_numpy() every batch, so test the bridge directly."""
    import numpy as np
    import torch
    a = np.zeros((2, 3), dtype=np.float32)
    t = torch.from_numpy(a)            # fails outright if the numpy bridge is dead
    back = t.numpy()                   # round-trip the other way too
    if back.shape != (2, 3):
        raise RuntimeError("from_numpy/.numpy() round-trip mismatch")
    return f"torch.from_numpy OK (numpy {np.__version__}, torch {torch.__version__})"


def _parquet_fp16_roundtrip() -> str:
    """Stage 2b writes list<float16> embedding columns — confirm pyarrow handles it."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import tempfile, os
    emb = [np.zeros(256, dtype=np.float16), np.ones(256, dtype=np.float16)]
    tbl = pa.table({
        "frame_id": pa.array([0, 1], type=pa.int64()),
        "embedding": pa.array(emb, type=pa.list_(pa.float16())),
        "embed_valid": pa.array([True, False]),
    })
    fd, path = tempfile.mkstemp(suffix=".parquet")
    os.close(fd)
    try:
        pq.write_table(tbl, path)
        back = pq.read_table(path)
        if back.num_rows != 2 or back.schema.field("embedding").type != pa.list_(pa.float16()):
            raise RuntimeError("roundtrip schema/row mismatch")
    finally:
        os.unlink(path)
    return "list<float16> write+read OK"


def _import_pipeline_modules() -> str:
    """Import config + every stage_*.py + run + tracker submodules; catch import-time errors."""
    mods = ["src.config", "src.exp_det_track.utils", "src.exp_det_track.run"]
    stage_files = sorted((REPO / "src" / "exp_det_track").glob("stage_*.py"))
    mods += [f"src.exp_det_track.{f.stem}" for f in stage_files]
    tracker_files = sorted((REPO / "src" / "exp_det_track" / "tracker").glob("*.py"))
    mods += [f"src.exp_det_track.tracker.{f.stem}" for f in tracker_files
             if f.stem != "__init__"]
    failed = []
    for m in mods:
        try:
            importlib.import_module(m)
        except Exception as e:  # noqa: BLE001
            failed.append(f"{m} ({type(e).__name__}: {e})")
    if failed:
        raise RuntimeError("import failures: " + "; ".join(failed))
    return f"{len(mods)} modules imported (config + {len(stage_files)} stages + tracker)"


def _cuda_status(require: bool):
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        return f"CUDA OK — {name}, {vram:.0f} GB"
    msg = "CUDA NOT available — GPU stages (Stage 1 detect, GPU ReID) will fail on the pod"
    if require:
        raise RuntimeError(msg)
    raise RuntimeError(msg + " (expected on a local CPU box)")


def _yolo_load_and_infer() -> str:
    """Stage 1: load YOLO weights and run one dummy inference on the active device."""
    import numpy as np
    import torch
    from ultralytics import YOLO
    model_path = REPO / "models" / "yolo26l.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_path} missing — pull from S3 (pod_inputs_s3.py pull)")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path))
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    model.predict(dummy, device=device, verbose=False)
    return f"YOLO loaded + 1 inference on {device}"


def _files_present() -> str:
    wanted = {
        "models/yolo26l.pt": "Stage 1 detector",
        "data/test/test_1.mp4": "source video",
        "models/reid/prtreid-soccernet-baseline.pth.tar": "ReID checkpoint",
        "models/reid/hrnetv2_w32_imagenet_pretrained.pth": "ReID backbone",
    }
    missing = [f"{p} ({why})" for p, why in wanted.items() if not (REPO / p).exists()]
    if missing:
        raise FileNotFoundError("missing (pull from S3): " + "; ".join(missing))
    return f"all {len(wanted)} input files present"


def _prtreid_import() -> str:
    from prtreid.models import build_model  # noqa: F401
    from prtreid.utils import load_pretrained_weights  # noqa: F401
    import prtreid  # noqa: F401
    return "prtreid build_model + load_pretrained_weights importable"


def _stage2b_import() -> str:
    import src.exp_det_track.stage_2b_embed  # noqa: F401
    return "stage_2b_embed imports (torch-before-pandas order OK)"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Pre-flight dependency + pipeline check")
    ap.add_argument("--require-cuda", action="store_true", help="FAIL (not WARN) if CUDA absent")
    ap.add_argument("--skip-reid", action="store_true", help="skip prtreid / Stage-2b checks")
    ap.add_argument("--skip-yolo", action="store_true", help="skip YOLO load+infer (faster)")
    args = ap.parse_args()

    print("\n=== football_vision preflight check ===\n")

    check("core imports (torch/tv/cv2/np/pd/pa/scipy/ultralytics)", _core_imports)
    check("boto3 (S3 sync)", _boto3_import, fatal=False)
    check("CUDA available", lambda: _cuda_status(args.require_cuda),
          fatal=args.require_cuda)
    check("torchvision::nms op (Stage 2)", _torchvision_nms)
    check("torch<->numpy bridge (numpy<2 vs torch 2.2)", _torch_numpy_bridge)
    check("parquet list<float16> roundtrip (Stage 2b)", _parquet_fp16_roundtrip)
    check("pipeline module imports (config + stages + tracker)", _import_pipeline_modules)
    check("input files present", _files_present, fatal=False)

    if not args.skip_yolo:
        check("YOLO load + dummy inference (Stage 1)", _yolo_load_and_infer)

    if not args.skip_reid:
        check("prtreid import (Stage 2b)", _prtreid_import)
        check("stage_2b_embed import", _stage2b_import)

    # Summary
    n_fail = sum(1 for _, s, _ in _RESULTS if s == "FAIL")
    n_warn = sum(1 for _, s, _ in _RESULTS if s == "WARN")
    n_ok = sum(1 for _, s, _ in _RESULTS if s == "OK")
    print(f"\n=== summary: {n_ok} OK, {n_warn} WARN, {n_fail} FAIL ===")
    if n_fail:
        print("PIPELINE NOT READY — fix the FAIL items above.\n")
        sys.exit(1)
    if n_warn:
        print("Ready, with warnings (e.g. CPU box, or inputs not pulled yet).\n")
    else:
        print("All checks passed — pipeline ready.\n")


if __name__ == "__main__":
    main()

# src/exp_det_track/utils.py

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd



def pipeline_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "[%(asctime)s][%(name)s][%(levelname)s] %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


_log = pipeline_logger(__name__)



def vram_report(batch_size: int, img_size: int, device: int = 0) -> Dict[str, float]:
    try:
        import torch
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    except Exception as exc:
        _log.warning("[VRAM] torch.cuda.mem_get_info failed: %s — returning zeros", exc)
        return {"free_gb": 0.0, "total_gb": 0.0, "used_gb": 0.0, "available_gb": 0.0}

    free_gb = free_bytes / 1e9
    total_gb = total_bytes / 1e9
    used_gb = total_gb - free_gb

    # Import cap/margin from config (imported late to avoid circular at module level)
    from src.config import VRAM_CAP_GB, VRAM_SAFETY_MARGIN_GB
    available_gb = min(free_gb, VRAM_CAP_GB) - VRAM_SAFETY_MARGIN_GB

    _log.info(
        "[VRAM] device=%d  total=%.1f GB  used=%.1f GB  free=%.1f GB  "
        "cap=%.1f GB  margin=%.1f GB  available=%.1f GB  "
        "batch_size=%d  img_size=%d",
        device, total_gb, used_gb, free_gb,
        VRAM_CAP_GB, VRAM_SAFETY_MARGIN_GB, available_gb,
        batch_size, img_size,
    )

    return {
        "free_gb": free_gb,
        "total_gb": total_gb,
        "used_gb": used_gb,
        "available_gb": available_gb,
    }


def estimate_batch_size(
    img_size: int = 1920,
    device: int = 0,
    per_frame_gb: float = 2.0,
    max_cap: int = 32,
) -> int:
    """
    Compute the largest safe batch size given current free VRAM.

    Strategy (avoids starvation while maximising GPU utilisation):
      1. headroom = free_vram - model_vram - VRAM_SAFETY_MARGIN_GB
         We use *actual* free VRAM here, not VRAM_CAP_GB.  VRAM_CAP_GB was
         originally a guard against the full card being monopolised; using it
         as a batch cap was incorrectly limiting batch=4 on a 51 GB GPU.
      2. auto_batch = floor(headroom / per_frame_gb)   (scales with resolution)
      3. If DETECT_BATCH_SIZE > 0 it acts as an *explicit* user override
         (upper-bound only); if it equals the sentinel default (4) we ignore
         it so the VRAM maths drives the decision.
      4. Hard ceiling: max_cap=32 (sanity guard against extreme values).
    """
    try:
        import torch
        from src.config import VRAM_SAFETY_MARGIN_GB, DETECT_BATCH_SIZE

        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        free_gb   = free_bytes / 1e9
        total_gb  = total_bytes / 1e9

        # Model VRAM: measured from torch.cuda.memory_allocated (after model load)
        model_vram_gb = torch.cuda.memory_allocated(device) / 1e9

        # Scale per-frame estimate linearly with resolution squared
        scaled_per_frame_gb = per_frame_gb * (img_size / 1920.0) ** 2

        # headroom = free - model already loaded - safety cushion
        # We do NOT subtract VRAM_CAP_GB here; that cap exists to prevent the
        # model from being starved at load time, not to cap inference batches.
        headroom_gb = free_gb - model_vram_gb - VRAM_SAFETY_MARGIN_GB

        if headroom_gb <= 0:
            raise RuntimeError(
                f"[CRITICAL] VRAM insufficient after safety margin: "
                f"free={free_gb:.1f} GB  model={model_vram_gb:.1f} GB  "
                f"margin={VRAM_SAFETY_MARGIN_GB} GB  headroom={headroom_gb:.1f} GB. "
                "Lower VRAM_SAFETY_MARGIN_GB or free GPU memory."
            )

        auto_batch = max(1, int(headroom_gb / scaled_per_frame_gb))

        # DETECT_BATCH_SIZE == 4 is the config default/sentinel.
        # Treat it as "no explicit user cap" — let VRAM maths decide.
        # Only honour it as an upper-bound if the user deliberately raised it.
        _BATCH_SENTINEL = 4
        if DETECT_BATCH_SIZE > _BATCH_SENTINEL:
            # Explicit user override — respect it, bypassing the conservative auto_batch
            batch_size = min(DETECT_BATCH_SIZE, max_cap)
            cap_label  = f"user_override={DETECT_BATCH_SIZE}"
        else:
            # Default sentinel — let auto-batch drive, only apply hard ceiling
            batch_size = min(auto_batch, max_cap)
            cap_label  = f"auto (sentinel={_BATCH_SENTINEL} ignored)"

        _log.info(
            "[BatchSize] free=%.1f GB  model=%.1f GB  margin=%.1f GB  "
            "headroom=%.1f GB  per_frame=%.2f GB (img=%dpx)  "
            "→ auto_batch=%d  cap=%s  chosen=%d",
            free_gb, model_vram_gb, VRAM_SAFETY_MARGIN_GB,
            headroom_gb, scaled_per_frame_gb, img_size,
            auto_batch, cap_label, batch_size,
        )
        return batch_size

    except RuntimeError:
        raise  # re-raise VRAM-insufficient errors without swallowing
    except Exception as exc:
        _log.warning(
            "[BatchSize] Auto-sizing failed (%s) — falling back to batch_size=1", exc
        )
        return 1



def get_checkpoint_dir(exp_id: Optional[str] = None) -> Path:
    from src.config import PIPELINE_CHECKPOINT_DIR, PIPELINE_EXP_ID

    # Use explicit override if set (always check live environment variable first)
    env_ckpt = os.getenv("PIPELINE_CHECKPOINT_DIR", PIPELINE_CHECKPOINT_DIR)
    if env_ckpt:
        ckpt_dir = Path(env_ckpt)
    else:
        resolved_exp_id = exp_id or PIPELINE_EXP_ID
        # Derive repo root from this file: src/exp_det_track/utils.py -> repo root is 2 levels up
        _repo_root = Path(__file__).resolve().parents[2]
        ckpt_dir = _repo_root / "data" / "experiments" / resolved_exp_id / "pipeline"

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    return ckpt_dir



# Required columns per stage output — add new stages here as they are built
STAGE_SCHEMAS: Dict[str, List[str]] = {
    "stage_1": ["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf"],
    "stage_2": ["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf", "nms_kept"],
    "stage_2b": ["frame_id", "det_idx", "embedding", "part_visibility", "embed_valid", "embed_skip_reason"],
    "stage_3": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"],
    "stage_4": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"],
    "stage_5": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"],  # box_source introduced here
    "stage_6": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"],  # propagated to stage 6
    "stage_7": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "is_synthetic", "box_source", "src_det_idx"],
    "stage_8": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "is_synthetic", "box_source", "src_det_idx"],
    "stage_9": ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf",
                 "is_synthetic", "box_source", "track_confidence", "src_det_idx"],
}


def validate_schema(df: pd.DataFrame, stage: str, allow_extra: bool = True) -> None:
    required = STAGE_SCHEMAS[stage]  # raises KeyError if stage unknown

    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            f"[Schema] {stage}: Missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    if len(df) == 0:
        raise ValueError(f"[Schema] {stage}: DataFrame is empty — stage produced no output.")

    _log.info(
        "[Schema] %s: OK — %d rows, %d columns (required=%d)",
        stage, len(df), len(df.columns), len(required),
    )



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="VRAM check for exp_det_track pipeline")
    parser.add_argument("--vram-check", action="store_true", help="Run VRAM report")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--img-size", type=int, default=1920)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    if args.vram_check:
        report = vram_report(
            batch_size=args.batch_size,
            img_size=args.img_size,
            device=args.device,
        )
        print("\n=== VRAM Report ===")
        for k, v in report.items():
            print(f"  {k:<20}: {v:.2f} GB")

# src/exp_det_track/stage_2_nms.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
import torchvision.ops as tv_ops  # public NMS API

# ---------------------------------------------------------------------------
# Path resolution: add repo root to sys.path if running as __main__
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import NMS_IOU_THRESH, NMS_CONF_THRESH, PIPELINE_FORCE_RERUN
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME = "stage_1_detections.parquet"
STAGE_OUTPUT_FILENAME = "stage_2_nms_detections.parquet"




def _nms_frame(
    frame_df: pd.DataFrame,
    iou_thresh: float,
    conf_thresh: float,
) -> pd.DataFrame:

    # Start with all rows as not-kept
    kept_indices = set()

    # Step 1: conf pre-filter (cheap CPU filter before GPU NMS call)
    conf_mask = frame_df["conf"] >= conf_thresh
    candidates = frame_df[conf_mask]

    if len(candidates) > 0:
        # Build tensors for torchvision.ops.nms
        boxes_t = torch.tensor(
            candidates[["x1", "y1", "x2", "y2"]].values,
            dtype=torch.float32,
        )
        scores_t = torch.tensor(
            candidates["conf"].values,
            dtype=torch.float32,
        )

        # Use the public torchvision.ops.nms() — returns indices of kept boxes
        kept_local_idx = tv_ops.nms(boxes_t, scores_t, iou_thresh).tolist()

        # Map back to original DataFrame indices
        candidate_iloc = candidates.index.tolist()
        kept_indices = {candidate_iloc[i] for i in kept_local_idx}

    # Add nms_kept column
    result = frame_df.copy()
    result["nms_kept"] = result.index.isin(kept_indices)
    return result




def run(
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
) -> Path:

    ckpt_dir = get_checkpoint_dir(exp_id)
    in_path = ckpt_dir / STAGE_INPUT_FILENAME
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 2] Checkpoint found — skipping NMS. Delete %s to re-run.", out_path)
        return out_path

    if not in_path.exists():
        raise FileNotFoundError(
            f"[Stage 2] Stage 1 output not found: {in_path}. Run stage_1_detect.py first."
        )

    _log.info("[Stage 2] Starting NMS. input=%s", in_path)
    _log.info("[Stage 2] iou_thresh=%.2f  conf_thresh=%.2f", NMS_IOU_THRESH, NMS_CONF_THRESH)
    t_start = time.perf_counter()

    # --- Load stage 1 output ---
    df = pd.read_parquet(in_path)
    n_before = len(df)
    _log.info("[Stage 2] Loaded %d detections from stage 1", n_before)

    # Basic schema check on input
    required_input = ["frame_id", "det_idx", "x1", "y1", "x2", "y2", "conf"]
    missing = [c for c in required_input if c not in df.columns]
    if missing:
        raise ValueError(f"[Stage 2] Stage 1 Parquet missing columns: {missing}")

    # --- Per-frame NMS ---
    frame_results = []
    total_frames = df["frame_id"].nunique()
    frames_logged = 0

    for frame_id, frame_df in df.groupby("frame_id", sort=True):
        result = _nms_frame(frame_df, NMS_IOU_THRESH, NMS_CONF_THRESH)
        frame_results.append(result)

        # Heartbeat every 100 frames
        frames_logged += 1
        if frames_logged % 100 == 0:
            n_kept = result["nms_kept"].sum()
            _log.info(
                "[Stage 2] Progress: frame=%d  before=%d  kept=%d  filtered=%d",
                frame_id, len(frame_df), n_kept, len(frame_df) - n_kept,
            )

    # --- Assemble final DataFrame ---
    out_df = pd.concat(frame_results, ignore_index=True)

    # Cast nms_kept to bool (it should be already, but ensure)
    out_df["nms_kept"] = out_df["nms_kept"].astype(bool)

    n_after_nms = out_df["nms_kept"].sum()
    pct_kept = 100.0 * n_after_nms / max(n_before, 1)
    elapsed = time.perf_counter() - t_start

    _log.info(
        "[Stage 2] NMS complete: frames=%d  before=%d  after=%d  kept=%.1f%%  elapsed=%.2fs",
        total_frames, n_before, n_after_nms, pct_kept, elapsed,
    )

    # --- Schema validation ---
    validate_schema(out_df, "stage_2")

    # --- Write Parquet (includes both kept and filtered rows for full traceability) ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 2] ✅ Written: %s  (%d rows total, %d kept, %.1f MB)",
        out_path, len(out_df), n_after_nms, out_path.stat().st_size / 1e6,
    )

    return out_path




def load_nms_detections(exp_id: Optional[str] = None) -> pd.DataFrame:

    ckpt_dir = get_checkpoint_dir(exp_id)
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME
    if not out_path.exists():
        raise FileNotFoundError(f"[Stage 2] NMS output not found: {out_path}")

    df = pd.read_parquet(out_path)
    kept = df[df["nms_kept"]].drop(columns=["nms_kept"]).reset_index(drop=True)
    _log.info("[Stage 2] Loaded %d NMS-kept detections from %s", len(kept), out_path)
    return kept




if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 2: Per-frame NMS on detection cache")
    parser.add_argument("--exp-id", default=None, help="Experiment ID (default: from config)")
    parser.add_argument("--force", action="store_true", help="Force re-run even if checkpoint exists")
    parser.add_argument(
        "--iou-thresh", type=float, default=None,
        help=f"NMS IoU threshold (default: NMS_IOU_THRESH from config = {NMS_IOU_THRESH})",
    )
    parser.add_argument(
        "--conf-thresh", type=float, default=None,
        help=f"Min confidence threshold (default: NMS_CONF_THRESH from config = {NMS_CONF_THRESH})",
    )
    args = parser.parse_args()

    # Allow CLI overrides for quick threshold experiments without env var changes
    if args.iou_thresh is not None:
        import src.config as _cfg
        _cfg.NMS_IOU_THRESH = args.iou_thresh
        _log.info("[Stage 2] CLI override: NMS_IOU_THRESH=%.2f", args.iou_thresh)

    if args.conf_thresh is not None:
        import src.config as _cfg
        _cfg.NMS_CONF_THRESH = args.conf_thresh
        _log.info("[Stage 2] CLI override: NMS_CONF_THRESH=%.2f", args.conf_thresh)

    out = run(exp_id=args.exp_id, force_rerun=args.force or None)
    print(f"Stage 2 complete -> {out}")

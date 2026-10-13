#!/usr/bin/env python3
"""
scripts/run_stage2b_arm.py — STANDALONE Stage 2b for shared-detection arm runs.

Runs Stage 2b ALONE against an EXISTING run's stage_2_nms_detections, writing embeddings to a
NAMED experiment folder, WITHOUT re-running detect/track. This is what lets arms A/B/C see
BYTE-IDENTICAL detections (run detect+NMS once; embed N times, swapping only REID_BACKEND).

Usage:
  python scripts/run_stage2b_arm.py \
      --video   <source.mp4> \
      --from-run <run_id | dir-with-stage_2_nms_detections.parquet> \
      --exp-out  <out_dir | experiment-name> \
      --reid-backend {prtreid | bpbreid_duke5 | bpbreid_occduke8} [--force]

--from-run : existing run id (→ data/experiments/<id>/pipeline) OR an explicit dir.
--exp-out  : output dir for stage_2b_embeddings.parquet (explicit dir OR experiment name).
Loud-fail if the referenced run's NMS detections are missing.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]


def _resolve_dir(s: str) -> Path:
    """Explicit path if it is absolute / contains a separator / already exists; else treat as an
    experiment name → data/experiments/<name>/pipeline."""
    p = Path(s)
    if p.is_absolute() or ("/" in s) or ("\\" in s) or p.exists():
        return p
    return _REPO / "data" / "experiments" / s / "pipeline"


def main() -> None:
    ap = argparse.ArgumentParser(description="Standalone Stage 2b (shared-detection arm run)")
    ap.add_argument("--video", required=True, help="Source video (same one the from-run was built on)")
    ap.add_argument("--from-run", required=True, help="Run id or dir containing stage_2_nms_detections.parquet")
    ap.add_argument("--exp-out", required=True, help="Output dir or experiment name for the embeddings")
    ap.add_argument("--reid-backend", required=True,
                    choices=["prtreid", "bpbreid_duke5", "bpbreid_occduke8",
                             "bpbreid_swin6_from_test1", "bpbreid_swin6_from_test2"],
                    help="Stage 2b backend; selects the checkpoint (K/D read from its embedded config). "
                         "CROSS-SPLIT rule for the swin6 arms: test1 clip <- from_test2, test2 clip <- from_test1.")
    ap.add_argument("--force", action="store_true", help="Re-run even if embeddings already exist")
    args = ap.parse_args()

    # env MUST be set before importing src.config (it binds these at import time).
    os.environ["REID_BACKEND"] = args.reid_backend
    os.environ["REID_EMBED_ENABLED"] = "1"
    # Leave REID_NUM_PARTS / REID_EMBED_DIM unset (0 = read from the checkpoint).
    sys.path.insert(0, str(_REPO))

    from src.exp_det_track.stage_2b_embed import run as stage2b_run

    nms_dir = _resolve_dir(args.from_run)
    out_dir = _resolve_dir(args.exp_out)
    print(f"[run_stage2b_arm] backend={args.reid_backend}")
    print(f"[run_stage2b_arm] from-run (NMS) : {nms_dir}")
    print(f"[run_stage2b_arm] exp-out (write): {out_dir}")

    out = stage2b_run(
        video_path=args.video,
        nms_dir=nms_dir,
        out_dir=out_dir,
        force_rerun=True if args.force else None,
    )
    print(f"[run_stage2b_arm] DONE -> {out}")


if __name__ == "__main__":
    main()

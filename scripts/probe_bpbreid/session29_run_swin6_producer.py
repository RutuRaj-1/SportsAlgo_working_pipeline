#!/usr/bin/env python3
"""
Session-29 swin6 CROSS-SPLIT producer — runs BOTH directions of the ship-gate producer with the
pairing HARDCODED so it cannot be invoked backwards.

CROSS-SPLIT INVARIANT (leakage guard): never score a clip with the model that trained on it.
  test1 clip  <-  from_test2 checkpoint (train_test2_eval_test1)
  test2 clip  <-  from_test1 checkpoint (train_test1_eval_test2)

Prereqs (pod): fv repo on this branch, `bash scripts/pod_setup_stage2b_arms.sh` done, timm installed
(see RUNBOOK), both swin6 checkpoints at their registry paths (models/reid/swin6_from_test{1,2}_*.pth.tar)
or REID_BPBREID_SWIN6_FROM_TEST{1,2}_PATH env set, and the two base runs' stage_2 NMS + videos present.

Run: python scripts/probe_bpbreid/session29_run_swin6_producer.py
Outputs (SCP these back): data/experiments/stage2b_arms_2026-06-28/test{1,2}_armG_swin6_from_test{2,1}/
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "data" / "experiments" / "stage2b_arms_2026-06-28"

# (video, from-run NMS dir, out dir, backend) — CROSS-SPLIT pairing, HARDCODED. Do not edit to cross.
# out dir ends in /pipeline so the harness load() finds {CLIP}_{arm}/pipeline/stage_2b_embeddings.parquet.
RUNS = [
    ("data/test/test_1.mp4", BASE / "run_test1_base" / "pipeline",
     BASE / "test1_armG_swin6_from_test2" / "pipeline", "bpbreid_swin6_from_test2"),
    ("data/test/test_2.mp4", BASE / "run_test2_base" / "pipeline",
     BASE / "test2_armG_swin6_from_test1" / "pipeline", "bpbreid_swin6_from_test1"),
]


def main() -> int:
    for video, from_run, out_dir, backend in RUNS:
        nms = from_run / "stage_2_nms_detections.parquet"
        if not nms.exists():
            print(f"[producer] LOUD-FAIL: NMS not found: {nms}")
            return 2
        cmd = [
            sys.executable, str(REPO / "scripts" / "run_stage2b_arm.py"),
            "--video", video,
            "--from-run", str(from_run),
            "--exp-out", str(out_dir),
            "--reid-backend", backend,
            "--force",
        ]
        print(f"\n[producer] CROSS-SPLIT  clip={Path(video).stem}  <-  {backend}")
        print("[producer] ::", " ".join(cmd))
        subprocess.run(cmd, check=True, cwd=str(REPO))
        print(f"[producer] DONE -> {out_dir / 'stage_2b_embeddings.parquet'}")
    print("\n[producer] BOTH directions done. SCP back:")
    for _, _, out_dir, _ in RUNS:
        print(f"    {out_dir.relative_to(REPO)}/stage_2b_embeddings.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())

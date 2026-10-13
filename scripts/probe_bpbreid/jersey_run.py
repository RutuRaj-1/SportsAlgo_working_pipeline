#!/usr/bin/env python
"""
jersey_run.py - run the REAL pipeline player-stages {1,2,3..9} on a trimmed jersey segment
to get TRACKLETS (embeddings disabled; the jersey probe embeds a subsample itself).
THROWAWAY / isolated: writes only to data/experiments/jersey_probe/. No src edits.
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_run.py
"""
import os, sys, time
from pathlib import Path

import torch  # MUST precede numpy/ultralytics (Windows c10.dll ordering; run.py imports stage_1 before stage_2's torch)  # noqa: F401

_REPO = Path(__file__).resolve().parents[2]
_SEG = _REPO / "data" / "jersey" / "_seg_0_20.mp4"
_DIR = _REPO / "data" / "experiments" / "jersey_probe" / "pipeline"

# env BEFORE importing src.config (read at import time)
os.environ["PIPELINE_CHECKPOINT_DIR"] = str(_DIR)
os.environ["REID_EMBED_ENABLED"] = "0"          # skip stage_2b (per-detection embed); probe subsamples
sys.path.insert(0, str(_REPO))
_DIR.mkdir(parents=True, exist_ok=True)

from src.exp_det_track.run import run_pipeline

if __name__ == "__main__":
    assert _SEG.exists(), f"segment missing: {_SEG}"
    print(f"[jersey] running stages 1,2,3-9 on {_SEG.name} -> {_DIR}")
    t = time.perf_counter()
    run_pipeline(
        exp_id="jersey_probe",          # ignored; PIPELINE_CHECKPOINT_DIR set
        video_path=str(_SEG),
        model_path="",                  # stage_1 reads detector from config PLAYER_MODEL_PATH
        force_rerun=True,
        stages={1, 2, 3, 4, 5, 6, 7, 8, 9},
    )
    print(f"[jersey] pipeline DONE in {time.perf_counter()-t:.1f}s")

#!/usr/bin/env python3
"""
scripts/validation/compute_metrics.py

Independently compute metrics from stage_9_final.parquet files
across the baseline and all experiment branches.
"""

from pathlib import Path
import hashlib
import json
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
EXP_BASE = REPO_ROOT.parent / "experiments"

RUNS = {
    "Baseline (v1)": REPO_ROOT / "output" / "test_run" / "stage_9_final.parquet",
    "Branch 1 (C1 ByteTrack)": EXP_BASE / "c1-bytetrack-memory" / "test_video_c1_20261014_001727" / "pipeline" / "stage_9_final.parquet",
    "Branch 2 (C2 BoT-SORT)": EXP_BASE / "c2-botsort-swin6" / "c2_b_motion_only_20261014_111111" / "pipeline" / "stage_9_final.parquet",
    "Branch 3 (C3-A OC-SORT)": EXP_BASE / "c3-ocsort-relink" / "C3-A_20261014_122034" / "stage_9_final.parquet",
    "Branch 3 (C3-B Swin6)": EXP_BASE / "c3-ocsort-relink" / "C3-B_swin6_20261015_002550" / "stage_9_final.parquet",
    "Branch 4 (C13 Quality)": EXP_BASE / "c13-quality-relink" / "C13_20261015_010446" / "stage_9_final.parquet",
    "Branch 4 (C13 NoAdapt)": EXP_BASE / "c13-quality-relink" / "C13-NoAdapt_20261015_010703" / "stage_9_final.parquet",
}

def compute_file_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def analyze_stage9(parquet_path: Path) -> dict:
    if not parquet_path.exists():
        return {"error": f"File not found: {parquet_path}"}
    
    sha256 = compute_file_sha256(parquet_path)
    size_bytes = parquet_path.stat().st_size
    df = pd.read_parquet(parquet_path)
    
    total_rows = len(df)
    synth_rows = int(df["is_synthetic"].sum()) if "is_synthetic" in df.columns else 0
    real_rows = total_rows - synth_rows
    
    # Track metrics (TOTAL: real + synthetic)
    track_lengths_tot = df.groupby("track_id")["frame_id"].count()
    num_tracks = len(track_lengths_tot)
    
    # Real detections per track
    if "is_synthetic" in df.columns:
        real_df = df[~df["is_synthetic"]]
        track_lengths_real = real_df.groupby("track_id")["frame_id"].count()
    else:
        track_lengths_real = track_lengths_tot

    dups = df.duplicated(subset=["frame_id", "track_id"]).sum()

    return {
        "sha256": sha256,
        "size_bytes": size_bytes,
        "total_rows": total_rows,
        "synth_rows": synth_rows,
        "real_rows": real_rows,
        "num_tracks": num_tracks,
        "mean_len_tot": round(float(track_lengths_tot.mean()), 2),
        "median_len_tot": float(track_lengths_tot.median()),
        "p25_tot": float(np.percentile(track_lengths_tot, 25)),
        "p75_tot": float(np.percentile(track_lengths_tot, 75)),
        "p90_tot": float(np.percentile(track_lengths_tot, 90)),
        "min_len_tot": int(track_lengths_tot.min()),
        "max_len_tot": int(track_lengths_tot.max()),
        "short_lt5_tot": int((track_lengths_tot < 5).sum()),
        "short_lt10_tot": int((track_lengths_tot < 10).sum()),
        "short_lt20_tot": int((track_lengths_tot < 20).sum()),
        "mean_len_real": round(float(track_lengths_real.mean()), 2),
        "median_len_real": float(track_lengths_real.median()),
        "duplicates": int(dups)
    }

def main():
    print("# Independent Metric Computation Summary\n")
    results = {}
    for name, p in RUNS.items():
        res = analyze_stage9(p)
        results[name] = res
        print(f"## {name}")
        if "error" in res:
            print(f"Error: {res['error']}\n")
            continue
        print(f"- SHA-256: `{res['sha256']}` ({res['size_bytes']} bytes)")
        print(f"- Rows: {res['total_rows']} total ({res['real_rows']} real, {res['synth_rows']} synthetic)")
        print(f"- Tracks: {res['num_tracks']}")
        print(f"- Track Length (TOTAL): Mean={res['mean_len_tot']} f, Median={res['median_len_tot']} f, P25={res['p25_tot']}, P75={res['p75_tot']}, P90={res['p90_tot']}")
        print(f"- Track Length (REAL): Mean={res['mean_len_real']} f, Median={res['median_len_real']} f")
        print(f"- Short tracks: <5f: {res['short_lt5_tot']}, <10f: {res['short_lt10_tot']}, <20f: {res['short_lt20_tot']}")
        print(f"- Duplicate (frame, track) keys: {res['duplicates']}")
        print()

if __name__ == "__main__":
    main()

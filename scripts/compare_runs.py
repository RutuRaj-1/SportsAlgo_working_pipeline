import json
from pathlib import Path
import pandas as pd

runs = {
    "Frozen Baseline": Path(r"output/test_run"),
    "C3-A": Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink\C3-A_20261014_122034"),
    "Preliminary C3-B (motion-only)": Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink\C3-B_20261014_122045"),
    "Genuine Swin6 C3-B (appearance)": Path(r"C:\Users\bhome\OneDrive\Desktop\SportsAlgo\experiments\c3-ocsort-relink\C3-B_swin6_20261015_002550"),
}

for name, p in runs.items():
    s9 = p / "stage_9_final.parquet"
    df = pd.read_parquet(s9)
    tl = df.groupby("track_id")["frame_id"].count()
    frags = sum(
        sum(1 for d in [f[k+1]-f[k] for k in range(len(f)-1)] if d > 1)
        for _, g in df.groupby("track_id")
        for f in [sorted(g["frame_id"].unique())]
        if len(f) > 1
    )
    print(f"=== {name} ===")
    print(f"Rows: {len(df)}, Tracks: {df['track_id'].nunique()}, Mean len: {tl.mean():.2f}, Median len: {tl.median():.1f}, Min len: {tl.min()}, Max len: {tl.max()}, Frags: {frags}")
    manifest_p = p / "manifest.json"
    if manifest_p.exists():
        with open(manifest_p) as f:
            m = json.load(f)
            print(f"Classification: {m.get('run_classification')}, Appearance Assisted: {m.get('appearance_assisted')}")
            print(f"Stage 6 Relinked Tracks: {m.get('metrics', {}).get('stage_6_relinked', {}).get('n_tracks')}")
            print(f"Timings: {m.get('timings', {})}")

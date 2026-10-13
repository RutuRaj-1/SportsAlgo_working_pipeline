#!/usr/bin/env python
"""Frags/player + the MASS SPLIT that frags/player hides. Read-only.

    python scripts/pod_frags.py p2_base
    python scripts/pod_frags.py b_h96 b_h80 b_h64 b_h48

⚠️ READ THIS BEFORE QUOTING frags/player (2026-07-17, session 33)
frags/player = distinct stage_9 track_ids / 14. It counts CLUSTERS and is blind to MASS, and on this clip
the two diverge wildly. Measured on the reconciled baseline (recon_4071, 57 clusters, 4.071 frags):

    >=300f     15 tracks   14,627 rows   91.4%   <- 14 players. Essentially ONE TRACK PER PLAYER.
    60-299f     6 tracks      978 rows    6.1%
    15-59f      8 tracks      255 rows    1.6%
    5-14f      12 tracks       98 rows    0.6%
    <5f        16 tracks       41 rows    0.3%

**15 long tracks carry 91.4% of the data, for 14 players.** The 4.071 headline is dominated by 36 sliver
tracks holding 2.5% of rows. Counting only tracks >=60f gives 21/14 = 1.500.

CONSEQUENCE: an entire Phase-2 lever campaign (crop gate, MIN_BBOX_H, aspect, GMC, 3 vetoes) tried to
improve 4.071 by merging "player fragments" that DO NOT EXIST -- the real tracking was already ~1 track per
player. Five of six levers were duds; this is why. **Never quote frags/player alone.** Read `core_frags`
and `%rows>=300f` beside it, and prefer PURITY (I0-2: 19/68 tracklets impure) as the quality question --
a 1450f track with an ID switch is a far worse defect than 16 one-frame slivers, and it scores BETTER on
frags. The metric rewards the wrong thing.

`core_frags` = tracks >=60f / 14  -- the fragmentation of tracks that actually carry the data.
`dup_rows`   = duplicate (frame_id, track_id) = STRUCTURAL HARM proxy only; owner-DIFF HARM needs the
               labelled scorer and is NOT computed here.
"""
from __future__ import annotations
import sys
from pathlib import Path

import pandas as pd

TP = 14          # owner-CONFIRMED roster on test_1 (2026-07-17). 15 long tracks => at most ONE real
                 # long-track fragmentation on this clip.
CORE_MIN_LEN = 60
RUNS = sys.argv[1:] or ["recon_4071"]

print(f"\n{'run':<16} {'s5':>5} {'s6':>5} {'s9':>5} {'frags':>7} {'core':>5} {'core_frags':>10} "
      f"{'%rows>=300f':>11} {'dup':>4} {'orph':>5}")
print("-" * 92)
for r in RUNS:
    p = Path("data/experiments") / r / "pipeline"
    s9p = p / "stage_9_final.parquet"
    if not s9p.exists():
        print(f"{r:<16} MISSING {s9p}")
        continue

    def n_ids(fn: str):
        f = p / fn
        return pd.read_parquet(f).track_id.nunique() if f.exists() else -1

    s9 = pd.read_parquet(s9p)
    orig = s9[s9.box_source == "original"] if "box_source" in s9 else s9
    n9 = s9.track_id.nunique()
    lens = orig.groupby("track_id").frame_id.count()
    core = int((lens >= CORE_MIN_LEN).sum())
    big = lens[lens >= 300].sum()
    pct_big = 100.0 * big / max(len(orig), 1)
    dup = int(s9.duplicated(subset=["frame_id", "track_id"]).sum())
    orph = sum(1 for t in s9.track_id.unique() if t >= 200001)
    print(f"{r:<16} {n_ids('stage_5_tracks_merged.parquet'):>5} {n_ids('stage_6_tracks_stitched.parquet'):>5} "
          f"{n9:>5} {n9/TP:>7.3f} {core:>5} {core/TP:>10.3f} {pct_big:>10.1f}% {dup:>4} {orph:>5}")

print(f"\nBASELINE (recon_4071): s9=57  frags=4.071  core=21  core_frags=1.500  %rows>=300f=91.4  dup=0  orph=11")
print("GATE: frags <= 4.071 at HARM=0; dup_rows MUST be 0.")
print("\n!! frags is CLUSTER-COUNT and MASS-BLIND. 36 sliver tracks (2.5% of rows) dominate it, while 15")
print("    long tracks carry 91.4% for 14 players (~1 track/player). A lever that absorbs slivers moves")
print("    frags a lot and the tracking ~not at all. Read core_frags + %rows>=300f before concluding")
print("    anything, and see scripts/pod_tracklen.py for the density (glue) check.")

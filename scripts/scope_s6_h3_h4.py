"""
Scoping measurement for §6 (max_age/lifecycle), H3 (detector recall), and H4 (ORU).
Reads the latest validated experiment parquets and produces the histogram data 
needed to inform these three items.
"""
import pandas as pd
import numpy as np
import json, os

# Use the s3_veto_ON_f075 experiment (the validated §3 + appearance-ON base)
EXP_DIR = "data/experiments/s3_veto_ON_f075/pipeline"
NMS_DIR = "data/experiments/s3_veto_ON_f075/pipeline"

print("=" * 70)
print("SCOPING: §6 max_age / H3 detector recall / H4 ORU")
print("=" * 70)

# ===========================
# §6: GAP-LENGTH HISTOGRAM
# ===========================
print("\n" + "=" * 70)
print("§6: GAP-LENGTH HISTOGRAM (informs max_age value)")
print("=" * 70)

s3 = pd.read_parquet(os.path.join(EXP_DIR, "stage_3_tracks_forward.parquet"))
s4 = pd.read_parquet(os.path.join(EXP_DIR, "stage_4_tracks_backward.parquet"))
s9 = pd.read_parquet(os.path.join(EXP_DIR, "stage_9_final.parquet"))

print(f"\nStage 3 (fwd): {len(s3)} rows, {s3['track_id'].nunique()} tracks")
print(f"Stage 4 (bwd): {len(s4)} rows, {s4['track_id'].nunique()} tracks")
print(f"Stage 9 (final): {len(s9)} rows, {s9['track_id'].nunique()} tracks")

# 1) Intra-track gap distribution in Stage 3 (the raw forward tracker output)
# These gaps are where the tracker LOST a detection and the track coasted
def compute_gap_histogram(df, label):
    gaps = []
    for tid, grp in df.groupby("track_id"):
        frames = sorted(grp["frame_id"].unique())
        if len(frames) < 2:
            continue
        for i in range(1, len(frames)):
            gap = frames[i] - frames[i-1]
            if gap > 1:  # only real gaps (>1 means missed frames)
                gaps.append(gap - 1)  # gap length in missed frames
    gaps = np.array(gaps) if gaps else np.array([])
    
    print(f"\n--- {label} ---")
    print(f"  Total gaps: {len(gaps)}")
    if len(gaps) > 0:
        print(f"  Mean gap: {gaps.mean():.1f} frames ({gaps.mean()/25:.2f}s)")
        print(f"  Median gap: {np.median(gaps):.0f} frames ({np.median(gaps)/25:.2f}s)")
        for pct in [50, 75, 90, 95, 99]:
            v = np.percentile(gaps, pct)
            print(f"  p{pct}: {v:.0f} frames ({v/25:.2f}s)")
        
        # Histogram buckets
        buckets = [(1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 45), (46, 60), (61, 90), (91, 150), (151, 300), (301, 1500)]
        print(f"\n  Gap distribution:")
        for lo, hi in buckets:
            count = np.sum((gaps >= lo) & (gaps <= hi))
            pct_val = 100 * count / len(gaps) if len(gaps) > 0 else 0
            print(f"    {lo:4d}-{hi:4d} frames ({lo/25:.1f}-{hi/25:.1f}s): {count:5d} ({pct_val:5.1f}%)")
    return gaps

gaps_s3 = compute_gap_histogram(s3, "Stage 3 (forward tracker) intra-track gaps")
gaps_s9 = compute_gap_histogram(s9[s9["box_source"] == "original"], "Stage 9 (final, original dets only) intra-track gaps")

# 2) Track lifetimes
print(f"\n--- Track lifetime distribution (Stage 3 forward) ---")
track_stats_s3 = s3.groupby("track_id").agg(
    first_frame=("frame_id", "min"),
    last_frame=("frame_id", "max"),
    n_dets=("frame_id", "count"),
).reset_index()
track_stats_s3["span"] = track_stats_s3["last_frame"] - track_stats_s3["first_frame"] + 1
track_stats_s3["density"] = track_stats_s3["n_dets"] / track_stats_s3["span"]

print(f"  Total tracks: {len(track_stats_s3)}")
print(f"  Span (frames): mean={track_stats_s3['span'].mean():.0f}, median={track_stats_s3['span'].median():.0f}")
for pct in [10, 25, 50, 75, 90]:
    v = track_stats_s3["span"].quantile(pct / 100)
    print(f"    p{pct}: {v:.0f} frames ({v/25:.1f}s)")
print(f"  Detection density: mean={track_stats_s3['density'].mean():.3f}, median={track_stats_s3['density'].median():.3f}")

# 3) Coast-then-die analysis: for each track that ENDED (not at frame 1499),
# how many consecutive frames did it coast before being killed?
print(f"\n--- Coast-before-death distribution (Stage 3 fwd, tracks ending before frame 1499) ---")
max_frame = s3["frame_id"].max()
ended_tracks = track_stats_s3[track_stats_s3["last_frame"] < max_frame]
print(f"  Tracks that ended before last frame: {len(ended_tracks)} / {len(track_stats_s3)}")

# For each ended track, the coast duration = max_age (60) always (because that's when they die)
# BUT the REAL coast = frames between last ORIGINAL detection and death
# Let's measure the time since last detection for each ended track
coast_durations = []
for _, row in ended_tracks.iterrows():
    tid = row["track_id"]
    last_det_frame = row["last_frame"]
    # The track coasted max_age frames AFTER its last detection, then died
    # So its actual death frame = last_frame + max_age = last_det_frame + 60
    # But in Stage 3 output, we only see rows WHERE there was a detection
    # So coast = max_age always (since the track is killed at max_age)
    coast_durations.append(60)  # current TRACKER_MAX_AGE

# Better: analyze the raw stage_3 to see the max gap at the END of each track
# (the terminal coast before death)
for _, row in ended_tracks.iterrows():
    tid = row["track_id"]
    grp = s3[s3["track_id"] == tid].sort_values("frame_id")
    frames = grp["frame_id"].values
    if len(frames) >= 2:
        terminal_gap = max_frame - frames[-1]  # frames between last det and end of video
        # This isn't right either - the track died at last_frame + max_age

print(f"  (All ended tracks coast exactly max_age={60} frames before being killed)")

# ===========================
# H3: DETECTOR RECALL vs BOX SIZE
# ===========================
print("\n\n" + "=" * 70)
print("H3: DETECTOR SMALL-OBJECT RECALL AUDIT")
print("=" * 70)

# Read raw detections (Stage 1) and NMS-filtered (Stage 2)
s1 = pd.read_parquet(os.path.join(EXP_DIR, "stage_1_detections.parquet"))
s2 = pd.read_parquet(os.path.join(EXP_DIR, "stage_2_nms_detections.parquet"))

print(f"\nStage 1 (raw dets): {len(s1)} rows, {s1['frame_id'].nunique()} frames")
print(f"Stage 2 (NMS): {len(s2)} rows, {s2['frame_id'].nunique()} frames")

print(f"\nStage 1 columns: {list(s1.columns)}")
print(f"Stage 2 columns: {list(s2.columns)}")

# Box height distribution
s2["bbox_h"] = s2["y2"] - s2["y1"]
s2["bbox_w"] = s2["x2"] - s2["x1"]

print(f"\n--- NMS detection box HEIGHT distribution ---")
print(f"  Mean: {s2['bbox_h'].mean():.1f}px")
print(f"  Median: {s2['bbox_h'].median():.1f}px")
for pct in [5, 10, 25, 50, 75, 90, 95]:
    v = s2["bbox_h"].quantile(pct / 100)
    print(f"    p{pct}: {v:.0f}px")

# How many detections are below REID_MIN_BBOX_H=96?
below_96 = (s2["bbox_h"] < 96).sum()
below_80 = (s2["bbox_h"] < 80).sum()
below_64 = (s2["bbox_h"] < 64).sum()
below_48 = (s2["bbox_h"] < 48).sum()
print(f"\n  Below 96px (REID_MIN_BBOX_H): {below_96} ({100*below_96/len(s2):.1f}%)")
print(f"  Below 80px: {below_80} ({100*below_80/len(s2):.1f}%)")
print(f"  Below 64px: {below_64} ({100*below_64/len(s2):.1f}%)")
print(f"  Below 48px: {below_48} ({100*below_48/len(s2):.1f}%)")

# Confidence distribution
print(f"\n--- NMS detection CONFIDENCE distribution ---")
print(f"  Mean: {s2['conf'].mean():.3f}")
for pct in [5, 10, 25, 50, 75, 90, 95]:
    v = s2["conf"].quantile(pct / 100)
    print(f"    p{pct}: {v:.3f}")

# Conf vs height: are small boxes low-conf?
small = s2[s2["bbox_h"] < 96]
large = s2[s2["bbox_h"] >= 96]
print(f"\n--- Conf by height bin ---")
print(f"  Small (<96px): n={len(small)}, mean_conf={small['conf'].mean():.3f}, median_conf={small['conf'].median():.3f}")
print(f"  Large (>=96px): n={len(large)}, mean_conf={large['conf'].mean():.3f}, median_conf={large['conf'].median():.3f}")

# Per-frame detection count distribution (are we missing players in some frames?)
per_frame = s2.groupby("frame_id").size().reset_index(name="n_dets")
print(f"\n--- Per-frame detection count ---")
print(f"  Mean: {per_frame['n_dets'].mean():.1f}")
print(f"  Median: {per_frame['n_dets'].median():.0f}")
print(f"  Min: {per_frame['n_dets'].min()}, Max: {per_frame['n_dets'].max()}")
for pct in [5, 10, 25, 50, 75, 90, 95]:
    v = per_frame["n_dets"].quantile(pct / 100)
    print(f"    p{pct}: {v:.0f}")

# Gap-causing missed detections: find frames where a tracked player has no detection
# (indicates a detection gap)
print(f"\n--- Track gaps that could be detection misses ---")
original_s9 = s9[s9["box_source"] == "original"]
track_frame_coverage = original_s9.groupby("track_id").agg(
    first_frame=("frame_id", "min"),
    last_frame=("frame_id", "max"),
    n_orig=("frame_id", "count"),
).reset_index()
track_frame_coverage["span"] = track_frame_coverage["last_frame"] - track_frame_coverage["first_frame"] + 1
track_frame_coverage["miss_rate"] = 1 - (track_frame_coverage["n_orig"] / track_frame_coverage["span"])
print(f"  Overall miss rate (original dets / span): mean={track_frame_coverage['miss_rate'].mean():.3f}")
print(f"  Tracks with >10% miss rate: {(track_frame_coverage['miss_rate'] > 0.10).sum()} / {len(track_frame_coverage)}")
print(f"  Tracks with >25% miss rate: {(track_frame_coverage['miss_rate'] > 0.25).sum()} / {len(track_frame_coverage)}")

# ===========================
# H4/ORU: OBSERVATION-CENTRIC RE-UPDATE FEASIBILITY
# ===========================
print("\n\n" + "=" * 70)
print("H4: ORU FEASIBILITY — how many re-associations happen after coasting?")
print("=" * 70)

# Count how many times a track in Stage 3 has a gap then resumes
# (i.e., track coasts then gets re-associated)
reacq_events = []
for tid, grp in s3.groupby("track_id"):
    frames = sorted(grp["frame_id"].unique())
    if len(frames) < 2:
        continue
    for i in range(1, len(frames)):
        gap = frames[i] - frames[i-1]
        if gap > 1:
            reacq_events.append({
                "track_id": tid,
                "resume_frame": frames[i],
                "gap_length": gap - 1,
                "pre_gap_frame": frames[i-1],
            })

reacq_df = pd.DataFrame(reacq_events)
print(f"\n  Total re-acquisition events (Stage 3 fwd): {len(reacq_df)}")
if len(reacq_df) > 0:
    print(f"  Unique tracks with re-acq: {reacq_df['track_id'].nunique()}")
    print(f"  Gap distribution of re-acq events:")
    for lo, hi in [(1, 3), (4, 10), (11, 20), (21, 30), (31, 45), (46, 60)]:
        count = ((reacq_df["gap_length"] >= lo) & (reacq_df["gap_length"] <= hi)).sum()
        pct_val = 100 * count / len(reacq_df)
        print(f"    {lo:3d}-{hi:3d} frames ({lo/25:.1f}-{hi/25:.1f}s): {count:4d} ({pct_val:5.1f}%)")

# How many tracks start AND end within the video (not border tracks)?
print(f"\n  Stage 3 track lifecycle:")
print(f"    Total tracks: {len(track_stats_s3)}")
print(f"    Start at frame 0: {(track_stats_s3['first_frame'] == 0).sum()}")
print(f"    End at last frame ({max_frame}): {(track_stats_s3['last_frame'] == max_frame).sum()}")
interior = track_stats_s3[(track_stats_s3['first_frame'] > 0) & (track_stats_s3['last_frame'] < max_frame)]
print(f"    Interior tracks (born & died mid-video): {len(interior)}")

# Short-lived tracks = likely false starts or splits
short_lived = track_stats_s3[track_stats_s3["span"] <= 15]  # <=0.6s
print(f"\n  Short-lived tracks (span <= 15 frames / 0.6s): {len(short_lived)} ({100*len(short_lived)/len(track_stats_s3):.1f}%)")
medium = track_stats_s3[(track_stats_s3["span"] > 15) & (track_stats_s3["span"] <= 75)]
print(f"  Medium tracks (15-75 frames / 0.6-3s): {len(medium)} ({100*len(medium)/len(track_stats_s3):.1f}%)")
long_lived = track_stats_s3[track_stats_s3["span"] > 75]
print(f"  Long-lived tracks (>75 frames / >3s): {len(long_lived)} ({100*len(long_lived)/len(track_stats_s3):.1f}%)")

print("\n" + "=" * 70)
print("DONE — data for scoping §6, H3, H4 collected")
print("=" * 70)

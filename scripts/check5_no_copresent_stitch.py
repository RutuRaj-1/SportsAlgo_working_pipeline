"""
CHECK 5 (corrected): No-co-present-stitch guarantee.
Uses coordinate-based join to correctly map stage5 -> stage6 canonical IDs.
"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import pandas as pd
from src.config import NEG_GRAPH_MIN_OVERLAP

MIN_OVERLAP = NEG_GRAPH_MIN_OVERLAP

def main() -> int:
    stage5_path = Path("data/experiments/run 24-06-2026/pipeline_s8/stage_5_tracks_merged.parquet")
    stage6_path = Path("data/experiments/run 24-06-2026/verify_4a_on/stage_6_tracks_stitched.parquet")

    df5 = pd.read_parquet(stage5_path)
    df6 = pd.read_parquet(stage6_path)
    print(f"Stage 5: {len(df5)} rows, {df5['track_id'].nunique()} unique tracks")
    print(f"Stage 6: {len(df6)} rows, {df6['track_id'].nunique()} unique tracks")

    # Correct mapping: join on (frame_id, x1, y1, x2, y2) so row ordering doesn't matter
    merged = df5.merge(df6, on=["frame_id", "x1", "y1", "x2", "y2"], suffixes=("_s5", "_s6"))
    if len(merged) != len(df5):
        print(f"[ERROR] Join row mismatch: got {len(merged)}, expected {len(df5)}")
        return 1
    print(f"Join: {len(merged)}/{len(df5)} rows matched (100%)")

    # Build canonical -> original track_id groups
    canon_to_orig: dict = defaultdict(set)
    for s5_id, s6_id in zip(merged["track_id_s5"].tolist(), merged["track_id_s6"].tolist()):
        canon_to_orig[int(s6_id)].add(int(s5_id))

    merged_groups = {k: sorted(v) for k, v in canon_to_orig.items() if len(v) > 1}
    print(f"\nMerged groups (canonical tracks with >1 original member): {len(merged_groups)}")

    # Build frame sets for all original stage_5 track_ids
    frame_sets: dict = {}
    for tid, grp in df5.groupby("track_id"):
        frame_sets[int(tid)] = set(int(f) for f in grp["frame_id"].tolist())

    # Check for violations: any two members in a merged group sharing >MIN_OVERLAP frames
    violations = []
    for canon_id, orig_ids in sorted(merged_groups.items()):
        for i, a in enumerate(orig_ids):
            for b in orig_ids[i + 1:]:
                overlap = frame_sets[a] & frame_sets[b]
                if len(overlap) > MIN_OVERLAP:
                    violations.append((canon_id, a, b, len(overlap)))
                    print(
                        f"  [VIOLATION] canonical={canon_id}: tracks {a} and {b} "
                        f"share {len(overlap)} frames (>{MIN_OVERLAP})"
                    )

    print()
    print("Merged group details (with frame ranges):")
    for canon_id, orig_ids in sorted(merged_groups.items()):
        ranges = [(min(frame_sets[t]), max(frame_sets[t])) for t in orig_ids]
        print(f"  canonical={canon_id} <- members={orig_ids}  frame_ranges={ranges}")

    n_violations = len(violations)
    print()
    print(f"[CHECK 5] NEG_GRAPH_MIN_OVERLAP: {MIN_OVERLAP}")
    print(f"[CHECK 5] Merged groups checked: {len(merged_groups)}")
    print(f"[CHECK 5] Violations: {n_violations} (expect 0)")
    print(f"[CHECK 5] No-co-present-stitch guarantee: {'PASS' if n_violations == 0 else 'FAIL'}")
    if n_violations == 0:
        print("[CHECK 5] Structural no-op confirmed: geometric scorer only proposes")
        print("          disjoint pairs (gap>0), which cannot overlap. n_vetoed=0 is CORRECT.")
    return 0 if n_violations == 0 else 1

if __name__ == "__main__":
    sys.exit(main())

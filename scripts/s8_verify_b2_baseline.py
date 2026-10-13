#!/usr/bin/env python
"""
s8_verify_b2_baseline.py
========================
§8 formal verification + STEP 2 baseline B2.

Regenerates stages 3-9 with the §8-patched code on run 24-06-2026's own NMS,
then runs formal acceptance checks and measures the 1-part ReID baseline B2.

Usage:
    cd d:\\SportsAlgo\\workspace\\football_vision
    python scripts/s8_verify_b2_baseline.py
    python scripts/s8_verify_b2_baseline.py --skip-regen   # skip pipeline regen if already done
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Resolve paths BEFORE any src imports ──
_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUN_DIR = _REPO_ROOT / "data" / "experiments" / "run 24-06-2026"
_S8_DIR = _RUN_DIR / "pipeline_s8"
_VIDEO = _REPO_ROOT / "data" / "test" / "test_1.mp4"
_REPORT_PATH = (
    _REPO_ROOT / "docs" / "data" / "changes"
    / "2026-06-25_session19_s8_verify_b2baseline.md"
)

# Set PIPELINE_CHECKPOINT_DIR BEFORE config.py loads
os.environ["PIPELINE_CHECKPOINT_DIR"] = str(_S8_DIR)

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _iou_single(b1: np.ndarray, b2: np.ndarray) -> float:
    """IoU between two [x1,y1,x2,y2] boxes."""
    ix1 = max(b1[0], b2[0]); iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2]); iy2 = min(b1[3], b2[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ═══════════════════════════════════════════════════════════════════════
# PHASE 1 — Regenerate stages 3-9
# ═══════════════════════════════════════════════════════════════════════

def phase1_regenerate() -> Dict[str, Path]:
    """Copy NMS into pipeline_s8/ and run stages 3-9."""
    print("\n" + "=" * 70)
    print("  PHASE 1: Regenerating stages 3-9 (§8 code, run 24-06-2026 NMS)")
    print("=" * 70)

    _S8_DIR.mkdir(parents=True, exist_ok=True)

    # Copy NMS parquet as the stage_2 checkpoint
    nms_src = _RUN_DIR / "stage_2_nms_detections.parquet"
    nms_dst = _S8_DIR / "stage_2_nms_detections.parquet"
    shutil.copy2(nms_src, nms_dst)
    print(f"  Copied NMS -> {nms_dst}")

    # Delete any stale stage 3-9 files so force_rerun is clean
    for i in range(3, 10):
        from src.exp_det_track.run import _STAGE_OUTPUT_FILES
        p = _S8_DIR / _STAGE_OUTPUT_FILES[i - 1]
        if p.exists():
            p.unlink()
            print(f"  Deleted stale checkpoint: {p.name}")

    from src.exp_det_track.run import run_pipeline

    t0 = time.perf_counter()
    result = run_pipeline(
        exp_id="pipeline_s8",       # ignored because PIPELINE_CHECKPOINT_DIR is set
        video_path=str(_VIDEO),
        model_path="",              # not needed (optflow disabled)
        force_rerun=True,
        stages={3, 4, 5, 6, 7, 8, 9},
    )
    elapsed = time.perf_counter() - t0
    print(f"\n  Pipeline regeneration complete in {elapsed:.1f}s")
    return result


# ═══════════════════════════════════════════════════════════════════════
# PHASE 2 — GUARD + JOB 1
# ═══════════════════════════════════════════════════════════════════════

def phase2_guard_and_job1() -> Dict[str, Any]:
    """GUARD check + 4 JOB 1 acceptance checks. Returns results dict."""
    print("\n" + "=" * 70)
    print("  PHASE 2: GUARD + JOB 1 — §8 Formal Acceptance")
    print("=" * 70)

    R: Dict[str, Any] = {}

    s9_new = pd.read_parquet(_S8_DIR / "stage_9_final.parquet")
    s9_old = pd.read_parquet(_RUN_DIR / "stage_9_final.parquet")

    # ── GUARD: row/track count comparison ──
    def _counts(df):
        return {
            "rows":     len(df),
            "tracks":   int(df["track_id"].nunique()),
            "original": int((df["box_source"] == "original").sum()),
            "kalman":   int((df["box_source"] == "kalman").sum()),
        }

    new_c = _counts(s9_new)
    old_c = _counts(s9_old)

    guard_pass = (
        new_c["rows"]     == old_c["rows"]
        and new_c["tracks"]   == old_c["tracks"]
        and new_c["original"] == old_c["original"]
        and new_c["kalman"]   == old_c["kalman"]
    )

    R["guard"] = {"pass": guard_pass, "new": new_c, "old": old_c}
    if guard_pass:
        print(f"  ✓ GUARD PASSED: {new_c['rows']} rows / {new_c['tracks']} tracks / "
              f"{new_c['original']} original / {new_c['kalman']} kalman")
    else:
        print(f"  ✗ GUARD FAILED — §8 perturbed behavior!")
        print(f"    Pre-§8:  {old_c}")
        print(f"    Post-§8: {new_c}")
        R["verdict"] = "GUARD_FAILED"
        return R

    # ── JOB 1.1: Key-join coverage ──
    print("\n  --- JOB 1.1: Key-join coverage ---")
    emb = pd.read_parquet(_RUN_DIR / "stage_2b_embeddings.parquet")
    original = s9_new[s9_new["box_source"] == "original"].copy()

    # Build key set from stage_2b
    emb_keys = emb[["frame_id", "det_idx"]].copy()
    emb_keys = emb_keys.rename(columns={"det_idx": "src_det_idx"})

    merged = original[["frame_id", "src_det_idx"]].merge(
        emb_keys, on=["frame_id", "src_det_idx"], how="left", indicator=True,
    )
    n_joined = int((merged["_merge"] == "both").sum())
    n_total = len(original)
    n_miss = n_total - n_joined
    join_pct = 100.0 * n_joined / n_total if n_total > 0 else 0.0

    R["job1_1"] = {
        "join_pct": round(join_pct, 4),
        "n_joined": n_joined,
        "n_total": n_total,
        "n_miss": n_miss,
        "pass": join_pct >= 99.0,
    }
    status = "✓" if join_pct >= 99.0 else "✗"
    print(f"  {status} Key-join coverage: {join_pct:.2f}% ({n_joined}/{n_total}, {n_miss} misses)")

    # ── JOB 1.2: Loud-fail confirm ──
    print("\n  --- JOB 1.2: Loud-fail confirm ---")
    orig_neg1 = int((original["src_det_idx"] == -1).sum())
    synth = s9_new[s9_new["box_source"] != "original"]
    synth_neg1 = int((synth["src_det_idx"] == -1).sum())
    synth_total = len(synth)
    all_synth_neg1 = synth_neg1 == synth_total

    R["job1_2"] = {
        "original_with_neg1": orig_neg1,
        "synth_with_neg1": synth_neg1,
        "synth_total": synth_total,
        "all_synth_neg1": all_synth_neg1,
        "pass": orig_neg1 == 0 and all_synth_neg1,
    }
    s1 = "✓" if orig_neg1 == 0 else "✗"
    s2 = "✓" if all_synth_neg1 else "✗"
    print(f"  {s1} Original rows with src_det_idx==-1: {orig_neg1} (must be 0)")
    print(f"  {s2} Synthetic rows with src_det_idx==-1: {synth_neg1}/{synth_total} (must be all)")

    # ── JOB 1.3: Correctness spot-check (IoU) ──
    print("\n  --- JOB 1.3: Correctness spot-check (IoU, ~200 samples from stage_6) ---")
    s6 = pd.read_parquet(_S8_DIR / "stage_6_tracks_stitched.parquet")
    s6_orig = s6[s6["box_source"] == "original"].copy()

    # Load NMS detections
    nms_full = pd.read_parquet(_RUN_DIR / "stage_2_nms_detections.parquet")
    nms_kept = nms_full[nms_full["nms_kept"] == True].copy()

    # Build lookup: (frame_id, det_idx) → [x1, y1, x2, y2]
    nms_lookup: Dict[Tuple[int, int], np.ndarray] = {}
    for row in nms_kept.itertuples(index=False):
        nms_lookup[(int(row.frame_id), int(row.det_idx))] = np.array(
            [row.x1, row.y1, row.x2, row.y2], dtype=np.float64
        )

    # Sample ~200 stage_6 original rows
    n_sample = min(200, len(s6_orig))
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(s6_orig), size=n_sample, replace=False)
    sample = s6_orig.iloc[sample_idx]

    ious = []
    flagged = []
    for _, row in sample.iterrows():
        s6_box = np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float64)
        key = (int(row.frame_id), int(row.src_det_idx))
        if key not in nms_lookup:
            flagged.append({
                "frame_id": int(row.frame_id),
                "track_id": int(row.track_id),
                "src_det_idx": int(row.src_det_idx),
                "iou": None,
                "reason": "NMS key not found",
            })
            continue
        nms_box = nms_lookup[key]
        iou = _iou_single(s6_box, nms_box)
        ious.append(iou)
        if iou < 0.5:
            flagged.append({
                "frame_id": int(row.frame_id),
                "track_id": int(row.track_id),
                "src_det_idx": int(row.src_det_idx),
                "iou": round(iou, 4),
                "reason": "IoU < 0.5 (mis-indexed?)",
            })

    iou_arr = np.array(ious)
    median_iou = float(np.median(iou_arr)) if len(iou_arr) > 0 else 0.0
    mean_iou = float(np.mean(iou_arr)) if len(iou_arr) > 0 else 0.0
    min_iou = float(np.min(iou_arr)) if len(iou_arr) > 0 else 0.0
    n_below_085 = int((iou_arr < 0.85).sum()) if len(iou_arr) > 0 else 0

    R["job1_3"] = {
        "n_sampled": n_sample,
        "n_with_iou": len(ious),
        "median_iou": round(median_iou, 4),
        "mean_iou": round(mean_iou, 4),
        "min_iou": round(min_iou, 4),
        "n_below_085": n_below_085,
        "n_flagged": len(flagged),
        "flagged_rows": flagged[:20],  # cap for report
        "pass": len(flagged) == 0 and median_iou >= 0.85,
    }
    status = "✓" if R["job1_3"]["pass"] else "⚠"
    print(f"  {status} Median IoU: {median_iou:.4f} | Mean: {mean_iou:.4f} | Min: {min_iou:.4f}")
    print(f"    Sampled: {n_sample} | Below 0.85: {n_below_085} | Flagged (< 0.5 or missing): {len(flagged)}")
    if flagged:
        for f in flagged[:5]:
            print(f"    FLAG: frame={f['frame_id']} track={f['track_id']} "
                  f"det_idx={f['src_det_idx']} iou={f['iou']} — {f['reason']}")

    # ── JOB 1.4: Behavior-unchanged ──
    print("\n  --- JOB 1.4: Behavior-unchanged ---")
    R["job1_4"] = {
        "pass": guard_pass,
        "note": "Covered by GUARD check (rows/tracks/original/kalman all match pre-§8)",
    }
    print(f"  ✓ Behavior unchanged (same counts as pre-§8 run 24-06-2026 stage_9)")

    return R


# ═══════════════════════════════════════════════════════════════════════
# PHASE 3 — JOB 2: B2 Baseline
# ═══════════════════════════════════════════════════════════════════════

def phase3_job2() -> Dict[str, Any]:
    """Measure the 1-part ReID baseline B2 using exact key joins."""
    print("\n" + "=" * 70)
    print("  PHASE 3: JOB 2 — STEP 2 Baseline B2")
    print("=" * 70)

    R: Dict[str, Any] = {}

    # Load data
    s9 = pd.read_parquet(_S8_DIR / "stage_9_final.parquet")
    emb = pd.read_parquet(_RUN_DIR / "stage_2b_embeddings.parquet")
    nms_full = pd.read_parquet(_RUN_DIR / "stage_2_nms_detections.parquet")
    nms_kept = nms_full[nms_full["nms_kept"] == True].copy()

    # ── Step 0: Key-join embeddings → tracks ──
    print("\n  --- Step 0: Key-join embeddings → tracks (by key, NOT IoU) ---")
    original = s9[s9["box_source"] == "original"].copy()
    # Join: stage_9 original (frame_id, src_det_idx) LEFT JOIN stage_2b (frame_id, det_idx)
    emb_valid = emb[emb["embed_valid"] == True].copy()
    emb_join = emb_valid[["frame_id", "det_idx", "embedding", "part_visibility"]].copy()
    emb_join = emb_join.rename(columns={"det_idx": "src_det_idx"})

    joined = original.merge(emb_join, on=["frame_id", "src_det_idx"], how="left")
    n_with_emb = int(joined["embedding"].notna().sum())
    n_total_orig = len(original)
    join_rate = 100.0 * n_with_emb / n_total_orig if n_total_orig > 0 else 0.0
    n_tracks_with_emb = int(joined[joined["embedding"].notna()]["track_id"].nunique())
    n_tracks_total = int(s9["track_id"].nunique())

    R["step0"] = {
        "n_original_rows": n_total_orig,
        "n_with_embedding": n_with_emb,
        "join_rate_pct": round(join_rate, 2),
        "n_tracks_with_embedding": n_tracks_with_emb,
        "n_tracks_total": n_tracks_total,
    }
    print(f"  Original rows: {n_total_orig}")
    print(f"  Rows with embedding (key join): {n_with_emb} ({join_rate:.1f}%)")
    print(f"  Tracks with ≥1 embedding: {n_tracks_with_emb}/{n_tracks_total}")

    # ── Step 1: Identify fragmentation events ──
    print("\n  --- Step 1: Identify fragmentation events (OCCLUSION/SPLIT) ---")

    # Per-track aggregates
    tg = s9.groupby("track_id")
    first_frame = tg["frame_id"].min().to_dict()
    last_frame = tg["frame_id"].max().to_dict()
    track_len = tg["frame_id"].count().to_dict()

    # Centroids at first and last frame
    s9_sorted = s9.sort_values("frame_id")
    s9_sorted["cx"] = (s9_sorted["x1"] + s9_sorted["x2"]) / 2.0
    s9_sorted["cy"] = (s9_sorted["y1"] + s9_sorted["y2"]) / 2.0
    first_row = s9_sorted.groupby("track_id")[["cx", "cy"]].first().to_dict("index")
    last_row = s9_sorted.groupby("track_id")[["cx", "cy"]].last().to_dict("index")

    all_tids = sorted(first_frame.keys())
    MAX_GAP = 90
    MAX_DIST = 280.0
    SPLIT_GAP = 8
    SPLIT_DIST = 90.0
    MIN_TRACK_LEN = 3
    EDGE_MARGIN = 120
    IMG_W, IMG_H = 1920, 1080
    CHUNK_ID_THRESH = 200000

    # Death index: death_frame → [(tid, cx, cy)]
    dead_at: Dict[int, List] = defaultdict(list)
    for tid in all_tids:
        df_death = last_frame[tid] + 1
        gcx = last_row[tid]["cx"]
        gcy = last_row[tid]["cy"]
        dead_at[df_death].append((int(tid), gcx, gcy))

    events = []
    for tid in all_tids:
        ef = first_frame[tid]
        tlen = track_len[tid]
        is_chunk = tid >= CHUNK_ID_THRESH

        # Skip noise/chunk tracks
        if tlen <= MIN_TRACK_LEN or is_chunk:
            continue

        ecx, ecy = first_row[tid]["cx"], first_row[tid]["cy"]
        near_edge = (ecx < EDGE_MARGIN or ecx > IMG_W - EDGE_MARGIN
                     or ecy < EDGE_MARGIN or ecy > IMG_H - EDGE_MARGIN)

        # Find predecessor
        best_tid = None
        best_dist = float("inf")
        best_gap = 0
        for death_f in range(ef - MAX_GAP, ef + 4):
            for (dead_tid, dcx, dcy) in dead_at.get(death_f, []):
                if dead_tid == tid:
                    continue
                d = float(np.hypot(ecx - dcx, ecy - dcy))
                if d < best_dist and d <= MAX_DIST:
                    best_dist = d
                    best_tid = dead_tid
                    best_gap = ef - (death_f - 1)

        # Classify
        has_pred = best_tid is not None
        if has_pred and best_gap <= SPLIT_GAP and best_dist <= SPLIT_DIST:
            cause = "SPLIT"
        elif near_edge:
            cause = "REENTRY"
        elif has_pred:
            cause = "OCCLUSION"
        else:
            cause = "NEW_PLAYER"

        events.append({
            "track_id": int(tid),
            "emerge_frame": int(ef),
            "track_len": int(tlen),
            "cause": cause,
            "predecessor_id": int(best_tid) if best_tid else None,
            "gap_frames": int(best_gap) if best_tid else None,
            "dist_px": round(best_dist, 1) if best_tid else None,
            "near_edge": near_edge,
        })

    events_df = pd.DataFrame(events)
    cause_counts = Counter(e["cause"] for e in events)
    print(f"  Total non-trivial events: {len(events)}")
    for cause, n in sorted(cause_counts.items(), key=lambda x: -x[1]):
        print(f"    {cause}: {n}")

    occ_split = [e for e in events if e["cause"] in ("OCCLUSION", "SPLIT")]
    n_occ_split = len(occ_split)
    print(f"  OCCLUSION + SPLIT events (B2 candidates): {n_occ_split}")

    # ── Step 2: Compute per-track aggregate embeddings ──
    print("\n  --- Step 2: Compute per-track aggregate embeddings (key-joined) ---")
    joined_valid = joined[joined["embedding"].notna()].copy()

    track_aggregates: Dict[int, np.ndarray] = {}
    track_emb_counts: Dict[int, int] = {}

    for track_id, grp in joined_valid.groupby("track_id"):
        embeddings = np.array(
            [np.array(e, dtype=np.float32) for e in grp["embedding"].values]
        )
        visibilities = np.array(
            [np.array(v, dtype=np.float32) for v in grp["part_visibility"].values]
        )
        vis_weights = np.clip(visibilities.flatten(), 0, 1)
        if vis_weights.sum() < 1e-9:
            vis_weights = np.ones(len(vis_weights))
        agg = np.average(embeddings, axis=0, weights=vis_weights)
        norm = np.linalg.norm(agg)
        if norm > 1e-9:
            agg = agg / norm
        track_aggregates[int(track_id)] = agg
        track_emb_counts[int(track_id)] = len(embeddings)

    print(f"  Tracks with aggregate embedding: {len(track_aggregates)}/{n_tracks_total}")

    # ── Step 3: B2 — predecessor↔successor separation ──
    print("\n  --- Step 3: B2 re-acquisition separability ---")
    rng = np.random.RandomState(42)
    true_sims = []
    random_sims = []
    pair_records = []
    n_events_both_covered = 0

    for ev in occ_split:
        succ_id = ev["track_id"]
        pred_id = ev["predecessor_id"]
        if pred_id is None:
            continue

        has_pred_emb = pred_id in track_aggregates
        has_succ_emb = succ_id in track_aggregates

        if has_pred_emb and has_succ_emb:
            n_events_both_covered += 1
            true_sim = _cosine_sim(track_aggregates[pred_id], track_aggregates[succ_id])
            true_sims.append(true_sim)

            # Random pairs: different-identity tracks co-existing around emerge time
            emerge_frame = ev["emerge_frame"]
            candidates = [
                tid for tid in track_aggregates
                if tid != succ_id and tid != pred_id
                and first_frame.get(tid, 9999) <= emerge_frame + 100
                and last_frame.get(tid, -1) >= emerge_frame - 100
            ]
            ev_random = []
            if len(candidates) >= 1:
                n_samples = min(10, len(candidates))
                sampled = rng.choice(candidates, size=n_samples, replace=False)
                for rtid in sampled:
                    rsim = _cosine_sim(track_aggregates[pred_id], track_aggregates[rtid])
                    ev_random.append(rsim)
                    random_sims.append(rsim)

            pair_records.append({
                "successor_id": succ_id,
                "predecessor_id": pred_id,
                "emerge_frame": ev["emerge_frame"],
                "cause": ev["cause"],
                "gap_frames": ev["gap_frames"],
                "pred_n_embs": track_emb_counts.get(pred_id, 0),
                "succ_n_embs": track_emb_counts.get(succ_id, 0),
                "true_cosine": round(true_sim, 6),
                "random_cosines_mean": round(np.mean(ev_random), 6) if ev_random else None,
                "n_random_samples": len(ev_random),
            })
        else:
            pair_records.append({
                "successor_id": succ_id,
                "predecessor_id": pred_id,
                "emerge_frame": ev["emerge_frame"],
                "cause": ev["cause"],
                "gap_frames": ev["gap_frames"],
                "pred_n_embs": track_emb_counts.get(pred_id, 0),
                "succ_n_embs": track_emb_counts.get(succ_id, 0),
                "true_cosine": None,
                "random_cosines_mean": None,
                "n_random_samples": 0,
                "note": f"pred_emb={'Y' if has_pred_emb else 'N'}, succ_emb={'Y' if has_succ_emb else 'N'}",
            })

    R["event_coverage"] = {
        "total_occ_split": n_occ_split,
        "both_have_embeddings": n_events_both_covered,
        "coverage_pct": round(100.0 * n_events_both_covered / n_occ_split, 1) if n_occ_split > 0 else 0,
    }
    print(f"\n  Event coverage: {n_events_both_covered}/{n_occ_split} "
          f"({R['event_coverage']['coverage_pct']}%) have BOTH pred+succ embeddings")

    true_arr = np.array(true_sims) if true_sims else np.array([])
    rand_arr = np.array(random_sims) if random_sims else np.array([])

    if len(true_arr) > 0:
        R["true_pair"] = {
            "n": len(true_arr),
            "mean": round(float(true_arr.mean()), 4),
            "median": round(float(np.median(true_arr)), 4),
            "std": round(float(true_arr.std()), 4),
            "min": round(float(true_arr.min()), 4),
            "max": round(float(true_arr.max()), 4),
            "p25": round(float(np.percentile(true_arr, 25)), 4),
            "p75": round(float(np.percentile(true_arr, 75)), 4),
        }
        print(f"  TRUE pairs:  n={len(true_arr)}  mean={true_arr.mean():.4f}  "
              f"median={np.median(true_arr):.4f}  min={true_arr.min():.4f}  max={true_arr.max():.4f}")
    else:
        R["true_pair"] = {"n": 0}
        print(f"  TRUE pairs:  n=0 (no events with both embeddings)")

    if len(rand_arr) > 0:
        R["random_pair"] = {
            "n": len(rand_arr),
            "mean": round(float(rand_arr.mean()), 4),
            "median": round(float(np.median(rand_arr)), 4),
            "std": round(float(rand_arr.std()), 4),
            "min": round(float(rand_arr.min()), 4),
            "max": round(float(rand_arr.max()), 4),
        }
        print(f"  RANDOM pairs: n={len(rand_arr)}  mean={rand_arr.mean():.4f}  "
              f"median={np.median(rand_arr):.4f}  max={rand_arr.max():.4f}")
    else:
        R["random_pair"] = {"n": 0}

    # ── Step 4: Data-driven floor + ROC/AUC ──
    if len(true_arr) > 0 and len(rand_arr) > 0:
        print("\n  --- Step 4: ROC/AUC + data-driven floor ---")
        # AUC via Mann-Whitney U
        n_correct = sum(int((ts > rand_arr).sum()) for ts in true_arr)
        n_ties = sum(int((ts == rand_arr).sum()) for ts in true_arr)
        auc = (n_correct + 0.5 * n_ties) / (len(true_arr) * len(rand_arr))

        # Sweep threshold for best F1
        best_f1 = 0
        best_thresh = 0.0
        for t_cand in np.arange(0.0, 1.01, 0.01):
            tp = int((true_arr >= t_cand).sum())
            fp = int((rand_arr >= t_cand).sum())
            fn = int((true_arr < t_cand).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = float(t_cand)

        separation = float(true_arr.mean() - rand_arr.mean())

        R["roc_auc"] = round(auc, 4)
        R["best_f1_threshold"] = round(best_thresh, 2)
        R["best_f1"] = round(best_f1, 4)
        R["separation"] = round(separation, 4)
        R["suggested_floor"] = round(best_thresh, 2)

        print(f"  AUC: {auc:.4f}")
        print(f"  Separation (true_mean - random_mean): {separation:.4f}")
        print(f"  Best F1 threshold: {best_thresh:.2f} (F1={best_f1:.4f})")
        print(f"  Suggested floor: {best_thresh:.2f}")
    else:
        R["roc_auc"] = None
        R["suggested_floor"] = None

    # ── Confidence assessment ──
    n = n_events_both_covered
    if n >= 15:
        confidence = "HIGH"
    elif n >= 5:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"
    R["confidence"] = confidence
    R["pair_records"] = pair_records
    print(f"\n  Confidence: {confidence} (n={n} events with both embeddings)")

    return R


# ═══════════════════════════════════════════════════════════════════════
# PHASE 4 — Write report
# ═══════════════════════════════════════════════════════════════════════

def write_report(job1_r: Dict, job2_r: Dict) -> None:
    """Write the formal verification report."""
    print("\n" + "=" * 70)
    print("  PHASE 4: Writing report")
    print("=" * 70)

    _REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# §8 Formal Verification + STEP 2 Baseline B2\n")
    lines.append(f"**Date:** 2026-06-25  ")
    lines.append(f"**Agent:** Antigravity  ")
    lines.append(f"**Branch:** reid  ")
    lines.append(f"**Data:** run 24-06-2026 (canonical; consistent NMS → stage_2b + pipeline_s8)\n")
    lines.append("---\n")

    # ── JOB 1: §8 Acceptance ──
    lines.append("## JOB 1 — §8 Formal Acceptance\n")

    # GUARD
    g = job1_r["guard"]
    gstat = "PASSED ✓" if g["pass"] else "FAILED ✗"
    lines.append(f"### GUARD: Behavior-unchanged\n")
    lines.append(f"**{gstat}**\n")
    lines.append(f"| Metric | Pre-§8 | Post-§8 | Match |")
    lines.append(f"|---|---|---|---|")
    for k in ["rows", "tracks", "original", "kalman"]:
        m = "✓" if g["old"][k] == g["new"][k] else "✗"
        lines.append(f"| {k} | {g['old'][k]} | {g['new'][k]} | {m} |")
    lines.append("")

    if not g["pass"]:
        lines.append("> [!CAUTION]\n> §8 GUARD FAILED — tracking behavior was perturbed.\n")
        lines.append("---\n")
        lines.append(f"## VERDICT\n")
        lines.append(f"**§8 FAILED at GUARD — tracking counts differ from pre-§8 run.**\n")
        with open(_REPORT_PATH, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"  Written: {_REPORT_PATH}")
        return

    # 1.1 Key-join
    j1 = job1_r["job1_1"]
    lines.append(f"### 1.1 Key-join coverage\n")
    lines.append(f"- **{j1['join_pct']:.2f}%** of `box_source==\"original\"` rows key-join "
                 f"`(frame_id, src_det_idx) → stage_2b (frame_id, det_idx)`")
    lines.append(f"- Joined: {j1['n_joined']}/{j1['n_total']}")
    lines.append(f"- Misses: {j1['n_miss']}")
    lines.append(f"- Acceptance ≥99%: **{'PASS ✓' if j1['pass'] else 'FAIL ✗'}**\n")

    # 1.2 Loud-fail
    j2 = job1_r["job1_2"]
    lines.append(f"### 1.2 Loud-fail confirm\n")
    lines.append(f"- Original rows with `src_det_idx==-1`: **{j2['original_with_neg1']}** (must be 0)")
    lines.append(f"- Synthetic rows with `src_det_idx==-1`: **{j2['synth_with_neg1']}/{j2['synth_total']}** "
                 f"(must be all)")
    lines.append(f"- **{'PASS ✓' if j2['pass'] else 'FAIL ✗'}**\n")

    # 1.3 IoU spot-check
    j3 = job1_r["job1_3"]
    lines.append(f"### 1.3 Correctness spot-check (IoU)\n")
    lines.append(f"~{j3['n_sampled']} `box_source==\"original\"` rows sampled from **stage_6** "
                 f"(pre-smoothing). IoU computed against the NMS detection at `(frame_id, src_det_idx)`.\n")
    lines.append(f"| Metric | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| Median IoU | {j3['median_iou']:.4f} |")
    lines.append(f"| Mean IoU | {j3['mean_iou']:.4f} |")
    lines.append(f"| Min IoU | {j3['min_iou']:.4f} |")
    lines.append(f"| Below 0.85 | {j3['n_below_085']}/{j3['n_sampled']} |")
    lines.append(f"| Flagged (< 0.5 or missing) | {j3['n_flagged']} |")
    lines.append("")
    if j3["flagged_rows"]:
        lines.append("> [!WARNING]")
        lines.append(f"> {j3['n_flagged']} flagged rows:")
        for f in j3["flagged_rows"][:10]:
            lines.append(f"> - frame={f['frame_id']} track={f['track_id']} "
                         f"det_idx={f['src_det_idx']} IoU={f['iou']} — {f['reason']}")
        lines.append("")
    lines.append(f"**{'PASS ✓' if j3['pass'] else 'FLAG ⚠'}** "
                 f"(median ≥0.85 expected for Kalman-posterior vs raw detection)\n")

    # 1.4 Behavior-unchanged
    lines.append(f"### 1.4 Behavior-unchanged\n")
    lines.append(f"Covered by GUARD check above. **PASS ✓**\n")

    lines.append("---\n")

    # ── JOB 2: B2 Baseline ──
    lines.append("## JOB 2 — STEP 2 Baseline B2 (1-part PRTreID)\n")

    s0 = job2_r["step0"]
    lines.append(f"### Join method\n")
    lines.append(f"Exact key join `(frame_id, src_det_idx) → (frame_id, det_idx)` — NOT IoU.\n")
    lines.append(f"- Original rows: {s0['n_original_rows']}")
    lines.append(f"- Rows with embedding: {s0['n_with_embedding']} ({s0['join_rate_pct']}%)")
    lines.append(f"- Tracks with ≥1 embedding: {s0['n_tracks_with_embedding']}/{s0['n_tracks_total']}\n")

    ec = job2_r["event_coverage"]
    lines.append(f"### Event coverage\n")
    lines.append(f"- OCCLUSION + SPLIT fragmentation events: **{ec['total_occ_split']}**")
    lines.append(f"- Events with BOTH predecessor + successor embeddings joinable: "
                 f"**{ec['both_have_embeddings']}/{ec['total_occ_split']}** ({ec['coverage_pct']}%)")
    lines.append(f"- Prior IoU join coverage: 2/31 → key join: **{ec['both_have_embeddings']}/{ec['total_occ_split']}**\n")

    tp = job2_r.get("true_pair", {})
    rp = job2_r.get("random_pair", {})

    if tp.get("n", 0) > 0 and rp.get("n", 0) > 0:
        lines.append(f"### Predecessor↔successor separation\n")
        lines.append(f"| Metric | True pairs | Random pairs |")
        lines.append(f"|---|---|---|")
        lines.append(f"| n | {tp['n']} | {rp['n']} |")
        lines.append(f"| Mean cosine | {tp['mean']} | {rp['mean']} |")
        lines.append(f"| Median cosine | {tp['median']} | {rp['median']} |")
        lines.append(f"| Std | {tp['std']} | {rp['std']} |")
        lines.append(f"| Min | {tp['min']} | {rp['min']} |")
        lines.append(f"| Max | {tp['max']} | {rp['max']} |")
        lines.append("")

        lines.append(f"### Separation + floor\n")
        lines.append(f"- **AUC:** {job2_r.get('roc_auc', 'N/A')}")
        lines.append(f"- **Separation (true_mean − random_mean):** {job2_r.get('separation', 'N/A')}")
        lines.append(f"- **Best F1 threshold:** {job2_r.get('best_f1_threshold', 'N/A')} "
                     f"(F1={job2_r.get('best_f1', 'N/A')})")
        lines.append(f"- **Data-driven suggested floor:** {job2_r.get('suggested_floor', 'N/A')} "
                     f"(replaces the prior n=2 placeholder 0.75)")
        lines.append(f"- **Confidence:** {job2_r.get('confidence', 'N/A')} "
                     f"(n={ec['both_have_embeddings']} events)\n")
    elif tp.get("n", 0) > 0:
        lines.append(f"### True pairs only (no random pairs available)\n")
        lines.append(f"  True: n={tp['n']}, mean={tp['mean']}\n")
    else:
        lines.append(f"### No events with both embeddings — B2 cannot be measured\n")

    # ── Per-event detail table ──
    pr = job2_r.get("pair_records", [])
    if pr:
        lines.append(f"### Per-event detail\n")
        lines.append(f"| Successor | Predecessor | Cause | Gap | True cos | Rand mean | Pred embs | Succ embs |")
        lines.append(f"|---|---|---|---|---|---|---|---|")
        for p in pr:
            tc = f"{p['true_cosine']:.4f}" if p.get("true_cosine") is not None else "—"
            rc = f"{p['random_cosines_mean']:.4f}" if p.get("random_cosines_mean") is not None else "—"
            lines.append(f"| {p['successor_id']} | {p['predecessor_id']} | {p['cause']} | "
                         f"{p.get('gap_frames', '—')} | {tc} | {rc} | "
                         f"{p.get('pred_n_embs', 0)} | {p.get('succ_n_embs', 0)} |")
        lines.append("")

    lines.append("---\n")

    # ── VERDICT ──
    j1_pass = (job1_r["guard"]["pass"]
               and job1_r["job1_1"]["pass"]
               and job1_r["job1_2"]["pass"])
    j1_pct = job1_r["job1_1"]["join_pct"]
    med_iou = job1_r["job1_3"]["median_iou"]

    cov = ec["both_have_embeddings"]
    cov_total = ec["total_occ_split"]
    true_mean = tp.get("mean", "N/A")
    rand_mean = rp.get("mean", "N/A")
    floor = job2_r.get("suggested_floor", "N/A")

    if j1_pass:
        verdict = (f"§8 ACCEPTED (key-join {j1_pct:.2f}%, median box-IoU {med_iou:.4f}, "
                   f"behavior unchanged) · B2 baseline: cov {cov}/{cov_total}, "
                   f"true {true_mean} vs rand {rand_mean}, floor {floor}")
    else:
        failed_checks = []
        if not job1_r["guard"]["pass"]:
            failed_checks.append("GUARD")
        if not job1_r["job1_1"]["pass"]:
            failed_checks.append("key-join < 99%")
        if not job1_r["job1_2"]["pass"]:
            failed_checks.append("loud-fail")
        verdict = f"§8 FAILED at [{', '.join(failed_checks)}]"

    lines.append(f"## VERDICT\n")
    lines.append(f"**{verdict}**\n")

    with open(_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Report written: {_REPORT_PATH}")
    print(f"\n  VERDICT: {verdict}")


# ═══════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="§8 verification + B2 baseline")
    parser.add_argument("--skip-regen", action="store_true",
                        help="Skip pipeline regeneration (use existing pipeline_s8)")
    args = parser.parse_args()

    t_total = time.perf_counter()

    # Phase 1
    if args.skip_regen:
        s9_path = _S8_DIR / "stage_9_final.parquet"
        if not s9_path.exists():
            print(f"ERROR: --skip-regen but {s9_path} does not exist. Run without --skip-regen first.")
            sys.exit(1)
        print(f"\n  Skipping regeneration (--skip-regen). Using existing {_S8_DIR}")
    else:
        phase1_regenerate()

    # Phase 2
    job1_r = phase2_guard_and_job1()

    if not job1_r["guard"]["pass"]:
        print("\n  ⚠️  GUARD FAILED — stopping. §8 perturbed tracking behavior.")
        write_report(job1_r, {"step0": {}, "event_coverage": {}, "pair_records": []})
        sys.exit(1)

    # Phase 3
    job2_r = phase3_job2()

    # Phase 4
    write_report(job1_r, job2_r)

    elapsed = time.perf_counter() - t_total
    print(f"\n  Total elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()

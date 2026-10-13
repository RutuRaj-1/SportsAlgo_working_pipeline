#!/usr/bin/env python
"""Phase-1 #2 acceptance driver — run Stage 5c→9 for the CURRENT env config and measure.

DISPATCH: 2026-07-11_session30_DISPATCH_phase1_2_split.md §ACCEPTANCE.
Config is read from the environment at import (STAGE5_SPLIT_ENABLED / STAGE5_SPLIT_THRESHOLD /
STAGE5_SPLIT_CROP_FLAGS_PATH / PIPELINE_EXP_ID), so the bash driver sets env + exp_id per threshold and
invokes this once per config. Runs the torch-free tail (5c,6,7,8,9) on the existing embeddings — no pod,
no re-embed. Measures vs the appearance-ON baseline (run_swin6_appearance_ON stage_9, 86 tracks / 6.14
frags): impure tracklets (I0-2 probe re-run at floor), hallucinated co-present vetoes, frags/player, track
counts, HARM proxy (impure re-introduced by the re-stitch, measured on the FINAL tracks).

Usage (env already set by the bash driver):
    PIPELINE_EXP_ID=run_swin6_split_t080 STAGE5_SPLIT_ENABLED=1 STAGE5_SPLIT_THRESHOLD=0.80 \
      STAGE5_SPLIT_CROP_FLAGS_PATH=data/experiments/phase0_2026-07-11/i03_crop_flags.parquet \
      .venv/Scripts/python.exe scripts/probe_bpbreid/phase1_2_split_acceptance.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.config import (
    STAGE5_SPLIT_ENABLED, STAGE5_SPLIT_THRESHOLD, STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE,
    REID_APP_SIM_FLOOR, NEG_GRAPH_MIN_OVERLAP, PIPELINE_EXP_ID,
)
from src.exp_det_track.utils import get_checkpoint_dir
from src.exp_det_track.postprocess.reid_appearance import load_embeddings
from src.exp_det_track.postprocess.tracklet_split import _per_det_app, find_deepest_seam
from src.exp_det_track.tracker.neg_graph import build_negative_graph
import src.exp_det_track.stage_5c_split as s5c
import src.exp_det_track.stage_6_aflink as s6
import src.exp_det_track.stage_7_backfill as s7
import src.exp_det_track.stage_8_smooth as s8
import src.exp_det_track.stage_9_emit as s9

TRUE_PLAYERS = 14
FLOOR = REID_APP_SIM_FLOOR
VIDEO = str(_REPO / "data/test/test_1.mp4")
BASELINE_S9 = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline/stage_9_final.parquet"


def count_impure(tracks_df, emb_by_key, min_dets=12, min_side=5, floor=FLOOR):
    """Re-run the I0-2 purity test: n testable, n impure (deepest seam < floor), impure ids + their seam."""
    orig = tracks_df[tracks_df["box_source"] == "original"] if "box_source" in tracks_df.columns else tracks_df
    n_test = 0
    impure = []
    for tid, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        apps = []
        for r in g.itertuples(index=False):
            ea = emb_by_key.get((int(r.frame_id), int(r.src_det_idx)))
            if ea is not None:
                apps.append(_per_det_app(ea[0], ea[1]))
        if len(apps) < min_dets:
            continue
        n_test += 1
        seam, k = find_deepest_seam(apps, min_side)
        if k is not None and seam < floor:
            impure.append((int(tid), round(float(seam), 4)))
    return n_test, impure


def neg_hallucinated(tracks_df, impure_ids):
    """Impure tracklets tripping a co-present neg-graph edge (hallucinated overlaps)."""
    orig = tracks_df[tracks_df["box_source"] == "original"] if "box_source" in tracks_df.columns else tracks_df
    tf = {int(t): set(int(f) for f in g["frame_id"]) for t, g in orig.groupby("track_id")}
    neg = build_negative_graph(tf, NEG_GRAPH_MIN_OVERLAP)
    deg = {}
    for a, b in neg.to_pairs():
        deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
    return sum(1 for t in impure_ids if deg.get(t, 0) > 0), len(neg)


def main():
    exp_id = PIPELINE_EXP_ID
    ckpt = get_checkpoint_dir(exp_id)
    thr = STAGE5_SPLIT_THRESHOLD
    print("=" * 92)
    print("PHASE-1 #2 ACCEPTANCE | exp=%s | SPLIT_ENABLED=%s thr=%.2f min_dets=%d min_side=%d"
          % (exp_id, STAGE5_SPLIT_ENABLED, thr, STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE))
    print("=" * 92)

    emb_by_key = load_embeddings(pd.read_parquet(ckpt / "stage_2b_embeddings.parquet"))
    s5_df = pd.read_parquet(ckpt / "stage_5_tracks_merged.parquet")

    # --- run split -> 9 ---
    s5c.run(exp_id=exp_id, force_rerun=True)
    s6.run(exp_id=exp_id, force_rerun=True)
    s7.run(exp_id=exp_id, force_rerun=True, video_path=VIDEO, model_path="")
    s8.run(exp_id=exp_id, force_rerun=True)
    s9.run(exp_id=exp_id, force_rerun=True)

    s5c_path = ckpt / "stage_5c_tracks_split.parquet"
    s5c_df = pd.read_parquet(s5c_path) if s5c_path.exists() else s5_df
    s6_df = pd.read_parquet(ckpt / "stage_6_tracks_stitched.parquet")
    s9_df = pd.read_parquet(ckpt / "stage_9_final.parquet")
    base9 = pd.read_parquet(BASELINE_S9)

    # --- measure ---
    n_test_pre, impure_pre = count_impure(s5_df, emb_by_key, STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE)
    n_test_post, impure_post = count_impure(s5c_df, emb_by_key, STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE)
    n_test_s6, impure_s6 = count_impure(s6_df, emb_by_key, STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE)
    hallu_pre, negedges_pre = neg_hallucinated(s5_df, [t for t, _ in impure_pre])
    hallu_post, negedges_post = neg_hallucinated(s5c_df, [t for t, _ in impure_post])

    tr = lambda d: int(d["track_id"].nunique())
    n_split = tr(s5c_df) - tr(s5_df)
    frags_base = tr(base9) / TRUE_PLAYERS
    frags_on = tr(s9_df) / TRUE_PLAYERS

    print("\n-- tracklet purity (impure = deepest seam < floor %.4f) --" % FLOOR)
    print("  Stage-5 (pre-split) : testable=%d  IMPURE=%d  hallucinated-vetoes=%d (neg-edges=%d)"
          % (n_test_pre, len(impure_pre), hallu_pre, negedges_pre))
    print("  Stage-5c (post-split): testable=%d  IMPURE-remaining=%d  hallucinated-vetoes=%d (neg-edges=%d)"
          % (n_test_post, len(impure_post), hallu_post, negedges_post))
    print("  Stage-6 (post-restitch): testable=%d  IMPURE=%d  <== HARM proxy (re-stitch re-merged identities?)"
          % (n_test_s6, len(impure_s6)))
    if impure_s6:
        print("    Stage-6 impure ids/seam:", impure_s6[:8])

    print("\n-- track counts / frags --")
    print("  Stage-5=%d  ->5c=%d (split +%d)  ->6=%d  ->9=%d" % (tr(s5_df), tr(s5c_df), n_split, tr(s6_df), tr(s9_df)))
    print("  frags/player: baseline(appearance-ON)=%.2f (%d/14)  this-run=%.2f (%d/14)  delta=%+.2f"
          % (frags_base, tr(base9), frags_on, tr(s9_df), frags_on - frags_base))

    verdict_frag = "IMPROVED" if frags_on < frags_base - 1e-9 else ("SAME" if abs(frags_on-frags_base)<1e-9 else "WORSE")
    verdict_harm = "PASS(0)" if len(impure_s6) <= len(impure_pre) and len(impure_s6) == 0 else (
        "OK(<=pre)" if len(impure_s6) <= len(impure_pre) else "REGRESS")
    print("\n-- verdict --")
    print("  frags: %s | impure-resolved: %d->%d | hallucinated: %d->%d | HARM(s6 impure): %s"
          % (verdict_frag, len(impure_pre), len(impure_post), hallu_pre, hallu_post, verdict_harm))

    out = {
        "exp_id": exp_id, "split_enabled": bool(STAGE5_SPLIT_ENABLED), "threshold": thr,
        "floor": FLOOR, "min_dets": STAGE5_SPLIT_MIN_DETS, "min_side": STAGE5_SPLIT_MIN_SIDE,
        "n_split": n_split,
        "impure_pre": len(impure_pre), "impure_post_split": len(impure_post), "impure_post_restitch_s6": len(impure_s6),
        "testable_pre": n_test_pre, "testable_post": n_test_post, "testable_s6": n_test_s6,
        "hallucinated_pre": hallu_pre, "hallucinated_post": hallu_post,
        "tracks_s5": tr(s5_df), "tracks_s5c": tr(s5c_df), "tracks_s6": tr(s6_df), "tracks_s9": tr(s9_df),
        "frags_baseline": round(frags_base, 4), "frags_this_run": round(frags_on, 4),
        "frags_delta": round(frags_on - frags_base, 4),
        "impure_s6_ids": impure_s6, "impure_post_ids": impure_post,
        "verdict_frag": verdict_frag, "verdict_harm": verdict_harm,
    }
    (ckpt / "split_acceptance.json").write_text(json.dumps(out, indent=2))
    print("\n[acceptance] -> %s" % (ckpt / "split_acceptance.json"))
    print("=" * 92)


if __name__ == "__main__":
    main()

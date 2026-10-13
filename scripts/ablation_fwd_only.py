#!/usr/bin/env python
"""X4 (=R5) forward-only ablation — settle one-pass vs two-pass with data.

Adapter script (NO src/config/default changes). Prepares two experiment substrates that share the
SAME stage 1/2/3/4/5 inputs from the owner-label-keyed base `run_test1_base`, then runs stages 6->9
on each through the CURRENT default config (geometric AFLink ON; appearance/crop-gate/neg-graph OFF):

  * TWO-PASS   : stage-6 input = the real stage_5 fwd+bwd MERGE   (baseline)
  * FWD-ONLY   : stage-6 input = stage_3 forward tracks + box_source="original" (skip stage 4 + 5)

Only difference between the two runs is the stage-5 seed, so any downstream delta is exactly
"what the backward pass + merge buys". Compares: final track (ID) count, frame coverage (incl.
first-3-frames-of-birth, the min_hits cost), fragments-per-true-player on the 73 owner labels, and
a NONE-event false-merge HARM proxy.

Run: .venv/Scripts/python.exe scripts/ablation_fwd_only.py
"""
from __future__ import annotations
import json, shutil, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# Import stages 6-9 directly (torch-free) — run.py eagerly imports torch-heavy stages 1/2 which
# fail to load on this CPU dev box. Stages 6->9 are pure pandas/scipy/cv2.
import src.exp_det_track.stage_6_aflink   as _s6  # noqa: E402
import src.exp_det_track.stage_7_backfill as _s7  # noqa: E402
import src.exp_det_track.stage_8_smooth   as _s8  # noqa: E402
import src.exp_det_track.stage_9_emit     as _s9  # noqa: E402

# ---- fixed inputs (owner-label-keyed base substrate) -------------------------------------------
BASE_EXP   = _REPO / "data" / "experiments" / "stage2b_arms_2026-06-28" / "run_test1_base" / "pipeline"
OWNER_JSON = _REPO / "data" / "experiments" / "stage2b_arms_2026-06-28" / "visual_inspect" / "owner_labels.json"
VIDEO      = _REPO / "data" / "test" / "test_1.mp4"
MODEL      = _REPO / "models" / "yolo26l.pt"
# owner-label event window (from build_label_tool.py — the harness these labels were built against)
MAX_GAP, MAX_DIST = 90, 220

TWOPASS_EXP = "x4_twopass"   # stage-6 input = real fwd+bwd merge
FWDONLY_EXP = "x4_fwdonly"   # stage-6 input = fwd tracks only


def _pipeline_dir(exp_id: str) -> Path:
    d = _REPO / "data" / "experiments" / exp_id / "pipeline"
    d.mkdir(parents=True, exist_ok=True)
    return d


def prep_substrates() -> None:
    """Seed each experiment dir with a stage_5_tracks_merged.parquet (the stage-6 input)."""
    # TWO-PASS: real stage_5 merge, copied verbatim
    tp = _pipeline_dir(TWOPASS_EXP)
    shutil.copy2(BASE_EXP / "stage_5_tracks_merged.parquet", tp / "stage_5_tracks_merged.parquet")
    print(f"[prep] two-pass  seed: copied real stage_5 merge -> {tp/'stage_5_tracks_merged.parquet'}")

    # FWD-ONLY: forward tracks adapted to the stage_5 schema (add box_source="original")
    fwd = pd.read_parquet(BASE_EXP / "stage_3_tracks_forward.parquet")
    fwd = fwd.copy()
    fwd["box_source"] = "original"
    # match stage_5 column order for cleanliness (schema is a superset check only downstream)
    cols = ["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"]
    fwd = fwd[[c for c in cols if c in fwd.columns]]
    fo = _pipeline_dir(FWDONLY_EXP)
    fwd.to_parquet(fo / "stage_5_tracks_merged.parquet", index=False)
    print(f"[prep] fwd-only  seed: stage_3 forward + box_source -> {fo/'stage_5_tracks_merged.parquet'} "
          f"({len(fwd)} rows, {fwd.track_id.nunique()} fwd tracks)")


def run_config(exp_id: str) -> Path:
    print(f"\n{'='*70}\n[run] stages 6->9 on exp_id={exp_id}\n{'='*70}")
    # Drive stages directly (torch-free path). Each reads its predecessor's checkpoint from the
    # same pipeline dir. force_rerun=True so a stale stage_9 is regenerated; the stage_5 seed is
    # never deleted (only the __main__ --force path in run.py deletes checkpoints).
    _s6.run(exp_id=exp_id, force_rerun=True)
    _s7.run(exp_id=exp_id, force_rerun=True, video_path=str(VIDEO), model_path=str(MODEL),
            enable_optflow=False)
    _s8.run(exp_id=exp_id, force_rerun=True, method="gsi")
    _s9.run(exp_id=exp_id, force_rerun=True)
    return _pipeline_dir(exp_id) / "stage_9_final.parquet"


# ---- owner-label ground truth ------------------------------------------------------------------
def owner_pairs():
    """Return (real_pairs, none_pairs) from the 73/27 owner labels, reconstructed on the BASE substrate.
    real_pairs: list of (predecessor_track a, owner_true_successor_track ch)
    none_pairs: list of (predecessor_track a, geometric_guess_track b) the owner rejected."""
    s9 = pd.read_parquet(BASE_EXP / "stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    info = {}
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        info[t] = dict(f0=int(g.frame_id.iloc[0]), f1=int(g.frame_id.iloc[-1]),
                       b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float),
                       b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float))
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    ev = [(a, b) for a in T for b in T
          if a != b and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
          and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST]
    lab = json.load(open(OWNER_JSON))
    real = [(a, int(lab[str(ei)])) for ei, (a, b) in enumerate(ev)
            if lab.get(str(ei)) not in (None, "NONE", "BAD")]
    none = [(a, b) for ei, (a, b) in enumerate(ev) if lab.get(str(ei)) == "NONE"]
    return real, none


def base_track_dets():
    """Map each BASE final track_id -> set of (frame_id, src_det_idx) original-detection keys."""
    s9 = pd.read_parquet(BASE_EXP / "stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    d = defaultdict(set)
    for r in orig.itertuples(index=False):
        d[int(r.track_id)].add((int(r.frame_id), int(r.src_det_idx)))
    return d


def det_to_track(stage9_path: Path):
    """Map (frame_id, src_det_idx) -> final track_id in a config's stage_9 (original boxes only)."""
    s9 = pd.read_parquet(stage9_path)
    orig = s9[s9.box_source == "original"]
    m = {}
    for r in orig.itertuples(index=False):
        m[(int(r.frame_id), int(r.src_det_idx))] = int(r.track_id)
    return m


# ---- metrics -----------------------------------------------------------------------------------
def coverage_metrics(stage9_path: Path) -> dict:
    s9 = pd.read_parquet(stage9_path)
    orig = s9[s9.box_source == "original"]
    n_tracks = int(s9.track_id.nunique())
    # first-3-frames-of-birth coverage: for each track, how many of its first 3 active frames are
    # ORIGINAL detections (vs lost to the min_hits warmup, later kalman-filled or absent).
    birth_orig = birth_total = 0
    for t, g in s9.groupby("track_id"):
        g = g.sort_values("frame_id")
        head = g.head(3)
        birth_total += len(head)
        birth_orig += int((head.box_source == "original").sum())
    return dict(
        final_tracks   = n_tracks,
        total_rows     = int(len(s9)),
        orig_boxes     = int(len(orig)),
        synth_boxes    = int((s9.box_source != "original").sum()),
        frames_covered = int(s9.frame_id.nunique()),
        birth_orig_frac= round(birth_orig / max(1, birth_total), 4),
    )


def frag_per_player(real_pairs, base_dets, det2trk) -> dict:
    """Union-find the 73 owner pairs into true-player components; for each component count how many
    distinct final track_ids of `det2trk` its detections span. Lower = less fragmentation."""
    # union-find over base track_ids that appear in owner pairs
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    for a, ch in real_pairs:
        union(a, ch)
    comps = defaultdict(set)
    for node in list(parent):
        comps[find(node)].add(node)

    spans = []
    unmapped = 0
    for _, member_tracks in comps.items():
        xids = set()
        for bt in member_tracks:
            for key in base_dets.get(bt, ()):
                xt = det2trk.get(key)
                if xt is None:
                    unmapped += 1
                else:
                    xids.add(xt)
        if xids:
            spans.append(len(xids))
    spans = np.array(spans)
    return dict(
        n_components   = int(len(spans)),
        frag_mean      = round(float(spans.mean()), 3),
        frag_median    = float(np.median(spans)),
        frag_max       = int(spans.max()),
        frag_total     = int(spans.sum()),
        unified_1trk   = int((spans == 1).sum()),   # components fully kept in ONE final track
        unmapped_dets  = int(unmapped),
    )


def none_false_merge(none_pairs, base_dets, det2trk) -> dict:
    """HARM proxy: NONE-labelled (a -> geom-guess b) pairs the owner rejected. Count how many the
    config nonetheless UNIFIES (a's detections and b's detections share a dominant final track)."""
    def dominant(bt):
        c = defaultdict(int)
        for key in base_dets.get(bt, ()):
            xt = det2trk.get(key)
            if xt is not None:
                c[xt] += 1
        return max(c, key=c.get) if c else None
    harm = 0; usable = 0
    for a, b in none_pairs:
        da, db = dominant(a), dominant(b)
        if da is None or db is None:
            continue
        usable += 1
        if da == db:
            harm += 1
    return dict(none_usable=usable, none_false_merge=harm)


def main():
    prep_substrates()
    tp_s9 = run_config(TWOPASS_EXP)
    fo_s9 = run_config(FWDONLY_EXP)

    real, none = owner_pairs()
    base_dets  = base_track_dets()
    tp_map, fo_map = det_to_track(tp_s9), det_to_track(fo_s9)

    tp_cov, fo_cov = coverage_metrics(tp_s9), coverage_metrics(fo_s9)
    tp_frag = frag_per_player(real, base_dets, tp_map)
    fo_frag = frag_per_player(real, base_dets, fo_map)
    tp_harm = none_false_merge(none, base_dets, tp_map)
    fo_harm = none_false_merge(none, base_dets, fo_map)

    # sanity: two-pass config should reproduce the base final track count (96)
    base_cov = coverage_metrics(BASE_EXP / "stage_9_final.parquet")

    out = dict(
        owner_labels=dict(n_real=len(real), n_none=len(none)),
        base_reference=base_cov,
        two_pass=dict(**tp_cov, **tp_frag, **tp_harm),
        fwd_only=dict(**fo_cov, **fo_frag, **fo_harm),
    )
    print("\n\n" + "=" * 78)
    print("  X4 FORWARD-ONLY ABLATION — RESULTS")
    print("=" * 78)
    print(json.dumps(out, indent=2, default=str))

    rows = [
        ("final track (ID) count",        tp_cov["final_tracks"],    fo_cov["final_tracks"]),
        ("total rows (boxes)",            tp_cov["total_rows"],      fo_cov["total_rows"]),
        ("original detections retained",  tp_cov["orig_boxes"],      fo_cov["orig_boxes"]),
        ("synthetic (kalman/interp) boxes", tp_cov["synth_boxes"],   fo_cov["synth_boxes"]),
        ("frames covered",                tp_cov["frames_covered"],  fo_cov["frames_covered"]),
        ("birth first-3f original frac",  tp_cov["birth_orig_frac"], fo_cov["birth_orig_frac"]),
        ("owner true-player components",  tp_frag["n_components"],   fo_frag["n_components"]),
        ("frags/player (mean)",           tp_frag["frag_mean"],      fo_frag["frag_mean"]),
        ("frags/player (median)",         tp_frag["frag_median"],    fo_frag["frag_median"]),
        ("frags/player (max)",            tp_frag["frag_max"],       fo_frag["frag_max"]),
        ("components fully in 1 track",   tp_frag["unified_1trk"],   fo_frag["unified_1trk"]),
        ("NONE false-merge (HARM proxy)", f"{tp_harm['none_false_merge']}/{tp_harm['none_usable']}",
                                          f"{fo_harm['none_false_merge']}/{fo_harm['none_usable']}"),
    ]
    print("\n" + f"  {'METRIC':<34}{'TWO-PASS':>12}{'FWD-ONLY':>12}")
    print("  " + "-" * 58)
    for name, a, b in rows:
        print(f"  {name:<34}{str(a):>12}{str(b):>12}")

    outdir = _REPO / "data" / "experiments"
    (outdir / "x4_ablation_results.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\n[done] wrote {outdir/'x4_ablation_results.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""X1 · stabilize_eval.py — offline evaluation of FIVE Stage-6 stitching strategies on the
owner-labelled re-acquisition events. SCRIPTS-ONLY (SR1); does NOT touch src/ or the live pipeline.

Substrate (SR4/SR5 note): the 73+27 owner labels are event-index-keyed to the
`stage2b_arms_2026-06-28/run_test1_base` track set + arm-C(8-part occ-duke) embeddings — that is the
ONLY substrate in which `owner_labels.json` is meaningful. So this eval runs there (test1 = test_1.mp4,
the same video compute_affines.py registered), NOT on `run 24-06-2026`. The event space + candidate
lineups + arm-E cosines are reproduced by importing `derive_app_floor._build/_candidates` (byte-for-byte
the harness that produced the 92%/18% headline numbers). Geometry reuses `aflink.score_pair` READ-ONLY.

Arms (each is a way to SCORE / accept candidate stitches for a predecessor over its owner lineup):
  1 geometric baseline    — raw-pixel AFLink score_pair (gate 60f/100px/0.5). The number to beat.
  2 stabilized-geometric  — same score_pair, distances in the frame-0 virtual-panorama coords.
  3 stab + arm-E veto     — arm 2, but a candidate below the arm-E floor is rejected.
  4 appearance-led (G1)   — rank by arm-E cosine (>= floor); geometry only VETOES
                            (neg-graph co-presence, temporal overlap, generous stabilized-dist gate).
  4b appearance-led/fair  — arm 4 WITHOUT the co-presence/temporal vetoes (see the co-presence FINDING).
  5 lambda-blend          — score = L*geom_sim(stab) + (1-L)*armE ; L swept 0.1..0.9.

Metrics per arm (SR4), one table:
  rank_acc  = of 73 owner real-match events, top-scored candidate == owner pick  (score_labels parity)
  accepted  = of 73, ACCEPTED (passed the arm's stitch-accept gate) AND correct
  HARM      = of 100 (73 real + 27 NONE), ACCEPTED a stitch to a NON-owner-pick candidate (false merge)
  miss      = of 73, abstained (no accept) -> fragmentation
  none_ok   = of 27 NONE events, correctly abstained
Plus set-level: final-ID count after applying accepted merges (labelled events) + orphan-id absorption.

Run: .venv/Scripts/python.exe scripts/probe_stabilized/stabilize_eval.py
Report: docs/data/changes/2026-07-03_session27_X1_stabilized_eval.md
"""
from __future__ import annotations

import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from scripts.probe_bpbreid.derive_app_floor import _build, _candidates  # owner event space + candidates
from scripts.probe_bpbreid import derive_app_floor
from scripts.probe_bpbreid.build_label_tool import BASE, CLIP
from src.exp_det_track.postprocess.aflink import TrackletSummary, score_pair  # READ-ONLY geometry
from src.exp_det_track.postprocess.reid_appearance import mean_cosine as E_
from src.exp_det_track.tracker.neg_graph import build_negative_graph

# --- production geometry constants (SR2 — read from config, not invented) ---
from src.config import (AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX, AFLINK_SCORE_THRESH,
                        NEG_GRAPH_MIN_OVERLAP)

AFFINES = Path(__file__).resolve().parent / "affines.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
LABELS = json.load(open(BASE / "visual_inspect/owner_labels.json"))
ORPHAN_ID_START = 200_001                     # h2_orphan_audit.py:10
LAMBDAS = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 .. 0.9


# ===========================================================================
# Coordinate substrate: per-frame affine W_t (t->t-1) and cumulative C_t (t->0)
# ===========================================================================
def load_affines():
    df = pd.read_parquet(AFFINES).sort_values("frame_id").reset_index(drop=True)
    n = int(df.frame_id.max()) + 1
    W = np.repeat(np.eye(3, dtype=np.float64)[None], n, axis=0)
    for r in df.itertuples(index=False):
        W[int(r.frame_id)] = np.array([[r.a11, r.a12, r.tx],
                                       [r.a21, r.a22, r.ty],
                                       [0, 0, 1.0]])
    # cumulative C_t = W_1 @ W_2 @ ... @ W_t  (maps frame t -> frame 0)
    C = np.repeat(np.eye(3, dtype=np.float64)[None], n, axis=0)
    for t in range(1, n):
        C[t] = C[t - 1] @ W[t]
    return W, C, df


def _apply(M, x, y):
    p = M @ np.array([x, y, 1.0])
    return p[0], p[1]


def _windowed(W, f_src, f_dst):
    """Direct product W_{f_dst+1} @ ... @ W_{f_src}: maps frame f_src -> frame f_dst (f_dst<=f_src)
    WITHOUT routing through frame 0 (drift bounded by the gap length)."""
    M = np.eye(3)
    for k in range(f_dst + 1, f_src + 1):
        M = M @ W[k]
    return M


# ===========================================================================
# Per-track per-frame centroids (for overlap distances + set-level)
# ===========================================================================
def load_track_frames():
    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    cen = {}   # tid -> {frame: (cx,cy)}
    frames = {}  # tid -> set(frame)
    for t, g in orig.groupby("track_id"):
        d = {}
        for r in g.itertuples(index=False):
            d[int(r.frame_id)] = ((float(r.x1) + float(r.x2)) / 2, (float(r.y1) + float(r.y2)) / 2)
        cen[int(t)] = d
        frames[int(t)] = set(d)
    return cen, frames


# ===========================================================================
# Geometry: raw + stabilized TrackletSummary for score_pair reuse
# ===========================================================================
def _box_center_area(box):
    cx = (box[0] + box[2]) / 2; cy = (box[1] + box[3]) / 2
    area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
    return cx, cy, area


def _map_box_full(box, C, f):
    """Map a box's 4 corners into frame-0 coords, return the axis-aligned bbox [x1,y1,x2,y2]."""
    xs, ys = [], []
    for (x, y) in [(box[0], box[1]), (box[2], box[1]), (box[0], box[3]), (box[2], box[3])]:
        u, v = _apply(C[f], x, y); xs.append(u); ys.append(v)
    return np.array([min(xs), min(ys), max(xs), max(ys)])


def raw_summary(tid, info):
    f0, f1 = info[tid]["f0"], info[tid]["f1"]
    fcx, fcy, fa = _box_center_area(info[tid]["b0"])
    lcx, lcy, la = _box_center_area(info[tid]["b1"])
    return TrackletSummary(tid, f0, f1, fcx, fcy, lcx, lcy, fa, la)


def stab_summary(tid, info, C):
    f0, f1 = info[tid]["f0"], info[tid]["f1"]
    b0 = _map_box_full(info[tid]["b0"], C, f0)
    b1 = _map_box_full(info[tid]["b1"], C, f1)
    fcx, fcy, fa = _box_center_area(b0)
    lcx, lcy, la = _box_center_area(b1)
    return TrackletSummary(tid, f0, f1, fcx, fcy, lcx, lcy, fa, la)


# ===========================================================================
# Stabilized centroid distance for ANY ordered pair (a's tail vs c) — handles overlap
# ===========================================================================
def d_stab(a, c, info, cen, frames, C, W, mode="full"):
    """Stabilized centroid distance between predecessor `a` and candidate `c`.
    Overlap  -> median raw distance over shared frames (same frame => no composition needed).
    Gap      -> a.last vs c.first mapped into a common frame (full: frame0 ; windowed: frame a.f1)."""
    shared = frames[a] & frames[c]
    if shared:
        ds = [np.hypot(cen[a][f][0] - cen[c][f][0], cen[a][f][1] - cen[c][f][1]) for f in shared]
        return float(np.median(ds))
    # No shared frames: compare the two temporally-ADJACENT endpoints (earlier.last vs later.first).
    ea = _box_center_area(info[a]["b1"])[:2]; sa = _box_center_area(info[a]["b0"])[:2]
    ec = _box_center_area(info[c]["b1"])[:2]; sc = _box_center_area(info[c]["b0"])[:2]
    opts = []
    if info[c]["f0"] >= info[a]["f1"]:      # a earlier: a.last(f1a) -> c.first(f0c)
        opts.append((info[a]["f1"], ea, info[c]["f0"], sc))
    if info[a]["f0"] >= info[c]["f1"]:      # c earlier: c.last(f1c) -> a.first(f0a)
        opts.append((info[c]["f1"], ec, info[a]["f0"], sa))
    if not opts:                             # interleaved (rare) -> nearest a.last / c.first
        opts.append((info[a]["f1"], ea, info[c]["f0"], sc))
    e_f, e_pt, l_f, l_pt = min(opts, key=lambda o: abs(o[2] - o[0]))
    if mode == "full":
        ue, ve = _apply(C[e_f], *e_pt); ul, vl = _apply(C[l_f], *l_pt)
    else:                                    # windowed: map later.first (l_f) -> earlier frame (e_f)
        M = _windowed(W, l_f, e_f); ul, vl = _apply(M, *l_pt); ue, ve = e_pt
    return float(np.hypot(ue - ul, ve - vl))


# ===========================================================================
# Arm-E floor (SR2 — derived, not hardcoded)
# ===========================================================================
def get_floor():
    buf = io.StringIO()
    with redirect_stdout(buf):
        floor = derive_app_floor.main()
    return float(floor), buf.getvalue()


# ===========================================================================
# MAIN
# ===========================================================================
def main():
    W, C, adf = load_affines()
    aC, info, T, ev, cohortF, sims = _build()
    cen, frames = load_track_frames()
    floor, floor_log = get_floor()
    neg = build_negative_graph({t: frames[t] for t in T}, NEG_GRAPH_MIN_OVERLAP)

    print("=" * 90)
    print("X1 STABILIZED-STITCH EVAL  (substrate: stage2b_arms_2026-06-28/run_test1_base, test_1.mp4)")
    print("=" * 90)
    print(f"tracks in owner space={len(T)}  events={len(ev)}  affine-frames={C.shape[0]}")
    print(f"arm-E floor (Youden-J, derive_app_floor) = {floor:.4f}")
    print(f"geometry gates (config): max_gap={AFLINK_MAX_GAP_FRAMES}f  max_dist={AFLINK_MAX_DIST_PX}px  "
          f"score_thresh={AFLINK_SCORE_THRESH}  neg_graph_min_overlap={NEG_GRAPH_MIN_OVERLAP}")

    # --- collect owner-true pairs (pred a, owner pick ch) for GATE derivation + veto impact ---
    # The SAME physical (a,ch) match recurs across several events (different geom-guess b, same owner
    # pick). GATE + veto-impact are per-PAIR properties -> dedupe (per-event scoring stays at 73 below).
    n_events_real = 0
    _pairs = []
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch in (None, "NONE", "BAD"):
            continue
        n_events_real += 1
        ch = int(ch)
        cand, _ = _candidates(a, b, info, T, cohortF, sims)
        if ch in cand:
            _pairs.append((a, ch))
    true_pairs = sorted(set(_pairs))
    print(f"owner real-match events={n_events_real}; UNIQUE owner-true (pred,pick) pairs={len(true_pairs)}")

    # stabilized-distance GATE = p95 of stabilized centroid dist over owner-TRUE pairs (SR2)
    td = np.array([d_stab(a, ch, info, cen, frames, C, W, "full") for a, ch in true_pairs])
    GATE = float(np.percentile(td, 95))
    print(f"\nstabilized-dist GATE = p95 of stabilized centroid dist over {len(true_pairs)} owner-TRUE "
          f"pairs = {GATE:.1f}px  (min={td.min():.0f} med={np.median(td):.0f} max={td.max():.0f})")

    # ------------------------------------------------------------------
    # VETO-IMPACT (the headline co-presence finding)
    # ------------------------------------------------------------------
    n_overlap = sum(1 for a, ch in true_pairs if frames[a] & frames[ch])
    n_neg = sum(1 for a, ch in true_pairs if len(frames[a] & frames[ch]) > NEG_GRAPH_MIN_OVERLAP)
    def raw_reject(a, ch):
        return score_pair(raw_summary(a, info), raw_summary(ch, info),
                          AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX) is None
    n_rawgate = sum(1 for a, ch in true_pairs if raw_reject(a, ch))
    n_gate = sum(1 for a, ch in true_pairs if d_stab(a, ch, info, cen, frames, C, W, "full") > GATE)
    n_floor = sum(1 for a, ch in true_pairs if E_(aC[a], aC[ch]) < floor)
    NTP = len(true_pairs)
    print("\n--- VETO IMPACT on the %d owner-TRUE matches (how many each geometric veto would REJECT) ---" % NTP)
    print(f"  temporal-overlap veto      : rejects {n_overlap}/{NTP} ({100*n_overlap/NTP:.0f}%)  <-- co-present 'same player' fragments")
    print(f"  neg-graph co-presence(> {NEG_GRAPH_MIN_OVERLAP}f): rejects {n_neg}/{NTP} ({100*n_neg/NTP:.0f}%)")
    print(f"  raw AFLink gate(60f/100px) : rejects {n_rawgate}/{NTP} ({100*n_rawgate/NTP:.0f}%)")
    print(f"  stabilized-dist GATE(p95)  : rejects {n_gate}/{NTP} ({100*n_gate/NTP:.0f}%)  (by construction ~5%)")
    print(f"  arm-E floor({floor:.3f})       : rejects {n_floor}/{NTP} ({100*n_floor/NTP:.0f}%)")

    # ------------------------------------------------------------------
    # Per-arm candidate scoring
    # ------------------------------------------------------------------
    # Each arm: given (a, candidate c) -> (score, eligible_for_accept)
    def geom_raw(a, c):
        s = score_pair(raw_summary(a, info), raw_summary(c, info), AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX)
        return (s if s is not None else -np.inf), (s is not None and s >= AFLINK_SCORE_THRESH)

    def geom_stab(a, c, mode="full"):
        Csum_a = stab_summary(a, info, C) if mode == "full" else None
        if mode == "full":
            s = score_pair(stab_summary(a, info, C), stab_summary(c, info, C),
                           AFLINK_MAX_GAP_FRAMES, AFLINK_MAX_DIST_PX)
        else:
            # windowed geometric: only defined for strictly-after gap pairs
            f1a, f0c = info[a]["f1"], info[c]["f0"]
            if not (f0c > f1a) or (f0c - f1a) > AFLINK_MAX_GAP_FRAMES:
                s = None
            else:
                d = d_stab(a, c, info, cen, frames, C, W, "windowed")
                if d > AFLINK_MAX_DIST_PX:
                    s = None
                else:
                    ra, rc = raw_summary(a, info), raw_summary(c, info)
                    gap = f0c - f1a
                    aa, ab = ra.last_area, rc.first_area
                    if aa <= 0 or ab <= 0 or not (0.5 <= aa / ab <= 2.0):
                        s = None
                    else:
                        s = ((1 - d / AFLINK_MAX_DIST_PX) + (1 - gap / AFLINK_MAX_GAP_FRAMES)
                             + (1 - abs(aa - ab) / max(aa, ab))) / 3
        return (s if s is not None else -np.inf), (s is not None and s >= AFLINK_SCORE_THRESH)

    def geom_sim_stab(a, c):
        """smooth stabilized geometric similarity in [0,1] for the lambda-blend (0 = beyond gate)."""
        d = d_stab(a, c, info, cen, frames, C, W, "full")
        return max(0.0, 1.0 - d / GATE)

    def arm_scores(a, c, mode="full"):
        """Return dict arm -> (score, eligible) for the fixed arms (lambda handled separately)."""
        cos = E_(aC[a], aC[c])
        d = d_stab(a, c, info, cen, frames, C, W, mode)
        overlap = bool(frames[a] & frames[c])
        neg_excl = neg.is_mutually_exclusive(a, c)
        gr_s, gr_e = geom_raw(a, c)
        gs_s, gs_e = geom_stab(a, c, mode)
        out = {}
        out["1"] = (gr_s, gr_e)                                   # raw geometric
        out["2"] = (gs_s, gs_e)                                   # stabilized geometric
        out["3"] = (gs_s, gs_e and cos >= floor)                 # stab + arm-E veto
        # arm4 (literal spec): appearance-led, geometry vetoes incl. co-presence + overlap
        e4 = (cos >= floor) and (d <= GATE) and (not overlap) and (not neg_excl)
        out["4"] = (cos, e4)
        # arm4b (fair): drop the co-presence/temporal vetoes
        e4b = (cos >= floor) and (d <= GATE)
        out["4b"] = (cos, e4b)
        return out

    def lam_score(a, c, lam, mode="full"):
        cos = E_(aC[a], aC[c])
        gsim = geom_sim_stab(a, c)
        d = d_stab(a, c, info, cen, frames, C, W, mode)
        elig = d <= GATE and not neg.is_mutually_exclusive(a, c)   # generous geom sanity only
        return lam * gsim + (1 - lam) * cos, elig

    # ------------------------------------------------------------------
    # Score every owner event
    # ------------------------------------------------------------------
    FIXED = ["1", "2", "3", "4", "4b"]
    def eval_arm(scorer):
        """scorer(a,c)->(score,eligible). Returns metrics dict."""
        rank_ok = acc_ok = harm = miss = none_ok = 0
        n_real = n_none = 0
        merges = []   # accepted (a, pick) for set-level
        for ei, (a, b) in enumerate(ev):
            ch = LABELS.get(str(ei))
            if ch in (None, "BAD"):
                continue
            cand, _ = _candidates(a, b, info, T, cohortF, sims)
            scored = [(c, *scorer(a, c)) for c in cand]
            ranked = sorted(scored, key=lambda x: x[1], reverse=True)
            top_c, top_s, top_e = ranked[0]
            accepted = top_e and top_s > -np.inf
            if ch == "NONE":
                n_none += 1
                if not accepted:
                    none_ok += 1
                else:
                    harm += 1
                    merges.append((a, top_c))
                continue
            n_real += 1
            ch = int(ch)
            if ch not in cand:
                # parity with score_labels: owner pick not shown -> excluded from rank denom
                continue
            if top_c == ch:
                rank_ok += 1
            if accepted:
                merges.append((a, top_c))
                if top_c == ch:
                    acc_ok += 1
                else:
                    harm += 1
            else:
                miss += 1
        return dict(rank_ok=rank_ok, n_real=n_real, acc_ok=acc_ok, harm=harm, miss=miss,
                    none_ok=none_ok, n_none=n_none, merges=merges)

    results = {}
    for arm in FIXED:
        results[arm] = eval_arm(lambda a, c, ar=arm: arm_scores(a, c)[ar])

    # arm5 lambda sweep
    lam_results = {lam: eval_arm(lambda a, c, L=lam: lam_score(a, c, L)) for lam in LAMBDAS}
    best_lam = max(LAMBDAS, key=lambda L: (lam_results[L]["rank_ok"], -lam_results[L]["harm"]))
    results["5"] = lam_results[best_lam]

    # ------------------------------------------------------------------
    # Set-level: apply accepted merges, count final IDs + orphan absorption
    # ------------------------------------------------------------------
    def setlevel(merges):
        parent = {t: t for t in T}
        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]; x = parent[x]
            return x
        def union(x, y):
            rx, ry = find(x), find(y)
            if rx == ry: return
            lo, hi = (rx, ry) if rx < ry else (ry, rx)   # lower id canonical (AFLink convention)
            parent[hi] = lo
        for a, c in merges:
            union(a, c)
        comps = {find(t) for t in T}
        absorbed = [t for t in T if find(t) != t]
        orphan_absorbed = [t for t in absorbed if t >= ORPHAN_ID_START]
        return len(comps), len(absorbed), len(orphan_absorbed)

    # ------------------------------------------------------------------
    # TABLE
    # ------------------------------------------------------------------
    names = {"1": "geometric-raw (baseline)", "2": "stabilized-geometric",
             "3": "stab + arm-E veto", "4": "appearance-led (literal spec)",
             "4b": "appearance-led (veto-free/fair)", "5": f"lambda-blend (best L={best_lam})"}
    print("\n" + "=" * 108)
    print("5-ARM RESULTS  (owner labels: 73 real-match, 27 NONE, 12 BAD-excluded)")
    print("=" * 108)
    hdr = f"{'arm':32s} {'rank_acc/73':>12s} {'accepted_ok':>11s} {'HARM':>5s} {'miss':>5s} {'none_ok/27':>11s} {'finalIDs':>9s} {'orph_abs':>8s}"
    print(hdr); print("-" * len(hdr))
    ntracks = len(T)
    for arm in ["1", "2", "3", "4", "4b", "5"]:
        r = results[arm]
        fid, absorbed, orph = setlevel(r["merges"])
        ra = f"{r['rank_ok']}/{r['n_real']} ({100*r['rank_ok']/max(1,r['n_real']):.0f}%)"
        print(f"{names[arm]:32s} {ra:>12s} {r['acc_ok']:>11d} {r['harm']:>5d} {r['miss']:>5d} "
              f"{r['none_ok']:>7d}/{r['n_none']:<3d} {fid:>9d} {orph:>8d}")
    print(f"\n(starting tracks in owner space = {ntracks}; finalIDs = components after applying that "
          f"arm's ACCEPTED merges on labelled events; orph_abs = orphan-id (>= {ORPHAN_ID_START}) tracks absorbed)")

    # arm5 lambda curve
    print("\n--- arm 5 lambda-blend curve  (score = L*stab_geom_sim + (1-L)*arm_E_cos) ---")
    print(f"{'lambda':>7s} {'rank_acc/73':>12s} {'HARM':>5s} {'miss':>5s} {'none_ok':>8s}")
    for L in LAMBDAS:
        r = lam_results[L]
        star = "  <-- best" if L == best_lam else ""
        print(f"{L:>7.1f} {r['rank_ok']:>7d}/{r['n_real']:<4d} {r['harm']:>5d} {r['miss']:>5d} {r['none_ok']:>4d}/{r['n_none']:<3d}{star}")

    # persist a machine-readable summary next to the report
    summ = {
        "floor": floor, "GATE_p95": GATE, "n_true_pairs": NTP,
        "veto_impact": {"overlap": n_overlap, "neg_graph": n_neg, "raw_gate": n_rawgate,
                        "stab_gate": n_gate, "floor": n_floor},
        "arms": {arm: {k: v for k, v in results[arm].items() if k != "merges"} for arm in results},
        "best_lambda": best_lam,
        "lambda_curve": {str(L): {k: v for k, v in lam_results[L].items() if k != "merges"} for L in LAMBDAS},
    }
    out = Path(__file__).resolve().parent / "eval_summary.json"
    out.write_text(json.dumps(summ, indent=2))
    print(f"\n[stabilize_eval] machine-readable summary -> {out}")


if __name__ == "__main__":
    main()

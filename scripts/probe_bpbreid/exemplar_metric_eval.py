#!/usr/bin/env python
"""X3 (session 27) — exemplar-set track-metric eval.

QUESTION: arm-E currently aggregates a track's appearance by a visibility-weighted per-part TEMPORAL
MEAN over *all* frames (`aggregate_track_parts` -> `mean_cosine`). The frame-mean washes out pose
diversity. Does an EXEMPLAR-SET metric — keep a few good crops per track, compare best-to-best —
separate re-acquisition pairs better on the owner labels?

This is scripts-only (SR1) and reuses the SHARED harness (SR4): the exact event / candidate / owner-
label construction of `score_labels.py` (hence `build_label_tool.py`), so results compose with the
92 % arm-E baseline. The only thing swapped is the per-track-pair similarity function.

Variants scored (prompt PROMPT 5):
  (i)   mean        — current all-frame mean-of-means  [BASELINE, K-independent = arm-E `E_`]
  (ii)  max_exemplar   — MAX over the K*K exemplar-pair cosines
  (iii) topk_exemplar  — MEAN of the top-3 of the K*K exemplar-pair cosines
for K in {3, 5, 10} exemplars per track.

Each exemplar-pair cosine is the SAME production math (`mean_cosine` on two single-frame arm-E
descriptors) — no forked metric.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/exemplar_metric_eval.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# Reuse the harness constants + arm math EXACTLY (SR4). aP/E_/cosp come from the production module
# via build_label_tool, so this eval scores the same code path score_labels.py proved at 92 %.
from scripts.probe_bpbreid.build_label_tool import (  # noqa: E402
    aS, aP, load, A_, M_, D_, E_, cosp, BASE, CLIP, MAX_GAP, MAX_DIST, MAX_CAND,
)

LABELS = json.load(open(BASE / "visual_inspect/owner_labels.json"))
K_GRID = [3, 5, 10]
TOPK_N = 3  # variant (iii): mean of the top-3 exemplar-pair cosines (fixed, matches prompt)


def single_frame_desc(ee: np.ndarray, vv: np.ndarray):
    """One arm-E descriptor for ONE crop: run the production aggregator on a length-1 track so each
    part row is L2-normalized exactly as the multi-frame path does. Returns (parts[K,D], vis[K])."""
    return aP(ee[None, :, :], vv[None, :])


def build():
    """Replicate score_labels.py's setup, and ADDITIONALLY collect per-track exemplar pools (arm C =
    occ-duke 8-part = arm E), each pool sorted by crop quality (height+conf)."""
    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    rA, rB, rC = load("armA_prtreid"), load("armB_duke5"), load("armC_occduke8")
    aA, aB, aC, info = {}, {}, {}, {}
    pools = {}   # track_id -> list[(quality, desc)] sorted best-first (quality-ranked exemplars)
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        EA, VA, EB, VB, EC, VC = [], [], [], [], [], []
        exemplars = []  # (height, conf, ee, vv) for arm-C-valid crops of this track
        for r in g.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]); VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]); VB.append(rB[k][1])
            if k in rC:
                EC.append(rC[k][0]); VC.append(rC[k][1])
                exemplars.append((float(r.y2 - r.y1), float(r.conf), rC[k][0], rC[k][1]))
        if not EC:
            continue
        aA[t] = aS(np.array(EA), np.array(VA)) if EA else None
        aB[t] = aP(np.array(EB), np.array(VB)) if EB else None
        aC[t] = aP(np.array(EC), np.array(VC))
        info[t] = dict(f0=int(g.frame_id.iloc[0]), f1=int(g.frame_id.iloc[-1]),
                       b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
                       b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float))
        # Crop-quality ranking (SR2 — no magic number): height and conf are both "higher = better"
        # but live on different scales, so combine them WITHOUT a hand-picked weight by min-max
        # normalizing EACH within the track to [0,1] and summing (equal weight). Degenerate range
        # (all-equal or single crop) -> 0.5 for that axis. Sort descending, take top-K by slice.
        h = np.array([e[0] for e in exemplars]); c = np.array([e[1] for e in exemplars])
        def _norm(x):
            lo, hi = x.min(), x.max()
            return (x - lo) / (hi - lo) if hi - lo > 1e-9 else np.full(len(x), 0.5)
        q = _norm(h) + _norm(c)
        order = np.argsort(-q, kind="stable")
        pools[t] = [(float(q[i]), single_frame_desc(exemplars[i][2], exemplars[i][3])) for i in order]
    return aA, aB, aC, info, pools


def exemplar_matrix(pa, pb, K):
    """K*K matrix of exemplar-pair cosines (arm-E mean_cosine) between the top-K exemplars of a,b."""
    da = [d for _, d in pa[:K]]; db = [d for _, d in pb[:K]]
    return np.array([[E_(x, y) for y in db] for x in da])


def main():
    aA, aB, aC, info, pools = build()
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    # Event set — identical to score_labels.py (SR4).
    ev = [(a, b) for a in T for b in T
          if a != b and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
          and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST]

    def cohortF(a, co):
        cm = np.stack([cosp(aC[a][0], aC[c][0]) for c in co]); w = cm.std(0); s = w.sum()
        return w / s if s > 1e-9 else np.ones(8) / 8

    def sims(a, c, wF):  # the A-F sims used ONLY to rank distractors -> identical candidate sets
        sa = A_(aA[a], aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb = M_(aB[a], aB[c]) if aB.get(a) and aB.get(c) else None
        return dict(A=sa, B=sb, C=M_(aC[a], aC[c]), D=D_(aC[a], aC[c]),
                    E=E_(aC[a], aC[c]), F=float((wF * cosp(aC[a][0], aC[c][0])).sum()))

    # variant per-pair scorers: name -> f(a, c, K) -> similarity
    def v_mean(a, c, K): return E_(aC[a], aC[c])                     # (i) BASELINE, K-independent
    def v_max(a, c, K):  return float(exemplar_matrix(pools[a], pools[c], K).max())   # (ii)
    def v_topk(a, c, K):                                            # (iii)
        m = np.sort(exemplar_matrix(pools[a], pools[c], K).ravel())[::-1]
        return float(m[:TOPK_N].mean())

    def _agg_topk(t, K):  # mean-of-means over ONLY the top-K quality crops of a track
        embs = np.stack([d[0] for _, d in pools[t][:K]])            # [k, P, D] (each part unit-norm)
        parts = embs.mean(0)
        n = np.linalg.norm(parts, axis=1, keepdims=True)
        return (np.where(n > 1e-9, parts / n, parts), None)
    def v_mean_topk(a, c, K):  # DIAGNOSTIC: isolates selection from best-to-best pairing
        return E_(_agg_topk(a, K), _agg_topk(c, K))
    VARIANTS = [("mean", v_mean), ("max_exemplar", v_max), ("topk_exemplar", v_topk),
                ("mean_topk[diag]", v_mean_topk)]

    # Per (variant,K): accuracy on owner real-match events + mean owner-vs-best-distractor margin.
    def score(scorer, K):
        tot = cor = 0; margins = []
        for ei, (a, b) in enumerate(ev):
            ch = LABELS.get(str(ei))
            if ch is None or ch in ("BAD", "NONE"):
                continue
            ch = int(ch)
            sf = info[b]["f0"]
            dist = [t for t in T if t not in (a, b) and info[t]["f0"] <= sf <= info[t]["f1"]]
            co = [b] + dist; wF = cohortF(a, co)
            # identical candidate-set construction to score_labels.py (rank distractors by max A-F sim)
            scored = [(d, max([v for v in sims(a, d, wF).values() if v is not None] + [0])) for d in dist]
            scored.sort(key=lambda x: -x[1])
            cand = [b] + [d for d, _ in scored[:MAX_CAND - 1]]
            if ch not in cand:
                continue
            vals = [(cc, scorer(a, cc, K)) for cc in cand]
            top = max(vals, key=lambda x: x[1])[0]
            tot += 1; cor += (top == ch)
            s_pick = dict(vals)[ch]
            s_best_dist = max([s for cc, s in vals if cc != ch], default=float("-inf"))
            margins.append(s_pick - s_best_dist)
        return cor, tot, float(np.mean(margins)) if margins else float("nan")

    # ---- report ----
    n_ex = np.array([len(p) for p in pools.values()])
    print(f"[X3] substrate={BASE.name}/{CLIP}  arm=armC_occduke8 (8-part occ-duke = arm E)")
    print(f"[X3] tracks with arm-E crops: {len(pools)}  | exemplars/track: "
          f"min={n_ex.min()} med={int(np.median(n_ex))} max={n_ex.max()} "
          f"| tracks with <10 crops: {(n_ex < 10).sum()}, <5: {(n_ex < 5).sum()}, <3: {(n_ex < 3).sum()}")
    print(f"[X3] owner real-match events scored: {sum(1 for ei in range(len(ev)) if LABELS.get(str(ei)) not in (None,'BAD','NONE'))}")
    print(f"[X3] quality = minmax(height)+minmax(conf) within track; K in {K_GRID}; topk_exemplar N={TOPK_N}\n")

    print(f"{'variant':<15}{'K':>4}{'acc':>12}{'mean_margin':>14}")
    print("-" * 45)
    base_c = base_t = None
    for name, fn in VARIANTS:
        for K in K_GRID:
            cor, tot, mg = score(fn, K)
            if name == "mean":
                if base_c is None:
                    base_c, base_t = cor, tot
                tag = "  [BASELINE, K-independent]" if K == K_GRID[0] else ""
                print(f"{name:<15}{K:>4}{f'{cor}/{tot} ({100*cor/tot:.0f}%)':>12}{mg:>14.4f}{tag}")
            else:
                d = cor - base_c
                print(f"{name:<15}{K:>4}{f'{cor}/{tot} ({100*cor/tot:.0f}%)':>12}{mg:>14.4f}"
                      f"   delta vs baseline: {d:+d}")
    print(f"\n[X3] baseline (mean, all-frame) = {base_c}/{base_t} ({100*base_c/base_t:.0f}%)  <- number to beat")
    print("[X3] SR4 note: final-ID / orphan-survivor / frame-coverage are stitch-application metrics;")
    print("     X3 scores a similarity metric's DISCRIMINATION, applies no stitches -> those are N/A here.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Derive the swin6 vis-weighted absolute cosine FLOOR from the OWNER labels — the real B2 floor for the
§4b appearance re-acq consumer on the in-domain model. NOT a magic number: COMPUTED from owner_labels.json.
Session-29: the metric is the WIRED masked_mean_cosine (swin6 vis-weighted, Part C.2); the earlier 0.9186
was the occ-duke arm-E (vis-free) floor and is RETIRED. Construction below is otherwise unchanged.

Construction (byte-identical to score_labels.py so the floor lives in the same event space as the 92%):
  * positive class  = per real-match event, arm-E cosine between the predecessor and the OWNER's TRUE
                      match candidate  ->  E_(aC[pred], aC[owner_pick]).  These SHOULD pass (>= floor).
  * negative class  = per NONE event (owner: true player not among the shown candidates), the MAX arm-E
                      cosine over the SAME shown candidate set  ->  the strongest false alarm the floor
                      must REJECT (< floor).  BAD crops are excluded (detection problems, not ReID).

The floor is the cosine threshold that best separates the two. We report BOTH the Youden-J (ROC) and the
accuracy-max threshold, and SELECT one with a stated rationale. Emits the number + separation stats; the
selected value is copied into config REID_APP_SIM_FLOOR with a comment citing this script.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/derive_app_floor.py
"""
from __future__ import annotations
import json, os, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import pandas as pd
from scripts.probe_bpbreid.build_label_tool import (  # exact same harness constants + metrics
    aS, aP, load, A_, M_, D_, E_, cosp, BASE, CLIP, MAX_GAP, MAX_DIST, MAX_CAND,
)
# The WIRED consumer metric (session-29): swin6 vis-weighted (masked) cosine. Importing the production
# function (not re-implementing) makes the floor live in the SAME event space the consumer scores in —
# masked_mean_cosine is numerically identical to build_label_tool's M_, so derive == score == wired.
from src.exp_det_track.postprocess.reid_appearance import masked_mean_cosine

# swin6 arm: CLIP=test1 embedded by the from_test2 checkpoint (cross-split leakage-clean; the only
# owner-labelled direction). Candidate sets + event indices stay occ-duke-ranked (owner's original
# sets) — only the FLOOR-scoring metric is swin6 vis-weighted (parity with session-29 Part C).
# Parameterised 2026-07-16 (was a hardcoded literal), same env var as score_labels.py.
# ⚠️ THE FLOOR IS ARM-SPECIFIC. REID_APP_SIM_FLOOR=0.9098 was derived on THIS arm — swin6 with the
# default STRETCH resize. Any change to crop geometry (REID_RESIZE_ASPECT_PRESERVE, REID_CROP_CONTEXT_MARGIN,
# REID_MIN_BBOX_H) shifts the cosine distribution the floor sits on, so the floor MUST be re-derived on the
# arm you intend to ship. Running a pipeline with new crop geometry against an old floor applies the wrong
# operating point: too loose => HARM, too tight => fragments, and the frags number means nothing either way.
#   SCORE_LABELS_ARM=armASP1_swin6 python scripts/probe_bpbreid/derive_app_floor.py
SWIN_ARM = os.getenv("SCORE_LABELS_ARM", "armG_swin6_from_test2")
LABELS = json.load(open(BASE / "visual_inspect/owner_labels.json"))


def _gM(aG, a, c):
    """swin6 vis-weighted (masked) cosine; None if either track lacks a swin descriptor, NaN-safe caller."""
    return masked_mean_cosine(aG[a], aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None


def _ok(v):
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def _build():
    """Reproduce score_labels.py aggregation + event list EXACTLY."""
    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    rA, rB, rC = load("armA_prtreid"), load("armB_duke5"), load("armC_occduke8")
    rG = load(SWIN_ARM)
    aA, aB, aC, aG, info = {}, {}, {}, {}, {}
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        EA, VA, EB, VB, EC, VC, EG, VG = [], [], [], [], [], [], [], []
        for r in g.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]); VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]); VB.append(rB[k][1])
            if k in rC: EC.append(rC[k][0]); VC.append(rC[k][1])
            if k in rG: EG.append(rG[k][0]); VG.append(rG[k][1])
        if not EC: continue
        aA[t] = aS(np.array(EA), np.array(VA)) if EA else None
        aB[t] = aP(np.array(EB), np.array(VB)) if EB else None
        aC[t] = aP(np.array(EC), np.array(VC))
        aG[t] = aP(np.array(EG), np.array(VG)) if EG else None   # swin6 vis-weighted temporal aggregate
        info[t] = dict(f0=int(g.frame_id.iloc[0]), f1=int(g.frame_id.iloc[-1]),
                       b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
                       b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float))
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    ev = [(a, b) for a in T for b in T if a != b
          and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
          and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST]

    def cohortF(a, co):
        cm = np.stack([cosp(aC[a][0], aC[c][0]) for c in co]); w = cm.std(0); s = w.sum()
        K = len(aC[a][0]); return w / s if s > 1e-9 else np.ones(K) / K  # K read from loaded shape (occ-duke-ranked cohort, K=8)

    def sims(a, c, wF):
        sa = A_(aA[a], aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb = M_(aB[a], aB[c]) if aB.get(a) and aB.get(c) else None
        return dict(A=sa, B=sb, C=M_(aC[a], aC[c]), D=D_(aC[a], aC[c]),
                    E=E_(aC[a], aC[c]), F=float((wF * cosp(aC[a][0], aC[c][0])).sum()))
    return aC, aG, info, T, ev, cohortF, sims


def _candidates(a, b, info, T, cohortF, sims):
    """The MAX_CAND candidate set the OWNER saw (identical ranking to score_labels/build_label_tool)."""
    sf = info[b]["f0"]
    dist = [t for t in T if t not in (a, b) and info[t]["f0"] <= sf <= info[t]["f1"]]
    co = [b] + dist; wF = cohortF(a, co)
    scored = [(d, max([v for v in sims(a, d, wF).values() if v is not None] + [0])) for d in dist]
    scored.sort(key=lambda x: -x[1])
    return [b] + [d for d, _ in scored[:MAX_CAND - 1]], wF


def main():
    aC, aG, info, T, ev, cohortF, sims = _build()
    pos, neg = [], []   # true-match swin6 vis-weighted cosines / NONE-case top swin6 cosines
    n_real = n_none = n_bad = n_missing = n_noscore = 0
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None:
            continue
        if ch == "BAD":
            n_bad += 1; continue
        cand, wF = _candidates(a, b, info, T, cohortF, sims)
        if ch == "NONE":
            n_none += 1
            e = [x for x in (_gM(aG, a, c) for c in cand) if _ok(x)]
            if e: neg.append(max(e))    # strongest false alarm among shown candidates (NaN-safe)
            continue
        ch = int(ch); n_real += 1
        if ch not in cand:
            n_missing += 1              # owner pick not among shown candidates (parity w/ score_labels)
            continue
        s = _gM(aG, a, ch)              # swin6 vis-weighted cosine of the CORRECT pair
        if _ok(s): pos.append(s)
        else: n_noscore += 1           # true pair had no jointly-visible parts (masked metric -> NaN)

    pos = np.array(pos); neg = np.array(neg)
    # --- ROC sweep over midpoint thresholds ---
    cuts = np.unique(np.concatenate([pos, neg]))
    cuts = np.concatenate([[cuts[0] - 1e-6], (cuts[:-1] + cuts[1:]) / 2, [cuts[-1] + 1e-6]])
    P, N = len(pos), len(neg)
    rows = []
    for thr in cuts:
        tp = int((pos >= thr).sum()); fn = P - tp
        fp = int((neg >= thr).sum()); tn = N - fp
        tpr = tp / P; fpr = fp / N
        youden = tpr - fpr
        acc = (tp + tn) / (P + N)
        rows.append((thr, tpr, fpr, youden, acc, tp, fn, fp, tn))
    # AUC (trapezoid over ROC, fpr ascending)
    order = np.argsort([r[2] for r in rows])
    fprs = np.array([rows[i][2] for i in order]); tprs = np.array([rows[i][1] for i in order])
    auc = float(np.sum((fprs[1:] - fprs[:-1]) * (tprs[1:] + tprs[:-1]) / 2.0))  # trapezoid AUC

    thr_youden = max(rows, key=lambda r: (r[3], r[0]))   # max J, tie-break to higher (stricter) floor
    thr_acc    = max(rows, key=lambda r: (r[4], r[0]))   # max accuracy, tie-break to higher floor

    def show(tag, r):
        thr, tpr, fpr, y, acc, tp, fn, fp, tn = r
        print(f"  {tag:12s} floor={thr:.4f}  TPR={tpr:.3f}({tp}/{P})  FPR={fpr:.3f}({fp}/{N})  "
              f"J={y:.3f}  acc={acc:.3f}  [TP{tp} FN{fn} FP{fp} TN{tn}]")

    print("=" * 78)
    print("swin6 VIS-WEIGHTED COSINE FLOOR DERIVATION (owner_labels.json, clip=%s, arm=%s)" % (CLIP, SWIN_ARM))
    print("metric = masked_mean_cosine (production consumer); leakage-clean (test1 <- from_test2)")
    print("=" * 78)
    print(f"events: real-match(pos)={n_real}  NONE(neg)={n_none}  BAD(excl)={n_bad}  "
          f"owner-pick-not-shown(excl)={n_missing}  true-pair-unscored(masked-NaN)={n_noscore}")
    print(f"positives used={P}  negatives used={N}")
    print(f"POS true-match cosine : min={pos.min():.4f} p10={np.percentile(pos,10):.4f} "
          f"med={np.median(pos):.4f} mean={pos.mean():.4f} max={pos.max():.4f}")
    print(f"NEG NONE-top cosine   : min={neg.min():.4f} med={np.median(neg):.4f} "
          f"mean={neg.mean():.4f} p90={np.percentile(neg,90):.4f} max={neg.max():.4f}")
    print(f"ROC-AUC (pos vs neg)  : {auc:.4f}")
    print("-" * 78)
    show("YOUDEN-J", thr_youden)
    show("ACCURACY-MAX", thr_acc)
    print("=" * 78)
    # SELECTION: Youden-J. Rationale printed for the record.
    sel = thr_youden
    print("SELECTED: YOUDEN-J floor = %.4f" % sel[0])
    print("Rationale: Youden-J maximizes (TPR-FPR) => the single threshold that best SEPARATES true-match")
    print("from NONE-case appearance, independent of the (arbitrary, harness-specific) pos/neg class prior")
    print("that accuracy-max would bake in. On this data the two agree closely; Youden is the principled")
    print("pick and, with the higher-floor tie-break, errs toward rejecting false stitches (ID-switch is")
    print("costlier than fragmentation, which motion can still bridge).")
    print("\nCONFIG: REID_APP_SIM_FLOOR = %.4f" % sel[0])
    return sel[0]


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""
Session-29 Part C — swin6 (#8) ship-gate eval on OWNER labels.

CLIP=test1, embedded by the from_test2 model (train_test2_eval_test1) => leakage-clean:
the scored model never trained on test1. Owner labels exist ONLY for test1, so this is the
single scorable cross-split direction; the symmetric test2_armG_swin6_from_test1 parquet has
no owner labels to score against.

Reproduces build_label_tool/score_labels event + candidate construction EXACTLY (so event
indices align with owner_labels.json and the candidate sets are the ones the owner saw), then
adds the swin arm scored with arm-E's metric:
  * C.1 ship gate: swin arm-E VIS-FREE candidate-ID accuracy (gate >92%) + ROC-AUC (gate >0.937).
  * C.2 vis-head A/B: swin VIS-FREE (E_) vs VIS-WEIGHTED (M_) on THIS model (do not inherit occ-duke).
Baseline: occduke8 arm-E (should reproduce 67/73=92%) as a harness sanity check + head-to-head.

Run: ./.venv/Scripts/python.exe scripts/probe_bpbreid/session29_C_shipgate_swin6.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import (  # shared harness constants + metrics
    aS, aP, load, A_, M_, D_, E_, cosp, BASE, CLIP, MAX_GAP, MAX_DIST, MAX_CAND,
)

SWIN_ARM = "armG_swin6_from_test2"      # test1 clip <- from_test2 checkpoint (cross-split-clean)
LABELS = json.load(open(BASE / "visual_inspect/owner_labels.json"))


def build():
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
        aG[t] = aP(np.array(EG), np.array(VG)) if EG else None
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
        K = len(aC[a][0]); return w / s if s > 1e-9 else np.ones(K) / K

    def sims(a, c, wF):
        sa = A_(aA[a], aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb = M_(aB[a], aB[c]) if aB.get(a) and aB.get(c) else None
        return dict(A=sa, B=sb, C=M_(aC[a], aC[c]), D=D_(aC[a], aC[c]),
                    E=E_(aC[a], aC[c]), F=float((wF * cosp(aC[a][0], aC[c][0])).sum()))
    return aC, aG, info, T, ev, cohortF, sims


def candidates(a, b, info, T, cohortF, sims):
    sf = info[b]["f0"]
    dist = [t for t in T if t not in (a, b) and info[t]["f0"] <= sf <= info[t]["f1"]]
    co = [b] + dist; wF = cohortF(a, co)
    scored = [(d, max([v for v in sims(a, d, wF).values() if v is not None] + [0])) for d in dist]
    scored.sort(key=lambda x: -x[1])
    return [b] + [d for d, _ in scored[:MAX_CAND - 1]], wF


def gE(aG, a, c):  # swin arm-E vis-FREE (equal-weight mean cosine)
    return E_(aG[a], aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None


def gM(aG, a, c):  # swin vis-WEIGHTED (visibility-masked mean cosine)
    return M_(aG[a], aG[c]) if aG.get(a) is not None and aG.get(c) is not None else None


def auc_pos_neg(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    cuts = np.unique(np.concatenate([pos, neg]))
    cuts = np.concatenate([[cuts[0] - 1e-6], (cuts[:-1] + cuts[1:]) / 2, [cuts[-1] + 1e-6]])
    P, N = len(pos), len(neg)
    fprs, tprs = [], []
    for thr in cuts:
        tpr = (pos >= thr).sum() / P; fpr = (neg >= thr).sum() / N
        tprs.append(tpr); fprs.append(fpr)
    order = np.argsort(fprs); fprs = np.array(fprs)[order]; tprs = np.array(tprs)[order]
    auc = float(np.sum((fprs[1:] - fprs[:-1]) * (tprs[1:] + tprs[:-1]) / 2.0))
    return auc, P, N, pos, neg


def _ok(v):  # a usable similarity: not None and not NaN
    return v is not None and not (isinstance(v, float) and np.isnan(v))


def score_arm(name, simfn, aG, info, T, ev, cohortF, sims):
    """Accuracy on REAL events + AUC (pos=correct pair sim, neg=NONE top sim). simfn(aG,a,c)->float|None."""
    tot = cor = 0
    pos, neg = [], []
    n_real = n_none = n_missing = n_noscore = 0
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None or ch == "BAD":
            continue
        cand, _ = candidates(a, b, info, T, cohortF, sims)
        if ch == "NONE":
            n_none += 1
            e = [simfn(aG, a, c) for c in cand]; e = [x for x in e if _ok(x)]
            if e: neg.append(max(e))
            continue
        ch = int(ch); n_real += 1
        if ch not in cand:
            n_missing += 1; continue
        vals = [(c, simfn(aG, a, c)) for c in cand]; vals = [(c, v) for c, v in vals if _ok(v)]
        if not vals:
            n_noscore += 1; continue
        top = max(vals, key=lambda x: x[1])[0]
        tot += 1; cor += int(top == ch)
        s = simfn(aG, a, ch)
        if s is not None: pos.append(s)
    auc, P, N, pos, neg = auc_pos_neg(pos, neg)
    print(f"\n[{name}]")
    print(f"  accuracy (top cand == owner pick): {cor}/{tot}  ({100*cor/max(1,tot):.1f}%)"
          f"   [real={n_real} none={n_none} pick-not-shown={n_missing} noscore={n_noscore}]")
    print(f"  ROC-AUC (pos vs NONE-top): {auc:.4f}   pos n={P} neg n={N}")
    if P and N:
        print(f"    POS true-match cos: min={pos.min():.3f} med={np.median(pos):.3f} mean={pos.mean():.3f} max={pos.max():.3f}")
        print(f"    NEG NONE-top   cos: min={neg.min():.3f} med={np.median(neg):.3f} mean={neg.mean():.3f} max={neg.max():.3f}")
    return cor, tot, auc


def c3_copresent(aC, aG, info, T, ev, cohortF, sims):
    """C.3 — co-present readout: on the co-present TRUE pairs, can THIS model separate the true
    match from the co-present look-alike distractors, and does it recover the occ-duke HARM?"""
    print("\n" + "=" * 80)
    print("C.3 — CO-PRESENT READOUT (the A/B/C condition)")
    print("=" * 80)
    occE = lambda a, c: E_(aC[a], aC[c])                       # interim occ-duke arm-E (vis-free)
    rows = []
    pos_vf, neg_vf, pos_vw, neg_vw = [], [], [], []
    n_cop = 0; occ_harm = 0; swin_vf_fix = 0; swin_vw_fix = 0
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None or ch in ("BAD", "NONE"): continue
        ch = int(ch)
        cand, _ = candidates(a, b, info, T, cohortF, sims)
        if ch not in cand: continue
        gap_true = info[ch]["f0"] - info[a]["f1"]              # <0 => predecessor & true match overlap
        if gap_true > 0: continue                              # sequential, not co-present
        n_cop += 1
        # co-present distractors: other candidates that also temporally overlap the predecessor
        distr = [c for c in cand if c != ch and (info[c]["f0"] - info[a]["f1"]) <= 0]
        # per-metric top-candidate correctness within the full candidate set
        def top_ok(fn):
            vals = [(c, fn(a, c)) for c in cand]; vals = [(c, v) for c, v in vals if _ok(v)]
            return bool(vals) and max(vals, key=lambda x: x[1])[0] == ch
        occ_ok = top_ok(occE)
        vf_ok  = top_ok(lambda a, c: gE(aG, a, c))
        vw_ok  = top_ok(lambda a, c: gM(aG, a, c))
        if not occ_ok:
            occ_harm += 1
            if vf_ok: swin_vf_fix += 1
            if vw_ok: swin_vw_fix += 1
        # separation samples (true vs co-present distractors), swin vis-free + vis-weighted
        tvf, tvw = gE(aG, a, ch), gM(aG, a, ch)
        if _ok(tvf): pos_vf.append(tvf)
        if _ok(tvw): pos_vw.append(tvw)
        for c in distr:
            if _ok(gE(aG, a, c)): neg_vf.append(gE(aG, a, c))
            if _ok(gM(aG, a, c)): neg_vw.append(gM(aG, a, c))
        rows.append((ei, gap_true, len(distr), occ_ok, vf_ok, vw_ok))
    print(f"co-present TRUE pairs: {n_cop}   (occ-duke arm-E HARM among them: {occ_harm})")
    print(f"HARM recovery by swin6:  vis-free fixes {swin_vf_fix}/{occ_harm}   vis-weighted fixes {swin_vw_fix}/{occ_harm}")
    for tag, pos, neg in [("swin vis-free", pos_vf, neg_vf), ("swin vis-weighted", pos_vw, neg_vw)]:
        if pos and neg:
            auc, P, N, pos, neg = auc_pos_neg(pos, neg)
            print(f"  [{tag}] co-present separation AUC (true vs co-present distractors) = {auc:.4f}"
                  f"   true(med={np.median(pos):.3f}) vs distractor(med={np.median(neg):.3f})  [P={P} N={N}]")
    print("  per-HARM detail (ei, gap, #distractors, occ_ok, swin_vf_ok, swin_vw_ok):")
    for r in rows:
        if not r[3]:
            print(f"    ei={r[0]:3d} gap={r[1]:5d} distr={r[2]} occ={r[3]} vf={r[4]} vw={r[5]}")


def main():
    aC, aG, info, T, ev, cohortF, sims = build()
    n_have_g = sum(1 for t in T if aG.get(t) is not None)
    print("=" * 80)
    print(f"PART C — swin6 ship-gate  (CLIP={CLIP}, arm={SWIN_ARM}, leakage-clean)")
    print(f"tracks={len(T)}  with-swin-embed={n_have_g}  events={len(ev)}  owner-labels={len(LABELS)}")
    print("GATES: candidate-ID accuracy > 92%  AND  ROC-AUC > 0.937  (must BEAT interim arm-E, not tie)")
    print("=" * 80)

    # baseline sanity: occduke8 arm-E (should reproduce 67/73=92%)
    score_arm("BASELINE occduke8 arm-E (vis-free)", lambda _a, a, c: E_(aC[a], aC[c]), aG, info, T, ev, cohortF, sims)

    # C.1 ship gate: swin arm-E VIS-FREE
    c1_cor, c1_tot, c1_auc = score_arm("C.1 swin6 arm-E VIS-FREE (ship gate)", gE, aG, info, T, ev, cohortF, sims)
    # C.2 vis-head A/B: swin VIS-WEIGHTED
    c2_cor, c2_tot, c2_auc = score_arm("C.2 swin6 VIS-WEIGHTED (vis-head A/B)", gM, aG, info, T, ev, cohortF, sims)

    print("\n" + "=" * 80)
    acc = 100 * c1_cor / max(1, c1_tot)
    print(f"SHIP-GATE VERDICT (swin6 vis-free):  accuracy {acc:.1f}% ({'PASS >92' if acc > 92 else 'FAIL <=92'})"
          f"   AUC {c1_auc:.4f} ({'PASS >0.937' if c1_auc > 0.937 else 'FAIL <=0.937'})")
    va = 100 * c2_cor / max(1, c2_tot)
    print(f"VIS-HEAD A/B (this model):  vis-free {acc:.1f}%/AUC {c1_auc:.4f}  vs  vis-weighted {va:.1f}%/AUC {c2_auc:.4f}"
          f"   -> {'VIS-FREE wins' if (acc,c1_auc)>=(va,c2_auc) else 'VIS-WEIGHTED wins'}")
    print("=" * 80)

    c3_copresent(aC, aG, info, T, ev, cohortF, sims)


if __name__ == "__main__":
    main()

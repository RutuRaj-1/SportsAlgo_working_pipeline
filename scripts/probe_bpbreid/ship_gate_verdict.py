#!/usr/bin/env python
"""
Ship-gate verdict scorer (measurement-only) — implements the RE-BASED ship gate.

Criterion source of truth:
  docs/data/changes/2026-07-10_session29_SPEC_shipgate_rebase.md  (P0, session 29)
  docs/data/changes/2026-07-10_session29_shipgate_rebase.md       (the study this scorer backs)

A candidate appearance checkpoint SHIPS (is ELIGIBLE for production flip-ON, still subject to the
separate LG1 license gate + owner sign-off) iff ALL THREE hold, each COMPUTED from owner_labels.json
on the leakage-clean direction (test1 <- from_test2) using the WIRED metric (masked_mean_cosine,
swin6 vis-weighted) so the gate lives in the SAME event space the Stage-6 consumer scores in:

  G-A  derive_app_floor ROC-AUC  >= 0.95   (primary: absolute stranger-rejection floor)
  G-B  score_labels candidate-ID >= 90%    (FLOOR, not a beat-target)
  G-C  co-present separation AUC >= 0.97 AND no HARM-recovery regression   (trend / ratchet)

This scorer WRAPS the three reads that the session-29 Part C harness already produces; it invents no
new derivation and touches no pipeline code. Default-OFF / measurement-only.

Run: ./.venv/Scripts/python.exe scripts/probe_bpbreid/ship_gate_verdict.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import E_  # occ-duke arm-E native (vis-free) metric
from scripts.probe_bpbreid.session29_C_shipgate_swin6 import (  # reproduces Part C exactly
    build, candidates, score_arm, gE, gM, auc_pos_neg, _ok, LABELS, CLIP, SWIN_ARM,
)

# ---------------------------------------------------------------------------
# NAMED THRESHOLDS — the re-based ship gate. DO NOT drift these silently.
# Rationale + provenance: SPEC 2026-07-10_session29_SPEC_shipgate_rebase.md §1 (G-A/G-B/G-C).
#   G-A 0.95:  ABOVE occ-duke 0.937 (demand real improvement over the non-shippable interim),
#              AT-OR-BELOW swin6 0.9645 (the accepted model passes). "beat the interim's
#              stranger-rejection, measurably" — not a magic number.        [SPEC §1 G-A / SR-NUM]
#   G-B 0.90:  a 2-pt band below the ~92% cluster; absorbs n=72-73 harness noise WITHOUT letting the
#              retired ">92% beat arm-E" bar back in. Accuracy must not REGRESS; it is a floor, not
#              the axis the retrain is bought for.                          [SPEC §1 G-B / CORRECTION]
#   G-C 0.97:  hold aggregate co-present separation while not regressing HARM recovery; any future
#              iteration that recovers >=2 occ-duke HARM ratchets the bar up. [SPEC §1 G-C / SR-NUM]
# ---------------------------------------------------------------------------
G_A_AUC_FLOOR = 0.95          # SPEC §1 G-A
G_B_ACC_FLOOR = 0.90          # SPEC §1 G-B
G_C_COPRESENT_AUC_FLOOR = 0.97  # SPEC §1 G-C


def copresent_readout(simfn, occ_metric, aG, aC, info, T, ev, cohortF, sims):
    """G-C reads: aggregate co-present separation AUC under `simfn`, and HARM recovery vs the interim
    `occ_metric`. Mirrors session29_C_shipgate_swin6.c3_copresent's core (co-present = true match
    temporally overlaps the predecessor: gap_true <= 0), returning the numbers the gate consumes."""
    pos, neg = [], []
    occ_harm = harm_recovered = n_cop = 0
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None or ch in ("BAD", "NONE"):
            continue
        ch = int(ch)
        cand, _ = candidates(a, b, info, T, cohortF, sims)
        if ch not in cand:
            continue
        if info[ch]["f0"] - info[a]["f1"] > 0:  # sequential, not co-present
            continue
        n_cop += 1
        distr = [c for c in cand if c != ch and (info[c]["f0"] - info[a]["f1"]) <= 0]

        def top_ok(fn):
            vals = [(c, fn(a, c)) for c in cand]
            vals = [(c, v) for c, v in vals if _ok(v)]
            return bool(vals) and max(vals, key=lambda x: x[1])[0] == ch

        occ_ok = top_ok(lambda a, c: occ_metric(aC[a], aC[c]))
        cand_ok = top_ok(lambda a, c: simfn(aG, a, c))
        if not occ_ok:
            occ_harm += 1
            if cand_ok:
                harm_recovered += 1
        tv = simfn(aG, a, ch)
        if _ok(tv):
            pos.append(tv)
        for c in distr:
            v = simfn(aG, a, c)
            if _ok(v):
                neg.append(v)
    auc = auc_pos_neg(pos, neg)[0] if (pos and neg) else float("nan")
    return dict(auc=auc, occ_harm=occ_harm, harm_recovered=harm_recovered, n_cop=n_cop)


def verdict(name, acc, auc, cop, interim_harm_recovered):
    """Apply G-A AND G-B AND G-C. Returns (overall_pass, lines)."""
    ga = auc >= G_A_AUC_FLOOR
    gb = acc >= G_B_ACC_FLOOR
    # G-C: strictly MORE HARM recovery than the interim, OR hold aggregate AUC >= floor with no
    # HARM-recovery regression (SPEC §1 G-C). swin6 satisfies the second branch (0.99 >= 0.97).
    gc_ratchet = cop["harm_recovered"] > interim_harm_recovered
    gc_hold = (cop["auc"] >= G_C_COPRESENT_AUC_FLOOR) and (cop["harm_recovered"] >= interim_harm_recovered)
    gc = gc_ratchet or gc_hold
    lines = [
        f"  G-A  stranger-rejection ROC-AUC : {auc:.4f}  (>= {G_A_AUC_FLOOR})  -> {'PASS' if ga else 'FAIL'}",
        f"  G-B  candidate-ID accuracy      : {100*acc:.1f}% (>= {100*G_B_ACC_FLOOR:.0f}%) -> {'PASS' if gb else 'FAIL'}",
        f"  G-C  co-present separation AUC  : {cop['auc']:.4f}  (>= {G_C_COPRESENT_AUC_FLOOR}, no HARM regression)"
        f"   HARM recovered {cop['harm_recovered']}/{cop['occ_harm']} vs interim {interim_harm_recovered}  -> {'PASS' if gc else 'FAIL'}",
    ]
    overall = ga and gb and gc
    lines.append(f"  => {name}: {'SHIPS-ELIGIBLE' if overall else 'NOT ship-eligible'}"
                 f"  (G-A {'P' if ga else 'F'} AND G-B {'P' if gb else 'F'} AND G-C {'P' if gc else 'F'})")
    return overall, lines


def main():
    aC, aG, info, T, ev, cohortF, sims = build()
    print("=" * 84)
    print(f"SHIP-GATE VERDICT (re-based)  CLIP={CLIP}  arm={SWIN_ARM}  leakage-clean")
    print(f"thresholds: G-A AUC>={G_A_AUC_FLOOR}  G-B acc>={100*G_B_ACC_FLOOR:.0f}%  "
          f"G-C copresent-AUC>={G_C_COPRESENT_AUC_FLOOR} (or HARM ratchet)")
    print("spec: docs/data/changes/2026-07-10_session29_SPEC_shipgate_rebase.md")
    print("=" * 84)

    # ---- candidate #8 = swin6 (in-domain, vis-weighted masked_mean_cosine = the WIRED metric) ----
    cor, tot, auc = score_arm("swin6 (#8) — WIRED vis-weighted", gM, aG, info, T, ev, cohortF, sims)
    swin_cop = copresent_readout(gM, E_, aG, aC, info, T, ev, cohortF, sims)
    # interim (occ-duke arm-E) recovers 0 of its own HARM by definition (it IS the reference).
    swin_pass, swin_lines = verdict("swin6 (#8)", cor / max(1, tot), auc, swin_cop, interim_harm_recovered=0)

    # ---- reference = interim occ-duke arm-E (vis-free E_), scored the same way ----
    #   arm-E is CC-BY-NC-SA (LG1) and non-shippable; here purely to show the gate correctly REJECTS
    #   it on the merits (G-A), independent of the license.
    occ_simfn = lambda aG_, a, c: E_(aC[a], aC[c])
    ocor, otot, oauc = score_arm("occ-duke arm-E (interim, non-shippable) — vis-free", occ_simfn,
                                 aG, info, T, ev, cohortF, sims)
    occ_cop = copresent_readout(occ_simfn, E_, aG, aC, info, T, ev, cohortF, sims)
    occ_pass, occ_lines = verdict("occ-duke arm-E", ocor / max(1, otot), oauc, occ_cop, interim_harm_recovered=0)

    print("\n" + "=" * 84)
    print("VERDICT")
    print("=" * 84)
    print("[swin6 (#8)]")
    print("\n".join(swin_lines))
    print("\n[occ-duke arm-E (interim / non-shippable)]")
    print("\n".join(occ_lines))
    print("=" * 84)
    print(f"EXPECTED (SPEC §4 acceptance): swin6 -> SHIPS-ELIGIBLE ; occ-duke arm-E -> NOT ship-eligible (G-A fail)")


if __name__ == "__main__":
    main()

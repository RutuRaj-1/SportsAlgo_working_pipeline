#!/usr/bin/env python
"""Change-2 step 1 sweep + byte-identity proof for session-30 Change 1 (right-moment over-sampling).

GPU-FREE proxy (reuses g2_score_sampled): select the sampled K (frame,det) from the EXISTING full-2b
swin6 parquet and score with the score_labels harness — no re-embedding, no pod. Sweeps
OVERSAMPLE in {1,2,3} x K in {8,10,12}, decoding+gating the UNION of candidate crops ONCE (the gate is
track-independent, so one cache serves every combo).

Also proves byte-identity: for each K, the new right-moment path at OVERSAMPLE=1.0 selects the IDENTICAL
(frame,det) key set as the pre-change path (build_track_candidate_positions(k) + select_sampled).

Run:  .venv/Scripts/python.exe scripts/probe_bpbreid/g2_oversample_sweep.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import load, BASE, CLIP  # noqa: E402
from scripts.probe_bpbreid.g2_score_sampled import (  # noqa: E402
    SWIN_ARM, gate_cache_for, candidates_for, sampled_keys, score_events)
from src.exp_det_track.stage_5b_embed import (  # noqa: E402
    build_track_candidate_positions, select_sampled, select_right_moment)

KS = [8, 10, 12]
OVERSAMPLES = [1.0, 2.0, 3.0]


def old_sampled_keys(orig, rG_keys, k, gate_on, cache):
    """Pre-change selection reconstructed on the shared cache: sample K, gate, select_sampled (drop
    flagged / least-bad fallback). Used only to prove the OVERSAMPLE=1.0 path is byte-identical."""
    cand = build_track_candidate_positions(orig, valid_keys=rG_keys, k=k)
    out = {}
    for tid, cs in cand.items():
        gated = [{"frame_id": f, "det_idx": d, **cache[(f, d)]} for _p, f, d in cs if (f, d) in cache]
        out[tid] = {(c["frame_id"], c["det_idx"]) for c in select_sampled(gated, gate_on)}
    return out


def main():
    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    rA, rB, rC = load("armA_prtreid"), load("armB_duke5"), load("armC_occduke8")
    rG = load(SWIN_ARM)
    rG_keys = set(rG.keys())

    # --- one decode: gate the union of candidate crops across every combo (+ the K-only old path) ---
    need = set()
    for k in KS:
        for os_ in OVERSAMPLES:
            for _p, f, d in (c for cs in candidates_for(orig, rG_keys, k, os_).values() for c in cs):
                need.add((f, d))
        for _p, f, d in (c for cs in build_track_candidate_positions(orig, rG_keys, k).values() for c in cs):
            need.add((f, d))
    print(f"[sweep] gating {len(need)} unique candidate crops once (union across all combos)...")
    cache = gate_cache_for(need)
    print(f"[sweep] cache built: {len(cache)} valid-crop gate results.\n")

    # --- byte-identity proof: OVERSAMPLE=1.0 == pre-change select_sampled path, per K, gate on & off ---
    print("=" * 78)
    print("BYTE-IDENTITY PROOF  (new right-moment @ OVERSAMPLE=1.0  ==  pre-change select_sampled)")
    print("=" * 78)
    all_identical = True
    for gate_on in (True, False):
        for k in KS:
            old = old_sampled_keys(orig, rG_keys, k, gate_on, cache)
            new = sampled_keys(orig, rG_keys, k, gate_on, oversample=1.0, cache=cache)
            tids = set(old) | set(new)
            mism = sum(1 for t in tids if old.get(t, set()) != new.get(t, set()))
            n_keys = sum(len(v) for v in new.values())
            flag = "IDENTICAL" if mism == 0 else f"*** {mism} TRACK(S) DIFFER ***"
            all_identical &= (mism == 0)
            print(f"  gate={'ON ' if gate_on else 'OFF'}  K={k:2d}: {len(tids)} tracks, {n_keys} keys -> {flag}")
    print(f"\n  => {'ALL byte-identical' if all_identical else 'MISMATCH DETECTED'} "
          f"(OVERSAMPLE=1.0 reproduces the pre-change sampled selection exactly)\n")

    # --- sweep: OVERSAMPLE x K, gate ON (production intent) ---
    print("=" * 78)
    print("OVERSAMPLE x K SWEEP  (crop_gate=ON; Gs = sampled swin6 policy, Gf = full swin6 = 66/72=91.7%)")
    print("=" * 78)
    print(f"{'OS':>4} {'K':>3} | {'Gs':>10} {'Gf':>7} {'d(Gs-Gf)':>9} | {'samp_crops':>10} "
          f"{'mean/trk':>8} {'fwd_x':>6}  floor")
    print("-" * 78)
    rows = []
    for k in KS:
        for os_ in OVERSAMPLES:
            SK = sampled_keys(orig, rG_keys, k, True, oversample=os_, cache=cache)
            R = score_events(orig, rA, rB, rC, rG, SK)
            cor, tot = R["cor"], R["tot"]
            gs = 100 * cor["Gs"] / max(1, tot["Gs"]); gf = 100 * cor["Gf"] / max(1, tot["Gf"])
            mean_trk = R["n_samp_crops"] / max(1, R["n_tracks_samp"])
            fwd_x = R["n_full_crops"] / max(1, R["n_samp_crops"])
            floor = os_ > 1.0   # oversample+topup fills to K on every track that has >=K candidates
            rows.append(dict(os=os_, k=k, gs=gs, gf=gf, cor=cor["Gs"], tot=tot["Gs"],
                             crops=R["n_samp_crops"], mean=mean_trk, fwd=fwd_x, floor=floor))
            print(f"{os_:>4.1f} {k:>3} | {cor['Gs']:>2}/{tot['Gs']:<2} {gs:>4.1f}% {gf:>6.1f}% "
                  f"{gs-gf:>+8.1f}p | {R['n_samp_crops']:>10} {mean_trk:>8.2f} {fwd_x:>5.1f}x  "
                  f"{'yes' if floor else 'no'}")
    print("-" * 78)
    # NOTE effective volume is bounded by track length (short tracks can't reach K), so mean/track < K is
    # expected; the X3 floor is a PER-TRACK property (>=K kept whenever >=K candidates exist), which the
    # topup enforces only for OVERSAMPLE>1. Baseline = current production default (OS=1.0, K=10).
    base = next(r for r in rows if r["os"] == 1.0 and r["k"] == 10)
    print(f"CURRENT DEFAULT (OS=1.0, K=10): Gs={base['cor']}/{base['tot']} ({base['gs']:.1f}%)  "
          f"[does NOT enforce the per-track K floor]")
    floored = [r for r in rows if r["floor"]]
    best = max(floored, key=lambda r: (r["gs"], -r["crops"]))
    print(f"BEST floor-enforcing (max Gs, then fewest crops): OS={best['os']} K={best['k']}  "
          f"Gs={best['cor']}/{best['tot']} ({best['gs']:.1f}%)  crops={best['crops']}  {best['fwd']:.1f}x fewer  "
          f"| vs current default {base['gs']:.1f}% -> {best['gs']-base['gs']:+.1f}pt")
    print("Caveat: 1 owner event = 1.39%; deltas here span 0-4 events (n=72), near label granularity.")


if __name__ == "__main__":
    main()

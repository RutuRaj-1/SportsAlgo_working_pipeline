#!/usr/bin/env python
"""G2 (R4) acceptance — score the Stage-5b SAMPLED swin6 aggregate vs full-2b on owner labels.

Replicates scripts/probe_bpbreid/score_labels.py EXACTLY (same events, same A-F candidate ranking, same
wired masked_mean_cosine metric), but builds arm G's per-track aggregate two ways:
  Gf = FULL  swin6 aggregate over ALL of a track's embed-valid crops  (== score_labels arm G; sanity)
  Gs = SAMPLED swin6 aggregate over only the K quality-gated crops the Stage-5b producer would embed.

Why this is a faithful, GPU-free proxy for the producer: Stage 5b crops the RAW (frame_id, det_idx) NMS
box and embeds it with swin6 — byte-identical to what full-2b already did for that crop. So a sampled
crop's embedding == the full-2b crop's embedding; we pull it from the existing full-2b swin6 parquet and
never touch a GPU. The ONLY thing measured here is the SAMPLING POLICY's effect on the ship-gate score.

The producer samples per merged (Stage-5) tracklet; this acceptance samples per Stage-9 track — the same
grouping score_labels aggregates over — so Gf==score_labels-G exactly and Gs isolates the sampling delta.

Acceptance (master-plan §3, CORRECTED per dispatch): Gs within 2 points of the full-2b swin6 number
(Gf ~= 66/72 = 91.7%), NOT occ-duke's 92%. Gate: this run is valid only now that swin6 is the WIRED
backend with its derived floor (session-29 wiring) — that gate is satisfied.

Run:  .venv/Scripts/python.exe scripts/probe_bpbreid/g2_score_sampled.py [--k 10] [--no-gate]
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd, cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.probe_bpbreid.build_label_tool import (  # noqa: E402 — reuse the EXACT harness pieces
    aS, aP, load, A_, M_, D_, E_, cosp, BASE, CLIP, MAX_GAP, MAX_DIST, MAX_CAND)
from src.exp_det_track.postprocess.reid_appearance import masked_mean_cosine  # noqa: E402
from src.exp_det_track.postprocess.crop_gate import crop_gate_measure          # noqa: E402
from src.exp_det_track.stage_5b_embed import (  # noqa: E402
    build_track_candidate_positions, select_right_moment)
from src.config import REID_MIN_BBOX_H  # noqa: E402

SWIN_ARM = "armG_swin6_from_test2"     # test1 clip <- from_test2 (cross-split, leakage-clean)
VIDEO = Path("data/test/test_1.mp4")
NMS   = BASE / f"run_{CLIP}_base/pipeline/stage_2_nms_detections.parquet"
LABELS = json.load(open("data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"))
_ok = lambda v: v is not None and not (isinstance(v, float) and np.isnan(v))


def gate_cache_for(need_keys: set) -> dict:
    """Decode the video ONCE and run crop_gate_measure on every needed (frame_id, det_idx).

    Returns {(frame,det): {"flagged","badness"}}. The gate is track-INDEPENDENT (it only reads the box +
    same-frame boxes), so one cache serves any K / oversample sweep. Keys that fail the below-height / oob
    crop checks get NO entry (exactly as the producer drops them before selection). Shared decode so every
    combo gates identically to stage_5b_embed.run()."""
    nms = pd.read_parquet(NMS)
    if "nms_kept" in nms.columns:
        nms = nms[nms.nms_kept]
    det_box, frame_boxes = {}, {}
    for r in nms.itertuples(index=False):
        b = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        det_box[(int(r.frame_id), int(r.det_idx))] = b
        frame_boxes.setdefault(int(r.frame_id), []).append((int(r.det_idx), b))
    need_by_frame = {}
    for (f, d) in need_keys:
        need_by_frame.setdefault(f, []).append(d)
    cache = {}
    cap = cv2.VideoCapture(str(VIDEO)); fi = -1
    while True:
        okr, fr = cap.read()
        if not okr:
            break
        fi += 1
        if fi not in need_by_frame:
            continue
        fh, fw = fr.shape[:2]; fb = frame_boxes.get(fi, [])
        for d in need_by_frame[fi]:
            x1, y1, x2, y2 = det_box[(fi, d)]
            if (y2 - y1) < REID_MIN_BBOX_H:
                continue
            cx1, cy1, cx2, cy2 = max(0, int(x1)), max(0, int(y1)), min(fw, int(x2)), min(fh, int(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = fr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            g = crop_gate_measure(crop_bgr=crop, self_box=(float(cx1), float(cy1), float(cx2), float(cy2)),
                                  self_det_idx=d, frame_boxes=fb, frame_w=fw, frame_h=fh)
            cache[(fi, d)] = {"flagged": bool(g["flagged"]), "badness": float(g["badness"])}
    cap.release()
    return cache


def candidates_for(orig: pd.DataFrame, rG_keys: set, k: int, oversample: float) -> dict:
    """Per Stage-9 track: the over-sampled M=round(oversample*k) candidate (pos, frame, det) — shared with
    the producer's build_track_candidate_positions."""
    m = int(round(oversample * k))
    return build_track_candidate_positions(orig, valid_keys=rG_keys, k=m)


def sampled_keys(orig: pd.DataFrame, rG_keys: set, k: int, gate_on: bool,
                 oversample: float = 1.0, cache: dict = None):
    """Per Stage-9 track: the set of (frame_id, det_idx) the Stage-5b policy keeps (right-moment select).

    Mirrors stage_5b_embed.run() exactly: over-sample M candidate positions, gate each, then
    select_right_moment (oversample<=1.0 => byte-identical to the old sample-K-then-drop path). Pass a
    prebuilt `cache` (from gate_cache_for) to avoid re-decoding across a sweep."""
    cand = candidates_for(orig, rG_keys, k, oversample)
    if cache is None:
        cache = gate_cache_for({(f, d) for cs in cand.values() for _p, f, d in cs})
    out = {}
    for tid, cs in cand.items():
        gated = [{"frame_id": f, "det_idx": d, **cache[(f, d)]} for _p, f, d in cs if (f, d) in cache]
        out[tid] = {(c["frame_id"], c["det_idx"]) for c in select_right_moment(gated, k, gate_on, oversample)}
    return out


def score_events(orig: pd.DataFrame, rA, rB, rC, rG, SK: dict) -> dict:
    """Replicate score_labels' A-F candidate ranking + per-arm accuracy, with Gf (FULL swin6, sanity) and
    Gs (SAMPLED swin6 = the Stage-5b policy under test). Returns cor/tot per arm + crop/track counts.
    Identical to the original main() body — extracted verbatim so the sweep and the single run agree."""
    aA, aB, aC, aGf, aGs, info = {}, {}, {}, {}, {}, {}
    n_full_crops = n_samp_crops = 0
    n_tracks_samp = 0
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        EA, VA, EB, VB, EC, VC, EGf, VGf, EGs, VGs = [], [], [], [], [], [], [], [], [], []
        sk = SK.get(t, set())
        for r in g.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rA: EA.append(rA[k][0][0]); VA.append(rA[k][1])
            if k in rB: EB.append(rB[k][0]); VB.append(rB[k][1])
            if k in rC: EC.append(rC[k][0]); VC.append(rC[k][1])
            if k in rG:
                EGf.append(rG[k][0]); VGf.append(rG[k][1])          # FULL: every embed-valid crop
                if k in sk:
                    EGs.append(rG[k][0]); VGs.append(rG[k][1])      # SAMPLED: K gated crops only
        if not EC:
            continue
        aA[t] = aS(np.array(EA), np.array(VA)) if EA else None
        aB[t] = aP(np.array(EB), np.array(VB)) if EB else None
        aC[t] = aP(np.array(EC), np.array(VC))
        aGf[t] = aP(np.array(EGf), np.array(VGf)) if EGf else None
        aGs[t] = aP(np.array(EGs), np.array(VGs)) if EGs else None
        n_full_crops += len(EGf); n_samp_crops += len(EGs)
        if EGs:
            n_tracks_samp += 1
        info[t] = dict(f0=int(g.frame_id.iloc[0]), f1=int(g.frame_id.iloc[-1]),
                       b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
                       b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float))
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]); T = list(info)
    ev = [(a, b) for a in T for b in T if a != b and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
          and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST]

    def cohortF(a, co):
        cm = np.stack([cosp(aC[a][0], aC[c][0]) for c in co]); w = cm.std(0); s = w.sum(); K = len(aC[a][0])
        return w / s if s > 1e-9 else np.ones(K) / K

    def sims(a, c, wF):
        sa = A_(aA[a], aA[c]) if aA.get(a) is not None and aA.get(c) is not None else None
        sb = M_(aB[a], aB[c]) if aB.get(a) and aB.get(c) else None
        gf = masked_mean_cosine(aGf[a], aGf[c]) if aGf.get(a) is not None and aGf.get(c) is not None else None
        gs = masked_mean_cosine(aGs[a], aGs[c]) if aGs.get(a) is not None and aGs.get(c) is not None else None
        return dict(A=sa, B=sb, C=M_(aC[a], aC[c]), D=D_(aC[a], aC[c]), E=E_(aC[a], aC[c]),
                    F=float((wF * cosp(aC[a][0], aC[c][0])).sum()),
                    Gf=gf if _ok(gf) else None, Gs=gs if _ok(gs) else None)

    ARMS = ["A", "B", "C", "D", "E", "F", "Gf", "Gs"]
    tot = {a: 0 for a in ARMS}; cor = {a: 0 for a in ARMS}
    n_real = 0
    for ei, (a, b) in enumerate(ev):
        ch = LABELS.get(str(ei))
        if ch is None or ch in ("BAD", "NONE"):
            continue
        n_real += 1; ch = int(ch)
        sf = info[b]["f0"]; dist = [t for t in T if t not in (a, b) and info[t]["f0"] <= sf <= info[t]["f1"]]
        co = [b] + dist; wF = cohortF(a, co)
        # candidate ranking uses arms A-F only (occ-duke-ranked, matching score_labels/the owner tool)
        scored = [(d, max([v for kk, v in sims(a, d, wF).items() if kk not in ("Gf", "Gs") and v is not None] + [0])) for d in dist]
        scored.sort(key=lambda x: -x[1]); cand = [b] + [d for d, _ in scored[:MAX_CAND - 1]]
        if ch not in cand:
            continue
        S = {c: sims(a, c, wF) for c in cand}
        for ar in ARMS:
            vals = [(c, S[c][ar]) for c in cand if S[c][ar] is not None]
            if not vals:
                continue
            top = max(vals, key=lambda x: x[1])[0]; tot[ar] += 1; cor[ar] += (top == ch)
    return dict(ARMS=ARMS, cor=cor, tot=tot, n_real=n_real,
                n_full_crops=n_full_crops, n_samp_crops=n_samp_crops, n_tracks_samp=n_tracks_samp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=10, help="crops sampled per tracklet (Stage-5b REID_SAMPLE_K)")
    ap.add_argument("--oversample", type=float, default=1.0, help="REID_SAMPLE_OVERSAMPLE (M=round(this*K))")
    ap.add_argument("--no-gate", action="store_true", help="disable the crop-quality gate on selection")
    args = ap.parse_args()
    gate_on = not args.no_gate

    s9 = pd.read_parquet(BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet")
    orig = s9[s9.box_source == "original"]
    rA, rB, rC = load("armA_prtreid"), load("armB_duke5"), load("armC_occduke8")
    rG = load(SWIN_ARM)
    SK = sampled_keys(orig, set(rG.keys()), args.k, gate_on, oversample=args.oversample)
    R = score_events(orig, rA, rB, rC, rG, SK)
    ARMS, cor, tot = R["ARMS"], R["cor"], R["tot"]
    n_real, n_full_crops, n_samp_crops = R["n_real"], R["n_full_crops"], R["n_samp_crops"]

    full_valid = int(pd.read_parquet(BASE / f"{CLIP}_{SWIN_ARM}/pipeline/stage_2b_embeddings.parquet").embed_valid.sum())
    gf_pct = 100 * cor["Gf"] / max(1, tot["Gf"]); gs_pct = 100 * cor["Gs"] / max(1, tot["Gs"])
    print(f"\nG2 SAMPLED-EMBEDDING ACCEPTANCE  (K={args.k}, oversample={args.oversample}, crop_gate={'ON' if gate_on else 'OFF'})")
    print(f"owner real-match events scored: {n_real}")
    print("\nper-arm accuracy on owner-verified real-match events (top-scored candidate == owner pick):")
    for ar in ARMS:
        tag = {"Gf": "  <- FULL swin6 (== score_labels arm G, sanity)",
               "Gs": "  <- SAMPLED swin6 (Stage-5b policy)"}.get(ar, "")
        print(f"  {ar:>2}: {cor[ar]}/{tot[ar]}  ({100*cor[ar]/max(1,tot[ar]):.0f}%){tag}")
    print("\nEMBED-COUNT (arm-G aggregate inputs, Stage-9 grouping):")
    print(f"  full-2b swin6 valid crops (whole clip): {full_valid}")
    print(f"  crops aggregated FULL   : {n_full_crops}")
    print(f"  crops aggregated SAMPLED: {n_samp_crops}   -> {n_full_crops/max(1,n_samp_crops):.1f}x fewer model forwards vs full-2b-per-track")
    print(f"  model forwards SAMPLED vs whole-clip full-2b: {n_samp_crops} vs {full_valid}  ({full_valid/max(1,n_samp_crops):.1f}x)")
    print(f"\nACCEPTANCE: sampled Gs={gs_pct:.1f}%  vs full Gf={gf_pct:.1f}%  |  delta={gs_pct-gf_pct:+.1f} pts  "
          f"-> {'PASS' if abs(gs_pct-gf_pct) <= 2.0 else 'FAIL'} (<=2 pts)")


if __name__ == "__main__":
    main()

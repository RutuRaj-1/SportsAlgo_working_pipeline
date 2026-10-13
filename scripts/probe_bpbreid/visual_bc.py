#!/usr/bin/env python
"""
visual_bc.py - viewable B-vs-C panels: SAME crops, each model's per-part embedding
match laid out. THROWAWAY. Run: .venv/Scripts/python.exe scripts/probe_bpbreid/visual_bc.py
Outputs -> data/experiments/run 24-06-2026/probe_bpbreid/visual_proof/bc_detail/
"""
from __future__ import annotations
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

# pure-numpy copies of the probe_lib aggregates (avoid importing torch here)
def cosine_sim(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.dot(a, b) / (na * nb)) if na > 1e-9 and nb > 1e-9 else 0.0

def aggregate_single_vector(emb, vis):
    vw = np.clip(vis.flatten(), 0, 1)
    if vw.sum() < 1e-9:
        vw = np.ones(len(vw))
    agg = np.average(emb, axis=0, weights=vw)
    n = np.linalg.norm(agg)
    return agg / n if n > 1e-9 else agg

def aggregate_parts(emb, vis):
    vis = np.clip(vis, 0, 1)
    K, D = emb.shape[1], emb.shape[2]
    pa = np.zeros((K, D), np.float32)
    for k in range(K):
        w = vis[:, k]
        if w.sum() < 1e-9:
            w = np.ones(len(w))
        ak = np.average(emb[:, k, :], axis=0, weights=w)
        n = np.linalg.norm(ak)
        pa[k] = ak / n if n > 1e-9 else ak
    return pa, vis.mean(axis=0)

_OUT = _REPO / "data" / "experiments" / "run 24-06-2026" / "probe_bpbreid"
_VIS = _OUT / "visual_proof" / "bc_detail"
_VIDEO = _REPO / "data" / "test" / "test_1.mp4"
PARTS_B = ["head", "up-torso", "lo-torso", "legs", "feet"]
PARTS_C = ["head", "L-arm", "R-arm", "torso", "L-leg", "R-leg", "L-feet", "R-feet"]


def load_arm(path):
    df = pd.read_parquet(path)
    df = df[df.embed_valid].copy()
    rec = {}
    for r in df.itertuples(index=False):
        e = np.asarray(r.embedding, np.float32)
        v = np.asarray(r.part_visibility, np.float32)
        K = len(v)
        rec[(int(r.frame_id), int(r.det_idx))] = (e.reshape(K, -1), v)
    return rec


def track_aggs(frame_set, rec):
    out = {}
    for tid, grp in frame_set.groupby("track_id"):
        E, V = [], []
        for r in grp.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rec:
                e, v = rec[k]; E.append(e); V.append(v)
        if E:
            out[int(tid)] = aggregate_parts(np.array(E), np.array(V))
    return out


def per_part(aggs, a, b):
    if a not in aggs or b not in aggs:
        return None
    qa, qv = aggs[a]; ga, gv = aggs[b]
    cos = np.sum(qa * ga, axis=1)               # per-part cosine
    mutual = (qv > 0.5) & (gv > 0.5)
    sim = float(cos[mutual].mean()) if mutual.any() else None
    return cos, mutual, sim


def rep_rows(frame_set):
    """One representative (middle) sampled row per track."""
    reps = {}
    for tid, grp in frame_set.sort_values("frame_id").groupby("track_id"):
        g = grp.reset_index(drop=True)
        reps[int(tid)] = g.iloc[len(g) // 2]
    return reps


def extract_crops(reps, tids_needed):
    need = {int(reps[t].frame_id): [] for t in tids_needed}
    for t in tids_needed:
        r = reps[t]
        need[int(r.frame_id)].append((t, (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))
    crops = {}
    cap = cv2.VideoCapture(str(_VIDEO))
    fidx = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx not in need:
            continue
        fh, fw = fr.shape[:2]
        for t, (x1, y1, x2, y2) in need[fidx]:
            cx1, cy1, cx2, cy2 = max(0, int(x1)), max(0, int(y1)), min(fw, int(x2)), min(fh, int(y2))
            if cx2 > cx1 and cy2 > cy1:
                crops[t] = fr[cy1:cy2, cx1:cx2].copy()
    cap.release()
    return crops


def panel(crop_a, crop_b, ta, tb, title, simA, B_detail, C_detail):
    H = 300
    def fit(c):
        h, w = c.shape[:2]; s = H / h
        return cv2.resize(c, (max(1, int(w * s)), H))
    a, b = fit(crop_a), fit(crop_b)
    gap = np.full((H, 16, 3), 40, np.uint8)
    body = np.hstack([a, gap, b])
    Wt = max(body.shape[1], 720)
    if body.shape[1] < Wt:
        body = np.hstack([body, np.full((H, Wt - body.shape[1], 3), 25, np.uint8)])

    def block(detail, parts, label):
        cos, mutual, sim = detail
        lines = [f"{label}: vis-sim = {sim:.3f}" if sim is not None else f"{label}: no mutual part"]
        for k, p in enumerate(parts):
            tag = "o" if mutual[k] else "x"  # o = both visible (counted), x = down-weighted
            lines.append(f"  [{tag}] {p:<9} cos={cos[k]:+.3f}")
        return lines

    head = [title, f"track {ta}  |  track {tb}    (SAME crops fed to B and C)",
            f"A 1-part global cosine = {simA:.3f}"]
    bl = block(B_detail, PARTS_B, "B 5-part Duke")
    cl = block(C_detail, PARTS_C, "C 8-part Occ-Duke")

    pad = np.full((26 * len(head) + 6, Wt, 3), 18, np.uint8)
    for i, t in enumerate(head):
        cv2.putText(pad, t, (8, 20 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
    nrow = max(len(bl), len(cl))
    foot = np.full((20 * nrow + 10, Wt, 3), 18, np.uint8)
    for i, t in enumerate(bl):
        col = (150, 220, 150)
        cv2.putText(foot, t, (8, 16 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
    for i, t in enumerate(cl):
        col = (150, 190, 240)
        cv2.putText(foot, t, (Wt // 2 + 8, 16 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.46, col, 1, cv2.LINE_AA)
    return np.vstack([pad, body, foot])


def main():
    _VIS.mkdir(parents=True, exist_ok=True)
    frame_set = pd.read_csv(_OUT / "probe_frame_set.csv")
    dup = frame_set.duplicated(["frame_id", "src_det_idx"]).sum()
    print(f"[bc] frame_set rows={len(frame_set)} unique-keys={len(frame_set)-dup} dup_keys={dup}")

    recB = load_arm(_OUT / "embeddings_armB.parquet")
    recC = load_arm(_OUT / "embeddings_armC.parquet")
    aggsB = track_aggs(frame_set, recB)
    aggsC = track_aggs(frame_set, recC)

    # arm A aggregates (1-part) on same frames, for the global cosine line
    embA = pd.read_parquet(_REPO / "data/experiments/run 24-06-2026/stage_2b_embeddings.parquet")
    eL = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.embedding, np.float32)
          for r in embA[embA.embed_valid].itertuples(index=False)}
    vL = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.part_visibility, np.float32)
          for r in embA[embA.embed_valid].itertuples(index=False)}
    aggsA = {}
    for tid, grp in frame_set.groupby("track_id"):
        E, V = [], []
        for r in grp.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in eL:
                E.append(eL[k]); V.append(vL[k])
        if E:
            aggsA[int(tid)] = aggregate_single_vector(np.array(E), np.array(V))

    # pairs = the highlighted neg/pos from index.csv
    idx = pd.read_csv(_OUT / "visual_proof" / "index.csv")
    reps = rep_rows(frame_set)
    need = set()
    for r in idx.itertuples(index=False):
        need.add(int(r.track_a)); need.add(int(r.track_b))
    need = {t for t in need if t in reps}
    crops = extract_crops(reps, need)

    made = 0
    for r in idx.itertuples(index=False):
        ta, tb = int(r.track_a), int(r.track_b)
        if ta not in crops or tb not in crops:
            continue
        dB = per_part(aggsB, ta, tb); dC = per_part(aggsC, ta, tb)
        if dB is None or dC is None:
            continue
        simA = cosine_sim(aggsA[ta], aggsA[tb]) if (ta in aggsA and tb in aggsA) else float("nan")
        kind = "SAME player" if r.same_id else "DIFFERENT players (look-alike)"
        title = f"{r.type.upper()} - {kind}"
        img = panel(crops[ta], crops[tb], ta, tb, title, simA, dB, dC)
        fn = _VIS / f"bc_{r.type}_t{ta}_t{tb}.png"
        cv2.imwrite(str(fn), img)
        made += 1
    print(f"[bc] wrote {made} detail panels -> {_VIS}")


if __name__ == "__main__":
    main()

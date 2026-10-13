#!/usr/bin/env python
"""
red_matrix.py - pairwise A/B/C similarity among the RED-clothed track fragments
(same-kit discrimination test). THROWAWAY. Run after red_test.py.
  .venv/Scripts/python.exe scripts/probe_bpbreid/red_matrix.py
Outputs -> data/experiments/run 24-06-2026/probe_bpbreid/red_test/
  crops/t<id>.png            individual clearest-red crop (zoomable)
  red_contact_big.png        large labelled sheet (3/row) for owner identity labelling
  sim_A.csv sim_B.csv sim_C.csv   16x16 similarity matrices
  heatmap_A/B/C.png          colour grids with track-id headers + values
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
_OUT = _REPO / "data" / "experiments" / "run 24-06-2026" / "probe_bpbreid"
_RED = _OUT / "red_test"
_VIDEO = _REPO / "data" / "test" / "test_1.mp4"


# ---- numpy aggregates (no torch) ----
def agg_single(emb, vis):
    w = np.clip(vis.flatten(), 0, 1)
    if w.sum() < 1e-9:
        w = np.ones(len(w))
    a = np.average(emb, axis=0, weights=w)
    n = np.linalg.norm(a)
    return a / n if n > 1e-9 else a

def agg_parts(emb, vis):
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

def sim_single(a, b):
    return float(np.dot(a, b))  # already unit

def sim_parts(qa, qv, ga, gv):
    cos = np.sum(qa * ga, axis=1)
    m = (qv > 0.5) & (gv > 0.5)
    return float(cos[m].mean()) if m.any() else np.nan


def load_parts(path):
    df = pd.read_parquet(path); df = df[df.embed_valid]
    rec = {}
    for r in df.itertuples(index=False):
        v = np.asarray(r.part_visibility, np.float32)
        e = np.asarray(r.embedding, np.float32).reshape(len(v), -1)
        rec[(int(r.frame_id), int(r.det_idx))] = (e, v)
    return rec


def heatmap(mat, ids, title, path):
    n = len(ids)
    cell, hdr = 46, 52
    W = hdr + n * cell
    Hh = hdr + n * cell + 28
    img = np.full((Hh, W, 3), 30, np.uint8)
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (235, 235, 235), 1, cv2.LINE_AA)
    vmin, vmax = np.nanmin(mat), np.nanmax(mat)
    rng = (vmax - vmin) if vmax > vmin else 1.0
    for j, tid in enumerate(ids):
        cv2.putText(img, str(tid), (hdr + j * cell + 2, hdr - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1, cv2.LINE_AA)
    for i, tid in enumerate(ids):
        y = hdr + i * cell
        cv2.putText(img, str(tid), (4, y + cell // 2 + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 200, 200), 1, cv2.LINE_AA)
        for j in range(n):
            v = mat[i, j]
            x = hdr + j * cell
            if np.isnan(v):
                col = (60, 60, 60)
            else:
                t = (v - vmin) / rng
                cm = cv2.applyColorMap(np.array([[int(t * 255)]], np.uint8), cv2.COLORMAP_JET)[0, 0]
                col = (int(cm[0]), int(cm[1]), int(cm[2]))
            cv2.rectangle(img, (x, y), (x + cell - 1, y + cell - 1), col, -1)
            txt = "-" if np.isnan(v) else f"{v:.2f}"
            tc = (0, 0, 0) if (not np.isnan(v) and t > 0.5) else (240, 240, 240)
            cv2.putText(img, txt, (x + 4, y + cell // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.34, tc, 1, cv2.LINE_AA)
    cv2.putText(img, f"min={vmin:.3f}  max={vmax:.3f}  (diagonal=self=1.0)", (8, Hh - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def main():
    cand = pd.read_csv(_RED / "red_candidates.csv")
    sel = cand[cand.red_frac >= 0.12]
    if len(sel) < 3:
        sel = cand.head(12)
    sel = sel.head(16).sort_values("track_id").reset_index(drop=True)
    ids = [int(t) for t in sel.track_id]
    print("[redM] red tracks:", ids)

    fs = pd.read_csv(_OUT / "probe_frame_set.csv")
    fs = fs[fs.track_id.isin(ids)]

    embA = pd.read_parquet(_REPO / "data/experiments/run 24-06-2026/stage_2b_embeddings.parquet")
    embA = embA[embA.embed_valid]
    eL = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.embedding, np.float32)
          for r in embA.itertuples(index=False)}
    vL = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.part_visibility, np.float32)
          for r in embA.itertuples(index=False)}
    recB = load_parts(_OUT / "embeddings_armB.parquet")
    recC = load_parts(_OUT / "embeddings_armC.parquet")

    aggA, aggB, aggC = {}, {}, {}
    for tid, grp in fs.groupby("track_id"):
        EA, VA, EB, VB, EC, VC = [], [], [], [], [], []
        for r in grp.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in eL: EA.append(eL[k]); VA.append(vL[k])
            if k in recB: EB.append(recB[k][0]); VB.append(recB[k][1])
            if k in recC: EC.append(recC[k][0]); VC.append(recC[k][1])
        if EA: aggA[int(tid)] = agg_single(np.array(EA), np.array(VA))
        if EB: aggB[int(tid)] = agg_parts(np.array(EB), np.array(VB))
        if EC: aggC[int(tid)] = agg_parts(np.array(EC), np.array(VC))

    n = len(ids)
    MA = np.full((n, n), np.nan); MB = MA.copy(); MC = MA.copy()
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if a in aggA and b in aggA: MA[i, j] = sim_single(aggA[a], aggA[b])
            if a in aggB and b in aggB: MB[i, j] = sim_parts(*aggB[a], *aggB[b])
            if a in aggC and b in aggC: MC[i, j] = sim_parts(*aggC[a], *aggC[b])

    for M, name in [(MA, "A"), (MB, "B"), (MC, "C")]:
        pd.DataFrame(M, index=ids, columns=ids).round(4).to_csv(_RED / f"sim_{name}.csv")
    heatmap(MA, ids, "Arm A (1-part global cosine) - RED players", _RED / "heatmap_A.png")
    heatmap(MB, ids, "Arm B (5-part Duke vis-sim) - RED players", _RED / "heatmap_B.png")
    heatmap(MC, ids, "Arm C (8-part Occ-Duke vis-sim) - RED players", _RED / "heatmap_C.png")

    # individual crops + big labelled sheet (re-extract clearest-red frame per track)
    (_RED / "crops").mkdir(exist_ok=True)
    need = {}
    for r in sel.itertuples(index=False):
        need.setdefault(int(r.frame_id), []).append((int(r.track_id), int(r.det_idx)))
    box = {(int(r.frame_id), int(r.src_det_idx)): (r.x1, r.y1, r.x2, r.y2)
           for r in pd.read_csv(_OUT / "probe_frame_set.csv").itertuples(index=False)}
    crops = {}
    cap = cv2.VideoCapture(str(_VIDEO)); fidx = -1
    while True:
        ok, fr = cap.read()
        if not ok: break
        fidx += 1
        if fidx not in need: continue
        fh, fw = fr.shape[:2]
        for tid, did in need[fidx]:
            bx = box.get((fidx, did))
            if not bx: continue
            x1, y1, x2, y2 = bx
            cx1, cy1, cx2, cy2 = max(0, int(x1)), max(0, int(y1)), min(fw, int(x2)), min(fh, int(y2))
            if cx2 > cx1 and cy2 > cy1:
                crops[tid] = fr[cy1:cy2, cx1:cx2].copy()
    cap.release()
    for tid, c in crops.items():
        cv2.imwrite(str(_RED / "crops" / f"t{tid}.png"), c)
    # big sheet 4/row, tall tiles
    H = 360; tiles = []
    for tid in ids:
        if tid not in crops: continue
        c = crops[tid]; s = H / c.shape[0]
        c = cv2.resize(c, (max(1, int(c.shape[1] * s)), H))
        c = cv2.copyMakeBorder(c, 34, 6, 4, 4, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(c, f"track {tid}", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 255), 2, cv2.LINE_AA)
        tiles.append(c)
    maxw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, maxw - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)) for t in tiles]
    rows = [np.hstack(tiles[i:i+4] + [np.full_like(tiles[0], 20)] * (4 - len(tiles[i:i+4]))) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(_RED / "red_contact_big.png"), np.vstack(rows))
    print(f"[redM] wrote matrices + heatmaps + {len(crops)} crops + red_contact_big.png -> {_RED}")


if __name__ == "__main__":
    main()

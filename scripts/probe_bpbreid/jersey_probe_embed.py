#!/usr/bin/env python
"""
jersey_probe_embed.py - PHASE 1 of the jersey A/B/C probe.
Reads tracklets from the jersey pipeline run, subsamples <=12 even-spaced frames/track,
embeds each crop through ALL THREE arms (A 1-part / B 5-part / C 8-part) in one decode pass,
saves per-track aggregates + a tracklet contact sheet for owner identity labelling.
THROWAWAY / isolated. Run AFTER jersey_run.py finishes.
  .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_probe_embed.py
Outputs -> data/experiments/jersey_probe/
  aggregates.pkl  frame_set.csv  contact_sheet.png  crops/t<id>.png
"""
from __future__ import annotations
import pickle
import sys
import time
from pathlib import Path

import torch  # FIRST (Windows c10.dll ordering)
import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.probe_bpbreid.probe_lib import (
    load_bpbreid_model, aggregate_single_vector, aggregate_parts,
)
from src.exp_det_track.stage_2b_embed import _preprocess_crop, _extract_parts_and_visibility
from src.config import REID_MIN_BBOX_H, REID_INPUT_H, REID_INPUT_W

_JD = _REPO / "data" / "experiments" / "jersey_probe"
_PIPE = _JD / "pipeline"
_SEG = _REPO / "data" / "jersey" / "_seg_0_20.mp4"
_MODELS = {
    "A": _REPO / "models/reid/prtreid-soccernet-baseline.pth.tar",
    "B": _REPO / "models/reid/bpbreid_dukemtmcreid_hrnet32_10669.pth",
    "C": _REPO / "models/reid/bpbreid_occluded_duke_hrnet32.pth",
}
_HRNET = _REPO / "models/reid/hrnetv2_w32_imagenet_pretrained.pth"
MAX_PER_TRACK = 12


def main():
    dev = torch.device("cpu")
    trk = pd.read_parquet(_JD / "tracklets.parquet")            # lean detect+track output
    trk["bh"] = trk.y2 - trk.y1
    orig = trk[trk.bh >= REID_MIN_BBOX_H].copy()                # same min-height gate as casual probe
    print(f"[jersey] tracklet rows >= {REID_MIN_BBOX_H}px: {len(orig)}  tracks: {orig.track_id.nunique()}")

    # subsample <=12 even-spaced frames per track
    rows = []
    for tid, grp in orig.sort_values("frame_id").groupby("track_id"):
        g = grp.reset_index(drop=True)
        idx = np.linspace(0, len(g) - 1, min(MAX_PER_TRACK, len(g))).round().astype(int)
        rows.append(g.iloc[np.unique(idx)])
    fs = pd.concat(rows).reset_index(drop=True)
    fs.to_csv(_JD / "frame_set.csv", index=False)
    print(f"[jersey] frame_set: {len(fs)} crops over {fs.track_id.nunique()} tracks")

    # load all three models
    models = {}
    for tag, p in _MODELS.items():
        m, K, D, ih, iw, _ = load_bpbreid_model(p, _HRNET, dev)
        models[tag] = (m, K, D)
        print(f"[jersey]   arm {tag}: K={K} D={D} in={ih}x{iw}")

    # decode once; crop subsampled dets; embed through all three
    need = {}
    for r in fs.itertuples(index=False):
        need.setdefault(int(r.frame_id), []).append(
            (int(r.track_id), float(r.x1), float(r.y1), float(r.x2), float(r.y2)))
    # rec[tag][track_id] -> list of (emb[K,D], vis[K]); crops for contact sheet
    rec = {t: {} for t in models}
    repcrop = {}
    cap = cv2.VideoCapture(str(_SEG)); fidx = -1
    t0 = time.perf_counter(); ncrop = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fidx += 1
        if fidx not in need:
            continue
        fh, fw = fr.shape[:2]
        batch = []  # (track_id, chw)
        for tid, x1, y1, x2, y2 in need[fidx]:
            cx1, cy1, cx2, cy2 = max(0, int(x1)), max(0, int(y1)), min(fw, int(x2)), min(fh, int(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = fr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            repcrop.setdefault(tid, crop.copy())  # first = rep
            batch.append((tid, _preprocess_crop(crop, REID_INPUT_H, REID_INPUT_W)))
        if not batch:
            continue
        x = torch.from_numpy(np.stack([c for _, c in batch])).to(dev, dtype=torch.float32)
        for tag, (m, K, D) in models.items():
            with torch.no_grad():
                emb, vis = _extract_parts_and_visibility(m(x), K, D)
            emb = emb.cpu().numpy(); vis = vis.cpu().numpy()
            for i, (tid, _) in enumerate(batch):
                if np.isnan(emb[i]).any():
                    continue
                rec[tag].setdefault(tid, []).append((emb[i], vis[i]))
        ncrop += len(batch)
        if ncrop % 96 < len(batch):
            print(f"[jersey]   frame={fidx} crops={ncrop} elapsed={time.perf_counter()-t0:.0f}s")
    cap.release()
    print(f"[jersey] inference done: {ncrop} crops in {time.perf_counter()-t0:.0f}s")

    # aggregate per track per arm
    aggs = {"A": {}, "B": {}, "C": {}}
    for tid in rec["A"]:
        E = np.array([e for e, _ in rec["A"][tid]]); V = np.array([v for _, v in rec["A"][tid]])
        aggs["A"][tid] = aggregate_single_vector(E[:, 0, :], V)   # K=1 -> single vec
    for tag in ("B", "C"):
        for tid in rec[tag]:
            E = np.array([e for e, _ in rec[tag][tid]]); V = np.array([v for _, v in rec[tag][tid]])
            aggs[tag][tid] = aggregate_parts(E, V)
    pickle.dump(aggs, open(_JD / "aggregates.pkl", "wb"))
    print(f"[jersey] aggregates: A={len(aggs['A'])} B={len(aggs['B'])} C={len(aggs['C'])} -> aggregates.pkl")

    # contact sheet for owner identity labelling
    (_JD / "crops").mkdir(exist_ok=True)
    ids = sorted(repcrop.keys())
    H = 200; tiles = []
    for tid in ids:
        c = repcrop[tid]
        cv2.imwrite(str(_JD / "crops" / f"t{tid}.png"), c)
        s = H / c.shape[0]
        t = cv2.resize(c, (max(1, int(c.shape[1] * s)), H))
        t = cv2.copyMakeBorder(t, 28, 6, 4, 4, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        cv2.putText(t, f"t{tid}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    maxw = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, 0, 0, maxw - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)) for t in tiles]
    per = 8
    rimg = [np.hstack(tiles[i:i+per] + [np.full_like(tiles[0], 20)] * (per - len(tiles[i:i+per]))) for i in range(0, len(tiles), per)]
    cv2.imwrite(str(_JD / "contact_sheet.png"), np.vstack(rimg))
    print(f"[jersey] {len(ids)} tracklets -> contact_sheet.png (label these by identity)")


if __name__ == "__main__":
    main()

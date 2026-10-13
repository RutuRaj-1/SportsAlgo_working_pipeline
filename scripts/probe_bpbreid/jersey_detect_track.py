#!/usr/bin/env python
"""
jersey_detect_track.py - LEAN detect+track for the jersey probe (avoids the pipeline's slow
pose detector). Plain YOLO person detection + a conservative greedy-IoU tracker → tracklets.
Tracklets only need to be PURE (no id-switch); owner merges fragments by identity later.
THROWAWAY / isolated. Run: .venv/Scripts/python.exe scripts/probe_bpbreid/jersey_detect_track.py
Output -> data/experiments/jersey_probe/tracklets.parquet
"""
from __future__ import annotations
import sys, time
from pathlib import Path

import torch  # FIRST (Windows c10.dll ordering)
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

_REPO = Path(__file__).resolve().parents[2]
_JD = _REPO / "data" / "experiments" / "jersey_probe"
_SEG = _REPO / "data" / "jersey" / "_seg_0_20.mp4"
_DET = _REPO / "models" / "yolo26l.pt"

N_FRAMES = 288        # 12s @ 24fps (keep every frame -> robust IoU tracking)
CONF = 0.35
IMGSZ = 1280
IOU_THR = 0.5
MAX_AGE = 3           # frames a track may go unmatched before it dies
MIN_LEN = 4           # drop ultra-short tracklets


def iou(a, B):
    x1 = np.maximum(a[0], B[:, 0]); y1 = np.maximum(a[1], B[:, 1])
    x2 = np.minimum(a[2], B[:, 2]); y2 = np.minimum(a[3], B[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[2] - a[0]) * (a[3] - a[1])
    ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / (aa + ab - inter + 1e-9)


def main():
    _JD.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(_DET))
    cap = cv2.VideoCapture(str(_SEG))
    active = []   # list of dicts: tid, box, last_frame
    rows = []
    next_tid = 1
    t0 = time.perf_counter()
    for fidx in range(N_FRAMES):
        ok, fr = cap.read()
        if not ok:
            break
        r = model.predict(fr, verbose=False, classes=[0], conf=CONF, imgsz=IMGSZ)[0]
        dets = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
        # greedy IoU match dets -> active tracks
        matched_d = set()
        if active and len(dets):
            A = np.array([t["box"] for t in active])
            for di in np.argsort(-dets[:, 1]):  # arbitrary stable order
                pass
            # build IoU matrix, greedy by descending IoU
            M = np.array([iou(d, A) for d in dets])  # (nd, nt)
            order = np.dstack(np.unravel_index(np.argsort(-M, axis=None), M.shape))[0]
            used_t = set()
            for di, ti in order:
                if M[di, ti] < IOU_THR:
                    break
                if di in matched_d or ti in used_t:
                    continue
                matched_d.add(di); used_t.add(ti)
                active[ti]["box"] = dets[di]; active[ti]["last"] = fidx
                rows.append((fidx, active[ti]["tid"], *dets[di]))
        # unmatched dets -> new tracks
        for di in range(len(dets)):
            if di in matched_d:
                continue
            active.append({"tid": next_tid, "box": dets[di], "last": fidx})
            rows.append((fidx, next_tid, *dets[di]))
            next_tid += 1
        # age out
        active = [t for t in active if fidx - t["last"] <= MAX_AGE]
        if fidx % 24 == 0:
            print(f"[det] frame={fidx}/{N_FRAMES} dets={len(dets)} active={len(active)} elapsed={time.perf_counter()-t0:.0f}s")
    cap.release()

    df = pd.DataFrame(rows, columns=["frame_id", "track_id", "x1", "y1", "x2", "y2"])
    # drop short tracklets
    keep = df.groupby("track_id").size()
    keep = keep[keep >= MIN_LEN].index
    df = df[df.track_id.isin(keep)].reset_index(drop=True)
    df.to_parquet(_JD / "tracklets.parquet")
    print(f"[det] DONE {time.perf_counter()-t0:.0f}s | frames={N_FRAMES} | tracklets={df.track_id.nunique()} "
          f"(>= {MIN_LEN} frames) | rows={len(df)}")
    ln = df.groupby("track_id").size()
    print(f"[det] tracklet length: min={ln.min()} median={int(ln.median())} max={ln.max()}")


if __name__ == "__main__":
    main()

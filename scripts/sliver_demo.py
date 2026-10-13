#!/usr/bin/env python
"""Owner-facing DEMO: render every short tracklet in situ so its ORIGIN is visible.

    python scripts/sliver_demo.py [run] [max_len] [pad]
    python scripts/sliver_demo.py recon_4071 60 15

WHY: 36 tracklets <60f hold only 2.5% of rows but DOMINATE frags/player (4.071 vs core_frags 1.500 --
15 long tracks carry 91.4% for 14 players). Before spending anything on absorbing them we need to SEE how
they arise: duplicate detection on one player? a crowd/contact frame? a partial/edge box? a real re-entry?
Each answers to a DIFFERENT fix (NMS vs tracker lifecycle vs detector vs connector) -- and the metric
cannot tell them apart.

Renders ONE mp4: for each sliver, a window [birth-pad, death+pad] with the SLIVER in thick RED, every
other track thin GREY (id shown), plus a caption carrying its stats. Cuts between slivers with a title
card. Boxes are drawn on the ORIGINAL detections only (synthetic backfill excluded) so you see what the
tracker actually SAW, not what interpolation invented.
"""
from __future__ import annotations
import sys
from pathlib import Path

import cv2, numpy as np, pandas as pd

RUN      = sys.argv[1] if len(sys.argv) > 1 else "recon_4071"
MAX_LEN  = int(sys.argv[2]) if len(sys.argv) > 2 else 60
PAD      = int(sys.argv[3]) if len(sys.argv) > 3 else 15
VIDEO    = "data/test/test_1.mp4"
OUT      = f"data/experiments/{RUN}/sliver_demo.mp4"

df = pd.read_parquet(f"data/experiments/{RUN}/pipeline/stage_9_final.parquet")
orig = df[df.box_source == "original"] if "box_source" in df else df
g = orig.groupby("track_id").frame_id
n, lo, hi = g.count(), g.min(), g.max()
slivers = sorted(n[n <= MAX_LEN].index.tolist(), key=lambda t: (lo[t], t))
print(f"{RUN}: {len(slivers)} tracklets <= {MAX_LEN}f (of {orig.track_id.nunique()} total)")

by_frame = {}
for r in orig.itertuples(index=False):
    by_frame.setdefault(int(r.frame_id), []).append(
        (int(r.track_id), float(r.x1), float(r.y1), float(r.x2), float(r.y2)))

cap = cv2.VideoCapture(VIDEO)
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
vw = cv2.VideoWriter(OUT, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
F = cv2.FONT_HERSHEY_SIMPLEX

def put(img, txt, y, col=(255, 255, 255), s=0.7, th=2):
    cv2.putText(img, txt, (14, y), F, s, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, txt, (14, y), F, s, col, th, cv2.LINE_AA)

for si, t in enumerate(slivers):
    a, b = int(lo[t]), int(hi[t])
    span, cnt = b - a + 1, int(n[t])
    dens = cnt / span
    card = np.zeros((H, W, 3), np.uint8)
    put(card, f"[{si+1}/{len(slivers)}]  tracklet {t}", int(H*0.42), (80, 220, 255), 1.4, 3)
    put(card, f"{cnt} detections over {span}f  (density {dens:.2f})   frames {a}-{b}", int(H*0.52), (255,255,255), 0.9, 2)
    put(card, "RED = this tracklet     GREY = every other track", int(H*0.60), (170,170,170), 0.7, 2)
    for _ in range(8):
        vw.write(card)

    # Seek ONCE per window, then read sequentially. Seeking per-frame on 1080p H.264 forces a keyframe
    # re-decode every call and is ~50x slower than a sequential read.
    f0 = max(0, a - PAD)
    f1 = min(b + PAD + 1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    for f in range(f0, f1):
        ok, img = cap.read()
        if not ok:
            break
        for tid, x1, y1, x2, y2 in by_frame.get(f, []):
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            if tid == t:
                cv2.rectangle(img, p1, p2, (60, 60, 255), 4)
                cv2.putText(img, f"{tid}", (p1[0], max(14, p1[1]-6)), F, 0.7, (60,60,255), 2, cv2.LINE_AA)
            else:
                cv2.rectangle(img, p1, p2, (150, 150, 150), 1)
                cv2.putText(img, f"{tid}", (p1[0], max(12, p1[1]-4)), F, 0.42, (150,150,150), 1, cv2.LINE_AA)
        live = "ALIVE" if a <= f <= b else "context"
        put(img, f"tracklet {t}   frame {f}   [{live}]", 30, (60,60,255) if live=="ALIVE" else (180,180,180))
        put(img, f"{cnt} dets / {span}f span   density {dens:.2f}", 58, (200,200,200), 0.6, 2)
        vw.write(img)

cap.release(); vw.release()
print(f"wrote {OUT}")
print("\nWATCH FOR (each implies a DIFFERENT fix -- frags cannot distinguish them):")
print("  red box sits ON TOP OF a grey box      -> duplicate detection / NMS miss  -> Stage-2 NMS")
print("  red appears mid-crowd, players touching -> contact/occlusion split         -> tracker lifecycle")
print("  red is a partial/edge/tiny box          -> detector quality                -> detector")
print("  red is a player re-entering, alone      -> genuine re-acq miss             -> connector (the only")
print("                                             class a merge lever could fix)")

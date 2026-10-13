#!/usr/bin/env python
"""C0 — reconcile the crop-gate calibration contradiction (FINDINGS §28 ISSUE, P1).

THE CONTRADICTION: A1 / the gate smoke measure multi-person at 2.8-9.4% of embed inputs; A4, sampled on the
FRAGMENTATION population (>240f near tail), measured 54.7% multi-player contamination (IoU>0.10), 39.0%
heavy (IoU>0.30), 7.5% sliver. FINDINGS flags the 5-6x gap as partly DEFINITIONAL (A4's IoU-with-another-box
proxy vs the gate's multi_person definition) and partly POPULATION (the tail is SELECTED for fragmentation =
the crowded-contact frames where isolation fails), and asks the key open question:

    "does the crop-gate (calibrated to ~9% average) actually catch the 39-55% contamination on the
     fragmentation population, or let most through?"

This settles it by measuring BOTH definitions on the SAME boxes, then splitting by population — so the
definitional half and the population half are separated instead of confounded. Torch-free (cv2+numpy).

DEFINITIONS (all computed per detection, on the SAME stage-5 original boxes):
  gate_multi : the SHIPPED gate rule -- iou_max >= REID_CROP_GATE_IOU_THRESH (0.30)
               OR containment_max >= REID_CROP_GATE_CONTAINMENT_THRESH (0.50)   [what the gate FLAGS]
  a4_any     : A4 proxy -- iou_max > 0.10                                        [any contamination]
  a4_heavy   : A4 proxy -- iou_max > 0.30                                        [heavy contamination]

POPULATIONS (the fragmentation split, from the final stage-9 partition):
  ALL        : every embed-eligible detection (the ~9% "average" population A1/the gate were calibrated on)
  FRAG       : detections belonging to tracklets that FRAGMENTED -- i.e. stage-5 tracklets whose final
               stage-9 cluster is built from >1 stage-5 tracklet, plus the surviving 200001+ orphans.
               This is the population the gate has to work on for fragmentation to improve.
  STABLE     : the complement.

OUTPUT: catch-rate table -> does the gate flag the boxes A4 calls contaminated, on FRAG specifically?
"""
from __future__ import annotations
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd

sys.path.insert(0, str(Path.cwd()))
sys.stdout.reconfigure(encoding="utf-8")
from src.config import REID_CROP_GATE_IOU_THRESH, REID_CROP_GATE_CONTAINMENT_THRESH, REID_MIN_BBOX_H

PIPE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/experiments/recon_4071/pipeline")

def iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0.0

def containment(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1]); x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    m = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
    return inter / m if m > 0 else 0.0

nms = pd.read_parquet(PIPE / "stage_2_nms_detections.parquet")
s5  = pd.read_parquet(PIPE / "stage_5_tracks_merged.parquet")
s9  = pd.read_parquet(PIPE / "stage_9_final.parquet")
s5o = s5[s5.box_source == "original"]

# ---- fragmentation population: stage-5 tracklets whose final cluster is built from >1 tracklet ----
# map stage_5 tracklet -> final cluster via the (frame,det) join through stage_9
key9 = {(int(r.frame_id), int(r.src_det_idx)): int(r.track_id)
        for r in s9[s9.box_source == "original"].itertuples(index=False)}
t5_to_final = {}
for r in s5o.itertuples(index=False):
    f = key9.get((int(r.frame_id), int(r.src_det_idx)))
    if f is not None:
        t5_to_final.setdefault(int(r.track_id), set()).add(f)
final_to_t5 = defaultdict(set)
for t5, fs in t5_to_final.items():
    for f in fs:
        final_to_t5[f].add(t5)
frag_finals = {f for f, ts in final_to_t5.items() if len(ts) > 1}
frag_t5 = {t5 for t5, fs in t5_to_final.items() if any(f in frag_finals for f in fs)}
frag_t5 |= {t for t in s5o.track_id.unique() if t >= 200001}   # surviving orphans ARE fragmentation
det_pop = {}
for r in s5o.itertuples(index=False):
    det_pop[(int(r.frame_id), int(r.src_det_idx))] = "FRAG" if int(r.track_id) in frag_t5 else "STABLE"

# ---- per-detection geometry on the NMS boxes actually fed to the embedder ----
by_frame = defaultdict(list)
for r in nms.itertuples(index=False):
    by_frame[int(r.frame_id)].append((int(r.det_idx), (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))

rows = []
for fid, dets in by_frame.items():
    for di, b in dets:
        if (b[3] - b[1]) < REID_MIN_BBOX_H:      # below-height dets are never embedded
            continue
        iou_max = cont_max = 0.0
        for dj, ob in dets:
            if dj == di: continue
            iou_max = max(iou_max, iou(b, ob)); cont_max = max(cont_max, containment(b, ob))
        rows.append(dict(frame_id=fid, det_idx=di,
                         gate_multi=(iou_max >= REID_CROP_GATE_IOU_THRESH or cont_max >= REID_CROP_GATE_CONTAINMENT_THRESH),
                         a4_any=(iou_max > 0.10), a4_heavy=(iou_max > 0.30),
                         pop=det_pop.get((fid, di), "UNTRACKED")))
d = pd.DataFrame(rows)
d = d[d["pop"] != "UNTRACKED"]

def pct(x): return 100.0 * float(np.mean(x)) if len(x) else float("nan")
print(f"\nC0 CROP-GATE CALIBRATION RECONCILE  ({PIPE})")
print(f"gate rule: iou>={REID_CROP_GATE_IOU_THRESH} OR containment>={REID_CROP_GATE_CONTAINMENT_THRESH} | embed-eligible dets (h>={REID_MIN_BBOX_H}): {len(d)}")
print("\n%-8s %7s | %9s %9s %9s" % ("pop", "n", "gate_multi", "a4_any", "a4_heavy"))
print("-"*52)
for p in ["ALL", "FRAG", "STABLE"]:
    sub = d if p == "ALL" else d[d["pop"] == p]
    print("%-8s %7d | %8.1f%% %8.1f%% %8.1f%%" % (p, len(sub), pct(sub.gate_multi), pct(sub.a4_any), pct(sub.a4_heavy)))

print("\nCATCH RATE — of the boxes A4 calls contaminated, what fraction does the SHIPPED gate flag?")
print("%-8s %22s %22s" % ("pop", "caught of a4_any", "caught of a4_heavy"))
print("-"*54)
for p in ["ALL", "FRAG", "STABLE"]:
    sub = d if p == "ALL" else d[d["pop"] == p]
    ca = sub[sub.a4_any]; ch = sub[sub.a4_heavy]
    print("%-8s %21.1f%% %21.1f%%" % (p, pct(ca.gate_multi), pct(ch.gate_multi)))

print("\nVERDICT INPUTS (read these, do not infer):")
frag, allp = d[d["pop"]=="FRAG"], d
print(f"  definitional half : on the SAME boxes, gate_multi={pct(allp.gate_multi):.1f}% vs a4_any={pct(allp.a4_any):.1f}% "
      f"(ratio {pct(allp.a4_any)/max(pct(allp.gate_multi),1e-9):.1f}x) -> the gap is {'MOSTLY DEFINITIONAL' if pct(allp.a4_any) > 3*pct(allp.gate_multi) else 'not mainly definitional'}")
print(f"  population half   : gate_multi ALL={pct(allp.gate_multi):.1f}% vs FRAG={pct(frag.gate_multi):.1f}% "
      f"(ratio {pct(frag.gate_multi)/max(pct(allp.gate_multi),1e-9):.2f}x) -> fragmentation dets are "
      f"{'MORE contaminated' if pct(frag.gate_multi) > pct(allp.gate_multi) else 'NOT more contaminated'} than average")
print(f"  the open question : on FRAG, the gate catches {pct(frag[frag.a4_heavy].gate_multi):.1f}% of a4_heavy boxes")

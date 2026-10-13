#!/usr/bin/env python
"""WS-research Component 2 — occlusion audit of the 20 I0-2 Stage-3/4 mid-track swaps.

DISPATCH: docs/data/changes/2026-07-12_session32_DISPATCH_wsresearch.md  §Component 2.
MEASURE-ONLY. Reconciles T1 (28 crossings, 0 suspected swaps) with I0-2 (20 Stage-3/4 mid-track swaps).

For each of the 20 impure `stage3_4_swap` tracklets (from phase0 i02_tracklet_purity.parquet), locate
the seam frame (the appearance 2-split boundary at det index `seam_k`, reproduced from the SAME embed-valid
det ordering phase0 used) and test whether ANOTHER track's box overlaps the swap tracklet's box with
IoU > threshold at/around the seam:
  * OCCLUSION  — another box crosses (IoU high) at the seam  => the forward tracker swapped identity at a
                 crossing => §3 in-tracker appearance is warranted.
  * NON-OCCLUSION — no crossing at the seam (crop-window sweep / detection gap / Kalman drift) => a
                 motion-side fix (conf-scaled Kalman) suffices.

VERDICT: the majority class decides the §3 go/no-go for WS-purity. Reports the split at IoU thresholds
{0.1, 0.3, 0.5} (primary = 0.3), plus representative montages per class.

Out -> data/experiments/wsresearch_2026-07-12/component2_occlusion/{occlusion_audit.csv, summary.json, montages}
Run: .venv/Scripts/python.exe scripts/probe_bpbreid/ws2_occlusion_audit.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.exp_det_track.postprocess.reid_appearance import load_embeddings

PHASE0 = _REPO / "data/experiments/phase0_2026-07-11"
PURITY = PHASE0 / "i02_tracklet_purity.parquet"
PIPE = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S5 = PIPE / "stage_5_tracks_merged.parquet"
S2B = PIPE / "stage_2b_embeddings.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT_DIR = _REPO / "data/experiments/wsresearch_2026-07-12/component2_occlusion"

SEAM_WINDOW = 12       # search +/- this many frames around the seam for the crossing
IOU_THRESHOLDS = [0.1, 0.3, 0.5]
PRIMARY_IOU = 0.3


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("WS COMPONENT 2 — occlusion audit of the 20 Stage-3/4 mid-track swaps")
    print("seam_window=+/-%d | IoU thresholds=%s (primary=%.1f)" % (SEAM_WINDOW, IOU_THRESHOLDS, PRIMARY_IOU))
    print("=" * 96)

    purity = pd.read_parquet(PURITY)
    swaps = purity[(purity.impure) & (purity.attribution == "stage3_4_swap")].copy()
    print("loaded %d Stage-3/4 mid-track swap tracklets" % len(swaps))

    s5 = pd.read_parquet(S5)
    orig = s5[s5["box_source"] == "original"].copy()
    emb_by_key = load_embeddings(pd.read_parquet(S2B))

    # per-frame box index for all tracks (for IoU crossing test)
    by_frame = {}
    for r in orig.itertuples(index=False):
        by_frame.setdefault(int(r.frame_id), []).append(
            (int(r.track_id), (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))

    rows = []
    for rec in swaps.itertuples(index=False):
        tid = int(rec.track_id)
        seam_k = int(rec.seam_k)
        g = orig[orig.track_id == tid].sort_values("frame_id")
        # reproduce phase0's embed-valid det list ordering
        dets = []
        for r in g.itertuples(index=False):
            key = (int(r.frame_id), int(r.src_det_idx))
            if key in emb_by_key:
                dets.append((int(r.frame_id), (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))
        if seam_k >= len(dets) or seam_k <= 0:
            # defensive: seam out of range -> record undetermined
            rows.append(dict(track_id=tid, seam_frame=None, max_iou=None, cross_track=None,
                             cross_frame=None, occlusion=None, seam_cos=float(rec.seam_cos)))
            continue
        seam_frame = dets[seam_k][0]           # first frame of the right (post-swap) side
        prev_frame = dets[seam_k - 1][0]       # last frame of the left (pre-swap) side
        start_frame = dets[0][0]               # tracklet's clean START (who was originally tracked)

        # search a window around the seam for the max IoU with any OTHER track
        best = (0.0, None, None)   # (iou, other_track, frame)
        for f in range(seam_frame - SEAM_WINDOW, seam_frame + SEAM_WINDOW + 1):
            boxes = by_frame.get(f)
            if not boxes:
                continue
            # the swap tracklet's own box this frame
            self_box = next((bb for (t, bb) in boxes if t == tid), None)
            if self_box is None:
                continue
            for (t, bb) in boxes:
                if t == tid:
                    continue
                iou = _iou(self_box, bb)
                if iou > best[0]:
                    best = (iou, t, f)
        max_iou, cross_track, cross_frame = best
        occ = max_iou >= PRIMARY_IOU
        rows.append(dict(
            track_id=tid, seam_frame=int(seam_frame), prev_frame=int(prev_frame),
            start_frame=int(start_frame),
            seam_cos=round(float(rec.seam_cos), 4), n_emb=int(rec.n_emb),
            max_iou=round(float(max_iou), 3), cross_track=(int(cross_track) if cross_track is not None else None),
            cross_frame=(int(cross_frame) if cross_frame is not None else None),
            occlusion=bool(occ),
            occ_iou01=bool(max_iou >= 0.1), occ_iou03=bool(max_iou >= 0.3), occ_iou05=bool(max_iou >= 0.5),
        ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "occlusion_audit.csv", index=False)

    det = df[df.occlusion.notna()]
    n = len(det)
    counts = {f"iou>={t}": int(det[f"occ_iou{int(t*10):02d}"].sum()) for t in IOU_THRESHOLDS}
    n_occ = int(det.occlusion.sum())
    n_non = n - n_occ
    print("\n--- occlusion split (primary IoU>=%.1f) ---" % PRIMARY_IOU)
    print("  OCCLUSION-born   : %d/%d (%.0f%%)" % (n_occ, n, 100 * n_occ / max(1, n)))
    print("  NON-OCCLUSION    : %d/%d (%.0f%%)" % (n_non, n, 100 * n_non / max(1, n)))
    print("  crossing count at each IoU threshold:", counts)
    print("\n--- per-swap detail ---")
    print(df[["track_id", "seam_frame", "seam_cos", "max_iou", "cross_track", "cross_frame",
              "occlusion"]].to_string(index=False))

    if n_occ >= n_non:
        verdict = ("MOSTLY OCCLUSION -> §3 in-tracker appearance WARRANTED (crossings drive the swaps; "
                   "a motion-only Kalman fix cannot see identity at a crossing).")
    else:
        verdict = ("MOSTLY NON-OCCLUSION -> motion-side (conf-scaled Kalman / lifecycle) SUFFICES; "
                   "§3 in-tracker appearance NOT the primary lever for these swaps.")
    print("\n§3 GO/NO-GO VERDICT: " + verdict)

    summary = dict(
        n_swaps=int(len(swaps)), n_determined=n, primary_iou=PRIMARY_IOU,
        seam_window=SEAM_WINDOW, n_occlusion=n_occ, n_non_occlusion=n_non,
        crossing_counts_by_threshold=counts, verdict=verdict,
        occlusion_track_ids=[int(t) for t in det[det.occlusion].track_id],
        non_occlusion_track_ids=[int(t) for t in det[~det.occlusion].track_id],
    )
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    _render_seam_montages(df, orig, by_frame)
    print("\nwrote occlusion_audit.csv , summary.json , seam montages -> %s" % OUT_DIR)
    print("=" * 96)


def _render_seam_montages(df, orig, by_frame):
    """For each swap: full-frame at the crossing frame with the swap box (red) + crossing box (yellow),
    plus the pre-seam and post-seam swap crops so the owner sees the identity flip."""
    sub = OUT_DIR / "montages"
    sub.mkdir(exist_ok=True)
    # gather needed full frames (crossing context + the identity strip: START / PRE-seam / POST-seam)
    need = set()
    for r in df.itertuples(index=False):
        if pd.isna(r.seam_frame):
            continue
        need.add(int(r.seam_frame)); need.add(int(r.prev_frame)); need.add(int(r.start_frame))
        if pd.notna(r.cross_frame):
            need.add(int(r.cross_frame))
    cap = cv2.VideoCapture(str(VIDEO))
    frames = {}
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi in need:
            frames[fi] = fr.copy()
    cap.release()

    for r in df.itertuples(index=False):
        if pd.isna(r.seam_frame):
            continue
        cf = int(r.cross_frame) if pd.notna(r.cross_frame) else int(r.seam_frame)
        fr = frames.get(cf)
        if fr is None:
            continue
        vis = fr.copy()
        boxes = by_frame.get(cf, [])
        self_box = next((bb for (t, bb) in boxes if t == r.track_id), None)
        if self_box:
            x1, y1, x2, y2 = [int(v) for v in self_box]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (60, 60, 230), 3)
            cv2.putText(vis, f"swap t{r.track_id}", (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 230), 2, cv2.LINE_AA)
        if pd.notna(r.cross_track):
            cross_box = next((bb for (t, bb) in boxes if t == int(r.cross_track)), None)
            if cross_box:
                x1, y1, x2, y2 = [int(v) for v in cross_box]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (40, 220, 240), 3)
                cv2.putText(vis, f"cross t{r.cross_track} IoU={r.max_iou}", (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (40, 220, 240), 2, cv2.LINE_AA)
        tag = "OCC" if r.occlusion else "NONocc"
        band = np.full((30, vis.shape[1], 3), 25, np.uint8)
        cv2.putText(band, f"[{tag}] swap t{r.track_id}  seam f{r.seam_frame}  crossing f{cf}  "
                          f"maxIoU={r.max_iou}  seam_cos={r.seam_cos}",
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
        out = np.vstack([band, vis])
        # scale down big frames for browsing
        if out.shape[1] > 1280:
            s = 1280 / out.shape[1]
            out = cv2.resize(out, (1280, int(out.shape[0] * s)))
        # identity strip: the SAME tracklet's box at START (who was originally tracked) / PRE-seam /
        # POST-seam (what the tracker flipped to). Widths match `out` so it stacks cleanly.
        strip = _identity_strip(r, frames, by_frame, out.shape[1])
        if strip is not None:
            out = np.vstack([strip, out])
        cv2.imwrite(str(sub / f"{tag}_t{r.track_id}_f{cf}.png"), out)


def _identity_strip(r, frames, by_frame, width):
    """Three crops of the SAME swap tracklet: START (clean original identity), PRE-seam (last pre-swap),
    POST-seam (first post-swap). Lets the owner name who was tracked before the occlusion and what it became."""
    def crop_at(frame_id):
        fr = frames.get(int(frame_id))
        if fr is None:
            return None
        box = next((bb for (t, bb) in by_frame.get(int(frame_id), []) if t == r.track_id), None)
        if box is None:
            return None
        H, W = fr.shape[:2]
        x1, y1, x2, y2 = max(0, int(box[0])), max(0, int(box[1])), min(W, int(box[2])), min(H, int(box[3]))
        c = fr[y1:y2, x1:x2]
        if c.size == 0:
            return None
        s = 150 / c.shape[0]
        return cv2.resize(c, (max(1, int(c.shape[1] * s)), 150))

    items = [("START", int(r.start_frame), (150, 170, 60)),
             ("PRE-seam", int(r.prev_frame), (230, 200, 40)),
             ("POST-seam", int(r.seam_frame), (60, 60, 230))]
    panels = []
    for lbl, f, col in items:
        c = crop_at(f)
        if c is None:
            c = np.zeros((150, 70, 3), np.uint8)
        canvas = np.full((150 + 24, c.shape[1], 3), 20, np.uint8)
        canvas[24:, :] = c
        cv2.rectangle(canvas, (0, 0), (c.shape[1] - 1, 22), col, -1)
        cv2.putText(canvas, f"{lbl} f{f}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(canvas)
        panels.append(np.full((canvas.shape[0], 4, 3), 40, np.uint8))
    strip = np.hstack(panels[:-1])
    # pad to `width` (left-aligned) so vstack with the full frame is clean
    if strip.shape[1] < width:
        strip = np.hstack([strip, np.full((strip.shape[0], width - strip.shape[1], 3), 20, np.uint8)])
    elif strip.shape[1] > width:
        s = width / strip.shape[1]
        strip = cv2.resize(strip, (width, int(strip.shape[0] * s)))
    return strip


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Phase-0 I0-3 — Garbage-crop prevalence via the SHIPPED crop gate + grass-miss estimate.

DISPATCH: docs/data/changes/2026-07-11_session30_DISPATCH_phase0_investigation.md  §I0-3
Substrate: data/experiments/run_swin6_appearance_ON/pipeline. Video: data/test/test_1.mp4.

Runs the SHIPPED `crop_gate_measure` (CPU, torch-free, model-independent) over the crops of THIS run
(every embed_valid detection) and reports the per-flag prevalence + overall flagged %. Then a grass /
background check: the shipped gate's 4 active checks (multi-person / blur / truncation / min-size) do NOT
include a turf test (REID_CROP_GATE_BACKGROUND_ENABLED is stubbed), so we measure a turf-fraction proxy
per crop and estimate the grass-miss rate = share of grass-dominated crops the 4 checks let through.

Delivers the per-detection crop-flag table (parquet) — doubles as the Phase-1 #3 local post-filter input
(no pod re-embed needed). MEASUREMENT ONLY — no config flip, no pipeline stage touched.

Run: .venv/Scripts/python.exe scripts/probe_bpbreid/phase0_i03_crops.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.stdout.reconfigure(encoding="utf-8")

from src.exp_det_track.postprocess.crop_gate import crop_gate_measure

PIPE  = _REPO / "data/experiments/run_swin6_appearance_ON/pipeline"
S2B   = PIPE / "stage_2b_embeddings.parquet"
NMS   = PIPE / "stage_2_nms_detections.parquet"
S5    = PIPE / "stage_5_tracks_merged.parquet"
VIDEO = _REPO / "data/test/test_1.mp4"
OUT_DIR = _REPO / "data/experiments/phase0_2026-07-11"

GRASS_THRESHS = [0.4, 0.5, 0.6]


def _turf_fraction(bgr):
    """A1 fixed-HSV turf proxy (green grass + white pitch lines). KNOWN proxy (FINDINGS §28.2: the fixed
    mask can light on neon kit / miss muted pitch) — reported as a rough estimate, owner eyeballs the sheet."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([17, 30, 40], np.uint8), np.array([43, 255, 255], np.uint8))
    white = cv2.inRange(hsv, np.array([0, 0, 180], np.uint8), np.array([179, 50, 255], np.uint8))
    mask = cv2.bitwise_or(green, white)
    return int((mask > 0).sum()) / (mask.shape[0] * mask.shape[1] + 1e-6)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 96)
    print("PHASE-0 I0-3 — garbage-crop prevalence (shipped crop_gate_measure) + grass-miss")
    print("=" * 96)

    s2b = pd.read_parquet(S2B)
    valid = s2b[s2b["embed_valid"] == True][["frame_id", "det_idx"]].copy()
    nms = pd.read_parquet(NMS)
    nms_k = nms[nms["nms_kept"] == True].copy()
    embed_pop = valid.merge(nms_k[["frame_id", "det_idx", "x1", "y1", "x2", "y2"]],
                            on=["frame_id", "det_idx"], how="inner")
    s5 = pd.read_parquet(S5)
    s5o = s5[s5["box_source"] == "original"][["frame_id", "src_det_idx", "track_id"]].rename(
        columns={"src_det_idx": "det_idx"})
    embed_pop = embed_pop.merge(s5o, on=["frame_id", "det_idx"], how="left")
    embed_pop["track_id"] = embed_pop["track_id"].fillna(-1).astype(int)
    print("embed_valid crops to measure: %d (%d with a Stage-5 track_id)"
          % (len(embed_pop), int((embed_pop.track_id >= 0).sum())))

    # per-frame NMS-kept boxes (det_idx, raw float box) for the multi-person geometry
    frame_boxes = {}
    for r in nms_k.itertuples(index=False):
        frame_boxes.setdefault(int(r.frame_id), []).append(
            (int(r.det_idx), (float(r.x1), float(r.y1), float(r.x2), float(r.y2))))
    need = {}
    for i, r in embed_pop.iterrows():
        need.setdefault(int(r.frame_id), []).append(i)

    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        print("[LOUD FAIL] cannot open", VIDEO); sys.exit(1)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print("video: %dx%d, %d frames" % (fw, fh, total))

    results = {}
    grass_tiles = []   # (turf_frac, flagged, crop) for the top-turf contact sheet
    n_bad = 0
    t0 = time.time(); fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        for i in need[fi]:
            r = embed_pop.loc[i]
            x1, y1 = max(0, int(r.x1)), max(0, int(r.y1))
            x2, y2 = min(fw, int(r.x2)), min(fh, int(r.y2))
            if x2 <= x1 or y2 <= y1:
                n_bad += 1; continue
            crop = frame[y1:y2, x1:x2]
            m = crop_gate_measure(
                crop_bgr=crop, self_box=(x1, y1, x2, y2), self_det_idx=int(r.det_idx),
                frame_boxes=frame_boxes.get(fi, []), frame_w=fw, frame_h=fh,
            )
            tf = _turf_fraction(crop)
            results[i] = dict(
                frame_id=int(r.frame_id), det_idx=int(r.det_idx), track_id=int(r.track_id),
                crop_flagged=bool(m["flagged"]), crop_badness=float(m["badness"]),
                crop_multi_person=bool(m["multi_person"]), crop_blur_var=float(m["blur_var"]),
                crop_trunc_frac=float(m["trunc_frac"]), crop_min_size=bool(m["min_size"]),
                turf_frac=round(float(tf), 4),
            )
            if tf >= 0.4 and len(grass_tiles) < 200:
                grass_tiles.append((tf, bool(m["flagged"]), crop.copy()))
        if fi % 200 == 0:
            sys.stdout.write("\r  decode f%d/%d processed=%d %.0fs" % (fi, total, len(results), time.time()-t0))
            sys.stdout.flush()
    cap.release()
    print("\r  decode done: processed=%d bad=%d %.0fs            " % (len(results), n_bad, time.time()-t0))

    df = pd.DataFrame([results[i] for i in sorted(results)])
    df.to_parquet(OUT_DIR / "i03_crop_flags.parquet", index=False)
    N = len(df)

    # ── prevalence per flag ────────────────────────────────────────────────────────────────────
    print("\n--- per-flag prevalence over %d embed_valid crops (shipped thresholds) ---" % N)
    for col, name in [("crop_multi_person", "multi_person"), ("crop_min_size", "min_size (h<96)")]:
        print("  %-22s : %5d  (%.2f%%)" % (name, int(df[col].sum()), 100*df[col].mean()))
    blur_flag = df.crop_blur_var < 50.0
    trunc_flag = df.crop_trunc_frac > 0.2
    print("  %-22s : %5d  (%.2f%%)" % ("blur (var<50)", int(blur_flag.sum()), 100*blur_flag.mean()))
    print("  %-22s : %5d  (%.2f%%)" % ("trunc (frac>0.2)", int(trunc_flag.sum()), 100*trunc_flag.mean()))
    print("  %-22s : %5d  (%.2f%%)  <== overall crop_flagged" % ("FLAGGED (any)", int(df.crop_flagged.sum()), 100*df.crop_flagged.mean()))

    # ── grass / background miss estimate ───────────────────────────────────────────────────────
    print("\n--- grass/background check (turf-fraction PROXY; FINDINGS §28.2 caveat) ---")
    grass_rows = []
    for gt in GRASS_THRESHS:
        gmask = df.turf_frac >= gt
        n_grass = int(gmask.sum())
        n_caught = int((gmask & df.crop_flagged).sum())
        miss = (n_grass - n_caught) / n_grass if n_grass else 0.0
        grass_rows.append(dict(grass_thresh=gt, n_grass=n_grass, frac_of_pop=round(n_grass/N, 4),
                               caught_by_4checks=n_caught, grass_miss_rate=round(miss, 4)))
        print("  turf>=%.1f : grass-dominated=%d (%.2f%% of pop) | caught by 4 checks=%d | GRASS-MISS=%.1f%%"
              % (gt, n_grass, 100*n_grass/N, n_caught, 100*miss))
    print("  turf_frac dist: p50=%.3f p90=%.3f p99=%.3f max=%.3f"
          % (df.turf_frac.median(), df.turf_frac.quantile(0.9), df.turf_frac.quantile(0.99), df.turf_frac.max()))

    # ── grass contact sheet (top turf_frac) for owner eyeball ──────────────────────────────────
    grass_tiles.sort(key=lambda t: -t[0])
    tiles = []
    for tf, fl, crop in grass_tiles[:40]:
        img = cv2.resize(crop, (max(1, int(crop.shape[1]*160/max(crop.shape[0], 1))), 160))
        img = cv2.copyMakeBorder(img, 26, 4, 4, 4, cv2.BORDER_CONSTANT,
                                 value=(0, 0, 90) if not fl else (0, 90, 0))
        cv2.putText(img, "turf=%.2f %s" % (tf, "FLAG" if fl else "MISS"), (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (230, 230, 230), 1, cv2.LINE_AA)
        tiles.append(img)
    if tiles:
        cols = 8
        rows_img = []
        for k in range(0, len(tiles), cols):
            row = tiles[k:k+cols]
            h = max(t.shape[0] for t in row); w = max(t.shape[1] for t in row)
            row = [cv2.copyMakeBorder(t, 0, h-t.shape[0], 0, w-t.shape[1], cv2.BORDER_CONSTANT, value=(20,20,20)) for t in row]
            rows_img.append(np.hstack(row))
        mw = max(r.shape[1] for r in rows_img)
        rows_img = [cv2.copyMakeBorder(r, 0, 0, 0, mw-r.shape[1], cv2.BORDER_CONSTANT, value=(20,20,20)) for r in rows_img]
        cv2.imwrite(str(OUT_DIR / "i03_grass_top40.png"), np.vstack(rows_img))
        print("  grass contact sheet (top-turf 40, GREEN=flagged / RED=slips through) -> i03_grass_top40.png")

    summary = {
        "substrate": "run_swin6_appearance_ON", "n_crops": N, "n_bad_decode": n_bad,
        "prevalence": {
            "multi_person": round(float(df.crop_multi_person.mean()), 4),
            "blur_lt50": round(float(blur_flag.mean()), 4),
            "trunc_gt02": round(float(trunc_flag.mean()), 4),
            "min_size": round(float(df.crop_min_size.mean()), 4),
            "flagged_any": round(float(df.crop_flagged.mean()), 4),
        },
        "counts": {
            "multi_person": int(df.crop_multi_person.sum()),
            "flagged_any": int(df.crop_flagged.sum()),
        },
        "grass": grass_rows,
        "turf_frac_p50": float(df.turf_frac.median()),
        "turf_frac_p90": float(df.turf_frac.quantile(0.9)),
        "table_path": str((OUT_DIR / "i03_crop_flags.parquet").relative_to(_REPO)),
    }
    (OUT_DIR / "i03_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n[i03] wrote i03_crop_flags.parquet , i03_summary.json , i03_grass_top40.png")
    print("=" * 96)


if __name__ == "__main__":
    main()

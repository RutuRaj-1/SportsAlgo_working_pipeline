#!/usr/bin/env python
"""rescore_turf_adaptive — re-score the A1 manifest with the ADAPTIVE turf mask + build the v3 sheet.

Tags: FINDING·PROPOSITION — Severity: (med) — Priority: P1
SPEC:  docs/data/changes/2026-07-07_session28_adaptive_turf_SPEC.md §1.3
TRIGGER: FINDINGS §28.5 §OWN-3 — adaptive per-game turf mask. This is the acceptance-artifact half:
         re-score turf_frac on the A1 population with `_build_turf_mask_adaptive` and produce
         `calibration_hsv_sheet_v3.png` (SAME 20 crops + SAME layout as v2) for direct owner comparison.

MEASUREMENT ONLY — imports the additive `_build_turf_mask_adaptive` from crop_gate.py; touches no shipped
path, flips no default. Reuses a1_hsv_recal.py's rendering + selection helpers so the v3 sheet is
byte-comparable in layout to the v2 sheet.

PROFILE CHOICE (honest, §OWN / SPEC §2):
  On this broadcast footage the auto-boundary sampler (corners + touchline) is FLAGGED untrustworthy
  (dark stands/boards in the frame boundary → high hue/sat variance, V≈32-46). So the v3 acceptance
  sheet is built from a TRUSTWORTHY clean-region profile (variance_flag clear) — a stand-in for the
  eyedropper the finding calls for — so the owner can still judge the adaptive-mask CONCEPT (does it
  cover turf and exclude the neon shirt?). The untrustworthy auto profile is reported for contrast.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/rescore_turf_adaptive.py \
        [--profile data/experiments/run_armE_local_test/game_turf_profile_trustworthy.json]

Author: Claude Code / session 28 / 2026-07-07
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from src.exp_det_track.postprocess.crop_gate import (  # noqa: E402
    _build_turf_mask_adaptive,
    turf_fraction_adaptive,
)
# Reuse v2's rendering + selection helpers so the v3 sheet has the SAME layout & SAME 20 crops.
from scripts.probe_bpbreid.a1_hsv_recal import (  # noqa: E402
    _overlay_mask, _label_crop, _make_sheet,
    _turf_fraction_v1, _turf_fraction_v2,
    CALIB_SEED, BG_THRESHOLDS,
    _DARK, _WHITE, _GREEN, _RED, _CYAN,
)

logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s][%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("rescore_turf_adaptive")

AUDIT_DIR       = _REPO / "data/experiments/audit_2026-07-06"
MANIFEST_CSV    = AUDIT_DIR / "crop_quality_manifest.csv"
V2_RESCORE_CSV  = AUDIT_DIR / "a1_recal_rescore.csv"       # carries turf_frac_v1, turf_frac_v2
VIDEO_PATH      = _REPO / "data/test/test_1.mp4"
OUT_SHEET_V3    = AUDIT_DIR / "calibration_hsv_sheet_v3.png"
OUT_RESCORE_CSV = AUDIT_DIR / "a1_adaptive_rescore.csv"
OUT_FRACS_JSON  = AUDIT_DIR / "a1_adaptive_fraction_summary.json"


def _select_20(manifest: pd.DataFrame) -> List:
    """SAME selection as a1_hsv_recal: top-10 by (v1) turf_frac + 10 random (seed 42)."""
    top10 = manifest.nlargest(10, "turf_frac").index.tolist()
    rest = manifest.drop(index=top10)
    rng = np.random.default_rng(CALIB_SEED)
    rand10 = rest.sample(min(10, len(rest)), random_state=rng.bit_generator).index.tolist()
    return top10 + rand10


def _build_sheet(manifest: pd.DataFrame, profile: Dict, v2_lookup: Dict[int, float], out_path: Path) -> None:
    order = _select_20(manifest)
    selected = manifest.loc[order]
    frame_need: Dict[int, List] = {}
    for idx, row in selected.iterrows():
        frame_need.setdefault(int(row["frame_id"]), []).append((idx, row))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", VIDEO_PATH)
        sys.exit(1)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    decoded: Dict[int, tuple] = {}
    fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in frame_need:
            continue
        for (ridx, row) in frame_need[fi]:
            x1 = max(0, int(row["x1"])); y1 = max(0, int(row["y1"]))
            x2 = min(fw, int(row["x2"])); y2 = min(fh, int(row["y2"]))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            v1 = _turf_fraction_v1(crop)
            v3_mask = _build_turf_mask_adaptive(crop, profile)
            v3 = int((v3_mask > 0).sum()) / (crop.shape[0] * crop.shape[1] + 1e-6)
            decoded[ridx] = (crop, v1, v3, v3_mask)
    cap.release()
    log.info("[sheet] decoded %d / %d crops", len(decoded), len(selected))

    tiles = []
    for ridx in order:
        if ridx not in decoded:
            continue
        crop, v1, v3, v3_mask = decoded[ridx]
        v2 = v2_lookup.get(ridx, float("nan"))
        overlay = _overlay_mask(crop, v3_mask, color_bgr=(0, 220, 80), alpha=0.55)
        h = int(selected.loc[ridx]["bbox_h"])
        # RED = v1 fired on kit but adaptive suppresses (the named neon-kit fix); GREEN = adaptive finds turf.
        color = _RED if (v1 > 0.15 and v3 < v1 * 0.5) else (_GREEN if v3 > 0.05 else _CYAN)
        left = _label_crop(crop, f"orig  v1={v1:.2f} v2={v2:.2f} v3={v3:.2f}  h={h}", color=_WHITE)
        right = _label_crop(overlay, f"v3-overlay adaptive_turf={v3:.2f}", color=color)
        lh, rh = left.shape[0], right.shape[0]; mh = max(lh, rh)
        left = cv2.copyMakeBorder(left, 0, mh - lh, 0, 0, cv2.BORDER_CONSTANT, value=_DARK)
        right = cv2.copyMakeBorder(right, 0, mh - rh, 0, 0, cv2.BORDER_CONSTANT, value=_DARK)
        tiles.append(np.hstack([left, right]))

    med = profile["median_hsv"]
    title = (f"ADAPTIVE turf CALIBRATION SHEET v3  |  20 crops (SAME as v2)  |  "
             f"profile med_HSV={med} (variance_flag={profile.get('variance_flag')})  |  "
             f"LEFT=orig  RIGHT=adaptive-overlay (GREEN=masked-turf)  |  RED label=neon-kit-suppressed")
    sheet = _make_sheet(tiles, target_h=240, cols=2, title=title)
    cv2.imwrite(str(out_path), sheet)
    log.info("[sheet] saved → %s", out_path)


def _rescore_full(manifest: pd.DataFrame, profile: Dict) -> Dict[int, float]:
    log.info("[rescore] scoring %d crops with adaptive mask…", len(manifest))
    frame_need: Dict[int, List] = {}
    for idx, row in manifest.iterrows():
        frame_need.setdefault(int(row["frame_id"]), []).append((idx, row))
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        log.error("[LOUD FAIL] Cannot open video: %s", VIDEO_PATH)
        sys.exit(1)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out: Dict[int, float] = {}
    t0 = time.time(); fi = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in frame_need:
            continue
        for (ridx, row) in frame_need[fi]:
            x1 = max(0, int(row["x1"])); y1 = max(0, int(row["y1"]))
            x2 = min(fw, int(row["x2"])); y2 = min(fh, int(row["y2"]))
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame[y1:y2, x1:x2].copy()
            out[ridx] = round(float(turf_fraction_adaptive(crop, profile)), 4)
        if fi % 200 == 0:
            sys.stdout.write(f"\r  [rescore] frame {fi}/{total} scored={len(out)} {time.time()-t0:.0f}s")
            sys.stdout.flush()
    cap.release()
    print(f"\r  [rescore] frame {fi}/{total} scored={len(out)} {time.time()-t0:.0f}s DONE      ")
    return out


def _sweep(col: pd.Series, N: int) -> Dict:
    return {str(t): {"n": int((col > t).sum()), "frac": round(int((col > t).sum()) / N, 4)}
            for t in BG_THRESHOLDS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile",
                    default=str(_REPO / "data/experiments/run_armE_local_test/game_turf_profile_trustworthy.json"))
    ap.add_argument("--sheet-only", action="store_true",
                    help="build the v3 sheet only (skip the ~35s full-manifest fraction rescore) — for margin tuning")
    ap.add_argument("--sheet-out", default=str(OUT_SHEET_V3), help="override the sheet output path")
    args = ap.parse_args()

    for p, d in [(MANIFEST_CSV, "A1 manifest"), (VIDEO_PATH, "source video"),
                 (Path(args.profile), "turf profile JSON"), (V2_RESCORE_CSV, "v2 rescore csv")]:
        if not p.exists():
            log.error("[LOUD FAIL] missing %s: %s", d, p); sys.exit(1)

    with open(args.profile, encoding="utf-8") as f:
        profile = json.load(f)
    log.info("[profile] med_HSV=%s sample_n=%s variance_flag=%s region=%s",
             profile["median_hsv"], profile.get("sample_n"), profile.get("variance_flag"),
             profile.get("region_spec", {}).get("region"))
    if profile.get("variance_flag"):
        log.warning("[profile] variance_flag SET — this profile is UNTRUSTWORTHY; the sheet/fractions "
                    "below reflect a bad median. Use a clean-region profile for the acceptance sheet.")

    manifest = pd.read_csv(MANIFEST_CSV)
    v2df = pd.read_csv(V2_RESCORE_CSV)
    v2_lookup = dict(zip(v2df.index, v2df["turf_frac_v2"]))  # index-aligned to manifest order

    # Sheet (acceptance artifact)
    _build_sheet(manifest, profile, v2_lookup, Path(args.sheet_out))

    if args.sheet_only:
        log.info("[sheet-only] skipping full-manifest rescore (margin-tuning mode). sheet → %s", args.sheet_out)
        return

    # Full re-score + 3-way fraction comparison
    adaptive = _rescore_full(manifest, profile)
    N = len(manifest)
    df = manifest.copy()
    df["turf_frac_v1"] = df["turf_frac"]
    df["turf_frac_v2"] = df.index.map(dict(zip(v2df.index, v2df["turf_frac_v2"]))).fillna(0.0)
    df["turf_frac_v3"] = df.index.map(adaptive).fillna(0.0)
    df.to_csv(OUT_RESCORE_CSV, index=False)

    sweep = {
        "n_crops": N,
        "v1": _sweep(df["turf_frac_v1"], N),
        "v2": _sweep(df["turf_frac_v2"], N),
        "v3": _sweep(df["turf_frac_v3"], N),
        "v3_max": round(float(df["turf_frac_v3"].max()), 4),
        "v3_mean": round(float(df["turf_frac_v3"].mean()), 4),
        "v3_p99": round(float(df["turf_frac_v3"].quantile(0.99)), 4),
        "profile_used": {"median_hsv": profile["median_hsv"], "variance_flag": profile.get("variance_flag"),
                         "region": profile.get("region_spec", {}).get("region")},
    }
    for v in ("v1", "v2", "v3"):
        fr = [sweep[v][str(t)]["frac"] for t in BG_THRESHOLDS]
        sweep[v + "_bg_range"] = {"min": min(fr), "max": max(fr)}
    with open(OUT_FRACS_JSON, "w", encoding="utf-8") as f:
        json.dump(sweep, f, indent=2)

    log.info("=" * 72)
    log.info("BACKGROUND FRACTION — 3-WAY (v1 fixed-old | v2 fixed-recal | v3 adaptive)")
    for t in BG_THRESHOLDS:
        log.info("  thr=%.1f  v1=%.1f%%  v2=%.1f%%  v3=%.1f%%", t,
                 sweep["v1"][str(t)]["frac"]*100, sweep["v2"][str(t)]["frac"]*100,
                 sweep["v3"][str(t)]["frac"]*100)
    log.info("  v3 range: %.1f%%–%.1f%% | v3 max=%.3f mean=%.3f p99=%.3f",
             sweep["v3_bg_range"]["min"]*100, sweep["v3_bg_range"]["max"]*100,
             sweep["v3_max"], sweep["v3_mean"], sweep["v3_p99"])
    log.info("  sheet → %s", OUT_SHEET_V3)
    log.info("  fractions → %s", OUT_FRACS_JSON)
    log.info("=" * 72)


if __name__ == "__main__":
    main()

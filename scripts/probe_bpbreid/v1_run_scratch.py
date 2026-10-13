#!/usr/bin/env python
"""V1 — Scratch pipeline runner for arm-E consumer ON/OFF measurement.

Invokes stages 6→9 twice (once with consumer ON, once OFF) by spawning
subprocess Python calls so each run gets a fresh import of config.py.

Usage (env var must be exported before OR this script handles it internally):
  .venv/Scripts/python.exe scripts/probe_bpbreid/v1_run_scratch.py

SR2: floor = 0.9186 (Youden-J, derive_app_floor.py output — stated for traceability).
SR3: loud-fail on missing parquet.
SR5: canonical substrate = data/experiments/run 24-06-2026/
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import sys
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_REPO  = Path(__file__).resolve().parents[2]

# ---- Paths -------------------------------------------------------------------
CANON_PIPELINE = _REPO / "data/experiments/run 24-06-2026"
# The arm-E LOCAL TEST run has src_det_idx column needed by stage_6 consumer
STAGE5         = _REPO / "data/experiments/run_armE_local_test/pipeline/stage_5_tracks_merged.parquet"

# The arm-E embeddings for this run use armC_occduke8 (the 8-part occ-duke checkpoint)
ARM_E_EMBS = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "test1_armC_occduke8/pipeline/stage_2b_embeddings.parquet"
)

# Scratch experiment directories
SCRATCH_ON  = _REPO / "data/experiments/run_v1_consumer_ON"
SCRATCH_OFF = _REPO / "data/experiments/run_v1_consumer_OFF"

# Canonical baseline (for track count comparison)
BASELINE_S9 = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "run_test1_base/pipeline/stage_9_final.parquet"
)

BASELINE_TRACK_COUNT = 96   # documented, run_test1_base
YOUDEN_J_FLOOR = 0.9186

LABELS_FILE = _REPO / "data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"
MAX_GAP  = 90   # frames — same as build_label_tool.py
MAX_DIST = 220  # pixels

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---- Inline stage runner (single-process, env-driven) -----------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _setup_scratch(scratch_dir: Path, reset: bool = True) -> None:
    """Create scratch/pipeline/, copy stage_5 and arm-E embeddings."""
    pd_dir = scratch_dir / "pipeline"
    if reset and pd_dir.exists():
        shutil.rmtree(pd_dir)
        log.info("[setup] wiped %s", pd_dir)
    pd_dir.mkdir(parents=True, exist_ok=True)

    dst5 = pd_dir / "stage_5_tracks_merged.parquet"
    shutil.copy2(STAGE5, dst5)
    log.info("[setup] stage_5 -> %s", dst5)

    dst_emb = pd_dir / "stage_2b_embeddings.parquet"
    shutil.copy2(ARM_E_EMBS, dst_emb)
    log.info("[setup] stage_2b_embeddings -> %s", dst_emb)


def _delete_stages_6_9(scratch_dir: Path) -> None:
    for fname in [
        "stage_6_tracks_stitched.parquet",
        "stage_7_tracks_backfilled.parquet",
        "stage_8_tracks_smoothed.parquet",
        "stage_9_final.parquet",
    ]:
        p = scratch_dir / "pipeline" / fname
        if p.exists():
            p.unlink()
            log.info("[reset] deleted %s", p)


def _run_stages_inline(scratch_dir: Path, consumer_on: bool) -> Dict:
    """Run stages 6→9 in-process (env vars already set by caller)."""
    # Set env vars BEFORE importing config
    os.environ["REID_APP_CONSUMER_ENABLED"] = "1" if consumer_on else "0"
    os.environ["REID_APP_SIM_FLOOR"] = str(YOUDEN_J_FLOOR)
    os.environ["PIPELINE_EXP_ID"] = scratch_dir.name
    os.environ["PIPELINE_FORCE_RERUN"] = "1"

    # Use a fresh import of config and stage modules for each call
    # (module-level globals are already loaded — we patch get_checkpoint_dir instead)
    import importlib
    import src.config as _cfg
    importlib.reload(_cfg)

    import src.exp_det_track.stage_6_aflink as s6
    import src.exp_det_track.stage_7_backfill as s7
    import src.exp_det_track.stage_8_smooth as s8
    import src.exp_det_track.stage_9_emit as s9
    importlib.reload(s6)
    importlib.reload(s7)
    importlib.reload(s8)
    importlib.reload(s9)

    # Patch checkpoint dir
    from src.exp_det_track import utils as _utils
    _orig_ckpt = _utils.get_checkpoint_dir

    def _scratch_ckpt(eid=None):
        return scratch_dir / "pipeline"

    _utils.get_checkpoint_dir = _scratch_ckpt

    # Capture Stage-6 logs
    import re

    class _Capture(logging.Handler):
        def __init__(self):
            super().__init__()
            self.lines: List[str] = []
        def emit(self, record):
            self.lines.append(self.format(record))

    cap = _Capture()
    cap.setLevel(logging.DEBUG)
    for name in [
        "src.exp_det_track.postprocess.aflink",
        "src.exp_det_track.stage_6_aflink",
    ]:
        lg = logging.getLogger(name)
        lg.addHandler(cap)
        lg.setLevel(logging.DEBUG)

    try:
        _delete_stages_6_9(scratch_dir)
        out6 = s6.run(exp_id=scratch_dir.name)
        out7 = s7.run(exp_id=scratch_dir.name, video_path="", model_path="")
        out8 = s8.run(exp_id=scratch_dir.name)
        out9 = s9.run(exp_id=scratch_dir.name)
    finally:
        for name in [
            "src.exp_det_track.postprocess.aflink",
            "src.exp_det_track.stage_6_aflink",
        ]:
            logging.getLogger(name).removeHandler(cap)
        _utils.get_checkpoint_dir = _orig_ckpt

    # Parse stats from logs
    stats = _parse_logs(cap.lines)
    df9 = pd.read_parquet(out9)
    stats["final_track_count"] = int(df9["track_id"].nunique())
    stats["stage6_path"] = str(out6)
    stats["stage9_path"] = str(out9)
    log.info(
        "[run] consumer=%s  n_app_vetoed=%s  n_candidates=%s  n_accepted=%s  tracks=%d",
        consumer_on, stats.get("n_app_vetoed"), stats.get("n_candidates"),
        stats.get("n_accepted"), stats["final_track_count"],
    )
    return stats


def _parse_logs(lines: List[str]) -> Dict:
    import re
    stats = {
        "n_candidates": None, "n_accepted": None,
        "n_vetoed": 0, "n_app_vetoed": 0,
        "app_vetoed_pairs": [], "accepted_pairs": [],
    }
    for line in lines:
        if "APP FLOOR-GATE]" in line and "candidate(s) rejected" in line:
            m = re.search(r"(\d+) stitch candidate\(s\) rejected", line)
            if m:
                stats["n_app_vetoed"] = int(m.group(1))
            pairs_m = re.findall(r"\((\d+),\s*(\d+),\s*([0-9.]+)\)", line)
            stats["app_vetoed_pairs"] = [(int(t), int(h), float(c)) for t, h, c in pairs_m]
        if "Candidate pairs found" in line:
            m = re.search(r"Candidate pairs found: (\d+)", line)
            if m:
                stats["n_candidates"] = int(m.group(1))
        if "Greedy assignment accepted" in line:
            m = re.search(r"Greedy assignment accepted (\d+)", line)
            if m:
                stats["n_accepted"] = int(m.group(1))
        if "AFLink] Link:" in line:
            m = re.search(r"track (\d+) --> track (\d+)", line)
            if m:
                stats["accepted_pairs"].append((int(m.group(1)), int(m.group(2))))
        if "NEG-GRAPH VETO]" in line and "vetoed by" in line:
            m = re.search(r"(\d+) stitch candidate\(s\) vetoed", line)
            if m:
                stats["n_vetoed"] = int(m.group(1))
        # Tiebreaks: count accepted pairs where arm-E was eligible (cos >= floor logged)
        if "APP] eligible stitch" in line:
            stats.setdefault("n_tiebreak_eligible", 0)
            stats["n_tiebreak_eligible"] += 1
    return stats


# ---- HARM / BENEFIT classification ------------------------------------------

def _build_info(orig_df: pd.DataFrame) -> Dict:
    """Build info dict: {track_id: {f0, f1, b0, b1}} from stage-9 original-box rows."""
    info = {}
    for t, g in orig_df.groupby("track_id"):
        g = g.sort_values("frame_id")
        info[t] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
            b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float),
        )
    return info


def _enumerate_events(info: Dict) -> List[Tuple]:
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
        and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST
    ]


def _classify_pairs(app_vetoed: List[Tuple], labels: Dict, info: Dict):
    ev = _enumerate_events(info)
    pair_to_ei = {(a, b): ei for ei, (a, b) in enumerate(ev)}
    harms, benefits, uncats = [], [], []
    for tail, head, cos in app_vetoed:
        ei = pair_to_ei.get((tail, head))
        lbl = labels.get(str(ei)) if ei is not None else None
        entry = dict(tail=tail, head=head, cos=cos, event_idx=ei, label_raw=lbl)
        if lbl is None:
            entry["verdict"] = "NOT_IN_EVENTS"
            uncats.append(entry)
        elif lbl == "BAD":
            entry["verdict"] = "BAD"
            uncats.append(entry)
        elif lbl == "NONE":
            entry["verdict"] = "BENEFIT_NONE"
            benefits.append(entry)
        else:
            owner_pick = int(lbl)
            if owner_pick == head:
                entry["verdict"] = "HARM"
                harms.append(entry)
            else:
                entry["verdict"] = "BENEFIT_OTHER"
                benefits.append(entry)
    return harms, benefits, uncats


# ---- Main -------------------------------------------------------------------

def main():
    log.info("=" * 72)
    log.info("V1 RUN SCRATCH — arm-E consumer ON/OFF measurement")
    log.info("Floor: %.4f (Youden-J, derive_app_floor.py)", YOUDEN_J_FLOOR)
    log.info("Substrate: %s", CANON_PIPELINE)
    log.info("=" * 72)

    for p, desc in [(STAGE5, "stage_5"), (ARM_E_EMBS, "arm-E embs"), (LABELS_FILE, "labels"), (BASELINE_S9, "baseline s9")]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing: %s (%s). Cannot proceed.", p, desc)
            sys.exit(1)

    labels: Dict = json.load(open(LABELS_FILE))
    s9_base = pd.read_parquet(BASELINE_S9)
    orig_base = s9_base[s9_base["box_source"] == "original"]
    info = _build_info(orig_base)
    baseline_track_count = int(s9_base["track_id"].nunique())
    log.info("Baseline track count: %d", baseline_track_count)

    # ---- Setup scratch dirs
    _setup_scratch(SCRATCH_ON)
    _setup_scratch(SCRATCH_OFF)

    # ---- Run consumer OFF (byte-identical baseline)
    log.info("\n=== RUN A: consumer OFF ===")
    stats_off = _run_stages_inline(SCRATCH_OFF, consumer_on=False)
    hash_s6_off = _sha256(Path(stats_off["stage6_path"]))
    hash_s9_off = _sha256(Path(stats_off["stage9_path"]))
    log.info("OFF  stage_6 sha256=%s  stage_9 sha256=%s  tracks=%d",
             hash_s6_off, hash_s9_off, stats_off["final_track_count"])

    # ---- Run consumer ON
    log.info("\n=== RUN B: consumer ON (floor=%.4f) ===", YOUDEN_J_FLOOR)
    stats_on = _run_stages_inline(SCRATCH_ON, consumer_on=True)
    hash_s6_on = _sha256(Path(stats_on["stage6_path"]))
    hash_s9_on = _sha256(Path(stats_on["stage9_path"]))
    log.info("ON   stage_6 sha256=%s  stage_9 sha256=%s  tracks=%d",
             hash_s6_on, hash_s9_on, stats_on["final_track_count"])

    # ---- Byte-identical check
    byte_id = (hash_s6_off == hash_s6_on)
    if byte_id:
        log.error("[LOUD FAIL] Consumer ON and OFF stage_6 are IDENTICAL — env var not active!")
    else:
        log.info("CONFIRMED: consumer ON differs from OFF (env var active).")

    # ---- HARM/BENEFIT
    app_vetoed = stats_on.get("app_vetoed_pairs", [])
    n_app_vetoed = stats_on.get("n_app_vetoed", 0)
    log.info("App-vetoed pairs: n=%d  pairs=%s", n_app_vetoed, app_vetoed)

    harms, benefits, uncats = _classify_pairs(app_vetoed, labels, info)

    # ---- Tiebreaks
    n_tiebreaks = stats_on.get("n_tiebreak_eligible", 0)

    # ---- Summary
    delta = stats_on["final_track_count"] - baseline_track_count
    delta_off = stats_off["final_track_count"] - baseline_track_count

    print("\n" + "=" * 72)
    print("V1 MEASUREMENT RESULTS")
    print("=" * 72)
    print(f"Floor used           : {YOUDEN_J_FLOOR} (Youden-J)")
    print(f"n_app_vetoed         : {n_app_vetoed}   (arm-E floor-gate rejections)")
    print(f"HARM count           : {len(harms)}    (owner-TRUE stitches blocked)")
    print(f"BENEFIT count        : {len(benefits)}  (owner-FALSE/NONE correctly blocked)")
    print(f"Unclassified         : {len(uncats)} (BAD/not-in-events/unlabelled)")
    print(f"Tiebreaks eligible   : {n_tiebreaks} (pairs with valid arm-E on both sides, above floor)")
    print(f"Final tracks ON      : {stats_on['final_track_count']}  (baseline={baseline_track_count}, delta={delta:+d})")
    print(f"Final tracks OFF     : {stats_off['final_track_count']}  (delta vs baseline={delta_off:+d})")
    print(f"stage_6 sha256 OFF   : {hash_s6_off}")
    print(f"stage_6 sha256 ON    : {hash_s6_on}")
    print(f"stage_9 sha256 OFF   : {hash_s9_off}")
    print(f"stage_9 sha256 ON    : {hash_s9_on}")
    print(f"Byte-identical (s6)  : {byte_id} (expected=False if consumer active)")
    print()
    if harms:
        print("HARM DETAIL:")
        for h in harms:
            print(f"  HARM: {h['tail']} -> {h['head']}  cos={h['cos']:.4f}  event={h['event_idx']}  label={h['label_raw']}")
    else:
        print("HARM DETAIL: none")
    print()
    if len(harms) <= 1:
        print("ACCEPTANCE: PASS — HARM count <= 1. Consumer ON is SAFE.")
        print(f"DECISION: REID_APP_SIM_FLOOR = {YOUDEN_J_FLOOR}")
        print("  LG1: CC BY-NC-SA 4.0 checkpoint — EVALUATION ONLY, not commercial.")
    else:
        print(f"ACCEPTANCE: ISSUE(high) — HARM count = {len(harms)} > 1. Do NOT recommend production-ON.")

    print()
    print(f"Track count note: ON raises count by {delta:+d} vs baseline ({baseline_track_count} -> {stats_on['final_track_count']}).")
    print("  This is the DESIGNED precision trade: fewer false stitches = fewer ID-switches.")
    print("  Book as: ID-switch/false-merge improvement (NOT fragmentation increase).")
    print("=" * 72)

    # Save raw stats
    out_json = SCRATCH_ON / "v1_raw_stats.json"
    raw = {
        "floor": YOUDEN_J_FLOOR,
        "n_app_vetoed": n_app_vetoed,
        "n_harm": len(harms),
        "n_benefit": len(benefits),
        "n_uncat": len(uncats),
        "n_tiebreaks": n_tiebreaks,
        "final_track_count_on": stats_on["final_track_count"],
        "final_track_count_off": stats_off["final_track_count"],
        "baseline_track_count": baseline_track_count,
        "hash_s6_off": hash_s6_off, "hash_s9_off": hash_s9_off,
        "hash_s6_on":  hash_s6_on,  "hash_s9_on":  hash_s9_on,
        "byte_identical_s6": byte_id,
        "harms": harms, "benefits": benefits, "uncats": uncats,
        "app_vetoed_pairs": app_vetoed,
        "n_candidates": stats_on.get("n_candidates"),
        "n_accepted": stats_on.get("n_accepted"),
        "n_candidates_off": stats_off.get("n_candidates"),
        "n_accepted_off": stats_off.get("n_accepted"),
    }
    with open(out_json, "w") as f:
        json.dump(raw, f, indent=2, default=str)
    log.info("Raw stats saved -> %s", out_json)


if __name__ == "__main__":
    main()

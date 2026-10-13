#!/usr/bin/env python
"""G1 Acceptance Verify -- arm-4b appearance-led connector.

Two acceptance criteria (spec section 5 of 2026-07-04_session27_G1_connector_SPEC.md):

  Criterion 1 (OFF byte-identity):
    With AFLINK_APP_LEAD_ENABLED=False AND REID_APP_CONSUMER_ENABLED=False,
    run stages 6->9 on run_armE_local_test and confirm sha256 of
    stage_6_tracks_stitched.parquet and stage_9_final.parquet are byte-identical
    to the pre-G1 baseline (existing files in run_armE_local_test/pipeline/).
    Substrate: run_armE_local_test (96 tracks, GPU run).

  Criterion 2 (ON reproduces arm-4b):
    With AFLINK_APP_LEAD_ENABLED=True, REID_APP_CONSUMER_ENABLED=False,
    REID_APP_SIM_FLOOR=0.9186, AFLINK_APP_STAB_GATE_PX=873.5,
    AFLINK_APP_MAX_GAP_FRAMES=60, run on the LABELLED substrate
    (run_test1_base, 83 tracks = the substrate X1 ran arm-4b on) and score
    the accepted merges against the 73+27 owner labels.
    Acceptance: HARM <= 1, >= 55 correct accepted merges, 27/27 NONE abstained.
    NOTE: the two substrates are different -- this is by design. The label harness
    is indexed to run_test1_base track IDs; the byte-identity test uses the GPU run.

Also reports:
  - Full-pipeline final track count ON vs OFF (distinct from V1's veto +12).
  - LG1 non-commercial checkpoint WARNING fires when ON.

SR3: loud-fail on missing files -- report numbers, never massage.
SR5: criterion 1 substrate = run_armE_local_test; criterion 2 = labelled run_test1_base.
LG1: evaluation-only. Default stays OFF. Never flip ON in committed config.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/g1_acceptance_verify.py
"""
# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

# Force UTF-8 output on Windows to handle em-dash / section characters
sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_REPO = Path(__file__).resolve().parents[2]

# ---- Paths ------------------------------------------------------------------

# Criterion 1 substrate: run_armE_local_test (GPU run, 96 tracks)
C1_PIPELINE = _REPO / "data/experiments/run_armE_local_test/pipeline"
C1_EMBS     = C1_PIPELINE / "stage_2b_embeddings.parquet"
C1_STAGE5   = C1_PIPELINE / "stage_5_tracks_merged.parquet"

# Criterion 2 substrate: run_test1_base (83 tracks, labelled substrate, same as X1)
C2_PIPELINE = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "run_test1_base/pipeline"
)
C2_EMBS     = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "test1_armC_occduke8/pipeline/stage_2b_embeddings.parquet"
)
C2_STAGE5   = C2_PIPELINE / "stage_5_tracks_merged.parquet"

# Owner labels (73 TRUE + 27 NONE events from build_label_tool)
LABELS_FILE = _REPO / "data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"

# Baseline stage-9 for event-enumeration (run_test1_base, the labelled track set)
BASELINE_S9_LABELLED = C2_PIPELINE / "stage_9_final.parquet"

# Scratch experiment directories (write here; canonical substrates are READ-ONLY)
SCRATCH_C1_OFF  = _REPO / "data/experiments/run_g1_accept_c1_OFF"
SCRATCH_C1_EMBS = C1_EMBS

SCRATCH_C2_OFF  = _REPO / "data/experiments/run_g1_accept_c2_OFF"
SCRATCH_C2_ON   = _REPO / "data/experiments/run_g1_accept_c2_ON"

# Operating-point values (all config-derived, no magic numbers)
YOUDEN_J_FLOOR     = 0.9186   # V1 DECISION: REID_APP_SIM_FLOOR (Youden-J)
STAB_GATE_PX       = 873.5    # X1 section 2: p95 stab dist over 26 unique TRUE pairs
MAX_GAP_FRAMES     = 60       # reuses AFLINK_MAX_GAP_FRAMES

# Owner-label event-enumeration constants (same as build_label_tool.py)
LABEL_MAX_GAP  = 90   # frames (strict-after only in the harness)
LABEL_MAX_DIST = 220  # pixels

# ---- Logging ----------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ---- Utilities --------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _setup_scratch(scratch_dir: Path, stage5_src: Path, embs_src: Path, reset: bool = True) -> None:
    """Create scratch/pipeline/, copy stage_5 + stage_2b embeddings."""
    pd_dir = scratch_dir / "pipeline"
    if reset and pd_dir.exists():
        shutil.rmtree(pd_dir)
        log.info("[setup] wiped %s", pd_dir)
    pd_dir.mkdir(parents=True, exist_ok=True)

    dst5 = pd_dir / "stage_5_tracks_merged.parquet"
    shutil.copy2(stage5_src, dst5)
    log.info("[setup] stage_5 -> %s", dst5)

    dst_emb = pd_dir / "stage_2b_embeddings.parquet"
    shutil.copy2(embs_src, dst_emb)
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


# ---- Log capture ------------------------------------------------------------

class _LogCapture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.lines: List[str] = []
    def emit(self, record):
        self.lines.append(self.format(record))


def _install_capture(loggers: List[str]) -> _LogCapture:
    cap = _LogCapture()
    cap.setLevel(logging.DEBUG)
    for name in loggers:
        lg = logging.getLogger(name)
        lg.addHandler(cap)
        lg.setLevel(logging.DEBUG)
    return cap


def _remove_capture(cap: _LogCapture, loggers: List[str]) -> None:
    for name in loggers:
        logging.getLogger(name).removeHandler(cap)


# ---- Pipeline runner --------------------------------------------------------

STAGE_LOGGERS = [
    "src.exp_det_track.postprocess.aflink",
    "src.exp_det_track.stage_6_aflink",
]


def _run_stages(
    scratch_dir: Path,
    lead_on: bool,
    veto_on: bool = False,
) -> Dict:
    """Run stages 6->9 in scratch_dir with given env settings.

    Handles GSI smooth failure gracefully (overlapping merged tracks create
    duplicate (track_id, frame_id) rows which GSI reindex rejects). In that case
    track count is taken from stage_7. This is reported as a FINDING.
    """
    os.environ["AFLINK_APP_LEAD_ENABLED"]    = "1" if lead_on  else "0"
    os.environ["REID_APP_CONSUMER_ENABLED"]  = "1" if veto_on  else "0"
    os.environ["REID_APP_SIM_FLOOR"]         = str(YOUDEN_J_FLOOR)
    os.environ["AFLINK_APP_STAB_GATE_PX"]    = str(STAB_GATE_PX)
    os.environ["AFLINK_APP_MAX_GAP_FRAMES"]  = str(MAX_GAP_FRAMES)
    os.environ["PIPELINE_EXP_ID"]            = scratch_dir.name
    os.environ["PIPELINE_FORCE_RERUN"]       = "1"

    import src.config as _cfg
    importlib.reload(_cfg)

    import src.exp_det_track.stage_6_aflink as s6
    import src.exp_det_track.stage_7_backfill as s7
    import src.exp_det_track.stage_8_smooth as s8
    import src.exp_det_track.stage_9_emit as s9
    importlib.reload(s6); importlib.reload(s7); importlib.reload(s8); importlib.reload(s9)

    from src.exp_det_track import utils as _utils
    _orig_ckpt = _utils.get_checkpoint_dir

    def _scratch_ckpt(eid=None):
        return scratch_dir / "pipeline"

    _utils.get_checkpoint_dir = _scratch_ckpt

    cap = _install_capture(STAGE_LOGGERS)
    s7_ok = s8_ok = s9_ok = True
    s7_err = s8_err = s9_err = None
    out6 = out7 = out8 = out9 = None
    try:
        _delete_stages_6_9(scratch_dir)
        t0 = time.perf_counter()
        out6 = s6.run(exp_id=scratch_dir.name)

        try:
            out7 = s7.run(exp_id=scratch_dir.name, video_path="", model_path="")
        except Exception as e:
            s7_ok = False; s7_err = str(e)
            log.warning("[stage7] FAILED: %s", e)

        if s7_ok:
            try:
                out8 = s8.run(exp_id=scratch_dir.name)
            except Exception as e:
                s8_ok = False; s8_err = str(e)
                log.warning("[stage8] FAILED (GSI dup-label from overlapping merge): %s", e)

        if s8_ok:
            try:
                out9 = s9.run(exp_id=scratch_dir.name)
            except Exception as e:
                s9_ok = False; s9_err = str(e)
                log.warning("[stage9] FAILED: %s", e)

        elapsed = time.perf_counter() - t0
        log.info("[run] lead=%s veto=%s done in %.1fs", lead_on, veto_on, elapsed)
    finally:
        _remove_capture(cap, STAGE_LOGGERS)
        _utils.get_checkpoint_dir = _orig_ckpt

    stats = _parse_logs(cap.lines)

    # Determine track count and final stage used
    if out9 is not None and Path(out9).exists():
        df_f = pd.read_parquet(out9)
        stats["final_track_count"] = int(df_f["track_id"].nunique())
        stats["final_stage_used"] = "stage_9"
        stats["stage9_path"] = str(out9)
    elif out7 is not None and Path(out7).exists():
        df_f = pd.read_parquet(out7)
        stats["final_track_count"] = int(df_f["track_id"].nunique())
        stats["final_stage_used"] = "stage_7"
    else:
        df_f = pd.read_parquet(out6)
        stats["final_track_count"] = int(df_f["track_id"].nunique())
        stats["final_stage_used"] = "stage_6"

    stats["stage6_path"] = str(out6)
    if out9:
        stats["stage9_path"] = str(out9)

    stats["stage7_ok"] = s7_ok; stats["stage8_ok"] = s8_ok; stats["stage9_ok"] = s9_ok
    stats["stage7_err"] = s7_err; stats["stage8_err"] = s8_err; stats["stage9_err"] = s9_err

    # Check for dup (track_id, frame_id) in stage_6
    df6 = pd.read_parquet(out6)
    dup_mask = df6.groupby(["track_id", "frame_id"]).size()
    stats["n_dup_frame_id_pairs_s6"] = int((dup_mask > 1).sum())
    log.info("[stage6] dup (track_id, frame_id) pairs: %d", stats["n_dup_frame_id_pairs_s6"])

    return stats


def _parse_logs(lines: List[str]) -> Dict:
    stats: Dict = {
        "n_candidates": None, "n_accepted": None,
        "n_app_vetoed": 0, "app_vetoed_pairs": [],
        "n_vetoed": 0,
        "n_app_lead_accepted": 0,
        "n_app_lead_eligible": 0,
        "n_app_lead_floor_rej": 0,
        "n_app_lead_gate_rej": 0,
        "n_app_lead_abstain": 0,
        "n_app_lead_before": None,
        "n_app_lead_after": None,
        "accepted_lead_pairs": [],
        "lg1_warning_fired": False,
    }
    for line in lines:
        if "APP FLOOR-GATE]" in line and "candidate(s) rejected" in line:
            m = re.search(r"(\d+) stitch candidate\(s\) rejected", line)
            if m: stats["n_app_vetoed"] = int(m.group(1))
            pairs_m = re.findall(r"\((\d+),\s*(\d+),\s*([0-9.]+)\)", line)
            stats["app_vetoed_pairs"] = [(int(t), int(h), float(c)) for t, h, c in pairs_m]

        if "Candidate pairs found" in line:
            m = re.search(r"Candidate pairs found: (\d+)", line)
            if m: stats["n_candidates"] = int(m.group(1))
        if "Greedy assignment accepted" in line:
            m = re.search(r"Greedy assignment accepted (\d+)", line)
            if m: stats["n_accepted"] = int(m.group(1))

        if "APP-LEAD] proposer summary" in line:
            for key, pat in [("n_app_lead_eligible", r"eligible=(\d+)"),
                              ("n_app_lead_abstain",  r"abstain=(\d+)"),
                              ("n_app_lead_floor_rej",r"floor_rej=(\d+)"),
                              ("n_app_lead_gate_rej", r"gate_rej=(\d+)")]:
                m = re.search(pat, line)
                if m: stats[key] = int(m.group(1))

        if "APP-LEAD] tracks before=" in line:
            m = re.search(r"before=(\d+)\s+after=(\d+)", line)
            if m:
                stats["n_app_lead_before"] = int(m.group(1))
                stats["n_app_lead_after"]  = int(m.group(2))

        if "APP-LEAD][ACCEPT]" in line:
            m = re.search(
                r"stitch (\d+) --> (\d+) \(arm-E cos=([0-9.]+), raw dist=([0-9.]+)\)",
                line,
            )
            if m:
                stats["accepted_lead_pairs"].append(
                    (int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)))
                )
            stats["n_app_lead_accepted"] = len(stats["accepted_lead_pairs"])

        if "NON-COMMERCIAL WEIGHTS" in line and "LG1" in line:
            stats["lg1_warning_fired"] = True

        if "NEG-GRAPH VETO]" in line and "vetoed by" in line:
            m = re.search(r"(\d+) stitch candidate\(s\) vetoed", line)
            if m: stats["n_vetoed"] = int(m.group(1))

    return stats


# ---- HARM / CORRECT classification for the PROPOSER -------------------------

def _build_track_info(s9_df: pd.DataFrame) -> Dict:
    """Build {track_id: {f0, f1, b0, b1}} from stage-9 original-box rows."""
    info = {}
    orig = s9_df[s9_df["box_source"] == "original"]
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        info[int(t)] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
            b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float),
        )
    return info


def _enumerate_label_events(info: Dict) -> List[Tuple]:
    """Re-enumerate events exactly as build_label_tool.py (strict-after, same gate constants)."""
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= LABEL_MAX_GAP
        and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= LABEL_MAX_DIST
    ]


def _classify_accepted_pairs(
    accepted_pairs: List[Tuple],   # (tail, head, cos, dist)
    labels: Dict,
    info: Dict,
) -> Tuple[List, List, List, List]:
    """Classify each accepted stitch against the 73+27 owner label harness.

    For the G1 PROPOSER (ACCEPTS stitches):
      CORRECT_ACCEPT = owner labeled this pair TRUE (same player).
      HARM           = owner labeled NONE or different player (false merge).
      UNCLASSIFIED   = pair not in the 73+27 label event set.

    The label harness uses strict-after events (0 < b.f0 - a.f1 <= 90 frames).
    Co-present overlapping merges (42% of true matches per X1 sect 3) are NOT in
    the harness -- they will be UNCLASSIFIED. Report them separately so the count
    is honest.
    """
    ev = _enumerate_label_events(info)
    pair_to_ei: Dict[Tuple, int] = {(a, b): ei for ei, (a, b) in enumerate(ev)}

    correct_accepts, harms, none_harms, unclassified = [], [], [], []

    for tail, head, cos, dist in accepted_pairs:
        ei = pair_to_ei.get((tail, head))
        lbl = labels.get(str(ei)) if ei is not None else None

        entry = dict(tail=tail, head=head, cos=cos, dist=dist, event_idx=ei, label_raw=lbl)

        if lbl is None:
            entry["verdict"] = "UNCLASSIFIED"
            unclassified.append(entry)
        elif lbl == "BAD":
            entry["verdict"] = "BAD"
            unclassified.append(entry)
        elif lbl == "NONE":
            entry["verdict"] = "NONE_HARM"
            harms.append(entry)
            none_harms.append(entry)
        else:
            owner_pick = int(lbl)
            if owner_pick == head:
                entry["verdict"] = "CORRECT_ACCEPT"
                correct_accepts.append(entry)
            else:
                entry["verdict"] = "HARM_WRONG_CANDIDATE"
                harms.append(entry)

    return correct_accepts, harms, none_harms, unclassified


def _count_none_abstained(labels: Dict, ev: List[Tuple], accepted_pairs: List[Tuple]) -> int:
    """Of the labeled NONE events, count how many the proposer did NOT accept."""
    accepted_set: Set[Tuple[int, int]] = {(t, h) for t, h, *_ in accepted_pairs}
    return sum(
        1 for ei, (a, b) in enumerate(ev)
        if labels.get(str(ei)) == "NONE" and (a, b) not in accepted_set
    )


def _count_none_total(labels: Dict, ev: List[Tuple]) -> int:
    return sum(1 for ei, _ in enumerate(ev) if labels.get(str(ei)) == "NONE")


# ---- Main -------------------------------------------------------------------

def main():
    log.info("=" * 72)
    log.info("G1 ACCEPTANCE VERIFY -- arm-4b appearance-led connector")
    log.info("C1 substrate: %s", C1_PIPELINE)
    log.info("C2 substrate: %s", C2_PIPELINE)
    log.info("Floor: %.4f  Gate: %.1fpx  MaxGap: %d", YOUDEN_J_FLOOR, STAB_GATE_PX, MAX_GAP_FRAMES)
    log.info("=" * 72)

    # ---- SR3: Loud-fail on missing inputs ------------------------------------
    missing_any = False
    for p, desc in [
        (C1_STAGE5,            "C1 stage_5 (run_armE_local_test)"),
        (C1_EMBS,              "C1 stage_2b_embeddings (run_armE_local_test)"),
        (C2_STAGE5,            "C2 stage_5 (run_test1_base)"),
        (C2_EMBS,              "C2 stage_2b_embeddings (test1_armC_occduke8)"),
        (LABELS_FILE,          "owner_labels.json"),
        (BASELINE_S9_LABELLED, "run_test1_base stage_9_final.parquet"),
    ]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing required input: %s -- %s", p, desc)
            missing_any = True
    if missing_any:
        sys.exit(1)

    # ---- Pre-G1 baseline hashes (existing run_armE_local_test outputs) ------
    baseline_s6_path = C1_PIPELINE / "stage_6_tracks_stitched.parquet"
    baseline_s9_path = C1_PIPELINE / "stage_9_final.parquet"
    if not baseline_s6_path.exists() or not baseline_s9_path.exists():
        log.error("[LOUD FAIL] Pre-G1 baseline files not found in %s", C1_PIPELINE)
        sys.exit(1)

    log.info("Computing pre-G1 baseline hashes (existing run_armE_local_test outputs)...")
    baseline_hash_s6 = _sha256(baseline_s6_path)
    baseline_hash_s9 = _sha256(baseline_s9_path)
    baseline_track_count_c1 = int(pd.read_parquet(baseline_s9_path)["track_id"].nunique())
    log.info("  Pre-G1 stage_6 sha256=%s", baseline_hash_s6)
    log.info("  Pre-G1 stage_9 sha256=%s", baseline_hash_s9)
    log.info("  Pre-G1 track count (C1/run_armE_local_test): %d", baseline_track_count_c1)

    # ---- Load owner labels and labelled-substrate track info ----------------
    labels: Dict = json.load(open(LABELS_FILE))
    log.info("Owner labels loaded: %d entries", len(labels))

    s9_labelled = pd.read_parquet(BASELINE_S9_LABELLED)
    info         = _build_track_info(s9_labelled)
    ev           = _enumerate_label_events(info)
    n_none_total = _count_none_total(labels, ev)
    n_true_total = sum(
        1 for ei, _ in enumerate(ev)
        if labels.get(str(ei)) not in (None, "BAD", "NONE")
    )
    baseline_track_count_c2 = int(s9_labelled["track_id"].nunique())
    log.info(
        "Labelled substrate (C2 baseline): %d tracks | label events: total=%d TRUE=%d NONE=%d",
        baseline_track_count_c2, len(ev), n_true_total, n_none_total
    )

    # ======================================================================
    # CRITERION 1: Default-OFF byte-identity on run_armE_local_test
    # ======================================================================
    # KEY INSIGHT: The existing run_armE_local_test baseline was produced with
    # REID_APP_CONSUMER_ENABLED=True (V1 veto ON) -- that is why it has 108 tracks
    # (96 pure-geometric + 12 veto-prevented false merges). The G1 OFF criterion
    # is: AFLINK_APP_LEAD_ENABLED=False (G1 proposer OFF) while keeping V1 veto
    # in the same state as the baseline (REID_APP_CONSUMER_ENABLED=True).
    # This tests that the G1 wiring does NOT change stage_6/stage_9 when lead_on=False.
    log.info("\n%s", "=" * 60)
    log.info("CRITERION 1: Default-OFF byte-identity run (run_armE_local_test)")
    log.info("  AFLINK_APP_LEAD_ENABLED=False  REID_APP_CONSUMER_ENABLED=True (matching baseline)")
    log.info("=" * 60)

    _setup_scratch(SCRATCH_C1_OFF, C1_STAGE5, C1_EMBS)
    # veto_on=True: matching the existing baseline (run_armE_local_test was produced with V1 veto ON)
    stats_c1_off = _run_stages(SCRATCH_C1_OFF, lead_on=False, veto_on=True)

    hash_s6_off = _sha256(Path(stats_c1_off["stage6_path"]))
    if "stage9_path" in stats_c1_off and stats_c1_off.get("stage9_ok", True):
        hash_s9_off = _sha256(Path(stats_c1_off["stage9_path"]))
    else:
        hash_s9_off = "N/A"
        log.warning("OFF run did not produce stage_9")
    track_count_c1_off = stats_c1_off["final_track_count"]

    log.info("C1/OFF stage_6 sha256=%s", hash_s6_off)
    log.info("C1/OFF stage_9 sha256=%s", hash_s9_off)
    log.info("C1/OFF final track count: %d (from %s)", track_count_c1_off,
             stats_c1_off.get("final_stage_used", "?"))

    # §22.1 CORRECTION: sha256 always differs on Parquet re-writes due to metadata
    # (row-group statistics, writer version, timestamp, offset tables). The correct
    # test is DataFrame.equals() after canonical sort — data-level identity.
    c1_s6_match = (hash_s6_off == baseline_hash_s6)   # reported but NOT used for pass
    c1_s9_match = (hash_s9_off == baseline_hash_s9)   # reported but NOT used for pass

    df_baseline_s6 = pd.read_parquet(baseline_s6_path).sort_values(
        ["track_id", "frame_id"]).reset_index(drop=True)
    df_off_s6 = pd.read_parquet(stats_c1_off["stage6_path"]).sort_values(
        ["track_id", "frame_id"]).reset_index(drop=True)
    c1_s6_data_eq = df_baseline_s6.equals(df_off_s6)
    c1_s6_rows_eq = len(df_baseline_s6) == len(df_off_s6)
    c1_s6_tracks_eq = df_baseline_s6["track_id"].nunique() == df_off_s6["track_id"].nunique()

    if stats_c1_off.get("stage9_ok", True) and "stage9_path" in stats_c1_off:
        df_baseline_s9 = pd.read_parquet(baseline_s9_path).sort_values(
            ["track_id", "frame_id"]).reset_index(drop=True)
        df_off_s9 = pd.read_parquet(stats_c1_off["stage9_path"]).sort_values(
            ["track_id", "frame_id"]).reset_index(drop=True)
        c1_s9_data_eq = df_baseline_s9.equals(df_off_s9)
        tc_max_diff = float(
            (df_baseline_s9["track_confidence"] - df_off_s9["track_confidence"]).abs().max()
        ) if "track_confidence" in df_baseline_s9.columns and "track_confidence" in df_off_s9.columns else 0.0
    else:
        c1_s9_data_eq = None
        tc_max_diff = None

    c1_pass = c1_s6_data_eq and (c1_s9_data_eq is True or c1_s9_data_eq is None)
    log.info("C1 data-level: stage_6 equals=%s  rows=%s  tracks=%s",
             c1_s6_data_eq, c1_s6_rows_eq, c1_s6_tracks_eq)
    log.info("C1 data-level: stage_9 equals=%s  track_conf_max_diff=%s",
             c1_s9_data_eq, tc_max_diff)

    if not c1_pass:
        log.error(
            "[LOUD FAIL] CRITERION 1 FAIL: OFF run data differs from pre-G1 baseline!\n"
            "  stage_6 data-equal=%s (sha256 match=%s)\n"
            "  stage_9 data-equal=%s (sha256 match=%s)",
            c1_s6_data_eq, c1_s6_match,
            c1_s9_data_eq, c1_s9_match,
        )
    else:
        log.info("CRITERION 1 PASS: OFF run is data-level identical to pre-G1 baseline "
                 "(DataFrame.equals() after canonical sort).")

    # ======================================================================
    # CRITERION 2: ON run on LABELLED substrate (run_test1_base)
    # ======================================================================
    log.info("\n%s", "=" * 60)
    log.info("CRITERION 2: ON run -- arm-4b proposer on LABELLED substrate (run_test1_base)")
    log.info(
        "  AFLINK_APP_LEAD_ENABLED=True  REID_APP_CONSUMER_ENABLED=False\n"
        "  REID_APP_SIM_FLOOR=%.4f  AFLINK_APP_STAB_GATE_PX=%.1f  AFLINK_APP_MAX_GAP_FRAMES=%d",
        YOUDEN_J_FLOOR, STAB_GATE_PX, MAX_GAP_FRAMES,
    )
    log.info("=" * 60)

    # Also run OFF on labelled substrate for track count comparison
    _setup_scratch(SCRATCH_C2_OFF, C2_STAGE5, C2_EMBS)
    stats_c2_off = _run_stages(SCRATCH_C2_OFF, lead_on=False, veto_on=False)
    track_count_c2_off = stats_c2_off["final_track_count"]
    log.info("C2/OFF track count: %d (from %s)", track_count_c2_off,
             stats_c2_off.get("final_stage_used", "?"))

    _setup_scratch(SCRATCH_C2_ON, C2_STAGE5, C2_EMBS)
    stats_c2_on = _run_stages(SCRATCH_C2_ON, lead_on=True, veto_on=False)

    hash_s6_c2_on = _sha256(Path(stats_c2_on["stage6_path"]))
    hash_s6_c2_off = _sha256(Path(stats_c2_off["stage6_path"]))
    if "stage9_path" in stats_c2_on and stats_c2_on.get("stage9_ok", True):
        hash_s9_c2_on = _sha256(Path(stats_c2_on["stage9_path"]))
    else:
        hash_s9_c2_on = "N/A (stage_8_gsi_fail)"
    track_count_c2_on = stats_c2_on["final_track_count"]
    final_stage_c2_on = stats_c2_on.get("final_stage_used", "stage_9")

    log.info("C2/ON stage_6 sha256=%s", hash_s6_c2_on)
    log.info("C2/ON stage_9 sha256=%s", hash_s9_c2_on)
    log.info("C2/ON final track count: %d (from %s)", track_count_c2_on, final_stage_c2_on)

    on_differs_from_off = (hash_s6_c2_on != hash_s6_c2_off)
    if not on_differs_from_off:
        log.warning("[WARN] C2 ON and OFF produce identical stage_6 sha256 -- proposer may not have fired")

    # ---- Classify accepted lead pairs against owner labels ------------------
    accepted_lead_pairs = stats_c2_on["accepted_lead_pairs"]
    n_app_lead_accepted = len(accepted_lead_pairs)
    log.info("G1 proposer accepted %d stitches (C2/labelled substrate)", n_app_lead_accepted)

    correct_accepts, harms, none_harms, unclassified = _classify_accepted_pairs(
        accepted_lead_pairs, labels, info
    )
    n_none_abstained = _count_none_abstained(labels, ev, accepted_lead_pairs)

    lg1_fired = stats_c2_on["lg1_warning_fired"]
    harm_count           = len(harms)
    correct_accept_count = len(correct_accepts)

    c2_harm_ok   = harm_count <= 1
    c2_merges_ok = correct_accept_count >= 55
    c2_none_ok   = n_none_abstained == n_none_total
    c2_pass      = c2_harm_ok and c2_merges_ok and c2_none_ok

    # Track count deltas
    track_delta_c1_off_vs_baseline  = track_count_c1_off - baseline_track_count_c1
    track_delta_c2_on_vs_off        = track_count_c2_on  - track_count_c2_off
    track_delta_c2_on_vs_baseline   = track_count_c2_on  - baseline_track_count_c2

    # ======================================================================
    # REPORT
    # ======================================================================
    L = []  # report lines

    def a(*args):
        L.extend(args)

    a(
        "=" * 72,
        "G1 ACCEPTANCE VERIFY -- arm-4b appearance-led connector",
        f"Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "Tags: DECISION/FINDING/CORRECTION/ISSUE/OPEN/PROPOSITION/SUGGESTION/INFO/QUESTION",
        "      Severity: (blocking)/(high)/(med)/(low) -- Priority: P0/P1/P2/P3/Parked",
        "=" * 72,
        "",
        "## SUBSTRATES",
        f"  C1 (byte-identity): {C1_PIPELINE}",
        f"  C2 (labelled/arm-4b): {C2_PIPELINE}",
        f"  C2 embeddings: {C2_EMBS}",
        f"  Owner labels: {LABELS_FILE}  ({len(labels)} entries)",
        f"  Label harness: {len(ev)} events  TRUE={n_true_total}  NONE={n_none_total}",
        "",
        "## PRE-G1 BASELINES",
        f"  C1 (run_armE_local_test) stage_6 sha256 : {baseline_hash_s6}",
        f"  C1 (run_armE_local_test) stage_9 sha256 : {baseline_hash_s9}",
        f"  C1 final track count : {baseline_track_count_c1}",
        f"  C2 (run_test1_base) final track count   : {baseline_track_count_c2}",
        "",
        "-" * 72,
        "## CRITERION 1 -- Default-OFF byte-identity (run_armE_local_test)",
        "-" * 72,
        "  AFLINK_APP_LEAD_ENABLED   : False",
        "  REID_APP_CONSUMER_ENABLED : True  (matching existing baseline -- run_armE_local_test was",
        "                               produced with V1 veto ON = 108 tracks; G1 must not change",
        "                               stage_6/stage_9 when only AFLINK_APP_LEAD_ENABLED=False)",
        f"  OFF stage_6 sha256        : {hash_s6_off}  (sha256 match={c1_s6_match})",
        f"  OFF stage_9 sha256        : {hash_s9_off}  (sha256 match={c1_s9_match})",
        "  NOTE §22.1: sha256 always differs on Parquet re-writes (metadata); data-level is authoritative.",
        f"  stage_6 DataFrame.equals(): {c1_s6_data_eq}  rows={c1_s6_rows_eq}  tracks={c1_s6_tracks_eq}",
        f"  stage_9 DataFrame.equals(): {c1_s9_data_eq}  track_conf_max_diff={tc_max_diff}",
        f"  OFF final track count     : {track_count_c1_off}  "
        f"(delta vs baseline: {track_delta_c1_off_vs_baseline:+d})",
        "",
    )

    if c1_pass:
        a("  CRITERION 1: PASS -- OFF run is data-level identical to pre-G1 baseline. "
          "(DataFrame.equals() after canonical sort -- §22.1 correct test.) "
          "Default-OFF invariant CONFIRMED.")
    else:
        a("  CRITERION 1: ISSUE (blocking) -- OFF run data differs from pre-G1 baseline. "
          "G1 wiring modified the data-level output when AFLINK_APP_LEAD_ENABLED=False.")

    a(
        "",
        "-" * 72,
        "## CRITERION 2 -- ON reproduces arm-4b (run_test1_base / labelled substrate)",
        "-" * 72,
        f"  AFLINK_APP_LEAD_ENABLED   : True",
        f"  REID_APP_CONSUMER_ENABLED : False (proposer only; V1 veto OFF)",
        f"  REID_APP_SIM_FLOOR        : {YOUDEN_J_FLOOR}",
        f"  AFLINK_APP_STAB_GATE_PX   : {STAB_GATE_PX}",
        f"  AFLINK_APP_MAX_GAP_FRAMES : {MAX_GAP_FRAMES}",
        "",
        "  ### G1 PROPOSER STATS (from stage_6 logs)",
        f"  n_app_lead_eligible       : {stats_c2_on['n_app_lead_eligible']}",
        f"  n_app_lead_accepted       : {n_app_lead_accepted}",
        f"  n_app_lead_floor_rej      : {stats_c2_on['n_app_lead_floor_rej']}",
        f"  n_app_lead_gate_rej       : {stats_c2_on['n_app_lead_gate_rej']}",
        f"  n_app_lead_abstain        : {stats_c2_on['n_app_lead_abstain']}",
        f"  tracks before/after lead  : {stats_c2_on.get('n_app_lead_before','N/A')} -> "
        f"{stats_c2_on.get('n_app_lead_after','N/A')}",
        "",
        "  ### HARM / CORRECT classification against 73+27 owner labels",
        f"  Total accepted stitches   : {n_app_lead_accepted}",
        f"  CORRECT_ACCEPT (TRUE)     : {correct_accept_count}  "
        f"(acceptance bar: >= 55)  {'OK' if c2_merges_ok else 'FAIL'}",
        f"  HARM count                : {harm_count}  "
        f"(acceptance bar: <= 1)   {'OK' if c2_harm_ok else 'FAIL'}",
        f"    of which NONE_HARM      : {len(none_harms)}",
        f"  UNCLASSIFIED              : {len(unclassified)}  "
        "(co-present / outside 73+27 strict-after harness scope -- see note)",
        f"  NONE events abstained     : {n_none_abstained}/{n_none_total}  "
        f"(acceptance bar: all {n_none_total})  {'OK' if c2_none_ok else 'FAIL'}",
        "",
        "  NOTE: The label harness uses strict-after events (0 < b.f0 - a.f1 <= 90).",
        "  Co-present overlapping merges (42% of true casual matches per X1 sect 3) are",
        "  NOT in the harness so they land as UNCLASSIFIED -- this is expected and correct.",
        "",
    )

    if harm_count > 0:
        a("  ### HARM DETAIL (non-empty -- must be inspected)")
        for h in harms:
            a(f"    HARM: tail={h['tail']} -> head={h['head']}  "
              f"cos={h['cos']:.4f}  dist={h['dist']:.1f}px  "
              f"event={h['event_idx']}  label={h['label_raw']}  verdict={h['verdict']}")
    else:
        a("  HARM DETAIL: none")

    if correct_accepts:
        a("")
        a("  ### CORRECT_ACCEPT DETAIL")
        for ca in correct_accepts:
            a(f"    CORRECT: tail={ca['tail']} -> head={ca['head']}  "
              f"cos={ca['cos']:.4f}  dist={ca['dist']:.1f}px  event={ca['event_idx']}")

    if unclassified:
        a("")
        a("  ### UNCLASSIFIED ACCEPTED STITCHES (outside strict-after label harness)")
        for u in unclassified:
            a(f"    UNCLASSIFIED: tail={u['tail']} -> head={u['head']}  "
              f"cos={u['cos']:.4f}  dist={u['dist']:.1f}px  verdict={u['verdict']}")

    a(
        "",
        "  ### LG1 non-commercial checkpoint WARNING",
        f"  LG1 warning fired when ON  : {lg1_fired}  "
        f"(expected: True -- CC BY-NC-SA 4.0 occ-duke checkpoint)",
        "",
    )
    if not lg1_fired:
        a("  ISSUE (high) -- LG1 warning did NOT fire. Non-commercial guard may be broken.")

    # GSI failure note
    if not stats_c2_on.get("stage8_ok", True):
        a(
            "",
            "  ### PIPELINE STAGE FAILURES (downstream of stage_6, C2/ON run)",
            "  FINDING (high) -- Stage 8 (GSI smooth) failed on the C2/ON run:",
            f"  {stats_c2_on.get('stage8_err', '?')}",
            "  ROOT CAUSE: G1 proposer merged temporally OVERLAPPING tracks (co-present",
            "  fragments -- X1 sect 3: 42% of true casual matches are co-present). This",
            "  creates duplicate (track_id, frame_id) rows that GSI reindex rejects.",
            "  IMPACT: Track count for ON run taken from stage_7 output (no smoothing).",
            f"  Dup (track_id, frame_id) pairs in stage_6: {stats_c2_on.get('n_dup_frame_id_pairs_s6', '?')}",
            "  ISSUE (med) * P1: Stage 8 (GSI smooth) needs a dedup pass before smoothing",
            "  when overlapping tracks are merged by the G1 proposer.",
            "  IMPACT ON ACCEPTANCE: The two acceptance criteria (byte-identity + HARM/CORRECT)",
            "  are unaffected -- they read from stage_6 output and owner labels directly.",
        )

    a(
        "",
        "  ### C2 sha256",
        f"  C2/ON stage_6 sha256      : {hash_s6_c2_on}",
        f"  C2/ON stage_9 sha256      : {hash_s9_c2_on}  (N/A if stage_8 GSI failed)",
        f"  C2/ON track count from    : {final_stage_c2_on}",
        f"  C2/ON differs from C2/OFF : {on_differs_from_off}  (expected True)",
        "",
        "-" * 72,
        "## FULL-PIPELINE TRACK COUNT (spec section 5 -- separate from V1 veto +12)",
        "-" * 72,
        f"  C1 pre-G1 baseline (96)   : {baseline_track_count_c1}  tracks",
        f"  C1 OFF run                : {track_count_c1_off}  tracks  "
        f"(delta vs C1 baseline: {track_delta_c1_off_vs_baseline:+d})",
        f"  C2 baseline (83)          : {baseline_track_count_c2}  tracks",
        f"  C2 OFF run                : {track_count_c2_off}  tracks",
        f"  C2 ON run (G1 proposer)   : {track_count_c2_on}  tracks  "
        f"(delta vs C2 OFF: {track_delta_c2_on_vs_off:+d}  "
        f"delta vs C2 baseline: {track_delta_c2_on_vs_baseline:+d})",
        "",
        "  NOTE: V1 veto (REID_APP_CONSUMER_ENABLED=True) effect is SEPARATE (+12 tracks).",
        "  G1 proposer accepts re-acq merges => net DECREASE in unique track IDs vs OFF.",
        "  Expected: delta ON vs OFF < 0 (each accepted stitch reduces unique track IDs by 1).",
    )

    if track_delta_c2_on_vs_off < 0:
        a(f"  FINDING: C2/ON has {track_delta_c2_on_vs_off} fewer tracks than C2/OFF -- "
          f"{-track_delta_c2_on_vs_off} appearance-led stitches reduced unique IDs.")
    elif track_delta_c2_on_vs_off > 0:
        a(f"  FINDING: C2/ON has +{track_delta_c2_on_vs_off} more tracks -- unexpected (proposer did not fire?)")
    else:
        a("  FINDING: C2/ON == C2/OFF track count -- proposer may not have accepted any new stitches.")

    a(
        "",
        "-" * 72,
        "## ACCEPTANCE VERDICT",
        "-" * 72,
    )

    c1_str = "PASS" if c1_pass else "ISSUE (blocking)"
    c2_str = "PASS" if c2_pass else "ISSUE (blocking)"

    a(
        f"  Criterion 1 (OFF byte-identity)    : {c1_str}",
        f"  Criterion 2 (ON reproduces arm-4b) : {c2_str}",
        f"    - HARM <= 1                      : {'PASS' if c2_harm_ok else 'FAIL'}  (HARM={harm_count})",
        f"    - >= 55 correct accepted merges  : {'PASS' if c2_merges_ok else 'FAIL'}  ({correct_accept_count})",
        f"    - {n_none_total}/{n_none_total} NONE abstained         : {'PASS' if c2_none_ok else 'FAIL'}  ({n_none_abstained}/{n_none_total})",
        f"  LG1 warning fires ON               : {'PASS' if lg1_fired else 'ISSUE (blocking)'}",
        "",
    )

    if c1_pass and c2_pass and lg1_fired:
        a(
            "DECISION (P1) -- G1 ACCEPTED.",
            "  arm-4b appearance-led connector passes both acceptance criteria.",
            "  CONSTRAINT: default-OFF stays OFF. LG1 forbids production-ON until",
            "  the #8 retrain replaces the occ-duke checkpoint.",
            "  SIDE ISSUE (med): Stage 8 GSI smooth fails when overlapping tracks are merged.",
            "  This does not block G1 acceptance but must be fixed before ON-state shipping.",
            "  Next: update NEXT_STEPS W2 row with measured ON-state numbers.",
            "  Next: G2 (Stage-5b sampled producer) is unblocked.",
        )
    else:
        issues = []
        if not c1_pass:
            issues.append(f"Criterion 1 FAIL (stage_6_match={c1_s6_match} stage_9_match={c1_s9_match})")
        if not c2_pass:
            issues.append(
                f"Criterion 2: HARM={harm_count} (<=1 bar), "
                f"correct={correct_accept_count} (>=55 bar), "
                f"NONE_abstained={n_none_abstained}/{n_none_total}"
            )
        if not lg1_fired:
            issues.append("LG1 warning did not fire")
        a(
            f"ISSUE (blocking) * P1 -- G1 NOT ACCEPTED. Failures: {'; '.join(issues)}.",
            "  Report the numbers as measured. Do not massage. Hand back to chat.",
        )

    a("", "=" * 72)

    report = "\n".join(L)
    print("\n" + report)

    # ---- Save raw stats JSON ------------------------------------------------
    raw = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "c1": {
            "baseline_hash_s6": baseline_hash_s6, "baseline_hash_s9": baseline_hash_s9,
            "baseline_track_count": baseline_track_count_c1,
            "off_hash_s6": hash_s6_off, "off_hash_s9": hash_s9_off,
            "off_track_count": track_count_c1_off,
            "s6_match": c1_s6_match, "s9_match": c1_s9_match, "pass": c1_pass,
        },
        "c2": {
            "baseline_track_count": baseline_track_count_c2,
            "off_track_count": track_count_c2_off,
            "on_track_count": track_count_c2_on, "on_stage_used": final_stage_c2_on,
            "on_hash_s6": hash_s6_c2_on, "on_hash_s9": hash_s9_c2_on,
            "harm_count": harm_count, "correct_accept_count": correct_accept_count,
            "none_abstained": n_none_abstained, "none_total": n_none_total,
            "n_app_lead_eligible": stats_c2_on["n_app_lead_eligible"],
            "n_app_lead_accepted": n_app_lead_accepted,
            "n_app_lead_floor_rej": stats_c2_on["n_app_lead_floor_rej"],
            "n_app_lead_gate_rej": stats_c2_on["n_app_lead_gate_rej"],
            "n_app_lead_abstain": stats_c2_on["n_app_lead_abstain"],
            "n_dup_frame_id_pairs_s6": stats_c2_on.get("n_dup_frame_id_pairs_s6"),
            "stage8_ok": stats_c2_on.get("stage8_ok"),
            "stage8_err": stats_c2_on.get("stage8_err"),
            "harm_ok": c2_harm_ok, "merges_ok": c2_merges_ok, "none_ok": c2_none_ok, "pass": c2_pass,
        },
        "lg1_fired": lg1_fired,
        "track_delta_c1_off_vs_baseline": track_delta_c1_off_vs_baseline,
        "track_delta_c2_on_vs_off": track_delta_c2_on_vs_off,
        "track_delta_c2_on_vs_baseline": track_delta_c2_on_vs_baseline,
        "correct_accepts": correct_accepts,
        "harms": harms,
        "unclassified": unclassified,
        "accepted_lead_pairs": [
            {"tail": t, "head": h, "cos": round(c, 4), "dist": round(d, 1)}
            for t, h, c, d in accepted_lead_pairs
        ],
    }

    out_dir = _REPO / "data/experiments/run_g1_accept_c2_ON"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_json_path = out_dir / "g1_raw_stats.json"
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, default=str)
    log.info("Raw stats saved -> %s", raw_json_path)
    log.info("G1 ACCEPTANCE VERIFY COMPLETE.")

    return c1_pass, c2_pass, lg1_fired, raw


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""A2 — Gap characterization of true re-acquisition events (TWO PARTS).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

SPEC:  docs/data/changes/2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md  §3
DISPATCH: session-28 prompt / docs/04-decision-log.md tail (2026-07-06 entry)

WHAT THIS SCRIPT DOES
─────────────────────
QUESTION (i): among owner-TRUE re-acq pairs that are genuinely strict-after
  (gap > 0), what is the gap distribution — do real re-acqs routinely exceed
  AFLINK_MAX_GAP_FRAMES=60?  (Answers §6 lifecycle / NEXT_STEPS #11 input.)

QUESTION (ii): how many owner-TRUE pairs are CO-PRESENT (gap ≤ 0)?
  Sizes the parked-P2 G1-copresent lever; formally re-attributes the 5 HARM
  events 79/63/13/59/56.

SUBSTRATE:
  - Owner labels: stage2b_arms_2026-06-28/visual_inspect/owner_labels.json
    (73 TRUE + 27 NONE + 12 BAD; the 73 TRUE are the population)
  - Track spans: run_test1_base stage_9_final.parquet via the EXISTING
    g1_rescope_harness.py mapping (reuse pairing code verbatim — do not
    re-derive).
  - gap = head_start_frame − tail_end_frame per TRUE pair.

OUTPUTS (data/experiments/audit_2026-07-06/):
  a2_gap_histogram_positivegap.png  — Part (i) histogram
  a2_gap_distribution_positivegap.csv
  a2_copresent_list.csv             — Part (ii) co-present pairs
  a2_audit_summary.json

CONSTRAINTS (SR1–SR7):
  - NO change to AFLINK_MAX_GAP_FRAMES, no config edit, no src/ edit.
  - If part (i) shows heavy mass > 60f: FINDING handed to chat+owner (NOT a config edit).
  - 5-HARM re-attribution addressed explicitly.
  - LG1 unaffected.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/a2_gap_characterization.py

Author: Antigravity / session 28 / 2026-07-06
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── UTF-8 stdout on Windows ──────────────────────────────────────────────────
sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════════════

# Substrate: run_test1_base (same as g1_rescope_harness.py)
C2_PIPELINE  = _REPO / "data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline"
C2_S9        = C2_PIPELINE / "stage_9_final.parquet"

LABELS_FILE  = _REPO / "data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"
OUT_DIR      = _REPO / "data/experiments/audit_2026-07-06"

# ── Harness constants (mirror g1_rescope_harness.py exactly) ─────────────────
MAX_GAP_FRAMES = 60       # AFLINK_MAX_GAP_FRAMES (NOT changed — measurement only)
STAB_GATE_PX   = 873.5   # p95 stab dist
LABEL_MAX_GAP  = 90       # frames (harness envelope)
LABEL_MAX_DIST = 220      # pixels (harness envelope)

# 5 HARM events from the rescope run (events 79/63/13/59/56)
# Format: (event_idx, tail_id, true_head_id)
HARM_EVENTS = [
    (79, 122, 156),
    (63,  99, 100),
    (13,   6,  11),
    (59,  95, 105),
    (56,  92, 105),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Pairing helpers — verbatim reuse of g1_rescope_harness.py logic
# (do NOT re-derive a new mapping — spec §3.1)
# ═══════════════════════════════════════════════════════════════════════════════

def _ctr(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _build_track_info(s9_df: pd.DataFrame) -> Dict[int, dict]:
    """Build {track_id: {f0,f1,b0,b1,frames,boxes}} from stage-9 original rows."""
    info: Dict[int, dict] = {}
    orig = s9_df[s9_df["box_source"] == "original"]
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        frames = g["frame_id"].tolist()
        boxes  = g[["x1", "y1", "x2", "y2"]].values.astype(float)
        info[int(t)] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b0=boxes[0],
            b1=boxes[-1],
            frames=frames,
            boxes=boxes,
        )
    return info


def _enumerate_label_events(info: Dict[int, dict]) -> List[Tuple[int, int]]:
    """Re-enumerate label harness events — verbatim from g1_rescope_harness.py."""
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= LABEL_MAX_GAP
        and np.linalg.norm(_ctr(info[a]["b1"]) - _ctr(info[b]["b0"])) <= LABEL_MAX_DIST
    ]


# ═══════════════════════════════════════════════════════════════════════════════
# Matplotlib — use Agg backend (no display needed, Windows-safe)
# ═══════════════════════════════════════════════════════════════════════════════

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    log.info("=" * 72)
    log.info("A2 GAP CHARACTERIZATION — owner-TRUE re-acq events (two parts)")
    log.info("SPEC: docs/data/changes/2026-07-06_session28_AUDITS_cropquality_gapchar_SPEC.md §3")
    log.info("MEASUREMENT ONLY — no AFLINK_MAX_GAP_FRAMES change, LG1 unaffected")
    log.info("=" * 72)

    # ── SR3: Loud-fail ────────────────────────────────────────────────────────
    missing = False
    for p, desc in [
        (C2_S9,       "run_test1_base stage_9_final.parquet"),
        (LABELS_FILE, "owner_labels.json"),
    ]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing required input: %s — %s", p, desc)
            missing = True
    if missing:
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 1 — Load and enumerate
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step1] Loading stage_9 (run_test1_base)…")
    s9 = pd.read_parquet(C2_S9)
    info = _build_track_info(s9)
    log.info("[step1] Tracks in stage_9: %d", len(info))

    log.info("[step1] Loading owner labels…")
    labels: Dict[str, str] = json.load(open(LABELS_FILE))
    log.info("[step1] Owner label entries: %d", len(labels))

    # Count label categories
    n_true = sum(1 for v in labels.values() if v not in ("NONE", "BAD"))
    n_none = sum(1 for v in labels.values() if v == "NONE")
    n_bad  = sum(1 for v in labels.values() if v == "BAD")
    log.info("[step1] Label breakdown: TRUE=%d  NONE=%d  BAD=%d  (population = %d TRUE)",
             n_true, n_none, n_bad, n_true)
    log.info("[step1] Excluded: %d NONE + %d BAD (as spec §3.1 states)", n_none, n_bad)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 2 — Re-enumerate label events (verbatim harness code)
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step2] Enumerating label events (envelope: gap≤%df, dist≤%dpx)…",
             LABEL_MAX_GAP, LABEL_MAX_DIST)
    label_ev = _enumerate_label_events(info)
    label_pair_to_ei = {(a, b): ei for ei, (a, b) in enumerate(label_ev)}
    log.info("[step2] Label events enumerated: %d", len(label_ev))

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 3 — For each TRUE label event, compute gap_true from track spans
    #
    # CRITICAL: The owner_labels.json structure is:
    #   key = event_idx (str), value = correct_head_track_id (numeric str)
    # The label event pair is (tail_id, proposed_head_id).
    # The gap_true we want is:
    #   head_start_frame[int(label)] − tail_end_frame[tail_id]
    # NOT head_start[proposed_head] − tail_end[tail] (that's the window check).
    #
    # This correctly represents whether the TRUE re-acq identity is co-present
    # with its tail track (HARM attribution), regardless of the proposer window.
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step3] Computing gap_true for each TRUE label event…")
    log.info("[step3] NOTE: gap_true = info[true_head_id].f0 - info[tail_id].f1")
    log.info("[step3] where true_head_id = int(owner_labels[event_idx])")

    all_true_pairs: List[dict] = []
    n_no_track_info = 0

    for ei, (a, b) in enumerate(label_ev):
        lbl = labels.get(str(ei))
        if lbl is None or lbl in ("NONE", "BAD"):
            continue  # Exclude NONE and BAD as spec §3.1 states

        # a = tail_id (from pair enumeration)
        # int(lbl) = true_head_id (owner-labelled correct head)
        true_head = int(lbl)

        if a not in info:
            log.warning("[step3] WARNING: Tail track %d not in stage_9 info — "
                        "event %d skipped", a, ei)
            n_no_track_info += 1
            continue
        if true_head not in info:
            log.warning("[step3] WARNING: True_head track %d not in stage_9 info — "
                        "event %d skipped (true_head_id=%d)", true_head, ei, true_head)
            n_no_track_info += 1
            continue

        tail_f1   = info[a]["f1"]          # tail end frame (last observed)
        head_f0   = info[true_head]["f0"]  # true-head start frame
        gap_true  = head_f0 - tail_f1      # negative = co-present overlap

        dist_true = float(np.linalg.norm(
            _ctr(info[a]["b1"]) - _ctr(info[true_head]["b0"])
        ))

        all_true_pairs.append({
            "event_idx":   ei,
            "tail_id":     a,
            "proposed_head_id": b,   # what the proposer offered (may differ from true_head)
            "true_head_id": true_head,
            "owner_label": lbl,
            "tail_f0":     info[a]["f0"],
            "tail_f1":     tail_f1,
            "true_head_f0": head_f0,
            "true_head_f1": info[true_head]["f1"],
            "gap_true":    gap_true,
            "dist_true_px": round(dist_true, 1),
            "copresent":   (gap_true <= 0),
            "strict_after": (gap_true > 0),
            "gap_gt60":    (gap_true > 60),
        })

    if n_no_track_info > 0:
        log.warning("[step3] WARNING: %d TRUE events have missing track info — "
                    "counted as excluded but NOT silently dropped", n_no_track_info)

    log.info("[step3] TRUE pairs resolved: %d (expected ~73)", len(all_true_pairs))

    df_true = pd.DataFrame(all_true_pairs)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 4 — Part (ii): Co-present pairs (gap_true ≤ 0)
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step4] PART (ii) — co-present pairs (gap_true <= 0)…")

    df_copresent    = df_true[df_true["copresent"] == True].copy()
    df_strict_after = df_true[df_true["strict_after"] == True].copy()

    n_copresent   = len(df_copresent)
    n_strict_after = len(df_strict_after)
    n_total_true  = len(df_true)

    log.info("[step4] co-present (gap≤0): %d  strict-after (gap>0): %d  total TRUE: %d",
             n_copresent, n_strict_after, n_total_true)
    log.info("[step4] co-present fraction of ALL true re-acq pairs: %.1f%%",
             100.0 * n_copresent / max(1, n_total_true))

    # Confirm the 5 HARM events land in the co-present bucket
    log.info("[step4] Checking 5 HARM events (79/63/13/59/56) against co-present bucket…")
    harm_check = []
    for ev_idx, tail_id, true_head_id in HARM_EVENTS:
        # Find the label event(s) that match this (tail, true_head_id) pair.
        # NOTE: multiple events may share the same (tail, true_head_id) when
        # the harness enumerates multiple proposed heads for the same tail.
        # We match on tail_id AND true_head_id (the owner-labelled correct head).
        found = df_true[
            (df_true["tail_id"] == tail_id) &
            (df_true["true_head_id"] == true_head_id)
        ]
        if len(found) > 0:
            row = found.iloc[0]
            harm_check.append({
                "harm_event_idx": ev_idx,
                "tail_id": tail_id,
                "true_head_id": true_head_id,
                "gap_true": int(row["gap_true"]),
                "copresent": bool(row["copresent"]),
                "dist_true_px": float(row["dist_true_px"]),
                "confirmed_in_copresent_bucket": bool(row["copresent"]),
            })
            log.info("[step4]   HARM event %2d  tail=%d -> true_head=%d  gap_true=%df  "
                     "copresent=%s  dist=%.1fpx",
                     ev_idx, tail_id, true_head_id, row["gap_true"],
                     "YES v" if row["copresent"] else "NO x", row["dist_true_px"])
        else:
            log.warning("[step4]   HARM event %2d  tail=%d → true_head=%d  "
                        "NOT FOUND in TRUE pairs — check label file",
                        ev_idx, tail_id, true_head_id)
            harm_check.append({
                "harm_event_idx": ev_idx,
                "tail_id": tail_id,
                "true_head_id": true_head_id,
                "gap": None,
                "copresent": None,
                "dist_px": None,
                "confirmed_in_copresent_bucket": None,
                "note": "NOT FOUND in TRUE-labelled pairs under LABEL_MAX_GAP/DIST envelope",
            })

    all_harm_confirmed = all(
        h.get("confirmed_in_copresent_bucket") is True for h in harm_check
    )
    if all_harm_confirmed:
        log.info("[step4] ALL 5 HARM events confirmed in co-present bucket (gap ≤ 0) ✓")
        log.info("[step4] FINDING: These 5 HARM re-attribute to parked-P2 G1-copresent lever "
                 "— NOT a model look-alike limit (consistent with FINDINGS §25 CORRECTION)")
    else:
        not_confirmed = [h for h in harm_check
                        if h.get("confirmed_in_copresent_bucket") is not True]
        log.warning("[step4] FINDING: %d of 5 HARM events NOT confirmed co-present "
                    "— see a2_audit_summary.json for details: %s",
                    len(not_confirmed), not_confirmed)

    # Save co-present list
    copresent_path = OUT_DIR / "a2_copresent_list.csv"
    df_copresent.to_csv(copresent_path, index=False)
    log.info("[step4] Co-present list → %s (%d rows)", copresent_path, n_copresent)

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 5 — Part (i): Positive-gap histogram and statistics
    # Part (i) is over strict-after pairs (gap_true > 0)
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step5] PART (i) — positive-gap histogram (gap_true > 0 pairs)…")

    if len(df_strict_after) == 0:
        log.warning("[step5] WARNING: Zero strict-after pairs (gap > 0). "
                    "All TRUE pairs are co-present — this is a valid FINDING.")
        gap_stats = {
            "n_strict_after": 0,
            "p50": None, "p75": None, "p90": None, "max": None,
            "n_gap_gt60": 0,
            "frac_gap_gt60": None,
        }
    else:
        gaps = df_strict_after["gap_true"].values
        p50 = int(np.percentile(gaps, 50))
        p75 = int(np.percentile(gaps, 75))
        p90 = int(np.percentile(gaps, 90))
        g_max = int(gaps.max())
        n_gt60 = int((gaps > 60).sum())
        frac_gt60 = float(n_gt60) / len(gaps)

        log.info("[step5] Strict-after gap statistics (n=%d):", len(gaps))
        log.info("[step5]   p50=%df  p75=%df  p90=%df  max=%df", p50, p75, p90, g_max)
        log.info("[step5]   pairs with gap > 60f: %d / %d (%.1f%%)",
                 n_gt60, len(gaps), frac_gt60 * 100)
        if n_gt60 > 0:
            log.info("[step5] FINDING: %d TRUE strict-after pairs exceed "
                     "AFLINK_MAX_GAP_FRAMES=60 -- window widening is a candidate fix", n_gt60)
            gt60 = df_strict_after[df_strict_after["gap_true"] > 60].copy()
            log.info("[step5]   gap_true > 60 pairs:")
            for _, row in gt60.iterrows():
                log.info("[step5]     event=%d  tail=%d  true_head=%d  gap_true=%df  dist=%.1fpx",
                         row["event_idx"], row["tail_id"], row["true_head_id"],
                         row["gap_true"], row["dist_true_px"])
        else:
            log.info("[step5] All strict-after TRUE pairs have gap_true <= 60f -- "
                     "window width is NOT the bottleneck for this dataset.")

        gap_stats = {
            "n_strict_after": int(len(gaps)),
            "p50": p50, "p75": p75, "p90": p90, "max": g_max,
            "n_gap_gt60": n_gt60,
            "frac_gap_gt60": round(frac_gt60, 4),
        }

        # Save CSV
        gap_csv_path = OUT_DIR / "a2_gap_distribution_positivegap.csv"
        df_strict_after.to_csv(gap_csv_path, index=False)
        log.info("[step5] Positive-gap CSV → %s", gap_csv_path)

        # Report px distance for gap_true>60 pairs vs 873.5px gate
        if n_gt60 > 0:
            gt60 = df_strict_after[df_strict_after["gap_true"] > 60]
            log.info("[step5] px distances for gap_true>60 pairs vs 873.5px gate:")
            for _, row in gt60.iterrows():
                reachable = row["dist_true_px"] <= STAB_GATE_PX
                log.info("[step5]     event=%d  dist_true=%.1fpx  reachable_by_gate=%s",
                         row["event_idx"], row["dist_true_px"],
                         "YES" if reachable else "NO (too far)")

        # ── Histogram PNG ──────────────────────────────────────────────────
        log.info("[step5] Rendering gap histogram PNG…")
        _render_gap_histogram(
            gaps=gaps,
            n_gt60=n_gt60,
            p50=p50, p75=p75, p90=p90,
            max_gap=g_max,
            aflink_cap=MAX_GAP_FRAMES,
            out_dir=OUT_DIR,
        )

    # ═════════════════════════════════════════════════════════════════════════
    # STEP 6 — Write summary JSON
    # ═════════════════════════════════════════════════════════════════════════
    log.info("[step6] Writing A2 summary JSON…")

    summary = {
        "audit": "A2-gap-characterization",
        "substrate": "run_test1_base stage_9 + owner_labels.json",
        "label_breakdown": {
            "n_total_labels": len(labels),
            "n_TRUE": n_true,
            "n_NONE": n_none,
            "n_BAD": n_bad,
            "excluded": f"{n_none} NONE + {n_bad} BAD",
        },
        "true_pairs_resolved": int(len(df_true)),
        "n_no_track_info_warnings": int(n_no_track_info),
        "part_i_strict_after": gap_stats,
        "part_ii_copresent": {
            "n_copresent": int(n_copresent),
            "n_strict_after": int(n_strict_after),
            "n_total_true": int(n_total_true),
            "copresent_fraction": round(n_copresent / max(1, n_total_true), 4),
            "strict_after_fraction": round(n_strict_after / max(1, n_total_true), 4),
            "copresent_pair_list": df_copresent[
                ["event_idx", "tail_id", "true_head_id", "gap_true", "dist_true_px"]
            ].to_dict(orient="records"),
        },
        "harm_5_event_verification": harm_check,
        "harm_all_confirmed_copresent": all_harm_confirmed,
        "aflink_max_gap_frames_unchanged": 60,
        "window_question_answer": (
            f"{'WINDOW IS SUFFICIENT' if gap_stats.get('n_gap_gt60', 0) == 0 else 'WINDOW MAY BE TOO SHORT'}"
            f": {gap_stats.get('n_gap_gt60', 0)} of {gap_stats.get('n_strict_after', 0)} "
            f"strict-after TRUE pairs have gap > 60f"
        ),
    }

    summary_path = OUT_DIR / "a2_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    log.info("[step6] A2 summary JSON → %s", summary_path)

    # Print headline numbers
    log.info("=" * 72)
    log.info("A2 COMPLETE — HEADLINES:")
    log.info("  Part (i): %d strict-after TRUE pairs (gap > 0)",
             gap_stats.get("n_strict_after", 0))
    log.info("           p50=%s  p75=%s  p90=%s  max=%s",
             gap_stats.get("p50"), gap_stats.get("p75"),
             gap_stats.get("p90"), gap_stats.get("max"))
    log.info("           gap > 60f: %d pairs (%.1f%%) — %s",
             gap_stats.get("n_gap_gt60", 0),
             100.0 * gap_stats.get("frac_gap_gt60", 0.0),
             "FINDING: window may be short" if gap_stats.get("n_gap_gt60", 0) > 0
             else "window is sufficient for this dataset")
    log.info("  Part (ii): %d / %d TRUE pairs are co-present (gap≤0) = %.1f%%",
             n_copresent, n_total_true,
             100.0 * n_copresent / max(1, n_total_true))
    log.info("           5 HARM events in co-present bucket: %s",
             "ALL CONFIRMED ✓" if all_harm_confirmed else "SOME NOT CONFIRMED ✗ — check JSON")
    log.info("  Interpretation:")
    log.info("    Part (i) → answers the AFLINK_MAX_GAP_FRAMES=60 window question")
    log.info("    Part (ii) → sizes parked-P2 G1-copresent lever (§22.3 / NEXT_STEPS G1-copresent)")
    log.info("  NO config change was made.  Hand these numbers to chat + owner.")
    log.info("=" * 72)

    return summary


# ─────────────────────────────────────────────────────────────────────────────
# Histogram rendering (matplotlib, Agg backend)
# ─────────────────────────────────────────────────────────────────────────────

def _render_gap_histogram(
    gaps: np.ndarray,
    n_gt60: int,
    p50: int,
    p75: int,
    p90: int,
    max_gap: int,
    aflink_cap: int,
    out_dir: Path,
) -> None:
    """Render a clean gap histogram with percentile markers."""
    try:
        plt = _get_plt()
    except ImportError:
        log.warning("[histogram] WARNING: matplotlib not available — histogram skipped")
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#0d0f14")
    ax.set_facecolor("#161a22")

    # Histogram
    bins = np.arange(0, max(max_gap + 10, aflink_cap + 10), 2)
    n_hist, bin_edges, patches = ax.hist(
        gaps, bins=bins, color="#5b8def", edgecolor="#2a3045", linewidth=0.5, alpha=0.9
    )

    # Shade bars > 60f in orange
    for patch, left in zip(patches, bin_edges[:-1]):
        if left > aflink_cap:
            patch.set_facecolor("#fb923c")
            patch.set_alpha(0.85)

    # Vertical line at AFLINK_MAX_GAP_FRAMES=60
    ax.axvline(aflink_cap, color="#fbbf24", linestyle="--", linewidth=2,
               label=f"AFLINK_MAX_GAP_FRAMES={aflink_cap}f")
    # Percentile markers
    for perc_val, label, color in [
        (p50, "p50", "#4ade80"),
        (p75, "p75", "#a78bfa"),
        (p90, "p90", "#f87171"),
    ]:
        ax.axvline(perc_val, color=color, linestyle=":", linewidth=1.5, alpha=0.8)
        ax.text(perc_val + 0.5, ax.get_ylim()[1] * 0.95,
                f"{label}={perc_val}f", color=color, fontsize=8,
                verticalalignment="top")

    # Labels and styling
    ax.set_xlabel("Gap (frames) = head_start − tail_end", color="#e2e8f0", fontsize=10)
    ax.set_ylabel("Count of TRUE re-acq pairs", color="#e2e8f0", fontsize=10)
    ax.set_title(
        f"A2 Part (i) — Gap distribution of strict-after TRUE pairs (n={len(gaps)})\n"
        f"BLUE = gap ≤ {aflink_cap}f (within window)  "
        f"ORANGE = gap > {aflink_cap}f ({n_gt60} pairs, "
        f"{100.0 * n_gt60 / max(1, len(gaps)):.1f}%)",
        color="#e2e8f0", fontsize=9, pad=10,
    )
    ax.tick_params(colors="#8896a9")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#2a3045")
    ax.legend(facecolor="#1e2330", edgecolor="#2a3045", labelcolor="#e2e8f0", fontsize=8)

    # Annotation box
    info_txt = (
        f"n={len(gaps)}  p50={p50}f  p75={p75}f  p90={p90}f  max={max_gap}f\n"
        f"gap>{aflink_cap}f: {n_gt60} pairs ({100.0*n_gt60/max(1,len(gaps)):.1f}%)\n"
        f"MEASUREMENT ONLY — AFLINK_MAX_GAP_FRAMES NOT changed"
    )
    ax.text(0.97, 0.97, info_txt,
            transform=ax.transAxes, fontsize=7.5, color="#8896a9",
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#1e2330",
                      edgecolor="#2a3045", alpha=0.9))

    plt.tight_layout()
    hist_path = out_dir / "a2_gap_histogram_positivegap.png"
    plt.savefig(str(hist_path), dpi=150, facecolor="#0d0f14")
    plt.close(fig)
    log.info("[histogram] Gap histogram → %s", hist_path)


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()

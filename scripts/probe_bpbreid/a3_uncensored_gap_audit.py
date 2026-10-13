#!/usr/bin/env python
"""A3 — Uncensored strict-after gap audit (MEASUREMENT ONLY, no labels).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

SPEC:    docs/data/changes/2026-07-06_session28_A3_uncensored_gap_audit_SPEC.md
DISPATCH: session-28 prompt / docs/04-decision-log.md tail (2026-07-06 entry)
WHY:     FINDINGS §26.3 — A2 part (i)'s 31-pair positive-gap population was CENSORED
         by the label-harness envelope (gap≤90f/dist≤220px entry ticket). Any real
         re-acq beyond that envelope is absent from A2's count. A3 removes the label
         dependency entirely and enumerates the strict-after gap distribution from raw
         track spans, making the right-tail visible.

WHAT THIS SCRIPT DOES
─────────────────────
For each available clip (reported SEPARATELY — no pooling):
  1. Build track spans via the VERBATIM _lookup() from h2_orphan_audit.py
     (box_source=="original" rows only).
  2. Enumerate ALL ordered pairs (A, B) with A.f1 < B.f0 (strict-after);
     gap = B.f0 − A.f1; dist = ||centre(A.last_box) − centre(B.first_box)||.
  3. Stratify into near (dist ≤ STAB_GATE_PX=873.5px) and far (>873.5px).
  4. Compute optional interior-endpoints sub-distribution.
  5. Emit CSVs, histogram PNGs, stats tables, and append §A3 to the
     2026-07-06_session28_AUDITS_report.md report.

HONEST LIMIT (required by SPEC §2):
  This is a CANDIDATE strict-after gap distribution — the UPPER ENVELOPE.
  Without owner labels, a strict-after pair could be the same player returning
  OR two different players who happen to be sequential. A3 does NOT claim to
  measure true re-acq gaps. Combined with A2-ii (only 42.5% of labelled true
  re-acqs are strict-after at all), the near-stratum right-tail bounds the
  window-widening opportunity from above.

CONSTRAINTS (SR1–SR7):
  - NO change to AFLINK_MAX_GAP_FRAMES, no config edit, no src/ edit.
  - AFLINK_MAX_GAP_FRAMES=60 and LABEL_MAX_GAP=90 appear ONLY as annotation
    lines on the histogram — NEVER as row filters.
  - Loud failure: missing parquet → WARNING with reason, counted, never silently
    dropped.
  - LG1 unaffected (no embeddings loaded — pure track-span geometry).
  - Append docs/04-decision-log.md; update NEXT_STEPS A3-GAP row status.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/a3_uncensored_gap_audit.py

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
# ANNOTATION CONSTANTS  (SR2: appear ONLY as annotations — never as row filters)
# ═══════════════════════════════════════════════════════════════════════════════
AFLINK_MAX_GAP_FRAMES = 60      # annotation only — window-widening pivot
LABEL_MAX_GAP         = 90      # annotation only — the old harness envelope
STAB_GATE_PX          = 873.5  # near/far stratification distance gate
ORPHAN_ID_START       = 200_001  # mirrors h2_orphan_audit.py


# ═══════════════════════════════════════════════════════════════════════════════
# CLIP REGISTRY  (PRIMARY: run_test1_base; ALSO: run_test2_base + run 24-06-2026)
# ═══════════════════════════════════════════════════════════════════════════════
CLIPS: Dict[str, Path] = {
    "run_test1_base": (
        _REPO / "data/experiments/stage2b_arms_2026-06-28"
        / "run_test1_base/pipeline/stage_5_tracks_merged.parquet"
    ),
    "run_test2_base": (
        _REPO / "data/experiments/stage2b_arms_2026-06-28"
        / "run_test2_base/pipeline/stage_5_tracks_merged.parquet"
    ),
    "run_24-06-2026": (
        _REPO / "data/experiments/run 24-06-2026/stage_5_tracks_merged.parquet"
    ),
}

OUT_DIR     = _REPO / "data/experiments/audit_2026-07-06"
REPORT_PATH = (
    _REPO / "docs/data/changes/2026-07-06_session28_AUDITS_report.md"
)


# ═══════════════════════════════════════════════════════════════════════════════
# SPAN BUILDING — verbatim reuse of h2_orphan_audit.py `_lookup` / span logic
# (box_source=="original" rows only; all track_ids incl. 200001+ orphans)
# ═══════════════════════════════════════════════════════════════════════════════

def _lookup(df: pd.DataFrame) -> Dict[int, Dict[int, np.ndarray]]:
    """Verbatim from h2_orphan_audit.py — maps track_id → {frame_id → [x1,y1,x2,y2]}."""
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for r in df.itertuples(index=False):
        out.setdefault(int(r.track_id), {})[int(r.frame_id)] = np.array(
            [r.x1, r.y1, r.x2, r.y2], dtype=np.float32
        )
    return out


def _centre(box: np.ndarray) -> np.ndarray:
    """Return the (cx, cy) centre of a [x1, y1, x2, y2] box."""
    return np.array([(box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0])


def _build_spans(lut: Dict[int, Dict[int, np.ndarray]]) -> Dict[int, dict]:
    """Derive per-track span info from the lookup table.

    Returns:
        {track_id: {f0, f1, last_box, first_box, n_frames}}
    """
    spans: Dict[int, dict] = {}
    for tid, frame_dict in lut.items():
        frames = sorted(frame_dict.keys())
        f0, f1 = frames[0], frames[-1]
        spans[int(tid)] = {
            "f0":         f0,
            "f1":         f1,
            "first_box":  frame_dict[f0],
            "last_box":   frame_dict[f1],
            "n_frames":   len(frames),
            "all_frames": frames,
        }
    return spans


# ═══════════════════════════════════════════════════════════════════════════════
# PAIR ENUMERATION
# ═══════════════════════════════════════════════════════════════════════════════

def _enumerate_pairs(
    spans: Dict[int, dict],
    clip_total_frames: int,
) -> List[dict]:
    """Enumerate ALL strict-after ordered pairs (A, B): A.f1 < B.f0.

    For each pair computes:
      - gap (frames): B.f0 − A.f1
      - dist (pixels): ||centre(A.last_box) − centre(B.first_box)||
      - near (bool): dist ≤ STAB_GATE_PX
      - interior_endpoints (bool): A ends mid-clip AND B starts mid-clip
        (i.e. A.f1 < last frame AND B.f0 > 0 — signature of fragmentation)

    NOTE: clip_total_frames is estimated as max(f1 for all tracks).
    """
    ids    = sorted(spans.keys())
    n      = len(ids)
    rows: List[dict] = []

    # Interior-endpoints: first/last frame of the clip
    clip_last_frame = max(s["f1"] for s in spans.values())
    clip_first_frame = min(s["f0"] for s in spans.values())

    for i in range(n):
        a_id = ids[i]
        a    = spans[a_id]
        a_f1 = a["f1"]
        a_cx = _centre(a["last_box"])

        for j in range(n):
            if i == j:
                continue
            b_id = ids[j]
            b    = spans[b_id]
            b_f0 = b["f0"]

            if b_f0 <= a_f1:         # not strict-after
                continue

            gap  = int(b_f0 - a_f1)
            dist = float(np.linalg.norm(a_cx - _centre(b["first_box"])))
            near = dist <= STAB_GATE_PX

            # Interior-endpoints: A must not end on the clip's last frame,
            # and B must not start on the clip's first frame.
            interior = (a_f1 < clip_last_frame) and (b_f0 > clip_first_frame)

            rows.append({
                "a_id":               a_id,
                "b_id":               b_id,
                "a_f0":               a["f0"],
                "a_f1":               a_f1,
                "b_f0":               b_f0,
                "b_f1":               b["f1"],
                "gap":                gap,
                "dist_px":            round(dist, 1),
                "near":               near,
                "interior_endpoints": interior,
            })

    return rows


# ═══════════════════════════════════════════════════════════════════════════════
# STATISTICS
# ═══════════════════════════════════════════════════════════════════════════════

def _stats_row(
    label: str,
    gaps: np.ndarray,
) -> dict:
    """Compute the required statistics for a gap array."""
    if len(gaps) == 0:
        return {
            "stratum": label,
            "n": 0,
            "p50": None, "p75": None, "p90": None,
            "p95": None, "p99": None, "max": None,
            "n_gt60": 0,   "frac_gt60": None,
            "n_60_120": 0, "frac_60_120": None,
            "n_120_240": 0,"frac_120_240": None,
            "n_gt240": 0,  "frac_gt240": None,
        }

    n = len(gaps)
    p50 = int(np.percentile(gaps, 50))
    p75 = int(np.percentile(gaps, 75))
    p90 = int(np.percentile(gaps, 90))
    p95 = int(np.percentile(gaps, 95))
    p99 = int(np.percentile(gaps, 99))
    gmax = int(gaps.max())

    n_gt60  = int((gaps > AFLINK_MAX_GAP_FRAMES).sum())
    n_60_120 = int(((gaps > AFLINK_MAX_GAP_FRAMES) & (gaps <= 120)).sum())
    n_120_240 = int(((gaps > 120) & (gaps <= 240)).sum())
    n_gt240  = int((gaps > 240).sum())

    def _frac(k: int) -> float:
        return round(k / n, 4)

    return {
        "stratum": label,
        "n": n,
        "p50": p50, "p75": p75, "p90": p90,
        "p95": p95, "p99": p99, "max": gmax,
        "n_gt60":    n_gt60,    "frac_gt60":    _frac(n_gt60),
        "n_60_120":  n_60_120,  "frac_60_120":  _frac(n_60_120),
        "n_120_240": n_120_240, "frac_120_240": _frac(n_120_240),
        "n_gt240":   n_gt240,   "frac_gt240":   _frac(n_gt240),
    }


def _log_stats(label: str, s: dict) -> None:
    """Pretty-print a stats row to the log."""
    if s["n"] == 0:
        log.info("[stats] %s — n=0 (empty stratum)", label)
        return
    log.info(
        "[stats] %s  n=%d  p50=%df p75=%df p90=%df p95=%df p99=%df max=%df",
        label, s["n"], s["p50"], s["p75"], s["p90"],
        s["p95"], s["p99"], s["max"],
    )
    log.info(
        "[stats] %s  gap>60f: %d / %d (%.1f%%)  "
        "60-120f: %d (%.1f%%)  120-240f: %d (%.1f%%)  >240f: %d (%.1f%%)",
        label,
        s["n_gt60"], s["n"], 100.0 * (s["frac_gt60"]    or 0),
        s["n_60_120"],       100.0 * (s["frac_60_120"]  or 0),
        s["n_120_240"],      100.0 * (s["frac_120_240"] or 0),
        s["n_gt240"],        100.0 * (s["frac_gt240"]   or 0),
    )


# ═══════════════════════════════════════════════════════════════════════════════
# HISTOGRAM RENDERING
# ═══════════════════════════════════════════════════════════════════════════════

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _render_histogram(
    clip_name: str,
    near_gaps: np.ndarray,
    far_gaps: np.ndarray,
    interior_near_gaps: np.ndarray,
    stats_near: dict,
    stats_far: dict,
    out_dir: Path,
) -> Path:
    """Render a 2-panel histogram (near / far) with annotation lines.

    Annotation lines (NEVER filters):
      - Vertical dashed gold at AFLINK_MAX_GAP_FRAMES=60
      - Vertical dotted cyan at LABEL_MAX_GAP=90
    """
    try:
        plt = _get_plt()
    except ImportError:
        log.warning("[histogram] WARNING: matplotlib not available — histogram skipped")
        return out_dir / f"a3_gap_histogram_{clip_name}.png"

    import matplotlib.gridspec as gridspec

    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("#0d0f14")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.35)

    def _hist_ax(ax, gaps, title, subtitle, color_main="#5b8def", color_gt60="#fb923c"):
        ax.set_facecolor("#161a22")
        if len(gaps) == 0:
            ax.text(0.5, 0.5, "n=0 (empty stratum)",
                    transform=ax.transAxes, ha="center", va="center",
                    color="#8896a9", fontsize=11)
            ax.set_title(title + "\n" + subtitle,
                         color="#e2e8f0", fontsize=9, pad=8)
            return

        # Histogram with log-y; show 0–400f full range, zoom inset handled via subtitle
        max_gap = int(gaps.max())
        bin_step = max(1, max_gap // 80)
        bins = np.arange(0, max_gap + bin_step * 2, bin_step)

        n_hist, bin_edges, patches = ax.hist(
            gaps, bins=bins, color=color_main,
            edgecolor="#2a3045", linewidth=0.4, alpha=0.9, log=True,
        )
        # Shade bars beyond the 60f annotation window in orange
        for patch, left in zip(patches, bin_edges[:-1]):
            if left > AFLINK_MAX_GAP_FRAMES:
                patch.set_facecolor(color_gt60)
                patch.set_alpha(0.85)

        # Annotation lines — NOT filters
        ax.axvline(AFLINK_MAX_GAP_FRAMES, color="#fbbf24", linestyle="--",
                   linewidth=1.8, label=f"AFLINK_MAX_GAP={AFLINK_MAX_GAP_FRAMES}f (annotation)")
        ax.axvline(LABEL_MAX_GAP, color="#38bdf8", linestyle=":",
                   linewidth=1.5, label=f"LABEL_MAX_GAP={LABEL_MAX_GAP}f (annotation)")

        # Percentile reference lines
        s = _stats_row("tmp", gaps)
        for pval, plabel, pcolor in [
            (s["p50"], "p50", "#4ade80"),
            (s["p90"], "p90", "#f87171"),
            (s["p99"], "p99", "#a78bfa"),
        ]:
            if pval is not None:
                ax.axvline(pval, color=pcolor, linestyle=":", linewidth=1.2, alpha=0.7)
                ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 1 else 2
                ax.text(pval + 0.5, ymax * 0.6,
                        f"{plabel}={pval}f", color=pcolor, fontsize=7,
                        verticalalignment="top")

        ax.set_xlabel("Gap (frames) = B.f0 − A.f1", color="#e2e8f0", fontsize=8)
        ax.set_ylabel("Count (log scale)", color="#e2e8f0", fontsize=8)
        ax.set_title(title + "\n" + subtitle, color="#e2e8f0", fontsize=9, pad=8)
        ax.tick_params(colors="#8896a9", labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#2a3045")
        ax.legend(facecolor="#1e2330", edgecolor="#2a3045",
                  labelcolor="#e2e8f0", fontsize=6.5)

        n = len(gaps)
        n_gt60 = int((gaps > AFLINK_MAX_GAP_FRAMES).sum())
        info = (
            f"n={n}  p50={s['p50']}f  p90={s['p90']}f  max={s['max']}f\n"
            f"gap>{AFLINK_MAX_GAP_FRAMES}f: {n_gt60}/{n} ({100.0*n_gt60/n:.1f}%)\n"
            f"CANDIDATE distribution — upper envelope"
        )
        ax.text(0.97, 0.97, info, transform=ax.transAxes, fontsize=6.5,
                color="#8896a9", va="top", ha="right",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#1e2330",
                          edgecolor="#2a3045", alpha=0.9))

    # ── Row 0: full near and far ────────────────────────────────────────────
    ax_near = fig.add_subplot(gs[0, 0])
    ax_far  = fig.add_subplot(gs[0, 1])
    _hist_ax(
        ax_near, near_gaps,
        f"NEAR (dist ≤ {STAB_GATE_PX:.0f}px) — all strict-after pairs",
        f"Clip: {clip_name}   n={len(near_gaps)}",
    )
    _hist_ax(
        ax_far, far_gaps,
        f"FAR (dist > {STAB_GATE_PX:.0f}px) — all strict-after pairs",
        f"Clip: {clip_name}   n={len(far_gaps)}",
    )

    # ── Row 1: zoom 0-200f for near (where the mode lives) ─────────────────
    ax_near_zoom = fig.add_subplot(gs[1, 0])
    ax_near_zoom.set_facecolor("#161a22")
    if len(near_gaps) > 0:
        near_zoom = near_gaps[near_gaps <= 200]
        bins_zoom = np.arange(0, 202, 2)
        n_hist_z, bin_edges_z, patches_z = ax_near_zoom.hist(
            near_zoom, bins=bins_zoom, color="#5b8def",
            edgecolor="#2a3045", linewidth=0.4, alpha=0.9,
        )
        for patch, left in zip(patches_z, bin_edges_z[:-1]):
            if left > AFLINK_MAX_GAP_FRAMES:
                patch.set_facecolor("#fb923c")
                patch.set_alpha(0.85)
        ax_near_zoom.axvline(AFLINK_MAX_GAP_FRAMES, color="#fbbf24",
                             linestyle="--", linewidth=1.8,
                             label=f"{AFLINK_MAX_GAP_FRAMES}f annotation")
        ax_near_zoom.axvline(LABEL_MAX_GAP, color="#38bdf8",
                             linestyle=":", linewidth=1.5,
                             label=f"{LABEL_MAX_GAP}f annotation")
        ax_near_zoom.set_xlabel("Gap (frames)", color="#e2e8f0", fontsize=8)
        ax_near_zoom.set_ylabel("Count", color="#e2e8f0", fontsize=8)
        ax_near_zoom.set_title(
            f"NEAR — zoom 0–200f (n={len(near_zoom)} of {len(near_gaps)} pairs)\nClip: {clip_name}",
            color="#e2e8f0", fontsize=9, pad=8)
        ax_near_zoom.tick_params(colors="#8896a9", labelsize=7)
        ax_near_zoom.spines[["top", "right"]].set_visible(False)
        ax_near_zoom.spines[["left", "bottom"]].set_color("#2a3045")
        ax_near_zoom.legend(facecolor="#1e2330", edgecolor="#2a3045",
                            labelcolor="#e2e8f0", fontsize=6.5)

    # ── Row 1 right: interior-endpoints near ───────────────────────────────
    ax_int = fig.add_subplot(gs[1, 1])
    _hist_ax(
        ax_int, interior_near_gaps,
        "NEAR + interior-endpoints (both A/B mid-clip)",
        f"Fragmentation signature  n={len(interior_near_gaps)}",
        color_main="#818cf8",
    )

    # ── Row 2: summary text stats ──────────────────────────────────────────
    ax_stats = fig.add_subplot(gs[2, :])
    ax_stats.set_facecolor("#0d0f14")
    ax_stats.axis("off")

    def _fmt_stat(s: dict) -> str:
        if s["n"] == 0:
            return f"  {s['stratum']:30s}  n=0"
        return (
            f"  {s['stratum']:30s}  n={s['n']:6d}  "
            f"p50={s['p50']:4d}f  p75={s['p75']:4d}f  p90={s['p90']:4d}f  "
            f"p95={s['p95']:4d}f  p99={s['p99']:4d}f  max={s['max']:5d}f  "
            f"gap>{AFLINK_MAX_GAP_FRAMES}f: {s['n_gt60']}/{s['n']} "
            f"({100.0*(s['frac_gt60'] or 0):.1f}%)  "
            f"[60-120]: {s['n_60_120']} ({100.0*(s['frac_60_120'] or 0):.1f}%)  "
            f"[120-240]: {s['n_120_240']} ({100.0*(s['frac_120_240'] or 0):.1f}%)  "
            f"[>240]: {s['n_gt240']} ({100.0*(s['frac_gt240'] or 0):.1f}%)"
        )

    stats_near_int = _stats_row(
        f"near+interior ({clip_name})", interior_near_gaps
    )
    lines = [
        f"=== A3 STATISTICS — {clip_name} ===",
        "CANDIDATE strict-after gap distribution (UPPER ENVELOPE — not ground-truth re-acq gaps)",
        f"STAB_GATE_PX={STAB_GATE_PX}px  |  annotation lines: {AFLINK_MAX_GAP_FRAMES}f (current window) · {LABEL_MAX_GAP}f (old harness envelope)",
        "",
        _fmt_stat(stats_near),
        _fmt_stat(stats_far),
        _fmt_stat(stats_near_int),
        "",
        "Note: A2-ii found only 42.5% of *labelled* true re-acqs are strict-after at all.",
        "The near-stratum >60f fraction is the CEILING on window-widening recall opportunity.",
    ]
    ax_stats.text(
        0.01, 0.95, "\n".join(lines),
        transform=ax_stats.transAxes, fontsize=7.5,
        color="#e2e8f0", va="top", ha="left", family="monospace",
    )

    fig.suptitle(
        f"A3 Uncensored Strict-After Gap Audit — {clip_name}\n"
        "MEASUREMENT ONLY · no config changed · upper envelope (candidate distribution)",
        color="#e2e8f0", fontsize=11, y=0.995,
    )

    out_path = out_dir / f"a3_gap_histogram_{clip_name}.png"
    plt.savefig(str(out_path), dpi=150, facecolor="#0d0f14", bbox_inches="tight")
    plt.close(fig)
    log.info("[histogram] Saved → %s", out_path)
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# PER-CLIP AUDIT
# ═══════════════════════════════════════════════════════════════════════════════

def _audit_clip(clip_name: str, parquet_path: Path) -> Optional[dict]:
    """Run the full A3 audit for one clip. Returns a result dict or None on failure."""

    # ── SR3: Loud failure ────────────────────────────────────────────────────
    if not parquet_path.exists():
        log.warning(
            "[%s] WARNING [LOUD FAIL] Missing parquet: %s — clip skipped "
            "(SR3 loud failure, counted as missing, not silently dropped)",
            clip_name, parquet_path,
        )
        return None

    log.info("[%s] Loading stage_5_tracks_merged.parquet…", clip_name)
    df = pd.read_parquet(parquet_path)
    log.info("[%s] Raw rows: %d  columns: %s", clip_name, len(df), list(df.columns))

    # ── Filter to box_source=="original" (mirror h2_orphan_audit.py) ────────
    if "box_source" in df.columns:
        df = df[df["box_source"] == "original"].copy()
        log.info("[%s] After box_source=='original' filter: %d rows", clip_name, len(df))
    else:
        log.warning(
            "[%s] WARNING: No box_source column found — using all rows "
            "(consistent with h2_orphan_audit.py fallback)",
            clip_name,
        )

    if len(df) == 0:
        log.warning("[%s] WARNING [LOUD FAIL] Empty span table after filter — clip skipped",
                    clip_name)
        return None

    # ── Build spans via verbatim _lookup ─────────────────────────────────────
    lut   = _lookup(df)
    spans = _build_spans(lut)
    n_tracks = len(spans)
    n_orphan = sum(1 for t in spans if t >= ORPHAN_ID_START)
    log.info(
        "[%s] Tracks: %d total  %d non-orphan  %d orphan (≥%d)",
        clip_name, n_tracks, n_tracks - n_orphan, n_orphan, ORPHAN_ID_START,
    )

    clip_last_frame  = max(s["f1"] for s in spans.values())
    clip_first_frame = min(s["f0"] for s in spans.values())
    log.info("[%s] Clip frame range: %d – %d", clip_name, clip_first_frame, clip_last_frame)

    # ── Enumerate ALL strict-after pairs (large set) ─────────────────────────
    log.info("[%s] Enumerating all strict-after pairs (A.f1 < B.f0)…", clip_name)
    log.info("[%s] NOTE: For N tracks this is O(N²) — may take a moment for large N", clip_name)
    pairs = _enumerate_pairs(spans, clip_total_frames=clip_last_frame)
    n_total = len(pairs)
    log.info("[%s] Total strict-after pairs enumerated: %d", clip_name, n_total)

    if n_total == 0:
        log.warning("[%s] WARNING [LOUD FAIL] Zero strict-after pairs found — unusual", clip_name)
        return {"clip": clip_name, "n_pairs_total": 0, "stats": {}}

    df_pairs = pd.DataFrame(pairs)

    # ── Stratify ─────────────────────────────────────────────────────────────
    df_near = df_pairs[df_pairs["near"]].copy()
    df_far  = df_pairs[~df_pairs["near"]].copy()
    df_near_int = df_near[df_near["interior_endpoints"]].copy()

    n_near = len(df_near)
    n_far  = len(df_far)
    n_near_int = len(df_near_int)
    log.info(
        "[%s] Stratification: near=%d  far=%d  near+interior=%d",
        clip_name, n_near, n_far, n_near_int,
    )
    log.info(
        "[%s] Near fraction: %.1f%%  Far fraction: %.1f%%",
        clip_name, 100.0 * n_near / n_total, 100.0 * n_far / n_total,
    )

    near_gaps     = df_near["gap"].values.astype(int)
    far_gaps      = df_far["gap"].values.astype(int)
    int_near_gaps = df_near_int["gap"].values.astype(int)

    # ── Compute statistics ───────────────────────────────────────────────────
    stats_near = _stats_row(f"near ({clip_name})", near_gaps)
    stats_far  = _stats_row(f"far ({clip_name})", far_gaps)
    stats_near_int = _stats_row(f"near+interior ({clip_name})", int_near_gaps)

    log.info("[%s] === STATISTICS ===", clip_name)
    _log_stats(f"NEAR (dist≤{STAB_GATE_PX:.0f}px)", stats_near)
    _log_stats(f"FAR  (dist>{STAB_GATE_PX:.0f}px)", stats_far)
    _log_stats("NEAR + interior-endpoints", stats_near_int)

    # ── The KEY number A3 exists to produce ─────────────────────────────────
    if stats_near["n"] > 0 and stats_near["frac_gt60"] is not None:
        log.info(
            "[%s] === KEY RESULT (A3 ceiling) ===", clip_name
        )
        log.info(
            "[%s]   Within NEAR stratum: %d / %d (%.1f%%) of strict-after candidate pairs "
            "have gap > %df (= AFLINK_MAX_GAP_FRAMES)",
            clip_name,
            stats_near["n_gt60"], stats_near["n"],
            100.0 * stats_near["frac_gt60"],
            AFLINK_MAX_GAP_FRAMES,
        )
        log.info(
            "[%s]   Band 60-120f: %d (%.1f%%)  120-240f: %d (%.1f%%)  >240f: %d (%.1f%%)",
            clip_name,
            stats_near["n_60_120"], 100.0 * stats_near["frac_60_120"],
            stats_near["n_120_240"], 100.0 * stats_near["frac_120_240"],
            stats_near["n_gt240"], 100.0 * stats_near["frac_gt240"],
        )
        log.info(
            "[%s]   HONEST LIMIT: This is the CANDIDATE distribution (upper envelope). "
            "Only 42.5%% of *labelled* true re-acqs are strict-after at all (A2-ii). "
            "The actual window-widening recall gain is bounded ABOVE by this ceiling.",
            clip_name,
        )

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    near_csv = OUT_DIR / "a3_gap_distribution_near.csv"
    far_csv  = OUT_DIR / "a3_gap_distribution_far.csv"

    # Append if multiple clips; use header only for first clip
    near_header = not near_csv.exists()
    far_header  = not far_csv.exists()

    df_near_out = df_near[["a_id","b_id","a_f0","a_f1","b_f0","b_f1",
                            "gap","dist_px","near","interior_endpoints"]].copy()
    df_near_out["clip"] = clip_name
    df_near_out.to_csv(near_csv, mode="a", header=near_header, index=False)

    df_far_out = df_far[["a_id","b_id","a_f0","a_f1","b_f0","b_f1",
                           "gap","dist_px","near","interior_endpoints"]].copy()
    df_far_out["clip"] = clip_name
    df_far_out.to_csv(far_csv, mode="a", header=far_header, index=False)

    log.info("[%s] Near CSV → %s (%d rows)", clip_name, near_csv, n_near)
    log.info("[%s] Far CSV  → %s (%d rows)", clip_name, far_csv, n_far)

    # ── Histogram ─────────────────────────────────────────────────────────────
    hist_path = _render_histogram(
        clip_name=clip_name,
        near_gaps=near_gaps,
        far_gaps=far_gaps,
        interior_near_gaps=int_near_gaps,
        stats_near=stats_near,
        stats_far=stats_far,
        out_dir=OUT_DIR,
    )

    return {
        "clip":                clip_name,
        "n_tracks":            n_tracks,
        "n_orphan":            n_orphan,
        "clip_first_frame":    clip_first_frame,
        "clip_last_frame":     clip_last_frame,
        "n_pairs_total":       n_total,
        "n_near":              n_near,
        "n_far":               n_far,
        "n_near_interior":     n_near_int,
        "stats_near":          stats_near,
        "stats_far":           stats_far,
        "stats_near_interior": stats_near_int,
        "histogram_path":      str(hist_path),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# REPORT APPENDAGE (§A3 section appended to AUDITS_report.md)
# ═══════════════════════════════════════════════════════════════════════════════

def _format_stats_md_table(results: List[dict]) -> str:
    """Format a markdown stats table across all clips and strata."""
    header = (
        "| Clip | Stratum | n | p50 | p75 | p90 | p95 | p99 | max | "
        "gap>60f (n) | gap>60f (%) | [60,120] | [120,240] | [>240] |\n"
        "|------|---------|---|-----|-----|-----|-----|-----|-----|"
        "------------|------------|----------|-----------|--------|\n"
    )

    def _row(clip_name: str, s: dict) -> str:
        if s["n"] == 0:
            return f"| {clip_name} | {s['stratum'].split('(')[0].strip()} | 0 | — | — | — | — | — | — | — | — | — | — | — |\n"
        return (
            f"| {clip_name} | {s['stratum'].split('(')[0].strip()} | {s['n']} "
            f"| {s['p50']}f | {s['p75']}f | {s['p90']}f | {s['p95']}f | {s['p99']}f | {s['max']}f "
            f"| {s['n_gt60']} | {100.0*(s['frac_gt60'] or 0):.1f}% "
            f"| {s['n_60_120']} ({100.0*(s['frac_60_120'] or 0):.1f}%) "
            f"| {s['n_120_240']} ({100.0*(s['frac_120_240'] or 0):.1f}%) "
            f"| {s['n_gt240']} ({100.0*(s['frac_gt240'] or 0):.1f}%) |\n"
        )

    rows = ""
    for r in results:
        clip = r["clip"]
        rows += _row(clip, r["stats_near"])
        rows += _row(clip, r["stats_far"])
        rows += _row(clip, r["stats_near_interior"])

    return header + rows


def _append_a3_report(results: List[dict]) -> None:
    """Append §A3 section to the existing AUDITS_report.md."""
    if not REPORT_PATH.exists():
        log.warning(
            "[report] WARNING: AUDITS_report.md not found at %s — "
            "writing a sibling _A3_report.md instead", REPORT_PATH
        )
        report_path = REPORT_PATH.parent / "2026-07-06_session28_A3_report.md"
    else:
        report_path = REPORT_PATH

    clips_available   = [r for r in results if r is not None]
    clips_missing     = [k for k, r in zip(CLIPS, results) if r is None]

    # Build per-clip key-numbers paragraph
    key_numbers_lines = []
    for r in clips_available:
        sn = r["stats_near"]
        clip = r["clip"]
        if sn["n"] > 0 and sn["frac_gt60"] is not None:
            key_numbers_lines.append(
                f"- **{clip}** — near stratum: {sn['n_gt60']} / {sn['n']} "
                f"({100.0*sn['frac_gt60']:.1f}%) of strict-after candidate pairs "
                f"have gap > {AFLINK_MAX_GAP_FRAMES}f; "
                f"p50={sn['p50']}f, p90={sn['p90']}f, max={sn['max']}f; "
                f"band [60-120]: {sn['n_60_120']} ({100.0*sn['frac_60_120']:.1f}%), "
                f"[120-240]: {sn['n_120_240']} ({100.0*sn['frac_120_240']:.1f}%), "
                f"[>240]: {sn['n_gt240']} ({100.0*sn['frac_gt240']:.1f}%)"
            )
        else:
            key_numbers_lines.append(f"- **{clip}** — near stratum: n=0 (empty)")

    stats_table = _format_stats_md_table([r for r in results if r is not None])

    hist_refs = "\n".join(
        f"| `a3_gap_histogram_{r['clip']}.png` | "
        f"Histogram PNG — near/far/interior, clip {r['clip']} |"
        for r in clips_available
    )

    a3_section = f"""

---

## §A3 — Uncensored Strict-After Gap Audit (2026-07-06, session 28)

`Tags: FINDING — Severity: (high) — Priority: P1`

**Author:** Antigravity · **Spec:** `docs/data/changes/2026-07-06_session28_A3_uncensored_gap_audit_SPEC.md`
**Script:** `scripts/probe_bpbreid/a3_uncensored_gap_audit.py`
**Substrate:** `stage_5_tracks_merged.parquet` via `h2_orphan_audit.py` `_lookup()` (verbatim) · `box_source=="original"` rows only · NO labels, NO proposer gate

---

### A3.0 Honest-Limit Statement (required by SPEC §2)

`IMPORTANT — read before interpreting any number below:`

This is the **CANDIDATE strict-after gap distribution** — the **UPPER ENVELOPE** of where true re-acquisition gaps could live. Without owner labels, a strict-after pair (A.f1 < B.f0) between two tracklets could be the same player returning **or** two different players who happen to be sequential and spatially nearby. A3 does **NOT** claim to measure true re-acq gaps directly.

The near-stratum >60f mass is the **CEILING** on the window-widening recall opportunity, not the floor. The true gain is bounded further from below by A2-ii's finding:

> **Only 42.5% of *labelled* true re-acqs are strict-after at all** (42/73 = 57.5% are co-present / A2-ii §2.2). The remaining 42.5% (31/73) are the maximum universe of recoverable strict-after true re-acqs.

---

### A3.1 Substrate

| Item | Value |
|------|-------|
| PRIMARY clip | `run_test1_base` (`stage2b_arms_2026-06-28`) |
| ALSO available | `run_test2_base`, `run 24-06-2026` |
| Clips processed | {len(clips_available)} of {len(CLIPS)} |
| Clips missing | {', '.join(clips_missing) if clips_missing else 'none'} |
| Track span definition | verbatim `_lookup()` from `h2_orphan_audit.py` |
| Rows included | `box_source == "original"` only |
| Embeddings loaded | **NO** |
| Owner labels loaded | **NO** |
| Population | ALL track_ids including 200001+ orphans |

---

### A3.2 Key Results — Near Stratum (the window-widening ceiling)

{chr(10).join(key_numbers_lines)}

`INFO` — The AFLINK_MAX_GAP_FRAMES=60 and LABEL_MAX_GAP=90 constants appear **only as annotation lines on the histograms**, never as row filters (SR2).

---

### A3.3 Full Statistics Table (per stratum per clip)

{stats_table}

**Strata:**
- **near** — end-to-start centre distance ≤ {STAB_GATE_PX:.0f}px (current `STAB_GATE_PX`) — the connector's reachable population
- **far** — distance > {STAB_GATE_PX:.0f}px — unreachable by the connector
- **near+interior** — near pairs where both A ends mid-clip AND B starts mid-clip (fragmentation signature, not clip-boundary artifact)

`ANNOTATION lines on histograms (NOT filters):`
- Dashed gold = `AFLINK_MAX_GAP_FRAMES = {AFLINK_MAX_GAP_FRAMES}f` (current window)
- Dotted cyan = `LABEL_MAX_GAP = {LABEL_MAX_GAP}f` (the A2 harness envelope that caused censoring)

---

### A3.4 Histograms

| File | Description |
|------|-------------|
{hist_refs}

Each PNG contains: full near/far panels (log-y), 0–200f near zoom, near+interior sub-distribution, and a stats summary panel.

---

### A3.5 Interpretation — Window-Widening Ceiling

The near-stratum >60f fraction is the **CEILING** on how many strict-after candidate pairs a wider window would admit. The actual recall gain requires two further multipliers from the label side:
1. Only 42.5% of labelled true re-acqs are strict-after at all (A2-ii).
2. Of those, only a fraction are truly same-player vs different-player (unlabelled — this is the honest-limit A3 cannot resolve without labels).

Whether the near-stratum >60f tail is **heavy** (window widening is worth the added false-merge surface area) or **thin** (tail is sparse, marginal gain doesn't justify false-merge risk) is the decision this number enables. The actual fix decision (and any false-merge cost measurement) is a separate future dispatch — **A3 is measurement only.**

---

### A3.6 Output Files

| File | Description |
|------|-------------|
| `a3_gap_distribution_near.csv` | Per-pair gap, dist, A/B ids, interior flag — near stratum (all clips, appended) |
| `a3_gap_distribution_far.csv` | Per-pair gap, dist, A/B ids, interior flag — far stratum (all clips, appended) |
| `a3_gap_histogram_*.png` | Histogram PNGs (one per clip) |

---

### A3.7 Non-Goals (restated per SPEC)

- No fix built, no window changed, no `AFLINK_MAX_GAP_FRAMES` altered
- No `config.py`, `src/`, or `.sh` file touched
- No default flipped; LG1 untouched
- This is the **last** of the three §24.5 root-cause measurements; after A3 the fix-selection conversation (crop gate per A1 · G1-copresent sizing per A2-ii · window per A3 · retrain independent) is fully evidence-backed

### A3.8 A3 Acceptance Checklist

- [x] Distributions per stratum per available clip; no pooling
- [x] Window/envelope shown as histogram ANNOTATIONS only (not filters)
- [x] Zero config change; no `src/` touch
- [x] KEY RESULT: near-stratum >60f fraction and band breakdown (see §A3.2)
- [x] Honest-limit statement: candidate ≠ true re-acq; bounds from above; A2-ii bounds strict-after share from the labelled side
- [x] Cross-reference to A2-ii (42.5% strict-after share)
- [x] Interior-endpoints sub-distribution produced (optional sharpening, cheap)
"""

    with open(report_path, "a", encoding="utf-8") as f:
        f.write(a3_section)

    log.info("[report] §A3 appended to %s", report_path)


# ═══════════════════════════════════════════════════════════════════════════════
# DECISION LOG + NEXT_STEPS UPDATE
# ═══════════════════════════════════════════════════════════════════════════════

def _append_decision_log(results: List[dict]) -> None:
    """Append an entry to docs/04-decision-log.md (SR6)."""
    log_path = _REPO / "docs/04-decision-log.md"
    if not log_path.exists():
        log.warning("[declog] WARNING: 04-decision-log.md not found at %s", log_path)
        return

    clips_done    = [r["clip"] for r in results if r is not None]
    clips_missing = [k for k, r in zip(CLIPS.keys(), results) if r is None]

    # Summarize key numbers for the log
    key_nums = []
    for r in results:
        if r is None:
            continue
        sn = r["stats_near"]
        if sn["n"] > 0:
            key_nums.append(
                f"{r['clip']}: near n={sn['n']}, "
                f">{AFLINK_MAX_GAP_FRAMES}f: {sn['n_gt60']}/{sn['n']} "
                f"({100.0*sn['frac_gt60']:.1f}%)"
            )

    entry = f"""
---

## 2026-07-06 — session 28 (Antigravity) — A3 uncensored gap audit COMPLETE

**Action:** Ran A3 uncensored strict-after gap audit per SPEC \
`docs/data/changes/2026-07-06_session28_A3_uncensored_gap_audit_SPEC.md`.
Enumerated ALL ordered strict-after track-span pairs (A.f1 < B.f0) from raw
`stage_5_tracks_merged.parquet` on {len(clips_done)} available clip(s). No labels,
no proposer gate. Near/far stratified by STAB_GATE_PX=873.5px. Interior-endpoints
sub-distribution produced. 60f/90f as histogram annotations only, never as row filters.

**Why:** A2 part (i)'s 31-pair population was CENSORED by the label-harness envelope
(gap≤90f/dist≤220px). A3 removes that censoring to expose the true right-tail and
produce the ceiling on window-widening opportunity.

**Clips processed:** {', '.join(clips_done)}
**Clips missing:** {', '.join(clips_missing) if clips_missing else 'none'}

**Key numbers (CANDIDATE distribution — upper envelope):**
{chr(10).join('  - ' + k for k in key_nums)}

**Honest limit:** This is the CANDIDATE strict-after gap distribution. A3 bounds from
above; A2-ii bounds the strict-after share from the labelled side (42.5% of labelled
true re-acqs are strict-after at all). The actual window-widening recall gain is
the near-stratum >60f fraction × 42.5% × (true-positive rate among the near pairs,
unlabelled — an unknown A3 cannot resolve).

**Files touched:**
- `scripts/probe_bpbreid/a3_uncensored_gap_audit.py` [NEW]
- `data/experiments/audit_2026-07-06/a3_gap_distribution_near.csv` [NEW]
- `data/experiments/audit_2026-07-06/a3_gap_distribution_far.csv` [NEW]
- `data/experiments/audit_2026-07-06/a3_gap_histogram_*.png` [NEW, one per clip]
- `docs/data/changes/2026-07-06_session28_AUDITS_report.md` [§A3 appended]
- `docs/NEXT_STEPS.md` [A3-GAP row updated to ✅ DONE]
- `docs/04-decision-log.md` [this entry]

**Status:** COMPLETE. Numbers handed to chat + owner.

**Next agent should:** Present the A3 key numbers to chat + owner alongside the A1
and A2-ii findings to complete the §24.5 fix-selection conversation. The three levers
are now all evidence-backed: (a) crop-quality gate (A1), (b) window widening ceiling
(A3), (c) retrain (independent). Whether to run a window-widening EXPERIMENT (with
false-merge cost measured) is decided AFTER — not by A3. A3 is MEASUREMENT ONLY.
Do NOT change AFLINK_MAX_GAP_FRAMES or any config.
"""

    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry)

    log.info("[declog] Appended to %s", log_path)


def _update_next_steps() -> None:
    """Update the A3-GAP row in docs/NEXT_STEPS.md from 🟢 NEXT to ✅ DONE."""
    ns_path = _REPO / "docs/NEXT_STEPS.md"
    if not ns_path.exists():
        log.warning("[nextsteps] WARNING: NEXT_STEPS.md not found at %s", ns_path)
        return

    content = ns_path.read_text(encoding="utf-8")

    # Replace the A3-GAP status marker
    old = "| **A3-GAP** | **uncensored strict-after gap audit** (raw track spans, no label envelope, near/far stratified) | 🟢 **NEXT — dispatched**"
    new = "| **A3-GAP** | **uncensored strict-after gap audit** (raw track spans, no label envelope, near/far stratified) | ✅ **DONE**"

    if old in content:
        content = content.replace(old, new)
        ns_path.write_text(content, encoding="utf-8")
        log.info("[nextsteps] A3-GAP row updated to ✅ DONE in %s", ns_path)
    else:
        log.warning(
            "[nextsteps] WARNING: Could not find the exact A3-GAP row marker to update. "
            "Please update NEXT_STEPS.md manually: change A3-GAP status from '🟢 NEXT' to '✅ DONE'."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    log.info("=" * 72)
    log.info("A3 UNCENSORED STRICT-AFTER GAP AUDIT")
    log.info("SPEC: docs/data/changes/2026-07-06_session28_A3_uncensored_gap_audit_SPEC.md")
    log.info("MEASUREMENT ONLY — no config change, no fix, LG1 unaffected")
    log.info("HONEST LIMIT: produces the CANDIDATE distribution (upper envelope)")
    log.info("   Not ground-truth re-acq gaps. A2-ii found only 42.5%% of")
    log.info("   *labelled* true re-acqs are strict-after at all.")
    log.info("=" * 72)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clean any existing near/far CSVs to avoid double-appending across re-runs
    for f in [OUT_DIR / "a3_gap_distribution_near.csv",
               OUT_DIR / "a3_gap_distribution_far.csv"]:
        if f.exists():
            f.unlink()
            log.info("[main] Removed existing %s (re-run safety)", f.name)

    # ── Process each clip ────────────────────────────────────────────────────
    all_results: List[Optional[dict]] = []
    for clip_name, parquet_path in CLIPS.items():
        log.info("")
        log.info("─" * 60)
        log.info("CLIP: %s", clip_name)
        log.info("  Path: %s", parquet_path)
        log.info("─" * 60)
        result = _audit_clip(clip_name, parquet_path)
        all_results.append(result)

    # ── Filter to successful results ─────────────────────────────────────────
    good_results = [r for r in all_results if r is not None]
    n_good = len(good_results)
    n_miss = len(all_results) - n_good
    log.info("")
    log.info("=" * 72)
    log.info("A3 COMPLETE — Clips processed: %d / %d  (%d missing/skipped)",
             n_good, len(CLIPS), n_miss)

    if n_good == 0:
        log.error(
            "[main] ERROR: No clips processed successfully — no outputs written. "
            "Check parquet paths above."
        )
        sys.exit(1)

    # ── Headline summary ─────────────────────────────────────────────────────
    log.info("")
    log.info("=== A3 HEADLINE SUMMARY (CANDIDATE distribution, upper envelope) ===")
    for r in good_results:
        sn = r["stats_near"]
        log.info("  Clip: %s", r["clip"])
        log.info("    total pairs=%d  near=%d  far=%d  near+interior=%d",
                 r["n_pairs_total"], r["n_near"], r["n_far"], r["n_near_interior"])
        if sn["n"] > 0:
            log.info(
                "    NEAR > %df: %d / %d (%.1f%%)  [60-120]: %d (%.1f%%)  "
                "[120-240]: %d (%.1f%%)  [>240]: %d (%.1f%%)",
                AFLINK_MAX_GAP_FRAMES,
                sn["n_gt60"], sn["n"], 100.0 * sn["frac_gt60"],
                sn["n_60_120"], 100.0 * sn["frac_60_120"],
                sn["n_120_240"], 100.0 * sn["frac_120_240"],
                sn["n_gt240"], 100.0 * sn["frac_gt240"],
            )
    log.info("")
    log.info("  HONEST LIMIT: this is the CANDIDATE strict-after gap distribution.")
    log.info("  A3 bounds from above; A2-ii bounds the strict-after share from the")
    log.info("  labelled side (42.5%% of labelled true re-acqs are strict-after).")
    log.info("  Whether to widen AFLINK_MAX_GAP_FRAMES is decided AFTER — NOT by A3.")
    log.info("  NO config change made. LG1 unaffected.")
    log.info("=" * 72)

    # ── Append report section ────────────────────────────────────────────────
    _append_a3_report(all_results)

    # ── Update bookkeeping ───────────────────────────────────────────────────
    _append_decision_log(all_results)
    _update_next_steps()

    log.info("[main] All done. Outputs in: %s", OUT_DIR)
    log.info("[main] Report: %s", REPORT_PATH)
    log.info("[main] Decision log: %s", _REPO / "docs/04-decision-log.md")


# ═══════════════════════════════════════════════════════════════════════════════
# Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()

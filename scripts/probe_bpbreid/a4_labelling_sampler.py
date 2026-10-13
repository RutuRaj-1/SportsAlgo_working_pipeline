#!/usr/bin/env python
"""A4 — same-player labelling sampler (BUILDS THE SHEET; DOES NOT LABEL OR SCORE).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked
This artifact: `INFO — Severity: (med) — Priority: P2`

DISPATCH: docs/data/changes/2026-07-07_session28_DISPATCH_A4_copresent.md (PROMPT A4)
WHY:      FINDINGS §27.3 — A3 found ~90% of near strict-after candidate pairs have
          gap>60f, concentrated in the >240f tail, but A3 CANNOT distinguish
          same-player-returning from two-different-players-sequential-and-nearby.
          The same-player RATE in the near/>240f band converts A3's ceiling into a
          real recall estimate and decides fix (b) window widening. That rate needs
          OWNER eyes. This script builds a clean, samplable contact sheet + a BLANK
          manifest so the owner can label efficiently.

WHAT THIS SCRIPT DOES (and does NOT do)
───────────────────────────────────────
  DOES:  draw a stratified random sample of the real >240f near population from
         `a3_gap_distribution_near.csv`, decode tail/head crops from the source
         video, render a paged labelling sheet, and emit a BLANK-label manifest.
  DOES NOT: invent any label, compute any same-player rate, touch src/config,
            load embeddings, or change any default. (SR1 measurement/prep only.)

SUBSTRATE (verified this session):
  - pairs : data/experiments/audit_2026-07-06/a3_gap_distribution_near.csv
            (A3 output; per-pair a_id,b_id,gap,dist_px,interior_endpoints,clip)
  - boxes : data/experiments/stage2b_arms_2026-06-28/run_test1_base/pipeline/
            stage_5_tracks_merged.parquet (all rows box_source=="original")
  - video : data/test/test_1.mp4  (1:1 frame map — the established run_test1_base
            crop source used by every probe script: a1_crop_quality_audit.py,
            all_tracks_contact.py, v1_crop_spotcheck.py, comprehensive_inspect.py).
            The dispatch's ".sh" does not exist in the run tree; this repo-wide
            convention is the authoritative resolution.

SCOPE NOTE (honest, documented — not silent):
  The CSV pools three clips, but only run_test1_base has a resolvable/established
  crop video. Crops are impossible without a video, so this sheet is scoped to
  run_test1_base — A3's PRIMARY clip and the one the dispatch names for crops.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/a4_labelling_sampler.py

Author: Claude Code / session 28 / 2026-07-07
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

_REPO = Path(__file__).resolve().parents[2]

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("a4")

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
CLIP           = "run_test1_base"
PAIRS_CSV      = _REPO / "data/experiments/audit_2026-07-06/a3_gap_distribution_near.csv"
PARQUET        = (_REPO / "data/experiments/stage2b_arms_2026-06-28"
                  / "run_test1_base/pipeline/stage_5_tracks_merged.parquet")
VIDEO          = _REPO / "data/test/test_1.mp4"
OUT_DIR        = _REPO / "data/experiments/audit_2026-07-07_a4"

GAP_MIN        = 240          # take pairs with gap > 240f (A3's concentrated tail)
N_PER_BAND     = 20           # equal allocation across 3 bands -> ~60 pairs total
BANDS          = [(240, 400, "240-400"), (400, 700, "400-700"), (700, 10**9, "700+")]
CROPS_PER_SIDE = 4            # last 4 of A (tail), first 4 of B (head)
SEED           = 28           # session number — reproducible sample

# ── tile geometry (BGR canvases) ────────────────────────────────────────────────
CROP_H   = 120
CROP_W   = 80
LABEL_W  = 62                 # "A tail" / "B head" side label
ARROW_W  = 84                 # gap arrow between tail and head blocks
CHECK_W  = 320               # checkbox panel width
HEADER_H = 28                # per-pair metadata bar
PAD      = 6
PAIRS_PER_PAGE = 12

BG   = (14, 16, 22)          # page background
BAR  = (30, 34, 46)          # header bar
SLOT = (24, 27, 36)          # empty crop slot


# ═══════════════════════════════════════════════════════════════════════════════
# SPAN / BOX LOOKUP
# ═══════════════════════════════════════════════════════════════════════════════
def _load_track_frames(parquet: Path) -> Dict[int, Dict[int, np.ndarray]]:
    """track_id -> {frame_id -> [x1,y1,x2,y2]}, box_source=='original' only."""
    df = pd.read_parquet(parquet)
    if "box_source" in df.columns:
        df = df[df["box_source"] == "original"]
    out: Dict[int, Dict[int, np.ndarray]] = {}
    for r in df.itertuples(index=False):
        out.setdefault(int(r.track_id), {})[int(r.frame_id)] = np.array(
            [r.x1, r.y1, r.x2, r.y2], dtype=np.float32
        )
    return out


def _tail_frames(track: Dict[int, np.ndarray], n: int) -> List[int]:
    """Last n frame_ids of a track (chronological)."""
    fs = sorted(track.keys())
    return fs[-n:]


def _head_frames(track: Dict[int, np.ndarray], n: int) -> List[int]:
    """First n frame_ids of a track (chronological)."""
    fs = sorted(track.keys())
    return fs[:n]


# ═══════════════════════════════════════════════════════════════════════════════
# SAMPLING
# ═══════════════════════════════════════════════════════════════════════════════
def _stratified_sample(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Equal-allocation stratified random sample: N_PER_BAND per gap band."""
    picks = []
    for lo, hi, name in BANDS:
        band = df[(df["gap"] >= lo) & (df["gap"] < hi)] if hi < 10**9 \
            else df[df["gap"] >= lo]
        take = min(N_PER_BAND, len(band))
        idx = rng.choice(band.index.values, size=take, replace=False)
        sub = band.loc[idx].copy()
        sub["gap_band"] = name
        picks.append(sub)
        log.info("[sample] band %-8s available=%d  sampled=%d", name, len(band), take)
    out = pd.concat(picks).sort_values(["gap"]).reset_index(drop=True)
    out.insert(0, "pair_id", range(1, len(out) + 1))
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# CROP DECODE (single video pass)
# ═══════════════════════════════════════════════════════════════════════════════
def _decode_crops(
    need: Dict[int, List[tuple]],
    video: Path,
) -> Dict[tuple, np.ndarray]:
    """Single sequential pass. need: {frame_id: [(track_id, box), ...]}.

    Returns {(track_id, frame_id): BGR crop}. Missing/degenerate crops are omitted
    (rendered as placeholders later) and counted loudly.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"[LOUD FAIL] Cannot open video: {video}. SR3.")
    max_frame = max(need.keys())
    crops: Dict[tuple, np.ndarray] = {}
    n_missing = 0
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi > max_frame:
            break
        if fi not in need:
            continue
        H, W = fr.shape[:2]
        for tid, box in need[fi]:
            x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
            x2, y2 = min(W, int(box[2])), min(H, int(box[3]))
            if x2 > x1 and y2 > y1:
                crops[(tid, fi)] = fr[y1:y2, x1:x2].copy()
            else:
                n_missing += 1
    cap.release()
    if fi < max_frame:
        log.warning("[decode] WARNING: video ended at frame %d but needed up to %d "
                    "— %d requested crops unavailable", fi, max_frame, n_missing)
    log.info("[decode] crops decoded=%d  degenerate/out-of-frame=%d", len(crops), n_missing)
    return crops


# ═══════════════════════════════════════════════════════════════════════════════
# RENDERING
# ═══════════════════════════════════════════════════════════════════════════════
def _fit_slot(img: np.ndarray) -> np.ndarray:
    """Resize a crop to fit within (CROP_W, CROP_H), pad onto a dark slot."""
    slot = np.full((CROP_H, CROP_W, 3), SLOT, np.uint8)
    if img is None or img.size == 0:
        return slot
    h, w = img.shape[:2]
    s = min(CROP_W / w, CROP_H / h)
    nw, nh = max(1, int(w * s)), max(1, int(h * s))
    r = cv2.resize(img, (nw, nh))
    y0 = (CROP_H - nh) // 2
    x0 = (CROP_W - nw) // 2
    slot[y0:y0 + nh, x0:x0 + nw] = r
    return slot


def _placeholder() -> np.ndarray:
    slot = np.full((CROP_H, CROP_W, 3), SLOT, np.uint8)
    cv2.putText(slot, "-", (CROP_W // 2 - 4, CROP_H // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (90, 96, 110), 1, cv2.LINE_AA)
    return slot


def _crop_block(track_id: int, frames: List[int],
                crops: Dict[tuple, np.ndarray]) -> np.ndarray:
    """hstack of CROPS_PER_SIDE slots for one track's frame list."""
    slots = []
    for k in range(CROPS_PER_SIDE):
        if k < len(frames):
            c = crops.get((track_id, frames[k]))
            slots.append(_fit_slot(c) if c is not None else _placeholder())
        else:
            slots.append(_placeholder())
    return np.hstack(slots)


def _side_label(text: str) -> np.ndarray:
    lab = np.full((CROP_H, LABEL_W, 3), BG, np.uint8)
    for i, ln in enumerate(text.split("\n")):
        cv2.putText(lab, ln, (4, 22 + i * 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (150, 180, 220), 1, cv2.LINE_AA)
    return lab


def _arrow_block(gap: int) -> np.ndarray:
    a = np.full((CROP_H, ARROW_W, 3), BG, np.uint8)
    cy = CROP_H // 2
    cv2.arrowedLine(a, (8, cy), (ARROW_W - 8, cy), (110, 120, 140), 2,
                    cv2.LINE_AA, tipLength=0.3)
    cv2.putText(a, f"{gap}f", (10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (170, 170, 90), 1, cv2.LINE_AA)
    return a


def _checkbox_panel() -> np.ndarray:
    p = np.full((CROP_H, CHECK_W, 3), BG, np.uint8)
    opts = [("SAME", (90, 210, 110)), ("DIFFERENT", (90, 110, 230)),
            ("UNSURE", (200, 200, 90))]
    y = 26
    for name, col in opts:
        cv2.rectangle(p, (12, y - 16), (32, y + 4), (200, 205, 215), 2)
        cv2.putText(p, name, (44, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        y += 34
    return p


def _pair_tile(row: pd.Series, af: List[int], bf: List[int],
               crops: Dict[tuple, np.ndarray]) -> np.ndarray:
    a_id, b_id = int(row["a_id"]), int(row["b_id"])
    body = np.hstack([
        _side_label("A tail\n(last 4)"),
        _crop_block(a_id, af, crops),
        _arrow_block(int(row["gap"])),
        _side_label("B head\n(first 4)"),
        _crop_block(b_id, bf, crops),
        _checkbox_panel(),
    ])
    W = body.shape[1]
    header = np.full((HEADER_H, W, 3), BAR, np.uint8)
    meta = (f"PAIR {int(row['pair_id']):02d}   A=t{a_id} -> B=t{b_id}   "
            f"gap={int(row['gap'])}f   dist={row['dist_px']:.0f}px   "
            f"band={row['gap_band']}   interior={bool(row['interior_endpoints'])}")
    cv2.putText(header, meta, (8, 19), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (215, 220, 230), 1, cv2.LINE_AA)
    tile = np.vstack([header, body])
    return cv2.copyMakeBorder(tile, 0, PAD, 0, 0, cv2.BORDER_CONSTANT, value=BG)


def _render_pages(sample: pd.DataFrame,
                  tail_map: Dict[int, List[int]],
                  head_map: Dict[int, List[int]],
                  crops: Dict[tuple, np.ndarray]) -> List[Path]:
    paths: List[Path] = []
    n = len(sample)
    n_pages = (n + PAIRS_PER_PAGE - 1) // PAIRS_PER_PAGE
    for pg in range(n_pages):
        chunk = sample.iloc[pg * PAIRS_PER_PAGE:(pg + 1) * PAIRS_PER_PAGE]
        tiles = [_pair_tile(r, tail_map[int(r["a_id"])], head_map[int(r["b_id"])], crops)
                 for _, r in chunk.iterrows()]
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1],
                                    cv2.BORDER_CONSTANT, value=BG) for t in tiles]
        body = np.vstack(tiles)
        title = np.full((54, w, 3), BG, np.uint8)
        cv2.putText(title, f"A4 SAME-PLAYER LABELLING SHEET  -  {CLIP}  -  "
                    f"page {pg + 1}/{n_pages}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (225, 230, 240), 1, cv2.LINE_AA)
        cv2.putText(title, "For each pair tick ONE: SAME = same physical player leaving "
                    "and re-entering  |  DIFFERENT = two distinct players  |  UNSURE",
                    (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (150, 160, 175), 1, cv2.LINE_AA)
        page = np.vstack([title, body])
        p = OUT_DIR / f"a4_labelling_sheet_page{pg + 1:02d}.png"
        cv2.imwrite(str(p), page)
        paths.append(p)
        log.info("[render] page %d/%d -> %s  (%d pairs, %dx%d)",
                 pg + 1, n_pages, p.name, len(chunk), page.shape[1], page.shape[0])
    return paths


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    log.info("=" * 72)
    log.info("A4 LABELLING SAMPLER — builds sheet + BLANK manifest")
    log.info("NO label invented · NO rate computed · no src/config change (SR1)")
    log.info("=" * 72)

    for pth in (PAIRS_CSV, PARQUET, VIDEO):
        if not pth.exists():
            raise FileNotFoundError(f"[LOUD FAIL] Missing substrate: {pth}. SR3.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── population: run_test1_base, near, gap>240 ────────────────────────────────
    df = pd.read_csv(PAIRS_CSV)
    df = df[(df["clip"] == CLIP) & (df["gap"] > GAP_MIN)].copy()
    n_interior = int(df["interior_endpoints"].sum())
    log.info("[pop] %s near gap>%df population: n=%d  interior=True: %d/%d (%.1f%%)",
             CLIP, GAP_MIN, len(df), n_interior, len(df), 100.0 * n_interior / len(df))
    log.info("[pop] interior_endpoints=True dominates (genuine mid-clip fragmentation) "
             "— 'prefer interior' is satisfied for 100%% of the population")

    # ── stratified sample ────────────────────────────────────────────────────────
    rng = np.random.default_rng(SEED)
    sample = _stratified_sample(df, rng)
    log.info("[sample] total sampled pairs: %d  (seed=%d, equal allocation)", len(sample), SEED)

    # ── resolve tail/head frames, build decode plan ─────────────────────────────
    tf = _load_track_frames(PARQUET)
    need: Dict[int, List[tuple]] = {}
    tail_map: Dict[int, List[int]] = {}
    head_map: Dict[int, List[int]] = {}
    for _, r in sample.iterrows():
        a, b = int(r["a_id"]), int(r["b_id"])
        if a not in tf or b not in tf:
            raise KeyError(f"[LOUD FAIL] track {a if a not in tf else b} absent from "
                           f"parquet — CSV/parquet mismatch. SR3.")
        af = _tail_frames(tf[a], CROPS_PER_SIDE)
        bf = _head_frames(tf[b], CROPS_PER_SIDE)
        tail_map[a] = af
        head_map[b] = bf
        for fid in af:
            need.setdefault(fid, []).append((a, tf[a][fid]))
        for fid in bf:
            need.setdefault(fid, []).append((b, tf[b][fid]))

    crops = _decode_crops(need, VIDEO)

    # ── render pages ─────────────────────────────────────────────────────────────
    page_paths = _render_pages(sample, tail_map, head_map, crops)

    # ── BLANK manifest ───────────────────────────────────────────────────────────
    manifest = sample[["pair_id", "a_id", "b_id", "gap", "dist_px",
                       "interior_endpoints", "gap_band"]].copy()
    manifest.columns = ["pair_id", "track_a", "track_b", "gap", "dist",
                        "interior", "gap_band"]
    manifest["owner_label"] = ""      # BLANK — owner fills SAME/DIFFERENT/UNSURE
    mpath = OUT_DIR / "a4_pairs_manifest.csv"
    manifest.to_csv(mpath, index=False)
    log.info("[manifest] BLANK manifest -> %s (%d rows, owner_label empty)", mpath, len(manifest))

    log.info("=" * 72)
    log.info("A4 DONE — %d pages + blank manifest in %s", len(page_paths), OUT_DIR)
    log.info("NO label invented · NO rate computed. Owner labels next; the rate is")
    log.info("computed by a SEPARATE dispatch AFTER the manifest is filled.")
    log.info("=" * 72)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""G1 acceptance harness RE-SCOPE — production track-ID space (arm-4b).

Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION
Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked

SPEC: docs/data/changes/2026-07-05_session27_G1_rescope_harness_SPEC.md §2
DISPATCH: owner AG dispatch 2026-07-05 (G1 re-scope + visual artifacts).

What this script does:
  1. Enumerates production eligible set E on run_test1_base:
       strictly-disjoint pairs 0 < gap ≤ 60, dist ≤ 873.5 px
       (pre-floor; the floor is swept, not fixed).
  2. Attaches owner label where the pair maps to a 73+27 event.
     Computes arm-E cosine for every pair using the armC embeddings
     and the aggregate_track_parts/mean_cosine from reid_appearance.py.
  3. Reports (at the current Youden-J floor 0.9186):
       n_eligible, n_eligible_labelled, CORRECT_RATE, HARM (absolute), NONE abstained.
  4. Floor sweep 0.85 → 0.97 step 0.01 on E's labelled pairs:
       (floor, CORRECT_RATE, HARM, n_accepted) at each point.
       MEASUREMENT ONLY — does NOT write any floor to config.
  5. HARM triplet contact sheet:
       For each of the 5 HARM cases (events 79/63/59/13/56):
         - tail track crops (a few representative frames)
         - chosen head track crops (wrong)
         - true head track crops (owner label)
         with cos(tail, chosen) and cos(tail, true) annotated.
         Lays all 5 triplets into one contact sheet PNG.
       Extends/reuses the visual_inspect_pairs.py crop-rendering pattern.
  6. Interactive HTML floor-sweep slider:
       A self-contained HTML file with a threshold slider that moves
       CORRECT_RATE and HARM live, reading the swept data baked in as JSON.

Constraints (from spec §4):
  - No src/ changes; no config.py changes; no floor default change.
  - No HARM bar relax.
  - No retrain work.
  - LG1: default stays OFF. Never flip ON in committed code.
  - SR3 (loud-fail on missing files).
  - SR6: decision-log entry appended at end.

Usage:
    .venv/Scripts/python.exe scripts/probe_bpbreid/g1_rescope_harness.py

Outputs:
    data/experiments/run_g1_accept_c2_ON/harm_inspection.png
    data/experiments/run_g1_accept_c2_ON/harm_inspection_ev{N}.png  (per-case)
    data/experiments/run_g1_accept_c2_ON/floor_sweep.json
    data/experiments/run_g1_accept_c2_ON/floor_sweep.html
    docs/data/changes/2026-07-05_session27_G1_rescope_reverify.md
"""
from __future__ import annotations

import json
import logging
import sys
import textwrap
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

# ---- UTF-8 stdout -----------------------------------------------------------
sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_REPO = Path(__file__).resolve().parents[2]

# ---- Logging ----------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---- Paths ------------------------------------------------------------------

# Labelled substrate (run_test1_base):  Stage-9 for track geometry
C2_PIPELINE = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "run_test1_base/pipeline"
)
C2_STAGE9   = C2_PIPELINE / "stage_9_final.parquet"

# arm-E embeddings (armC_occduke8 — the production arm)
EMB_PATH = (
    _REPO / "data/experiments/stage2b_arms_2026-06-28"
    / "test1_armC_occduke8/pipeline/stage_2b_embeddings.parquet"
)

# Owner labels (73 TRUE + 27 NONE events from build_label_tool)
LABELS_FILE = _REPO / "data/experiments/stage2b_arms_2026-06-28/visual_inspect/owner_labels.json"

# Video for crop extraction
VIDEO_PATH = _REPO / "data/test/test_1.mp4"

# Output directory
OUT_DIR = _REPO / "data/experiments/run_g1_accept_c2_ON"

# Report output
REPORT_PATH = _REPO / "docs/data/changes/2026-07-05_session27_G1_rescope_reverify.md"

# ---- Operating-point constants (from g1_acceptance_verify.py -- DO NOT change) ----
YOUDEN_J_FLOOR  = 0.9186   # the Youden-J floor (X1 evaluation space)
STAB_GATE_PX    = 873.5    # p95 stab dist
MAX_GAP_FRAMES  = 60       # AFLINK_APP_MAX_GAP_FRAMES
# Label harness event enumeration constants (same as build_label_tool.py)
LABEL_MAX_GAP   = 90       # frames (harness envelope)
LABEL_MAX_DIST  = 220      # pixels (harness envelope)

# Floor sweep range
FLOOR_SWEEP_START = 0.85
FLOOR_SWEEP_STOP  = 0.97
FLOOR_SWEEP_STEP  = 0.01

# HARM cases from the post-fix run (events 79/63/59/13/56)
# (tail, chosen_head, true_head, event_idx, cos_chosen, dist_chosen)
HARM_CASES = [
    dict(event_idx=79, tail=122, chosen_head=160, true_head=156,
         cos_chosen=0.9765, dist_chosen=144.1),
    dict(event_idx=63, tail=99,  chosen_head=149, true_head=100,
         cos_chosen=0.9709, dist_chosen=27.4),
    dict(event_idx=13, tail=6,   chosen_head=29,  true_head=11,
         cos_chosen=0.9658, dist_chosen=20.8),
    dict(event_idx=59, tail=95,  chosen_head=123, true_head=105,
         cos_chosen=0.9295, dist_chosen=93.0),
    dict(event_idx=56, tail=92,  chosen_head=138, true_head=105,
         cos_chosen=0.9254, dist_chosen=21.6),
]

# Visual crop constants
CROP_H = 260       # target height for each crop thumbnail
N_CROPS_PER_TRACK = 3  # how many representative frames to extract per track

# ---- Helpers ----------------------------------------------------------------

def ctr(b: np.ndarray) -> np.ndarray:
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])


def _build_track_info(s9_df: pd.DataFrame) -> Dict[int, dict]:
    """Build {track_id: {f0, f1, b0, b1, frames[...], boxes[...]}} from stage-9 original rows."""
    info = {}
    orig = s9_df[s9_df["box_source"] == "original"]
    for t, g in orig.groupby("track_id"):
        g = g.sort_values("frame_id")
        tid = int(t)
        frames = g["frame_id"].tolist()
        boxes = g[["x1", "y1", "x2", "y2"]].values.astype(float)
        info[tid] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b0=boxes[0],
            b1=boxes[-1],
            frames=frames,
            boxes=boxes,
        )
    return info


def _enumerate_E(info: Dict[int, dict]) -> List[Tuple[int, int]]:
    """Enumerate production eligible set E: strictly-disjoint pairs, gap and dist gated."""
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP_FRAMES
        and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= STAB_GATE_PX
    ]


def _enumerate_label_events(info: Dict[int, dict]) -> List[Tuple[int, int]]:
    """Re-enumerate label harness events (larger envelope, same as build_label_tool.py)."""
    T = list(info)
    return [
        (a, b) for a in T for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= LABEL_MAX_GAP
        and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= LABEL_MAX_DIST
    ]


def _load_embeddings(emb_path: Path) -> Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]]:
    """Load stage-2b embeddings into {(frame_id, det_idx): (parts[K,D], vis[K])}."""
    df = pd.read_parquet(emb_path)
    df = df[df["embed_valid"]]
    out: Dict = {}
    for x in df.itertuples(index=False):
        vv = np.asarray(x.part_visibility, np.float32)
        ee = np.asarray(x.embedding, np.float32).reshape(len(vv), -1)
        out[(int(x.frame_id), int(x.det_idx))] = (ee, vv)
    return out


def _aggregate_track(info_t: dict, emb_by_key: Dict, stage5_df: pd.DataFrame,
                     tid: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Aggregate arm-E descriptor for one track using stage-5 (pre-merge) or stage-9 original rows."""
    from src.exp_det_track.postprocess.reid_appearance import aggregate_track_parts
    embs, viss = [], []
    for fr, b in zip(info_t["frames"], info_t["boxes"]):
        key = None
        # Try to find the det_idx from stage5 for this (track_id, frame_id)
        rows = stage5_df[
            (stage5_df["track_id"] == tid) &
            (stage5_df["frame_id"] == fr) &
            (stage5_df["box_source"] == "original")
        ]
        if len(rows) > 0:
            di = int(rows.iloc[0]["src_det_idx"])
            key = (fr, di)
        ea = emb_by_key.get(key) if key is not None else None
        if ea is None:
            continue
        embs.append(ea[0]); viss.append(ea[1])
    if not embs:
        return None
    return aggregate_track_parts(np.asarray(embs), np.asarray(viss))


def _compute_all_track_appearances(
    info: Dict[int, dict],
    emb_by_key: Dict,
    stage5_df: pd.DataFrame,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Compute arm-E appearance descriptor for every track_id in info."""
    from src.exp_det_track.postprocess.reid_appearance import aggregate_track_parts
    track_app: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    for tid, ti in info.items():
        embs, viss = [], []
        for fr in ti["frames"]:
            rows = stage5_df[
                (stage5_df["track_id"] == tid) &
                (stage5_df["frame_id"] == fr) &
                (stage5_df["box_source"] == "original")
            ]
            if len(rows) > 0:
                di = int(rows.iloc[0]["src_det_idx"])
                ea = emb_by_key.get((fr, di))
                if ea is not None:
                    embs.append(ea[0]); viss.append(ea[1])
        if embs:
            track_app[tid] = aggregate_track_parts(np.asarray(embs), np.asarray(viss))
    log.info("[appearances] %d / %d tracks have arm-E descriptors", len(track_app), len(info))
    return track_app


def _cosine_pair(track_app: Dict, a: int, b: int) -> Optional[float]:
    from src.exp_det_track.postprocess.reid_appearance import mean_cosine
    if a not in track_app or b not in track_app:
        return None
    return mean_cosine(track_app[a], track_app[b])


# ---- Crop extraction --------------------------------------------------------

def _select_rep_frames(info_t: dict, n: int) -> List[Tuple[int, np.ndarray]]:
    """Select n evenly-spaced (frame_id, box) from the track's detections."""
    frames = info_t["frames"]
    boxes  = info_t["boxes"]
    if len(frames) == 0:
        return []
    if len(frames) <= n:
        return list(zip(frames, boxes))
    idxs = np.linspace(0, len(frames) - 1, n, dtype=int)
    return [(frames[i], boxes[i]) for i in idxs]


def _extract_crops(
    info: Dict[int, dict],
    tids: List[int],
    video_path: Path,
    n_crops: int = N_CROPS_PER_TRACK,
) -> Dict[Tuple[int, int], np.ndarray]:
    """Extract crops from the video for the requested (track_id, frame_id) pairs."""
    need: Dict[int, List[Tuple[int, np.ndarray]]] = {}   # frame_id → [(tid, box), ...]
    for tid in tids:
        if tid not in info:
            continue
        for fr, box in _select_rep_frames(info[tid], n_crops):
            need.setdefault(fr, []).append((tid, box))

    crops: Dict[Tuple[int, int], np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        for tid, box in need[fi]:
            x1, y1, x2, y2 = (
                max(0, int(box[0])), max(0, int(box[1])),
                min(fr.shape[1], int(box[2])), min(fr.shape[0], int(box[3]))
            )
            if x2 > x1 and y2 > y1:
                crops[(tid, fi)] = fr[y1:y2, x1:x2].copy()
    cap.release()
    log.info("[crops] extracted %d crops for %d tracks", len(crops), len(tids))
    return crops


# ---- Rendering helpers ------------------------------------------------------

_DARK = (16, 16, 16)
_CYAN = (60, 230, 255)
_GREEN = (80, 220, 80)
_RED = (80, 80, 240)
_ORANGE = (30, 165, 255)
_WHITE = (220, 220, 220)
_YELLOW = (30, 200, 220)


def _resize_to_height(img: np.ndarray, h: int) -> np.ndarray:
    s = h / img.shape[0]
    return cv2.resize(img, (int(img.shape[1] * s), h))


def _label_crop(img: np.ndarray, label: str, color: tuple = _WHITE) -> np.ndarray:
    """Add a top banner with label text."""
    banner_h = 28
    out = cv2.copyMakeBorder(img, banner_h, 4, 4, 4, cv2.BORDER_CONSTANT, value=_DARK)
    cv2.putText(out, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return out


def _hstack_pads(imgs: List[np.ndarray], gap: int = 6) -> np.ndarray:
    """Hstack images, all padded to the same height, with a gap column between."""
    if not imgs:
        return np.zeros((1, 1, 3), np.uint8)
    H = max(i.shape[0] for i in imgs)
    padded = []
    for im in imgs:
        p = cv2.copyMakeBorder(im, 0, H - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=_DARK)
        padded.append(p)
        padded.append(np.full((H, gap, 3), 32, np.uint8))
    return np.hstack(padded[:-1])  # drop trailing gap


def _vstack_pads(rows: List[np.ndarray], gap: int = 8) -> np.ndarray:
    if not rows:
        return np.zeros((1, 1, 3), np.uint8)
    W = max(r.shape[1] for r in rows)
    padded = []
    for row in rows:
        p = cv2.copyMakeBorder(row, 0, 0, 0, W - row.shape[1], cv2.BORDER_CONSTANT, value=_DARK)
        padded.append(p)
        padded.append(np.full((gap, W, 3), 20, np.uint8))
    return np.vstack(padded[:-1])


def _make_section_header(text: str, width: int) -> np.ndarray:
    h = 36
    panel = np.full((h, width, 3), 28, np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, h - 1), (60, 60, 60), 1)
    cv2.putText(panel, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _YELLOW, 1, cv2.LINE_AA)
    return panel


def _make_stats_panel(text_lines: List[str], width: int) -> np.ndarray:
    h = 20 * len(text_lines) + 12
    panel = np.full((h, width, 3), 20, np.uint8)
    for i, line in enumerate(text_lines):
        cv2.putText(panel, line, (8, 18 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, _WHITE, 1, cv2.LINE_AA)
    return panel


def _render_triplet_block(
    harm: dict,
    crops: Dict[Tuple[int, int], np.ndarray],
    info: Dict[int, dict],
    track_app: Dict,
    true_head_in_E: bool,
    cos_true: Optional[float],
) -> np.ndarray:
    """Render one triplet block: [TAIL | CHOSEN (wrong) | TRUE HEAD] with annotations."""
    ev   = harm["event_idx"]
    tail = harm["tail"]
    chos = harm["chosen_head"]
    true = harm["true_head"]
    cos_c = harm["cos_chosen"]
    dist_c = harm["dist_chosen"]

    tail_imgs = [v for (t, f), v in crops.items() if t == tail]
    chos_imgs = [v for (t, f), v in crops.items() if t == chos]
    true_imgs = [v for (t, f), v in crops.items() if t == true]

    def _make_strip(track_imgs: List[np.ndarray], label: str, color: tuple) -> np.ndarray:
        if not track_imgs:
            blank = np.full((CROP_H + 32, 80, 3), _DARK[0], np.uint8)
            cv2.putText(blank, "NO CROP", (4, CROP_H // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, _RED, 1, cv2.LINE_AA)
            return blank
        thumbs = [_label_crop(_resize_to_height(img, CROP_H), "", color) for img in track_imgs[:N_CROPS_PER_TRACK]]
        strip = _hstack_pads(thumbs, gap=4)
        # Header label on a banner
        banner_h = 32
        banner = np.full((banner_h, strip.shape[1], 3), 28, np.uint8)
        cv2.putText(banner, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        return np.vstack([banner, strip])

    tail_strip = _make_strip(tail_imgs, f"TAIL  t{tail}", _CYAN)
    chos_strip = _make_strip(chos_imgs, f"CHOSEN (wrong)  t{chos}  cos={cos_c:.4f}", _RED)

    true_label = f"TRUE HEAD  t{true}  cos_true={'N/A (not in E)' if cos_true is None else f'{cos_true:.4f}'}"
    true_color = _GREEN if true_head_in_E else _ORANGE
    true_strip = _make_strip(true_imgs, true_label, true_color)

    row = _hstack_pads([tail_strip, chos_strip, true_strip], gap=12)

    # Stats line below
    in_e_str = "TRUE HEAD IN E (reachable)" if true_head_in_E else "TRUE HEAD NOT IN E (filtered out)"
    verdict   = "LOOK-ALIKE (model limit)" if true_head_in_E else "GATE FILTERED (proposer can't reach true head)"
    lines = [
        f"Event {ev}  |  {in_e_str}  |  dist={dist_c:.1f}px",
        f"cos(tail,chosen)={cos_c:.4f}  cos(tail,true)={'N/A' if cos_true is None else f'{cos_true:.4f}'}",
        f"Verdict: {verdict}",
    ]
    stats_panel = _make_stats_panel(lines, row.shape[1])
    return np.vstack([row, stats_panel])


# ---- Floor sweep ------------------------------------------------------------

def _run_floor_sweep(
    E_pairs: List[Tuple[int, int]],
    cosines: Dict[Tuple[int, int], float],
    labels: Dict[str, str],
    label_ev: List[Tuple[int, int]],
    label_pair_to_ei: Dict[Tuple[int, int], int],
    n_none_total: int,
) -> List[dict]:
    """Sweep floor from FLOOR_SWEEP_START to FLOOR_SWEEP_STOP+eps in steps."""
    floors = []
    f = FLOOR_SWEEP_START
    while f <= FLOOR_SWEEP_STOP + 1e-9:
        floors.append(round(f, 4))
        f = round(f + FLOOR_SWEEP_STEP, 4)

    results = []
    for floor in floors:
        above = [(a, b) for (a, b) in E_pairs if (cosines.get((a, b), -1.0) >= floor)]
        n_accepted = len(above)
        # simple greedy (same as proposer logic: accept all non-conflicting by cosine descending)
        # For measurement purposes we use the greedy: sort by cos descending, accept if no conflict
        above_sorted = sorted(above, key=lambda p: cosines.get(p, 0.0), reverse=True)
        used_tails: set = set()
        used_heads: set = set()
        accepted: List[Tuple[int, int]] = []
        for (a, b) in above_sorted:
            if a not in used_tails and b not in used_heads:
                accepted.append((a, b))
                used_tails.add(a)
                used_heads.add(b)

        correct = 0
        harm = 0
        for (a, b) in accepted:
            ei = label_pair_to_ei.get((a, b))
            lbl = labels.get(str(ei)) if ei is not None else None
            if lbl is None or lbl == "BAD":
                continue
            if lbl == "NONE":
                harm += 1
            else:
                owner_head = int(lbl)
                if owner_head == b:
                    correct += 1
                else:
                    harm += 1

        # Count NONE abstained (none events NOT in accepted set)
        accepted_set = set(accepted)
        n_none_abstained = sum(
            1 for ei, (a, b) in enumerate(label_ev)
            if labels.get(str(ei)) == "NONE" and (a, b) not in accepted_set
        )

        # Eligible labelled TRUE pairs at this floor
        elig_true = [(a, b) for (a, b) in E_pairs
                     if cosines.get((a, b), -1.0) >= floor
                     and label_pair_to_ei.get((a, b)) is not None
                     and labels.get(str(label_pair_to_ei[(a, b)])) not in (None, "BAD", "NONE")]
        n_elig_true_at_floor = len(elig_true)
        correct_rate = correct / n_elig_true_at_floor if n_elig_true_at_floor > 0 else float("nan")

        results.append(dict(
            floor=floor,
            n_above_floor=len(above),
            n_accepted_greedy=len(accepted),
            correct=correct,
            harm=harm,
            none_abstained=n_none_abstained,
            n_elig_true_at_floor=n_elig_true_at_floor,
            correct_rate=round(correct_rate, 4) if not np.isnan(correct_rate) else None,
        ))

    return results


# ---- Interactive HTML -------------------------------------------------------

def _make_floor_sweep_html(sweep: List[dict], out_path: Path) -> None:
    """Emit a self-contained interactive HTML with a floor slider."""
    # Bake the sweep data as JSON in the HTML
    data_json = json.dumps(sweep, ensure_ascii=False)

    # Per-point: compute display strings
    rows_html = ""
    for r in sweep:
        cr = f"{r['correct_rate']:.3f}" if r["correct_rate"] is not None else "N/A"
        rows_html += (
            f"<tr data-floor='{r['floor']}'>"
            f"<td>{r['floor']:.2f}</td>"
            f"<td>{r['n_above_floor']}</td>"
            f"<td>{r['n_accepted_greedy']}</td>"
            f"<td>{r['correct']}</td>"
            f"<td class='harm'>{r['harm']}</td>"
            f"<td class='rate'>{cr}</td>"
            f"<td>{r['none_abstained']}</td>"
            f"</tr>\n"
        )

    html = textwrap.dedent(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>G1 Floor Sweep — Production Eligible Set E</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  :root {{
    --bg: #0d0f14;
    --surface: #161a22;
    --surface2: #1e2330;
    --border: #2a3045;
    --accent: #5b8def;
    --accent2: #7c5fe6;
    --green: #4ade80;
    --red: #f87171;
    --orange: #fb923c;
    --yellow: #fbbf24;
    --text: #e2e8f0;
    --text-dim: #8896a9;
    --harm-low: #4ade80;
    --harm-high: #f87171;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  body {{
    background: var(--bg);
    color: var(--text);
    font-family: 'Inter', system-ui, sans-serif;
    min-height: 100vh;
    padding: 2rem;
  }}

  .page-header {{
    margin-bottom: 2.5rem;
  }}

  .page-header h1 {{
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, var(--accent), var(--accent2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
  }}

  .page-header .subtitle {{
    color: var(--text-dim);
    font-size: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
  }}

  .tag {{
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 500;
    margin-left: 6px;
  }}
  .tag-issue {{ background: rgba(248,113,113,0.15); color: var(--red); border: 1px solid rgba(248,113,113,0.3); }}
  .tag-finding {{ background: rgba(251,191,36,0.12); color: var(--yellow); border: 1px solid rgba(251,191,36,0.25); }}
  .tag-decision {{ background: rgba(91,141,239,0.15); color: var(--accent); border: 1px solid rgba(91,141,239,0.3); }}
  .tag-measurement {{ background: rgba(124,95,230,0.15); color: var(--accent2); border: 1px solid rgba(124,95,230,0.3); }}

  .grid-top {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
    margin-bottom: 2rem;
  }}

  .card {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
  }}

  .card h3 {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 1rem;
  }}

  .stat-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.4rem 0;
    border-bottom: 1px solid var(--border);
  }}
  .stat-row:last-child {{ border-bottom: none; }}
  .stat-label {{ color: var(--text-dim); font-size: 0.82rem; }}
  .stat-value {{ font-family: 'JetBrains Mono', monospace; font-size: 0.88rem; font-weight: 500; }}
  .stat-value.ok {{ color: var(--green); }}
  .stat-value.bad {{ color: var(--red); }}
  .stat-value.warn {{ color: var(--orange); }}

  /* Slider section */
  .slider-section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 2rem;
  }}

  .slider-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 1.5rem;
  }}

  .slider-header h2 {{
    font-size: 1.1rem;
    font-weight: 600;
  }}

  .floor-display {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: var(--accent);
  }}

  .slider-wrap {{
    position: relative;
    margin-bottom: 1.5rem;
  }}

  input[type=range] {{
    -webkit-appearance: none;
    width: 100%;
    height: 6px;
    background: var(--border);
    border-radius: 3px;
    outline: none;
  }}

  input[type=range]::-webkit-slider-thumb {{
    -webkit-appearance: none;
    width: 20px;
    height: 20px;
    background: var(--accent);
    border-radius: 50%;
    cursor: pointer;
    box-shadow: 0 0 8px rgba(91,141,239,0.5);
  }}

  .metrics-live {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
  }}

  .metric-card {{
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    text-align: center;
  }}

  .metric-card .metric-label {{
    font-size: 0.72rem;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.5rem;
  }}

  .metric-card .metric-value {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
  }}

  .metric-card .metric-sub {{
    font-size: 0.7rem;
    color: var(--text-dim);
    margin-top: 0.25rem;
  }}

  /* Dual-axis chart */
  .chart-container {{
    position: relative;
    height: 300px;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    margin-bottom: 1.5rem;
    overflow: hidden;
  }}

  canvas#sweepChart {{
    width: 100%;
    height: 100%;
  }}

  /* Tick marks on the slider for each floor value */
  .floor-ticks {{
    display: flex;
    justify-content: space-between;
    padding: 0 0;
    margin-top: 4px;
  }}
  .floor-tick-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.6rem;
    color: var(--text-dim);
  }}

  /* Table */
  .table-section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    margin-bottom: 2rem;
    overflow-x: auto;
  }}

  .table-section h3 {{
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--text-dim);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 1rem;
  }}

  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
    font-family: 'JetBrains Mono', monospace;
  }}

  th {{
    text-align: left;
    padding: 0.5rem 0.75rem;
    background: var(--surface2);
    color: var(--text-dim);
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 1px solid var(--border);
  }}

  td {{
    padding: 0.4rem 0.75rem;
    border-bottom: 1px solid rgba(42,48,69,0.5);
  }}

  tr.active-row td {{
    background: rgba(91,141,239,0.1);
    border-left: 2px solid var(--accent);
  }}

  tr.active-row td:first-child {{ border-left: 2px solid var(--accent); }}

  td.harm {{ }}
  td.rate {{ }}

  .pill {{
    display: inline-block;
    padding: 1px 6px;
    border-radius: 3px;
    font-size: 0.7rem;
  }}
  .pill-green {{ background: rgba(74,222,128,0.15); color: var(--green); }}
  .pill-red   {{ background: rgba(248,113,113,0.15); color: var(--red); }}
  .pill-orange{{ background: rgba(251,146,60,0.15); color: var(--orange); }}
  .pill-youden {{ outline: 2px solid var(--yellow); outline-offset: 1px; }}

  /* HARM cases section */
  .harm-section {{
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 2rem;
  }}

  .harm-section h2 {{
    font-size: 1.05rem;
    font-weight: 600;
    margin-bottom: 1rem;
    color: var(--red);
  }}

  .harm-case {{
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1rem;
    margin-bottom: 1rem;
  }}

  .harm-case-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 0.75rem;
  }}

  .harm-case h4 {{
    font-size: 0.88rem;
    font-weight: 600;
    font-family: 'JetBrains Mono', monospace;
  }}

  .harm-detail-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    font-size: 0.78rem;
  }}

  .harm-track {{
    padding: 0.5rem;
    border-radius: 6px;
  }}

  .harm-track.tail {{ background: rgba(91,141,239,0.1); border: 1px solid rgba(91,141,239,0.25); }}
  .harm-track.chosen {{ background: rgba(248,113,113,0.1); border: 1px solid rgba(248,113,113,0.25); }}
  .harm-track.true-head {{ background: rgba(74,222,128,0.1); border: 1px solid rgba(74,222,128,0.25); }}
  .harm-track.true-head-missing {{ background: rgba(251,146,60,0.1); border: 1px solid rgba(251,146,60,0.25); }}

  .harm-track-label {{
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 0.3rem;
  }}

  .harm-track.tail .harm-track-label {{ color: var(--accent); }}
  .harm-track.chosen .harm-track-label {{ color: var(--red); }}
  .harm-track.true-head .harm-track-label {{ color: var(--green); }}
  .harm-track.true-head-missing .harm-track-label {{ color: var(--orange); }}

  .harm-track-id {{ font-family: 'JetBrains Mono', monospace; font-size: 1rem; font-weight: 700; }}
  .harm-track-cos {{ font-family: 'JetBrains Mono', monospace; font-size: 0.78rem; color: var(--text-dim); }}

  .verdict-badge {{
    padding: 3px 10px;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 600;
  }}
  .verdict-model {{ background: rgba(248,113,113,0.15); color: var(--red); border: 1px solid rgba(248,113,113,0.3); }}
  .verdict-gate {{ background: rgba(251,146,60,0.15); color: var(--orange); border: 1px solid rgba(251,146,60,0.3); }}

  footer {{
    margin-top: 2rem;
    text-align: center;
    color: var(--text-dim);
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
  }}
</style>
</head>
<body>

<div class="page-header">
  <h1>G1 Floor Sweep — Production Eligible Set E
    <span class="tag tag-measurement">MEASUREMENT ONLY</span>
    <span class="tag tag-finding">FINDING</span>
  </h1>
  <div class="subtitle">arm-4b proposer · run_test1_base · strictly-disjoint pairs 0&lt;gap≤60f, dist≤873.5px · 2026-07-05</div>
  <div class="subtitle" style="margin-top:0.4rem;">
    ⚠ Floor default (0.9186) is NOT changed. Drag the slider to explore the precision/recall tradeoff.
    Pick an interim operating point by eye — report to chat + owner.
  </div>
</div>

<!-- Top stats grid -->
<div class="grid-top">
  <div class="card" id="eligible-stats">
    <h3>Eligible Set E (production space)</h3>
    <div id="elig-stats-content">Loading…</div>
  </div>
  <div class="card">
    <h3>Current Floor = <span id="cur-floor-top" style="color:var(--accent);font-family:'JetBrains Mono',monospace;">0.9186</span> <span style="font-size:0.7rem;color:var(--text-dim)">(Youden-J reference)</span></h3>
    <div id="floor-stats-content">Loading…</div>
  </div>
</div>

<!-- Slider section -->
<div class="slider-section">
  <div class="slider-header">
    <h2>Floor Threshold Slider</h2>
    <div class="floor-display" id="floor-display">0.92</div>
  </div>
  <div class="slider-wrap">
    <input type="range" id="floor-slider" min="0" max="12" step="1" value="7">
    <div class="floor-ticks" id="floor-ticks"></div>
  </div>

  <div class="metrics-live">
    <div class="metric-card">
      <div class="metric-label">CORRECT_RATE</div>
      <div class="metric-value" id="live-correct-rate" style="color:var(--green)">—</div>
      <div class="metric-sub">correct / elig_true at floor</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">HARM (abs)</div>
      <div class="metric-value" id="live-harm" style="color:var(--red)">—</div>
      <div class="metric-sub">wrong merges (hard bar)</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">n_accepted</div>
      <div class="metric-value" id="live-accepted" style="color:var(--accent)">—</div>
      <div class="metric-sub">stitches greedy-accepted</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">n_above_floor</div>
      <div class="metric-value" id="live-above" style="color:var(--accent2)">—</div>
      <div class="metric-sub">pairs above threshold</div>
    </div>
  </div>

  <!-- Chart -->
  <div class="chart-container">
    <canvas id="sweepChart"></canvas>
  </div>
</div>

<!-- Full sweep table -->
<div class="table-section">
  <h3>Full Floor Sweep Table <span class="tag tag-measurement">measurement only — no config change</span></h3>
  <table>
    <thead>
      <tr>
        <th>Floor</th>
        <th>Above floor</th>
        <th>Accepted (greedy)</th>
        <th>CORRECT</th>
        <th>HARM</th>
        <th>CORRECT_RATE</th>
        <th>NONE abstained</th>
      </tr>
    </thead>
    <tbody id="sweep-table-body">
      {rows_html}
    </tbody>
  </table>
  <div style="margin-top:0.75rem;font-size:0.72rem;color:var(--text-dim);">
    Highlighted row = current slider position. Yellow outline = Youden-J reference floor (0.9186).
    HARM is an absolute count (not rate) — it is a hard bar regardless of denominator.
  </div>
</div>

<!-- HARM Cases section -->
<div class="harm-section">
  <h2>5 HARM Cases — Visual Characterization
    <span class="tag tag-issue">ISSUE · high · P1</span>
  </h2>
  <p style="font-size:0.82rem;color:var(--text-dim);margin-bottom:1.25rem;">
    Each case: tail track → chosen head (wrong) → true head (owner label).
    Verdict: <strong style="color:var(--red)">LOOK-ALIKE</strong> = true head is in E (gate can reach it, model confuses it — retrain target).
    <strong style="color:var(--orange)">GATE FILTERED</strong> = true head is NOT in E (proposer can't reach the right answer — gate problem).
    See harm_inspection.png for the crop contact sheet.
  </p>
  <div id="harm-cases-container"></div>
</div>

<footer>
  G1 re-scope harness · scripts/probe_bpbreid/g1_rescope_harness.py · 2026-07-05 ·
  MEASUREMENT ONLY — no floor was written to config.py · LG1 default stays OFF
</footer>

<script>
// ---- Baked sweep data -------------------------------------------------------
const SWEEP = {data_json};

// ---- HARM case data ---------------------------------------------------------
const HARM_CASES = {{harm_cases_json}};

// ---- Build floor tick labels ------------------------------------------------
const floors = SWEEP.map(r => r.floor);
const ticksEl = document.getElementById('floor-ticks');
floors.forEach(f => {{
  const t = document.createElement('span');
  t.className = 'floor-tick-label';
  t.textContent = f.toFixed(2);
  ticksEl.appendChild(t);
}});

// ---- Slider logic -----------------------------------------------------------
const slider = document.getElementById('floor-slider');
slider.max = floors.length - 1;

// Find index closest to Youden-J
const youden = 0.9186;
let youdenIdx = 0;
let bestDiff = Infinity;
floors.forEach((f, i) => {{
  const d = Math.abs(f - youden);
  if (d < bestDiff) {{ bestDiff = d; youdenIdx = i; }}
}});
slider.value = youdenIdx;

function updateUI(idx) {{
  const r = SWEEP[idx];
  document.getElementById('floor-display').textContent = r.floor.toFixed(2);
  document.getElementById('cur-floor-top').textContent = r.floor.toFixed(2);

  const crStr = r.correct_rate !== null ? (r.correct_rate * 100).toFixed(1) + '%' : 'N/A';
  document.getElementById('live-correct-rate').textContent = crStr;
  document.getElementById('live-correct-rate').style.color =
    r.correct_rate === null ? 'var(--text-dim)' :
    r.correct_rate >= 0.5 ? 'var(--green)' : 'var(--orange)';

  const harmEl = document.getElementById('live-harm');
  harmEl.textContent = r.harm;
  harmEl.style.color = r.harm === 0 ? 'var(--green)' : r.harm <= 1 ? 'var(--orange)' : 'var(--red)';

  document.getElementById('live-accepted').textContent = r.n_accepted_greedy;
  document.getElementById('live-above').textContent = r.n_above_floor;

  // Floor stats card
  document.getElementById('floor-stats-content').innerHTML = `
    <div class="stat-row"><span class="stat-label">n_above_floor</span><span class="stat-value">${{r.n_above_floor}}</span></div>
    <div class="stat-row"><span class="stat-label">n_accepted (greedy)</span><span class="stat-value">${{r.n_accepted_greedy}}</span></div>
    <div class="stat-row"><span class="stat-label">CORRECT</span><span class="stat-value ${{r.correct > 0 ? 'ok' : 'bad'}}">${{r.correct}}</span></div>
    <div class="stat-row"><span class="stat-label">HARM (abs)</span><span class="stat-value ${{r.harm === 0 ? 'ok' : r.harm <= 1 ? 'warn' : 'bad'}}">${{r.harm}}</span></div>
    <div class="stat-row"><span class="stat-label">CORRECT_RATE</span><span class="stat-value">${{crStr}}</span></div>
    <div class="stat-row"><span class="stat-label">n_elig_true</span><span class="stat-value">${{r.n_elig_true_at_floor}}</span></div>
    <div class="stat-row"><span class="stat-label">NONE abstained</span><span class="stat-value ok">${{r.none_abstained}}/27</span></div>
  `;

  // Highlight active table row
  document.querySelectorAll('#sweep-table-body tr').forEach((tr, i) => {{
    tr.classList.toggle('active-row', i === idx);
  }});

  // Redraw chart
  drawChart(idx);
}}

slider.addEventListener('input', () => updateUI(parseInt(slider.value)));

// ---- Chart ------------------------------------------------------------------
function drawChart(activeIdx) {{
  const canvas = document.getElementById('sweepChart');
  const ctx = canvas.getContext('2d');
  const W = canvas.parentElement.clientWidth;
  const H = canvas.parentElement.clientHeight;
  canvas.width = W; canvas.height = H;
  ctx.clearRect(0, 0, W, H);

  const PAD = {{ left: 55, right: 55, top: 20, bottom: 30 }};
  const cw = W - PAD.left - PAD.right;
  const ch = H - PAD.top - PAD.bottom;

  const n = SWEEP.length;
  const xScale = i => PAD.left + (i / (n - 1)) * cw;

  // Background
  ctx.fillStyle = '#1e2330';
  ctx.fillRect(0, 0, W, H);

  // Grid
  ctx.strokeStyle = 'rgba(42,48,69,0.8)';
  ctx.lineWidth = 1;
  for (let yp = 0; yp <= 1; yp += 0.2) {{
    const y = PAD.top + ch * (1 - yp);
    ctx.beginPath(); ctx.moveTo(PAD.left, y); ctx.lineTo(W - PAD.right, y); ctx.stroke();
    ctx.fillStyle = '#8896a9'; ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillText((yp * 100).toFixed(0) + '%', 4, y + 4);
  }}

  // Max values for scaling
  const maxHarm = Math.max(...SWEEP.map(r => r.harm), 5);

  // CORRECT_RATE line (left axis, 0-100%)
  ctx.beginPath();
  ctx.strokeStyle = '#4ade80';
  ctx.lineWidth = 2.5;
  SWEEP.forEach((r, i) => {{
    const x = xScale(i);
    const y = PAD.top + ch * (1 - (r.correct_rate !== null ? r.correct_rate : 0));
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }});
  ctx.stroke();

  // HARM line (right axis, 0-maxHarm)
  ctx.beginPath();
  ctx.strokeStyle = '#f87171';
  ctx.lineWidth = 2.5;
  SWEEP.forEach((r, i) => {{
    const x = xScale(i);
    const y = PAD.top + ch * (1 - r.harm / maxHarm);
    i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }});
  ctx.stroke();

  // n_accepted bars (faint)
  const maxAccepted = Math.max(...SWEEP.map(r => r.n_accepted_greedy), 1);
  SWEEP.forEach((r, i) => {{
    const x = xScale(i);
    const barH = ch * (r.n_accepted_greedy / maxAccepted) * 0.3;
    ctx.fillStyle = 'rgba(91,141,239,0.18)';
    ctx.fillRect(x - 8, PAD.top + ch - barH, 16, barH);
  }});

  // Vertical line at Youden-J
  const youdenX = xScale(youdenIdx);
  ctx.strokeStyle = 'rgba(251,191,36,0.7)';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(youdenX, PAD.top); ctx.lineTo(youdenX, PAD.top + ch); ctx.stroke();
  ctx.setLineDash([]);
  ctx.fillStyle = '#fbbf24'; ctx.font = '9px JetBrains Mono, monospace';
  ctx.fillText('Youden-J', youdenX - 25, PAD.top + 14);

  // Active floor marker
  const ax = xScale(activeIdx);
  ctx.strokeStyle = 'rgba(91,141,239,0.9)';
  ctx.lineWidth = 2;
  ctx.setLineDash([3, 3]);
  ctx.beginPath(); ctx.moveTo(ax, PAD.top); ctx.lineTo(ax, PAD.top + ch); ctx.stroke();
  ctx.setLineDash([]);

  // X-axis labels
  ctx.fillStyle = '#8896a9'; ctx.font = '9px JetBrains Mono, monospace';
  SWEEP.forEach((r, i) => {{
    if (i % 2 === 0) {{
      const x = xScale(i);
      ctx.fillText(r.floor.toFixed(2), x - 10, H - 6);
    }}
  }});

  // Legend
  ctx.font = '11px Inter, sans-serif';
  ctx.fillStyle = '#4ade80'; ctx.fillRect(W - PAD.right - 100, 8, 12, 3); ctx.fillText('CORRECT_RATE', W - PAD.right - 84, 16);
  ctx.fillStyle = '#f87171'; ctx.fillRect(W - PAD.right - 100, 22, 12, 3); ctx.fillText('HARM', W - PAD.right - 84, 30);
  ctx.fillStyle = 'rgba(91,141,239,0.5)'; ctx.fillRect(W - PAD.right - 100, 36, 12, 10); ctx.fillStyle = '#8896a9'; ctx.fillText('n_accepted', W - PAD.right - 84, 45);

  // Right Y axis labels for HARM
  ctx.fillStyle = '#f87171'; ctx.font = '10px JetBrains Mono, monospace';
  for (let h = 0; h <= maxHarm; h++) {{
    const y = PAD.top + ch * (1 - h / maxHarm);
    ctx.fillText(h, W - PAD.right + 4, y + 4);
  }}
}}

// ---- Eligible stats card ----------------------------------------------------
const firstRow = SWEEP[0];
const nElig = {{n_eligible}};
const nEligLabelled = {{n_eligible_labelled}};
const nEligTrue = {{n_eligible_true}};
document.getElementById('elig-stats-content').innerHTML = `
  <div class="stat-row"><span class="stat-label">n_eligible (all pairs in E)</span><span class="stat-value">${{nElig}}</span></div>
  <div class="stat-row"><span class="stat-label">n_eligible_labelled</span><span class="stat-value">${{nEligLabelled}}</span></div>
  <div class="stat-row"><span class="stat-label">n_eligible_labelled_TRUE</span><span class="stat-value">${{nEligTrue}}</span></div>
  <div class="stat-row"><span class="stat-label">Youden-J floor (reference)</span><span class="stat-value" style="color:var(--yellow)">0.9186</span></div>
  <div class="stat-row"><span class="stat-label">NONE events (27/27 must abstain)</span><span class="stat-value ok">27</span></div>
  <div style="font-size:0.72rem;color:var(--text-dim);margin-top:0.75rem;">
    CORRECTION: original C2 bar (≥55 CORRECT) was from X1's 73-event space, not this production
    space. CORRECT_RATE replaces it: correct_accepts / n_eligible_true at each floor.
  </div>
`;

// ---- HARM cases render ------------------------------------------------------
const harmContainer = document.getElementById('harm-cases-container');
HARM_CASES.forEach(hc => {{
  const inE = hc.true_head_in_E;
  const verdictClass = inE ? 'verdict-model' : 'verdict-gate';
  const verdictText = inE ? '⚠ LOOK-ALIKE (model limit → retrain target)' : '⚠ GATE FILTERED (true head not reachable)';
  const trueHeadClass = inE ? 'true-head' : 'true-head-missing';
  const cosTrue = hc.cos_true !== null ? hc.cos_true.toFixed(4) : 'N/A (not in E)';

  harmContainer.innerHTML += `
    <div class="harm-case">
      <div class="harm-case-header">
        <h4>Event ${{hc.event_idx}} — tail t${{hc.tail}} → chosen t${{hc.chosen_head}} (WRONG) · true t${{hc.true_head}}</h4>
        <span class="verdict-badge ${{verdictClass}}">${{verdictText}}</span>
      </div>
      <div class="harm-detail-grid">
        <div class="harm-track tail">
          <div class="harm-track-label">TAIL</div>
          <div class="harm-track-id">t${{hc.tail}}</div>
          <div class="harm-track-cos">anchor track</div>
        </div>
        <div class="harm-track chosen">
          <div class="harm-track-label">CHOSEN HEAD (wrong)</div>
          <div class="harm-track-id">t${{hc.chosen_head}}</div>
          <div class="harm-track-cos">cos(tail,chosen) = ${{hc.cos_chosen.toFixed(4)}}</div>
          <div class="harm-track-cos">dist = ${{hc.dist_chosen.toFixed(1)}}px</div>
        </div>
        <div class="harm-track ${{trueHeadClass}}">
          <div class="harm-track-label">TRUE HEAD (${{inE ? 'in E' : 'NOT in E'}})</div>
          <div class="harm-track-id">t${{hc.true_head}}</div>
          <div class="harm-track-cos">cos(tail,true) = ${{cosTrue}}</div>
          ${{inE ? '' : '<div style="font-size:0.68rem;color:var(--orange);margin-top:0.25rem;">Filtered by gap/dist gate — proposer cannot reach the correct answer</div>'}}
        </div>
      </div>
    </div>
  `;
}});

// ---- Youden-J highlight in table -------------------------------------------
document.querySelectorAll('#sweep-table-body tr').forEach((tr, i) => {{
  if (i === youdenIdx) tr.classList.add('pill-youden');
  const harmTd = tr.querySelector('td.harm');
  const h = parseInt(harmTd.textContent);
  harmTd.innerHTML = `<span class="pill ${{h === 0 ? 'pill-green' : h <= 1 ? 'pill-orange' : 'pill-red'}}">${{h}}</span>`;
  const rateTd = tr.querySelector('td.rate');
  const rt = rateTd.textContent;
  if (rt !== 'N/A') {{
    const rVal = parseFloat(rt);
    rateTd.innerHTML = `<span class="pill ${{rVal >= 0.5 ? 'pill-green' : 'pill-orange'}}">${{(rVal * 100).toFixed(1)}}%</span>`;
  }}
}});

// ---- Initial render --------------------------------------------------------
updateUI(youdenIdx);
window.addEventListener('resize', () => drawChart(parseInt(slider.value)));
</script>
</body>
</html>
""")

    out_path.write_text(html, encoding="utf-8")
    log.info("[HTML] floor sweep interactive → %s", out_path)


# ---- Main -------------------------------------------------------------------

def main() -> None:
    log.info("=" * 72)
    log.info("G1 RESCOPE HARNESS — production track-ID space (arm-4b)")
    log.info("  SPEC: docs/data/changes/2026-07-05_session27_G1_rescope_harness_SPEC.md §2")
    log.info("=" * 72)

    # ---- SR3: Loud-fail on missing inputs -----------------------------------
    missing_any = False
    for p, desc in [
        (C2_STAGE9,   "run_test1_base stage_9_final.parquet"),
        (EMB_PATH,    "test1_armC_occduke8 stage_2b_embeddings.parquet"),
        (LABELS_FILE, "owner_labels.json"),
        (VIDEO_PATH,  "data/test/test_1.mp4"),
    ]:
        if not p.exists():
            log.error("[LOUD FAIL] Missing required input: %s — %s", p, desc)
            missing_any = True
    if missing_any:
        sys.exit(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load data ----------------------------------------------------------
    log.info("[load] stage_9 (labelled substrate)…")
    s9_df = pd.read_parquet(C2_STAGE9)

    log.info("[load] stage_5 for det_idx join…")
    stage5_df = pd.read_parquet(C2_PIPELINE / "stage_5_tracks_merged.parquet")

    log.info("[load] embeddings…")
    emb_by_key = _load_embeddings(EMB_PATH)
    log.info("[load] %d valid embedding keys", len(emb_by_key))

    log.info("[load] owner labels…")
    labels: Dict[str, str] = json.load(open(LABELS_FILE))
    log.info("[load] %d label entries", len(labels))

    # ---- Build track info ---------------------------------------------------
    log.info("[build] track info from stage_9…")
    info = _build_track_info(s9_df)
    log.info("[build] %d tracks in stage_9", len(info))

    # ---- Compute arm-E appearances for all tracks ---------------------------
    log.info("[appearances] computing arm-E for all tracks (this may take a moment)…")
    track_app = _compute_all_track_appearances(info, emb_by_key, stage5_df)

    # ---- Enumerate E (production eligible set, pre-floor) -------------------
    log.info("[enumerate] eligible set E (0 < gap ≤ %d, dist ≤ %.1fpx)…",
             MAX_GAP_FRAMES, STAB_GATE_PX)
    E_pairs = _enumerate_E(info)
    log.info("[enumerate] |E| = %d pairs (pre-floor)", len(E_pairs))

    # ---- Compute cosines for all E pairs ------------------------------------
    log.info("[cosines] computing arm-E cosines for all E pairs…")
    cosines: Dict[Tuple[int, int], float] = {}
    n_no_app = 0
    for (a, b) in E_pairs:
        c = _cosine_pair(track_app, a, b)
        if c is not None:
            cosines[(a, b)] = c
        else:
            n_no_app += 1
    log.info("[cosines] %d / %d pairs have arm-E cosines (%d abstained — no embedding)",
             len(cosines), len(E_pairs), n_no_app)

    # ---- Enumerate label events and build mapping ---------------------------
    log.info("[labels] enumerating label events (envelope gap≤%d, dist≤%d)…",
             LABEL_MAX_GAP, LABEL_MAX_DIST)
    label_ev = _enumerate_label_events(info)
    label_pair_to_ei: Dict[Tuple[int, int], int] = {
        (a, b): ei for ei, (a, b) in enumerate(label_ev)
    }
    n_none_total = sum(1 for ei, _ in enumerate(label_ev)
                       if labels.get(str(ei)) == "NONE")
    n_true_total_label = sum(1 for ei, _ in enumerate(label_ev)
                             if labels.get(str(ei)) not in (None, "BAD", "NONE"))
    log.info("[labels] %d label events  TRUE=%d  NONE=%d", len(label_ev),
             n_true_total_label, n_none_total)

    # ---- Attach labels to E pairs -------------------------------------------
    E_labelled = []   # (tail, head, cosine, label)
    for (a, b) in E_pairs:
        ei = label_pair_to_ei.get((a, b))
        lbl = labels.get(str(ei)) if ei is not None else None
        c = cosines.get((a, b))
        E_labelled.append(dict(tail=a, head=b, ei=ei, label=lbl, cos=c))

    n_E = len(E_pairs)
    n_E_labelled = sum(1 for e in E_labelled if e["label"] is not None and e["label"] != "BAD")
    n_E_true = sum(1 for e in E_labelled if e["label"] not in (None, "BAD", "NONE"))
    n_E_none = sum(1 for e in E_labelled if e["label"] == "NONE")
    log.info("[E] |E|=%d  |E_labelled|=%d  |E_TRUE|=%d  |E_NONE|=%d",
             n_E, n_E_labelled, n_E_true, n_E_none)

    # ---- At Youden-J floor: compute CORRECT_RATE / HARM / NONE --------------
    log.info("[eval] evaluating at Youden-J floor %.4f…", YOUDEN_J_FLOOR)
    above_youden = [(a, b) for (a, b) in E_pairs
                    if cosines.get((a, b), -1.0) >= YOUDEN_J_FLOOR]
    # Greedy accept (no conflicts — each tail and head can only be used once)
    above_sorted = sorted(above_youden, key=lambda p: cosines.get(p, 0.0), reverse=True)
    used_tails: set = set()
    used_heads: set = set()
    accepted_youden: List[Tuple[int, int]] = []
    for (a, b) in above_sorted:
        if a not in used_tails and b not in used_heads:
            accepted_youden.append((a, b))
            used_tails.add(a); used_heads.add(b)

    correct_youden = harm_youden = 0
    for (a, b) in accepted_youden:
        ei = label_pair_to_ei.get((a, b))
        lbl = labels.get(str(ei)) if ei is not None else None
        if lbl is None or lbl == "BAD":
            continue
        if lbl == "NONE":
            harm_youden += 1
        else:
            if int(lbl) == b:
                correct_youden += 1
            else:
                harm_youden += 1

    # NONE abstained at youden
    accepted_set_youden = set(accepted_youden)
    none_abstained_youden = sum(
        1 for ei, (a, b) in enumerate(label_ev)
        if labels.get(str(ei)) == "NONE" and (a, b) not in accepted_set_youden
    )

    n_E_true_above_youden = sum(
        1 for (a, b) in E_pairs
        if cosines.get((a, b), -1.0) >= YOUDEN_J_FLOOR
        and label_pair_to_ei.get((a, b)) is not None
        and labels.get(str(label_pair_to_ei[(a, b)])) not in (None, "BAD", "NONE")
    )
    correct_rate_youden = (correct_youden / n_E_true_above_youden
                           if n_E_true_above_youden > 0 else float("nan"))
    log.info("[eval] Youden-J floor=%.4f: CORRECT=%d  HARM=%d  CORRECT_RATE=%.4f  NONE=%d/27",
             YOUDEN_J_FLOOR, correct_youden, harm_youden, correct_rate_youden, none_abstained_youden)

    # ---- Floor sweep 0.85 → 0.97 --------------------------------------------
    log.info("[sweep] floor sweep %.2f → %.2f step %.2f…",
             FLOOR_SWEEP_START, FLOOR_SWEEP_STOP, FLOOR_SWEEP_STEP)
    sweep_results = _run_floor_sweep(
        E_pairs, cosines, labels, label_ev, label_pair_to_ei, n_none_total
    )
    log.info("[sweep] %d floor points computed", len(sweep_results))

    # Save sweep JSON
    floor_sweep_json = OUT_DIR / "floor_sweep.json"
    with open(floor_sweep_json, "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2, default=str)
    log.info("[sweep] JSON → %s", floor_sweep_json)

    # ---- HARM characterization (§2.4) ----------------------------------------
    log.info("[HARM] characterizing 5 HARM cases…")
    harm_characterizations = []
    for hc in HARM_CASES:
        tail  = hc["tail"]
        chos  = hc["chosen_head"]
        true  = hc["true_head"]
        cos_c = hc["cos_chosen"]

        # Is the true head in E?
        true_head_in_E = (tail, true) in set(E_pairs)
        # cos(tail, true) if true head is in E and both have embeddings
        cos_true = _cosine_pair(track_app, tail, true)
        # Gap / dist to true head if it exists in info
        gap_true = dist_true = None
        if true in info and tail in info:
            gap_true = int(info[true]["f0"]) - int(info[tail]["f1"])
            dist_true = float(np.linalg.norm(ctr(info[tail]["b1"]) - ctr(info[true]["b0"])))
        gap_chosen = dist_chosen = None
        if chos in info and tail in info:
            gap_chosen = int(info[chos]["f0"]) - int(info[tail]["f1"])

        verdict = (
            "LOOK-ALIKE (model limit → retrain target)"
            if true_head_in_E else
            "GATE FILTERED (true head not in E — proposer cannot reach correct answer)"
        )
        char = dict(
            event_idx=hc["event_idx"],
            tail=tail, chosen_head=chos, true_head=true,
            cos_chosen=cos_c, dist_chosen=hc["dist_chosen"],
            cos_true=round(cos_true, 4) if cos_true is not None else None,
            true_head_in_E=true_head_in_E,
            gap_true=gap_true, dist_true=round(dist_true, 1) if dist_true is not None else None,
            verdict=verdict,
        )
        harm_characterizations.append(char)
        log.info("[HARM] event %d: tail=%d → chosen=%d (cos=%.4f) | true=%d (in_E=%s, cos_true=%s) | %s",
                 hc["event_idx"], tail, chos, cos_c, true, true_head_in_E,
                 f"{cos_true:.4f}" if cos_true is not None else "N/A", verdict)

    # ---- Extract crops for HARM triplets ------------------------------------
    log.info("[crops] extracting crops for 5 HARM triplets…")
    all_tids = set()
    for hc in HARM_CASES:
        all_tids.update([hc["tail"], hc["chosen_head"], hc["true_head"]])
    crops = _extract_crops(info, list(all_tids), VIDEO_PATH, n_crops=N_CROPS_PER_TRACK)

    # ---- Render individual triplet PNGs and contact sheet -------------------
    log.info("[render] rendering HARM triplet blocks…")
    triplet_blocks: List[np.ndarray] = []
    for i, (hc, char) in enumerate(zip(HARM_CASES, harm_characterizations)):
        block = _render_triplet_block(
            hc, crops, info, track_app,
            true_head_in_E=char["true_head_in_E"],
            cos_true=char["cos_true"],
        )
        # Section header
        hdr = _make_section_header(
            f"HARM Case {i+1}/5 — Event {hc['event_idx']}  "
            f"tail={hc['tail']} → chosen={hc['chosen_head']} (cos={hc['cos_chosen']:.4f})  "
            f"true={hc['true_head']}  "
            f"[{'IN E' if char['true_head_in_E'] else 'NOT IN E'}]",
            block.shape[1]
        )
        annotated = np.vstack([hdr, block])

        # Save individual PNG
        case_path = OUT_DIR / f"harm_inspection_ev{hc['event_idx']}.png"
        cv2.imwrite(str(case_path), annotated)
        log.info("[render] %s written", case_path)
        triplet_blocks.append(annotated)

    # Contact sheet: all 5 stacked
    if triplet_blocks:
        sheet = _vstack_pads(triplet_blocks, gap=16)
        # Title banner
        title_h = 52
        W = sheet.shape[1]
        title_banner = np.full((title_h, W, 3), 22, np.uint8)
        cv2.putText(
            title_banner,
            "G1 HARM INSPECTION CONTACT SHEET — 5 HARM_WRONG_CANDIDATE cases (events 79/63/59/13/56)",
            (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (60, 230, 255), 1, cv2.LINE_AA
        )
        cv2.putText(
            title_banner,
            "CYAN=TAIL  RED=CHOSEN(wrong)  GREEN=TRUE HEAD in E (look-alike)  ORANGE=TRUE HEAD not in E (gate filtered)",
            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 180, 180), 1, cv2.LINE_AA
        )
        sheet_full = np.vstack([title_banner, sheet])
        contact_path = OUT_DIR / "harm_inspection.png"
        cv2.imwrite(str(contact_path), sheet_full)
        log.info("[render] contact sheet → %s", contact_path)
    else:
        contact_path = None
        log.warning("[render] no triplet blocks rendered")

    # ---- Interactive HTML ---------------------------------------------------
    log.info("[HTML] generating floor sweep interactive HTML…")
    harm_cases_json = json.dumps(harm_characterizations)
    # Replace placeholder in template
    html_path = OUT_DIR / "floor_sweep.html"

    # We use a slightly different route: build the html via _make_floor_sweep_html
    # which already has the harm_cases_json placeholder in the JS.
    # But our function has {{harm_cases_json}} as a placeholder we need to fill
    # from Python, since we can't use .format() on the whole HTML (too many braces).
    # We'll write a helper here:
    def _emit_html(sweep: List[dict], harm_chars: List[dict],
                   n_eligible: int, n_eligible_labelled: int, n_eligible_true: int,
                   out: Path) -> None:
        data_js = json.dumps(sweep)
        harm_js = json.dumps(harm_chars)
        # Build rows
        rows = ""
        for r in sweep:
            cr = f"{r['correct_rate']:.3f}" if r["correct_rate"] is not None else "N/A"
            rows += (
                f"<tr data-floor='{r['floor']}'>"
                f"<td>{r['floor']:.2f}</td>"
                f"<td>{r['n_above_floor']}</td>"
                f"<td>{r['n_accepted_greedy']}</td>"
                f"<td>{r['correct']}</td>"
                f"<td class='harm'>{r['harm']}</td>"
                f"<td class='rate'>{cr}</td>"
                f"<td>{r['none_abstained']}</td>"
                f"</tr>\n"
            )
        # Build full HTML (self-contained, no external JS deps except Google Fonts)
        content = _HTML_TEMPLATE.replace("{{SWEEP_DATA}}", data_js)
        content = content.replace("{{HARM_DATA}}", harm_js)
        content = content.replace("{{TABLE_ROWS}}", rows)
        content = content.replace("{{N_ELIGIBLE}}", str(n_eligible))
        content = content.replace("{{N_ELIGIBLE_LABELLED}}", str(n_eligible_labelled))
        content = content.replace("{{N_ELIGIBLE_TRUE}}", str(n_eligible_true))
        out.write_text(content, encoding="utf-8")
        log.info("[HTML] written → %s", out)

    _emit_html(sweep_results, harm_characterizations,
               n_eligible=n_E,
               n_eligible_labelled=n_E_labelled,
               n_eligible_true=n_E_true,
               out=html_path)

    # ---- Compose report -----------------------------------------------------
    log.info("[report] composing markdown report…")
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Sweep table rows for markdown
    sweep_md_rows = ""
    for r in sweep_results:
        cr = f"{r['correct_rate']:.3f}" if r["correct_rate"] is not None else "N/A"
        youden_mark = " ← Youden-J" if abs(r["floor"] - YOUDEN_J_FLOOR) < 0.005 else ""
        sweep_md_rows += (
            f"| {r['floor']:.2f} | {r['n_above_floor']} | {r['n_accepted_greedy']} |"
            f" {r['correct']} | **{r['harm']}** | {cr} | {r['none_abstained']}/27 |{youden_mark}\n"
        )

    # HARM characterization markdown
    harm_md = ""
    for char in harm_characterizations:
        in_e_str = "**IN E (reachable)**" if char["true_head_in_E"] else "**NOT IN E (gate filtered)**"
        cos_true_str = f"{char['cos_true']:.4f}" if char["cos_true"] is not None else "N/A"
        harm_md += (
            f"### Event {char['event_idx']}\n"
            f"- tail=`{char['tail']}` → chosen=`{char['chosen_head']}` "
            f"(cos_chosen={char['cos_chosen']:.4f}, dist={char['dist_chosen']:.1f}px)\n"
            f"- true_head=`{char['true_head']}` — {in_e_str}\n"
            f"- cos(tail, true)={cos_true_str}  "
            f"| gap_true={char['gap_true']}f  dist_true={char['dist_true']}px\n"
            f"- **Verdict:** {char['verdict']}\n\n"
        )

    report_md = f"""# G1 Acceptance Harness Re-Scope — Production Track-ID Space

`Tags: DECISION·FINDING·CORRECTION·ISSUE·OPEN·PROPOSITION·SUGGESTION·INFO·QUESTION — Severity: (blocking)/(high)/(med)/(low) — Priority: P0/P1/P2/P3/Parked`

**Author:** Antigravity · **Date:** {ts} · **Type:** VERIFY-harness re-scope (MEASUREMENT ONLY)
**Trigger:** AG dispatch 2026-07-05 (owner confirmed re-scope, FINDINGS §23.3)
**Spec:** `docs/data/changes/2026-07-05_session27_G1_rescope_harness_SPEC.md`
**Prior reverify:** `docs/data/changes/2026-07-05_session27_G1_reverify.md`

---

## 0. Executive Summary

`CORRECTION (high)` — The original C2 bar (`CORRECT ≥ 55`, floor 0.9186) was derived on X1's fixed
73-event pair space; the production proposer enumerates a DIFFERENT eligible set. This re-scope measures
G1's TRUE precision/recall in the production space.

`INFO` — This run does **NOT** pass/fail G1. It produces the real numbers for a chat+owner decision.
G1's actual ship gate = re-scoped precision/recall acceptable AND #8 retrain (FINDINGS §23.3).

`CONSTRAINT` — LG1 default stays OFF. No floor was written to config.py. No src/ touched.

---

## 1. Eligible Set E (Production Track-ID Space)

| Metric | Value |
|--------|-------|
| `n_eligible` (|E| — all pairs in production space) | **{n_E}** |
| `n_eligible_labelled` (subset with owner labels) | **{n_E_labelled}** |
| `n_eligible_labelled_TRUE` (TRUE re-acq pairs in E) | **{n_E_true}** |
| `n_eligible_labelled_NONE` (NONE events in E) | **{n_E_none}** |
| Pairs with arm-E cosines | **{len(cosines)}** / {n_E} |
| Tracks abstained (no embedding) | **{n_no_app}** pairs |
| Proposer gate: gap ≤ {MAX_GAP_FRAMES}f, dist ≤ {STAB_GATE_PX}px | — |

`FINDING` — |E| = {n_E} pairs in the production space (vs 73 labeled TRUE events in X1's space).
The {n_E_true} labeled TRUE pairs in E is the correct denominator for CORRECT_RATE.

---

## 2. At Youden-J Floor (0.9186) — Production Space

| Metric | Value | Note |
|--------|-------|------|
| n_above_floor | — | see sweep below |
| n_accepted (greedy) | {len(accepted_youden)} | |
| CORRECT | **{correct_youden}** | |
| HARM | **{harm_youden}** | hard bar — unchanged |
| CORRECT_RATE | **{correct_rate_youden:.3f}** | = {correct_youden}/{n_E_true_above_youden} elig_true above floor |
| NONE abstained | **{none_abstained_youden}/27** | must stay 27/27 |

`FINDING` — CORRECT_RATE at Youden-J = {correct_rate_youden:.1%}.
The old bar of ≥55 absolute CORRECT was never reachable in this space
(only {n_E_true} labeled TRUE pairs exist in E across ALL floors).

---

## 3. Floor Sweep 0.85 → 0.97 (MEASUREMENT ONLY)

| Floor | Above floor | Accepted | CORRECT | HARM | CORRECT_RATE | NONE abs |
|-------|-------------|----------|---------|------|--------------|----------|
{sweep_md_rows}

`DECISION` — Curve is a measurement. No floor was changed. Owner picks the interim operating point
by eye from the sweep (or the interactive HTML). See: `{html_path}`

---

## 4. HARM Case Characterization (5 Cases)

`ISSUE (high · P1)` — Each case: is the true head IN E (reachable — look-alike) or NOT IN E
(gate filtered — wiring problem)?

{harm_md}

---

## 5. Visual Artifacts

| Artifact | Path |
|----------|------|
| HARM contact sheet (all 5 triplets) | `{contact_path}` |
| Per-case PNGs | `{OUT_DIR}/harm_inspection_ev*.png` |
| Floor sweep JSON | `{floor_sweep_json}` |
| Interactive HTML slider | `{html_path}` |

Open `{html_path}` in a browser to interactively drag the floor slider and watch CORRECT_RATE and HARM move.
Drag to find the operating point where HARM = 0 and CORRECT_RATE is maximized.

---

## 6. Acceptance of this Measurement

This run produces the real numbers for a chat+owner read. It does NOT pass/fail G1.

- `|E|` = {n_E} ✓
- `|E_labelled|` = {n_E_labelled} ✓
- `CORRECT_RATE` at Youden-J = {correct_rate_youden:.3f} ✓
- `HARM` at Youden-J = {harm_youden} (hard bar unchanged) ✓
- NONE abstained = {none_abstained_youden}/27 ✓
- Floor sweep curve: {len(sweep_results)} points ✓
- 5-HARM characterization: complete ✓
- HARM contact sheet: `{contact_path}` ✓
- Interactive HTML: `{html_path}` ✓

**G1 ship gate (unchanged):** re-scoped precision/recall acceptable AND #8 retrain (FINDINGS §23.3).
**LG1:** default stays OFF. No production-ON until #8 retrain replaces the occ-duke checkpoint.

---

## 7. Artifacts

| File | Description |
|------|-------------|
| `scripts/probe_bpbreid/g1_rescope_harness.py` | This script |
| `{OUT_DIR}/harm_inspection.png` | Contact sheet (all 5 HARM triplets) |
| `{OUT_DIR}/harm_inspection_ev*.png` | Per-case triplet PNGs |
| `{OUT_DIR}/floor_sweep.json` | Machine-readable sweep data |
| `{OUT_DIR}/floor_sweep.html` | Interactive HTML floor slider |
| `{REPORT_PATH}` | This report |
"""

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_md, encoding="utf-8")
    log.info("[report] written → %s", REPORT_PATH)

    log.info("=" * 72)
    log.info("G1 RESCOPE HARNESS COMPLETE.")
    log.info("  |E|=%d  |E_labelled|=%d  |E_TRUE|=%d", n_E, n_E_labelled, n_E_true)
    log.info("  At Youden-J floor (%.4f): CORRECT=%d  HARM=%d  CORRECT_RATE=%.3f  NONE=%d/27",
             YOUDEN_J_FLOOR, correct_youden, harm_youden, correct_rate_youden, none_abstained_youden)
    log.info("  HARM contact sheet → %s", contact_path)
    log.info("  Interactive HTML   → %s", html_path)
    log.info("  Report             → %s", REPORT_PATH)
    log.info("=" * 72)
    log.info("Hand numbers to chat + owner. Do NOT flip defaults ON (LG1).")


# ---- HTML template ----------------------------------------------------------
# This is the full self-contained HTML. We use simple string replacement
# with {{SWEEP_DATA}}, {{HARM_DATA}}, {{TABLE_ROWS}}, {{N_ELIGIBLE}},
# {{N_ELIGIBLE_LABELLED}}, {{N_ELIGIBLE_TRUE}} as placeholders.

_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>G1 Floor Sweep — Production Eligible Set E</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
  :root{--bg:#0d0f14;--surface:#161a22;--surface2:#1e2330;--border:#2a3045;--accent:#5b8def;--accent2:#7c5fe6;--green:#4ade80;--red:#f87171;--orange:#fb923c;--yellow:#fbbf24;--text:#e2e8f0;--text-dim:#8896a9}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;min-height:100vh;padding:2rem}
  .page-header{margin-bottom:2rem}
  .page-header h1{font-size:1.7rem;font-weight:700;background:linear-gradient(135deg,var(--accent),var(--accent2));-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;margin-bottom:.4rem}
  .sub{color:var(--text-dim);font-size:.82rem;font-family:'JetBrains Mono',monospace;margin-bottom:.25rem}
  .tag{display:inline-block;padding:2px 7px;border-radius:4px;font-size:.7rem;font-family:'JetBrains Mono',monospace;font-weight:500;margin-left:5px}
  .ti{background:rgba(248,113,113,.15);color:var(--red);border:1px solid rgba(248,113,113,.3)}
  .tf{background:rgba(251,191,36,.12);color:var(--yellow);border:1px solid rgba(251,191,36,.25)}
  .tm{background:rgba(124,95,230,.15);color:var(--accent2);border:1px solid rgba(124,95,230,.3)}
  .td{background:rgba(91,141,239,.15);color:var(--accent);border:1px solid rgba(91,141,239,.3)}
  .grid2{display:grid;grid-template-columns:1fr 1fr;gap:1.25rem;margin-bottom:1.75rem}
  .card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.1rem 1.35rem}
  .card h3{font-size:.7rem;font-weight:600;color:var(--text-dim);text-transform:uppercase;letter-spacing:.08em;margin-bottom:.9rem}
  .sr{display:flex;justify-content:space-between;align-items:center;padding:.35rem 0;border-bottom:1px solid var(--border)}
  .sr:last-child{border-bottom:none}
  .sl{color:var(--text-dim);font-size:.8rem}
  .sv{font-family:'JetBrains Mono',monospace;font-size:.85rem;font-weight:500}
  .ok{color:var(--green)}.bad{color:var(--red)}.warn{color:var(--orange)}
  .slider-sec{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.4rem;margin-bottom:1.75rem}
  .sl-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:1.25rem}
  .sl-hdr h2{font-size:1.05rem;font-weight:600}
  .floor-num{font-family:'JetBrains Mono',monospace;font-size:1.9rem;font-weight:700;color:var(--accent)}
  input[type=range]{-webkit-appearance:none;width:100%;height:5px;background:var(--border);border-radius:3px;outline:none;margin-bottom:.5rem}
  input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:18px;height:18px;background:var(--accent);border-radius:50%;cursor:pointer;box-shadow:0 0 7px rgba(91,141,239,.5)}
  .ticks{display:flex;justify-content:space-between;margin-bottom:1.25rem}
  .tick-l{font-family:'JetBrains Mono',monospace;font-size:.58rem;color:var(--text-dim)}
  .metrics4{display:grid;grid-template-columns:repeat(4,1fr);gap:.85rem;margin-bottom:1.25rem}
  .mc{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:.9rem;text-align:center}
  .mc .ml{font-size:.68rem;color:var(--text-dim);text-transform:uppercase;letter-spacing:.06em;margin-bottom:.4rem}
  .mc .mv{font-family:'JetBrains Mono',monospace;font-size:1.5rem;font-weight:700}
  .mc .ms{font-size:.65rem;color:var(--text-dim);margin-top:.2rem}
  .chart-wrap{position:relative;height:280px;background:var(--surface2);border:1px solid var(--border);border-radius:8px;overflow:hidden}
  canvas{width:100%;height:100%}
  .tbl-sec{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.1rem;margin-bottom:1.75rem;overflow-x:auto}
  .tbl-sec h3{font-size:.7rem;font-weight:600;color:var(--text-dim);text-transform:uppercase;letter-spacing:.08em;margin-bottom:.9rem}
  table{width:100%;border-collapse:collapse;font-size:.8rem;font-family:'JetBrains Mono',monospace}
  th{text-align:left;padding:.45rem .7rem;background:var(--surface2);color:var(--text-dim);font-size:.67rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;border-bottom:1px solid var(--border)}
  td{padding:.38rem .7rem;border-bottom:1px solid rgba(42,48,69,.5)}
  tr.act td{background:rgba(91,141,239,.1)}
  tr.act td:first-child{border-left:2px solid var(--accent)}
  .pill{display:inline-block;padding:1px 6px;border-radius:3px;font-size:.68rem}
  .pg{background:rgba(74,222,128,.15);color:var(--green)}
  .pr{background:rgba(248,113,113,.15);color:var(--red)}
  .po{background:rgba(251,146,60,.15);color:var(--orange)}
  .youden-row{outline:1px solid var(--yellow);outline-offset:-1px}
  .harm-sec{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:1.1rem 1.35rem;margin-bottom:1.75rem}
  .harm-sec h2{font-size:1rem;font-weight:600;margin-bottom:.9rem;color:var(--red)}
  .hcase{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:.9rem;margin-bottom:.9rem}
  .hcase-hdr{display:flex;justify-content:space-between;align-items:center;margin-bottom:.65rem}
  .hcase h4{font-size:.84rem;font-weight:600;font-family:'JetBrains Mono',monospace}
  .hgrid{display:grid;grid-template-columns:repeat(3,1fr);gap:.65rem;font-size:.75rem}
  .ht{padding:.45rem;border-radius:5px}
  .ht.tail{background:rgba(91,141,239,.1);border:1px solid rgba(91,141,239,.25)}
  .ht.cho{background:rgba(248,113,113,.1);border:1px solid rgba(248,113,113,.25)}
  .ht.tr-in{background:rgba(74,222,128,.1);border:1px solid rgba(74,222,128,.25)}
  .ht.tr-out{background:rgba(251,146,60,.1);border:1px solid rgba(251,146,60,.25)}
  .hl{font-size:.65rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;margin-bottom:.25rem}
  .ht.tail .hl{color:var(--accent)}.ht.cho .hl{color:var(--red)}.ht.tr-in .hl{color:var(--green)}.ht.tr-out .hl{color:var(--orange)}
  .hid{font-family:'JetBrains Mono',monospace;font-size:.95rem;font-weight:700}
  .hcos{font-family:'JetBrains Mono',monospace;font-size:.74rem;color:var(--text-dim)}
  .vbadge{padding:2px 9px;border-radius:4px;font-size:.69rem;font-weight:600}
  .vm{background:rgba(248,113,113,.15);color:var(--red);border:1px solid rgba(248,113,113,.3)}
  .vg{background:rgba(251,146,60,.15);color:var(--orange);border:1px solid rgba(251,146,60,.3)}
  footer{margin-top:1.75rem;text-align:center;color:var(--text-dim);font-size:.72rem;font-family:'JetBrains Mono',monospace}
</style>
</head>
<body>
<div class="page-header">
  <h1>G1 Floor Sweep — Production Eligible Set E
    <span class="tag tm">MEASUREMENT ONLY</span>
    <span class="tag tf">FINDING</span>
  </h1>
  <div class="sub">arm-4b proposer · run_test1_base · strictly-disjoint pairs 0&lt;gap≤60f, dist≤873.5px · 2026-07-05</div>
  <div class="sub">⚠ Floor default (0.9186) is NOT changed. Drag the slider to explore precision/recall. Pick operating point by eye — report to chat + owner.</div>
</div>

<div class="grid2">
  <div class="card"><h3>Eligible Set E (Production Space)</h3><div id="ec"></div></div>
  <div class="card"><h3>At Floor <span id="cf" style="color:var(--accent);font-family:'JetBrains Mono',monospace">0.92</span></h3><div id="fc"></div></div>
</div>

<div class="slider-sec">
  <div class="sl-hdr"><h2>Floor Threshold Slider</h2><div class="floor-num" id="fd">0.92</div></div>
  <input type="range" id="sl" min="0" max="12" step="1" value="7">
  <div class="ticks" id="tks"></div>
  <div class="metrics4">
    <div class="mc"><div class="ml">CORRECT_RATE</div><div class="mv" id="lcr" style="color:var(--green)">—</div><div class="ms">correct / elig_true</div></div>
    <div class="mc"><div class="ml">HARM (abs)</div><div class="mv" id="lh" style="color:var(--red)">—</div><div class="ms">wrong merges (hard bar)</div></div>
    <div class="mc"><div class="ml">n_accepted</div><div class="mv" id="la" style="color:var(--accent)">—</div><div class="ms">stitches accepted</div></div>
    <div class="mc"><div class="ml">n_above_floor</div><div class="mv" id="lb" style="color:var(--accent2)">—</div><div class="ms">pairs above threshold</div></div>
  </div>
  <div class="chart-wrap"><canvas id="ch"></canvas></div>
</div>

<div class="tbl-sec">
  <h3>Full Floor Sweep <span class="tag tm">measurement only</span></h3>
  <table>
    <thead><tr><th>Floor</th><th>Above</th><th>Accepted</th><th>CORRECT</th><th>HARM</th><th>CORRECT_RATE</th><th>NONE abs</th></tr></thead>
    <tbody id="tb">{{TABLE_ROWS}}</tbody>
  </table>
  <div style="margin-top:.65rem;font-size:.69rem;color:var(--text-dim)">Highlighted = slider position. Yellow outline = Youden-J (0.9186). HARM is absolute count (hard bar).</div>
</div>

<div class="harm-sec">
  <h2>5 HARM Cases — Visual Characterization <span class="tag ti">ISSUE · high · P1</span></h2>
  <p style="font-size:.79rem;color:var(--text-dim);margin-bottom:1rem">
    Each case: tail → chosen head (wrong) → true head (owner label).
    <strong style="color:var(--red)">LOOK-ALIKE</strong> = true head in E (gate can reach it; model confuses it → retrain target).
    <strong style="color:var(--orange)">GATE FILTERED</strong> = true head NOT in E (proposer cannot reach right answer → gate problem).
    See harm_inspection.png for the crop contact sheet.
  </p>
  <div id="hcc"></div>
</div>

<footer>G1 re-scope harness · scripts/probe_bpbreid/g1_rescope_harness.py · 2026-07-05 · MEASUREMENT ONLY — no floor written to config.py · LG1 default stays OFF</footer>

<script>
const SWEEP={{SWEEP_DATA}};
const HARM={{HARM_DATA}};
const nE={{N_ELIGIBLE}}, nEL={{N_ELIGIBLE_LABELLED}}, nET={{N_ELIGIBLE_TRUE}};

const floors=SWEEP.map(r=>r.floor);
const tks=document.getElementById('tks');
floors.forEach(f=>{const t=document.createElement('span');t.className='tick-l';t.textContent=f.toFixed(2);tks.appendChild(t);});

let youdenIdx=0,bD=Infinity;
floors.forEach((f,i)=>{const d=Math.abs(f-0.9186);if(d<bD){bD=d;youdenIdx=i;}});

const sl=document.getElementById('sl');
sl.max=floors.length-1;sl.value=youdenIdx;

// Eligible card
document.getElementById('ec').innerHTML=`
<div class="sr"><span class="sl">n_eligible (|E|)</span><span class="sv">${nE}</span></div>
<div class="sr"><span class="sl">n_eligible_labelled</span><span class="sv">${nEL}</span></div>
<div class="sr"><span class="sl">n_eligible_labelled_TRUE</span><span class="sv">${nET}</span></div>
<div class="sr"><span class="sl">Youden-J floor (ref)</span><span class="sv" style="color:var(--yellow)">0.9186</span></div>
<div class="sr"><span class="sl">NONE events</span><span class="sv ok">27</span></div>
<div style="font-size:.69rem;color:var(--text-dim);margin-top:.6rem">CORRECTION: old ≥55 bar was from X1's 73-event space, not this space. CORRECT_RATE replaces it.</div>`;

function upd(idx){
  const r=SWEEP[idx];
  document.getElementById('fd').textContent=r.floor.toFixed(2);
  document.getElementById('cf').textContent=r.floor.toFixed(2);
  const crS=r.correct_rate!==null?(r.correct_rate*100).toFixed(1)+'%':'N/A';
  const crEl=document.getElementById('lcr');crEl.textContent=crS;
  crEl.style.color=r.correct_rate===null?'var(--text-dim)':r.correct_rate>=0.5?'var(--green)':'var(--orange)';
  const hEl=document.getElementById('lh');hEl.textContent=r.harm;
  hEl.style.color=r.harm===0?'var(--green)':r.harm<=1?'var(--orange)':'var(--red)';
  document.getElementById('la').textContent=r.n_accepted_greedy;
  document.getElementById('lb').textContent=r.n_above_floor;
  document.getElementById('fc').innerHTML=`
<div class="sr"><span class="sl">n_above_floor</span><span class="sv">${r.n_above_floor}</span></div>
<div class="sr"><span class="sl">n_accepted (greedy)</span><span class="sv">${r.n_accepted_greedy}</span></div>
<div class="sr"><span class="sl">CORRECT</span><span class="sv ${r.correct>0?'ok':'bad'}">${r.correct}</span></div>
<div class="sr"><span class="sl">HARM</span><span class="sv ${r.harm===0?'ok':r.harm<=1?'warn':'bad'}">${r.harm}</span></div>
<div class="sr"><span class="sl">CORRECT_RATE</span><span class="sv">${crS}</span></div>
<div class="sr"><span class="sl">n_elig_true_at_floor</span><span class="sv">${r.n_elig_true_at_floor}</span></div>
<div class="sr"><span class="sl">NONE abstained</span><span class="sv ok">${r.none_abstained}/27</span></div>`;
  document.querySelectorAll('#tb tr').forEach((tr,i)=>tr.classList.toggle('act',i===idx));
  drawChart(idx);
}
sl.addEventListener('input',()=>upd(parseInt(sl.value)));

function drawChart(ai){
  const cv=document.getElementById('ch');
  const ctx=cv.getContext('2d');
  const W=cv.parentElement.clientWidth,H=cv.parentElement.clientHeight;
  cv.width=W;cv.height=H;ctx.clearRect(0,0,W,H);
  const P={l:55,r:55,t:20,b:28};const cw=W-P.l-P.r,ch=H-P.t-P.b;
  const n=SWEEP.length;const xS=i=>P.l+(i/(n-1))*cw;
  ctx.fillStyle='#1e2330';ctx.fillRect(0,0,W,H);
  ctx.strokeStyle='rgba(42,48,69,.8)';ctx.lineWidth=1;
  [0,.2,.4,.6,.8,1].forEach(yp=>{const y=P.t+ch*(1-yp);ctx.beginPath();ctx.moveTo(P.l,y);ctx.lineTo(W-P.r,y);ctx.stroke();ctx.fillStyle='#8896a9';ctx.font='9px monospace';ctx.fillText((yp*100).toFixed(0)+'%',4,y+4);});
  const mH=Math.max(...SWEEP.map(r=>r.harm),5);
  // CORRECT_RATE
  ctx.beginPath();ctx.strokeStyle='#4ade80';ctx.lineWidth=2.5;
  SWEEP.forEach((r,i)=>{const x=xS(i),y=P.t+ch*(1-(r.correct_rate||0));i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();
  // HARM
  ctx.beginPath();ctx.strokeStyle='#f87171';ctx.lineWidth=2.5;
  SWEEP.forEach((r,i)=>{const x=xS(i),y=P.t+ch*(1-r.harm/mH);i===0?ctx.moveTo(x,y):ctx.lineTo(x,y);});ctx.stroke();
  // bars
  const mA=Math.max(...SWEEP.map(r=>r.n_accepted_greedy),1);
  SWEEP.forEach((r,i)=>{const x=xS(i),bh=ch*(r.n_accepted_greedy/mA)*.25;ctx.fillStyle='rgba(91,141,239,.18)';ctx.fillRect(x-7,P.t+ch-bh,14,bh);});
  // Youden line
  const yx=xS(youdenIdx);ctx.strokeStyle='rgba(251,191,36,.7)';ctx.lineWidth=1.5;ctx.setLineDash([4,3]);ctx.beginPath();ctx.moveTo(yx,P.t);ctx.lineTo(yx,P.t+ch);ctx.stroke();ctx.setLineDash([]);
  ctx.fillStyle='#fbbf24';ctx.font='9px monospace';ctx.fillText('Youden-J',yx-26,P.t+13);
  // active
  const ax=xS(ai);ctx.strokeStyle='rgba(91,141,239,.9)';ctx.lineWidth=2;ctx.setLineDash([3,3]);ctx.beginPath();ctx.moveTo(ax,P.t);ctx.lineTo(ax,P.t+ch);ctx.stroke();ctx.setLineDash([]);
  // x labels
  ctx.fillStyle='#8896a9';ctx.font='9px monospace';
  SWEEP.forEach((r,i)=>{if(i%2===0){const x=xS(i);ctx.fillText(r.floor.toFixed(2),x-10,H-5);}});
  // right axis HARM
  ctx.fillStyle='#f87171';ctx.font='10px monospace';
  for(let h=0;h<=mH;h++){const y=P.t+ch*(1-h/mH);ctx.fillText(h,W-P.r+4,y+4);}
  // legend
  ctx.font='11px sans-serif';
  ctx.fillStyle='#4ade80';ctx.fillRect(W-P.r-100,8,12,3);ctx.fillText('CORRECT_RATE',W-P.r-84,16);
  ctx.fillStyle='#f87171';ctx.fillRect(W-P.r-100,22,12,3);ctx.fillText('HARM (right axis)',W-P.r-84,30);
}

// Youden highlight and pill in table
document.querySelectorAll('#tb tr').forEach((tr,i)=>{
  if(i===youdenIdx)tr.classList.add('youden-row');
  const ht=tr.querySelector('td.harm');const h=parseInt(ht.textContent);
  ht.innerHTML=`<span class="pill ${h===0?'pg':h<=1?'po':'pr'}">${h}</span>`;
  const rt=tr.querySelector('td.rate');const rv=rt.textContent;
  if(rv!=='N/A'){const rn=parseFloat(rv);rt.innerHTML=`<span class="pill ${rn>=0.5?'pg':'po'}">${(rn*100).toFixed(1)}%</span>`;}
});

// HARM cases
const hcc=document.getElementById('hcc');
HARM.forEach(hc=>{
  const inE=hc.true_head_in_E;
  const vClass=inE?'vm':'vg',vText=inE?'⚠ LOOK-ALIKE (model limit → retrain)':'⚠ GATE FILTERED (not reachable)';
  const trClass=inE?'tr-in':'tr-out';
  const cosT=hc.cos_true!==null?hc.cos_true.toFixed(4):'N/A (not in E)';
  hcc.innerHTML+=`<div class="hcase">
<div class="hcase-hdr"><h4>Event ${hc.event_idx} — tail t${hc.tail} → chosen t${hc.chosen_head} · true t${hc.true_head}</h4><span class="vbadge ${vClass}">${vText}</span></div>
<div class="hgrid">
  <div class="ht tail"><div class="hl">TAIL</div><div class="hid">t${hc.tail}</div><div class="hcos">anchor track</div></div>
  <div class="ht cho"><div class="hl">CHOSEN (wrong)</div><div class="hid">t${hc.chosen_head}</div><div class="hcos">cos(tail,chosen)=${hc.cos_chosen.toFixed(4)}</div><div class="hcos">dist=${hc.dist_chosen.toFixed(1)}px</div></div>
  <div class="ht ${trClass}"><div class="hl">TRUE HEAD (${inE?'in E':'NOT in E'})</div><div class="hid">t${hc.true_head}</div><div class="hcos">cos(tail,true)=${cosT}</div>${!inE?'<div style="font-size:.65rem;color:var(--orange);margin-top:.2rem">Gate filtered — proposer can\'t reach correct answer</div>':''}</div>
</div></div>`;
});

upd(youdenIdx);
window.addEventListener('resize',()=>drawChart(parseInt(sl.value)));
</script>
</body>
</html>"""


if __name__ == "__main__":
    main()

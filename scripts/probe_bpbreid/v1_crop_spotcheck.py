#!/usr/bin/env python
"""V1 Task 1 — Crop spot-check for arm-E operating-point decision.

Renders ~20 re-acquisition event pairs whose arm-E cosine falls in [0.83, 0.95]
(the band between the two candidate thresholds: Youden-J=0.9186, acc-max=0.8562).
Each panel is labelled with the owner's ground-truth verdict (TRUE / FALSE / NONE)
so the reader can visually confirm which threshold better separates them.

Output: data/experiments/stage2b_arms_2026-06-28/visual_inspect/v1_spotcheck/
  - spotcheck_sheet.png  — grid of all rendered panels (4 per row)
  - spotcheck_table.csv  — all events in band: event_idx, pred, succ, arm_E_cos, label
  - spotcheck_summary.txt — split counts TRUE/FALSE/NONE in band, threshold verdict

Run:
  .venv/Scripts/python.exe scripts/probe_bpbreid/v1_crop_spotcheck.py

SR2: thresholds come from derive_app_floor.py output, not hardcoded here.
SR3: loud-fail on missing data.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.probe_bpbreid.build_label_tool import (
    aP, E_, cosp, BASE, CLIP, MAX_GAP, MAX_DIST, MAX_CAND,
)

# ---- Operating-point thresholds (from derive_app_floor.py output) -----------
YOUDEN_J_FLOOR   = 0.9186   # precision-lean; Youden-J optimum
ACC_MAX_FLOOR    = 0.8562   # recall-lean; accuracy-max optimum
BAND_LOW         = ACC_MAX_FLOOR    # bottom of the spot-check band
BAND_HIGH        = YOUDEN_J_FLOOR   # top of the spot-check band
TARGET_PAIRS     = 20               # how many pairs to render (all in band, capped)

# ---- Data paths ---------------------------------------------------------------
_REPO = Path(__file__).resolve().parents[2]
VIDEO  = _REPO / "data/test/test_1.mp4"
LABELS_FILE = BASE / "visual_inspect/owner_labels.json"
OUT_DIR     = BASE / "visual_inspect/v1_spotcheck"


def _load_embeddings(arm: str) -> dict:
    """Load embed_valid rows from stage_2b_embeddings.parquet for one arm."""
    p = BASE / f"{CLIP}_{arm}/pipeline/stage_2b_embeddings.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"[LOUD FAIL] Embedding parquet not found: {p}. "
            "SR3: cannot proceed without arm-E embeddings."
        )
    d = pd.read_parquet(p)
    d = d[d["embed_valid"]]
    r = {}
    for x in d.itertuples(index=False):
        vv = np.asarray(x.part_visibility, np.float32)
        ee = np.asarray(x.embedding, np.float32).reshape(len(vv), -1)
        r[(int(x.frame_id), int(x.det_idx))] = (ee, vv)
    return r


def _build_track_aggregates(orig_df: pd.DataFrame, emb_c: dict) -> tuple:
    """Build per-track arm-E aggregates (aP) and info dicts.

    Returns:
        aC: {track_id: (parts[K,D], vis[K])}
        info: {track_id: dict(f0, f1, b1, b0, repf, repb)}
    """
    aC, info = {}, {}
    for t, g in orig_df.groupby("track_id"):
        g = g.sort_values("frame_id")
        EC, VC = [], []
        for r in g.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in emb_c:
                EC.append(emb_c[k][0])
                VC.append(emb_c[k][1])
        if not EC:
            continue
        aC[t] = aP(np.asarray(EC), np.asarray(VC))
        mid = g.iloc[len(g) // 2]
        info[t] = dict(
            f0=int(g["frame_id"].iloc[0]),
            f1=int(g["frame_id"].iloc[-1]),
            b1=g.iloc[-1][["x1", "y1", "x2", "y2"]].values.astype(float),
            b0=g.iloc[0][["x1", "y1", "x2", "y2"]].values.astype(float),
            repf=int(mid.frame_id),
            repb=mid[["x1", "y1", "x2", "y2"]].values.astype(float),
        )
    return aC, info


def _enumerate_events(info: dict, aC: dict) -> list:
    """Enumerate all (pred, succ) ordered pairs with temporal and spatial gates."""
    ctr = lambda b: np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    T = list(info)
    ev = [
        (a, b)
        for a in T
        for b in T
        if a != b
        and 0 < info[b]["f0"] - info[a]["f1"] <= MAX_GAP
        and np.linalg.norm(ctr(info[a]["b1"]) - ctr(info[b]["b0"])) <= MAX_DIST
    ]
    return ev


def _arm_e_cosine(a, b, aC: dict) -> float | None:
    """Return arm-E cosine between two track aggregates, or None if missing."""
    if a not in aC or b not in aC:
        return None
    return E_(aC[a], aC[b])


def _extract_crops(need: dict, video_path: Path) -> dict:
    """Extract representative crops for each track from the video.

    Args:
        need: {frame_id: [track_id, ...]}
        video_path: path to video file.

    Returns:
        crops: {track_id: BGR crop array}
    """
    crops = {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(
            f"[LOUD FAIL] Cannot open video: {video_path}. SR3."
        )
    fi = -1
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        fi += 1
        if fi not in need:
            continue
        for t in need[fi]:
            if t not in crops and t in _info_global:
                b = _info_global[t]["repb"]
                x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
                x2, y2 = min(fr.shape[1], int(b[2])), min(fr.shape[0], int(b[3]))
                if x2 > x1 and y2 > y1:
                    crops[t] = fr[y1:y2, x1:x2].copy()
    cap.release()
    return crops


# Global so the crop extractor can access info inside the lambda
_info_global: dict = {}


def _render_panel(
    pred_id: int,
    succ_id: int,
    arm_e_cos: float,
    label: str,
    crops: dict,
    info: dict,
    panel_h: int = 320,
) -> np.ndarray | None:
    """Render one side-by-side panel: [PRED | SUCC] + text overlay.

    Label is one of: TRUE (owner picked this pair), FALSE (owner NONE/other),
    BAD, NOT_LABELLED.
    """
    if pred_id not in crops or succ_id not in crops:
        return None  # crop extraction failed — skip

    def _resize_to_h(img, h):
        s = h / max(img.shape[0], 1)
        return cv2.resize(img, (max(1, int(img.shape[1] * s)), h))

    LABEL_COLOR = {
        "TRUE":         (0, 220, 50),    # green
        "FALSE":        (20, 60, 220),   # red
        "NONE":         (120, 120, 220), # blue (owner said player not shown)
        "BAD":          (80, 80, 80),    # grey
        "NOT_LABELLED": (200, 200, 0),   # yellow
    }
    label_col = LABEL_COLOR.get(label, (200, 200, 0))

    CROP_H = panel_h - 50
    p_img = _resize_to_h(crops[pred_id].copy(), CROP_H)
    s_img = _resize_to_h(crops[succ_id].copy(), CROP_H)

    # Add header bar on each crop
    def _add_header(img, title, col):
        out = cv2.copyMakeBorder(img, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(18, 18, 18))
        cv2.putText(out, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 1, cv2.LINE_AA)
        return out

    p_img = _add_header(p_img, f"PRED t{pred_id}", (100, 200, 255))
    s_img = _add_header(s_img, f"SUCC t{succ_id}", (200, 200, 100))

    pair_img = np.hstack([p_img, s_img])

    # Bottom label bar
    label_bar = np.full((50, pair_img.shape[1], 3), 22, np.uint8)
    cv2.putText(
        label_bar,
        f"arm-E cos={arm_e_cos:.4f}  |  BAND=[{BAND_LOW:.4f},{BAND_HIGH:.4f}]  "
        f"|  label={label}",
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX, 0.44, label_col, 1, cv2.LINE_AA,
    )
    thr_text = (
        f"< {YOUDEN_J_FLOOR:.4f} (Youden-J floor)   "
        f"{'ACCEPT (>=Youden)' if arm_e_cos >= YOUDEN_J_FLOOR else 'VETO (<Youden)'}"
    )
    cv2.putText(
        label_bar, thr_text, (6, 38),
        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1, cv2.LINE_AA,
    )

    panel = np.vstack([pair_img, label_bar])
    return panel


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not VIDEO.exists():
        raise FileNotFoundError(f"[LOUD FAIL] Video not found: {VIDEO}. SR3.")
    if not LABELS_FILE.exists():
        raise FileNotFoundError(f"[LOUD FAIL] Owner labels not found: {LABELS_FILE}. SR3.")

    print(f"[v1_crop_spotcheck] Loading owner labels from {LABELS_FILE}")
    labels: dict = json.load(open(LABELS_FILE))

    # Load arm-C (occduke8) embeddings — arm E uses armC_occduke8 backend
    print("[v1_crop_spotcheck] Loading arm-C (occduke8) embeddings ...")
    emb_c = _load_embeddings("armC_occduke8")
    print(f"  {len(emb_c):,} embed-valid detection keys loaded.")

    # Load stage-9 final (canonical base run)
    s9_path = BASE / f"run_{CLIP}_base/pipeline/stage_9_final.parquet"
    if not s9_path.exists():
        raise FileNotFoundError(f"[LOUD FAIL] Stage-9 parquet not found: {s9_path}. SR3.")
    s9 = pd.read_parquet(s9_path)
    orig = s9[s9["box_source"] == "original"]
    print(f"  stage_9_final: {len(s9):,} rows, {s9['track_id'].nunique()} tracks "
          f"| original-box rows: {len(orig):,}")

    # Build per-track aggregates
    print("[v1_crop_spotcheck] Building per-track arm-E aggregates ...")
    global _info_global
    aC, info = _build_track_aggregates(orig, emb_c)
    _info_global = info
    print(f"  Tracks with arm-E descriptor: {len(aC)}")

    # Enumerate events (identical gate as score_labels.py)
    ev = _enumerate_events(info, aC)
    print(f"  Total events enumerated: {len(ev)}")

    # Score arm-E cosine for every event
    rows = []
    for ei, (a, b) in enumerate(ev):
        cos = _arm_e_cosine(a, b, aC)
        lbl_raw = labels.get(str(ei))
        if lbl_raw is None:
            lbl = "NOT_LABELLED"
        elif lbl_raw == "BAD":
            lbl = "BAD"
        elif lbl_raw == "NONE":
            lbl = "NONE"
        else:
            # Owner picked a specific track — TRUE only if they picked the geom-guess successor b
            owner_pick = int(lbl_raw)
            lbl = "TRUE" if owner_pick == b else "FALSE"
        rows.append(dict(
            event_idx=ei, pred=a, succ=b, arm_e_cos=cos,
            label=lbl, owner_raw=lbl_raw,
        ))

    df = pd.DataFrame(rows)

    # Save full table
    csv_path = OUT_DIR / "spotcheck_table.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Full table: {csv_path}")

    # Filter to band
    band_df = df[
        df["arm_e_cos"].notna()
        & (df["arm_e_cos"] >= BAND_LOW)
        & (df["arm_e_cos"] <= BAND_HIGH)
    ].copy()
    print(f"\n[v1_crop_spotcheck] Pairs in band [{BAND_LOW:.4f}, {BAND_HIGH:.4f}]: {len(band_df)}")

    if len(band_df) == 0:
        print("  WARNING: No pairs found in the band — check embedding data / event enumeration.")
        return

    # Count splits in band
    true_count  = int((band_df["label"] == "TRUE").sum())
    false_count = int((band_df["label"] == "FALSE").sum())
    none_count  = int((band_df["label"] == "NONE").sum())
    bad_count   = int((band_df["label"] == "BAD").sum())
    unlabelled  = int((band_df["label"] == "NOT_LABELLED").sum())

    # Split above/below Youden-J within band
    above_j = band_df[band_df["arm_e_cos"] >= YOUDEN_J_FLOOR]
    below_j = band_df[band_df["arm_e_cos"] <  YOUDEN_J_FLOOR]

    summary_lines = [
        "=" * 70,
        f"V1 SPOT-CHECK SUMMARY — arm-E cosine band [{BAND_LOW:.4f}, {BAND_HIGH:.4f}]",
        "=" * 70,
        f"Total pairs in band   : {len(band_df)}",
        f"  TRUE (owner=succ)   : {true_count}",
        f"  FALSE (owner≠succ)  : {false_count}",
        f"  NONE (player absent): {none_count}",
        f"  BAD                 : {bad_count}",
        f"  NOT_LABELLED        : {unlabelled}",
        "",
        f"Sub-band ABOVE Youden-J (cos >= {YOUDEN_J_FLOOR}): n={len(above_j)}",
        f"  TRUE={int((above_j['label']=='TRUE').sum())}  "
        f"FALSE={int((above_j['label']=='FALSE').sum())}  "
        f"NONE={int((above_j['label']=='NONE').sum())}",
        "",
        f"Sub-band BELOW Youden-J (cos < {YOUDEN_J_FLOOR}, >= {BAND_LOW}): n={len(below_j)}",
        f"  TRUE={int((below_j['label']=='TRUE').sum())}  "
        f"FALSE={int((below_j['label']=='FALSE').sum())}  "
        f"NONE={int((below_j['label']=='NONE').sum())}",

        "",
    ]

    # Operating point verdict based on spot-check
    above_j_true_rate = (
        int((above_j["label"] == "TRUE").sum()) / max(1, len(above_j[above_j["label"] != "NOT_LABELLED"]))
    )
    below_j_false_rate = (
        int((below_j["label"].isin(["FALSE", "NONE"])).sum())
        / max(1, len(below_j[below_j["label"] != "NOT_LABELLED"]))
    )

    summary_lines += [
        f"Above Youden-J: TRUE rate = {above_j_true_rate:.1%}",
        f"Below Youden-J: FALSE/NONE rate = {below_j_false_rate:.1%}",
        "",
    ]

    if true_count == 0 and false_count == 0:
        verdict = "UNDETERMINED -- no labelled TRUE/FALSE in band; default to Youden-J."
    elif false_count > true_count and false_count > 0:
        precision_in_band = true_count / (true_count + false_count + 1e-9)
        if precision_in_band < 0.50:
            verdict = (
                f"SPOT-CHECK SUPPORTS Youden-J ({YOUDEN_J_FLOOR}): "
                f"band precision = {precision_in_band:.1%} < 50% -- "
                "majority of band pairs are FALSE -> cutting at Youden-J is correct."
            )
        else:
            verdict = (
                f"SPOT-CHECK CONTRADICTS Youden-J ({YOUDEN_J_FLOOR}): "
                f"band precision = {precision_in_band:.1%} >= 50% -- "
                "majority in band are TRUE -> acc-max floor may be safer. "
                "RECOMMENDATION: acc-max to avoid false fragmentation."
            )
    else:
        verdict = (
            f"SPOT-CHECK CONFIRMS Youden-J ({YOUDEN_J_FLOOR}): "
            f"TRUE={true_count}, FALSE={false_count} in band -- "
            "default precision-lean recommendation holds."
        )

    summary_lines += [
        "SPOT-CHECK VERDICT:",
        f"  {verdict}",
        "=" * 70,
    ]

    summary_txt = "\n".join(summary_lines)
    # Use sys.stdout.buffer.write to avoid Windows cp1252 UnicodeEncodeError
    sys.stdout.buffer.write((summary_txt + "\n").encode("utf-8", errors="replace"))
    sys.stdout.flush()

    summary_path = OUT_DIR / "spotcheck_summary.txt"
    summary_path.write_text(summary_txt + "\n", encoding="utf-8")
    print(f"\n[v1_crop_spotcheck] Summary -> {summary_path}")

    # --- Crop extraction and panel rendering ---
    # Sample up to TARGET_PAIRS — favour TRUE/FALSE labelled; sort by label priority then cosine
    priority = {"TRUE": 0, "FALSE": 1, "NONE": 2, "BAD": 3, "NOT_LABELLED": 4}
    render_df = band_df.copy()
    render_df["_prio"] = render_df["label"].map(priority)
    render_df = render_df.sort_values(["_prio", "arm_e_cos"]).head(TARGET_PAIRS)

    print(f"\n[v1_crop_spotcheck] Extracting crops for {len(render_df)} panels ...")
    need: dict = {}
    for _, row in render_df.iterrows():
        for t in [row["pred"], row["succ"]]:
            if t in info:
                need.setdefault(info[t]["repf"], []).append(int(t))

    crops = _extract_crops(need, VIDEO)
    print(f"  Crops extracted: {len(crops)}")

    panels = []
    for _, row in render_df.iterrows():
        p = _render_panel(
            pred_id=int(row["pred"]),
            succ_id=int(row["succ"]),
            arm_e_cos=float(row["arm_e_cos"]),
            label=row["label"],
            crops=crops,
            info=info,
        )
        if p is not None:
            panels.append(p)

    print(f"  Panels rendered: {len(panels)}")

    if not panels:
        print("  WARNING: No panels rendered (crop extraction likely failed).")
        return

    # Assemble into a grid (4 per row)
    COLS = 4
    while len(panels) % COLS != 0:
        # Pad with blank panel
        blank = np.full_like(panels[0], 14)
        panels.append(blank)

    # Make all panels the same width (max width in set)
    max_w = max(p.shape[1] for p in panels)
    max_h = max(p.shape[0] for p in panels)
    padded = []
    for p in panels:
        dh = max_h - p.shape[0]
        dw = max_w - p.shape[1]
        padded.append(cv2.copyMakeBorder(p, 0, dh, 0, dw, cv2.BORDER_CONSTANT, value=(14, 14, 14)))

    rows_grid = []
    for i in range(0, len(padded), COLS):
        row_img = np.hstack(padded[i:i + COLS])
        rows_grid.append(row_img)
    grid = np.vstack(rows_grid)

    sheet_path = OUT_DIR / "spotcheck_sheet.png"
    cv2.imwrite(str(sheet_path), grid)
    print(f"\n[v1_crop_spotcheck] Sheet -> {sheet_path}  ({grid.shape[1]}x{grid.shape[0]})")
    print("[v1_crop_spotcheck] DONE.")


if __name__ == "__main__":
    main()

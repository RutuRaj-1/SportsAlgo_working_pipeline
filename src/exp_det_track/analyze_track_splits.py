"""
analyze_track_splits.py
=======================
Classifies every track EMERGE event in stage_9_final.parquet by its likely cause:

  NOISE          Track lived <= MIN_TRACK_LEN frames — ghost detection or 1-frame artifact.
  CHUNK_STITCH   Track ID >= 200000 AND lived long — real player, chunk-stitched ID (Stage 5 artefact).
  CHUNK_GHOST    Track ID >= 200000 AND lived short — single-frame chunk-boundary ghost.
  PAN_ARTIFACT   Many tracks died simultaneously near this frame (GMC failure cluster).
  REENTRY        New track emerged near an image edge (player returned to frame).
  OCCLUSION      Predecessor found nearby in space+time, gap > PAN_GAP_THRESH frames.
  SPLIT          Predecessor found very close in space, short gap — tracker lost then re-found
                 a player who was never really absent.
  NEW_PLAYER     No plausible predecessor found — genuinely new person entering scene.

Outputs
-------
  stdout              : formatted event table + per-cause summary
  <out_dir>/track_split_analysis.csv   : full machine-readable results
  <out_dir>/track_split_analysis.json  : compact JSON for render_overlay.py --analysis flag

Usage
-----
  cd d:\\SportsAlgo\\workspace\\football_vision

  python -m src.exp_det_track.analyze_track_splits ^
      --exp-id exp_t1000_1088 ^
      --video  data/test/test_1.mp4

  # Outputs saved to:
  #   data/experiments/exp_t1000_1088/track_split_analysis.csv
  #   data/experiments/exp_t1000_1088/track_split_analysis.json

Tunable thresholds (flags)
--------------------------
  --max-gap         90    max frames between GONE and EMERGE to be considered a predecessor
  --max-dist        280   max centroid distance (px) for predecessor matching
  --split-gap        8    gap <= this AND dist <= split-dist  → SPLIT (not OCCLUSION)
  --split-dist      90    spatial threshold for SPLIT classification
  --edge-margin    120    px from image edge to be considered "near edge" (REENTRY)
  --pan-window      12    frame window for counting concurrent deaths (PAN detection)
  --pan-min-deaths   3    min concurrent deaths in window to flag PAN
  --min-track-len    3    tracks shorter than this → NOISE
  --img-w         1920    image width  (auto-read from video if --video given)
  --img-h         1080    image height
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------------------------------------------------------
# Cause labels + flash colors (BGR) for overlay
# ---------------------------------------------------------------------------
CAUSE_META: Dict[str, Dict] = {
    "NOISE":        {"color": (120, 120, 120), "short": "NOISE"},
    "CHUNK_GHOST":  {"color": (140, 140, 140), "short": "CHNK"},
    "CHUNK_STITCH": {"color": (180, 180, 60),  "short": "STCH"},
    "PAN_ARTIFACT": {"color": (40,  60,  220), "short": "PAN"},
    "REENTRY":      {"color": (220, 140, 40),  "short": "RENT"},
    "OCCLUSION":    {"color": (220, 60,  220), "short": "OCCL"},
    "SPLIT":        {"color": (40,  220, 220), "short": "SPLT"},
    "NEW_PLAYER":   {"color": (60,  230, 60),  "short": "NEW"},
}


# ---------------------------------------------------------------------------
@dataclass
class TrackEvent:
    track_id:         int
    emerge_frame:     int
    gone_frame:       int          # last_frame + 1  (estimated death)
    track_len:        int          # number of frames the track appears
    emerge_cx:        float
    emerge_cy:        float
    gone_cx:          float        # centroid at last frame
    gone_cy:          float
    near_edge_emerge: bool
    near_edge_gone:   bool
    cause:            str  = "?"
    predecessor_id:   Optional[int]   = None
    gap_frames:       Optional[int]   = None
    dist_px:          Optional[float] = None
    concurrent_deaths: int = 0        # deaths in pan-window around emerge_frame
    note:             str = ""


# ---------------------------------------------------------------------------
def _centroid(row_dict) -> Tuple[float, float]:
    return (row_dict["cx"], row_dict["cy"])


def _dist(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _near_edge(cx: float, cy: float, margin: int, img_w: int, img_h: int) -> bool:
    return (cx < margin or cx > img_w - margin
            or cy < margin or cy > img_h - margin)


# ---------------------------------------------------------------------------
def _read_video_dims(video_path: str) -> Tuple[int, int]:
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if w > 0 and h > 0:
            return w, h
    except Exception:
        pass
    return 1920, 1080


# ---------------------------------------------------------------------------
def analyze(
    exp_id:         str,
    video_path:     Optional[str] = None,
    max_gap:        int   = 90,
    max_dist:       float = 280.0,
    split_gap:      int   = 8,
    split_dist:     float = 90.0,
    edge_margin:    int   = 120,
    pan_window:     int   = 12,
    pan_min_deaths: int   = 3,
    min_track_len:  int   = 3,
    img_w:          int   = 1920,
    img_h:          int   = 1080,
) -> List[TrackEvent]:

    # --- Video dims ---
    if video_path:
        img_w, img_h = _read_video_dims(video_path)
        print(f"[analyze] Video dims: {img_w}×{img_h}")

    # --- Load parquet ---
    pq_path = (
        _REPO_ROOT / "data" / "experiments" / exp_id / "pipeline"
        / "stage_9_final.parquet"
    )
    if not pq_path.exists():
        raise FileNotFoundError(f"Parquet not found: {pq_path}")
    print(f"[analyze] Loading: {pq_path}")

    df = pd.read_parquet(pq_path)
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0
    df["frame_id"] = df["frame_id"].astype(int)
    df = df.sort_values("frame_id")

    # --- Per-track aggregates ---
    tg = df.groupby("track_id")
    first_frame: Dict[int, int]   = tg["frame_id"].min().to_dict()
    last_frame:  Dict[int, int]   = tg["frame_id"].max().to_dict()
    track_len:   Dict[int, int]   = tg["frame_id"].count().to_dict()

    first_row = (df.sort_values("frame_id")
                   .groupby("track_id")[["cx", "cy"]].first().to_dict("index"))
    last_row  = (df.sort_values("frame_id")
                   .groupby("track_id")[["cx", "cy"]].last().to_dict("index"))

    all_tids = sorted(first_frame.keys())

    # --- GONE density per frame (for PAN detection) ---
    # death_frame = last_frame[tid] + 1
    gone_density: Dict[int, List[int]] = defaultdict(list)   # frame -> [tids]
    for tid in all_tids:
        death_f = last_frame[tid] + 1
        gone_density[death_f].append(tid)

    def _concurrent_deaths_near(frame: int) -> int:
        count = 0
        for f in range(frame - pan_window, frame + pan_window + 1):
            count += len(gone_density.get(f, []))
        return count

    # --- Build events ---
    events: List[TrackEvent] = []

    for tid in all_tids:
        ef = first_frame[tid]
        lf = last_frame[tid]
        tlen = track_len[tid]

        ecx, ecy = first_row[tid]["cx"], first_row[tid]["cy"]
        gcx, gcy = last_row[tid]["cx"],  last_row[tid]["cy"]

        ne_emerge = _near_edge(ecx, ecy, edge_margin, img_w, img_h)
        ne_gone   = _near_edge(gcx, gcy, edge_margin, img_w, img_h)

        concurrent = _concurrent_deaths_near(ef)

        evt = TrackEvent(
            track_id          = int(tid),
            emerge_frame      = ef,
            gone_frame        = lf + 1,
            track_len         = tlen,
            emerge_cx         = round(ecx, 1),
            emerge_cy         = round(ecy, 1),
            gone_cx           = round(gcx, 1),
            gone_cy           = round(gcy, 1),
            near_edge_emerge  = ne_emerge,
            near_edge_gone    = ne_gone,
            concurrent_deaths = concurrent,
        )
        events.append(evt)

    # --- Predecessor matching ---
    # For each EMERGE, find the closest GONE track in space+time.
    # A track G is a candidate predecessor for T if:
    #   last_frame[G] in [emerge_frame[T] - max_gap,  emerge_frame[T] + 3]
    #   AND G != T
    #   AND spatial dist <= max_dist

    # Build: {death_frame -> [(tid, (cx,cy))]}
    dead_at: Dict[int, List[Tuple[int, float, float]]] = defaultdict(list)
    for tid in all_tids:
        df_death = last_frame[tid] + 1
        gcx = last_row[tid]["cx"]
        gcy = last_row[tid]["cy"]
        dead_at[df_death].append((int(tid), gcx, gcy))

    for evt in events:
        ef   = evt.emerge_frame
        ecx  = evt.emerge_cx
        ecy  = evt.emerge_cy

        best_tid:  Optional[int]   = None
        best_dist: float           = float("inf")
        best_gap:  int             = 0

        # Gather all tracks that died in [ef - max_gap, ef + 3]
        for death_f in range(ef - max_gap, ef + 4):
            for (dead_tid, dcx, dcy) in dead_at.get(death_f, []):
                if dead_tid == evt.track_id:
                    continue
                d = _dist((ecx, ecy), (dcx, dcy))
                if d < best_dist and d <= max_dist:
                    best_dist = d
                    best_tid  = dead_tid
                    best_gap  = ef - (death_f - 1)  # death_f = last_frame+1, so last_frame = death_f-1

        if best_tid is not None:
            evt.predecessor_id = best_tid
            evt.gap_frames     = best_gap
            evt.dist_px        = round(best_dist, 1)

    # --- Classification ---
    CHUNK_ID_THRESH = 200000

    for evt in events:
        tid  = evt.track_id
        tlen = evt.track_len
        is_chunk = (tid >= CHUNK_ID_THRESH)

        # 1. Short-lived chunk ghost
        if is_chunk and tlen <= min_track_len:
            evt.cause = "CHUNK_GHOST"
            evt.note  = "chunk-boundary 1-frame ghost (Stage 5 seam)"
            continue

        # 2. Long-lived chunk-stitched track (real player, relabelled ID)
        if is_chunk and tlen > min_track_len:
            evt.cause = "CHUNK_STITCH"
            evt.note  = "real player; ID assigned by Stage-5 chunk merge"
            continue

        # 3. Noise (very short-lived, non-chunk)
        if tlen <= min_track_len:
            evt.cause = "NOISE"
            evt.note  = f"only {tlen} frame(s) — ghost detection or mis-track"
            continue

        has_pred = evt.predecessor_id is not None

        # 4. PAN artifact: large death cluster around this emerge frame
        #    AND a predecessor exists within short gap
        if (evt.concurrent_deaths >= pan_min_deaths
                and has_pred
                and evt.gap_frames is not None
                and evt.gap_frames <= 20):
            evt.cause = "PAN_ARTIFACT"
            evt.note  = (
                f"{evt.concurrent_deaths} deaths in ±{pan_window}f window; "
                f"GMC likely failed"
            )
            continue

        # 5. SPLIT: predecessor close in space AND short gap
        if (has_pred
                and evt.gap_frames is not None and evt.gap_frames <= split_gap
                and evt.dist_px    is not None and evt.dist_px    <= split_dist):
            evt.cause = "SPLIT"
            evt.note  = (
                f"predecessor #{evt.predecessor_id} only "
                f"{evt.gap_frames}f/{evt.dist_px:.0f}px away — tracker lost+re-found"
            )
            continue

        # 6. REENTRY: new track near image edge
        if evt.near_edge_emerge:
            evt.cause = "REENTRY"
            edge_side = _edge_side(evt.emerge_cx, evt.emerge_cy, edge_margin, img_w, img_h)
            evt.note  = f"emerged near {edge_side} edge"
            if has_pred:
                evt.note += f"; closest prior track #{evt.predecessor_id} ({evt.dist_px:.0f}px, {evt.gap_frames}f)"
            continue

        # 7. OCCLUSION: predecessor found within max_gap + max_dist
        if has_pred:
            evt.cause = "OCCLUSION"
            evt.note  = (
                f"predecessor #{evt.predecessor_id} "
                f"{evt.gap_frames}f ago, {evt.dist_px:.0f}px"
            )
            continue

        # 8. Default: genuinely new player
        evt.cause = "NEW_PLAYER"
        evt.note  = "no plausible predecessor in space+time window"

    return events


def _edge_side(cx, cy, margin, img_w, img_h) -> str:
    sides = []
    if cx < margin:           sides.append("LEFT")
    if cx > img_w - margin:   sides.append("RIGHT")
    if cy < margin:           sides.append("TOP")
    if cy > img_h - margin:   sides.append("BOTTOM")
    return "/".join(sides) if sides else "NONE"


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _print_table(events: List[TrackEvent]) -> None:
    # Sort by emerge_frame
    sorted_ev = sorted(events, key=lambda e: e.emerge_frame)

    header = (
        f"{'tid':>8}  {'emerge':>6}  {'gone':>6}  {'len':>5}  "
        f"{'cx':>6}  {'cy':>6}  "
        f"{'pred':>8}  {'gap':>4}  {'dist':>6}  "
        f"{'deaths':>6}  {'edge':>4}  {'cause':<14}  note"
    )
    print("\n" + "=" * 120)
    print(header)
    print("-" * 120)
    for e in sorted_ev:
        pred_str = f"#{e.predecessor_id}" if e.predecessor_id else "-"
        gap_str  = str(e.gap_frames)  if e.gap_frames  is not None else "-"
        dist_str = f"{e.dist_px:.0f}" if e.dist_px     is not None else "-"
        edge_str = "Y" if (e.near_edge_emerge or e.near_edge_gone) else "n"
        print(
            f"{e.track_id:>8}  {e.emerge_frame:>6}  {e.gone_frame:>6}  {e.track_len:>5}  "
            f"{e.emerge_cx:>6.0f}  {e.emerge_cy:>6.0f}  "
            f"{pred_str:>8}  {gap_str:>4}  {dist_str:>6}  "
            f"{e.concurrent_deaths:>6}  {edge_str:>4}  {e.cause:<14}  {e.note}"
        )
    print("=" * 120)

    # Summary
    from collections import Counter
    cause_counts = Counter(e.cause for e in events)
    print("\nSUMMARY")
    print("-" * 40)
    for cause, n in sorted(cause_counts.items(), key=lambda x: -x[1]):
        pct = 100.0 * n / len(events)
        bar = "#" * int(pct / 3)
        print(f"  {cause:<14}  {n:>3}  {pct:>5.1f}%  {bar}")
    print(f"  {'TOTAL':<14}  {len(events):>3}")
    print()


def _save_csv(events: List[TrackEvent], out_dir: Path) -> Path:
    rows = [asdict(e) for e in events]
    df_out = pd.DataFrame(rows)
    out_path = out_dir / "track_split_analysis.csv"
    df_out.to_csv(out_path, index=False)
    return out_path


def _save_json(events: List[TrackEvent], out_dir: Path) -> Path:
    """JSON consumed by render_overlay.py --analysis flag."""
    out: Dict = {}
    for e in events:
        meta = CAUSE_META.get(e.cause, {"color": (255, 255, 255), "short": "?"})
        out[str(e.track_id)] = {
            "emerge_frame":    e.emerge_frame,
            "gone_frame":      e.gone_frame,
            "track_len":       e.track_len,
            "cause":           e.cause,
            "cause_short":     meta["short"],
            "flash_color_bgr": list(meta["color"]),
            "predecessor_id":  e.predecessor_id,
            "gap_frames":      e.gap_frames,
            "dist_px":         e.dist_px,
            "near_edge":       e.near_edge_emerge,
            "concurrent_deaths": e.concurrent_deaths,
            "note":            e.note,
        }
    out_path = out_dir / "track_split_analysis.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Classify track EMERGE events in stage_9_final.parquet."
    )
    parser.add_argument("--exp-id",         required=True)
    parser.add_argument("--video",          default=None,  help="Source video (for auto frame size)")
    parser.add_argument("--max-gap",        type=int,   default=90)
    parser.add_argument("--max-dist",       type=float, default=280.0)
    parser.add_argument("--split-gap",      type=int,   default=8)
    parser.add_argument("--split-dist",     type=float, default=90.0)
    parser.add_argument("--edge-margin",    type=int,   default=120)
    parser.add_argument("--pan-window",     type=int,   default=12)
    parser.add_argument("--pan-min-deaths", type=int,   default=3)
    parser.add_argument("--min-track-len",  type=int,   default=3)
    parser.add_argument("--img-w",          type=int,   default=1920)
    parser.add_argument("--img-h",          type=int,   default=1080)
    parser.add_argument("--no-save",        action="store_true", help="Skip saving CSV/JSON")
    args = parser.parse_args()

    events = analyze(
        exp_id         = args.exp_id,
        video_path     = args.video,
        max_gap        = args.max_gap,
        max_dist       = args.max_dist,
        split_gap      = args.split_gap,
        split_dist     = args.split_dist,
        edge_margin    = args.edge_margin,
        pan_window     = args.pan_window,
        pan_min_deaths = args.pan_min_deaths,
        min_track_len  = args.min_track_len,
        img_w          = args.img_w,
        img_h          = args.img_h,
    )

    _print_table(events)

    if not args.no_save:
        out_dir = _REPO_ROOT / "data" / "experiments" / args.exp_id
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_p  = _save_csv(events, out_dir)
        json_p = _save_json(events, out_dir)
        print(f"Saved: {csv_p}")
        print(f"Saved: {json_p}")
        print(f"\nTo re-render overlay with cause labels:")
        print(
            f"  python -m src.exp_det_track.render_overlay "
            f"--exp-id {args.exp_id} "
            f"--video data/test/test_1.mp4 "
            f"--out data/test/test_1_overlay_v3.mp4 "
            f"--analysis data/experiments/{args.exp_id}/track_split_analysis.json"
        )

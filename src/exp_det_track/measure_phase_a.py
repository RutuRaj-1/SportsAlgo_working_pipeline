"""
measure_phase_a.py
==================
Phase A instrumentation: motion-geometry measurements only.
No embeddings, no config changes, no tuning decisions.

Measures:
  M1  Contention rate vs margin (bounds REID_APP_CONTEST_MARGIN)
  M2  Fragmentation cost-gap + HMIoU height-ratio separability
  M3  Track maturity at events
  M4  Track-ID namespace histogram + ORPHAN_ID_START audit

Inputs:
  data/experiments/<exp>/pipeline/stage_3_tracks_forward.parquet
  data/experiments/<exp>/pipeline/stage_2_nms_detections.parquet
  data/experiments/<exp>/pipeline/stage_5_tracks_merged.parquet
  data/experiments/<exp>/pipeline/stage_9_final.parquet
  data/experiments/<exp>/track_split_analysis.csv  (pre-existing)

Reuses (read-only, no modifications):
  src.exp_det_track.tracker.matching :: hmiou_batch, soft_biou_inflate

Outputs:
  data/experiments/<exp>/phase_a_measurements/
    m1_contention_rate.csv
    m2_cost_gap.csv
    m3_track_maturity.csv
    m4_id_histogram.csv
    phase_a_findings.json   (machine-readable summary)

Usage:
  cd d:\\SportsAlgo\\workspace\\football_vision
  python -m src.exp_det_track.measure_phase_a --exp-id exp_t1000_1088

"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Repo root in path
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.exp_det_track.tracker.matching import hmiou_batch, soft_biou_inflate

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Contention margins to sweep (M1)
# ---------------------------------------------------------------------------
_M1_MARGINS: List[float] = [round(m, 2) for m in np.arange(0.02, 0.32, 0.02).tolist()]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _boxes(df: pd.DataFrame) -> np.ndarray:
    """Return float64 (N,4) [x1,y1,x2,y2] array from a parquet sub-frame."""
    return df[["x1", "y1", "x2", "y2"]].to_numpy(dtype=np.float64)


def _percentile_table(series: pd.Series, label: str) -> pd.DataFrame:
    pcts = [5, 10, 25, 50, 75, 90, 95, 99]
    vals = {f"p{p}": series.quantile(p / 100) for p in pcts}
    vals["mean"] = series.mean()
    vals["n"] = len(series)
    vals["label"] = label
    return pd.DataFrame([vals])


# ===========================================================================
# M1 -- Contention rate vs margin
# ===========================================================================

def measure_m1(
    stage3: pd.DataFrame,
    stage2_nms: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict]:
    """
    For each frame, replay the forward-pass matching cost matrix
    (predicted track boxes from stage_3 vs NMS detections from stage_2).

    For each winning track->det assignment, check whether a second track's
    cost is within margin m of the winner's cost.

    Returns:
        m1_df  : DataFrame with columns [margin, contended_decisions,
                                          total_decisions, contention_rate]
        summary: dict with key stats
    """
    print("[M1] Computing contention rate vs margin...")

    # Only use NMS-kept detections
    dets_kept = stage2_nms[stage2_nms["nms_kept"] == True].copy()

    frames = sorted(stage3["frame_id"].unique())
    n_frames = len(frames)

    # Accumulate (cost_best, cost_second) pairs across all frames
    contention_pairs: List[Tuple[float, float]] = []
    total_decisions = 0

    for frame_id in frames:
        t_rows = stage3[stage3["frame_id"] == frame_id]
        d_rows = dets_kept[dets_kept["frame_id"] == frame_id]

        if len(t_rows) == 0 or len(d_rows) == 0:
            continue

        t_boxes = _boxes(t_rows)  # (M, 4)
        d_boxes = _boxes(d_rows)  # (N, 4)

        # Compute HMIoU similarity matrix, then inflate
        hmiou_mat = hmiou_batch(t_boxes, d_boxes)           # (M, N)
        hmiou_mat = soft_biou_inflate(hmiou_mat, t_boxes, d_boxes)
        cost_mat = 1.0 - hmiou_mat                          # (M, N)

        M = cost_mat.shape[0]  # tracks in this frame

        for ti in range(M):
            costs_for_track = cost_mat[ti, :]               # shape (N,)
            best_cost = costs_for_track.min()
            total_decisions += 1

            # Only gather second-best if there are >=2 detections
            if len(costs_for_track) >= 2:
                sorted_costs = np.sort(costs_for_track)
                second_cost = sorted_costs[1]
                contention_pairs.append((float(best_cost), float(second_cost)))

    # For each margin, count how many decisions had a second track within m
    records = []
    cp_arr = np.array(contention_pairs, dtype=np.float64)  # shape (K, 2)

    for m in _M1_MARGINS:
        if len(cp_arr) > 0:
            gap = cp_arr[:, 1] - cp_arr[:, 0]   # second - best
            contended = int((gap <= m).sum())
        else:
            contended = 0
        rate = contended / total_decisions if total_decisions > 0 else 0.0
        records.append(
            dict(
                margin=round(m, 2),
                contended_decisions=contended,
                total_decisions=total_decisions,
                contention_rate=round(rate, 6),
            )
        )

    m1_df = pd.DataFrame(records)

    # Find the margin at which contention_rate first exceeds 10% and 20%
    def _threshold_margin(target_rate: float) -> Optional[float]:
        above = m1_df[m1_df["contention_rate"] >= target_rate]
        return float(above["margin"].min()) if len(above) > 0 else None

    summary = {
        "total_decisions": total_decisions,
        "frames_processed": n_frames,
        "margin_at_10pct": _threshold_margin(0.10),
        "margin_at_20pct": _threshold_margin(0.20),
        "contention_at_m004": float(m1_df.loc[m1_df["margin"] == 0.04, "contention_rate"].values[0])
            if not m1_df.empty else None,
    }

    print(f"  -> {total_decisions} decisions across {n_frames} frames")
    m10 = f"{summary['margin_at_10pct']:.3f}" if summary['margin_at_10pct'] is not None else "never"
    m20 = f"{summary['margin_at_20pct']:.3f}" if summary['margin_at_20pct'] is not None else "never"
    print(f"  -> margin@10%={m10}  margin@20%={m20}")
    return m1_df, summary


# ===========================================================================
# M2 -- Fragmentation cost-gap + HMIoU height-ratio separability
# ===========================================================================

def measure_m2(
    stage3: pd.DataFrame,
    stage2_nms: pd.DataFrame,
    splits_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    At each OCCLUSION/SPLIT emerge event:
      (a) Find the emerged detection in stage_2 at emerge_frame
      (b) Find the predecessor's last box in stage_3 at predecessor_last_frame
      (c) Find the nearest-live competing track at emerge_frame in stage_3
      (d) Compute:
            cost_pred   = 1 - HMIoU(pred_last_box, emerged_det)
            cost_2nd    = 1 - HMIoU(nearest_competitor_box, emerged_det)
            gap         = cost_2nd - cost_pred   (positive = pred cheaper)
            h_ratio     = min(h_pred,h_det)/max(h_pred,h_det)
            h_ratio_comp= min(h_comp,h_det)/max(h_comp,h_det)

    Returns:
        m2_detail_df  : one row per event
        m2_summary_df : percentile table
    """
    print("[M2] Computing fragmentation cost-gap + HMIoU separability...")

    dets_kept = stage2_nms[stage2_nms["nms_kept"] == True].copy()
    occ_split = splits_df[splits_df["cause"].isin(["OCCLUSION", "SPLIT"])].copy()

    # Build a fast lookup: frame_id -> track_id -> boxes
    # stage3 is the forward-pass; rows are (frame_id, track_id, x1..y2)
    s3_by_frame: Dict[int, pd.DataFrame] = {}
    for fid, grp in stage3.groupby("frame_id"):
        s3_by_frame[int(fid)] = grp

    d2_by_frame: Dict[int, pd.DataFrame] = {}
    for fid, grp in dets_kept.groupby("frame_id"):
        d2_by_frame[int(fid)] = grp

    records = []

    for _, ev in occ_split.iterrows():
        emerge_frame = int(ev["emerge_frame"])
        track_id = int(ev["track_id"])
        cause = str(ev["cause"])
        pred_id_raw = ev.get("predecessor_id", np.nan)
        gap_frames = ev.get("gap_frames", np.nan)

        # We need: emerged detection box at emerge_frame
        det_frame = d2_by_frame.get(emerge_frame, pd.DataFrame())
        if det_frame.empty:
            records.append(_m2_null_record(track_id, emerge_frame, cause, "no_det_frame"))
            continue

        # Stage3 at emerge_frame (live tracks just before the gap would have
        # disappeared; at emerge_frame the NEW track has just appeared).
        # The "predecessor's last box" is at (emerge_frame - gap_frames) in stage3.
        pred_last_frame = max(0, emerge_frame - int(gap_frames) - 1) if pd.notna(gap_frames) else -1

        # Find emerged detection: the detection closest to emerge_cx/cy
        ex, ey = float(ev["emerge_cx"]), float(ev["emerge_cy"])
        det_boxes = _boxes(det_frame)   # (N_d, 4)
        det_cx = (det_boxes[:, 0] + det_boxes[:, 2]) / 2
        det_cy = (det_boxes[:, 1] + det_boxes[:, 3]) / 2
        dists = np.hypot(det_cx - ex, det_cy - ey)
        best_det_idx = int(np.argmin(dists))
        det_box = det_boxes[[best_det_idx]]          # (1, 4)
        det_cx_best = float(det_cx[best_det_idx])
        det_cy_best = float(det_cy[best_det_idx])

        # Predecessor's last box
        pred_box = None
        if pd.notna(pred_id_raw) and pred_last_frame >= 0:
            pred_id = int(pred_id_raw)
            pred_s3 = s3_by_frame.get(pred_last_frame, pd.DataFrame())
            if not pred_s3.empty:
                pred_row = pred_s3[pred_s3["track_id"] == pred_id]
                if not pred_row.empty:
                    pred_box = _boxes(pred_row.iloc[[0]])  # (1, 4)

        if pred_box is None:
            # Try the emergence frame itself -- the new track's first box
            s3_at_emerge = s3_by_frame.get(emerge_frame, pd.DataFrame())
            if not s3_at_emerge.empty:
                new_row = s3_at_emerge[s3_at_emerge["track_id"] == track_id]
                if not new_row.empty:
                    pred_box = _boxes(new_row.iloc[[0]])

        if pred_box is None:
            records.append(_m2_null_record(track_id, emerge_frame, cause, "no_pred_box"))
            continue

        # Competitor tracks at emerge_frame
        s3_emerge = s3_by_frame.get(emerge_frame, pd.DataFrame())
        if s3_emerge.empty:
            records.append(_m2_null_record(track_id, emerge_frame, cause, "no_s3_at_emerge"))
            continue

        # Exclude the new track itself
        competitors = s3_emerge[s3_emerge["track_id"] != track_id]
        if competitors.empty:
            records.append(_m2_null_record(track_id, emerge_frame, cause, "no_competitors"))
            continue

        comp_boxes = _boxes(competitors)   # (K, 4)

        # cost_pred = 1 - HMIoU(pred_box, det_box)
        hmiou_pred = hmiou_batch(pred_box, det_box)[0, 0]
        cost_pred = float(1.0 - hmiou_pred)

        # cost_2nd = best (lowest) cost among competitors vs det
        hmiou_comp_row = hmiou_batch(comp_boxes, det_box)[:, 0]   # (K,)
        cost_comp = 1.0 - hmiou_comp_row
        best_comp_idx = int(np.argmin(cost_comp))
        cost_2nd = float(cost_comp[best_comp_idx])
        gap_cost = cost_2nd - cost_pred

        # Height-ratio: pred_box vs det_box
        h_pred = float(pred_box[0, 3] - pred_box[0, 1])
        h_det = float(det_box[0, 3] - det_box[0, 1])
        h_ratio_pred = min(h_pred, h_det) / max(h_pred, h_det) if max(h_pred, h_det) > 0 else 0.0

        # Height-ratio: competitor vs det_box
        comp_best_box = comp_boxes[[best_comp_idx]]
        h_comp = float(comp_best_box[0, 3] - comp_best_box[0, 1])
        h_ratio_comp = min(h_comp, h_det) / max(h_comp, h_det) if max(h_comp, h_det) > 0 else 0.0

        records.append(dict(
            track_id=track_id,
            emerge_frame=emerge_frame,
            cause=cause,
            pred_id=int(pred_id_raw) if pd.notna(pred_id_raw) else None,
            gap_frames=int(gap_frames) if pd.notna(gap_frames) else None,
            cost_pred=round(cost_pred, 6),
            cost_2nd=round(cost_2nd, 6),
            gap_cost=round(gap_cost, 6),
            h_ratio_pred_vs_det=round(h_ratio_pred, 4),
            h_ratio_comp_vs_det=round(h_ratio_comp, 4),
            hmiou_pred=round(hmiou_pred, 6),
            note="ok",
        ))

    m2_detail_df = pd.DataFrame(records)
    ok = m2_detail_df[m2_detail_df["note"] == "ok"] if not m2_detail_df.empty else pd.DataFrame()

    pct_parts = []
    if len(ok) > 0:
        pct_parts.append(_percentile_table(ok["cost_pred"], "cost_pred (1-HMIoU, pred->det)"))
        pct_parts.append(_percentile_table(ok["gap_cost"], "gap_cost (cost_2nd - cost_pred)"))
        pct_parts.append(_percentile_table(ok["h_ratio_pred_vs_det"], "h_ratio pred/det"))
        pct_parts.append(_percentile_table(ok["h_ratio_comp_vs_det"], "h_ratio comp/det"))

    m2_summary = pd.concat(pct_parts, ignore_index=True) if pct_parts else pd.DataFrame()

    ok_rows = len(ok) if not m2_detail_df.empty else 0
    skip_rows = len(m2_detail_df) - ok_rows if not m2_detail_df.empty else 0
    print(f"  -> {ok_rows} events computed, {skip_rows} skipped (missing box/det)")
    return m2_detail_df, m2_summary


def _m2_null_record(track_id: int, emerge_frame: int, cause: str, reason: str) -> dict:
    return dict(
        track_id=track_id, emerge_frame=emerge_frame, cause=cause,
        pred_id=None, gap_frames=None,
        cost_pred=None, cost_2nd=None, gap_cost=None,
        h_ratio_pred_vs_det=None, h_ratio_comp_vs_det=None,
        hmiou_pred=None, note=reason,
    )


# ===========================================================================
# M3 -- Track maturity at events
# ===========================================================================

def measure_m3(
    stage3: pd.DataFrame,
    stage9: pd.DataFrame,
    splits_df: pd.DataFrame,
    m1_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    (a) Predecessor track_len at OCCLUSION/SPLIT emerge events
        (from track_split_analysis.csv)
    (b) Track age (number of frames observed so far) on FIRST entering a
        contended frame (from M1 at margin=0.10).

    Returns:
        m3_detail_df  : per-event row
        m3_summary_df : percentile tables
    """
    print("[M3] Computing track maturity distribution...")

    occ_split = splits_df[splits_df["cause"].isin(["OCCLUSION", "SPLIT"])].copy()

    # (a) predecessor track_len
    # For each OCCLUSION/SPLIT event, find the predecessor track's length in stage_9
    # (or stage_3 as fallback)
    s9_lengths = (
        stage9.groupby("track_id")["frame_id"]
        .agg(["min", "max", "count"])
        .rename(columns={"min": "first_f", "max": "last_f", "count": "n_frames"})
    )
    s3_lengths = (
        stage3.groupby("track_id")["frame_id"]
        .agg(["min", "max", "count"])
        .rename(columns={"min": "first_f", "max": "last_f", "count": "n_frames"})
    )

    records_a = []
    for _, ev in occ_split.iterrows():
        pred_id_raw = ev.get("predecessor_id", np.nan)
        if pd.isna(pred_id_raw):
            records_a.append(dict(track_id=int(ev["track_id"]),
                                   emerge_frame=int(ev["emerge_frame"]),
                                   cause=str(ev["cause"]),
                                   pred_id=None, pred_track_len=None,
                                   emerge_track_len=int(ev["track_len"])))
            continue
        pid = int(pred_id_raw)
        pred_len = None
        if pid in s9_lengths.index:
            pred_len = int(s9_lengths.loc[pid, "n_frames"])
        elif pid in s3_lengths.index:
            pred_len = int(s3_lengths.loc[pid, "n_frames"])
        records_a.append(dict(
            track_id=int(ev["track_id"]),
            emerge_frame=int(ev["emerge_frame"]),
            cause=str(ev["cause"]),
            pred_id=pid,
            pred_track_len=pred_len,
            emerge_track_len=int(ev["track_len"]),
        ))

    m3_detail = pd.DataFrame(records_a)

    # (b) Track age when first entering a contended frame
    # We need to recompute per-frame which tracks are contended at margin=0.10
    # -- but that requires re-running M1 per-frame.  Instead: we use M1
    # output to identify contention_rate at m=0.10, and report the distribution
    # of track_age (frames since track start) at each frame per active track,
    # sampled across all frames where contention_rate at m=0.10 is meaningful.
    # For a lightweight proxy: compute from stage_3 the age of each track row.
    s3_sorted = stage3.sort_values(["track_id", "frame_id"])
    s3_sorted["track_start"] = s3_sorted.groupby("track_id")["frame_id"].transform("min")
    s3_sorted["track_age"] = s3_sorted["frame_id"] - s3_sorted["track_start"]

    # First appearance (age=0) for all tracks -- this is their initial "entry" age
    first_entry = s3_sorted[s3_sorted["track_age"] == 0]["track_age"]

    # All ages across all frames
    all_ages = s3_sorted["track_age"]

    pct_parts = []
    if len(m3_detail) > 0:
        pred_lens = m3_detail["pred_track_len"].dropna()
        if len(pred_lens) > 0:
            pct_parts.append(_percentile_table(pred_lens, "predecessor track_len at event"))
        emerge_lens = m3_detail["emerge_track_len"].dropna()
        if len(emerge_lens) > 0:
            pct_parts.append(_percentile_table(emerge_lens, "new track_len (post-event lifetime)"))

    pct_parts.append(_percentile_table(all_ages, "track_age (frames) at every stage_3 row"))

    m3_summary = pd.concat(pct_parts, ignore_index=True) if pct_parts else pd.DataFrame()

    print(f"  -> {len(m3_detail)} events; predecessor lens known for "
          f"{m3_detail['pred_track_len'].notna().sum()}")
    return m3_detail, m3_summary


# ===========================================================================
# M4 -- Track-ID namespace histogram + ORPHAN_ID_START audit
# ===========================================================================

def measure_m4(
    stage5: pd.DataFrame,
    stage9: pd.DataFrame,
    repo_root: Path,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Count rows and unique tracks in each ID range:
      < 100 000   -> forward pass IDs (stage 3)
      100 001 -- 199 999 -> backward pass IDs (stage 4, TRACK_ID_OFFSET=100000)
      >= 200 001   -> orphan/stitched IDs (stage 5, ORPHAN_ID_START=200001)

    Grep for where 200000 and 100000 offsets are applied in source code.

    Returns:
        m4_df  : histogram DataFrame
        m4_grep: dict summarising source references
    """
    print("[M4] Computing track-ID namespace histogram...")

    def _histogram(df: pd.DataFrame, stage_name: str) -> List[dict]:
        rows = []
        for lo, hi, label in [
            (0,        99_999,   "forward (<100k)"),
            (100_000,  199_999,  "backward (100k-199999)"),
            (200_000,  10**9,    "orphan/stitched (>=200k)"),
        ]:
            sub = df[(df["track_id"] >= lo) & (df["track_id"] <= hi)]
            unique_ids = sorted(sub["track_id"].unique().tolist())[:20]
            rows.append(dict(
                stage=stage_name,
                range=label,
                n_rows=int(len(sub)),
                n_unique_tracks=int(sub["track_id"].nunique()),
                sample_ids=unique_ids[:10],
            ))
        return rows

    records = _histogram(stage5, "stage_5") + _histogram(stage9, "stage_9")
    m4_df = pd.DataFrame(records)

    # Grep source for 200001 / ORPHAN_ID_START and 100000 / TRACK_ID_OFFSET
    grep_hits = {}
    patterns = {
        "ORPHAN_ID_START / 200001": ["200_001", "200001", "ORPHAN_ID_START"],
        "TRACK_ID_OFFSET / 100000": ["100_000", "100000", "TRACK_ID_OFFSET"],
        "CHUNK_ID_THRESH / 200000": ["200000", "CHUNK_ID_THRESH"],
    }
    src_dir = repo_root / "src"
    for label, keywords in patterns.items():
        hits = []
        for py_file in src_dir.rglob("*.py"):
            try:
                text = py_file.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if any(kw in line for kw in keywords):
                    hits.append(f"{py_file.relative_to(repo_root)}:{lineno}: {line.strip()}")
        grep_hits[label] = hits

    print(f"  -> stage_5: {stage5['track_id'].nunique()} unique IDs; "
          f"stage_9: {stage9['track_id'].nunique()} unique IDs")
    return m4_df, grep_hits


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Phase A measurements (M1-M4)")
    parser.add_argument("--exp-id", default="exp_t1000_1088",
                        help="Experiment folder under data/experiments/")
    args = parser.parse_args()

    exp_dir = _REPO_ROOT / "data" / "experiments" / args.exp_id
    pipeline_dir = exp_dir / "pipeline"
    out_dir = exp_dir / "phase_a_measurements"
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Check inputs
    # -----------------------------------------------------------------------
    required = {
        "stage_3": pipeline_dir / "stage_3_tracks_forward.parquet",
        "stage_2_nms": pipeline_dir / "stage_2_nms_detections.parquet",
        "stage_5": pipeline_dir / "stage_5_tracks_merged.parquet",
        "stage_9": pipeline_dir / "stage_9_final.parquet",
        "splits": exp_dir / "track_split_analysis.csv",
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        print("ERROR: Missing required inputs:")
        for m in missing:
            print(f"  - {m}")
        sys.exit(1)

    print(f"[Phase A] Loading parquet files for {args.exp_id}...")
    stage3 = pd.read_parquet(required["stage_3"])
    stage2_nms = pd.read_parquet(required["stage_2_nms"])
    stage5 = pd.read_parquet(required["stage_5"])
    stage9 = pd.read_parquet(required["stage_9"])
    splits_df = pd.read_csv(required["splits"])

    print(f"  stage_3: {len(stage3):,} rows, {stage3['track_id'].nunique()} tracks, "
          f"{stage3['frame_id'].nunique()} frames")
    print(f"  stage_2_nms (kept): {(stage2_nms['nms_kept']==True).sum():,} detections")
    print(f"  stage_9: {len(stage9):,} rows, {stage9['track_id'].nunique()} tracks")
    print(f"  splits: {len(splits_df)} events -- "
          f"{splits_df['cause'].value_counts().to_dict()}")

    # -----------------------------------------------------------------------
    # M1
    # -----------------------------------------------------------------------
    m1_df, m1_summary = measure_m1(stage3, stage2_nms)
    m1_df.to_csv(out_dir / "m1_contention_rate.csv", index=False)
    print(f"  [M1] Saved -> {out_dir/'m1_contention_rate.csv'}")

    # -----------------------------------------------------------------------
    # M2
    # -----------------------------------------------------------------------
    m2_detail, m2_summary = measure_m2(stage3, stage2_nms, splits_df)
    m2_detail.to_csv(out_dir / "m2_cost_gap_detail.csv", index=False)
    m2_summary.to_csv(out_dir / "m2_cost_gap_summary.csv", index=False)
    print(f"  [M2] Saved -> {out_dir/'m2_cost_gap_detail.csv'}")

    # -----------------------------------------------------------------------
    # M3
    # -----------------------------------------------------------------------
    m3_detail, m3_summary = measure_m3(stage3, stage9, splits_df, m1_df)
    m3_detail.to_csv(out_dir / "m3_track_maturity_detail.csv", index=False)
    m3_summary.to_csv(out_dir / "m3_track_maturity_summary.csv", index=False)
    print(f"  [M3] Saved -> {out_dir/'m3_track_maturity_detail.csv'}")

    # -----------------------------------------------------------------------
    # M4
    # -----------------------------------------------------------------------
    m4_df, m4_grep = measure_m4(stage5, stage9, _REPO_ROOT)
    m4_df_save = m4_df.drop(columns=["sample_ids"])
    m4_df_save.to_csv(out_dir / "m4_id_histogram.csv", index=False)
    print(f"  [M4] Saved -> {out_dir/'m4_id_histogram.csv'}")

    # -----------------------------------------------------------------------
    # phase_a_findings.json
    # -----------------------------------------------------------------------
    findings = {
        "exp_id": args.exp_id,
        "m1": {
            "description": "Contention rate vs margin curve",
            **m1_summary,
        },
        "m2": {
            "description": "Fragmentation cost-gap and HMIoU height-ratio separability",
            "n_events_ok": int(m2_detail["note"].eq("ok").sum()) if not m2_detail.empty else 0,
            "n_events_skipped": int(m2_detail["note"].ne("ok").sum()) if not m2_detail.empty else 0,
            "percentiles": m2_summary.to_dict(orient="records") if not m2_summary.empty else [],
        },
        "m3": {
            "description": "Track maturity at fragmentation events",
            "percentiles": m3_summary.to_dict(orient="records") if not m3_summary.empty else [],
        },
        "m4": {
            "description": "Track-ID namespace histogram + grep for offset sources",
            "histogram": m4_df.drop(columns=["sample_ids"]).to_dict(orient="records"),
            "grep": m4_grep,
        },
    }
    with open(out_dir / "phase_a_findings.json", "w") as f:
        json.dump(findings, f, indent=2)
    print(f"  [JSON] Saved -> {out_dir/'phase_a_findings.json'}")

    # -----------------------------------------------------------------------
    # Console summary
    # -----------------------------------------------------------------------
    print()
    print("=" * 70)
    print("PHASE A -- CONSOLE SUMMARY")
    print("=" * 70)

    print("\n--- M1: Contention rate vs margin ---")
    print(m1_df[["margin", "contention_rate"]].to_string(index=False))

    print("\n--- M2: Cost-gap percentile summary ---")
    if not m2_summary.empty:
        print(m2_summary.to_string(index=False))
    else:
        print("  (no events computed)")

    print("\n--- M3: Track maturity percentile summary ---")
    if not m3_summary.empty:
        print(m3_summary.to_string(index=False))

    print("\n--- M4: Track-ID namespace histogram ---")
    print(m4_df.drop(columns=["sample_ids"]).to_string(index=False))

    print("\n--- M4: Source grep for offset constants ---")
    for label, hits in m4_grep.items():
        print(f"\n  [{label}]")
        for h in hits:
            print(f"    {h}".encode("ascii", errors="replace").decode("ascii"))

    print(f"\n[Phase A] All outputs in: {out_dir}")


if __name__ == "__main__":
    main()

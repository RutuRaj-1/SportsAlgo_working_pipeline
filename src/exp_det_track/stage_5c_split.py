# src/exp_det_track/stage_5c_split.py
"""Stage 5c — tracklet-purity SPLIT pass (Phase-1 #2).

Runs AFTER Stage-5 merge and BEFORE Stage-6 AFLink. Reads `stage_5_tracks_merged.parquet`, cuts each
impure tracklet at its deepest appearance seam (postprocess.tracklet_split), and writes
`stage_5c_tracks_split.parquet`. Stage 6 then reads THIS file (see stage_6_aflink input resolution) so the
connector re-stitches pure fragments and rebuilds the neg-graph on pure tracklets.

Gated on STAGE5_SPLIT_ENABLED (default False). When OFF this stage logs a skip and writes NOTHING — Stage 6
reads stage_5 unchanged, so the pipeline is BYTE-IDENTICAL (new log lines only). See DISPATCH
`2026-07-11_session30_DISPATCH_phase1_2_split.md` and phase0 report I0-2.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    STAGE5_SPLIT_ENABLED,
    STAGE5_SPLIT_THRESHOLD,
    STAGE5_SPLIT_MIN_DETS,
    STAGE5_SPLIT_MIN_SIDE,
    STAGE5_SPLIT_NEW_ID_START,
    STAGE5_SPLIT_CROP_FLAGS_PATH,
    REID_CROP_GATE_MIN_KEPT,
    REID_EMBED_MODE,
    PIPELINE_FORCE_RERUN,
    JERSEY_MODE,
)
from src.exp_det_track.utils import pipeline_logger, get_checkpoint_dir, validate_schema
from src.exp_det_track.postprocess.reid_appearance import load_embeddings, load_crop_gate
from src.exp_det_track.postprocess.tracklet_split import split_tracklets

_log = pipeline_logger(__name__)

STAGE_INPUT_FILENAME  = "stage_5_tracks_merged.parquet"
STAGE_OUTPUT_FILENAME = "stage_5c_tracks_split.parquet"
# Split PROVENANCE sidecar (scoped-#1 re-stitch input): the split_derived_ids set (both halves of every
# split — the truncated earlier original id AND its 300000+ later id) plus the (earlier_id, later_id)
# forbidden-pair list (a split's own two halves must NEVER re-merge to each other). Written whenever the
# split runs; the Stage-6 scoped re-stitch policy (SPLIT_RESTITCH_ENABLED) consumes it.
STAGE_5C_PROVENANCE_FILENAME = "stage_5c_split_provenance.json"
# Same embedding producers as Stage-6 (config §4b / G2): "all" -> Stage-2b, "sampled" -> Stage-5b. The split
# needs per-det descriptors, so "all" (dense 2b) is the intended substrate; "sampled" gives sparser seams.
STAGE_2B_FILENAME = "stage_2b_embeddings.parquet"
STAGE_5B_FILENAME = "stage_5b_embeddings.parquet"


def _load_crop_gate_map(emb_df, ckpt_dir: Path):
    """Resolve the input-prep crop-flag map (#3 multi-person filter). Priority:
    (1) crop columns already in the embeddings parquet (REID_CROP_GATE_ENABLED producer) via load_crop_gate;
    (2) an optional precomputed crop-flags parquet (STAGE5_SPLIT_CROP_FLAGS_PATH, frame_id/det_idx/crop_flagged
        [+ optional crop_badness]); (3) None (no filter — loud INFO). Returns {(frame,det):(flagged,badness)} or None."""
    native = load_crop_gate(emb_df)
    if native is not None:
        _log.info("[Stage 5c][CROP-FILTER] using crop columns from the embeddings parquet (%d entries).", len(native))
        return native
    p = STAGE5_SPLIT_CROP_FLAGS_PATH.strip()
    if p:
        fp = Path(p)
        if not fp.is_absolute():
            fp = _REPO_ROOT / fp
        if not fp.exists():
            _log.warning("[Stage 5c][CROP-FILTER] STAGE5_SPLIT_CROP_FLAGS_PATH=%s not found — NO crop filter.", fp)
            return None
        cf = pd.read_parquet(fp)
        if "crop_flagged" not in cf.columns:
            _log.warning("[Stage 5c][CROP-FILTER] %s has no 'crop_flagged' column — NO crop filter.", fp)
            return None
        has_bad = "crop_badness" in cf.columns
        out = {(int(r.frame_id), int(r.det_idx)):
               (bool(r.crop_flagged), float(r.crop_badness) if has_bad else 1.0)
               for r in cf.itertuples(index=False)}
        _log.info("[Stage 5c][CROP-FILTER] loaded %d crop flags from %s (multi-person input-prep ON).", len(out), fp)
        return out
    _log.info("[Stage 5c][CROP-FILTER] no crop columns and no STAGE5_SPLIT_CROP_FLAGS_PATH — seam uses ALL "
              "embed-valid crops (no multi-person input-prep).")
    return None


def run(exp_id: Optional[str] = None, force_rerun: Optional[bool] = None) -> Optional[Path]:
    """Split impure Stage-5 tracklets. Returns the split output path when enabled, else None (OFF ⇒ inert)."""
    ckpt_dir = get_checkpoint_dir(exp_id)
    in_path  = ckpt_dir / STAGE_INPUT_FILENAME
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    if not STAGE5_SPLIT_ENABLED:
        _log.info("[Stage 5c] STAGE5_SPLIT_ENABLED=False — split SKIPPED (Stage 6 reads stage_5 unchanged; "
                  "byte-identical).")
        return None
    if JERSEY_MODE:
        _log.warning("[Stage 5c] STAGE5_SPLIT_ENABLED=True but JERSEY_MODE=True — appearance is at chance for "
                     "same-kit teammates (session-24); split FORCE-DISABLED. Stage 6 reads stage_5 unchanged.")
        return None

    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 5c] Checkpoint found — skipping. Delete %s to re-run.", out_path)
        return out_path
    if not in_path.exists():
        raise FileNotFoundError(f"[Stage 5c] Stage 5 output not found: {in_path}. Run stage_5 first.")

    t0 = time.perf_counter()
    in_df = pd.read_parquet(in_path)
    _log.info("[Stage 5c] Loaded stage 5: %d rows, %d tracks. threshold=%.2f min_dets=%d min_side=%d "
              "new_id_start=%d", len(in_df), in_df["track_id"].nunique(), STAGE5_SPLIT_THRESHOLD,
              STAGE5_SPLIT_MIN_DETS, STAGE5_SPLIT_MIN_SIDE, STAGE5_SPLIT_NEW_ID_START)

    # embeddings (mode-aware, mirrors Stage 6)
    if REID_EMBED_MODE == "sampled":
        emb_path = ckpt_dir / STAGE_5B_FILENAME
    elif REID_EMBED_MODE == "all":
        emb_path = ckpt_dir / STAGE_2B_FILENAME
    else:
        raise RuntimeError(f"[Stage 5c] LOUD-FAIL: unknown REID_EMBED_MODE='{REID_EMBED_MODE}'.")
    if not emb_path.exists():
        raise FileNotFoundError(
            f"[Stage 5c] split enabled but embeddings not found: {emb_path} (REID_EMBED_MODE={REID_EMBED_MODE}). "
            f"Run Stage 2b ('all') or Stage 5b ('sampled') with the swin6 backend first, or disable the split "
            f"(STAGE5_SPLIT_ENABLED=0).")
    emb_df = pd.read_parquet(emb_path)
    emb_by_key = load_embeddings(emb_df)
    crop_gate = _load_crop_gate_map(emb_df, ckpt_dir)

    out_df, stats = split_tracklets(
        tracks_df=in_df, emb_by_key=emb_by_key,
        threshold=STAGE5_SPLIT_THRESHOLD, min_dets=STAGE5_SPLIT_MIN_DETS,
        min_side=STAGE5_SPLIT_MIN_SIDE, new_id_start=STAGE5_SPLIT_NEW_ID_START,
        crop_gate=crop_gate, min_kept=REID_CROP_GATE_MIN_KEPT, log=_log,
    )

    # Gates (mirror Stage-6 discipline): row count preserved, no NaN id, track count only INCREASES.
    if len(out_df) != len(in_df):
        raise RuntimeError(f"[Stage 5c] CRITICAL: row count changed {len(in_df)} -> {len(out_df)} (split must "
                           "only relabel track_id, never add/drop rows).")
    if int(out_df["track_id"].isna().sum()) > 0:
        raise RuntimeError("[Stage 5c] CRITICAL: NaN track_id after split.")
    if stats["n_tracks_out"] < stats["n_tracks_in"]:
        raise RuntimeError(f"[Stage 5c] CRITICAL: tracks decreased {stats['n_tracks_in']} -> "
                           f"{stats['n_tracks_out']} (split only adds ids).")
    out_df["track_id"] = out_df["track_id"].astype("int64")
    validate_schema(out_df, "stage_5")   # same schema as Stage-5 (split only relabels track_id)

    # --- Split provenance sidecar (scoped-#1 re-stitch input) ---
    # split_derived_ids = both halves of every split; forbidden_pairs = a split's own (earlier, later) halves.
    split_derived = set()
    forbidden = []
    for rec in stats["seam_records"]:
        earlier, later = int(rec["orig_track_id"]), int(rec["new_track_id"])
        split_derived.add(earlier); split_derived.add(later)
        forbidden.append([earlier, later])
    prov = {
        "split_derived_ids": sorted(split_derived),
        "forbidden_pairs": forbidden,
        "seam_records": stats["seam_records"],
        "threshold": STAGE5_SPLIT_THRESHOLD, "n_split": stats["n_split"],
    }
    (ckpt_dir / STAGE_5C_PROVENANCE_FILENAME).write_text(json.dumps(prov, indent=2))
    _log.info("[Stage 5c] provenance -> %s (%d split-derived ids, %d forbidden pairs).",
              STAGE_5C_PROVENANCE_FILENAME, len(split_derived), len(forbidden))

    out_df.to_parquet(out_path, index=False)
    _log.info("[Stage 5c] Complete: tested=%d split=%d  tracks %d -> %d  candidate>2-identity=%d  %.2fs -> %s",
              stats["n_tested"], stats["n_split"], stats["n_tracks_in"], stats["n_tracks_out"],
              stats["n_candidate_multi_identity"], time.perf_counter() - t0, out_path.name)
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Stage 5c: tracklet-purity split (post Stage-5, pre Stage-6).")
    ap.add_argument("--exp-id", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = run(exp_id=args.exp_id, force_rerun=args.force or None)
    print(f"Stage 5c complete -> {out}")

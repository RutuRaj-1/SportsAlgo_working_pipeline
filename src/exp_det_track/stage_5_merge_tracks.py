# src/exp_det_track/stage_5_merge_tracks.py

from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    MERGE_IOU_THRESH,
    MERGE_MIN_OVERLAP_RATIO,
    PIPELINE_FORCE_RERUN,
    STAGE5_DEDUP_ENABLED,
    STAGE5_APP_VETO_ENABLED,
    STAGE5_APP_VETO_FLOOR,
    JERSEY_MODE,
)
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)
from src.exp_det_track.postprocess.lineage import (
    LINEAGE_SCHEMA_VERSION,
    LineageArtifactRef,
    STAGE_5_LINEAGE_FILENAME,
    Stage5LineageManifest,
    Stage5MergeRecord,
    Stage5SourceTrack,
    atomic_write_json,
    check_duplicate_track_frames,
    compute_file_sha256,
    resolve_job_id_from_dir,
)

_log = pipeline_logger(__name__)

STAGE3_INPUT_FILENAME = "stage_3_tracks_forward.parquet"
STAGE4_INPUT_FILENAME = "stage_4_tracks_backward.parquet"
STAGE_OUTPUT_FILENAME = "stage_5_tracks_merged.parquet"
STAGE_2B_FILENAME     = "stage_2b_embeddings.parquet"   # 1h veto input (only read when the veto is ON)

# Backward tracks that are unmatched receive IDs in the orphan namespace
ORPHAN_ID_START: int = 200_001



def _iou_single(
    b1: np.ndarray,  # shape (4,) — [x1, y1, x2, y2]
    b2: np.ndarray,  # shape (4,) — [x1, y1, x2, y2]
) -> float:
    # Intersection
    ix1 = max(b1[0], b2[0])
    iy1 = max(b1[1], b2[1])
    ix2 = min(b1[2], b2[2])
    iy2 = min(b1[3], b2[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih

    if inter == 0.0:
        return 0.0

    # Union
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter

    if union <= 0.0:
        return 0.0

    return float(inter / union)


def _compute_mean_iou(
    fwd_frames: Dict[int, np.ndarray],  # {frame_id -> [x1,y1,x2,y2]}
    bwd_frames: Dict[int, np.ndarray],  # {frame_id -> [x1,y1,x2,y2]}
) -> Tuple[float, int]:
    # Shared frame IDs: frames where both tracks are active
    shared = set(fwd_frames.keys()) & set(bwd_frames.keys())
    if not shared:
        return 0.0, 0

    # Vectorised IoU over shared frames — build arrays once
    shared_sorted = sorted(shared)
    fwd_arr = np.array([fwd_frames[f] for f in shared_sorted], dtype=np.float32)  # (N, 4)
    bwd_arr = np.array([bwd_frames[f] for f in shared_sorted], dtype=np.float32)  # (N, 4)

    # Intersection corners
    ix1 = np.maximum(fwd_arr[:, 0], bwd_arr[:, 0])
    iy1 = np.maximum(fwd_arr[:, 1], bwd_arr[:, 1])
    ix2 = np.minimum(fwd_arr[:, 2], bwd_arr[:, 2])
    iy2 = np.minimum(fwd_arr[:, 3], bwd_arr[:, 3])

    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih

    area_f = (fwd_arr[:, 2] - fwd_arr[:, 0]) * (fwd_arr[:, 3] - fwd_arr[:, 1])
    area_b = (bwd_arr[:, 2] - bwd_arr[:, 0]) * (bwd_arr[:, 3] - bwd_arr[:, 1])
    union = area_f + area_b - inter

    # Guard: union <= 0 → iou = 0
    with np.errstate(invalid="ignore", divide="ignore"):
        iou_per_frame = np.where(union > 0.0, inter / union, 0.0)

    mean_iou = float(np.mean(iou_per_frame))
    return mean_iou, len(shared_sorted)



def _build_track_frames(
    df: pd.DataFrame,
) -> Dict[int, Dict[int, np.ndarray]]:
    result: Dict[int, Dict[int, np.ndarray]] = {}
    for row in df.itertuples(index=False):
        tid = int(row.track_id)
        fid = int(row.frame_id)
        box = np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float32)
        if tid not in result:
            result[tid] = {}
        result[tid][fid] = box
    return result



def _build_cost_matrix(
    fwd_ids: List[int],
    bwd_ids: List[int],
    fwd_lookup: Dict[int, Dict[int, np.ndarray]],
    bwd_lookup: Dict[int, Dict[int, np.ndarray]],
    merge_min_overlap_ratio: float,
) -> Tuple[np.ndarray, np.ndarray]:
    n_f = len(fwd_ids)
    n_b = len(bwd_ids)
    cost_matrix = np.ones((n_f, n_b), dtype=np.float64)
    iou_matrix = np.zeros((n_f, n_b), dtype=np.float64)

    for i, fid in enumerate(fwd_ids):
        fwd_len = len(fwd_lookup[fid])
        for j, bid in enumerate(bwd_ids):
            bwd_len = len(bwd_lookup[bid])
            mean_iou, n_overlap = _compute_mean_iou(fwd_lookup[fid], bwd_lookup[bid])

            # Skip pair if temporal overlap is too small
            max_len = max(fwd_len, bwd_len)
            overlap_ratio = n_overlap / max_len if max_len > 0 else 0.0

            if overlap_ratio < merge_min_overlap_ratio:
                # Insufficient temporal overlap — treat as impossible match
                continue

            iou_matrix[i, j] = mean_iou
            cost_matrix[i, j] = 1.0 - mean_iou

    return cost_matrix, iou_matrix



def _build_stage5_app_veto(ckpt_dir: Path, fwd_df: pd.DataFrame, bwd_df: pd.DataFrame):
    """1h: build the per-track swin6 descriptors used by the Stage-5 appearance VETO.

    Returns ``(fwd_app, bwd_app)`` dicts {track_id: TrackAppearance|None}, or ``(None, None)`` when the veto
    cannot run (gate off / jersey mode / no embeddings) — callers then skip the veto entirely, leaving
    Stage-5 byte-identical. Imports live INSIDE so the default-OFF path never even imports the appearance
    stack."""
    if not STAGE5_APP_VETO_ENABLED:
        return None, None
    if JERSEY_MODE:
        # CASUAL only: appearance is at chance for same-kit teammates (session-24), so a veto would fire
        # at random and break good merges. Force-disable, loudly — same contract as §4b / the multicut.
        _log.info("[Stage 5][APP-VETO] DISABLED: JERSEY_MODE=True (same-kit appearance is at chance).")
        return None, None

    emb_path = ckpt_dir / STAGE_2B_FILENAME
    if not emb_path.exists():
        raise FileNotFoundError(
            f"[Stage 5][APP-VETO] STAGE5_APP_VETO_ENABLED=1 but {emb_path} is missing. The veto needs the "
            "Stage-2b per-detection embeddings. Run Stage 2b (REID_EMBED_ENABLED=1) or turn the veto OFF."
        )

    from src.exp_det_track.postprocess.reid_appearance import (
        load_embeddings, build_track_appearance,
    )
    emb_by_key = load_embeddings(pd.read_parquet(emb_path))
    # build_track_appearance filters on box_source == "original". Stage 3/4 predate that column because
    # every row there IS a real detection (synthetic boxes only appear at Stage-7 backfill), so add it
    # rather than fork the shared aggregator — this keeps ONE descriptor implementation across §3/§4b/1h.
    fwd_app, _ = build_track_appearance(fwd_df.assign(box_source="original"), emb_by_key, log=None)
    bwd_app, _ = build_track_appearance(bwd_df.assign(box_source="original"), emb_by_key, log=None)
    _log.info(
        "[Stage 5][APP-VETO] ENABLED floor=%.4f — descriptors: fwd=%d/%d tracks  bwd=%d/%d tracks "
        "(tracks without a descriptor ABSTAIN => never vetoed)",
        STAGE5_APP_VETO_FLOOR,
        sum(1 for v in fwd_app.values() if v is not None), len(fwd_app),
        sum(1 for v in bwd_app.values() if v is not None), len(bwd_app),
    )
    return fwd_app, bwd_app


def _stage5_app_veto_pair(fwd_app, bwd_app, fwd_id: int, bwd_id: int):
    """Decide the 1h veto for ONE motion-proposed (fwd, bwd) pair.

    Returns ``(vetoed: bool, cos: float, mode: str)``. VETO iff appearance is CONFIDENT (mode != abstain)
    AND the two sides are confidently DIFFERENT (cos < STAGE5_APP_VETO_FLOOR). Abstain => never veto."""
    from src.exp_det_track.postprocess.reid_appearance import masked_cosine_with_unmasked_fallback
    a = fwd_app.get(fwd_id)
    b = bwd_app.get(bwd_id)
    cos, mode = masked_cosine_with_unmasked_fallback(a, b)
    if mode == "abstain":
        return False, cos, mode
    return bool(cos < STAGE5_APP_VETO_FLOOR), cos, mode


def _merge_pair(
    fwd_rows: pd.DataFrame,
    bwd_rows: pd.DataFrame,
    canonical_id: int,
) -> pd.DataFrame:
    # Index both by frame_id for fast overlap detection
    fwd_by_frame: Dict[int, pd.Series] = {
        int(r.frame_id): r for r in fwd_rows.itertuples(index=False)
    }
    bwd_by_frame: Dict[int, pd.Series] = {
        int(r.frame_id): r for r in bwd_rows.itertuples(index=False)
    }

    merged_rows = []

    # All unique frames from both tracks
    all_frames = sorted(set(fwd_by_frame.keys()) | set(bwd_by_frame.keys()))

    for fid in all_frames:
        has_fwd = fid in fwd_by_frame
        has_bwd = fid in bwd_by_frame

        if has_fwd and has_bwd:
            # Overlap: keep the box with higher confidence
            fr = fwd_by_frame[fid]
            br = bwd_by_frame[fid]
            chosen = fr if float(fr.conf) >= float(br.conf) else br
        elif has_fwd:
            # Forward-only frame
            chosen = fwd_by_frame[fid]
        else:
            # Backward-only gap frame — backward fills the gap
            chosen = bwd_by_frame[fid]

        merged_rows.append({
            "frame_id":   fid,
            "track_id":   canonical_id,
            "x1":         float(chosen.x1),
            "y1":         float(chosen.y1),
            "x2":         float(chosen.x2),
            "y2":         float(chosen.y2),
            "conf":       float(chosen.conf),
            "box_source": "original",  # all boxes are original at this stage
            # §8: carry the winning box's original det_idx (losing pass's index discarded)
            "src_det_idx": int(chosen.src_det_idx),
        })

    return pd.DataFrame(merged_rows)



def _dedup_assignments(
    out_df: pd.DataFrame,   # assembled stage-5 rows (all box_source=="original")
    fwd_df: pd.DataFrame,   # stage_3 forward tracks (for the forward-pass ownership tie-break)
) -> Tuple[pd.DataFrame, dict]:
    """S1-FIX per-detection dedup: enforce (frame_id, src_det_idx) -> <=1 output track.

    A NEW pass AFTER merge + orphan assignment (the merge/orphan/Hungarian logic is untouched).
    It removes the 1,995 duplicate assignments the S1 audit measured — both sub-mechanisms:
    fwd×orphan (1:1-Hungarian orphaning) and fwd×fwd (forward/backward pass ID-disagreement carried
    through _merge_pair). Ports the audit's duplicate-detection + stage_3-ownership logic verbatim
    (scripts/probe_bpbreid/s1_stage5_dup_audit.py, session 28; FINDINGS §30.1).

    For every (frame_id, src_det_idx) carried by >=2 track_ids, keep ONE by a fully-ordered,
    deterministic tie-break (dropping a copy of the SAME physical detection never merges distinct
    players, so there is zero false-merge risk):
      1. forward-pass owner — keep the track that owns this detection in stage_3 (resolves fwd×fwd
         toward the forward tracker that owns the detection natively);
      2. else higher-confidence box — keep the assignment with the strictly-larger conf;
      3. else smaller track_id — a total order that keeps fwd-canonical (<200001) over the orphan
         (>=200001) and also breaks any residual fwd×fwd tie deterministically.

    Returns (deduped_df, stats). A track reduced to zero frames is surfaced in stats (guard only —
    the mechanism keeps every track alive on its non-shared frames).
    """
    # (frame_id, src_det_idx) -> forward-pass owner track_id in stage_3 — the same key the audit used.
    fwd_owner: Dict[Tuple[int, int], int] = {}
    for r in fwd_df.itertuples(index=False):
        fwd_owner[(int(r.frame_id), int(r.src_det_idx))] = int(r.track_id)

    # Duplicated keys: a (frame_id, src_det_idx) carried by >=2 rows. There is exactly one row per
    # (track_id, frame_id), so a group of >=2 rows == >=2 DISTINCT track_ids (the audit's definition).
    dup_mask = out_df.duplicated(subset=["frame_id", "src_det_idx"], keep=False)
    dup_df = out_df[dup_mask]

    drop_idx: List = []
    n_rule1 = n_rule2 = n_rule3 = 0
    pair_dupkeys: Dict[Tuple[int, int], int] = defaultdict(int)

    for (fid, det), sub in dup_df.groupby(["frame_id", "src_det_idx"], sort=True):
        owner = fwd_owner.get((int(fid), int(det)))
        keeper = None
        # Rule 1 — the forward-pass owner, if it is one of the candidates on this key.
        if owner is not None:
            owned = sub.index[sub["track_id"] == owner]
            if len(owned) > 0:
                keeper = owned[0]
                n_rule1 += 1
        # Rule 2 — the uniquely highest-confidence box.
        if keeper is None:
            max_conf = sub["conf"].max()
            top = sub.index[sub["conf"] == max_conf]
            if len(top) == 1:
                keeper = top[0]
                n_rule2 += 1
        # Rule 3 — smallest track_id (fwd-canonical beats orphan; final deterministic total order).
        if keeper is None:
            keeper = sub["track_id"].idxmin()
            n_rule3 += 1

        tids = sorted(int(t) for t in sub["track_id"].tolist())
        for i in range(len(tids)):
            for j in range(i + 1, len(tids)):
                pair_dupkeys[(tids[i], tids[j])] += 1
        for ix in sub.index:
            if ix != keeper:
                drop_idx.append(ix)

    tracks_before = set(int(t) for t in out_df["track_id"].unique())
    lost_tracks = (sorted(set(int(t) for t in out_df.loc[drop_idx, "track_id"].tolist()))
                   if drop_idx else [])
    deduped = out_df.drop(index=drop_idx).reset_index(drop=True)
    tracks_after = set(int(t) for t in deduped["track_id"].unique())
    dropped_tracks = sorted(tracks_before - tracks_after)

    stats = dict(
        n_dup_keys=int(dup_df.groupby(["frame_id", "src_det_idx"]).ngroups),
        n_dropped_rows=len(drop_idx),
        n_rule1_fwd_owner=n_rule1,
        n_rule2_higher_conf=n_rule2,
        n_rule3_smaller_id=n_rule3,
        n_tracks_lost_frames=len(lost_tracks),
        dropped_tracks=dropped_tracks,
        top_pairs=sorted(pair_dupkeys.items(), key=lambda kv: -kv[1])[:20],
    )
    return deduped, stats



def run(
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    merge_iou_thresh: Optional[float] = None,
    merge_min_overlap_ratio: Optional[float] = None,
    dedup_enabled: Optional[bool] = None,
) -> Path:
    # --- Resolve parameters (CLI overrides > config defaults) ---
    _iou_thresh   = merge_iou_thresh       if merge_iou_thresh is not None       else MERGE_IOU_THRESH
    _overlap_rat  = merge_min_overlap_ratio if merge_min_overlap_ratio is not None else MERGE_MIN_OVERLAP_RATIO
    _dedup        = dedup_enabled          if dedup_enabled is not None          else STAGE5_DEDUP_ENABLED

    ckpt_dir = get_checkpoint_dir(exp_id)
    in3_path = ckpt_dir / STAGE3_INPUT_FILENAME
    in4_path = ckpt_dir / STAGE4_INPUT_FILENAME
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info(
            "[Stage 5] Checkpoint found -- skipping merge. Delete %s to re-run.",
            out_path,
        )
        return out_path

    # --- Input validation ---
    if not in3_path.exists():
        raise FileNotFoundError(
            f"[Stage 5] Stage 3 output not found: {in3_path}. Run stage_3_track_forward.py first."
        )
    if not in4_path.exists():
        raise FileNotFoundError(
            f"[Stage 5] Stage 4 output not found: {in4_path}. Run stage_4_track_backward.py first."
        )

    _log.info("[Stage 5] Starting forward/backward track merge.")
    _log.info(
        "[Stage 5] merge_iou_thresh=%.2f  merge_min_overlap_ratio=%.2f  orphan_id_start=%d",
        _iou_thresh, _overlap_rat, ORPHAN_ID_START,
    )
    t_start = time.perf_counter()

    # --- Load both parquets ---
    fwd_df = pd.read_parquet(in3_path)
    bwd_df = pd.read_parquet(in4_path)

    n_fwd_tracks = fwd_df["track_id"].nunique()
    n_bwd_tracks = bwd_df["track_id"].nunique()
    _log.info(
        "[Stage 5] Loaded: forward=%d rows, %d tracks  |  backward=%d rows, %d tracks",
        len(fwd_df), n_fwd_tracks, len(bwd_df), n_bwd_tracks,
    )

    # --- Build per-track frame dicts for fast IoU computation ---
    fwd_lookup = _build_track_frames(fwd_df)
    bwd_lookup = _build_track_frames(bwd_df)

    fwd_ids = sorted(fwd_lookup.keys())   # e.g. [1, 2, ..., 27]
    bwd_ids = sorted(bwd_lookup.keys())   # e.g. [100001, 100002, ..., 100162]

    _log.info(
        "[Stage 5] Building %d x %d cost matrix (IoU)...",
        len(fwd_ids), len(bwd_ids),
    )

    # --- Build cost matrix ---
    cost_matrix, iou_matrix = _build_cost_matrix(
        fwd_ids, bwd_ids, fwd_lookup, bwd_lookup, _overlap_rat,
    )

    # --- Hungarian assignment ---
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # --- 1h: build appearance descriptors for the VETO (None,None when the veto is off => skipped) ---
    fwd_app, bwd_app = _build_stage5_app_veto(ckpt_dir, fwd_df, bwd_df)
    n_app_vetoed = 0

    # --- Accept only matches that exceed the IoU threshold ---
    accepted_pairs: List[Tuple[int, int]] = []  # (fwd_id, bwd_id) accepted matches
    pair_evidence: Dict[Tuple[int, int], Dict[str, Any]] = {}
    rejected_merge_records: List[Stage5MergeRecord] = []

    for r, c in zip(row_ind, col_ind):
        fid_val = fwd_ids[r]
        bid_val = bwd_ids[c]
        mean_iou = iou_matrix[r, c]
        shared_frames = len(set(fwd_lookup[fid_val].keys()) & set(bwd_lookup[bid_val].keys()))
        max_len = max(len(fwd_lookup[fid_val]), len(bwd_lookup[bid_val]))
        ov_ratio = round(shared_frames / max_len, 4) if max_len > 0 else 0.0

        if mean_iou >= _iou_thresh:
            # 1h VETO — motion has PROPOSED this pair; appearance may only BLOCK it, never re-pair.
            if fwd_app is not None:
                vetoed, cos, mode = _stage5_app_veto_pair(fwd_app, bwd_app, fid_val, bid_val)
                if vetoed:
                    n_app_vetoed += 1
                    _log.info(
                        "[Stage 5][APP-VETO] Match VETOED (cos=%.4f < %.4f, mode=%s): fwd_id=%d  bwd_id=%d "
                        "mean_iou=%.3f — appearance-discontinuous; bwd becomes an orphan for Stage-6 to re-stitch",
                        cos, STAGE5_APP_VETO_FLOOR, mode, fid_val, bid_val, mean_iou,
                    )
                    rejected_merge_records.append(
                        Stage5MergeRecord(
                            output_track_id=None,
                            sources=[
                                Stage5SourceTrack(stage="stage_3", track_id=fid_val, direction="forward"),
                                Stage5SourceTrack(stage="stage_4", track_id=bid_val, direction="backward"),
                            ],
                            method="stage5_app_veto",
                            accepted=False,
                            overlap_frames=shared_frames,
                            overlap_ratio=ov_ratio,
                            mean_iou=round(float(mean_iou), 4),
                            cos_sim=round(float(cos), 4) if np.isfinite(cos) else None,
                            rejection_reason=f"cos={cos:.4f} < {STAGE5_APP_VETO_FLOOR:.4f} ({mode})",
                        )
                    )
                    continue
            accepted_pairs.append((fid_val, bid_val))
            pair_evidence[(fid_val, bid_val)] = {
                "overlap_frames": shared_frames,
                "overlap_ratio": ov_ratio,
                "mean_iou": round(float(mean_iou), 4),
            }
            _log.info(
                "[Stage 5] Match accepted: fwd_id=%d  bwd_id=%d  mean_iou=%.3f",
                fid_val, bid_val, mean_iou,
            )
        else:
            rejected_merge_records.append(
                Stage5MergeRecord(
                    output_track_id=None,
                    sources=[
                        Stage5SourceTrack(stage="stage_3", track_id=fid_val, direction="forward"),
                        Stage5SourceTrack(stage="stage_4", track_id=bid_val, direction="backward"),
                    ],
                    method="hungarian_iou_rejected",
                    accepted=False,
                    overlap_frames=shared_frames,
                    overlap_ratio=ov_ratio,
                    mean_iou=round(float(mean_iou), 4),
                    rejection_reason=(
                        f"overlap_ratio={ov_ratio:.4f} < {_overlap_rat:.2f}"
                        if ov_ratio < _overlap_rat
                        else f"mean_iou={mean_iou:.4f} < {_iou_thresh:.2f}"
                    ),
                )
            )
            _log.info(
                "[Stage 5] Match REJECTED (iou=%.3f < %.2f): fwd_id=%d  bwd_id=%d",
                mean_iou, _iou_thresh, fid_val, bid_val,
            )

    n_matched = len(accepted_pairs)
    matched_fwd_ids = {p[0] for p in accepted_pairs}
    matched_bwd_ids = {p[1] for p in accepted_pairs}

    _log.info(
        "[Stage 5] Hungarian result: %d candidate pairs -> %d accepted (iou_thresh=%.2f)  app_vetoed=%d",
        len(row_ind), n_matched, _iou_thresh, n_app_vetoed,
    )

    # --- Build merged output rows ---
    all_output_rows: List[pd.DataFrame] = []

    # 1. Merged pairs (forward ID canonical, backward fills gaps)
    fwd_by_id = {
        tid: grp for tid, grp in fwd_df.groupby("track_id")
    }
    bwd_by_id = {
        tid: grp for tid, grp in bwd_df.groupby("track_id")
    }

    for fwd_id, bwd_id in accepted_pairs:
        merged = _merge_pair(
            fwd_rows=fwd_by_id[fwd_id],
            bwd_rows=bwd_by_id[bwd_id],
            canonical_id=fwd_id,
        )
        all_output_rows.append(merged)

    # 2. Unmatched forward tracks — keep as-is, just add box_source column
    n_unmatched_fwd = 0
    for fwd_id, grp in fwd_by_id.items():
        if fwd_id in matched_fwd_ids:
            continue  # already merged above
        n_unmatched_fwd += 1
        grp_copy = grp.copy()
        grp_copy["box_source"] = "original"
        all_output_rows.append(grp_copy)

    # 3. Unmatched backward tracks — assign new orphan IDs starting at ORPHAN_ID_START
    n_unmatched_bwd = 0
    next_orphan_id = ORPHAN_ID_START
    bwd_to_orphan: Dict[int, int] = {}
    for bwd_id, grp in bwd_by_id.items():
        if bwd_id in matched_bwd_ids:
            continue  # already merged above
        n_unmatched_bwd += 1
        grp_copy = grp.copy()
        grp_copy["track_id"] = next_orphan_id  # reassign to orphan namespace
        grp_copy["box_source"] = "original"
        all_output_rows.append(grp_copy)
        bwd_to_orphan[int(bwd_id)] = next_orphan_id
        next_orphan_id += 1

    _log.info(
        "[Stage 5] Summary: merged=%d pairs  unmatched_fwd=%d  unmatched_bwd=%d  orphan_ids_used=%d",
        n_matched, n_unmatched_fwd, n_unmatched_bwd, next_orphan_id - ORPHAN_ID_START,
    )

    elapsed_build = time.perf_counter() - t_start

    # --- Assemble final DataFrame ---
    if not all_output_rows:
        raise RuntimeError(
            "[Stage 5] Merge produced 0 output rows. Check stage 3/4 outputs."
        )

    out_df = pd.concat(all_output_rows, ignore_index=True)

    # --- Type casting and column order ---
    out_df = out_df.astype({
        "frame_id":   "int64",
        "track_id":   "int64",
        "x1":         "float32",
        "y1":         "float32",
        "x2":         "float32",
        "y2":         "float32",
        "conf":       "float32",
        "box_source": "str",
        "src_det_idx": "int64",
    })
    # Sort by track_id then frame_id for deterministic Parquet layout
    out_df = out_df.sort_values(["track_id", "frame_id"]).reset_index(drop=True)
    out_df = out_df[[
        "frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "box_source", "src_det_idx"
    ]]

    # --- S1-FIX: per-detection dedup pass (gated; default-OFF byte-identical) ---
    # A strictly-after pass — the merge/orphan/Hungarian assignment above is untouched. When OFF,
    # out_df is written exactly as the pre-fix code produced it. See _dedup_assignments / FINDINGS §30.1.
    dropped_tracks_set: Set[int] = set()
    if _dedup:
        n_before = len(out_df)
        out_df, dstats = _dedup_assignments(out_df, fwd_df)
        dropped_tracks_set = {int(t) for t in dstats.get("dropped_tracks", [])}
        _log.info(
            "[Stage 5][DEDUP] ENABLED — enforcing (frame_id,src_det_idx)->1 track. "
            "duplicate_keys=%d  rows_dropped=%d  (%d -> %d rows)",
            dstats["n_dup_keys"], dstats["n_dropped_rows"], n_before, len(out_df),
        )
        _log.info(
            "[Stage 5][DEDUP] tie-break: rule1(fwd-owner)=%d  rule2(higher-conf)=%d  rule3(smaller-id)=%d",
            dstats["n_rule1_fwd_owner"], dstats["n_rule2_higher_conf"], dstats["n_rule3_smaller_id"],
        )
        _log.info("[Stage 5][DEDUP] tracks that lost frame(s)=%d", dstats["n_tracks_lost_frames"])
        for (ta, tb), c in dstats["top_pairs"]:
            _log.info("[Stage 5][DEDUP]   top pair (%d, %d): %d dup keys", ta, tb, c)
        if dstats["dropped_tracks"]:
            _log.warning(
                "[Stage 5][DEDUP] %d track(s) reduced to ZERO frames by dedup and dropped: %s",
                len(dstats["dropped_tracks"]), dstats["dropped_tracks"],
            )

    elapsed_total = time.perf_counter() - t_start

    # --- Summary statistics ---
    n_merged_tracks = out_df["track_id"].nunique()
    fwd_range = (int(fwd_df["track_id"].min()), int(fwd_df["track_id"].max()))
    orphan_range = (ORPHAN_ID_START, next_orphan_id - 1) if n_unmatched_bwd else (0, 0)
    nan_count = out_df.isnull().sum().sum()
    neg_coord_count = int(((out_df[["x1", "y1", "x2", "y2"]] < 0).any(axis=1)).sum())

    _log.info(
        "[Stage 5] Merge complete: total_tracks=%d  rows=%d  avg_per_frame=%.1f  elapsed=%.2fs",
        n_merged_tracks, len(out_df),
        len(out_df) / max(out_df["frame_id"].nunique(), 1),
        elapsed_total,
    )
    _log.info(
        "[Stage 5] ID ranges: forward=%s  orphan_bwd=%s",
        fwd_range, orphan_range,
    )
    _log.info(
        "[Stage 5] Data quality: nan_count=%d  negative_coords=%d",
        nan_count, neg_coord_count,
    )

    # --- Verification gates ---
    # [CRITICAL] NaN values would corrupt downstream stages
    if nan_count > 0:
        raise RuntimeError(
            f"[Stage 5] CRITICAL: {nan_count} NaN values in output DataFrame. "
            "Check stage 3/4 inputs for corrupt rows."
        )

    # [WARNING] Negative coordinates can occur near frame edges due to Kalman
    # extrapolation in stages 3/4.  Clamp to 0 here so downstream stages never
    # see geometrically invalid boxes.  This is NOT a data corruption error.
    if neg_coord_count > 0:
        _log.warning(
            "[WARNING] %d rows have negative coordinates (Kalman edge artifact from stage 3/4). "
            "Clamping x1/y1 to 0 — coordinates will be valid in output.",
            neg_coord_count,
        )
        # Clamp: x1 and y1 must be >= 0; x2 and y2 should be > their min counterpart
        out_df["x1"] = out_df["x1"].clip(lower=0.0).astype("float32")
        out_df["y1"] = out_df["y1"].clip(lower=0.0).astype("float32")
        out_df["x2"] = out_df["x2"].clip(lower=0.0).astype("float32")
        out_df["y2"] = out_df["y2"].clip(lower=0.0).astype("float32")

    # [WARNING] Sanity check: merged count should not exceed input total
    if n_merged_tracks > n_fwd_tracks + n_bwd_tracks:
        _log.warning(
            "[WARNING] Merged track count %d exceeds input total %d. "
            "This should not happen — check merge logic.",
            n_merged_tracks, n_fwd_tracks + n_bwd_tracks,
        )
    elif n_merged_tracks > 40:
        _log.warning(
            "[WARNING] %d merged tracks (expected 15–30 for 300-frame football clip). "
            "Merge may not be consolidating enough. Check MERGE_IOU_THRESH (%.2f).",
            n_merged_tracks, _iou_thresh,
        )

    # --- Schema validation ---
    validate_schema(out_df, "stage_5")

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 5] Written: %s  (%d rows, %d tracks, %.1f MB)",
        out_path, len(out_df), n_merged_tracks, out_path.stat().st_size / 1e6,
    )

    # --- Write structured Stage 5 lineage sidecar (stage_5_lineage.json) ---
    lineage_records: List[Stage5MergeRecord] = []
    source_to_output_map: Dict[str, Optional[int]] = {}

    for fid_val, bid_val in accepted_pairs:
        out_tid = None if int(fid_val) in dropped_tracks_set else int(fid_val)
        ev = pair_evidence[(fid_val, bid_val)]
        lineage_records.append(
            Stage5MergeRecord(
                output_track_id=out_tid,
                sources=[
                    Stage5SourceTrack(stage="stage_3", track_id=int(fid_val), direction="forward"),
                    Stage5SourceTrack(stage="stage_4", track_id=int(bid_val), direction="backward"),
                ],
                method="hungarian_iou",
                accepted=True,
                overlap_frames=int(ev["overlap_frames"]),
                overlap_ratio=float(ev["overlap_ratio"]),
                mean_iou=float(ev["mean_iou"]),
                dedup_dropped_completely=(out_tid is None),
            )
        )
        source_to_output_map[f"stage_3:{int(fid_val)}"] = out_tid
        source_to_output_map[f"stage_4:{int(bid_val)}"] = out_tid

    for fid_val in fwd_ids:
        if fid_val in matched_fwd_ids:
            continue
        out_tid = None if int(fid_val) in dropped_tracks_set else int(fid_val)
        lineage_records.append(
            Stage5MergeRecord(
                output_track_id=out_tid,
                sources=[Stage5SourceTrack(stage="stage_3", track_id=int(fid_val), direction="forward")],
                method="unmatched_forward",
                accepted=False,
                overlap_frames=0,
                dedup_dropped_completely=(out_tid is None),
            )
        )
        source_to_output_map[f"stage_3:{int(fid_val)}"] = out_tid

    for bid_val in bwd_ids:
        if bid_val in matched_bwd_ids:
            continue
        orphan_tid = bwd_to_orphan[int(bid_val)]
        was_dropped = orphan_tid in dropped_tracks_set
        final_tid = None if was_dropped else orphan_tid
        lineage_records.append(
            Stage5MergeRecord(
                output_track_id=final_tid,
                sources=[Stage5SourceTrack(stage="stage_4", track_id=int(bid_val), direction="backward")],
                method="unmatched_backward_orphan",
                accepted=False,
                overlap_frames=0,
                dedup_dropped_completely=was_dropped,
                rejection_reason="dedup_reduced_to_zero_frames" if was_dropped else None,
            )
        )
        source_to_output_map[f"stage_4:{int(bid_val)}"] = final_tid

    lineage_records.extend(rejected_merge_records)

    lineage_manifest = Stage5LineageManifest(
        schema_version=LINEAGE_SCHEMA_VERSION,
        job_id=resolve_job_id_from_dir(ckpt_dir, fallback_exp_id=exp_id),
        inputs={
            "stage_3": LineageArtifactRef(
                relative_path=STAGE3_INPUT_FILENAME,
                sha256=compute_file_sha256(in3_path),
                row_count=int(len(fwd_df)),
                unique_track_count=int(n_fwd_tracks),
            ),
            "stage_4": LineageArtifactRef(
                relative_path=STAGE4_INPUT_FILENAME,
                sha256=compute_file_sha256(in4_path),
                row_count=int(len(bwd_df)),
                unique_track_count=int(n_bwd_tracks),
            ),
        },
        output=LineageArtifactRef(
            relative_path=STAGE_OUTPUT_FILENAME,
            sha256=compute_file_sha256(out_path),
            row_count=int(len(out_df)),
            unique_track_count=int(n_merged_tracks),
        ),
        merges=lineage_records,
        source_to_output_map=source_to_output_map,
        counts={
            "stage_3_tracks": int(n_fwd_tracks),
            "stage_4_tracks": int(n_bwd_tracks),
            "matched_pairs": int(n_matched),
            "unmatched_forward": int(n_unmatched_fwd),
            "unmatched_backward_orphans": int(n_unmatched_bwd),
            "hungarian_rejected_or_vetoed": int(len(rejected_merge_records)),
            "dedup_dropped_tracks": int(len(dropped_tracks_set)),
            "stage_5_output_tracks": int(n_merged_tracks),
        },
    )
    lineage_path = ckpt_dir / STAGE_5_LINEAGE_FILENAME
    atomic_write_json(lineage_path, lineage_manifest.model_dump(mode="json"))
    _log.info("[Stage 5] Lineage sidecar written -> %s (%d merges logged)", lineage_path, len(lineage_records))

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "Stage 5: Forward/backward track merge "
            "(IoU + Hungarian, forward ID canonical)"
        )
    )
    parser.add_argument(
        "--exp-id", default=None,
        help="Experiment ID (default: from config)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-run even if checkpoint exists",
    )
    parser.add_argument(
        "--iou-thresh", type=float, default=None,
        help=(
            f"Min mean IoU to accept a merge pair "
            f"(default: MERGE_IOU_THRESH from config = {MERGE_IOU_THRESH})"
        ),
    )
    parser.add_argument(
        "--min-overlap-ratio", type=float, default=None,
        help=(
            f"Min temporal overlap fraction for a candidate pair "
            f"(default: MERGE_MIN_OVERLAP_RATIO from config = {MERGE_MIN_OVERLAP_RATIO})"
        ),
    )
    parser.add_argument(
        "--dedup", dest="dedup", action="store_true", default=None,
        help=(
            f"S1-FIX: enable the per-detection dedup pass "
            f"(default: STAGE5_DEDUP_ENABLED from config = {STAGE5_DEDUP_ENABLED})"
        ),
    )
    args = parser.parse_args()

    out = run(
        exp_id=args.exp_id,
        force_rerun=args.force or None,
        merge_iou_thresh=args.iou_thresh,
        merge_min_overlap_ratio=args.min_overlap_ratio,
        dedup_enabled=args.dedup,
    )
    print(f"Stage 5 complete -> {out}")

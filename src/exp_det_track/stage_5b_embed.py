# src/exp_det_track/stage_5b_embed.py
# Stage 5b: tracklet-SAMPLED ReID embedding precompute (PRODUCER ONLY) — G2 / R4 (master-plan §3).
#
# Runs AFTER Stage 5 (needs track_id). For each MERGED tracklet it selects K quality-gated crops
# (both endpoints + evenly spaced), embeds ONLY those with the current REID_BACKEND (the swin6 arm when
# appearance runs — K/D read from the checkpoint), and writes:
#   stage_5b_embeddings.parquet      per selected crop, keyed (track_id, frame_id) [carries det_idx so the
#                                    Stage-6 consumer's (frame_id, det_idx) join is byte-identical to 2b]
#   stage_5b_track_aggregate.parquet the per-track aggregate (aggregate_track_parts mean-of-means; X3-settled)
#
# This is a SEPARATE producer from Stage 2b (which embeds every NMS-kept detection). It does NOT edit
# stage_2b_embed.py and does NOT touch the crop-gate C1a SHA baseline. `REID_EMBED_MODE` selects which
# producer feeds the consumer (all=2b default byte-identical / sampled=5b). Crop pixels are the RAW NMS
# boxes keyed (frame_id, det_idx) — identical to what Stage 2b crops — so a sampled crop's swin6 embedding
# equals the full-2b crop's embedding (the acceptance proxy exploits this: it selects K rows from the
# existing full-2b swin6 parquet, no re-embedding, and scores them via score_labels).
#
# Quality gates are ported (with provenance) in postprocess/crop_gate.crop_gate_measure — the SAME blur +
# truncation + multi-person geometry the G1 crop-gate flags (repo-B extract_crops -> A1). This is "the
# natural place to port the quality gates the producer currently lacks" (master-plan §3 INFO).

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Torch-free module top: only numpy + config so the CPU acceptance proxy can import the pure sampling
# helpers below without pulling torch/cv2. Heavy deps (torch, cv2, pandas, pyarrow, the Stage-2b model
# helpers) are imported LAZILY inside run().
from src.config import (
    PIPELINE_FORCE_RERUN,
    REID_EMBED_ENABLED,
    REID_BACKEND,
    REID_MIN_BBOX_H,
    REID_SAMPLE_K,
    REID_SAMPLE_OVERSAMPLE,
    REID_CROP_SELECT_WS,
    REID_CROP_SELECT_MIN_H,
    REID_CROP_GATE_ENABLED,
)

STAGE5_INPUT_FILENAME     = "stage_5_tracks_merged.parquet"
STAGE2_NMS_FILENAME       = "stage_2_nms_detections.parquet"
STAGE_OUTPUT_FILENAME     = "stage_5b_embeddings.parquet"
STAGE_AGG_FILENAME        = "stage_5b_track_aggregate.parquet"


# ---------------------------------------------------------------------------
# Pure sampling helpers (torch-free; SHARED with the acceptance proxy so producer + eval agree exactly)
# ---------------------------------------------------------------------------

def sample_positions(n: int, k: int) -> List[int]:
    """Indices into a track's frame-sorted detections: BOTH endpoints + evenly spaced, K total.

    n <= k -> every index (can't sample more than exist). Else linspace(0, n-1, k) rounded + deduped;
    linspace hits 0 and n-1 so the two endpoints are always included (master-plan §3 "both endpoints").
    """
    if n <= 0:
        return []
    if n <= k:
        return list(range(n))
    idx = np.linspace(0, n - 1, k).round().astype(int)
    return sorted({int(i) for i in idx})


def select_sampled(
    candidates: List[dict],
    gate_enabled: bool,
) -> List[dict]:
    """Apply the quality gate to a track's K sampled candidates.

    Each candidate is a dict carrying at least ``flagged`` (bool) and ``badness`` (float). With the gate
    OFF, keep every candidate. With it ON, DROP flagged crops (multi-person / blur / truncation / min-size
    ⇒ skip, master-plan §3); but if that would empty the track, keep the single LEAST-BAD crop back rather
    than starving it to zero (the X3 volume-floor principle applied at the endpoints/spaced granularity).
    """
    if not gate_enabled:
        return candidates
    unflagged = [c for c in candidates if not c["flagged"]]
    if unflagged:
        return unflagged
    if not candidates:
        return []
    return [min(candidates, key=lambda c: c["badness"])]


def _greedy_temporal_spread(candidates: List[dict], k: int) -> List[dict]:
    """Select K candidates maximizing spread over ``frame_id`` (greedy farthest-point sampling).

    Seeds with the earliest-frame candidate, then repeatedly adds the candidate whose nearest
    already-selected frame is farthest away — so both temporal endpoints fall out naturally for K>=2.
    Ties break toward the earlier frame (max() over a frame-sorted list is deterministic). Returns the
    selection frame-sorted. len(candidates) <= K -> return them all.
    """
    pts = sorted(candidates, key=lambda c: c["frame_id"])
    if k <= 0:
        return []
    if len(pts) <= k:
        return pts
    selected = [pts[0]]
    sel_frames = [pts[0]["frame_id"]]
    remaining = pts[1:]
    while len(selected) < k:
        best = max(remaining, key=lambda c: min(abs(c["frame_id"] - f) for f in sel_frames))
        selected.append(best)
        sel_frames.append(best["frame_id"])
        remaining.remove(best)
    return sorted(selected, key=lambda c: c["frame_id"])


def ws_crop_score(c: dict) -> float:
    """Higher = better. PORTED VERBATIM from scripts/probe_bpbreid/ws_crops.crop_score (1c).

    Provenance matters: ws_crops is the engine that cut the crops the OWNER judged identity from and
    accepted as judgeable (2026-07-12 feedback: single-frame raw-box crops are unjudgeable). Porting the
    same ranking means the production descriptor is built from the same crops the owner validated, rather
    than from a second, unvalidated notion of "good crop". invariant (a): logic ported with provenance,
    not cross-imported from the probe.

    Terms: blur sharpness (normalized, capped at 1.0) MINUS the gate badness, with hard penalties for the
    A1-confirmed killers — multi-person (3.0, the dominant real defect), sliver/min-size (2.0) and
    truncation (2.0 x fraction).
    """
    blur_norm = min(float(c["blur_var"]) / 8000.0, 1.0)
    return (blur_norm
            - float(c["badness"])
            - 3.0 * bool(c["multi_person"])
            - 2.0 * bool(c["min_size"])
            - 2.0 * float(c["trunc_frac"]))


def select_ws_buckets(candidates: List[dict], k: int, min_h: int) -> List[dict]:
    """ws_crops-style selection: best-``ws_crop_score`` crop within each of K temporal buckets (1c).

    Ported from ws_crops.select_track_crops. Two properties that matter here:
      * The MIN-HEIGHT gate drops arm/sliver boxes (the "slivers" 7.5% partial-body class) BEFORE ranking.
        If that empties the candidate set, the gate is RELAXED rather than returning nothing — starving a
        track of descriptors is worse than a short crop (the X3 volume floor, same instinct as ws_crops'
        "everything tiny -> relax rather than show nothing").
      * Ranking happens WITHIN a temporal bucket, never globally. This is what keeps it compatible with X3
        (FINDINGS §20.6: global best-K badness ranking COLLAPSES accuracy 92%->66% because volume/temporal
        spread is the signal in this low-SNR domain). One pick per bucket preserves spread by construction,
        so this filters within a spread instead of replacing it.
    """
    cand = [c for c in candidates if c.get("box_h", min_h) >= min_h]
    if not cand:
        cand = list(candidates)          # everything tiny — relax the gate rather than starve the track
    if not cand:
        return []
    cand.sort(key=lambda c: c["frame_id"])
    n = len(cand)
    if n <= k:
        return cand
    picks = []
    for i in range(k):
        lo, hi = (i * n) // k, ((i + 1) * n) // k
        bucket = cand[lo:hi] or cand[lo:lo + 1]
        picks.append(max(bucket, key=ws_crop_score))
    return sorted(picks, key=lambda c: c["frame_id"])


def select_right_moment(
    candidates: List[dict],
    k: int,
    gate_enabled: bool,
    oversample: float,
) -> List[dict]:
    """Right-moment selection over an OVER-sampled candidate set (session-30 Change 1).

    ``oversample`` <= 1.0 -> delegate to :func:`select_sampled` (BYTE-IDENTICAL to the pre-oversample path;
    the producer sampled exactly K positions, so there is nothing to reduce). ``oversample`` > 1.0 -> the
    producer already sampled M = round(oversample*K) candidate positions and gated them; reduce M -> K:
    keep the K UNFLAGGED crops with maximal temporal spread (greedy farthest-point over ``frame_id`` — keeps
    the X3 volume floor AND pose/temporal diversity), and if fewer than K are unflagged, top up with the
    least-``badness`` flagged ones to reach K. NO best-K badness ranking (X3 proved it kills accuracy — this
    FILTERS within a spread, it does not pick the sharpest few). With the gate OFF, spread-select K directly.

    1c: when ``REID_CROP_SELECT_WS`` is set, the ws_crops bucket selection replaces this entirely (see
    :func:`select_ws_buckets`). Default OFF => this docstring's behaviour is unchanged and byte-identical.
    """
    if REID_CROP_SELECT_WS:
        return select_ws_buckets(candidates, k, REID_CROP_SELECT_MIN_H)
    if oversample <= 1.0:
        return select_sampled(candidates, gate_enabled)
    if not gate_enabled:
        return _greedy_temporal_spread(candidates, k)
    unflagged = [c for c in candidates if not c["flagged"]]
    if len(unflagged) >= k:
        return _greedy_temporal_spread(unflagged, k)
    flagged = sorted((c for c in candidates if c["flagged"]), key=lambda c: c["badness"])
    return sorted(unflagged + flagged[: k - len(unflagged)], key=lambda c: c["frame_id"])


def build_track_candidate_positions(
    tracks_df,
    valid_keys: Optional[set],
    k: int,
) -> Dict[int, List[Tuple[int, int, int]]]:
    """Per track_id, the K sampled (pos, frame_id, det_idx) candidate detections.

    Groups ``box_source == "original"`` rows by track_id, sorts by (frame_id, src_det_idx), optionally
    restricts to ``valid_keys`` (the (frame_id, det_idx) that carry an embed-valid crop — mirrors the
    score harness, which aggregates only over embedded crops), then samples K positions. Shared by the
    producer and the acceptance proxy so both select the identical detections.
    """
    out: Dict[int, List[Tuple[int, int, int]]] = {}
    orig = tracks_df[tracks_df["box_source"] == "original"]
    for tid, grp in orig.groupby("track_id"):
        rows = sorted(
            (int(r.frame_id), int(r.src_det_idx)) for r in grp.itertuples(index=False)
        )
        if valid_keys is not None:
            rows = [fd for fd in rows if fd in valid_keys]
        if not rows:
            continue
        pos = sample_positions(len(rows), k)
        out[int(tid)] = [(p, rows[p][0], rows[p][1]) for p in pos]
    return out


# ---------------------------------------------------------------------------
# Weight resolution (mirrors stage_2b_embed.run; stage_2b is intentionally NOT edited — the C1a baseline)
# ---------------------------------------------------------------------------

def _resolve_and_verify_weights(backend: str):
    """Return (model_path, hrnet_path) after integrity-verifying them, per REID_BACKEND. Reuses the exact
    Stage-2b integrity helpers so the same checkpoints load the same way; no fabricated constants here."""
    from src.config import (
        REID_MODEL_PATH, REID_HRNET_PATH, REID_WEIGHT_REGISTRY, REID_BACKEND_WEIGHT, REID_SWIN_BACKENDS,
    )
    from src.exp_det_track.stage_2b_embed import (
        _verify_or_download, _verify_size_sha, _MD5_EXPECTED, _ZENODO_URLS,
    )
    hrnet_path = Path(REID_HRNET_PATH)
    if backend == "prtreid":
        model_path = Path(REID_MODEL_PATH)
        if model_path.name not in _MD5_EXPECTED:
            raise RuntimeError(f"[Stage 5b] LOUD-FAIL: unknown prtreid weight '{model_path.name}'.")
        _verify_or_download(model_path, _ZENODO_URLS[model_path.name], _MD5_EXPECTED[model_path.name])
        _verify_or_download(hrnet_path, _ZENODO_URLS.get(hrnet_path.name, ""), _MD5_EXPECTED.get(hrnet_path.name, ""))
    elif backend in REID_BACKEND_WEIGHT:
        reg = REID_WEIGHT_REGISTRY[REID_BACKEND_WEIGHT[backend]]
        model_path = Path(reg["path"])
        _verify_size_sha(model_path, reg["size"], reg["sha256_head"])
        if backend not in REID_SWIN_BACKENDS:
            hreg = REID_WEIGHT_REGISTRY["hrnet"]
            _verify_size_sha(hrnet_path, hreg["size"], hreg["sha256_head"])
    else:
        raise RuntimeError(
            f"[Stage 5b] LOUD-FAIL: unknown REID_BACKEND='{backend}'. Expected one of: "
            f"{list(REID_BACKEND_WEIGHT)}"
        )
    return model_path, hrnet_path


# ---------------------------------------------------------------------------
# Main stage run()
# ---------------------------------------------------------------------------

def run(
    video_path: str,
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    from_run: Optional[Path] = None,
    out_dir: Optional[Path] = None,
) -> Path:
    """Stage 5b: embed K sampled quality-gated crops per merged tracklet.

    REID_EMBED_ENABLED=False -> skip with INFO log (byte-identical). Enabled + weights missing -> LOUD FAIL.
    Model freed + VRAM cleared before return (same discipline as Stage 2b).

    Standalone path: pass from_run (dir with stage_5 + stage_2 NMS) and out_dir; both None -> pipeline dir.
    Embeds with REID_BACKEND (same as Stage 2b); K/D read from the checkpoint.
    """
    import time
    import gc

    import cv2
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from src.config import REID_INPUT_H, REID_INPUT_W, REID_BATCH_SIZE, REID_USE_FP16
    from src.exp_det_track.utils import pipeline_logger, get_checkpoint_dir, vram_report
    from src.exp_det_track.postprocess.crop_gate import crop_gate_measure
    from src.exp_det_track.postprocess.reid_appearance import aggregate_track_parts
    from src.exp_det_track.stage_2b_embed import (
        _load_prtreid_model, _preprocess_crop, _extract_parts_and_visibility, clamp_crop_box,
    )

    _log = pipeline_logger(__name__)

    in_dir  = Path(from_run) if from_run is not None else get_checkpoint_dir(exp_id)
    base_dir = Path(out_dir) if out_dir is not None else in_dir
    base_dir.mkdir(parents=True, exist_ok=True)
    out_path = base_dir / STAGE_OUTPUT_FILENAME
    agg_path = base_dir / STAGE_AGG_FILENAME

    if not REID_EMBED_ENABLED:
        _log.info("[Stage 5b] REID_EMBED_ENABLED=False — stage SKIPPED. Set REID_EMBED_ENABLED=1 to enable.")
        return out_path

    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 5b] Checkpoint found — skipping. Delete %s to re-run.", out_path)
        return out_path

    s5_path  = in_dir / STAGE5_INPUT_FILENAME
    nms_path = in_dir / STAGE2_NMS_FILENAME
    for p, what in [(s5_path, "Stage 5 merged tracks"), (nms_path, "Stage 2 NMS detections")]:
        if not p.exists():
            raise FileNotFoundError(f"[Stage 5b] LOUD-FAIL: {what} not found: {p}.")

    # --- Resolve + verify weights (before CUDA init) ---
    model_path, hrnet_path = _resolve_and_verify_weights(REID_BACKEND)
    # Over-sample M = round(OVERSAMPLE*K) candidate positions; select_right_moment reduces M -> K after the
    # gate. OVERSAMPLE=1.0 (default) => M == K => byte-identical to the pre-oversample sampled path.
    sample_m = int(round(REID_SAMPLE_OVERSAMPLE * REID_SAMPLE_K))
    _log.info("[Stage 5b] REID_BACKEND=%s  model=%s  K(sample)=%d  oversample=%.2f (M=%d)  crop_gate=%s",
              REID_BACKEND, model_path, REID_SAMPLE_K, REID_SAMPLE_OVERSAMPLE, sample_m,
              "ON" if REID_CROP_GATE_ENABLED else "OFF")

    # --- Load NMS (raw boxes keyed (frame,det) + per-frame box lists for the multi-person gate) ---
    nms_df = pd.read_parquet(nms_path)
    if "nms_kept" in nms_df.columns:
        nms_df = nms_df[nms_df["nms_kept"]]
    det_box: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
    frame_boxes: Dict[int, List[Tuple[int, Tuple[float, float, float, float]]]] = {}
    for r in nms_df.itertuples(index=False):
        fid, did = int(r.frame_id), int(r.det_idx)
        box = (float(r.x1), float(r.y1), float(r.x2), float(r.y2))
        det_box[(fid, did)] = box
        frame_boxes.setdefault(fid, []).append((did, box))

    # --- Load Stage 5 merged; sample K candidate (frame,det) per merged tracklet ---
    s5_df = pd.read_parquet(s5_path)
    n_tracks = int(s5_df[s5_df["box_source"] == "original"]["track_id"].nunique())
    cand_by_track = build_track_candidate_positions(s5_df, valid_keys=set(det_box.keys()), k=sample_m)
    _log.info("[Stage 5b] %d merged tracklets -> %d have sampleable dets; over-sampling <=%d, keeping <=%d each.",
              n_tracks, len(cand_by_track), sample_m, REID_SAMPLE_K)

    # Flatten candidates and group by frame for a single decode pass.
    frame_needs: Dict[int, List[Tuple[int, int, str]]] = {}   # frame -> [(track_id, det_idx, role)]
    n_candidates = 0
    for tid, cands in cand_by_track.items():
        n_last = len(cands) - 1
        for i, (_pos, fid, did) in enumerate(cands):
            role = "endpoint" if (i == 0 or i == n_last) else "spaced"
            frame_needs.setdefault(fid, []).append((tid, did, role))
            n_candidates += 1
    needed_frames = set(frame_needs.keys())
    _log.info("[Stage 5b] %d candidate crops across %d frames (full-2b would embed all NMS-kept dets).",
              n_candidates, len(needed_frames))

    # --- CUDA / device ---
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _log.info("[Stage 5b] Using device: %s", device)

    # --- Load model (eval, no grad); K/D read from checkpoint ---
    t_load = time.perf_counter()
    model, num_parts, embed_dim = _load_prtreid_model(model_path, hrnet_path, device)
    _log.info("[Stage 5b] Model loaded in %.2fs  num_parts=%d  embed_dim=%d",
              time.perf_counter() - t_load, num_parts, embed_dim)
    if device.type == "cuda":
        vram_report(batch_size=REID_BATCH_SIZE, img_size=REID_INPUT_H)

    # --- Decode + gate candidate crops, collect per-track gated candidates ---
    # gated[tid] = list of dicts {frame_id, det_idx, role, flagged, badness, chw}
    gated: Dict[int, List[dict]] = {tid: [] for tid in cand_by_track}
    n_below_h = n_oob = 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"[Stage 5b] Cannot open video: {video_path}")
    t_dec = time.perf_counter()
    frame_idx = -1
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_idx not in needed_frames:
            continue
        fh, fw = frame_bgr.shape[:2]
        fboxes = frame_boxes.get(frame_idx, [])
        for tid, did, role in frame_needs[frame_idx]:
            x1, y1, x2, y2 = det_box[(frame_idx, did)]
            if (y2 - y1) < REID_MIN_BBOX_H:
                n_below_h += 1
                continue
            # 1c: same shared cut as Stage-2b (context margin when enabled, else the tight box).
            cx1, cy1, cx2, cy2 = clamp_crop_box(x1, y1, x2, y2, fw, fh)
            if cx2 <= cx1 or cy2 <= cy1:
                n_oob += 1
                continue
            crop = frame_bgr[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                n_oob += 1
                continue
            g = crop_gate_measure(
                crop_bgr=crop,
                self_box=(float(cx1), float(cy1), float(cx2), float(cy2)),
                self_det_idx=did,
                frame_boxes=fboxes,
                frame_w=fw, frame_h=fh,
            )
            gated[tid].append({
                "frame_id": frame_idx, "det_idx": did, "role": role,
                "flagged": bool(g["flagged"]), "badness": float(g["badness"]),
                # 1c: keep the i03 sub-flags so ws_crop_score() can rank on the SAME inputs the owner-facing
                # ws_crops engine uses. Purely additive — the pre-1c selection only reads flagged/badness.
                "multi_person": bool(g["multi_person"]), "blur_var": float(g["blur_var"]),
                "trunc_frac": float(g["trunc_frac"]), "min_size": bool(g["min_size"]),
                "box_h": float(y2 - y1),
                "chw": _preprocess_crop(crop, REID_INPUT_H, REID_INPUT_W),
            })
    cap.release()
    _log.info("[Stage 5b] Decode+gate done in %.2fs (skipped below_height=%d oob=%d).",
              time.perf_counter() - t_dec, n_below_h, n_oob)

    # --- Per track: apply the gate selection, then embed the KEPT crops ---
    rows: List[dict] = []                 # per-crop output
    agg_rows: List[dict] = []             # per-track aggregate
    n_embedded = 0
    pending: List[Tuple[int, np.ndarray]] = []   # (row_index_into_rows, chw)

    def _flush():
        nonlocal n_embedded
        if not pending:
            return
        imgs = np.stack([chw for _, chw in pending], axis=0)
        t = torch.from_numpy(imgs).to(device, dtype=torch.float32)
        with torch.no_grad():
            emb_t, vis_t = _extract_parts_and_visibility(model(t), num_parts, embed_dim)
        nan_mask = torch.isnan(emb_t).any(dim=(1, 2))
        for li, (ri, _) in enumerate(pending):
            if nan_mask[li].item():
                rows[ri]["embed_valid"] = False
                rows[ri]["embed_skip_reason"] = "model_nan"
                continue
            rows[ri]["_emb"] = emb_t[li].cpu().float().numpy()          # (K, D)
            rows[ri]["_vis"] = vis_t[li].cpu().float().numpy()[:num_parts]
            rows[ri]["embed_valid"] = True
            rows[ri]["embed_skip_reason"] = ""
            n_embedded += 1
        pending.clear()

    t_emb = time.perf_counter()
    for tid in sorted(gated):
        kept = select_right_moment(gated[tid], REID_SAMPLE_K, REID_CROP_GATE_ENABLED, REID_SAMPLE_OVERSAMPLE)
        for c in kept:
            ri = len(rows)
            rows.append({
                "track_id": tid, "frame_id": c["frame_id"], "det_idx": c["det_idx"],
                "sample_role": c["role"], "sample_flagged": c["flagged"], "sample_badness": c["badness"],
                "embed_valid": False, "embed_skip_reason": "not_embedded", "_emb": None, "_vis": None,
            })
            pending.append((ri, c["chw"]))
            if len(pending) >= REID_BATCH_SIZE:
                _flush()
    _flush()
    _log.info("[Stage 5b] Embedded %d/%d selected crops in %.2fs.", n_embedded, len(rows), time.perf_counter() - t_emb)

    # --- Free model before building output ---
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if device.type == "cuda":
        vram_report(batch_size=0, img_size=REID_INPUT_H)

    # --- Per-track aggregate (existing aggregate_track_parts mean-of-means; X3-settled — no metric change) ---
    emb_len = num_parts * embed_dim
    zero_emb = np.zeros(emb_len, dtype=np.float32)
    zero_vis = np.zeros(num_parts, dtype=np.float32)
    by_track: Dict[int, List[int]] = {}
    for ri, r in enumerate(rows):
        if r["embed_valid"]:
            by_track.setdefault(r["track_id"], []).append(ri)
    for tid in sorted(by_track):
        idxs = by_track[tid]
        embs = np.stack([rows[i]["_emb"] for i in idxs], axis=0)   # (n, K, D)
        viss = np.stack([rows[i]["_vis"] for i in idxs], axis=0)   # (n, K)
        parts, mvis = aggregate_track_parts(embs, viss)           # ([K,D] L2-normed, [K])
        agg_rows.append({
            "track_id": tid, "n_crops": len(idxs),
            "embedding": parts.reshape(-1).astype(np.float16),
            "part_visibility": mvis.astype(np.float16),
        })

    # --- Write per-crop parquet (schema is a superset of stage_2b: consumer's load_embeddings reads
    #     embed_valid/part_visibility/embedding/frame_id/det_idx unchanged; sample_* cols are accounting
    #     only and use a non-'crop_' prefix so the Stage-6 load_crop_gate stays inert — 5b pre-filtered). ---
    dtype = np.float16 if REID_USE_FP16 else np.float32
    n = len(rows)
    fid_arr = np.array([r["frame_id"] for r in rows], dtype=np.int64)
    did_arr = np.array([r["det_idx"] for r in rows], dtype=np.int64)
    tid_arr = np.array([r["track_id"] for r in rows], dtype=np.int64)
    emb_list = [(r["_emb"].reshape(-1).astype(dtype) if r["embed_valid"] else zero_emb.astype(dtype)) for r in rows]
    vis_list = [(r["_vis"].astype(dtype) if r["embed_valid"] else zero_vis.astype(dtype)) for r in rows]

    pa_fields = [
        pa.field("track_id",         pa.int64()),
        pa.field("frame_id",         pa.int64()),
        pa.field("det_idx",          pa.int64()),
        pa.field("embedding",        pa.list_(pa.field("item", pa.float16())), metadata={"size": str(emb_len)}),
        pa.field("part_visibility",  pa.list_(pa.field("item", pa.float16())), metadata={"size": str(num_parts)}),
        pa.field("embed_valid",      pa.bool_()),
        pa.field("embed_skip_reason", pa.string()),
        pa.field("sample_role",      pa.string()),
        pa.field("sample_flagged",   pa.bool_()),
        pa.field("sample_badness",   pa.float32()),
    ]
    pa_columns = {
        "track_id":          pa.array(tid_arr, type=pa.int64()),
        "frame_id":          pa.array(fid_arr, type=pa.int64()),
        "det_idx":           pa.array(did_arr, type=pa.int64()),
        "embedding":         pa.array(emb_list, type=pa.list_(pa.field("item", pa.float16()))),
        "part_visibility":   pa.array(vis_list, type=pa.list_(pa.field("item", pa.float16()))),
        "embed_valid":       pa.array([bool(r["embed_valid"]) for r in rows], type=pa.bool_()),
        "embed_skip_reason": pa.array([str(r["embed_skip_reason"]) for r in rows], type=pa.string()),
        "sample_role":       pa.array([str(r["sample_role"]) for r in rows], type=pa.string()),
        "sample_flagged":    pa.array([bool(r["sample_flagged"]) for r in rows], type=pa.bool_()),
        "sample_badness":    pa.array([float(r["sample_badness"]) for r in rows], type=pa.float32()),
    }
    pa_table = pa.table(pa_columns, schema=pa.schema(pa_fields))

    # (track_id, frame_id) uniqueness — one box per track per frame.
    tf = pa_table.select(["track_id", "frame_id"]).to_pandas()
    if tf.duplicated().sum() > 0:
        raise RuntimeError("[Stage 5b] LOUD-FAIL: duplicate (track_id, frame_id) keys in output.")
    pq.write_table(pa_table, out_path)

    agg_fields = [
        pa.field("track_id",         pa.int64()),
        pa.field("n_crops",          pa.int32()),
        pa.field("embedding",        pa.list_(pa.field("item", pa.float16())), metadata={"size": str(emb_len)}),
        pa.field("part_visibility",  pa.list_(pa.field("item", pa.float16())), metadata={"size": str(num_parts)}),
    ]
    agg_columns = {
        "track_id":        pa.array([r["track_id"] for r in agg_rows], type=pa.int64()),
        "n_crops":         pa.array([r["n_crops"] for r in agg_rows], type=pa.int32()),
        "embedding":       pa.array([r["embedding"] for r in agg_rows], type=pa.list_(pa.field("item", pa.float16()))),
        "part_visibility": pa.array([r["part_visibility"] for r in agg_rows], type=pa.list_(pa.field("item", pa.float16()))),
    }
    pq.write_table(pa.table(agg_columns, schema=pa.schema(agg_fields)), agg_path)

    _log.info(
        "[Stage 5b] Written: %s  (crops=%d, valid=%d)  +  %s  (tracks=%d).  "
        "num_parts=%d  embed_dim=%d",
        out_path, n, n_embedded, agg_path.name, len(agg_rows), num_parts, embed_dim,
    )
    _log.info(
        "[Stage 5b] EMBED-COUNT: sampled=%d model forwards vs full-2b=(all NMS-kept dets). "
        "REID_EMBED_MODE=sampled to make the Stage-6 consumer read this file.", n_embedded,
    )
    return out_path


# ---------------------------------------------------------------------------
# CLI (standalone; mirrors run_stage2b_arm.py conventions)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import logging

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(levelname)s] %(message)s")

    parser = argparse.ArgumentParser(description="Stage 5b: tracklet-sampled ReID embedding precompute")
    parser.add_argument("--video", required=True, help="Source video (the one the run was built on)")
    parser.add_argument("--exp-id", default=None, help="Experiment ID (pipeline dir)")
    parser.add_argument("--from-run", default=None, help="Dir with stage_5 + stage_2 NMS (standalone)")
    parser.add_argument("--out-dir", default=None, help="Output dir (standalone; default = from-run/exp dir)")
    parser.add_argument("--force", action="store_true", help="Force re-run even if checkpoint exists")
    args = parser.parse_args()

    out = run(
        video_path=args.video,
        exp_id=args.exp_id,
        force_rerun=args.force or None,
        from_run=Path(args.from_run) if args.from_run else None,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print(f"Stage 5b complete -> {out}")

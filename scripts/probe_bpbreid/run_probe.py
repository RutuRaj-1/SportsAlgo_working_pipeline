#!/usr/bin/env python
"""
run_probe.py - BPBReID interim probe (FINDINGS section 13 / NEXT_STEPS #7). THROWAWAY.

Three arms, ONE harness, SAME post-section-8 B2 event set + key-join + metric:
  Arm A = shipped 1-part PRTreID sports baseline (reuse existing stage_2b parquet).
  Arm B = BPBReID 5-part DukeMTMC-reID   (holistic, pedestrian, out-of-domain).
  Arm C = BPBReID 8-part Occluded-Duke   (occlusion-trained, pedestrian, OOD).

Comparability: identical eligible detection set, identical (frame_id, src_det_idx)
key-join, identical true/random PAIR list (built once on arm-A coverage, seed 42 -
reproduces s8_verify_b2_baseline.phase3_job2). Only the model + per-pair similarity
metric differ. CPU-only venv -> aggregate every arm over the SAME per-track frame
subsample (<=12 frames/track); arm-A-full is also computed as a 0.6606 cross-check.

Run with the venv that has prtreid:
  .venv/Scripts/python.exe scripts/probe_bpbreid/run_probe.py
"""
from __future__ import annotations

import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch  # before pandas (Windows MKL DLL ordering)
import cv2
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.probe_bpbreid.probe_lib import (
    load_bpbreid_model,
    aggregate_single_vector,
    aggregate_parts,
    cosine_sim,
    part_visibility_sim,
)
from src.exp_det_track.stage_2b_embed import _preprocess_crop, _extract_parts_and_visibility

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
_RUN_DIR = _REPO_ROOT / "data" / "experiments" / "run 24-06-2026"
_S8_DIR  = _RUN_DIR / "pipeline_s8"
_OUT_DIR = _RUN_DIR / "probe_bpbreid"
_VIS_DIR = _OUT_DIR / "visual_proof"
_VIDEO   = _REPO_ROOT / "data" / "test" / "test_1.mp4"

_HRNET = _REPO_ROOT / "models" / "reid" / "hrnetv2_w32_imagenet_pretrained.pth"
_CKPT_B = _REPO_ROOT / "models" / "reid" / "bpbreid_dukemtmcreid_hrnet32_10669.pth"
_CKPT_C = _REPO_ROOT / "models" / "reid" / "bpbreid_occluded_duke_hrnet32.pth"

_INPUT_H, _INPUT_W = 384, 128     # shared test transform (stretch) for all arms
_N_PER_TRACK = 12                 # frames sampled per track for aggregation
_BATCH = 16
_VIS_THRESH = 0.5                 # mask_filtering_threshold (mirrors BPBReID test)
_CHUNK_ID_THRESH = 200000


def _log(msg: str) -> None:
    print(f"[probe] {msg}", flush=True)


# ===========================================================================
# Event construction - ported VERBATIM from s8_verify_b2_baseline.phase3_job2
# (model-independent; geometry only). Keeps the arm-A event list identical.
# ===========================================================================

def build_events(s9: pd.DataFrame):
    tg = s9.groupby("track_id")
    first_frame = tg["frame_id"].min().to_dict()
    last_frame = tg["frame_id"].max().to_dict()
    track_len = tg["frame_id"].count().to_dict()

    s9s = s9.sort_values("frame_id").copy()
    s9s["cx"] = (s9s["x1"] + s9s["x2"]) / 2.0
    s9s["cy"] = (s9s["y1"] + s9s["y2"]) / 2.0
    first_row = s9s.groupby("track_id")[["cx", "cy"]].first().to_dict("index")
    last_row = s9s.groupby("track_id")[["cx", "cy"]].last().to_dict("index")

    all_tids = sorted(first_frame.keys())
    MAX_GAP, MAX_DIST = 90, 280.0
    SPLIT_GAP, SPLIT_DIST = 8, 90.0
    MIN_TRACK_LEN, EDGE_MARGIN = 3, 120
    IMG_W, IMG_H = 1920, 1080

    dead_at: Dict[int, List] = defaultdict(list)
    for tid in all_tids:
        dead_at[last_frame[tid] + 1].append((int(tid), last_row[tid]["cx"], last_row[tid]["cy"]))

    events = []
    for tid in all_tids:
        ef = first_frame[tid]
        tlen = track_len[tid]
        if tlen <= MIN_TRACK_LEN or tid >= _CHUNK_ID_THRESH:
            continue
        ecx, ecy = first_row[tid]["cx"], first_row[tid]["cy"]
        near_edge = (ecx < EDGE_MARGIN or ecx > IMG_W - EDGE_MARGIN
                     or ecy < EDGE_MARGIN or ecy > IMG_H - EDGE_MARGIN)
        best_tid, best_dist, best_gap = None, float("inf"), 0
        for death_f in range(ef - MAX_GAP, ef + 4):
            for (dead_tid, dcx, dcy) in dead_at.get(death_f, []):
                if dead_tid == tid:
                    continue
                d = float(np.hypot(ecx - dcx, ecy - dcy))
                if d < best_dist and d <= MAX_DIST:
                    best_dist, best_tid, best_gap = d, dead_tid, ef - (death_f - 1)
        has_pred = best_tid is not None
        if has_pred and best_gap <= SPLIT_GAP and best_dist <= SPLIT_DIST:
            cause = "SPLIT"
        elif near_edge:
            cause = "REENTRY"
        elif has_pred:
            cause = "OCCLUSION"
        else:
            cause = "NEW_PLAYER"
        events.append({
            "track_id": int(tid), "emerge_frame": int(ef), "track_len": int(tlen),
            "cause": cause,
            "predecessor_id": int(best_tid) if best_tid else None,
            "gap_frames": int(best_gap) if best_tid else None,
        })

    occ_split = [e for e in events if e["cause"] in ("OCCLUSION", "SPLIT")]
    return events, occ_split, first_frame, last_frame


def build_pairs(occ_split, coverage_keys: set, first_frame, last_frame, seed=42):
    """
    Reproduce phase3_job2 random sampling order EXACTLY (seed 42) so arm A matches
    the canonical baseline. Records the chosen random track-ids so every arm reuses
    the identical pair list. coverage_keys = tracks with >=1 valid arm-A embedding.
    """
    rng = np.random.RandomState(seed)
    pairs = []
    for ev in occ_split:
        succ_id, pred_id = ev["track_id"], ev["predecessor_id"]
        if pred_id is None:
            continue
        if not (pred_id in coverage_keys and succ_id in coverage_keys):
            continue
        emerge = ev["emerge_frame"]
        candidates = [
            tid for tid in coverage_keys
            if tid != succ_id and tid != pred_id
            and first_frame.get(tid, 9999) <= emerge + 100
            and last_frame.get(tid, -1) >= emerge - 100
        ]
        random_tids = []
        if len(candidates) >= 1:
            n = min(10, len(candidates))
            random_tids = [int(t) for t in rng.choice(candidates, size=n, replace=False)]
        pairs.append({
            "successor_id": succ_id, "predecessor_id": pred_id,
            "cause": ev["cause"], "gap_frames": ev["gap_frames"],
            "emerge_frame": emerge, "random_tids": random_tids,
        })
    return pairs


# ===========================================================================
# Step 0/2: eligible set + per-track frame subsample + crop cache
# ===========================================================================

def build_frame_set(emb_a: pd.DataFrame, s9: pd.DataFrame, nms_kept: pd.DataFrame):
    """
    Eligible = stage_9 original rows that key-join to a VALID arm-A embedding.
    Subsample <=N_PER_TRACK rows/track (evenly), attach NMS box. Returns a frame_set
    DataFrame [track_id, frame_id, src_det_idx, x1,y1,x2,y2] shared by all arms.
    """
    orig = s9[s9["box_source"] == "original"][["frame_id", "track_id", "src_det_idx"]].copy()
    ev = emb_a[emb_a["embed_valid"] == True][["frame_id", "det_idx"]].copy()
    ev = ev.rename(columns={"det_idx": "src_det_idx"})
    joined = orig.merge(ev, on=["frame_id", "src_det_idx"], how="inner")
    # attach boxes
    box = nms_kept.rename(columns={"det_idx": "src_det_idx"})[
        ["frame_id", "src_det_idx", "x1", "y1", "x2", "y2"]]
    joined = joined.merge(box, on=["frame_id", "src_det_idx"], how="inner")

    rows = []
    for tid, grp in joined.sort_values("frame_id").groupby("track_id"):
        g = grp.reset_index(drop=True)
        n = len(g)
        if n <= _N_PER_TRACK:
            idx = list(range(n))
        else:
            idx = np.linspace(0, n - 1, _N_PER_TRACK).round().astype(int).tolist()
            idx = sorted(set(idx))
        rows.append(g.iloc[idx])
    frame_set = pd.concat(rows, ignore_index=True)
    return frame_set


def infer_arms_bc(frame_set: pd.DataFrame):
    """
    Decode video ONCE; crop+preprocess each sampled det (shared stretch transform);
    run models B and C on the same batch. Returns (rec_B, rec_C, rep_crops).
      rec_X: dict row_key -> (emb[K,D] float32, vis[K] float32)  row_key=(frame_id,src_det_idx)
      rep_crops: dict track_id -> one representative BGR crop (for visual proof)
    """
    dev = torch.device("cpu")
    _log("loading model B (Duke 5-part) ...")
    mB, KB, DB, _, _, _ = load_bpbreid_model(_CKPT_B, _HRNET, dev)
    _log(f"  B: K={KB} D={DB}")
    _log("loading model C (Occluded-Duke 8-part) ...")
    mC, KC, DC, _, _, _ = load_bpbreid_model(_CKPT_C, _HRNET, dev)
    _log(f"  C: K={KC} D={DC}")

    # frame -> list of (row_key, track_id, box)
    by_frame: Dict[int, List] = defaultdict(list)
    for r in frame_set.itertuples(index=False):
        by_frame[int(r.frame_id)].append(
            ((int(r.frame_id), int(r.src_det_idx)), int(r.track_id),
             (float(r.x1), float(r.y1), float(r.x2), float(r.y2)))
        )
    needed = set(by_frame.keys())
    total = len(frame_set)
    _log(f"crops to infer: {total} over {len(needed)} frames (x2 models)")

    rec_B: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    rec_C: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}
    rep_crops: Dict[int, np.ndarray] = {}

    pending: List = []  # (row_key, chw)

    def flush():
        if not pending:
            return
        keys = [k for k, _ in pending]
        x = torch.from_numpy(np.stack([c for _, c in pending], 0)).to(dev, dtype=torch.float32)
        with torch.no_grad():
            oB = mB(x); oC = mC(x)
        eB, vB = _extract_parts_and_visibility(oB, KB, DB)
        eC, vC = _extract_parts_and_visibility(oC, KC, DC)
        eB, vB = eB.cpu().numpy(), vB.cpu().numpy()
        eC, vC = eC.cpu().numpy(), vC.cpu().numpy()
        for i, k in enumerate(keys):
            if not np.isnan(eB[i]).any():
                rec_B[k] = (eB[i].astype(np.float32), vB[i].astype(np.float32))
            if not np.isnan(eC[i]).any():
                rec_C[k] = (eC[i].astype(np.float32), vC[i].astype(np.float32))
        pending.clear()

    cap = cv2.VideoCapture(str(_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {_VIDEO}")
    fidx = -1
    done = 0
    t0 = time.perf_counter()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fidx += 1
        if fidx not in needed:
            continue
        fh, fw = frame.shape[:2]
        for row_key, tid, (x1, y1, x2, y2) in by_frame[fidx]:
            cx1, cy1 = max(0, int(x1)), max(0, int(y1))
            cx2, cy2 = min(fw, int(x2)), min(fh, int(y2))
            if cx2 <= cx1 or cy2 <= cy1:
                continue
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue
            if tid not in rep_crops:
                rep_crops[tid] = crop.copy()
            chw = _preprocess_crop(crop, _INPUT_H, _INPUT_W)
            pending.append((row_key, chw))
            if len(pending) >= _BATCH:
                flush()
                done += _BATCH
                if done % (_BATCH * 8) == 0:
                    el = time.perf_counter() - t0
                    _log(f"  inferred ~{done}/{total}  {done/max(el,1e-9):.2f} img/s")
    flush()
    cap.release()
    del mB, mC
    _log(f"inference done: B valid={len(rec_B)}  C valid={len(rec_C)}  ({time.perf_counter()-t0:.0f}s)")
    return rec_B, rec_C, rep_crops


# ===========================================================================
# Aggregation per arm (over the shared sampled frame_set)
# ===========================================================================

def aggregate_arm_a(frame_set, emb_a, full=False, s9=None, nms_kept=None):
    """
    Arm A track aggregates (1-part). full=False -> over the sampled frame_set rows;
    full=True -> over ALL valid embeddings of each track (0.6606 cross-check).
    Returns dict track_id -> (D,) normalized vector.
    """
    emb_lookup = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.embedding, np.float32)
                  for r in emb_a[emb_a["embed_valid"] == True].itertuples(index=False)}
    vis_lookup = {(int(r.frame_id), int(r.det_idx)): np.asarray(r.part_visibility, np.float32)
                  for r in emb_a[emb_a["embed_valid"] == True].itertuples(index=False)}

    if full:
        orig = s9[s9["box_source"] == "original"][["frame_id", "track_id", "src_det_idx"]]
        rows = orig.rename(columns={"src_det_idx": "det_idx"})
        rows = rows[rows.apply(lambda r: (int(r.frame_id), int(r.det_idx)) in emb_lookup, axis=1)]
        src = rows
        key = lambda r: (int(r.frame_id), int(r.det_idx))
    else:
        src = frame_set.rename(columns={"src_det_idx": "det_idx"})
        key = lambda r: (int(r.frame_id), int(r.det_idx))

    aggs = {}
    for tid, grp in src.groupby("track_id"):
        E, V = [], []
        for r in grp.itertuples(index=False):
            k = key(r)
            if k in emb_lookup:
                E.append(emb_lookup[k]); V.append(vis_lookup[k])
        if not E:
            continue
        aggs[int(tid)] = aggregate_single_vector(np.array(E), np.array(V))
    return aggs


def aggregate_arm_parts(frame_set, rec):
    """Arm B/C per-part aggregates over the shared frame_set. rec keyed (frame_id,src_det_idx)."""
    aggs = {}
    for tid, grp in frame_set.groupby("track_id"):
        E, V = [], []
        for r in grp.itertuples(index=False):
            k = (int(r.frame_id), int(r.src_det_idx))
            if k in rec:
                e, v = rec[k]
                E.append(e); V.append(v)
        if not E:
            continue
        pa, pv = aggregate_parts(np.array(E), np.array(V))
        aggs[int(tid)] = (pa, pv)
    return aggs


# ===========================================================================
# B2 metric per arm
# ===========================================================================

def _auc(true_arr, rand_arr):
    if len(true_arr) == 0 or len(rand_arr) == 0:
        return None
    nc = sum(int((t > rand_arr).sum()) for t in true_arr)
    nt = sum(int((t == rand_arr).sum()) for t in true_arr)
    return (nc + 0.5 * nt) / (len(true_arr) * len(rand_arr))


def _best_f1_threshold(true_arr, rand_arr):
    best_f1, best_t = 0.0, None
    for t in np.arange(-1.0, 1.001, 0.01):
        tp = int((true_arr >= t).sum()); fp = int((rand_arr >= t).sum())
        fn = int((true_arr < t).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t, best_f1


def score_arm(pairs, aggs, sim_fn):
    """
    sim_fn(aggs, a, b) -> Optional[float]. Returns per-event records + flat arrays.
    Pairs/randoms with a missing aggregate for this arm are skipped (counted).
    """
    true_sims, rand_sims, recs = [], [], []
    n_skip_true = 0
    for p in pairs:
        pid, sid = p["predecessor_id"], p["successor_id"]
        ts = sim_fn(aggs, pid, sid)
        rs = []
        for rt in p["random_tids"]:
            v = sim_fn(aggs, pid, rt)
            if v is not None:
                rs.append(v); rand_sims.append(v)
        if ts is None:
            n_skip_true += 1
            recs.append({**_pair_meta(p), "true_sim": None, "rand_mean": None})
            continue
        true_sims.append(ts)
        recs.append({**_pair_meta(p), "true_sim": round(ts, 4),
                     "rand_mean": round(float(np.mean(rs)), 4) if rs else None})
    return np.array(true_sims), np.array(rand_sims), recs, n_skip_true


def _pair_meta(p):
    return {"successor_id": p["successor_id"], "predecessor_id": p["predecessor_id"],
            "cause": p["cause"], "gap_frames": p["gap_frames"]}


def simA(aggs, a, b):
    if a not in aggs or b not in aggs:
        return None
    return cosine_sim(aggs[a], aggs[b])


def simParts(aggs, a, b):
    if a not in aggs or b not in aggs:
        return None
    pa, pv = aggs[a]; ga, gv = aggs[b]
    return part_visibility_sim(pa, pv, ga, gv, _VIS_THRESH)


def summarize(name, true_arr, rand_arr):
    auc = _auc(true_arr, rand_arr)
    bt, bf1 = _best_f1_threshold(true_arr, rand_arr) if (len(true_arr) and len(rand_arr)) else (None, None)
    return {
        "arm": name,
        "n_true": int(len(true_arr)),
        "n_rand": int(len(rand_arr)),
        "true_mean": round(float(true_arr.mean()), 4) if len(true_arr) else None,
        "rand_mean": round(float(rand_arr.mean()), 4) if len(rand_arr) else None,
        "separation": round(float(true_arr.mean() - rand_arr.mean()), 4) if (len(true_arr) and len(rand_arr)) else None,
        "auc": round(auc, 4) if auc is not None else None,
        "best_f1_thr": round(bt, 3) if bt is not None else None,
        "best_f1": round(bf1, 4) if bf1 is not None else None,
    }


# ===========================================================================
# Visual proof
# ===========================================================================

def _panel(crop_a, crop_b, header_lines, footer_lines):
    H = 320
    def fit(c):
        h, w = c.shape[:2]
        s = H / h
        return cv2.resize(c, (max(1, int(w * s)), H), interpolation=cv2.INTER_LINEAR)
    a, b = fit(crop_a), fit(crop_b)
    gap = np.full((H, 20, 3), 40, np.uint8)
    body = np.hstack([a, gap, b])
    W = body.shape[1]
    top = np.full((26 * len(header_lines) + 8, W, 3), 20, np.uint8)
    bot = np.full((24 * len(footer_lines) + 8, W, 3), 20, np.uint8)
    for i, t in enumerate(header_lines):
        cv2.putText(top, t, (8, 20 + i * 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1, cv2.LINE_AA)
    for i, t in enumerate(footer_lines):
        cv2.putText(bot, t, (8, 18 + i * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 230, 180), 1, cv2.LINE_AA)
    return np.vstack([top, body, bot])


def make_visual_proof(rep_crops, aggsA, aggsB, aggsC, pairs, first_frame, last_frame,
                      thrA, thrB, thrC):
    _VIS_DIR.mkdir(parents=True, exist_ok=True)
    index = []

    def verdict(sim, thr):
        if sim is None:
            return "n/a"
        return "DISTINGUISH" if sim < thr else "CONFUSE"

    # --- hard NEGATIVES: co-present different-id tracks, highest arm-A cosine ---
    tids = [t for t in aggsA if t < _CHUNK_ID_THRESH and t in rep_crops]
    negs = []
    for i in range(len(tids)):
        for j in range(i + 1, len(tids)):
            ta, tb = tids[i], tids[j]
            # co-present: frame ranges overlap
            if not (first_frame[ta] <= last_frame[tb] and first_frame[tb] <= last_frame[ta]):
                continue
            negs.append((cosine_sim(aggsA[ta], aggsA[tb]), ta, tb))
    negs.sort(reverse=True)
    for rank, (ca, ta, tb) in enumerate(negs[:4]):
        sB = simParts({k: aggsB[k] for k in aggsB}, ta, tb)
        sC = simParts({k: aggsC[k] for k in aggsC}, ta, tb)
        fn = _VIS_DIR / f"neg_{rank+1}_t{ta}_t{tb}.png"
        img = _panel(
            rep_crops[ta], rep_crops[tb],
            [f"HARD NEGATIVE (co-present, look-alike): track {ta}  vs  track {tb}"],
            [f"A 1part cos = {ca:.3f}  [{verdict(ca, thrA)}]",
             f"B 5part vis-sim = {sB:.3f}  [{verdict(sB, thrB)}]" if sB is not None else "B: no mutual part",
             f"C 8part vis-sim = {sC:.3f}  [{verdict(sC, thrC)}]" if sC is not None else "C: no mutual part"],
        )
        cv2.imwrite(str(fn), img)
        index.append({"type": "negative", "track_a": ta, "track_b": tb, "same_id": False,
                      "armA_cos": round(ca, 4), "armB_sim": round(sB, 4) if sB is not None else None,
                      "armC_sim": round(sC, 4) if sC is not None else None, "png": fn.name})

    # --- hard POSITIVES: true pairs (same id) with LOWEST arm-A cosine ---
    pos = []
    for p in pairs:
        pid, sid = p["predecessor_id"], p["successor_id"]
        if pid in aggsA and sid in aggsA and pid in rep_crops and sid in rep_crops:
            pos.append((cosine_sim(aggsA[pid], aggsA[sid]), pid, sid, p["cause"]))
    pos.sort()
    for rank, (ca, pid, sid, cause) in enumerate(pos[:3]):
        sB = simParts({k: aggsB[k] for k in aggsB}, pid, sid)
        sC = simParts({k: aggsC[k] for k in aggsC}, pid, sid)
        fn = _VIS_DIR / f"pos_{rank+1}_pred{pid}_succ{sid}.png"
        # for a TRUE pair, LINK if sim >= thr (would be re-associated)
        def vlink(sim, thr):
            if sim is None:
                return "n/a"
            return "LINK" if sim >= thr else "MISS"
        img = _panel(
            rep_crops[pid], rep_crops[sid],
            [f"HARD POSITIVE (same player, {cause}): pred {pid} -> succ {sid}"],
            [f"A 1part cos = {ca:.3f}  [{vlink(ca, thrA)}]",
             f"B 5part vis-sim = {sB:.3f}  [{vlink(sB, thrB)}]" if sB is not None else "B: no mutual part",
             f"C 8part vis-sim = {sC:.3f}  [{vlink(sC, thrC)}]" if sC is not None else "C: no mutual part"],
        )
        cv2.imwrite(str(fn), img)
        index.append({"type": "positive", "track_a": pid, "track_b": sid, "same_id": True,
                      "cause": cause, "armA_cos": round(ca, 4),
                      "armB_sim": round(sB, 4) if sB is not None else None,
                      "armC_sim": round(sC, 4) if sC is not None else None, "png": fn.name})

    pd.DataFrame(index).to_csv(_VIS_DIR / "index.csv", index=False)
    _log(f"visual proof: {len(index)} panels -> {_VIS_DIR}")
    return index


# ===========================================================================
# MAIN
# ===========================================================================

def main():
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    _log("loading data ...")
    emb_a = pd.read_parquet(_RUN_DIR / "stage_2b_embeddings.parquet")
    s9 = pd.read_parquet(_S8_DIR / "stage_9_final.parquet")
    nms = pd.read_parquet(_RUN_DIR / "stage_2_nms_detections.parquet")
    nms_kept = nms[nms["nms_kept"] == True].copy()

    events, occ_split, first_frame, last_frame = build_events(s9)
    cause_counts = Counter(e["cause"] for e in events)
    _log(f"events: {dict(cause_counts)} | OCCLUSION+SPLIT = {len(occ_split)}")

    # ---- frame subsample (shared by all arms) ----
    frame_set = build_frame_set(emb_a, s9, nms_kept)
    frame_set.to_csv(_OUT_DIR / "probe_frame_set.csv", index=False)
    _log(f"frame_set: {len(frame_set)} crops over {frame_set['track_id'].nunique()} tracks")

    # ---- arm A aggregates (full = canonical 0.6606 check; sampled = fair control) ----
    aggsA_full = aggregate_arm_a(frame_set, emb_a, full=True, s9=s9, nms_kept=nms_kept)
    aggsA_samp = aggregate_arm_a(frame_set, emb_a, full=False)
    _log(f"arm A aggregates: full={len(aggsA_full)} sampled={len(aggsA_samp)}")

    coverage_keys = set(aggsA_full.keys())
    pairs = build_pairs(occ_split, coverage_keys, first_frame, last_frame, seed=42)
    _log(f"B2 pair coverage: {len(pairs)}/{len(occ_split)} occ/split events have both pred+succ embeddings")

    # ---- arms B & C inference (shared crops) ----
    rec_B, rec_C, rep_crops = infer_arms_bc(frame_set)
    _write_arm_parquet(_OUT_DIR / "embeddings_armB.parquet", frame_set, rec_B)
    _write_arm_parquet(_OUT_DIR / "embeddings_armC.parquet", frame_set, rec_C)
    aggsB = aggregate_arm_parts(frame_set, rec_B)
    aggsC = aggregate_arm_parts(frame_set, rec_C)
    _log(f"arm B aggregates={len(aggsB)}  arm C aggregates={len(aggsC)}")

    # ---- score every arm on the SAME pairs ----
    tA, rA, recA, skA = score_arm(pairs, aggsA_full, simA)
    tAs, rAs, _, _ = score_arm(pairs, aggsA_samp, simA)
    tB, rB, recB, skB = score_arm(pairs, aggsB, simParts)
    tC, rC, recC, skC = score_arm(pairs, aggsC, simParts)

    sumA = summarize("A_1part_full", tA, rA)
    sumAs = summarize("A_1part_sampled", tAs, rAs)
    sumB = summarize("B_5part_duke", tB, rB)
    sumC = summarize("C_8part_occduke", tC, rC)

    table = pd.DataFrame([sumA, sumAs, sumB, sumC])
    table.to_csv(_OUT_DIR / "abc_comparison.csv", index=False)
    _log("==== A/B/C COMPARISON ====")
    print(table.to_string(index=False), flush=True)

    # ---- per-event B-vs-C delta, split by cause ----
    by_pair = {}
    for rec, arm in [(recA, "A"), (recB, "B"), (recC, "C")]:
        for r in rec:
            k = (r["predecessor_id"], r["successor_id"])
            by_pair.setdefault(k, {"cause": r["cause"], "gap_frames": r["gap_frames"]})
            by_pair[k][f"true_{arm}"] = r["true_sim"]
    delta_rows = []
    for (pid, sid), d in by_pair.items():
        row = {"predecessor_id": pid, "successor_id": sid, "cause": d["cause"],
               "gap_frames": d["gap_frames"],
               "true_A": d.get("true_A"), "true_B": d.get("true_B"), "true_C": d.get("true_C")}
        if row["true_B"] is not None and row["true_C"] is not None:
            row["BC_delta"] = round(row["true_C"] - row["true_B"], 4)
        delta_rows.append(row)
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(_OUT_DIR / "bc_delta_per_event.csv", index=False)
    if "BC_delta" in delta_df and delta_df["BC_delta"].notna().any():
        for cause in ["OCCLUSION", "SPLIT"]:
            sub = delta_df[(delta_df["cause"] == cause) & delta_df["BC_delta"].notna()]
            if len(sub):
                _log(f"B->C delta [{cause}] n={len(sub)} mean={sub['BC_delta'].mean():.4f}")

    # ---- verdict vs the 0.6606 / 0.8618 bar ----
    BAR_AUC, BAR_TRUE = 0.6606, 0.8618
    def verdict(s):
        if s["auc"] is None:
            return "N/A"
        beats = (s["auc"] > BAR_AUC) and (s["true_mean"] > BAR_TRUE)
        return "PASS" if beats else "FAIL"
    verdicts = {s["arm"]: verdict(s) for s in [sumB, sumC]}
    _log(f"VERDICT vs bar (AUC>{BAR_AUC} AND true_mean>{BAR_TRUE}): {verdicts}")

    # ---- visual proof ----
    thrA = sumAs["best_f1_thr"] if sumAs["best_f1_thr"] is not None else 0.85
    thrB = sumB["best_f1_thr"] if sumB["best_f1_thr"] is not None else 0.5
    thrC = sumC["best_f1_thr"] if sumC["best_f1_thr"] is not None else 0.5
    make_visual_proof(rep_crops, aggsA_full, aggsB, aggsC, pairs, first_frame, last_frame,
                      thrA, thrB, thrC)

    # ---- persist a machine-readable summary for the report ----
    import json
    out = {
        "frame_set_crops": int(len(frame_set)),
        "tracks": int(frame_set["track_id"].nunique()),
        "occ_split_events": len(occ_split),
        "pair_coverage": len(pairs),
        "bar": {"auc": BAR_AUC, "true_mean": BAR_TRUE},
        "arms": {s["arm"]: s for s in [sumA, sumAs, sumB, sumC]},
        "verdicts": verdicts,
        "skipped_true_pairs": {"B": skB, "C": skC},
        "arm_aggregate_counts": {"A_full": len(aggsA_full), "A_samp": len(aggsA_samp),
                                  "B": len(aggsB), "C": len(aggsC)},
    }
    with open(_OUT_DIR / "probe_summary.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    _log(f"summary -> {_OUT_DIR/'probe_summary.json'}")
    _log(f"TOTAL elapsed {time.perf_counter()-t_all:.0f}s")


def _write_arm_parquet(path: Path, frame_set: pd.DataFrame, rec: dict):
    rows = []
    for r in frame_set.itertuples(index=False):
        k = (int(r.frame_id), int(r.src_det_idx))
        valid = k in rec
        if valid:
            e, v = rec[k]
            emb = e.reshape(-1).astype(np.float16)
            vis = v.astype(np.float16)
        else:
            emb, vis = np.zeros(0, np.float16), np.zeros(0, np.float16)
        rows.append({"frame_id": int(r.frame_id), "det_idx": int(r.src_det_idx),
                     "track_id": int(r.track_id),
                     "embedding": emb.tolist(), "part_visibility": vis.tolist(),
                     "embed_valid": valid})
    pd.DataFrame(rows).to_parquet(path, index=False)


if __name__ == "__main__":
    main()

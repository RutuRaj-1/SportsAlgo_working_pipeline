# src/extract_track_face_embeddings_fast.py
from __future__ import annotations

import warnings
import os
import logging
import time

warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger("insightface").setLevel(logging.ERROR)
logging.getLogger("onnxruntime").setLevel(logging.ERROR)

from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import skimage.transform as _skimage_trans

from src.config import (
    VIDEO_PATH,
    MATCH_ID,
    EXP_ID,
    PLAYERS_PARQUET_PATH as PLAYERS_PARQUET,
    TRACK_FACE_EMBEDDINGS_PATH as OUT_PARQUET,
    PLAYER_KEYPOINTS_PATH,
    TOP_K_FRAMES_PER_TRACK,
    MAX_EMB_PER_TRACK,
    MIN_BBOX_H,
    FACE_CANDIDATE_TEMPORAL_BINS,
    STITCHING_PATH,
    FACE_FRAME_QUALITY_PATH,
    FACE_TOP_N_BY_QUALITY,
    FACE_CTX_ID as CTX_ID,
    FACE_MODEL,
    FACE_DET_SIZE,
    FACE_MIN_DET_SCORE,
    FACE_MIN_FACE_SIZE,
    FACE_MIN_BLUR_SCORE,
    FACE_MAX_YAW,
    FACE_MAX_PITCH,
    FACE_CROP_AREA_RATIO_MAX,
    FACE_MIN_FACE_SIZE_LOOSE,
    FACE_BLUR_LOOSE,
    FACE_DET_SCORE_LOOSE,
    FACE_YAW_LOOSE,
    FACE_PITCH_LOOSE,
    MAX_LOOSE_PER_TRACK,
    FACE_PREFETCH,
    FACE_PREFETCH_QSIZE,
    FACE_SEEK_READ,
    FACE_SEEK_DENSITY,
    FACE_UNIFIED_SESSION,
    FACE_EMBED_BATCH,
    FACE_BENCHMARK,
    FACE_BENCHMARK_FRAMES,
    ADAFACE_CKPT_PATH,
    ADAFACE_ARCH,
    ADAFACE_DIR
)
from src.core.frame_reader import FrameReader, make_frame_reader
from src.core.timing import StageTimer

if FACE_MODEL == "adaface":
    from src.core.face_embedder import AdaFaceEmbedder
    embedder = AdaFaceEmbedder(
        ctx_id=CTX_ID,
        det_size=(FACE_DET_SIZE, FACE_DET_SIZE),
        min_det_score=FACE_MIN_DET_SCORE,
        min_face_size=FACE_MIN_FACE_SIZE,
        min_blur_score=FACE_MIN_BLUR_SCORE,
        ckpt_path=os.getenv("ADAFACE_CKPT_PATH", ""),
        arch=os.getenv("ADAFACE_ARCH", "ir_50"),
        adaface_dir=os.getenv("ADAFACE_DIR", "/workspace/adaface"),
    )
else:
    from src.core.face_embedder import InsightFaceEmbedder
    _modules = ["detection", "recognition"] if FACE_UNIFIED_SESSION else None
    embedder = InsightFaceEmbedder(
        ctx_id=CTX_ID,
        det_size=(FACE_DET_SIZE, FACE_DET_SIZE),
        min_det_score=FACE_MIN_DET_SCORE,
        min_face_size=FACE_MIN_FACE_SIZE,
        min_blur_score=FACE_MIN_BLUR_SCORE,
        allowed_modules=_modules,
    )

print(
    f"[INFO] Face extract: match={MATCH_ID} exp={EXP_ID} model={FACE_MODEL}",
    flush=True,
)
print(
    f"[INFO] prefetch={FACE_PREFETCH} unified={FACE_UNIFIED_SESSION} "
    f"seek={FACE_SEEK_READ} embed_batch={FACE_EMBED_BATCH} benchmark={FACE_BENCHMARK}",
    flush=True,
)

_det_app = None
_det_min_det_score = None
_det_min_face_size = None
_det_min_blur_score = None


def _bind_detector(app, min_det_score: float, min_face_size: int, min_blur_score: float) -> None:
    global _det_app, _det_min_det_score, _det_min_face_size, _det_min_blur_score
    _det_app = app
    _det_min_det_score = min_det_score
    _det_min_face_size = min_face_size
    _det_min_blur_score = min_blur_score
    print(f"[INFO] Detector bound to shared session (det_size={FACE_DET_SIZE})", flush=True)


def _init_detector_legacy(det_size: int, min_det_score: float,
                          min_face_size: int, min_blur_score: float) -> None:
    global _det_app, _det_min_det_score, _det_min_face_size, _det_min_blur_score
    import insightface
    import onnxruntime as ort
    sess_options = ort.SessionOptions()
    app = insightface.app.FaceAnalysis(
        allowed_modules=["detection"],
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        sess_options=sess_options,
    )
    app.prepare(ctx_id=CTX_ID, det_size=(det_size, det_size))
    _det_app = app
    _det_min_det_score = min_det_score
    _det_min_face_size = min_face_size
    _det_min_blur_score = min_blur_score
    print(f"[INFO] Legacy detector initialised (det_size={det_size}) — second ONNX session", flush=True)


def _detector_app():
    if FACE_MODEL == "adaface":
        return embedder.det_app
    return embedder.app


def norm_crop_lanczos(img: np.ndarray, landmark: np.ndarray, image_size: int = 112) -> Optional[np.ndarray]:
    arcface_dst = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)
    if image_size != 112:
        arcface_dst = arcface_dst * (image_size / 112.0)
    tform = _skimage_trans.SimilarityTransform()
    lmk = np.array(landmark, dtype=np.float32)
    if lmk.shape[0] == 68:
        lmk = lmk[[36, 45, 30, 48, 54]]
    elif lmk.shape[0] != 5:
        return None
    tform.estimate(lmk, arcface_dst)
    M = tform.params[0:2, :]
    return cv2.warpAffine(img, M, (image_size, image_size), flags=cv2.INTER_LANCZOS4, borderValue=0.0)


def center_crop_fallback(frame: np.ndarray, cx: float, cy: float,
                         half_box: float, target_size: int = 112) -> Optional[np.ndarray]:
    H, W = frame.shape[:2]
    hb = int(half_box)
    y1, y2 = max(0, int(cy - hb)), min(H, int(cy + hb))
    x1, x2 = max(0, int(cx - hb)), min(W, int(cx + hb))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0 or crop.shape[0] < 5 or crop.shape[1] < 5:
        return None
    return cv2.resize(crop, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)


def compute_quality_weight(det_score: float, blur_score: float, yaw: float) -> float:
    blur_factor = min(blur_score, 200.0) / 200.0
    yaw_factor = max(0.0, 1.0 - abs(yaw) / 35.0)
    return float(det_score * blur_factor * yaw_factor)


def _blur_score_cpu(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _detect_one_crop(crop: np.ndarray, track_id: int, frame_idx: int, frac: float) -> Optional[dict]:
    try:
        faces = _det_app.get(crop)
    except Exception:
        return None
    if not faces:
        return None
    faces = sorted(faces, key=lambda f: float(getattr(f, "det_score", 0.0)), reverse=True)
    f = faces[0]
    det_score = float(getattr(f, "det_score", 0.0))
    fx1, fy1, fx2, fy2 = f.bbox.astype(int).tolist()
    fw, fh = max(0, fx2 - fx1), max(0, fy2 - fy1)
    if det_score < _det_min_det_score or min(fw, fh) < _det_min_face_size:
        return None
    cH, cW = crop.shape[:2]
    face_region = crop[max(0, fy1):min(cH, fy2), max(0, fx1):min(cW, fx2)]
    if face_region.size == 0:
        return None
    if (max(0, fx2 - fx1) * max(0, fy2 - fy1)) / (cH * cW + 1e-8) > FACE_CROP_AREA_RATIO_MAX:
        return None
    blur = _blur_score_cpu(face_region)
    if blur < _det_min_blur_score:
        return None
    if hasattr(f, "pose") and f.pose is not None:
        yaw, pitch = float(f.pose[1]), float(f.pose[0])
        if abs(yaw) > FACE_MAX_YAW or abs(pitch) > FACE_MAX_PITCH:
            return None
    else:
        yaw, pitch = 0.0, 0.0
    aligned_112, quality_tier = None, "strict"
    try:
        aligned_112 = norm_crop_lanczos(crop, landmark=f.kps)
    except Exception:
        pass
    if aligned_112 is None and min(fw, fh) >= FACE_MIN_FACE_SIZE_LOOSE:
        aligned_112 = center_crop_fallback(crop, (fx1 + fx2) / 2.0, (fy1 + fy2) / 2.0, max(fw, fh) / 2.0)
        quality_tier = "loose"
    if aligned_112 is None:
        return None
    return {
        "aligned": aligned_112, "track_id": int(track_id), "frame_id": int(frame_idx),
        "det_score": float(det_score), "blur_score": float(blur),
        "yaw": float(yaw), "pitch": float(pitch), "head_frac": float(frac),
        "quality_tier": quality_tier,
        "quality_weight": compute_quality_weight(det_score, blur, yaw),
    }


def clip_box(x1, y1, x2, y2, W, H):
    x1, x2 = int(max(0, min(W - 1, x1))), int(max(0, min(W - 1, x2)))
    y1, y2 = int(max(0, min(H - 1, y1))), int(max(0, min(H - 1, y2)))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def build_candidates(df: pd.DataFrame, kp_df: Optional[pd.DataFrame] = None):
    df = df.copy()
    df["bbox_h"] = (df["y2"] - df["y1"]).clip(lower=0)
    if FACE_FRAME_QUALITY_PATH and os.path.exists(FACE_FRAME_QUALITY_PATH) and FACE_TOP_N_BY_QUALITY > 0:
        ffq = pd.read_parquet(FACE_FRAME_QUALITY_PATH, columns=["track_id", "frame_id", "quality_rank"])
        ffq = ffq[ffq["quality_rank"] <= FACE_TOP_N_BY_QUALITY][["track_id", "frame_id"]]
        df = df.merge(ffq, on=["track_id", "frame_id"], how="inner")
    if "cx" not in df.columns:
        df["cx"] = (df["x1"] + df["x2"]) / 2.0
    if "cy" not in df.columns:
        df["cy"] = (df["y1"] + df["y2"]) / 2.0
    frame_to_rows = defaultdict(list)
    for track_id, g in df.groupby("track_id"):
        g = g.drop_duplicates("frame_id").sort_values("frame_id").copy()
        g["velocity"] = np.sqrt(g["cx"].diff().fillna(0) ** 2 + g["cy"].diff().fillna(0) ** 2)
        g["velocity_smooth"] = g["velocity"].rolling(3, center=True, min_periods=1).mean()
        g["frame_score"] = g["bbox_h"] * (1.0 / (1.0 + g["velocity_smooth"]))
        if FACE_CANDIDATE_TEMPORAL_BINS > 1 and len(g) > TOP_K_FRAMES_PER_TRACK:
            per_bin = max(1, int(np.ceil(TOP_K_FRAMES_PER_TRACK / FACE_CANDIDATE_TEMPORAL_BINS)))
            chunks = np.array_split(g, FACE_CANDIDATE_TEMPORAL_BINS)
            g = pd.concat([c.sort_values("frame_score", ascending=False).head(per_bin) for c in chunks if not c.empty])
            g = g.sort_values("frame_score", ascending=False).head(TOP_K_FRAMES_PER_TRACK)
        else:
            g = g.sort_values("frame_score", ascending=False).head(TOP_K_FRAMES_PER_TRACK)
        for r in g.itertuples(index=False):
            frame_to_rows[int(r.frame_id)].append({
                "track_id": int(r.track_id), "frame_id": int(r.frame_id),
                "x1": float(r.x1), "y1": float(r.y1), "x2": float(r.x2), "y2": float(r.y2),
            })
    return frame_to_rows


def _load_track_keypoints(kp_path: str) -> dict:
    if not kp_path or not os.path.exists(kp_path):
        print(f"[WARN] PLAYER_KEYPOINTS_PATH not found: {kp_path!r} — full-bbox fallback only", flush=True)
        return {}
    kp_df = pd.read_parquet(kp_path, columns=["frame_id", "track_id", "keypoints"])
    track_keypoints = {(int(r.frame_id), int(r.track_id)): r.keypoints for r in kp_df.itertuples(index=False)}
    print(f"[INFO] Loaded {len(track_keypoints):,} keypoint entries from {kp_path}", flush=True)
    return track_keypoints


def _build_loose_candidates(df: pd.DataFrame) -> dict:
    df = df.copy()
    df["bbox_h"] = (df["y2"] - df["y1"]).clip(lower=0)
    frame_to_rows: dict = defaultdict(list)
    for track_id, g in df.groupby("track_id"):
        g = g.drop_duplicates("frame_id").sort_values("bbox_h", ascending=False).head(3)
        for r in g.itertuples(index=False):
            frame_to_rows[int(r.frame_id)].append({
                "track_id": int(r.track_id), "frame_id": int(r.frame_id),
                "x1": float(r.x1), "y1": float(r.y1), "x2": float(r.x2), "y2": float(r.y2),
            })
    return dict(frame_to_rows)


def _extract_crops_for_candidate(frame, frame_idx, c, track_keypoints, parse_keypoints,
                                 is_facing_camera, estimate_head_center, estimate_head_radius):
    H, W = frame.shape[:2]
    box = clip_box(c["x1"], c["y1"], c["x2"], c["y2"], W, H)
    if box is None:
        return []
    x1, y1, x2, y2 = box
    if y2 - y1 < MIN_BBOX_H:
        return []
    track_id = c["track_id"]
    kp_data = track_keypoints.get((frame_idx, track_id))
    if kp_data is not None:
        kps = parse_keypoints(kp_data)
        if not is_facing_camera(kps, min_conf=0.4):
            return []
        head_center = estimate_head_center(kps, min_conf=0.4)
        if head_center is not None:
            cx, cy = head_center
            half_box = estimate_head_radius(kps, y2 - y1)
            hx1 = max(0, int(cx - half_box * 1.5))
            hy1 = max(0, int(cy - half_box * 1.5))
            hx2 = min(W, int(cx + half_box * 1.5))
            hy2 = min(H, int(cy + half_box * 1.5))
            head_crop = frame[hy1:hy2, hx1:hx2].copy()
            if head_crop.size > 0:
                return [(head_crop, 0.0)]
    full_crop = frame[y1:y2, x1:x2].copy()
    return [(full_crop, 1.0)] if full_crop.size > 0 else []


def _make_row(track_id, frame_idx, result, emb, *, loose_half_weight=False):
    qw = result.get("quality_weight", 1.0)
    tier = "loose" if loose_half_weight else result.get("quality_tier", "strict")
    if loose_half_weight:
        qw *= 0.5
    return {
        "match_id": MATCH_ID, "track_id": track_id, "frame_id": frame_idx,
        "embedding": [float(v) for v in emb.astype(float).tolist()],
        "det_score": result["det_score"], "blur_score": result["blur_score"],
        "yaw": result.get("yaw", 0.0), "pitch": result.get("pitch", 0.0),
        "head_frac": result["head_frac"], "quality_tier": tier, "quality_weight": qw,
    }


def _embed_results(pending, got_per_track, rows, timer):
    if not pending:
        return
    timer.start("embed")
    embs = (embedder.embed_aligned_batch([p[1]["aligned"] for p in pending])
            if FACE_EMBED_BATCH and len(pending) > 1
            else [embedder.embed_aligned(p[1]["aligned"]) for p in pending])
    timer.stop()
    for (track_id, result), emb in zip(pending, embs):
        if emb is None or got_per_track[track_id] >= MAX_EMB_PER_TRACK:
            continue
        rows.append(_make_row(track_id, result["frame_id"], result, emb))
        got_per_track[track_id] += 1


def _process_wanted_frame(frame_idx, frame, *, frame_to_rows, loose_frame_to_rows, track_keypoints,
                          got_per_track, rows, loose_raw, parse_keypoints, is_facing_camera,
                          estimate_head_center, estimate_head_radius, timer):
    strict_pending = []
    for c in frame_to_rows.get(frame_idx, []):
        track_id = c["track_id"]
        if got_per_track[track_id] >= MAX_EMB_PER_TRACK:
            continue
        timer.start("crop")
        crop_list = _extract_crops_for_candidate(
            frame, frame_idx, c, track_keypoints,
            parse_keypoints, is_facing_camera, estimate_head_center, estimate_head_radius,
        )
        timer.stop()
        for crop, frac in crop_list:
            if got_per_track[track_id] >= MAX_EMB_PER_TRACK:
                break
            timer.start("detect")
            result = _detect_one_crop(crop, track_id, frame_idx, frac)
            timer.stop()
            if result is not None:
                if FACE_EMBED_BATCH:
                    strict_pending.append((track_id, result))
                else:
                    _embed_results([(track_id, result)], got_per_track, rows, timer)
            break
    if FACE_EMBED_BATCH and strict_pending:
        _embed_results(strict_pending, got_per_track, rows, timer)
    for c in loose_frame_to_rows.get(frame_idx, []):
        timer.start("crop")
        crop_list = _extract_crops_for_candidate(
            frame, frame_idx, c, track_keypoints,
            parse_keypoints, is_facing_camera, estimate_head_center, estimate_head_radius,
        )
        timer.stop()
        for crop, frac in crop_list:
            timer.start("detect")
            result = _detect_one_crop(crop, c["track_id"], frame_idx, frac)
            timer.stop()
            if result is not None:
                loose_raw[c["track_id"]].append(result)
            break


def _resolve_seek_mode(wanted_set, max_wanted):
    if FACE_SEEK_READ == "1":
        return True
    if FACE_SEEK_READ == "0":
        return False
    if max_wanted <= 0 or not wanted_set:
        return False
    density = len(wanted_set) / float(max_wanted + 1)
    use_seek = density < FACE_SEEK_DENSITY
    print(f"[INFO] Wanted-frame density {density:.1%} → seek={'ON' if use_seek else 'OFF'}", flush=True)
    return use_seek


def _run_video_pass(reader, *, wanted_set, use_seek, frame_to_rows, loose_frame_to_rows,
                    track_keypoints, got_per_track, rows, loose_raw, parse_keypoints,
                    is_facing_camera, estimate_head_center, estimate_head_radius,
                    timer, max_wanted):
    reader.start()
    try:
        while True:
            timer.start("decode_wait")
            ok, frame_idx, frame = reader.read()
            timer.stop()
            if not ok or frame is None:
                break
            if FACE_BENCHMARK_FRAMES > 0 and frame_idx >= FACE_BENCHMARK_FRAMES:
                break
            if not use_seek and frame_idx > max_wanted:
                break
            if frame_idx > 0 and frame_idx % 1000 == 0:
                print(f"[INFO] Face Extract: {frame_idx:,}/{max_wanted:,} — {len(rows):,} embeddings", flush=True)
            if frame_idx not in wanted_set:
                continue
            _process_wanted_frame(
                frame_idx, frame, frame_to_rows=frame_to_rows, loose_frame_to_rows=loose_frame_to_rows,
                track_keypoints=track_keypoints, got_per_track=got_per_track, rows=rows, loose_raw=loose_raw,
                parse_keypoints=parse_keypoints, is_facing_camera=is_facing_camera,
                estimate_head_center=estimate_head_center, estimate_head_radius=estimate_head_radius, timer=timer,
            )
    finally:
        reader.close()


def main():
    if not os.path.exists(PLAYERS_PARQUET):
        raise FileNotFoundError(f"PLAYERS_PARQUET not found: {PLAYERS_PARQUET}")
    if not os.path.exists(VIDEO_PATH):
        raise FileNotFoundError(f"VIDEO_PATH not found: {VIDEO_PATH}")

    print(f"[INFO] VIDEO_PATH={VIDEO_PATH}", flush=True)
    print(f"[INFO] PLAYERS_PARQUET={PLAYERS_PARQUET}", flush=True)
    print(f"[INFO] OUT_PARQUET={OUT_PARQUET}", flush=True)

    t_wall0 = time.perf_counter()
    timer = StageTimer(enabled=FACE_BENCHMARK)
    df = pd.read_parquet(PLAYERS_PARQUET).copy()
    missing = {"frame_id", "track_id", "x1", "y1", "x2", "y2"} - set(df.columns)
    if missing:
        raise ValueError(f"players parquet missing columns: {missing}")

    from src.utils.keypoint_utils import (
        parse_keypoints, is_facing_camera, estimate_head_center, estimate_head_radius,
    )
    track_keypoints = _load_track_keypoints(PLAYER_KEYPOINTS_PATH)
    frame_to_rows = build_candidates(df)
    loose_frame_to_rows = _build_loose_candidates(df)
    wanted_set = set(frame_to_rows.keys()) | set(loose_frame_to_rows.keys())
    wanted_frames = sorted(wanted_set)
    max_wanted = max(wanted_frames) if wanted_frames else -1

    if FACE_UNIFIED_SESSION or FACE_MODEL == "adaface":
        _bind_detector(_detector_app(), FACE_MIN_DET_SCORE, FACE_MIN_FACE_SIZE, FACE_MIN_BLUR_SCORE)
    else:
        _init_detector_legacy(FACE_DET_SIZE, FACE_MIN_DET_SCORE, FACE_MIN_FACE_SIZE, FACE_MIN_BLUR_SCORE)

    use_seek = _resolve_seek_mode(wanted_set, max_wanted)
    reader = make_frame_reader(
        VIDEO_PATH, max_wanted, wanted_frames,
        prefetch=FACE_PREFETCH, prefetch_qsize=FACE_PREFETCH_QSIZE, seek=use_seek,
    )
    got_per_track, rows, loose_raw = defaultdict(int), [], defaultdict(list)
    _run_video_pass(
        reader, wanted_set=wanted_set, use_seek=use_seek,
        frame_to_rows=frame_to_rows, loose_frame_to_rows=loose_frame_to_rows,
        track_keypoints=track_keypoints, got_per_track=got_per_track, rows=rows, loose_raw=loose_raw,
        parse_keypoints=parse_keypoints, is_facing_camera=is_facing_camera,
        estimate_head_center=estimate_head_center, estimate_head_radius=estimate_head_radius,
        timer=timer, max_wanted=max_wanted,
    )

    strict_track_ids = {r["track_id"] for r in rows}
    zero_strict_tids = set(df["track_id"].unique()) - strict_track_ids
    if zero_strict_tids:
        for tid in zero_strict_tids:
            candidates = loose_raw.get(tid, [])[:MAX_LOOSE_PER_TRACK]
            if not candidates:
                continue
            timer.start("embed")
            embs = (embedder.embed_aligned_batch([r["aligned"] for r in candidates])
                    if FACE_EMBED_BATCH and len(candidates) > 1
                    else [embedder.embed_aligned(r["aligned"]) for r in candidates])
            timer.stop()
            for result, emb in zip(candidates, embs):
                if emb is not None:
                    rows.append(_make_row(tid, result["frame_id"], result, emb, loose_half_weight=True))

    out = pd.DataFrame(rows)
    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET, index=False)
    wall = time.perf_counter() - t_wall0
    print(f"[OK] Wrote {len(out):,} rows -> {OUT_PARQUET}", flush=True)
    if FACE_BENCHMARK:
        timer.report(wall)


if __name__ == "__main__":
    main()

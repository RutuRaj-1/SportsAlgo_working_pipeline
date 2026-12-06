# src/exp_det_track/stage_3_track_forward.py

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Path resolution: add repo root to sys.path if running as __main__
# ---------------------------------------------------------------------------
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (
    TRACKER_BACKEND,
    TRACKER_MAX_AGE,
    TRACKER_MIN_HITS,
    TRACKER_IOU_THRESH,
    DEEP_EIOU_TRACK_THRESH,
    DEEP_EIOU_LOW_THRESH,
    DEEP_EIOU_SCALES,
    DEEP_EIOU_TENTATIVE_MAX_MISSES,
    ORB_GMC_ENABLED,
    ORB_GMC_DOWNSCALE,
    PIPELINE_FORCE_RERUN,
    REID_INTRACK_VETO_ENABLED,
    REID_INTRACK_VETO_FLOOR,
    REID_APP_MIN_TRACK_AGE,
    REID_EMBED_MODE,
    TRACKER_ORU_ENABLED,
    TRACKER_ORU_MIN_GAP,
    BIRTH_GATE_ENABLED,
    BIRTH_MIN_CONF,
    BIRTH_MIN_H,
    BIRTH_EDGE_MARGIN,
    STAGE3_APP_MATCH_ENABLED,
    STAGE3_APP_MATCH_LAMBDA,
    STAGE3_APP_MATCH_MIN_AGE,
    OCSORT_ENABLED,
    OCSORT_MAX_AGE,
    OCSORT_MIN_HITS,
    OCSORT_IOU_THRESH,
    OCSORT_DELTA_T,
    OCSORT_INERTIA,
    OCSORT_USE_OCR,
    OCSORT_OCR_IOU_THRESH,
    OCSORT_ORU_MIN_GAP,
)
from src.exp_det_track.stage_2_nms import load_nms_detections
from src.exp_det_track.utils import (
    pipeline_logger,
    get_checkpoint_dir,
    validate_schema,
)
from src.exp_det_track.tracker.boosttrack import BoostTracker, Detection
from src.exp_det_track.tracker.deep_eiou import DeepEIoUTracker
from src.exp_det_track.contracts.schemas import DetectionRecord
from src.exp_det_track.contracts.config_schema import DeepEIoUTrackerConfig
from src.exp_det_track.tracker.gmc import ORB_GMC
from src.exp_det_track.postprocess.reid_appearance import load_embeddings

_log = pipeline_logger(__name__)

STAGE_OUTPUT_FILENAME = "stage_3_tracks_forward.parquet"

# §3 in-tracker veto: Stage-2b per-detection embedding file (same as stage_6_aflink.py).
STAGE_2B_FILENAME = "stage_2b_embeddings.parquet"
STAGE_5B_FILENAME = "stage_5b_embeddings.parquet"




class _VideoFrameReader:

    def __init__(self, video_path: str) -> None:
        import cv2
        self._cap = cv2.VideoCapture(video_path)
        if not self._cap.isOpened():
            raise IOError(f"[Stage 3] Cannot open video: {video_path}")
        self._last_pos: int = -1   # track current position to skip seeks when sequential

    def read(self, frame_id: int) -> Optional[np.ndarray]:
        import cv2
        # Seek only if not already at the next sequential frame
        if frame_id != self._last_pos + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_id))
        ret, frame = self._cap.read()
        if ret:
            self._last_pos = frame_id
            return frame
        return None

    def release(self) -> None:
        if self._cap.isOpened():
            self._cap.release()

    def __enter__(self) -> "_VideoFrameReader":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()




def run(
    video_path: str,
    exp_id: Optional[str] = None,
    force_rerun: Optional[bool] = None,
    max_age: Optional[int] = None,
    min_hits: Optional[int] = None,
    iou_thresh: Optional[float] = None,
    gmc_enabled: Optional[bool] = None,
    gmc_downscale: Optional[float] = None,
    ocsort_enabled: Optional[bool] = None,
    ocsort_delta_t: Optional[int] = None,
    ocsort_inertia: Optional[float] = None,
    ocsort_use_ocr: Optional[bool] = None,
    ocsort_ocr_iou_thresh: Optional[float] = None,
) -> Path:

    # --- Resolve parameters from config defaults ---
    _ocsort_enabled = ocsort_enabled if ocsort_enabled is not None else OCSORT_ENABLED
    _ocsort_delta_t = ocsort_delta_t if ocsort_delta_t is not None else OCSORT_DELTA_T
    _ocsort_inertia = ocsort_inertia if ocsort_inertia is not None else OCSORT_INERTIA
    _ocsort_use_ocr = ocsort_use_ocr if ocsort_use_ocr is not None else OCSORT_USE_OCR
    _ocsort_ocr_iou = ocsort_ocr_iou_thresh if ocsort_ocr_iou_thresh is not None else OCSORT_OCR_IOU_THRESH

    if _ocsort_enabled:
        _max_age     = max_age     if max_age is not None     else OCSORT_MAX_AGE
        _min_hits    = min_hits    if min_hits is not None    else OCSORT_MIN_HITS
        _iou_thresh  = iou_thresh  if iou_thresh is not None  else OCSORT_IOU_THRESH
    else:
        _max_age     = max_age     if max_age is not None     else TRACKER_MAX_AGE
        _min_hits    = min_hits    if min_hits is not None    else TRACKER_MIN_HITS
        _iou_thresh  = iou_thresh  if iou_thresh is not None  else TRACKER_IOU_THRESH
    _gmc_enabled = gmc_enabled if gmc_enabled is not None else ORB_GMC_ENABLED
    _gmc_ds      = gmc_downscale if gmc_downscale is not None else ORB_GMC_DOWNSCALE

    video_path_obj = Path(video_path)
    if not video_path_obj.exists():
        raise FileNotFoundError(f"[Stage 3] Video not found: {video_path}")

    ckpt_dir = get_checkpoint_dir(exp_id)
    out_path = ckpt_dir / STAGE_OUTPUT_FILENAME

    # --- Checkpoint skip logic ---
    should_force = force_rerun if force_rerun is not None else PIPELINE_FORCE_RERUN
    if out_path.exists() and not should_force:
        _log.info("[Stage 3] Checkpoint found — skipping forward tracker. Delete %s to re-run.", out_path)
        return out_path

    _log.info("[Stage 3] Starting FORWARD tracker pass. video=%s", video_path)
    _log.info(
        "[Stage 3] max_age=%d  min_hits=%d  iou_thresh=%.2f  gmc=%s  gmc_ds=%.1f",
        _max_age, _min_hits, _iou_thresh, _gmc_enabled, _gmc_ds,
    )
    _log.info(
        "[Stage 3] §3 veto: REID_INTRACK_VETO_ENABLED=%s  floor=%.4f  min_age=%d",
        REID_INTRACK_VETO_ENABLED, REID_INTRACK_VETO_FLOOR, REID_APP_MIN_TRACK_AGE,
    )
    _log.info(
        "[Stage 3] H4 ORU: TRACKER_ORU_ENABLED=%s  min_gap=%d",
        TRACKER_ORU_ENABLED, TRACKER_ORU_MIN_GAP,
    )
    t_start = time.perf_counter()

    # --- Load stage_2 NMS-kept detections ---
    dets_df = load_nms_detections(exp_id)  # returns only nms_kept=True rows
    frame_ids = sorted(dets_df["frame_id"].unique())
    _log.info("[Stage 3] Loaded %d NMS detections across %d frames", len(dets_df), len(frame_ids))

    # --- Per-detection embeddings: needed by the §3 veto AND the §9.3 appearance-match term ---
    emb_by_key = None
    _need_emb = REID_INTRACK_VETO_ENABLED or STAGE3_APP_MATCH_ENABLED
    if _need_emb:
        _why = "§3 veto" if REID_INTRACK_VETO_ENABLED else "§9.3 app-match"
        if REID_EMBED_MODE == "sampled":
            emb_path = ckpt_dir / STAGE_5B_FILENAME
            _log.info("[Stage 3] %s: REID_EMBED_MODE=sampled -> reading Stage-5b embeddings", _why)
        else:
            emb_path = ckpt_dir / STAGE_2B_FILENAME
        if not emb_path.exists():
            raise FileNotFoundError(
                f"[Stage 3] {_why} enabled but embeddings not found: {emb_path}. "
                f"Run Stage 2b with REID_EMBED_ENABLED=1 first, or disable "
                f"REID_INTRACK_VETO_ENABLED / STAGE3_APP_MATCH_ENABLED."
            )
        emb_df = pd.read_parquet(emb_path)
        emb_by_key = load_embeddings(emb_df)
        del emb_df  # free the DataFrame; only the dict is needed
        _log.info("[Stage 3] %s: loaded %d embed-valid descriptors", _why, len(emb_by_key))
    else:
        _log.info("[Stage 3] §3 veto + §9.3 app-match: DISABLED (no per-det embeddings loaded)")

    # --- Initialise tracker ---
    _tracker_backend = TRACKER_BACKEND
    if _tracker_backend == "deep_eiou":
        _scales = tuple(float(s.strip()) for s in str(DEEP_EIOU_SCALES).split(",") if s.strip()) or (1.0, 1.1, 1.2, 1.3)
        _log.info(
            "[Stage 3] Initializing DeepEIoUTracker (backend=deep_eiou, track_thresh=%.2f, low_thresh=%.2f, scales=%s, tent_miss=%d)",
            DEEP_EIOU_TRACK_THRESH, DEEP_EIOU_LOW_THRESH, _scales, DEEP_EIOU_TENTATIVE_MAX_MISSES,
        )
        tracker = DeepEIoUTracker(
            config=DeepEIoUTrackerConfig(
                max_age=_max_age,
                min_hits=_min_hits,
                iou_threshold=_iou_thresh,
                track_thresh=DEEP_EIOU_TRACK_THRESH,
                low_thresh=DEEP_EIOU_LOW_THRESH,
                scale_list=_scales,
                tentative_max_misses=DEEP_EIOU_TENTATIVE_MAX_MISSES,
            )
        )
    else:
        _log.info("[Stage 3] Initializing BoostTracker (backend=boosttrack)")
        tracker = BoostTracker(
            max_age=_max_age,
            min_hits=_min_hits,
            iou_thresh=_iou_thresh,
            veto_enabled=REID_INTRACK_VETO_ENABLED,
            veto_floor=REID_INTRACK_VETO_FLOOR,
            veto_min_age=REID_APP_MIN_TRACK_AGE,
            oru_enabled=TRACKER_ORU_ENABLED,
            oru_min_gap=TRACKER_ORU_MIN_GAP,
            birth_gate_enabled=BIRTH_GATE_ENABLED,
            birth_min_conf=BIRTH_MIN_CONF,
            birth_min_h=BIRTH_MIN_H,
            birth_edge_margin=BIRTH_EDGE_MARGIN,
            app_match_enabled=STAGE3_APP_MATCH_ENABLED,
            app_match_lambda=STAGE3_APP_MATCH_LAMBDA,
            app_match_min_age=STAGE3_APP_MATCH_MIN_AGE,
            ocsort_enabled=_ocsort_enabled,
            ocsort_delta_t=_ocsort_delta_t,
            ocsort_inertia=_ocsort_inertia,
            ocsort_use_ocr=_ocsort_use_ocr,
            ocsort_ocr_iou_thresh=_ocsort_ocr_iou,
        )

    # --- Initialise GMC ---
    gmc: Optional[ORB_GMC] = None
    if _gmc_enabled:
        gmc = ORB_GMC(downscale=_gmc_ds)
        _log.info("[Stage 3] ORB-GMC enabled (downscale=%.1f)", _gmc_ds)
    else:
        _log.info("[Stage 3] ORB-GMC disabled")

    # --- Video reader (for GMC) ---
    video_reader: Optional[_VideoFrameReader] = None
    if _gmc_enabled and _tracker_backend != "deep_eiou":
        video_reader = _VideoFrameReader(str(video_path_obj))

    # --- Forward tracking loop ---
    all_rows: List[dict] = []
    frames_with_tracks = 0

    try:
        # Group detections by frame_id for fast lookup
        det_groups = {
            fid: grp for fid, grp in dets_df.groupby("frame_id", sort=True)
        }

        # Determine the full frame range (some frames may have 0 detections)
        max_frame = max(frame_ids)
        all_frame_ids = range(0, max_frame + 1)

        for frame_id in all_frame_ids:
            if _tracker_backend == "deep_eiou":
                frame_dets_eiou: List[DetectionRecord] = []
                if frame_id in det_groups:
                    grp = det_groups[frame_id]
                    for row in grp.itertuples(index=False):
                        frame_dets_eiou.append(DetectionRecord(
                            sequence_id=exp_id or "seq",
                            frame_id=frame_id,
                            det_idx=int(row.det_idx),
                            x1=float(row.x1),
                            y1=float(row.y1),
                            x2=float(row.x2),
                            y2=float(row.y2),
                            detector_confidence=float(row.conf),
                            source_video_hash="",
                            class_id=0,
                            nms_kept=True,
                        ))

                active_obs = tracker.update(
                    detections=frame_dets_eiou,
                    frame_id=frame_id,
                )

                if active_obs:
                    frames_with_tracks += 1
                    for obs in active_obs:
                        all_rows.append({
                            "frame_id": frame_id,
                            "track_id": int(obs.tracklet_id),
                            "x1": float(obs.x1),
                            "y1": float(obs.y1),
                            "x2": float(obs.x2),
                            "y2": float(obs.y2),
                            "conf": float(obs.detector_confidence),
                            "src_det_idx": int(obs.det_idx),
                        })

                if frame_id % 100 == 0:
                    n_alive = len(tracker.tracked_stracks)
                    _log.info(
                        "[Stage 3] frame=%d  dets=%d  active_tracks=%d  alive=%d  total_rows=%d",
                        frame_id, len(frame_dets_eiou), len(active_obs), n_alive, len(all_rows),
                    )
            else:
                # --- Build detection list for this frame ---
                if frame_id in det_groups:
                    grp = det_groups[frame_id]
                    frame_dets: List[Detection] = []
                    for row in grp.itertuples(index=False):
                        _det_idx = int(row.det_idx)
                        _emb = emb_by_key.get((frame_id, _det_idx)) if emb_by_key is not None else None
                        frame_dets.append(Detection(
                            tlbr=np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float32),
                            conf=float(row.conf),
                            det_idx=_det_idx,
                            parts=_emb[0] if _emb is not None else None,
                            vis=_emb[1] if _emb is not None else None,
                        ))
                else:
                    # Frame with no detections — pass empty list; tracker ages all tracks
                    frame_dets = []

                # --- Read frame BGR (for GMC) ---
                frame_bgr: Optional[np.ndarray] = None
                if video_reader is not None:
                    frame_bgr = video_reader.read(frame_id)
                    if frame_bgr is None:
                        _log.warning("[Stage 3] Failed to read frame %d for GMC — skipping warp", frame_id)

                # --- Tracker update ---
                active_tracks = tracker.update(
                    detections=frame_dets,
                    frame_bgr=frame_bgr,
                    gmc=gmc,
                )

                # --- Collect output rows ---
                if active_tracks:
                    frames_with_tracks += 1
                    for track in active_tracks:
                        state = track.get_state()
                        state["frame_id"] = frame_id
                        all_rows.append(state)

                # Progress heartbeat every 100 frames
                if frame_id % 100 == 0:
                    n_alive = len(tracker.tracks)
                    _log.info(
                        "[Stage 3] frame=%d  dets=%d  active_tracks=%d  alive=%d  total_rows=%d",
                        frame_id, len(frame_dets), len(active_tracks), n_alive, len(all_rows),
                    )

    finally:
        # Always release video reader even if an exception occurs
        if video_reader is not None:
            video_reader.release()

    elapsed = time.perf_counter() - t_start

    # --- Build output DataFrame ---
    if not all_rows:
        raise RuntimeError(
            "[Stage 3] Tracker produced 0 output rows. Check NMS output and tracker params."
        )

    out_df = pd.DataFrame(all_rows)
    out_df = out_df.astype({
        "frame_id": "int64",
        "track_id": "int64",
        "x1":       "float32",
        "y1":       "float32",
        "x2":       "float32",
        "y2":       "float32",
        "conf":     "float32",
        "src_det_idx": "int64",
    })
    # Ensure column order matches schema
    out_df = out_df[["frame_id", "track_id", "x1", "y1", "x2", "y2", "conf", "src_det_idx"]]

    # --- Summary statistics ---
    n_unique_tracks = out_df["track_id"].nunique()
    avg_per_frame = len(out_df) / max(out_df["frame_id"].nunique(), 1)
    track_lengths = out_df.groupby("track_id").size()
    avg_track_len = track_lengths.mean()
    min_track_len = track_lengths.min()
    max_track_len = track_lengths.max()

    _log.info(
        "[Stage 3] Tracking complete: frames=%d  unique_tracks=%d  "
        "avg_track_len=%.1f  min=%d  max=%d  avg_per_frame=%.1f  elapsed=%.2fs",
        len(all_frame_ids), n_unique_tracks,
        avg_track_len, min_track_len, max_track_len,
        avg_per_frame, elapsed,
    )

    # --- Verify gate: 10-40 unique tracks for 300-frame football clip ---
    if n_unique_tracks < 5:
        _log.warning(
            "[WARNING] Only %d unique tracks found. Expected 10-40 for football. "
            "Check: iou_thresh (%.2f), min_hits (%d), NMS output.",
            n_unique_tracks, _iou_thresh, _min_hits,
        )
    elif n_unique_tracks > 80:
        _log.warning(
            "[WARNING] %d unique tracks found — may be too many (expected 10-40). "
            "Consider raising iou_thresh or min_hits.",
            n_unique_tracks,
        )

    # --- Schema validation ---
    validate_schema(out_df, "stage_3")

    # --- Write Parquet ---
    out_df.to_parquet(out_path, index=False)
    _log.info(
        "[Stage 3] Written: %s  (%d rows, %d tracks, %.1f MB)",
        out_path, len(out_df), n_unique_tracks, out_path.stat().st_size / 1e6,
    )

    return out_path



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 3: Forward tracker pass (BoostTrack++, IoU-only)"
    )
    parser.add_argument("--video", required=True, help="Path to input video file")
    parser.add_argument("--exp-id", default=None, help="Experiment ID (default: from config)")
    parser.add_argument("--force", action="store_true", help="Force re-run even if checkpoint exists")
    parser.add_argument(
        "--max-age", type=int, default=None,
        help=f"Max frames before track is killed (default: TRACKER_MAX_AGE from config = {TRACKER_MAX_AGE})",
    )
    parser.add_argument(
        "--min-hits", type=int, default=None,
        help=f"Min consecutive hits to confirm track (default: TRACKER_MIN_HITS = {TRACKER_MIN_HITS})",
    )
    parser.add_argument(
        "--iou-thresh", type=float, default=None,
        help=f"IoU threshold for matching (default: TRACKER_IOU_THRESH = {TRACKER_IOU_THRESH})",
    )
    parser.add_argument(
        "--no-gmc", action="store_true",
        help="Disable ORB-GMC camera motion compensation",
    )
    args = parser.parse_args()

    out = run(
        video_path=args.video,
        exp_id=args.exp_id,
        force_rerun=args.force or None,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_thresh=args.iou_thresh,
        gmc_enabled=False if args.no_gmc else None,
    )
    print(f"Stage 3 complete -> {out}")

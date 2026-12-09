# src/detector_adapter.py

from __future__ import annotations

import os
import queue
import threading
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Env-based config (can be overridden before module import via os.environ)
# ---------------------------------------------------------------------------
DETECTOR_BACKEND: str = os.getenv("DETECTOR_BACKEND", "yolo26")   # "yolo26" | "yolo11"
# (B3) No PLAYER_MODEL_PATH default here — it diverged from config.py (yolo26l vs yolo26l-pose).
# The model path is the single source of truth in src.config; make_detector() requires it explicitly.
DETECT_BATCH_SIZE: int = int(os.getenv("DETECT_BATCH_SIZE", "4"))
DETECT_PREFETCH_QSIZE: int = int(os.getenv("DETECT_PREFETCH_QSIZE", "8"))

# Number of COCO keypoints (17) × coords-per-keypoint (3 = x, y, conf)
_KP_COUNT = 17
_KP_DIM = 3
_KP_FLAT_LEN = _KP_COUNT * _KP_DIM  # 51


# ---------------------------------------------------------------------------
# Canonical per-detection data structure
# ---------------------------------------------------------------------------
@dataclass
class DetectorOutput:
    """One player detection from one frame.

    This is the [FIXED] contract between detector and all downstream consumers.
    keypoints is always 51 floats (17 × [x, y, conf] in COCO order) when a
    pose model is used, or None if the model has no pose head.

    COCO-17 keypoint order (same for YOLO11 and YOLO26, verified):
        0:nose  1:L_eye  2:R_eye  3:L_ear  4:R_ear
        5:L_sho 6:R_sho  7:L_elb  8:R_elb  9:L_wri 10:R_wri
        11:L_hip 12:R_hip 13:L_kne 14:R_kne 15:L_ank 16:R_ank
    """
    frame_id: int
    track_id: int           # -1 when called without a tracker
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    keypoints: Optional[List[float]] = field(default=None)   # 51 floats or None

    def to_jsonl_dict(self) -> dict:
        """Produce the [FIXED] JSONL contract row (boxes only, no keypoints)."""
        return {
            "frame_id": self.frame_id,
            "track_id": self.track_id,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "conf": self.conf,
        }


# ---------------------------------------------------------------------------
# Keypoint extraction helper
# ---------------------------------------------------------------------------
def _extract_keypoints(result_keypoints, idx: int) -> Optional[List[float]]:
    """Extract flat 51-float keypoint list for detection at index `idx`.

    Args:
        result_keypoints: Ultralytics Keypoints object (result.keypoints)
        idx:              Index into the per-frame detection list

    Returns:
        List of 51 floats [x0,y0,c0, x1,y1,c1, ..., x16,y16,c16]
        or None if keypoints unavailable for this result.
    """
    if result_keypoints is None:
        return None
    try:
        # result.keypoints.data shape: (N_detections, 17, 3) on GPU tensor
        kp_tensor = result_keypoints.data  # still on GPU
        if kp_tensor is None or kp_tensor.shape[0] == 0:
            return None
        if idx >= kp_tensor.shape[0]:
            return None
        # Move single detection's keypoints to CPU and flatten to 51 floats
        flat: List[float] = kp_tensor[idx].cpu().numpy().flatten().tolist()
        if len(flat) != _KP_FLAT_LEN:
            logger.warning(
                "[WARNING] Unexpected keypoint shape %d (expected %d) — skipping",
                len(flat), _KP_FLAT_LEN,
            )
            return None
        return flat
    except Exception as exc:
        logger.debug("[INFO] Keypoint extraction failed for idx=%d: %s", idx, exc)
        return None


# ---------------------------------------------------------------------------
# Core detector class
# ---------------------------------------------------------------------------
class PoseDetector:
    """Loads a YOLO pose model and exposes a batch-capable detect() method.

    This class owns:
        - Model loading (YOLO26-pose by default, YOLO11 fallback via env)
        - Forward pass (batch-capable)
        - Keypoint extraction from pose head

    This class does NOT own:
        - Tracker state (that lives in track_video())
        - Video I/O (that lives in _FrameDecodeThread)
        - JSONL writing (that lives in track.py)
    """

    def __init__(self, model_path: str, backend: str = DETECTOR_BACKEND):
        """Load YOLO model.

        Args:
            model_path: Path to .pt weights. If file doesn't exist locally,
                        Ultralytics will auto-download from HuggingFace hub.
            backend:    "yolo26" or "yolo11" — informational only (used for logging).
        """
        from ultralytics import YOLO  # imported here to avoid top-level CUDA init

        self.model_path = model_path
        self.backend = backend

        # Auto-download if weights file missing (Ultralytics hub download)
        model_file = Path(model_path)
        if not model_file.exists():
            print(
                f"[INFO] {model_path} not found locally — "
                f"Ultralytics will download from hub.", flush=True
            )

        # Load model — CUDA init happens here on main thread
        self.model = YOLO(model_path)
        print(
            f"[INFO] PoseDetector loaded: backend={backend} model={model_path}",
            flush=True,
        )

    def detect(
        self,
        frames: List[np.ndarray],
        conf: float = 0.4,
        iou: float = 0.5,
        imgsz: int = 1280,
        classes: Optional[List[int]] = None,
    ) -> List[List[DetectorOutput]]:
        """Run inference on a batch of frames. NO tracker state.

        Args:
            frames:  List of BGR numpy arrays (same shape, same frame size)
            conf:    Confidence threshold
            iou:     IoU threshold (NMS; YOLO26 has reduced NMS dependency)
            imgsz:   Inference image size
            classes: COCO class filter, e.g. [0] for person only

        Returns:
            List of length len(frames), each element is a list of DetectorOutput
            with track_id=-1 (no tracker).
        """
        if not frames:
            return []

        # Batch predict — single CUDA call for DETECT_BATCH_SIZE frames
        # stream=False gives us a list of Results objects
        results = self.model.predict(
            source=frames,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            classes=classes if classes is not None else [0],  # default: person
            verbose=False,
            stream=False,
        )

        per_frame: List[List[DetectorOutput]] = []
        for frame_results in results:
            detections: List[DetectorOutput] = []
            boxes = frame_results.boxes
            kps_obj = frame_results.keypoints  # Keypoints | None

            if boxes is not None and len(boxes) > 0:
                for det_idx, box in enumerate(boxes):
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    conf_val = float(box.conf.item()) if box.conf is not None else 0.0
                    kps = _extract_keypoints(kps_obj, det_idx)
                    detections.append(DetectorOutput(
                        frame_id=-1,        # caller fills this in
                        track_id=-1,        # no tracker in detect()
                        x1=float(x1), y1=float(y1),
                        x2=float(x2), y2=float(y2),
                        conf=conf_val,
                        keypoints=kps,
                    ))
            per_frame.append(detections)
        return per_frame


# ---------------------------------------------------------------------------
# Background frame decode thread
# ---------------------------------------------------------------------------
class _FrameDecodeThread(threading.Thread):
    """Decode frames from a video file into a bounded queue.

    Safe threading contract:
    - This thread does CPU-only work (cv2.VideoCapture, np.ndarray copy)
    - No CUDA ops here — all CUDA stays on main thread
    - Sentinel value None signals end-of-stream to the consumer
    """

    _SENTINEL = None  # typed sentinel for end-of-stream

    def __init__(self, video_path: str, q: queue.Queue, include_timestamp: bool = False):
        super().__init__(daemon=True, name="FrameDecodeThread")
        self.video_path = video_path
        self.q = q
        self.include_timestamp = include_timestamp
        self._stop_event = threading.Event()

    def stop(self):
        """Signal the thread to stop decoding early."""
        self._stop_event.set()
        # Drain queue so thread doesn't block on q.put()
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        frame_idx = 0
        try:
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                # Block if queue is full — this naturally rate-limits decode
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 if self.include_timestamp else None
                self.q.put((frame_idx, frame.copy(), timestamp))
                frame_idx += 1
        finally:
            cap.release()
            # Always push sentinel so main thread doesn't hang
            self.q.put(self._SENTINEL)


# ---------------------------------------------------------------------------
# track_video(): tracker-aware generator (designed to be swapped next session)
# ---------------------------------------------------------------------------
def track_video(
    detector: PoseDetector,
    source: str,
    tracker_config: str = "bytetrack.yaml",
    conf: float = 0.4,
    iou: float = 0.5,
    imgsz: int = 1280,
    classes: Optional[List[int]] = None,
) -> Iterator[Tuple[int, List[DetectorOutput]]]:
    """Track players across video frames using Ultralytics tracker.

    This generator yields (frame_idx, [DetectorOutput, ...]) per frame,
    with track_id filled in by the tracker (ByteTrack/BoTSORT).

    Tracker-swap contract for next session:
    ----------------------------------------
    Only this function needs to change to swap the tracker.
    PoseDetector (above) and DetectorOutput (above) remain untouched.
    Replace the `model.track()` call with your new tracker's API.
    The caller (track.py) only sees DetectorOutput objects.

    Batching behaviour:
    -------------------
    Uses YOLO's built-in stream=True for memory-efficient frame-by-frame
    processing. For pure detection (no tracking), PoseDetector.detect()
    supports explicit batching.

    Args:
        detector:       PoseDetector instance (already loaded)
        source:         Path to video file
        tracker_config: Ultralytics tracker YAML (bytetrack.yaml | botsort.yaml)
                        ← this is the ONLY tracker coupling point
        conf, iou, imgsz, classes: inference params passed straight through

    Yields:
        (frame_idx: int, detections: List[DetectorOutput])
    """
    # Use the underlying model's track() method — stream=True for efficiency
    results_gen = detector.model.track(
        source=source,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        classes=classes if classes is not None else [0],  # person
        tracker=tracker_config,   # ← only tracker coupling point
        stream=True,              # memory-efficient: process frame by frame
        verbose=False,
    )

    frame_idx = 0
    for result in results_gen:
        detections: List[DetectorOutput] = []
        boxes = result.boxes
        kps_obj = result.keypoints  # Keypoints | None from pose model

        if boxes is not None and len(boxes) > 0:
            for det_idx, box in enumerate(boxes):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                # Track ID from ByteTrack/BoTSORT — None if tracker not ready yet
                track_id = int(box.id.item()) if box.id is not None else -1
                conf_val = float(box.conf.item()) if box.conf is not None else 0.0
                # Extract keypoints from pose head (COCO-17, same order for YOLO11 and YOLO26)
                kps = _extract_keypoints(kps_obj, det_idx)

                detections.append(DetectorOutput(
                    frame_id=frame_idx,
                    track_id=track_id,
                    x1=float(x1), y1=float(y1),
                    x2=float(x2), y2=float(y2),
                    conf=conf_val,
                    keypoints=kps,
                ))

        yield frame_idx, detections
        frame_idx += 1


# ---------------------------------------------------------------------------
# Batch-decode-ahead generator (optional, for pure detect without tracker)
# ---------------------------------------------------------------------------
def detect_video_batched(
    detector: PoseDetector,
    source: str,
    batch_size: int = DETECT_BATCH_SIZE,
    prefetch_qsize: int = DETECT_PREFETCH_QSIZE,
    conf: float = 0.4,
    iou: float = 0.5,
    imgsz: int = 1280,
    classes: Optional[List[int]] = None,
    on_frame=None,
) -> Iterator[Tuple[int, List[DetectorOutput]]]:
    """Batch-capable video inference without tracker.

    Uses background decode thread + queue.Queue for safe overlap of
    CPU decode and GPU inference. Single CUDA context on main thread.

    Yields (frame_idx, [DetectorOutput, ...]) per frame.
    """
    q: queue.Queue = queue.Queue(maxsize=prefetch_qsize)
    decode_thread = _FrameDecodeThread(source, q, include_timestamp=on_frame is not None)
    decode_thread.start()

    buffer: List[Tuple[int, np.ndarray]] = []
    last_timestamp = -1.0

    try:
        while True:
            # Drain one item from queue
            item = q.get()
            if item is None:
                # End of stream — flush remaining buffer
                if buffer:
                    frame_idxs = [fi for fi, _ in buffer]
                    frames = [fr for _, fr in buffer]
                    per_frame = detector.detect(frames, conf=conf, iou=iou,
                                               imgsz=imgsz, classes=classes)
                    for fi, dets in zip(frame_idxs, per_frame):
                        for d in dets:
                            d.frame_id = fi
                        yield fi, dets
                break

            frame_id, frame, timestamp = item
            if on_frame is not None:
                valid_timestamp = None
                if (timestamp is not None and np.isfinite(timestamp) and timestamp >= 0
                        and timestamp > last_timestamp and (timestamp > 0 or frame_id == 0)):
                    valid_timestamp = timestamp
                if valid_timestamp is not None:
                    last_timestamp = valid_timestamp
                on_frame(frame_id, frame, valid_timestamp)
            buffer.append((frame_id, frame))

            # Process batch when full
            if len(buffer) >= batch_size:
                frame_idxs = [fi for fi, _ in buffer]
                frames = [fr for _, fr in buffer]
                per_frame = detector.detect(frames, conf=conf, iou=iou,
                                           imgsz=imgsz, classes=classes)
                for fi, dets in zip(frame_idxs, per_frame):
                    for d in dets:
                        d.frame_id = fi
                    yield fi, dets
                buffer.clear()

    finally:
        decode_thread.stop()
        decode_thread.join(timeout=5)


# ---------------------------------------------------------------------------
# Factory: create detector from env config (used by track.py and detect.py)
# ---------------------------------------------------------------------------
def make_detector(
    model_path: str,
    backend: Optional[str] = None,
) -> PoseDetector:
    """Create PoseDetector. model_path is REQUIRED (B3) — the single source of truth is
    src.config.PLAYER_MODEL_PATH, which every caller passes explicitly. No silent fallback default.

    Args:
        model_path: Path to YOLO weights (required).
        backend:    Override DETECTOR_BACKEND env var (informational log tag).

    Returns:
        Loaded PoseDetector ready for inference.
    """
    resolved_backend = backend or DETECTOR_BACKEND
    return PoseDetector(model_path=model_path, backend=resolved_backend)

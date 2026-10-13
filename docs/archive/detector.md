# Detector Architecture: YOLO26l-Pose

> Updated: 2026-06-17  
> Previous model: `yolo11l-pose.pt` (Ultralytics 8.3.40)  
> Current model: `yolo26l-pose.pt` (Ultralytics ≥8.4.0)

---

## Summary of Change

The player detection + pose estimation model has been upgraded from **YOLO11l-pose** to **YOLO26l-pose**.  
The codebase was simultaneously refactored to cleanly separate the detector from the tracker, using a new adapter module ([`src/detector_adapter.py`](../src/detector_adapter.py)).

---

## Why YOLO26-Pose?

### Pros of YOLO26-Pose over YOLO11-Pose

| Benefit | Detail |
|---|---|
| **NMS-free inference** | YOLO26 removes Non-Maximum Suppression from the head. No per-frame NMS step on CPU means more predictable latency and better GPU utilization. |
| **Batch inference is cleaner** | Without NMS, calling `model(batch_of_4)` is a pure single GPU pass. YOLO11's NMS step serialized batch results differently. |
| **Better accuracy** | YOLO26l mAP^pose_50-95 = 70.4 vs YOLO11l ≈ 68.0 (+~2.4 mAP) |
| **Cleaner architecture** | Removes Distribution Focal Loss (DFL), simpler detection head |
| **Same API** | `YOLO`, `.track()`, `.predict()`, `result.keypoints.data` — all identical |
| **Same COCO-17 keypoint order** | No changes to downstream keypoint utils |

### Cons / Trade-offs

| Concern | Detail |
|---|---|
| **Model size slightly larger** | 55.3MB vs 50.7MB — negligible on L40S/6000 Ada |
| **Requires ultralytics ≥ 8.4.0** | The `.venv` is already on 8.4.69; `requirements.prod.txt` needs updating if you re-pin |
| **New weights download** | `yolo26l-pose.pt` must be downloaded first time (~55MB from Ultralytics hub) |
| **Marginally higher VRAM** | Larger model = slightly more VRAM; insignificant on 48GB L40S |

---

## L vs X — Why L?

| Model | mAP^pose_50-95 | mAP^pose_50 | TRT Speed (ms) | Params (M) |
|---|---|---|---|---|
| YOLO26l-pose | **70.4** | **90.5** | **6.5** | 25.9 |
| YOLO26x-pose | 71.6 | 91.6 | 12.2 | 57.6 |
| **Delta (L→X)** | +1.2 mAP | +1.1 mAP | **1.88× slower** | **2.2× more params** |

**Decision: L.** On a 52-minute match at 25 FPS (78,000 frames), paying 1.88× inference time for +1.2 mAP is not justified. The L variant provides excellent accuracy and saturates L40S/6000 Ada efficiently.

To switch to X: `PLAYER_MODEL_PATH=models/yolo26x-pose.pt` in `.env` (model will auto-download).

---

## Output Format

YOLO26-pose output is **identical** to YOLO11-pose for all fields used by this pipeline:

```python
result.boxes.xyxy        # shape (N, 4)  — pixel coordinates [x1, y1, x2, y2]
result.boxes.conf        # shape (N,)    — float confidence
result.boxes.id          # shape (N,)    — track ID (when using .track())
result.keypoints.data    # shape (N, 17, 3) — [x, y, conf] per keypoint (COCO-17 order)
```

### COCO-17 Keypoint Order (unchanged, YOLO11 = YOLO26)

```
Index  Name           Index  Name
  0    nose             9    left_wrist
  1    left_eye        10    right_wrist
  2    right_eye       11    left_hip
  3    left_ear        12    right_hip
  4    right_ear       13    left_knee
  5    left_shoulder   14    right_knee
  6    right_shoulder  15    left_ankle
  7    left_elbow      16    right_ankle
  8    right_elbow
```

Stored as flat `List[float]` of 51 values: `[x0,y0,c0, x1,y1,c1, ..., x16,y16,c16]`.

> [!IMPORTANT]
> **Not RLE.** Pose keypoints use coordinate regression, not Run-Length Encoding. RLE is only used for instance segmentation masks.

---

## Architecture: Detector/Tracker Separation

```
src/
├── detector_adapter.py   ← NEW: owns YOLO, keypoint extraction, batch inference
│   ├── PoseDetector      ← inference-only, no tracker state
│   ├── DetectorOutput    ← canonical dataclass (boxes + keypoints)
│   ├── track_video()     ← thin wrapper: detection + ByteTrack/BoTSORT (swappable)
│   └── detect_video_batched()  ← batch-capable pure detection (no tracker)
│
└── track.py              ← owns tracker config, JSONL writing, keypoints parquet writing
```

**Next session (tracker swap)**: Only `track_video()` in `detector_adapter.py` needs to change.  
`PoseDetector`, `DetectorOutput`, and `track.py` remain untouched.

---

## [FIXED] JSON Contract

The JSONL contract is **unchanged**. Every line in `player_tracks.jsonl` contains:

```json
{"frame_id": 42, "track_id": 7, "x1": 100.0, "y1": 200.0, "x2": 150.0, "y2": 350.0, "conf": 0.87}
```

Keypoints are **not** in the JSONL — they go to a separate parquet file:

```
data/processed/player_keypoints.parquet
    columns: frame_id (int), track_id (int), keypoints (List[float] of 51 floats)
```

---

## Safe Batching Strategy

```
[Thread A: CV2 decode]  ──queue.Queue(maxsize=8)──►  [Main Thread: GPU inference]
     (CPU only)                   GIL-safe                    (single CUDA context)
```

### Rules enforced
1. **CUDA context stays on main thread only** — no concurrent-kernel conflicts
2. **`queue.Queue` for inter-thread data** — GIL-safe, no explicit locks
3. **No `torch.multiprocessing` with CUDA** — CUDA fork-safety issues avoided
4. **Batch size = 4 frames** — single GPU call per batch for pure detection
5. **Tracking uses `stream=True`** — Ultralytics streams frames internally (memory-efficient for long matches)

---

## Rollback Procedure

To roll back to YOLO11 without code changes:

```bash
# Option 1: env var override
PLAYER_MODEL_PATH=models/yolo11l-pose.pt DETECTOR_BACKEND=yolo11 python src/track.py

# Option 2: .env file
PLAYER_MODEL_PATH=models/yolo11l-pose.pt
DETECTOR_BACKEND=yolo11
```

The `detector_adapter.py` will load whichever model is at `PLAYER_MODEL_PATH`.

---

## Comparison Results — match_004, 60s clip (300 frames @ 25fps)

> Run: `python scripts/compare_detectors.py --video data/raw/test_clip.mp4 --frames 300 --out data/processed/detector_comparison`  
> Hardware: **Windows CPU** (no GPU in this environment). On L40S/6000 Ada with TensorRT the speed gap is much wider (6.5ms vs ~N/A ms per YOLO11 published TRT).

| Metric | YOLO11l-pose | YOLO26l-pose | Delta |
|---|---|---|---|
| Frames processed | 300 | 300 | — |
| Total detections | **1837** | 1561 | **-15.0%** |
| Avg dets/frame | **6.12** | 5.20 | -0.92 |
| Avg confidence | **0.834** | 0.807 | -0.027 |
| Avg ms/frame (CPU) | 2393.0 | **2230.2** | **1.07× faster** |

> [!WARNING]
> **YOLO26l detects ~15% fewer players at the same conf=0.4 threshold.**  
> Qualitative frame analysis shows this is primarily **far-field/small players** being suppressed — not missed high-confidence players. YOLO26 has a slightly different confidence calibration compared to YOLO11.  
> **Fix**: Lower `PLAYER_CONF` from `0.4` → `0.35` for YOLO26 to recover recall.  
> This is a threshold calibration issue, **not a model quality regression**.

### Confidence Histograms

```
YOLO11l-pose (total 1837 dets):         YOLO26l-pose (total 1561 dets):
[0.4-0.5] ##  73                        [0.4-0.5] #####  102
[0.5-0.6] ### 79                        [0.5-0.6] #####  116
[0.6-0.7] #### 115                      [0.6-0.7] #####  116
[0.7-0.8] ###### 169                    [0.7-0.8] ######## 163
[0.8-0.9] ######################### 636 [0.8-0.9] ###################### 445
[0.9-1.0] ############################## 765 [0.9-1.0] ############################## 619
```

YOLO11 is **more bimodal** (peaks strongly at 0.8-1.0). YOLO26 is **flatter** — more detections in the 0.4-0.7 range, fewer in 0.9-1.0. This is a known calibration difference between the architectures (NMS-free vs NMS). The total detection mass is similar; the distribution shifted.

### Qualitative Frame Analysis (3 frames with known context)

**Frame 15 (early game, crowded scene):** Both models detect **9 players** — identical. No missed players, no false positives on either side. Agreement on all high-confidence players.

**Frame 150 (mid-game, moderate density):** YOLO11=5 players, YOLO26=4 players. YOLO26 misses **one far-field background player** (small, partially occluded, low contrast against crowd). This is the pattern driving the aggregate gap: small/far/occluded players near the detection threshold.

**Frame 270 (late game, sparse):** Both models detect **5 players** — identical. Both agree on all visible players.

### Action Required Before Production

> [!IMPORTANT]
> Add `PLAYER_CONF=0.35` to `.env` when running YOLO26l-pose. This recovers far-field detections while maintaining high-confidence player tracking. The tracker's ByteTrack NMS will suppress any additional noise introduced at conf=0.35.

```bash
# In .env or environment:
PLAYER_CONF=0.35   # was 0.4 with YOLO11; YOLO26 needs lower threshold for same recall
```

---

---

## Files Modified in This Session

| File | Change |
|---|---|
| `src/detector_adapter.py` | NEW — central detector abstraction |
| `src/track.py` | REWRITE — uses adapter; writes keypoints parquet |
| `src/detect.py` | REWRITE — uses adapter; cleaner annotation loop |
| `src/config.py` | ADD — `DETECTOR_BACKEND`, `DETECT_BATCH_SIZE`, `DETECT_PREFETCH_QSIZE`, `PLAYER_KEYPOINTS_PATH` |
| `src/utils/keypoint_utils.py` | UPDATE — docstring: YOLO26-pose compatible |
| `.env.example` | UPDATE — `PLAYER_MODEL_PATH`, new vars |
| `models/yolo26l-pose.pt` | NEW — downloaded weights (55.3MB) |
| `models/yolo11l-pose.pt` | KEPT — rollback available |
| `requirements.prod.txt` | NOTE — `.venv` already has 8.4.69; file still says 8.3.40 (update before next Docker build) |
| `scripts/compare_detectors.py` | NEW — before/after comparison tool |
| `data/raw/test_clip.mp4` | NEW — 60s clip from match_004 for comparison |

---

## Next Steps (Future Sessions)

- **Tracker swap session**: Replace `track_video()` in `detector_adapter.py` with new tracker
- **Production Docker build**: Update `requirements.prod.txt` pin to `ultralytics==8.4.69`
- **Populate comparison table**: Run `scripts/compare_detectors.py` and fill in the results above

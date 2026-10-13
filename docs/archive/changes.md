# Football Vision Pipeline — Change Log

> This file is the **shared record of all pipeline redesign changes** across phases.
> Each phase has its own section. Agents executing later phases **append** their section here — do not modify earlier sections.
>
> Master plan: `c:\Users\Dell\.gemini\antigravity-ide\brain\01bde70c-7d41-45ab-b9dc-7bad04acd6b7\implementation_plan.md`

---

## Phase 1 — Bug Fixes + Threshold Updates + Dead Code Cleanup

**Date:** 2026-06-10  
**Status:** ✅ Complete  
**Files Modified:** 3

---

### `src/face_embedder.py`

#### 1A — Added `pitch` field to `FaceEmbeddingResult` dataclass

```diff
  yaw: float = 0.0              # head yaw in degrees; 0 = frontal
+ pitch: float = 0.0            # head pitch in degrees; 0 = level
```

**Why:** Needed by the new pitch gate (see 1B/1C). Without the field, pitch could not be stored in or propagated from embedding results.

---

#### 1B — Bug A fix: `InsightFaceEmbedder.extract_best_face()` — pose=None passthrough

```diff
- yaw = 0.0
- if hasattr(f, "pose") and f.pose is not None:
-     yaw = float(f.pose[1])
+ # Bug A fix: if pose is None, the face is untrustworthy (back-of-head, profile).
+ # Previously this defaulted yaw=0.0, making garbage pass as frontal.
+ if not (hasattr(f, "pose") and f.pose is not None):
+     return None  # no pose data = untrustworthy crop, reject
+ yaw = float(f.pose[1])
+ pitch = float(f.pose[0])
```

Return statement updated to pass `pitch=pitch`.

**Why:** InsightFace returns `pose=None` for back-of-head and extreme profiles. The old code silently treated these as `yaw=0.0` (frontal), so side/back heads were accepted as high-quality embeddings, inflating noise by an estimated ~30–40% of all face extractions.

---

#### 1C — Bug A fix: `AdaFaceEmbedder.extract_best_face()` — same passthrough

Identical fix to 1B, applied to the AdaFace path. Return statement updated to pass `pitch=pitch`.

---

### `src/extract_track_face_embeddings_fast.py`

#### 2A — Threshold updates + new env vars

| Variable | Old Default | New Default | Reason |
|---|---|---|---|
| `FACE_MIN_DET_SCORE` | `0.40` | `0.55` | Raise confidence bar; P10 of actual data already >0.55 |
| `FACE_MIN_BLUR_SCORE` | `15.0` | `50.0` | Actual distribution: P10=250, min=15.86 — old threshold accepted virtually everything |
| `FACE_MAX_YAW` | `45.0°` | `35.0°` | Side profiles leak through at 40–45°; tightening cuts noise without losing frontal coverage |
| `FACE_MAX_PITCH` *(new)* | — | `30.0°` | Rejects downward-facing heads (players looking at ball/ground) |
| `FACE_CROP_AREA_RATIO_MAX` *(new)* | — | `0.65` | Body false-fire filter (see 2B) |

All new vars are env-var overridable.

---

#### 2B — Bug A + Bug B fix in `_detect_one_crop()`

**Bug B (body false-fire gate):** Added before blur check:
```python
face_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
crop_area = cH * cW
if face_area / (crop_area + 1e-8) > FACE_CROP_AREA_RATIO_MAX:
    return None  # "face" fills the whole crop = body false-fire, reject
```
**Why:** When a player crop was taken at a high HEAD_FRAC (e.g. 0.60 of bbox = torso included), InsightFace sometimes fired on jersey patterns/numbers, producing a detection bounding box nearly as large as the crop. A real face in a 61×141px bbox can only occupy a fraction of the crop.

**Bug A fix:** Same pose=None rejection as 1B, applied inline in the worker function. Pitch gate added after yaw gate.

**Result dict** updated to include `yaw` and `pitch` keys.

---

#### 2C — Removed dead alias `_detect_one_crop_det_only()`

```diff
- def _detect_one_crop_det_only(args: Tuple) -> Optional[dict]:
-     """Alias used by main_batched — identical logic, same picklable contract."""
-     return _detect_one_crop(args)
```

**Why:** Alias was created during a refactor but never differentiated from `_detect_one_crop`. It added a call-stack hop with no benefit and caused confusion.

---

#### 2D — `main_batched()` updated to call `_detect_one_crop` directly

```diff
- results = det_pool.map(_detect_one_crop_det_only, tasks)
+ results = det_pool.map(_detect_one_crop, tasks)
```

---

#### 2E — `_worker_init()` signature updated

```diff
  def _worker_init(ctx_id: int, det_size: int, min_det_score: float,
-                  min_face_size: int, min_blur_score: float) -> None:
+                  min_face_size: int, min_blur_score: float,
+                  max_yaw: float, max_pitch: float) -> None:
```

`max_yaw` and `max_pitch` are accepted for API completeness; the worker reads them from module-level globals `FACE_MAX_YAW` / `FACE_MAX_PITCH` in `_detect_one_crop()`.

---

#### 2F — `init_args` updated in both `main()` and `main_batched()`

```diff
- init_args = (CTX_ID, FACE_DET_SIZE, FACE_MIN_DET_SCORE, FACE_MIN_FACE_SIZE, FACE_MIN_BLUR_SCORE)
+ init_args = (CTX_ID, FACE_DET_SIZE, FACE_MIN_DET_SCORE, FACE_MIN_FACE_SIZE, FACE_MIN_BLUR_SCORE,
+              FACE_MAX_YAW, FACE_MAX_PITCH)
```

---

#### 2G — Print statement updated to surface new params

```diff
  print(f"[INFO] Face model: {FACE_MODEL}, det_size={FACE_DET_SIZE}, "
        f"min_det={FACE_MIN_DET_SCORE}, min_face={FACE_MIN_FACE_SIZE}, "
-       f"min_blur={FACE_MIN_BLUR_SCORE}, max_yaw={FACE_MAX_YAW}")
+       f"min_blur={FACE_MIN_BLUR_SCORE}, max_yaw={FACE_MAX_YAW}, "
+       f"max_pitch={FACE_MAX_PITCH}, crop_area_ratio_max={FACE_CROP_AREA_RATIO_MAX}")
```

---

#### 2H — `yaw` and `pitch` stored in output parquet rows

Added to `rows.append` in both `main()` and `main_batched()`:
```python
"yaw":   result.get("yaw", 0.0),
"pitch": result.get("pitch", 0.0),
```

**Why:** Downstream phases (Phase 4 face redesign, Phase 5 merge overhaul) need pose metadata to apply quality tiers and filter embeddings by pose quality.

---

### `src/track_boxmot.py`

#### 3A — Removed dead `logged_frames` counter

```diff
  rows: List[dict] = []
  frame_idx = 0
- logged_frames = 0
  ...
- logged_frames += 1
```

**Why:** Counter was incremented but never read or used anywhere in the function or returned.

---

#### 3B — Removed hardcoded ByteTrack baseline

```diff
- print(f"[RESULT] Unique track IDs: {n_tracks:,} (ByteTrack baseline was 4,330)")
+ print(f"[RESULT] Unique track IDs: {n_tracks:,}")
```

**Why:** Hardcoded baseline referred to a specific prior run on a specific match. Misleading when running on any other match or after tracker config changes.

---

### Do Not Modify

> [!WARNING]
> `prepare_adaface_players_db.py` was **intentionally left unchanged**. Gallery-side thresholds (`FACE_MIN_BLUR_SCORE=10.0`, `FACE_MIN_DET_SCORE=0.35`, `GALLERY_MAX_YAW=60.0`) are lenient by design — enrollment images are controlled portraits. The Bug A fix in `face_embedder.py` will passively improve gallery quality (pose=None faces now rejected during enrollment too), but the threshold values themselves stay lenient.

---

## Phase 2 — YOLO11-Pose Integration

**Date:** 2026-06-10  
**Status:** ✅ Complete  
**Files Modified:** 2  
**Files Created:** 3 (`src/utils/__init__.py`, `src/utils/keypoint_utils.py`, `src/detect_yolo.py` rewritten)

---

### `src/detect_yolo.py`

#### 4A — Switched detection model to YOLO11l-Pose

```diff
- PLAYER_MODEL_PATH = os.getenv("PLAYER_MODEL_PATH", "models/yolov8m.pt")
+ PLAYER_MODEL_PATH = os.getenv("PLAYER_MODEL_PATH", "models/yolo11l-pose.pt")
```

**Why:** YOLO11l-Pose outputs 17 COCO keypoints per detection at near-zero additional cost over standard detection. `yolo11l-pose.pt` (53 MB) is already present at `models/yolo11l-pose.pt` — no download required. The `l` (large) variant was chosen over the plan's initial `m` (medium) reference because the weights on disk are the `l` variant, and it offers better keypoint localization on partially-occluded distant players.

---

#### 4B — Added `KEYPOINTS_PARQUET_PATH` env var

```python
KEYPOINTS_PARQUET_PATH = os.getenv(
    "KEYPOINTS_PARQUET_PATH",
    f"data/experiments/{MATCH_ID}/keypoints_{MATCH_ID}.parquet",
)
```

---

#### 4C — Detection loop: keypoint extraction from YOLO Pose output

Added per-detection keypoint capture alongside the existing bbox loop:

```python
# result.keypoints.data shape: (N, 17, 3) — (x, y, confidence)
if keypoints is not None and keypoints.data is not None:
    kp_tensor = keypoints.data
    if i < len(kp_tensor):
        kp = kp_tensor[i].cpu().numpy()  # (17, 3)
        kp_rows.append({
            "frame_id": frame_idx,
            "det_idx": det_idx,      # 0-based index within this frame
            "keypoints": kp.flatten().tolist(),  # 51 floats
        })
```

`det_idx` is the within-frame detection index, used by `track_boxmot.py` to correlate keypoints back to tracked outputs.

---

#### 4D — Two parquets written at end

- `detections_{MATCH_ID}.parquet` — unchanged schema (`frame_id, x1, y1, x2, y2, conf, cls`), fully backward compatible with BoxMOT
- `keypoints_{MATCH_ID}.parquet` — new file: `frame_id, det_idx, keypoints` where `keypoints` is a list of 51 floats (17 × [x, y, conf])

Added sanity print: spot-checks that each keypoints row has exactly 51 values.

---

### `src/track_boxmot.py`

#### 5A — Added keypoint env vars

```python
KEYPOINTS_PARQUET_PATH = os.getenv(
    "KEYPOINTS_PARQUET_PATH",
    f"data/experiments/{MATCH_ID}/keypoints_{MATCH_ID}.parquet",
)
PLAYER_KEYPOINTS_PATH = os.getenv(
    "PLAYER_KEYPOINTS_PATH",
    f"data/experiments/{MATCH_ID}/player_keypoints_{MATCH_ID}.parquet",
)
KP_MATCH_IOU_THRESHOLD = float(os.getenv("KP_MATCH_IOU_THRESHOLD", "0.4"))
```

`KP_MATCH_IOU_THRESHOLD` set to 0.4 (looser than the plan's 0.5) because after Kalman filtering the tracked bbox can drift a few pixels from the raw detection, and 0.5 would silently drop many valid matches on small distant players.

---

#### 5B — Added `Tuple` and `Optional` to typing imports

```diff
- from typing import Dict, List
+ from typing import Dict, List, Optional, Tuple
```

---

#### 5C — New module-level helpers: `_iou()` and `_match_track_to_keypoints()`

`_iou(box_a, box_b)` — plain IoU between two (x1,y1,x2,y2) boxes.

`_match_track_to_keypoints(track_bbox, frame_kps, iou_threshold)` — iterates the detection keypoints for this frame, finds the best IoU match to the tracked bbox, returns the 51-float keypoints list or None if no match exceeds the threshold.

Both are module-level functions (not nested inside `main()`) for testability.

---

#### 5D — New helper: `_build_frame_kp_map(kp_df, det_df)`

Builds a `Dict[int, List[Tuple[np.ndarray, List[float]]]]` mapping each `frame_id` to a list of `(det_bbox_array, keypoints_51)` tuples. Called once before the tracking loop; lookup inside the loop is O(1).

---

#### 5E — Keypoints loaded and matched inside tracking loop

```python
# Load if available
if os.path.exists(KEYPOINTS_PARQUET_PATH):
    kp_df = pd.read_parquet(KEYPOINTS_PARQUET_PATH)
    frame_kp_map = _build_frame_kp_map(kp_df, det_df)

# Inside tracking loop, per track:
if frame_kps:
    matched_kp = _match_track_to_keypoints((x1, y1, x2, y2), frame_kps)
    if matched_kp is not None:
        kp_output_rows.append({"frame_id": frame_idx, "track_id": track_id, "keypoints": matched_kp})
```

BoxMOT's `tracker.update(dets, frame)` still receives only `(N, 6)` detections — keypoints are never passed to the tracker.

---

#### 5F — `player_keypoints_{MATCH_ID}.parquet` written after loop

```python
if kp_output_rows:
    kp_out_df = pd.DataFrame(kp_output_rows)
    kp_out_df.to_parquet(PLAYER_KEYPOINTS_PATH, index=False)
```

Schema: `frame_id, track_id, keypoints` (51-float list). This is the input Phase 4 will consume for keypoint-guided face cropping and facing-away gating.

Added sanity print: keypoint match rate (matched / total track rows).

---

#### 5G — Progress log updated to include keypoint row count

```diff
- print(f"[INFO] Frame {frame_idx:,} | rows collected: {len(rows):,} | unique tracks so far: {active:,}")
+ print(f"[INFO] Frame {frame_idx:,} | rows: {len(rows):,} | unique tracks so far: {active:,} | kp_rows: {len(kp_output_rows):,}")
```

---

### `src/utils/__init__.py` *(NEW)*

Empty package marker. Makes `from src.utils.keypoint_utils import ...` work.

---

### `src/utils/keypoint_utils.py` *(NEW)*

New utility module. Full API:

| Function | Purpose |
|---|---|
| `parse_keypoints(flat_kps)` | Flat 51-list → (17, 3) ndarray |
| `get_face_keypoints(kps)` | (17, 3) → (5, 3) face slice |
| `is_facing_camera(kps, min_conf)` | True if nose or either eye visible |
| `visible_face_keypoint_count(kps, min_conf)` | Count of visible face keypoints |
| `estimate_head_center(kps, min_conf)` | (cx, cy) centroid of visible face kps, or None |
| `estimate_head_radius(kps, bbox_h, min_conf)` | Eye-span × 1.8, fallback bbox_h/12 |
| `estimate_shoulder_width(kps, min_conf)` | Shoulder span in px, or None |

Full COCO 17-keypoint index constants exported (NOSE=0, LEFT_EYE=1, ... RIGHT_ANKLE=16).

**Why these additions beyond the plan spec:** `visible_face_keypoint_count()` and `estimate_shoulder_width()` are low-cost additions that Phase 4/5 will need; included now to avoid another file edit cycle.

---

## Phase 3 — CLIP ViT-B/16 Body Embeddings

**Date:** 2026-06-10  
**Status:** ✅ Complete  
**Files Created:** 1 (`src/extract_clip_body_embeddings.py`)  
**Files Deleted:** 2 (`src/extract_body_embeddings.py`, `src/extract_color_fingerprints.py`)

---

### `src/extract_clip_body_embeddings.py` *(NEW)*

New module replacing OSNet body embeddings with CLIP ViT-B/16.

#### 6A — Configuration constants

| Env Var | Default | Notes |
|---|---|---|
| `CLIP_MODEL` | `ViT-B/16` | Model variant — B/16 chosen over B/32 for 4× more patches (196 vs 49), finer clothing texture resolution |
| `CLIP_BODY_EMBEDDINGS_PATH` | `data/experiments/merge_v2/clip_body_embeddings_{MATCH_ID}.parquet` | Output path; under `merge_v2/` to distinguish from legacy OSNet output |
| `BODY_CROP_PADDING` | `0.03` | Reduced from 5% to 3% — less context bleed at small player bboxes |
| `BBOX_MIN_ASPECT_WH` | `0.25` | New: minimum w/h ratio to reject horizontal torso/limb blobs |
| `BBOX_MAX_ASPECT_WH` | `0.65` | New: maximum w/h ratio to reject crops too wide for a standing player |
| `BBOX_MIN_HEIGHT_FRAC` | `0.10` | New: minimum bbox height as fraction of frame height (~108px at 1080p) |

CLIP normalization uses different constants from ImageNet (documented inline):

```python
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]
```

---

#### 6B — Ported functions (from `extract_body_embeddings.py`)

| Function | Change |
|---|---|
| `select_candidate_frames()` | Ported unchanged — temporal spread + isolation filtering |
| `bbox_iou()` | Ported unchanged — standard IOU |
| `build_frame_to_candidates()` | Ported unchanged — IOU isolation filter (>10% = skip) |
| `compute_weighted_embedding()` | Ported unchanged — area-weighted mean, L2-normalized |
| `extract_padded_crop()` | Ported + modified: padding reduced 5% → 3% (`BODY_CROP_PADDING`) |
| `is_valid_bbox()` | Ported + modified: added w/h aspect ratio filter + minimum height fraction check |

---

#### 6C — New CLIP-specific functions

**`build_clip_model(device)`** — Loads CLIP ViT-B/16 via `import clip` (openai-clip package). Returns `(model, preprocess)`. Model set to `.eval()`.

**`preprocess_crop_clip(crop)`** — Replaces OSNet's `preprocess_crop()`. Key differences:
- Resize: 128×256 (OSNet) → **224×224** (CLIP ViT-B/16 requirement)
- Color order: BGR→RGB (same)
- Normalization: **CLIP constants** instead of ImageNet constants
- Returns `(3, 224, 224)` float32 NumPy array (CHW), not a `torch.Tensor` — batching deferred to `extract_clip_batch()` for memory efficiency

**`extract_clip_batch(tensors, model, device)`** — Replaces OSNet's `extract_batch()`. Key differences:
- Uses `model.encode_image(batch)` (CLIP API) instead of forward pass
- Casts to float32 immediately (CLIP ViT-B/16 returns float16 on CUDA by default)
- L2-normalizes inside `torch.no_grad()` via `F.normalize`
- Returns `(N, 512)` NumPy array

**`_extract_crop_task(args)`** — Updated to accept `(frame, c, frame_h)` tuple (new `frame_h` param for `is_valid_bbox()` height-fraction check). Calls updated `is_valid_bbox()` with `frame_h` argument.

---

#### 6D — Pipeline structure

```
main()
  ├── Load players.parquet
  ├── Optional: merge isolation scores
  ├── build_frame_to_candidates()  → frame→[(track_id, bbox)] map
  ├── Phase 1: sequential video decode + parallel crop extraction
  │     ThreadPoolExecutor(_extract_crop_task) → pending: List[dict]
  ├── Phase 2: CLIP ViT-B/16 inference in BODY_BATCH_SIZE=256 batches
  │     preprocess_crop_clip() + extract_clip_batch()
  └── Aggregate: area-weighted mean per track → write parquet
```

Output schema: `track_id | embedding (list[float] ×512) | n_crops | mean_area`

---

### `src/extract_body_embeddings.py` *(DELETED)*

File removed from the repository (`git rm -f`). All reusable functions were ported to `extract_clip_body_embeddings.py` (see 6B above) before deletion. OSNet / torchreid is no longer a dependency.

**Why deleted (not just deprecated):** Keeping dead code creates confusion during refactors and inflates the dependency surface (torchreid is a heavy install). Git history preserves the full original implementation.

---

### `src/extract_color_fingerprints.py` *(DELETED)*

File removed from the repository (`git rm -f`). No functions were ported — the 48-dim HS histogram approach is fully superseded.

**Why deleted:** The 48-dim HS histogram cannot distinguish players in similar-colored casual clothing. CLIP's 512-dim visual embedding captures texture, pattern, and spatial layout jointly. There is no salvageable logic in this file.

---

### Verification Checklist

- [ ] Install CLIP: `pip install git+https://github.com/openai/CLIP.git`
- [ ] Run `python -m src.extract_clip_body_embeddings` on existing data
- [ ] Verify output parquet has columns: `track_id, embedding, n_crops, mean_area`
- [ ] Verify embedding dimension is 512 (`len(df.iloc[0]["embedding"]) == 512`)
- [ ] Check track coverage vs total tracks (should be close to OSNet coverage minus bbox-rejected crops)
- [ ] Compute same-player CLIP cosine similarity: target > 0.78
- [ ] Compute different-player (different clothing) CLIP cosine similarity: target < 0.70
- [ ] Critical: same-team similar-clothing cosine range (calibrates Phase 5 thresholds)
- [ ] Confirm bbox aspect filter is working: log rejected vs accepted crop counts
- [x] Confirm no active files import `extract_body_embeddings` or `extract_color_fingerprints` (grep clean ✅)
- [x] Both deprecated files deleted with `git rm -f` ✅

---

## Phase 4 — Keypoint-Guided Face Extraction Redesign

**Date:** 2026-06-10
**Status:** ✅ Complete
**Files Modified:** 1 (`src/extract_track_face_embeddings_fast.py`)

---

### `src/extract_track_face_embeddings_fast.py`

#### 7A — Removed `HEAD_FRACS` constant (Phase 4 replaces fixed-fraction cropping)

```diff
- HEAD_FRACS = [0.25, 0.45, 0.60]
```

**Why:** `HEAD_FRACS` was a heuristic guessing where the head might be (top 25 / 45 / 60% of bbox). This produced redundant crops, many landing on shoulders/torso, and forced InsightFace to search the whole region. Replaced by YOLO11-Pose keypoints which localize the head directly.

---

#### 7B — Updated env-var defaults

| Variable | Old Default | New Default | Reason |
|---|---|---|---|
| `TOP_K_FRAMES_PER_TRACK` | `80` | `30` | Keypoint gating + stability scoring already selects the best candidates; 80 was excessive |
| `MAX_EMB_PER_TRACK` | `8` | `20` | Soft memory cap (not a quality cutoff). Phase 5 uses quality-weighted aggregation, so more embeddings = better statistics |
| `FACE_CANDIDATE_TEMPORAL_BINS` | `4` | `5` | Finer temporal spread across longer tracks (median 831 frames) |

---

#### 7C — New env vars: quality tiers + keypoint path

```python
# Phase 4: Quality tiers
FACE_MIN_FACE_SIZE_LOOSE = int(os.getenv("FACE_MIN_FACE_SIZE_LOOSE", "18"))
FACE_BLUR_LOOSE = float(os.getenv("FACE_BLUR_LOOSE", "25.0"))
FACE_DET_SCORE_LOOSE = float(os.getenv("FACE_DET_SCORE_LOOSE", "0.45"))
FACE_YAW_LOOSE = float(os.getenv("FACE_YAW_LOOSE", "50.0"))
FACE_PITCH_LOOSE = float(os.getenv("FACE_PITCH_LOOSE", "40.0"))
MAX_LOOSE_PER_TRACK = int(os.getenv("MAX_LOOSE_PER_TRACK", "2"))

# Phase 4: Keypoint-guided face crops
PLAYER_KEYPOINTS_PATH = os.getenv(
    "PLAYER_KEYPOINTS_PATH",
    f"data/experiments/{MATCH_ID}/player_keypoints_{MATCH_ID}.parquet",
)
```

---

#### 7D — New function: `norm_crop_lanczos()`

```python
def norm_crop_lanczos(img, landmark, image_size=112) -> Optional[np.ndarray]:
```

Replaces InsightFace's `norm_crop()` (which uses `cv2.INTER_LINEAR`) with `cv2.INTER_LANCZOS4`.

**Why Lanczos matters:** At 18px face → 112px target, bilinear interpolation creates featureless blobs that make AdaFace embeddings drift to the center of latent space, causing false matches. Lanczos preserves high-frequency edge gradients, enabling meaningful embeddings even from small faces.

Uses the standard ArcFace 5-point template. Accepts 5-point or 68-point landmarks (converts 68→5 via standard indices). Returns `None` on failure (handled gracefully by caller).

---

#### 7E — New function: `center_crop_fallback()`

```python
def center_crop_fallback(frame, cx, cy, half_box, target_size=112) -> Optional[np.ndarray]:
```

**Loose-tier fallback** for when InsightFace landmark regression fails (common at 18px face size). Uses YOLO keypoint centroid `(cx, cy)` directly, clips to frame bounds, applies Lanczos resize to 112×112. Returns `None` if crop is degenerate (< 5px on either axis).

---

#### 7F — New function: `compute_quality_weight()`

```python
def compute_quality_weight(det_score, blur_score, yaw) -> float:
    blur_factor = min(blur_score, 200.0) / 200.0
    yaw_factor = max(0.0, 1.0 - abs(yaw) / 35.0)
    return float(det_score * blur_factor * yaw_factor)
```

Produces a per-embedding weight in `[0.0, 1.0]`. Phase 5 merge uses `quality_weight` for weighted face votes, so high-confidence frontal sharp faces dominate over marginal crops.

---

#### 7G — Updated `_detect_one_crop()`: Lanczos + quality_tier output

```diff
- aligned_112 = norm_crop(crop, landmark=f.kps)
- return {"aligned": aligned_112, ..., "head_frac": float(frac)}
+ # Try landmark-based alignment with Lanczos
+ aligned_112 = None
+ quality_tier = "strict"
+ try:
+     aligned_112 = norm_crop_lanczos(crop, landmark=f.kps)
+ except Exception:
+     pass
+
+ if aligned_112 is None:
+     # Landmark regression failed — try center-crop fallback (loose tier)
+     if min(fw, fh) >= FACE_MIN_FACE_SIZE_LOOSE:
+         aligned_112 = center_crop_fallback(crop, face_cx, face_cy, face_half)
+         quality_tier = "loose"
+
+ if aligned_112 is None:
+     return None
+
+ return {
+     "aligned": aligned_112, ...,
+     "quality_tier": quality_tier,
+     "quality_weight": compute_quality_weight(det_score, blur, yaw),
+ }
```

---

#### 7H — Redesigned `build_candidates()`: composite frame scoring

**Old:** sort by `bbox_h` only — picks tallest player bbox per bin.
**New:** `frame_score = bbox_h × stability_weight` where `stability_weight = 1 / (1 + velocity_smooth)`.

`velocity_smooth` is a 3-frame rolling mean of Euclidean cx/cy displacement. Stable (paused) players get weight ≈ 1.0; sprinting players get lower weight, reducing motion-blur frames from the candidate pool.

Signature updated to `build_candidates(df, kp_df=None)` — `kp_df` reserved for future keypoint-score weighting.

---

#### 7I — New helper: `_load_track_keypoints()`

```python
def _load_track_keypoints(kp_path: str) -> dict:
```

Loads `player_keypoints_{MATCH_ID}.parquet` (written by Phase 2 `track_boxmot.py`) into a `{(frame_id, track_id): kp_list}` dict for O(1) lookup in the extraction loop. Gracefully returns an empty dict if the file doesn't exist, falling back to full-bbox crops.

---

#### 7J — Redesigned inner loop: keypoint-guided crops replace `HEAD_FRACS`

**Old (both `main()` and `main_batched()`):**
```python
for frac in HEAD_FRACS:   # [0.25, 0.45, 0.60]
    y2h = min(H, y1 + int(frac * bh))
    crop = frame[y1:y2h, x1:x2].copy()
    tasks.append((crop, track_id, frame_idx, frac))
```

**New:**
```python
kp_data = track_keypoints.get((frame_idx, track_id))
if kp_data is not None:
    kps = parse_keypoints(kp_data)
    if not is_facing_camera(kps, min_conf=0.4):
        continue  # facing away — zero-cost reject

    head_center = estimate_head_center(kps, min_conf=0.4)
    if head_center is not None:
        cx, cy = head_center
        half_box = estimate_head_radius(kps, bh)
        hx1 = max(0, int(cx - half_box * 1.5))  # wider margin for InsightFace
        hy1 = max(0, int(cy - half_box * 1.5))
        hx2 = min(W, int(cx + half_box * 1.5))
        hy2 = min(H, int(cy + half_box * 1.5))
        head_crop = frame[hy1:hy2, hx1:hx2].copy()
        if head_crop.size > 0:
            tasks.append((head_crop, track_id, frame_idx, 0.0))  # frac=0.0 = keypoint-guided
            continue

# Fallback: full bbox (no HEAD_FRACS)
full_crop = frame[y1:y2, x1:x2].copy()
if full_crop.size > 0:
    tasks.append((full_crop, track_id, frame_idx, 1.0))  # frac=1.0 = full bbox fallback
```

`frac=0.0` sentinel marks keypoint-guided crops; `frac=1.0` marks full-bbox fallback. No more 3× redundant crops per player per frame.

---

#### 7K — New helper: `_run_loose_pass()` (sequential mode)

After the main extraction loop in `main()`, identifies tracks with zero strict-tier embeddings and re-reads the video for their top-3 frames (by `bbox_h`). Applies the same keypoint-guided crop logic with relaxed thresholds. Caps at `MAX_LOOSE_PER_TRACK=2` embeddings per track. All output rows forced to `quality_tier="loose"` and `quality_weight *= 0.5` (half-weight vs strict tier).

In `main_batched()`, the loose pass runs before Phase 2 GPU batch, appending to `pending_loose`. Both `pending` and `pending_loose` are batched together through AdaFace (single GPU sweep), then split by `item in pending_loose` when writing rows.

---

#### 7L — Output parquet: new columns `quality_tier` and `quality_weight`

`rows.append()` in both `main()` and `main_batched()` updated:

```diff
  rows.append({
      ...
      "head_frac": result["head_frac"],
+     "quality_tier": result.get("quality_tier", "strict"),
+     "quality_weight": result.get("quality_weight", 1.0),
  })
```

**`quality_tier`**: `"strict"` (≥30px, landmark-aligned with Lanczos) | `"loose"` (18–30px, center-crop fallback or from loose pass)
**`quality_weight`**: float in `[0.0, 0.5]` for loose, `[0.0, 1.0]` for strict. Phase 5 merge uses this for weighted face votes.

---

#### 7M — Summary prints updated

Both `main()` and `main_batched()` now print `quality_tier` value counts after writing parquet:

```python
if "quality_tier" in out.columns:
    print("[INFO] quality_tier distribution:")
    print(out["quality_tier"].value_counts())
```

---

### Architecture Decision Record: Why `is_loose_item` via identity (`item in pending_loose`)

In `main_batched()`, the loose/strict distinction after GPU batching uses `item in pending_loose` (Python object identity, O(1) since the list contains the same dict objects). This avoids an extra column in `pending` and correctly handles the edge case where a loose crop happens to have the same numerical values as a strict crop.

---

### Verification Checklist

- [ ] Verify `HEAD_FRACS` constant is absent from file
- [ ] Run extraction on test data — verify output parquet has new columns: `quality_tier`, `quality_weight`
- [ ] Check quality_tier distribution: what fraction strict vs loose?
- [ ] Verify norm_crop_lanczos produces 112×112 crops (same size as original norm_crop)
- [ ] Verify center_crop_fallback produces 112×112 crops
- [ ] Verify facing-away filtering works: tracks where player never faces camera should have zero embeddings
- [ ] Check: tracks with only loose-tier embeddings — are they distant/small players? (expected)
- [ ] Verify MAX_EMB_PER_TRACK=20 doesn't cause memory issues (pending list on CPU)
- [ ] Performance: compare embedding extraction time before vs after (should be faster: 1 crop/player/frame vs 3)
- [ ] Verify `quality_weight` column is float (not int or bool)
- [ ] Confirm `skimage` is importable (`pip show scikit-image`)
- [ ] Confirm `PLAYER_KEYPOINTS_PATH` default resolves to Phase 2 output path

---

## Phase 5 — Merge Pipeline Overhaul

**Date:** 2026-06-10
**Status:** ✅ Complete
**Files Modified:** 1 (`src/merge_tracks.py` — full rewrite, 998 → 1,040 lines)

---

### Summary of Removed Components

| Component | Why Removed |
|---|---|
| `color_sim()` / color fingerprints | 48-dim HS histogram not discriminative for casual clothing |
| `compute_track_height()` / `height_compatible()` / height gate | Similar-height players + varying depth + no calibration = unreliable |
| `_load_osnet_embeddings()` / OSNet debug logging | Replaced by CLIP (Phase 3); was debug-only |
| Step C `gap_fill` | Produced zero assignments in practice; replaced by `anchor_based_body_assign()` |
| Transitive player blocks (Stage 4 in old `build_negative_graph()`) | Propagates errors — one wrong face vote poisons all co-temporal tracks |
| `_load_color_fingerprints()` | Dead after `color_sim()` removal |
| `COLOR_FINGERPRINTS_PATH`, `Y_HORIZON`, `HEIGHT_TOLERANCE` | Dead env vars |
| `GAP_BRIDGE_MAX_SEC`, `GAP_BRIDGE_COLOR_SIM`, `MAX_PIXELS_PER_FRAME` | Dead env vars (gap_fill removed) |

---

### `src/merge_tracks.py`

#### P5-1 — Updated module docstring

Rewritten to reflect the new 5-stage pipeline (v2):

```diff
- merge_tracks.py — 5-stage identity merge pipeline.
- Stages:
-   1. Prune ghost/static tracks
-   2. Compute per-track signals (face votes, height, color fingerprints)
-   3. Build negative identity graph (hard constraints)
-   4. Resolve players (face-anchored LIP + gap-fill + Hungarian)
-   5. Temporal smooth (track-level no-op; smoothing is renderer-side)
-
- OSNet embeddings are loaded for debug logging ONLY — they do not appear
- in any merge decision, cost matrix, or assignment score.
+ merge_tracks.py — 5-stage identity merge pipeline (v2).
+
+ Stages:
+   1. Prune ghost/static tracks (+ bbox aspect filter)
+   2. Face vote assignment (quality-tier weighted)
+   3. Anchor-based body similarity (CLIP body embeddings)
+   4. Hungarian for remaining (50% face + 50% CLIP body similarity)
+   5. Post-merge validation metrics
```

---

#### P5-2 — Env var cleanup

**Removed:**
```python
- Y_HORIZON = int(os.getenv("Y_HORIZON", "350"))
- COLOR_FINGERPRINTS_PATH = os.getenv(...)
- HEIGHT_TOLERANCE = float(os.getenv("HEIGHT_TOLERANCE", "0.25"))
- GAP_BRIDGE_MAX_SEC = float(os.getenv("GAP_BRIDGE_MAX_SEC", "2.0"))
- GAP_BRIDGE_COLOR_SIM = float(os.getenv("GAP_BRIDGE_COLOR_SIM", "0.60"))
- MAX_PIXELS_PER_FRAME = float(os.getenv("MAX_PIXELS_PER_FRAME", "12.0"))
- BODY_EMBEDDING_AGG_PATH = os.getenv(...)   # OSNet path
```

**Renamed:**
```python
- BODY_EMBEDDING_AGG_PATH = os.getenv("BODY_EMBEDDING_AGG_PATH", ...)
+ CLIP_BODY_EMBEDDINGS_PATH = os.getenv(
+     "CLIP_BODY_EMBEDDINGS_PATH",
+     os.path.join(_DATA_DIR, f"clip_body_embeddings_{MATCH_ID}.parquet"),
+ )
```

**Added:**
```python
+ BODY_SIM_THRESHOLD = float(os.getenv("BODY_SIM_THRESHOLD", "0.78"))
+ GALLERY_CROSS_MATCH_MIN_RATIO = float(os.getenv("GALLERY_CROSS_MATCH_MIN_RATIO", "0.70"))
```

**Updated:**
```python
- FACE_VOTE_MIN_COUNT = int(os.getenv("FACE_VOTE_MIN_COUNT", "2"))
+ FACE_VOTE_MIN_COUNT = int(os.getenv("FACE_VOTE_MIN_COUNT", "3"))  # raised from 2 → 3
```

---

#### P5-3 — `DebugLogger.FIELDS` updated

```diff
  FIELDS = [
      "stage", "track_a", "track_b", "player_id", "accepted", "reason",
-     "color_sim", "height_diff", "face_votes", "osnet_sim",
+     "clip_sim", "face_votes",
  ]
```

`color_sim`, `height_diff`, and `osnet_sim` removed. `clip_sim` added.

---

#### P5-4 — `compute_face_votes()` rewritten with quality tier weights

```diff
- def compute_face_votes(
-     face_embs_per_track: Dict[int, List[np.ndarray]],
-     gallery: Dict[int, np.ndarray],
-     min_score: float = 0.35,
-     min_margin: float = 0.03,
- ) -> Dict[int, Dict[int, int]]:
+ def compute_face_votes(
+     face_embs_per_track: Dict[int, List[np.ndarray]],
+     gallery: Dict[int, np.ndarray],
+     quality_tiers: Optional[Dict[int, List[str]]] = None,
+     min_score: float = 0.45,
+     min_margin: float = 0.08,
+ ) -> Dict[int, Dict[int, float]]:
```

- `gallery_mat @ emb` vectorised dot product replaces per-player Python loop
- Strict-tier embeddings count as `1.0` votes; loose-tier as `0.5`
- Returns `Dict[int, Dict[int, float]]` (was `int` counts, now `float` weights)

---

#### P5-5 — `get_face_assignment()` updated for float votes

```diff
- def get_face_assignment(tally: Dict[int, int], min_ratio=0.55, min_votes: int = 2)
+ def get_face_assignment(tally: Dict[int, float], min_ratio=0.55, min_votes: float = 3.0)
```

`min_votes` is now `float` to handle 0.5-weighted loose-tier votes correctly.

---

#### P5-6 — Deleted dead functions

Removed entirely (no replacement, no porting):
- `compute_track_height()` (perspective-corrected bbox height)
- `height_compatible()` (height mismatch gate)
- `color_sim()` (48-dim zone-weighted histogram intersection)
- `_load_osnet_embeddings()` (OSNet debug loader)
- `_load_color_fingerprints()` (48-dim HS fingerprint loader)

---

#### P5-7 — `_load_clip_body_embeddings()` added

```python
def _load_clip_body_embeddings(path: str) -> Dict[int, np.ndarray]:
    """Load CLIP ViT-B/16 body embeddings (512-dim, L2-normalized)."""
```

Replaces `_load_osnet_embeddings()`. Loads Phase 3 output (`clip_body_embeddings_{MATCH_ID}.parquet`). Re-normalizes on load as a safety guard.

---

#### P5-8 — `_load_face_embeddings()` now returns quality tiers

```diff
- def _load_face_embeddings(path: str) -> Dict[int, List[np.ndarray]]:
+ def _load_face_embeddings(path: str) -> Tuple[Dict[int, List[np.ndarray]], Dict[int, List[str]]]:
+     """Returns (embs, tiers) — tiers: {track_id: ["strict"/"loose", ...]}"""
```

Reads the Phase 4 `quality_tier` column; defaults to `"strict"` if column absent (backward compatible).

---

#### P5-9 — `build_negative_graph()` simplified

```diff
- def build_negative_graph(
-     canonical_tracks, height_estimates, face_votes, debug,
-     height_tolerance=0.25,
- ) -> NegativeGraph:
+ def build_negative_graph(
+     canonical_tracks, face_votes, debug,
+ ) -> NegativeGraph:
```

**Removed constraints:**
- Stage 2: Height mismatch check (entire block deleted)
- Stage 4: Transitive player blocks (entire block deleted)

**Updated constraint:**
- Gallery cross-match threshold raised from `0.50` → `0.70` (`GALLERY_CROSS_MATCH_MIN_RATIO`)

**Why no transitive blocks:** They propagated errors. A single wrong face vote blocked correct assignments for all co-temporal tracks. The new anchor body similarity (P5-10) handles the same use-case more robustly.

---

#### P5-10 — `anchor_based_body_assign()` added (new Step C)

```python
def anchor_based_body_assign(
    canonical_tracks, face_result, clip_body_embs,
    neg_graph, merged_intervals, all_player_ids,
    body_sim_threshold=0.78, max_iterations=5, debug=None,
) -> Dict[int, Tuple[int, str]]:
```

Replaces the old gap-fill step. Iterative prototype-based assignment:
1. Build per-player CLIP body prototype (mean of currently-assigned embeddings)
2. For each unassigned track: check temporal overlap, then CLIP cosine similarity
3. Assign if similarity ≥ `BODY_SIM_THRESHOLD` (0.78); update prototype
4. Repeat up to `max_iterations=5` until convergence

`assignment_source = "body_sim"` for all assignments produced here.

---

#### P5-11 — `resolve_players()` redesigned

```diff
- def resolve_players(
-     canonical_tracks, face_votes, color_fps, height_estimates,
-     neg_graph, all_player_ids,
-     gap_bridge_max_frames=50, color_sim_threshold=0.60, debug=None,
- )
+ def resolve_players(
+     canonical_tracks, face_votes, clip_body_embs,
+     neg_graph, all_player_ids, debug=None,
+ )
```

**Removed:**
- Step C (gap_fill loop, ~87 lines including velocity gate and color gate)
- `height_compatible()` checks in Hungarian
- `player_color_fps` rebuild in Hungarian
- `player_heights` rebuild in Hungarian

**Added:**
- Step C: `anchor_based_body_assign()` call
- CLIP body prototype rebuild in Hungarian

**Hungarian cost formula updated:**
```diff
- combined = 0.3 * face_score + 0.7 * c_score  # c_score = color_sim()
+ combined = 0.5 * face_score + 0.5 * clip_score  # clip_score = CLIP cosine
```

---

#### P5-12 — Static track threshold tightened (goalkeeper protection)

```diff
-             if cx_std < 15 and cy_std < 15:
+             if cx_std < 5 and cy_std < 5:
```

A real goalkeeper has sufficient positioning movement (saves, repositioning) to push `cx_std` above 5px over the track's full lifetime. Genuine static artifacts (camera reflections, scoreboard detections) stay below 5px. This threshold replaces the planned MOG2 approach — zero additional computation cost.

---

#### P5-13 — `is_full_body_bbox()` added to `prune_tracks()`

```python
def is_full_body_bbox(x1, y1, x2, y2, frame_h, frame_w,
                      min_aspect=0.20, max_aspect=0.70,
                      min_height_frac=0.10) -> bool:
```

Added bbox aspect ratio check on median bbox inside `prune_tracks()`. Rejects partial crops (hands, torsos, half-bodies) where the w/h ratio falls outside the valid player range. Widened slightly from the plan's `0.25–0.65` to `0.20–0.70` to accommodate crouching GK and players at frame borders.

---

#### P5-14 — `compute_merge_metrics()` added (Stage 5)

```python
def compute_merge_metrics(
    assignments, canonical_tracks, clip_body_embs, players_df,
    n_players_expected=N_PLAYERS,
) -> dict:
```

Logs to stdout (via both `print()` and `log.info()`):
- `Coverage: X.X% of frames assigned (n / total)`
- `Conflict rate: N violations (target: 0)`
- `Players assigned: N / expected`
- `Body sim count (body_sim): N`
- `Face vote count (face_vote): N`
- `Hungarian count (hungarian): N`
- `Unassigned count: N`
- `Source distribution: {...}`

Flags suspect players where mean intra-player CLIP similarity < 0.70.

---

#### P5-15 — `main()` overhauled

Removed calls:
- `_load_osnet_embeddings()` (+ the 17-line OSNet debug pairwise logging block)
- `_load_color_fingerprints()`
- `compute_track_height()` loop
- `build_negative_graph(height_estimates=..., height_tolerance=...)`
- `resolve_players(color_fps=..., height_estimates=..., gap_bridge_max_frames=..., color_sim_threshold=...)`

Added calls:
- `_load_clip_body_embeddings(CLIP_BODY_EMBEDDINGS_PATH)`
- `_load_face_embeddings()` now unpacks `(face_embs_per_track, quality_tiers)`
- `compute_face_votes(..., quality_tiers=quality_tiers, ...)`
- `compute_merge_metrics(...)` after `resolve_players()`

Added post-write sanity check:
```python
allowed_sources = {"face_vote", "body_sim", "hungarian", "unassigned"}
disallowed = set(source_counts.keys()) - allowed_sources
if disallowed:
    log.error("FATAL: disallowed assignment_source values found: %s", disallowed)
```

---

### Verification Checklist

- [ ] Run full pipeline: detect → track → CLIP body → face extract → merge
- [ ] Post-merge metrics:
  - [ ] Coverage > 70% (fraction of frames assigned)
  - [ ] Conflict rate = 0 (no temporal overlap violations)
  - [ ] Prototype quality ≥ 0.70 for all assigned players (flag suspects)
- [ ] Source distribution: compare face_vote vs body_sim vs hungarian vs unassigned
  - [ ] body_sim should contribute meaningful assignments (10–30% of total)
  - [ ] `gap_fill` must NOT appear (function removed)
- [ ] Grep for removed components — zero references expected:
  - [x] `color_sim`, `color_fps`, `color_fingerprints` — ✅ 0 hits
  - [x] `height_compatible`, `compute_track_height`, `height_estimates` — ✅ 0 hits
  - [x] `_load_osnet_embeddings`, `osnet_embeddings` — ✅ 0 hits
  - [x] `gap_fill`, `GAP_BRIDGE`, `MAX_PIXELS_PER_FRAME` — ✅ 0 hits
  - [x] `transitive_player_block`, `Y_HORIZON`, `HEIGHT_TOLERANCE` — ✅ 0 hits
- [ ] Verify debug CSV has `clip_sim` column; no `color_sim`/`height_diff`/`osnet_sim`
- [x] Verify gallery cross-match uses 0.70 threshold (`GALLERY_CROSS_MATCH_MIN_RATIO`) — ✅
- [x] Verify `FACE_VOTE_MIN_COUNT=3` — ✅
- [x] Verify Hungarian uses `0.5 * face + 0.5 * clip` — ✅
- [x] Verify `cx_std < 5 and cy_std < 5` (was 15) — ✅
- [x] Verify `assignment_source` values exactly: `face_vote`, `body_sim`, `hungarian`, `unassigned` — ✅
- [x] Verify disallowed-source guard in `main()` — ✅

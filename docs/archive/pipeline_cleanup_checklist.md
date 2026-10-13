# Football Vision — Pipeline Cleanup Checklist

All dead env vars, unused functions, wrong defaults, dead imports, and dead counters
per file. Annotated with exact line numbers where relevant.

---

## 1. `merge_tracks.py`

### ENV VARS — REMOVE ENTIRELY

| Variable | Line | Reason |
|---|---|---|
| `COLOR_FINGERPRINTS_PATH` | 63–66 | Color fingerprints retired |
| `HEIGHT_TOLERANCE` | 85 | Height mismatch gate removed from neg graph |
| `GAP_BRIDGE_MAX_SEC` | 92 | Gap fill logic replaced by anchor-based body sim |
| `GAP_BRIDGE_COLOR_SIM` | 93 | Color sim removed entirely |
| `Y_HORIZON` | 43 | Only used in `compute_track_height()`, which is removed |

### ENV VARS — RENAME

| Old | New | Reason |
|---|---|---|
| `BODY_EMBEDDING_AGG_PATH` | `CLIP_BODY_EMBEDDINGS_PATH` | Now points to CLIP embeddings, not OSNet |

### ENV VARS — UPDATE DEFAULTS

| Variable | Old Default | New Default | Reason |
|---|---|---|---|
| `FACE_VOTE_MIN_COUNT` | 2 | 3 | With super-track pooling you have more embeddings per chain |

### ENV VARS — ADD NEW

```
CLIP_CHAIN_THRESHOLD     = float(os.getenv("CLIP_CHAIN_THRESHOLD", "0.82"))
BODY_SIM_THRESHOLD       = float(os.getenv("BODY_SIM_THRESHOLD", "0.78"))
CHAIN_GAP_MAX_SEC        = float(os.getenv("CHAIN_GAP_MAX_SEC", "3.0"))
```

### FUNCTIONS — REMOVE ENTIRELY

| Function | Lines | Reason |
|---|---|---|
| `compute_track_height()` | 214–225 | Only used in height mismatch gate, which is removed |
| `height_compatible()` | 228–239 | Height mismatch gate removed |
| `color_sim()` | 242–261 | Color fingerprints retired |
| `_load_osnet_embeddings()` | 693–710 | OSNet debug logging removed; replaced by CLIP loader |
| `_load_color_fingerprints()` | 749–761 | Color fingerprints retired |

### FUNCTIONS — MODIFY

**`build_negative_graph()`**
- Remove `height_tolerance` parameter and all `height_compatible()` calls (Stage 2 in the function)
- Remove the entire transitive player blocks block (Stage 4, lines 358–376) — propagates errors, removed from design
- Remove `height_estimates` parameter (no longer used)
- Keep: temporal overlap check (lines 312–327) and gallery cross-match (lines 345–355)
- Gallery cross-match gate: only block when face vote ratio ≥ 0.70, not 0.50

**`resolve_players()`**
- Remove `color_fps` parameter
- Remove `color_sim_threshold` parameter
- Remove `c_score` computation and all `color_sim()` calls
- Remove `player_color_fps` dict rebuild inside Hungarian loop
- Add `clip_body_embs` parameter (Dict[int, np.ndarray])
- Replace 70% color weight with 50% CLIP body similarity weight
- New cost: `combined = 0.5 * face_score + 0.5 * clip_score`
- Remove Step C (gap_fill) — replaced by new `anchor_based_body_assign()` stage

**`DebugLogger.FIELDS`**
- Remove `osnet_sim` field (line 121)
- Add `clip_sim` field in its place

**`main()`**
- Remove `_load_color_fingerprints()` call and all `color_fps` usage
- Remove `_load_osnet_embeddings()` call and all `osnet_embeddings` usage
- Remove `compute_track_height()` loop (lines 902–905)
- Remove OSNet pairwise debug logging block (lines 908–922)
- Replace with `_load_clip_body_embeddings()` call
- Add `build_super_tracks()` call after pruning (new Stage 2)
- Add `anchor_based_body_assign()` call after face votes (new Stage 4)

### NEW FUNCTIONS TO ADD

```
_load_clip_body_embeddings(path: str) -> Dict[int, np.ndarray]
    # Same structure as _load_osnet_embeddings but reads CLIP body parquet

build_super_tracks(
    canonical_tracks: Dict[int, dict],
    clip_body_embs: Dict[int, np.ndarray],
    fps: float,
    chain_gap_max_sec: float,
    clip_threshold: float,
    max_pixels_per_frame: float,
) -> Dict[int, int]
    # Returns {raw_track_id: super_track_id}
    # Groups temporally adjacent, velocity-gated, CLIP-similar raw tracks

anchor_based_body_assign(
    super_track_canonical: Dict[int, dict],
    face_result: Dict[int, Tuple[int, str]],
    clip_body_embs: Dict[int, np.ndarray],   # keyed by super_track_id
    neg_graph: NegativeGraph,
    all_player_ids: List[int],
    body_sim_threshold: float,
    max_pixels_per_frame: float,
    max_iterations: int = 5,
) -> Dict[int, Tuple[int, str]]
    # Iteratively assigns unanchored super-tracks using CLIP similarity
    # to player prototypes built from face-confirmed super-tracks
    # Returns additional assignments, source = "body_sim"
```

### DOCSTRING — UPDATE

The module docstring (lines 1–16) describes the old 5-stage pipeline and mentions OSNet.
Update to describe the new stages: prune → super-track chain → face vote → anchor body → Hungarian.

---

## 2. `extract_track_face_embeddings_fast.py`

### ENV VARS — UPDATE DEFAULTS (wrong values for this domain)

| Variable | Old Default | New Default | Reason |
|---|---|---|---|
| `TOP_K_FRAMES_PER_TRACK` | 80 | 30 | With isolation+stability scoring, 30 well-selected frames beat 80 random ones |
| `FACE_CANDIDATE_TEMPORAL_BINS` | 4 | 5 | Match new 5-bin selection strategy |
| `FACE_MIN_DET_SCORE` | 0.40 | 0.55 | Stricter quality for query crops; gallery can stay at 0.35 |
| `FACE_MIN_FACE_SIZE` | 30 | 40 | Sub-40px faces embed unreliably at panoramic distances |
| `FACE_MIN_BLUR_SCORE` | 15.0 | 50.0 | 15.0 lets through dark noisy crops; real faces clear 50 easily |
| `FACE_MAX_YAW` | 45.0 | 35.0 | Side profiles still leak at 40–45°; tighten to 35° |

### ENV VARS — ADD NEW

```
FACE_MAX_PITCH             = float(os.getenv("FACE_MAX_PITCH", "30.0"))
FACE_CROP_AREA_RATIO_MAX   = float(os.getenv("FACE_CROP_AREA_RATIO_MAX", "0.65"))
FACE_BLUR_LOOSE            = float(os.getenv("FACE_BLUR_LOOSE", "25.0"))
FACE_DET_SCORE_LOOSE       = float(os.getenv("FACE_DET_SCORE_LOOSE", "0.45"))
FACE_YAW_LOOSE             = float(os.getenv("FACE_YAW_LOOSE", "50.0"))
```

### FUNCTIONS / LOGIC — REMOVE OR REPLACE

**`HEAD_FRACS = [0.25, 0.45, 0.60]` (line 24)**
Remove. The detect-first approach (run InsightFace on full bbox, fall back to top 40% / top 55% only if detection fails) replaces this. The fixed-fraction loop in `main()` and `main_batched()` that iterates over HEAD_FRACS also goes away.

**`_detect_one_crop_det_only()` (lines 184–186)**
Dead alias — it is literally just `return _detect_one_crop(args)` with no changes. The batched path already calls `_detect_one_crop` directly in some paths. Remove this alias. Reference `_detect_one_crop` directly everywhere.

**`MAX_EMB_PER_TRACK = 8` counter logic in `main()` and `main_batched()`**
The `got_per_track[tid] >= MAX_EMB_PER_TRACK` early-exit (lines 309, 340, 453, 484) stops collecting after 8 embeddings in arrival order — which means the first 8 crops regardless of quality. Replace with quality-weighted aggregation: collect all embeddings that pass gates, then compute a quality-weighted mean at write time. Keep `MAX_EMB_PER_TRACK` as a soft cap (e.g., 20) only to prevent runaway memory on very long tracks, not as a first-N cutoff.

**`build_candidates()` (lines 199–244)**
Current logic: sort by `bbox_h`, split into temporal bins, take top-K per bin.
Replace with: add `isolation_weight` (IOU < 0.05 with neighbors = 1.0, else 0.0) and `stability_weight` (1 / (1 + rolling velocity)) columns; compute `frame_score = bbox_h * isolation_weight * stability_weight`; sort by `frame_score` descending within each bin. Eliminates occluded and motion-blurred frame candidates without any model inference.

### BUG FIXES — MUST APPLY

**Bug A — yaw=None silent passthrough in `_detect_one_crop()` (lines 167–171):**
```python
# CURRENT (WRONG):
yaw = 0.0
if hasattr(f, "pose") and f.pose is not None:
    yaw = float(f.pose[1])
if abs(yaw) > FACE_MAX_YAW:
    return None

# FIXED:
if not (hasattr(f, "pose") and f.pose is not None):
    return None  # no pose = untrustworthy crop, reject
yaw = float(f.pose[1])
pitch = float(f.pose[0])
if abs(yaw) > FACE_MAX_YAW or abs(pitch) > FACE_MAX_PITCH:
    return None
```
Same fix applies to `extract_best_face()` in `face_embedder.py` for both `InsightFaceEmbedder` and `AdaFaceEmbedder`.

**Bug B — body false-fire gate missing.**
After getting the face bbox from InsightFace, add:
```python
face_area = max(0, fx2 - fx1) * max(0, fy2 - fy1)
crop_area = cH * cW
if face_area / (crop_area + 1e-8) > FACE_CROP_AREA_RATIO_MAX:
    return None  # "face" spans the whole crop = body detection, reject
```

**Bug C — blur gate set too low.**
Covered by the `FACE_MIN_BLUR_SCORE` default update above (15.0 → 50.0).

### NEW LOGIC TO ADD

**Quality-weighted embedding aggregation:**
After collecting all valid embeddings per track, compute per-embedding quality weight:
```
q = det_score * min(blur_score, 200) / 200 * max(0, 1 - abs(yaw) / 35.0)
```
Weighted mean → L2-normalize. Store both individual embeddings (for voting) and the aggregated embedding.

**`quality_tier` column in output parquet:**
Add `"strict"` or `"loose"` string column. Strict = passed all gates. Loose = passed only the relaxed fallback gates. In `merge_tracks.py`, loose embeddings count as 0.5 votes.

**Fallback loose pass:**
If a track produces zero strict embeddings, run one more pass with relaxed thresholds (`FACE_BLUR_LOOSE`, `FACE_DET_SCORE_LOOSE`, `FACE_YAW_LOOSE`), accepting at most 2 embeddings. Mark as `quality_tier = "loose"`.

### `_worker_init` — UPDATE SIGNATURE

Currently passes 5 args: `ctx_id, det_size, min_det_score, min_face_size, min_blur_score`.
Add `max_yaw` and `max_pitch` so workers can apply the corrected yaw/pitch gate:
```python
def _worker_init(ctx_id, det_size, min_det_score, min_face_size, min_blur_score,
                 max_yaw, max_pitch):
```
Update the `mp.Pool(initializer=_worker_init, initargs=...)` call accordingly.

---

## 3. `track_boxmot.py`

### Dead Counter

**`logged_frames` (line ~283 in main):**
```python
logged_frames = 0
# ...
logged_frames += 1  # inside the if frame_idx % 1000 == 0 block
```
This counter is incremented but never used in any condition, output, or return. Remove it.

### Print Statement — Update

The final result line:
```python
print(f"[RESULT] Unique track IDs: {n_tracks:,} (ByteTrack baseline was 4,330)")
```
Remove the hardcoded ByteTrack baseline comment — it's match-specific and will mislead when running on other matches. Replace with just `{n_tracks:,}`.

### ENV VARS — No changes needed

All env vars in `track_boxmot.py` are actively used and should stay.

---

## 4. `face_embedder.py`

### Bug Fixes (same yaw=None bug, different location)

**`InsightFaceEmbedder.extract_best_face()` (around line 70–75):**
```python
yaw = 0.0
if hasattr(f, "pose") and f.pose is not None:
    yaw = float(f.pose[1])
```
Change to reject when pose is None (same fix as in `_detect_one_crop`).
This path is used in the non-batched `main()` when InsightFace is the embedder.

**`AdaFaceEmbedder.extract_best_face()` — same fix applies.**
The yaw extraction block in AdaFaceEmbedder also defaults to 0.0.

### No other dead code in this file.

---

## 5. `prepare_adaface_players_db.py`

### No dead code.

Gallery-side parameters (`FACE_MIN_BLUR_SCORE = 10.0`, `FACE_MIN_DET_SCORE = 0.35`) are intentionally more lenient than query-side because enrollment images are controlled portraits. Do not raise these.

`GALLERY_MAX_YAW = 60.0` is appropriate for controlled portraits — keep it.

The flip augmentation (`cv2.flip` + average embedding) is a genuine quality improvement — keep it.

---

## 6. `extract_body_embeddings.py` — RETIRE

**This file is retired and replaced by `extract_clip_body_embeddings.py`.**

Do not delete the file immediately — extract and port these functions into the new file before deleting:

| Function | Status |
|---|---|
| `select_candidate_frames()` | PORT — good logic, reuse |
| `is_valid_bbox()` | PORT — reuse |
| `extract_padded_crop()` | PORT — reuse |
| `build_frame_to_candidates()` | PORT — the IOU isolation filter is correct and well-tested |
| `compute_weighted_embedding()` | PORT — reuse |
| `bbox_iou()` | PORT — reuse |
| `build_model()` | DISCARD — OSNet-specific |
| `preprocess_crop()` | DISCARD — OSNet/ImageNet normalization, replace with CLIP normalization |
| `extract_batch()` | DISCARD — OSNet-specific; replace with CLIP inference |

**When creating `extract_clip_body_embeddings.py`:**
- Replace CLIP normalization constants: mean `[0.48145, 0.4578, 0.40821]`, std `[0.26862, 0.26130, 0.27577]` (OpenAI CLIP, not ImageNet)
- Resize target: 224×224 (CLIP ViT-B/32 input size, not 128×256)
- Load weights from BoxMOT's cached `clip_vitb32.pt` directly — do not re-download
- Output parquet: `clip_body_embeddings_{MATCH_ID}.parquet`, columns: `track_id, embedding (512-dim list), n_crops, mean_area`

---

## 7. `extract_color_fingerprints.py` — RETIRE ENTIRELY

No functions to port. The 4-zone HS histogram approach is not useful for casual clothing.
Delete after confirming no downstream script imports from it.

Remove `COLOR_FINGERPRINTS_PATH` from all `.env` files and run scripts.

---

## 8. Cross-File: Dead Data Flow

After the above changes, these data paths no longer need to exist:

| Artifact | Used By (old) | Status |
|---|---|---|
| `color_fingerprints_{MATCH_ID}.parquet` | `merge_tracks.py` | Retired — stop generating, stop reading |
| `body_embedding_agg_{MATCH_ID}.parquet` (OSNet) | `merge_tracks.py` (debug only) | Retired — stop generating, stop reading |

Add to any run scripts / Makefile:
```bash
# Retired artifacts — these paths should not exist in new runs
# If found from old runs, they are stale and can be deleted:
# data/experiments/*/color_fingerprints_*.parquet
# data/experiments/*/body_embedding_agg_*.parquet
```

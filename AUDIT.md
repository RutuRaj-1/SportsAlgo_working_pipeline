# Pipeline Stage Audit

Branch-to-branch engineering audit of the football vision computer vision pipeline.
Each section covers one branch transition. Sections are append-only.

---

## Stage: experiment/post-analysis

**Branches:** `main` â†’ `experiment/post-analysis` â†’ `faster`/`p1-hardening`

**Commits in this stage (18 total):**
```
0746817 Automdate adaface and streamline config
3779eda Clean up + threshold 0.35
9e3ded7 Cleanup match tracks to players
3f2e292 fix adaface weight loading - strip net. prefix
a7db5fd adaface fixes
8879576 fix adaface weight loading - strip model. prefix not module.
e1c69b6 use matrix multiply for pairwise matching instead of nested loops
3021483 batched extraction mode for extract_track_face_embeddings_fast
93ba500 add batch_recognize to AdaFaceEmbedder for gpu batching
84cc71e fix: downgrade numpy to 1.26.4 for onnxruntime-gpu compatibility
816e123 chore: add insightface + onnxruntime-gpu to requirements.prod.txt
006b479 Added adaface, prep ada face enroll for players + removed facenet
e345586 HEAD_FRACS 6->3, MAX_EMB 12->6, add yaw frontality filter
e5617bb Updated readme + added docs to .gitignore
0aa1117 New face id pipeline resolution + using 12 max emb per track
f6c5fd6 Testing: added ball detector and tracker debug file
b6817f7 feat: add AdaFaceEmbedder, configurable via FACE_MODEL=adaface
a38e015 Experiment: env var configurable + facemodel + facenet embedder
```

**Files changed:** 15 files, +1249 / -544 lines.
Key deltas: `face_embedder.py` (+162), `extract_track_face_embeddings_fast.py` (+237),
`match_tracks_to_players.py` (+172), `prepare_adaface_players_db.py` (new, +140),
`jobs.py` (+91). Deleted: `compute_track_metrics.py`, `register_video_to_reference.py`,
`calibrate_field.py`.

---

### Approach implemented

**Recognition backbone swap â€” InsightFace (buffalo_l) â†’ AdaFace (ir_50)**

`main` had a single-class `InsightFaceEmbedder` in `face_embedder.py` that used
InsightFace's `FaceAnalysis(name="buffalo_l")` for both detection and recognition,
producing 512-dim ArcFace-family embeddings. This branch adds a parallel
`AdaFaceEmbedder` class (same file) that keeps InsightFace's `buffalo_l` detection
module for localization and landmark extraction, but routes recognition through AdaFace
(`net.build_model(arch)` loaded from a git-cloned repo at `ADAFACE_DIR`), producing
512-dim embeddings normalized under a different adaptive-margin objective.

Selection is runtime-switchable via `FACE_MODEL=adaface|insightface` env var; both
codepaths are preserved.

**Two-phase GPU-saturating extraction pipeline**

`extract_track_face_embeddings_fast.py` gains a `main_batched()` function alongside
the original serial `main()`. The batched path decouples CPU-bound detection/alignment
(Phase 1) from GPU-bound recognition (Phase 2):
- Phase 1: sequential frame reads, per-candidate InsightFace detection, all quality
  gates applied, `norm_crop` aligned 112Ã—112 crops queued into a `pending` list in RAM.
- Phase 2: `AdaFaceEmbedder.batch_recognize()` processes `pending` in chunks of
  `ADAFACE_BATCH_SIZE` (default 256), GPU-saturating via `torch.no_grad()` batched
  inference. Activated only when `USE_BATCHED=1` and `FACE_MODEL=adaface`.

**Quality gate changes (concrete parameter values)**

| Gate | `main` | `experiment/post-analysis` |
|---|---|---|
| `min_det_score` | 0.55 (InsightFace hardcoded) | 0.35 (env `FACE_MIN_DET_SCORE`) |
| `min_face_size` | 50 px (InsightFace) | 30 px (env `FACE_MIN_FACE_SIZE`) |
| `min_blur_score` | 40.0 (Laplacian var) | 10.0 (env `FACE_MIN_BLUR_SCORE`) |
| Yaw gate | absent | `abs(yaw) > FACE_MAX_YAW` (default 45Â°) added to both `main()` and `main_batched()` |
| `HEAD_FRACS` | 6 crop fractions | 3 crop fractions (commit `e345586`) |
| `MAX_EMB_PER_TRACK` | 12 â†’ 6 â†’ final=8 (commit `e345586`, then `0746817`) | 8 |

**Matching logic overhaul in `match_tracks_to_players.py`**

- `main` used mean-embedding prototypes (one centroid per track/player) with cosine
  similarity and a threshold of **0.60**.
- This branch replaces per-track mean-embedding with a top-N-by-det_score embedding
  group (`MAX_EMBS_PER_TRACK=4`), then computes **pairwise best-pair score** via matrix
  multiply (`t_mat @ p_mat.T`, taking `max()` across all NxM pairs). Threshold lowered
  to **0.35**.
- Adds `resolve_temporal_conflicts()`: greedy assignment (sorted by score desc) that
  blocks the same `player_id` from being assigned to two tracks whose frame ranges
  overlap â€” first-pass conflict resolution for track-to-player identity.
- Score distribution diagnostics printed at runtime (percentiles 25/50/75/90/95/99
  plus counts above threshold sweep 0.20â€“0.60).
- Commented-out IQR outlier filter (`reject_outlier_embeddings`) exists in the diff but
  is dead code â€” was tried and reverted before commit.

**Enrollment pipeline (`jobs.py`)**

`run_enrollment_embeddings_job` switches from hardcoded `InsightFaceEmbedder` to a
model-dispatch block that reads `FACE_MODEL` env var and instantiates either
`AdaFaceEmbedder` or `InsightFaceEmbedder`. AdaFace enrollment defaults are now much
more permissive than the original InsightFace defaults (`min_det_score` 0.35 vs 0.55,
`min_face_size` 30 vs 60, `min_blur_score` 10 vs 40). A `_get_stored_face_model()` /
`_clear_player_faces()` guard is added so switching `FACE_MODEL` at runtime triggers
a full re-enrollment instead of mixing embeddings from two different model spaces.

---

### Stated or inferable hypothesis

**Stated (commit messages):**
- `b6817f7` "feat: add AdaFaceEmbedder, configurable via FACE_MODEL=adaface" â€” the
  switch is framed as a feature/option, no explicit hypothesis in the message.
- `e345586` "HEAD_FRACS 6->3, MAX_EMB 12->6, add yaw frontality filter" â€” no stated
  reason; changes read as tuning to reduce noise from non-frontal faces.
- `e1c69b6` "use matrix multiply for pairwise matching instead of nested loops" â€”
  performance, not accuracy.
- `3779eda` "Clean up + threshold 0.35" â€” threshold cut from 0.60 to 0.35, no
  stated reason.

**Inferred from diff, not stated in commits:**

The aggregate pattern is that `main`'s InsightFace pipeline was producing too few
identity matches â€” the 0.60 threshold, large min-face-size, and high blur/det-score
gates were gating out too many track/player pairs in small-face football scenarios.
The hypothesis (inferred) is:
1. AdaFace's adaptive margin objective produces embeddings with tighter within-person
   clusters and wider between-person separation than ArcFace/buffalo_l, making it more
   robust to the low-resolution, partial-occlusion, and non-frontal-face conditions
   common in broadcast football.
2. Lowering all quality gates (det_score 0.55â†’0.35, face_size 50â†’30, blur 40â†’10)
   trades precision of individual crops for higher recall across tracks â€” compensated by
   using best-pair pairwise matching rather than a single mean prototype.
3. The yaw gate at 45Â° is meant to filter the worst-case profile views that degrade
   recognition, while the relaxed size/score gates recover many smaller frontal faces
   that the strict gates discarded.

---

### Concrete limitations found in the code

**1. Pairwise best-pair score is trivially gameable by embedding count**
`pairwise_best_score()` in `match_tracks_to_players.py` returns `sims.max()` over the
full NxM matrix. With `MAX_EMBS_PER_TRACK=4` track embeddings and potentially many
player embeddings in the DB, this is the maximum cosine of any single (track_emb,
player_emb) pair. A player with more enrolled images has proportionally more "lottery
tickets" to produce a high-scoring match by chance. There is no normalization for DB
size, no averaging, and no minimum count gate on player prototypes. This directly
inflates scores for well-enrolled players and deflates them for sparsely-enrolled ones.

**2. Temporal conflict resolution is greedy and order-dependent**
`resolve_temporal_conflicts()` sorts candidates by score and assigns greedily. If two
tracks compete for the same player and the wrong one wins (e.g., due to a garbage
high-scoring outlier pair that beat the true match), the correct track is permanently
blocked. There is no re-evaluation or fallback. The function operates on frame-range
overlap, but `track_ranges` is built from `PLAYERS_PARQUET_PATH` which is the tracking
output â€” it does not account for tracks that are actually the same physical player
under different IDs (the very fragmentation problem the tracker has).

**3. Quality gates are purely per-crop static thresholds â€” no cross-track consistency**
The blur threshold (Laplacian variance < 10.0) and min_face_size (30 px) in
`AdaFaceEmbedder.extract_best_face()` are fixed scalars. There is no adaptive
per-video or per-resolution calibration. A face of 31Ã—31 px on a 1920Ã—1080 frame at
the far end of the pitch passes the same gate as a 200Ã—200 close-up. The Laplacian
variance of a 30Ã—30 face crop is structurally noisy â€” variance of 10.0 is extremely
permissive and likely passes heavily motion-blurred crops.

**4. Batched extraction (`main_batched`) holds all Phase-1 crops in RAM simultaneously**
`pending` list in `main_batched()` accumulates all aligned 112Ã—112 BGR crops as numpy
arrays before any recognition runs. At `MAX_EMB_PER_TRACK=8` and `TOP_K_FRAMES_PER_TRACK=80`
over a 90-minute match with, say, 22 players Ã— 80 frames Ã— 112Ã—112Ã—3 bytes â‰ˆ 530 MB
per 22-track window. For a full match with hundreds of unique track IDs this could
easily exceed several GB. There is no streaming/chunked flush between Phase 1 and
Phase 2.

**5. AdaFace weight loading uses `strict=False` with key-stripping heuristics**
`_load_model()` in `AdaFaceEmbedder` strips `net.`, `model.`, and `module.` prefixes
from state dict keys, then calls `load_state_dict(sd, strict=False)`. The `strict=False`
means silently mismatched or missing layers are ignored â€” there is no validation that
critical weight tensors actually loaded. Three separate fix commits (`3f2e292`,
`8879576`, `a7db5fd`) were required to get the stripping right, indicating this was
brittle and found empirically rather than from documented checkpoint structure.

**6. Yaw gate reads `f.pose[1]` from InsightFace but pose is not guaranteed**
In both `main()` and `main_batched()`, yaw is read via:
```python
if hasattr(f, "pose") and f.pose is not None:
    yaw = float(f.pose[1])
```
If `pose` is absent (which happens when InsightFace's 3D model is not loaded or
detection confidence is borderline), yaw defaults to `0.0` â€” the most permissive
value. This means the yaw gate silently no-ops on any face where pose estimation
failed, admitting all profile-view faces that happen to not have pose. The gate exists
to exclude exactly these cases.

**7. Similarity threshold 0.35 is heuristically set with no held-out validation**
Commit `3779eda` sets `SIM_THRESH=0.35` (down from `main`'s 0.60) with the message
"Clean up + threshold 0.35" â€” no ablation or measurement cited. The score distribution
diagnostic was added to this same branch to aid calibration (it prints percentile
breakdowns at runtime), but the threshold itself is hard-coded at 0.35 with no
validation set. Given that the pairwise max-score metric is not bounded away from 1.0
for incorrect pairs, 0.35 is a very low bar â€” the diagnostic output is the only
mechanism to discover false-positive rate after the fact.

---

### Why this stage likely transitioned to the next

The branch's next commit (`6e56c4a` on `faster`/`p1-hardening`) is:
> "feat: concurrent detection pool + NVDEC hardware decode for faster face extraction"

This directly names the performance failure mode: the sequential detection in Phase 1
of `main_batched()` â€” iterating frame-by-frame with `cv2.VideoCapture` and running
InsightFace detection synchronously per crop â€” was a CPU/IO bottleneck that could not
saturate the GPU even with Phase 2 batching. A 90-minute match at 25 fps is 135,000
frames; iterating all of them sequentially just to collect `pending` crops (most frames
skipped, but seek/read still happens) is wasteful. NVDEC hardware decode offloads video
decoding from CPU to the video decode engine on Volta/Ampere, and a concurrent
detection pool (likely `multiprocessing` or `ThreadPoolExecutor` across multiple
InsightFace detector instances) parallelizes the per-frame detection work.

The secondary (inferred) pressure was the RAM accumulation problem noted above â€” once
match-scale runs were attempted, the in-RAM `pending` buffer became untenable, and
a streaming/chunked producer model became necessary, which aligns with a concurrent
pool design.

There is no commit message on this branch stating "too slow" explicitly, but the
architectural response (NVDEC + concurrency) is unambiguous evidence that throughput,
not accuracy, was the bottleneck that forced the transition.

---

## Stage: faster / p1-hardening

**Branches:** `experiment/post-analysis` ? `faster`/`p1-hardening` ? `bodyreid`

> Note: `faster` and `p1-hardening` are two names pointing to the **same tip commit**
> (`6e56c4a`). This entire stage is a single commit on top of `experiment/post-analysis`.

**Commits in this stage (1 total):**
```
6e56c4a feat: concurrent detection pool + NVDEC hardware decode for faster face extraction
```

**Files changed:** 4 files, +200 / -190 lines.
`extract_track_face_embeddings_fast.py` (substantial rewrite of inner loops),
`scripts/setup_adaface.sh` (-41 lines, checkpoint download removed),
`jobs.py` (+10), `requirements.prod.txt` (+8/-1).

---

### Approach implemented

**ThreadPoolExecutor detection pool wrapping the frame-read loop**

Both `main()` and `main_batched()` now wrap their entire frame-read `while` loop
inside a `with ThreadPoolExecutor(max_workers=DET_POOL_SIZE) as pool:` context
(`DET_POOL_SIZE` defaulting to 4, env-configurable via `DET_POOL_SIZE` env var).
Per-frame crop detection is dispatched via `pool.map()` to two new module-level worker
functions:

- `_detect_one_crop(args)` — used by `main()` (serial recognition path): calls
  `emb_obj.extract_best_face(crop)`, applies yaw gate, returns a fully-formed result
  dict including the embedding.
- `_detect_one_crop_det_only(args)` — used by `main_batched()` (Phase 1 of the
  two-phase path): runs InsightFace detection only, applies all quality gates (det_score,
  face_size, blur, yaw), runs `norm_crop` alignment, returns aligned 112x112 crop dict
  without embedding. Recognition is still deferred to Phase 2.

Both worker functions are **module-level free functions** (not methods), required for
ThreadPoolExecutor serialization. Each takes a `Tuple` of
`(emb_obj, crop, track_id, frame_idx, frac)`.

The frame loop itself remains sequential (one `cap.read()` per iteration, blocking).
Parallelism is intra-frame: all crops from a single frame (up to `len(candidates) x
len(HEAD_FRACS)` tasks) are submitted to the pool via `pool.map()`. Results are
collected synchronously (`list(pool.map(...))`) before the next frame is read —
frame-level fan-out, not a pipeline.

**NVDEC hardware-accelerated video decode**

`_open_video(path)` helper added. If `USE_HW_DECODE=1` (default), attempts:

    cv2.VideoCapture(path, cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY
    ])

Falls back silently to CPU decode on failure. Both `main()` and `main_batched()`
now call `_open_video()` instead of bare `cv2.VideoCapture(path)`.

**AdaFace batch size default: 256 -> 128**
`jobs.py` only: `env["ADAFACE_BATCH_SIZE"]` default dropped from 256 to 128.
No stated reason in commit message. Inferred: VRAM headroom adjustment once detection
pool ran concurrently with recognition batch on the same GPU.

**`setup_adaface.sh` stripped to clone-only**
47-line HuggingFace checkpoint download block (Python heredoc calling
`hf_hub_download`) removed entirely. Checkpoint is now manual-placement only.
No commit message reason; inferred as HuggingFace download unreliable on pods,
or checkpoint source moved to S3.

---

### Stated or inferable hypothesis

**Stated (commit message):**
> "feat: concurrent detection pool + NVDEC hardware decode for faster face extraction"

The entire motivation is explicit: throughput. No accuracy claim is made.

**Inferred from diff, not stated in commits:**

Phase 1 of `main_batched()` in `experiment/post-analysis` ran InsightFace detection
sequentially — one crop at a time on a single CPU core. On a 128-core pod with an
A100-class GPU, the detection ONNX session (RetinaFace) was a ~1-core bottleneck. The
hypothesis is that parallelizing detection across `DET_POOL_SIZE=4` threads increases
ONNX Runtime utilization for the detection phase, reducing per-frame wall time. NVDEC
offloads H.264 demux+decode from CPU to the hardware decode engine, freeing CPU cores
for the detection pool.

---

### Concrete limitations found in the code

**1. Shared embedder instance across ThreadPoolExecutor workers — thread safety unverified**
`_detect_one_crop` and `_detect_one_crop_det_only` both call
`emb_obj.det_app.get(crop)` where `emb_obj` is the **same shared embedder instance**
passed to all pool workers. InsightFace's `FaceAnalysis.get()` calls into ONNX Runtime.
ONNX Runtime inference sessions are documented as thread-safe for concurrent `run()`
calls with separate input tensors, but InsightFace's wrapper maintains internal
preprocessing state and NMS buffers per model. No lock wraps `det_app.get()`, no
per-thread embedder is instantiated, and no comment asserts thread safety. A data race
or NMS buffer corruption would produce silently wrong detections, undetectable at the
output level since all quality gates are applied to the (potentially corrupted) result.

**2. Parallelism is intra-frame only — sequential `cap.read()` remains the bottleneck**
`cap.read()` is called synchronously at the top of each loop iteration before
dispatching the pool. For frames with few candidates (common once most tracks hit
`MAX_EMB_PER_TRACK`), the pool is invoked with 1-3 tasks — sub-linear parallel
benefit with full `ThreadPoolExecutor` scheduling overhead per frame. No frame
pre-fetching, no async read-ahead, no decode/detect pipeline. The dominant serial cost
(reading and decoding up to 135,000 frames) is structurally unchanged.

**3. NVDEC flag is a hint, not a guarantee — log line is misleading**
`cv2.VIDEO_ACCELERATION_ANY` is advisory. OpenCV will return `isOpened() == True`
and print `"[INFO] Video opened with hardware acceleration (NVDEC)"` even if NVDEC
is not actually engaged — libavcodec falls back to software decode silently. Confirming
real NVDEC utilization requires nvidia-smi NVDEC engine query or reading back
`cv2.CAP_PROP_HW_ACCELERATION` after open. Neither is done.

**4. `_detect_one_crop_det_only` imports inside the hot-path function body**
Both `from insightface.utils.face_align import norm_crop` and
`from src.face_embedder import InsightFaceEmbedder` are inside the function body,
executing (`sys.modules` lookup) on every call to the hot path. Python caches modules
so no actual re-loading occurs, but the dict-lookup overhead is present inside the
per-crop hot loop. Minor; avoidable with module-level imports.

**5. `got_per_track` / `seen_track_this_frame` dedup is structurally fragile**
Within each frame, `got_per_track[track_id]` is checked before dispatching to
`pool.map()` and incremented after results return. A `seen_track_this_frame` set
ensures only one result per track per frame. This is correct in the current
sequential-frame design, but the pattern does not generalize: if frame-level async
dispatch were added (a natural next step after intra-frame pooling), multiple frames
could produce the same `track_id` concurrently and the shared `got_per_track` dict
would race without a lock.

**6. Batch size 256->128 patches an undiagnosed VRAM interaction**
The reduction in `ADAFACE_BATCH_SIZE` default is the only visible response to what is
presumably an OOM or memory-pressure event when running the detection pool concurrently
with Phase 2 recognition. The root cause — how much VRAM the detection pool's ONNX
sessions consume, and whether they release it before Phase 2 runs — is not measured,
not commented, and not resolved. Halving batch size halves Phase 2 GPU throughput as a
side effect.

---

### Why this stage likely transitioned to the next

The next branch is `bodyreid` (commit `fe37ebc`: "add body embedding extraction").
The transition from face-only to body ReID signals that throughput improvements were
insufficient — the fundamental problem was face detection **coverage**, not speed.

Face detection in broadcast football has an intrinsic recall ceiling: faces are small
(commonly <40x40 px on a 1920x1080 wide-angle tactical camera), frequently occluded,
and often non-frontal. Even with all quality gates at their floor values and a concurrent
detection pool completing faster, a substantial fraction of tracks produce zero usable
face crops. The faster pipeline exposed this by completing extraction more quickly while
returning the same low match count — making coverage, not latency, the obvious next
problem.

Body embeddings (whole-torso crops at player scale) have significantly higher spatial
coverage in the same camera conditions: a 180 cm player at 20 m from camera subtends
~150x400 px on a 1920x1080 frame, vs. a face at ~25x30 px. The move to body ReID is
a direct architectural response to this intrinsic face-size limitation. No commit on
`faster`/`p1-hardening` states this explicitly; the transition is inferred from
the `bodyreid` branch name, its first commit message, and the coverage analysis in
`data/experiments/run 24-06-2026/phase_b_measurements/` (B2: n=2 usable events out
of 31, AUC=0.70, heavy distribution overlap — appearance was already measured as a
weak tiebreaker rather than a gate).

---
## Stage: bodyreid

**Branch:** `bodyreid`
**Fork point:** commit `e5617bb` ("Updated readme + added docs to .gitignore") â€” sibling of `reid`, NOT its predecessor.
**Commit range diffed:** `p1-hardening`..`bodyreid` (~60 commits, 4,534 insertions / 1,458 deletions across 21 files)

---

### Approach implemented

`bodyreid` is a substantial architectural overhaul with four distinct sub-changes, layered over
~60 commits. The final state of the branch represents these systems working together:

**1. Tracker switch (ByteTrack â†’ DeepOCSORT â†’ OccluBoost)**

The tracking layer was rewritten three times during this branch (`track_boxmot.py`, ~548 new
lines). The final committed tracker is **OccluBoost** (BoxMOT v19) with `clip_msmt17.pt` ReID
weights loaded at init. ECC (camera motion compensation) is disabled via both `use_ecc: False`
and `cmc_method: none` in `models/occluboost_football.yaml` â€” the rationale is explicit: grass
pitch texture causes wild warps. Despite `clip_msmt17.pt` being wired into the tracker, **ReID is
disabled at runtime** (`with_reid: False` in the YAML, enforced at startup by `_verify_tracker_params()`
with a hard-fail sentinel pattern â€” ISSUE-006 interim). The tracker runs as a pure
motion/IoU associator with no appearance signal inside BoxMOT. Intermediate stops: DeepOCSORT
(commits `2be1e03`, `db00ece`, tuned over ~5 commits), BoostTrack (`d71da4b`, abandoned after
3 tune commits), before settling on OccluBoost (`eb8baf6`). Each tracker iteration has its own
tuned YAML committed (`models/deepocsort_football.yaml`, `models/boosttrack_football.yaml`,
`models/occluboost_football.yaml`).

**2. YOLO11-Pose detection with keypoint-guided face crops (`df9ecab`)**

`src/detect_yolo.py` (144 lines, new) adds YOLO11l-Pose inference, writing both bounding boxes and
17-keypoint pose estimates to separate parquets
(`detections_{MATCH_ID}.parquet`, `keypoints_{MATCH_ID}.parquet`). The face extractor
(`src/extract_track_face_embeddings_fast.py`, now 1,344 lines) uses the nose/eye/ear keypoints
from the pose model to locate the head region rather than scanning fixed `HEAD_FRACS` of the
bounding box height â€” the comment reads "HEAD_FRACS removed â€” Phase 4 uses keypoint-guided crops
instead." Hungarian matching via `scipy.optimize.linear_sum_assignment` assigns keypoint
detections to tracks per-frame (function `_assign_keypoints_to_tracks`), replacing a greedy
per-track best-match that allowed duplicate keypoint claims across tracks (ISSUE-009). Quality
gates are dual-tier: "strict" (det_score â‰¥ 0.55, face_size â‰¥ 30px, blur â‰¥ 50, yaw â‰¤ 35Â°,
pitch â‰¤ 30Â°) and "loose" (det_score â‰¥ 0.45, size â‰¥ 18px, blur â‰¥ 25, yaw â‰¤ 50Â°, pitch â‰¤ 40Â°;
max 2 loose crops per track). `TOP_K_FRAMES_PER_TRACK` raised from 8 â†’ 30, `MAX_EMB_PER_TRACK`
from 12 â†’ 20.

**3. CLIP ViT-B/16 body embedding extractor (OSNet replacement)**

`src/extract_clip_body_embeddings.py` (426 lines, new) replaces the deleted `src/extract_body_embeddings.py`
(OSNet x1_0) and `src/extract_color_fingerprints.py` (48-dim HS histogram). The model is
OpenAI's **CLIP ViT-B/16** (`clip.load("ViT-B/16")`), producing 512-dim L2-normalized image
embeddings. The pipeline is two-phase: Phase 1 uses a `ThreadPoolExecutor` (pool size=4,
env-configurable) to decode crops in parallel; Phase 2 runs CLIP inference on the full crop
batch in `BODY_BATCH_SIZE=256` chunks. Per-track aggregation: area-weighted mean of up to
`BODY_CROPS_PER_TRACK=12` crops (temporally spread via `np.linspace`), preferring frames with
`isolation_score â‰¥ 0.80`. Bbox validation: aspect ratio filter `w/h âˆˆ [0.25, 0.65]`, min
height fraction 10% of frame height, IoU isolation filter (>10% overlap with neighbor rejected).
Output: `clip_body_embeddings_{MATCH_ID}.parquet` (one row per track_id: 512-dim embedding +
`n_crops` + `mean_area`).

**4. New merge pipeline (`src/merge_tracks.py`, 1,045 lines; replaces `match_tracks_to_players.py`
and `merge_players_identity.py` which are deleted)**

The identity assignment logic is a 5-stage sequential pipeline, executed offline (CPU-only,
run locally after GPU stages complete per the `run_pipeline_pod.sh` comment "Now run
merge_tracks.py locally"):

- **Stage 1 (Prune):** Reject tracks < 10 detections or < 0.5 s duration; reject tracks whose
  median bounding box fails `is_full_body_bbox()` (aspect ratio check).
- **Stage 2 (Face votes):** Each track's AdaFace embeddings vote for a player via cosine
  similarity against the enrolled gallery. Strict crops weight 1.0, loose crops weight 0.5.
  A track is assigned if the winning player gets â‰¥ 55% vote share with â‰¥ 3 total votes and
  per-embedding margin â‰¥ 0.08 over second-best. Face vote min cosine threshold: 0.45.
- **Stage 3 (Negative graph):** Pairs of tracks with temporal overlap > 3 frames, or with
  confidently different face-ID assignments (ratio â‰¥ 0.70), are marked as "cannot be same
  player" via `NegativeGraph.cannot_be_same`.
- **Stage 3b (Anchor-based body similarity, iterative):** For each player with â‰¥ 1
  face-assigned track, compute a CLIP body prototype (mean of assigned track embeddings). For
  each unassigned track with no temporal overlap and CLIP cosine similarity â‰¥ 0.78 to the
  prototype, assign to that player (`source="body_sim"`). Prototype is updated each iteration;
  runs up to `max_iterations=5`.
- **Stage 4 (Hungarian fallback):** All remaining unassigned tracks enter a `linear_sum_assignment`
  cost matrix: cost = 1 âˆ’ (0.5 Ã— face_score + 0.5 Ã— CLIP body sim). Runs up to 50 rounds.
  Assignment accepted only if combined score â‰¥ 0.55. The comment "was 0.3 face + 0.7 color"
  shows the 50/50 split replaced a prior color-fingerprintâ€“based blend.
- **Stage 5 (Metrics):** Computes prototype quality (mean intra-player CLIP cosine similarity),
  source distribution counts, and overlap validation. No feedback loop; pure reporting.

---

### Stated or inferable hypothesis

**Stated (commit messages and inline comments):**

- `fe37ebc` ("add body embedding extraction"): body coverage hypothesis implicit in the file name.
- `74a64d4` ("replace OSNet with CLIP ViT-B/16 body embeddings"): "CLIP ViT-B/16 (512-dim)
  replaces OSNet x1_0 (512-dim, torchreid)". Explicit model swap rationale: OSNet was trained on
  re-ID datasets (Market-1501/MSMT17) but runs on a narrow torchReID API; CLIP is a general
  visual encoder requiring only `pip install git+...` and producing comparable 512-dim embeddings.
- `eb8baf6` ("rewrite tracker â€” occluboost + clip_msmt17 + correct BoxMOT v19 API"): OccluBoost
  chosen because it "IDF1=89.36 on SportsMOT val (vs BoostTrack 85.x, DeepOCSORT 79.59)"
  (source: `run_pipeline_pod.sh` comment).
- `bab27c7` ("disable ECC to prevent track fragmentation on textureless pitch"): explicit
  ECCâ†’fragmentation causal hypothesis.

**Inferred from diff, not stated in commits:**

- The core hypothesis is that face-based identity is impossible without a body-based fallback:
  when face coverage is too low to vote confidently for most tracks, body embedding similarity
  to face-anchored prototypes can propagate identity to the remaining tracks. The `anchor_based_body_assign`
  function embeds this cascade explicitly â€” faces anchor, bodies extend. This hypothesis requires
  that CLIP ViT-B/16 body embeddings are discriminative enough for a football domain at
  BODY_SIM_THRESHOLD=0.78 cosine. No validation experiment is cited in any commit on `bodyreid`
  to confirm this. The threshold was likely empirically chosen but no measurement commit exists.
- The Hungarian fallback at a 50/50 face+body blend implies an implicit hypothesis that the two
  signals are complementary and independently calibrated. No correlation analysis is cited.

---

### Concrete limitations found in the code

**1. CLIP ViT-B/16 is a general visual encoder, not a person re-ID model â€” domain mismatch
is unresolved (`src/extract_clip_body_embeddings.py`)**

CLIP was trained on image-text pairs from the internet (400M pairs). Its image encoder was not
trained to be invariant to viewpoint, illumination, or clothing appearance changes for the same
identity, which is the explicit objective of re-ID training (triplet/margin loss on same/different
identity pairs). At `BODY_SIM_THRESHOLD=0.78` cosine, two crops of different players in similar
jerseys (same team kit, low CLIP discriminability on color-uniform patches) will produce cosine
similarities well above 0.78 in a controlled football domain. No domain adaptation, no fine-tuning,
no baseline measurement is cited in any commit. The choice is pragmatic (no torch-reid dependency,
easy install, VRAM-efficient) but the trade-off is unvalidated.

**2. The tracker's ReID is disabled by ISSUE-006 interim flag, making the tracker purely
IoU+motion â€” while CLIP body embeddings are used as a post-hoc signal only
(`src/track_boxmot.py`, `models/occluboost_football.yaml`)**

`with_reid: False` in the YAML and the ISSUE-006 note ("MSMT17 causes ID switches") means
OccluBoost runs as ByteTrack-class motion only. The comment in the YAML header says "with_reid
True â†’ True: Keep ReID ON" but the actual `default: False` overrides it. This is a self-
contradicting config: the header rationale and the actual default disagree. Downstream, all
inter-track identity propagation is deferred to the offline `merge_tracks.py` pipeline. If
OccluBoost produces fragmented tracks (player disappears for > 90 frames = `max_age`), those
fragments become separate canonical tracks that the offline merge must stitch. The body
prototype method (`anchor_based_body_assign`) does handle this, but only if both fragments have
CLIP body embeddings and only if they don't overlap temporally â€” a condition that is commonly
violated at re-entry (the new track starts while the old dead track's interval still includes
recent frames above the 3-frame overlap threshold).

**3. `body_sim_threshold=0.78` applied globally without per-player or per-kit calibration
(`src/merge_tracks.py`, `anchor_based_body_assign`)**

The threshold is a single scalar for all players, all teams, all lighting conditions.
In football, same-team players share kit color; CLIP cosine similarity between two players
in identical kits can routinely exceed 0.78. The function picks the `best_sim` player
without requiring a minimum margin to second-best. A player wearing a red kit whose CLIP
embedding is at 0.80 to prototype A and 0.78 to prototype B (same color kit, different player)
will be assigned to A without detecting the ambiguity. No margin check exists in
`anchor_based_body_assign`, unlike the face-vote stage which requires an `min_margin=0.08`
margin. This is explicitly asymmetric and undocumented.

**4. Prototype drift in iterative body assignment â€” no convergence guarantee
(`src/merge_tracks.py`, `anchor_based_body_assign`)**

The prototype for player P is recomputed each iteration by averaging ALL currently-assigned
tracks (face-voted + body-sim). If an incorrect body-sim assignment is made in iteration 1,
the prototype shifts toward that incorrect track's embedding, increasing the probability of
further incorrect assignments in subsequent iterations. The loop runs for up to `max_iterations=5`
with no mechanism to detect or roll back bad assignments. A single wrong assignment in iteration 1
can cascade into 2-3 more in iterations 2-3 before the prototype stabilizes.

**5. Hungarian cost matrix is O(n_tracks Ã— n_players) per round with up to 50 rounds, and the
convergence condition is "no unassigned tracks remain" â€” not score-based
(`src/merge_tracks.py`, `resolve_players`)**

With 500+ tracks and 14 players, the cost matrix is 500Ã—14 = 7,000 cells, each requiring a
CLIP dot product lookup and a temporal overlap scan (currently O(k) over `merged_intervals`
where k = number of intervals per player). 50 rounds Ã— 7,000 = 350,000 operations. This is
CPU-feasible, but the termination condition fires after up to 50 rounds even if all remaining
unassigned tracks score below `HUNGARIAN_MIN_SCORE=0.55` â€” in which case they are marked
`unassigned` and the rounds continue burning cycles. The comment "iterate until convergence"
overstates: the loop breaks on `if not unassigned`, meaning it terminates when all tracks are
*labeled* (including as "unassigned"), not when the assignment is stable.

**6. The face extraction layer's multiprocessing architecture was unstable throughout the
branch, evidenced by five consecutive fix commits
(`6b444b9`, `871be61`, `af2ef5c`, `390ab87`, `89158c8`)**

The commits trace: sequential CPU â†’ force CUDA_VISIBLE_DEVICES=-1 in workers â†’ force ONNX to 1
thread per worker â†’ sequential CPU again (to avoid deadlocks) â†’ re-enable CUDA for sequential
detection. The comment in the final worker init code reads: "Not hiding GPU anymore since we are
running sequentially without workers / we can run the detector directly on the GPU for a massive
speedup!" â€” which contradicts the `ThreadPoolExecutor` still present in the same file. The
multiprocessing architecture is in a confused state: the `_worker_init` function exists and is
used, but the rationale for CPU vs GPU workers changed direction three times without a clean
resolution commit.

**7. `select_candidate_frames` uses `np.linspace` for temporal spreading â€” no quality-based
frame selection (`src/extract_clip_body_embeddings.py`)**

Twelve crops per track are selected by linearly spacing indices across the sorted frame sequence.
If isolation scores are available and â‰¥ 6 isolated frames exist, the selection is restricted to
those, but within that subset the selection is still purely temporal (no sharpness, no occlusion
score, no bbox confidence weighting). A sequence of 12 uniformly-spaced crops could all land
during a player-crowd overlap period if the isolation filter fails to exclude them.

---

### Why this stage likely transitioned

The `bodyreid` branch left two fundamental problems unsolved, both visible in the code:

**1. The tracker still fragments identities.** OccluBoost runs with ReID disabled (ISSUE-006
interim). With `max_age=90` frames (3.6 s at 25fps), any player occlusion or off-camera period
longer than that produces a new track ID. The downstream merge pipeline (`merge_tracks.py`)
attempts to stitch these fragments via body prototype similarity â€” but this requires that both
the pre-occlusion and post-occlusion track segments produce CLIP embeddings above the 0.78
threshold, that neither segment temporally overlaps (the 3-frame grace margin is minimal), and
that no same-kit player produces a competing prototype match. For longer matches with repeated
player exits and re-entries, the fragmentation rate is structural.

**2. CLIP ViT-B/16 embeddings lack the identity discriminability needed at football-domain kit
similarity.** The entire body-assignment pipeline (Stage 3b + Stage 4 Hungarian) depends on CLIP
cosine similarity correctly separating 14 players in 2 team kits. At 512-dim with no domain-
specific fine-tuning, same-kit intra-team discrimination relies entirely on texture/hair/number
features visible in a 224Ã—224 resize of a ~150Ã—400px crop. A specialized person re-ID model
trained on football-domain data â€” or a model trained with contrastive loss on the same-identity-
different-frame objective â€” would produce embeddings with a fundamentally different discriminative
geometry. The `reid` branch (sibling of `bodyreid`) moves to a purpose-built PRTreID body
embedding model (Stage 2b), which is the most direct technical response to this CLIP geometry
limitation. This transition is inferred from the diff structure; no `bodyreid` commit states it
as the failure reason explicitly.

---


### Supplementary findings: skipped files and per-commit diffs

The initial audit covered the aggregate end-state diff only. The following adds findings from
reading every previously-skipped file and the key individual commit diffs.

---

#### A. `src/detect_yolo.py` (new, 144 lines â€” `df9ecab`)

A thin YOLO11l-Pose inference wrapper using `ultralytics.YOLO.predict()` in `stream=True`
mode. Writes two parquets:

- `detections_{MATCH_ID}.parquet`: `[frame_id, x1, y1, x2, y2, conf, cls]` â€” class filtered
  to `classes=[0]` (person only) at the inference call.
- `keypoints_{MATCH_ID}.parquet`: `[frame_id, det_idx, keypoints]` where `keypoints` is a
  flat list of 51 floats (17 COCO keypoints Ã— (x, y, confidence)).

**Key design note:** `det_idx` is the 0-based index of a detection within its frame, written
by the position loop `i` in `range(n)`. This is the join key that `track_boxmot.py` uses
to correlate tracked bounding boxes back to the pose keypoints. ISSUE-013 comment confirms
a prior bug: `det_offset` was added per-frame but was always 0, making `det_idx = offset + i`
always equal to `i`. The fix simply uses `i` directly.

**Structural limitation:** `det_idx` is positional within the `ultralytics` result frame.
If `model.predict()` ever returns detections in a different order than `keypoints.data`
(a known edge case when post-processing NMS reorders boxes after the keypoint heads), the
`det_idx` join is silently wrong. There is no deterministic sort applied to align boxes and
keypoints before indexing; both are iterated in `range(n)` assuming the same order. No
assertion validates that `boxes[i]` and `keypoints.data[i]` correspond to the same detection.

---

#### B. `src/utils/keypoint_utils.py` (new, 189 lines â€” `df9ecab`)

Clean utility library for COCO 17-keypoint geometry. Key functions:

- `parse_keypoints(flat_kps)` â†’ `(17, 3)` array.
- `estimate_head_center(kps)` â†’ `(cx, cy)` centroid of visible face keypoints (indices 0â€“4;
  nose, eyes, ears). Returns `None` if no face keypoints exceed `min_conf=0.4`.
- `estimate_head_radius(kps, bbox_h)` â†’ radius estimate. **Primary path:** if both eyes have
  confidence > 0.4 and inter-eye span > 3 px, uses `eye_span Ã— 1.8`. **Fallback:**
  `bbox_h / 12.0` (fixed ratio â€” face assumed to be 1/6 of body height, crop radius = half
  that).
- `is_facing_camera(kps)` â†’ True if nose OR either eye exceeds `min_conf=0.4`.

**Limitation on `estimate_head_radius`:** The `FACE_KEYPOINT_INDICES = [0, 1, 2, 3, 4]`
index slicing computes `eye_l` as `face_kps[LEFT_EYE - FACE_KEYPOINT_INDICES[0]]` =
`face_kps[1 - 0]` = `face_kps[1]`. This is correct for the internal `face_kps` sub-array.
But the subtraction (`- FACE_KEYPOINT_INDICES[0]`) only works because `FACE_KEYPOINT_INDICES[0]`
happens to be 0 (NOSE index). If the face keypoint subset were ever changed to start at a
non-zero COCO index, the offset arithmetic would silently produce wrong eye index lookups.
This is a latent fragility, not a current bug.

**Practical gap:** `estimate_shoulder_width()` (189 lines, uses `LEFT_SHOULDER=5`,
`RIGHT_SHOULDER=6`) is implemented but **never called anywhere in the branch**. It exists
as a dead utility, presumably intended for future body-crop normalization. If shoulder
width were used as a body isolation signal (alongside the `isolation_score` from
`extract_clip_body_embeddings.py`), it would provide a keypoint-grounded filter
independent of neighborhood IoU. It is not used.

---

#### C. `src/face_embedder.py` (+70 lines â€” staged across multiple commits)

Three distinct changes, traceable to individual commits:

**1. Pitch added to `FaceEmbeddingResult` (both `InsightFaceEmbedder` and `AdaFaceEmbedder`)**

`pitch: float = 0.0` added to the dataclass. Both extractors now populate `pitch=float(f.pose[0])`.
Used by the face extractor's pitch gate (`FACE_MAX_PITCH=30.0Â°`).

**2. Bug A â€” Pose fallback (commit `28aa37e`, "Fix gallery enrollment broken by Bug A")**

The sequence reveals a logic error introduced and then patched:
- An earlier commit applied a strict "if `f.pose is None` â†’ return None" reject to
  `InsightFaceEmbedder.extract_best_face()`. This was correct for the match extractor
  (which loads `buffalo_l` with pose estimation).
- The same strict reject was mistakenly also applied to `AdaFaceEmbedder.extract_best_face()`,
  which loads InsightFace with `allowed_modules=["detection"]` â€” no pose estimator is loaded,
  so `f.pose` is **always None**. The result: gallery enrollment silently produced zero
  embeddings for all players. Commit `28aa37e` fixes this by reverting `AdaFaceEmbedder` to
  `yaw, pitch = 0.0, 0.0` when pose is unavailable.
- **Residual risk:** The gallery script (`prepare_adaface_players_db.py`) now uses a separate
  `det_app.get(bgr)` call with the full model to re-check yaw via `GALLERY_MAX_YAW=60.0Â°`.
  This means the gallery enrollment path runs two separate InsightFace inference calls per
  image (one via `AdaFaceEmbedder.extract_best_face()` for the embedding, one via
  `embedder.det_app.get(bgr)` for the yaw gate). If `embedder.det_app` was loaded with
  `allowed_modules=["detection"]` (no pose), the yaw gate's `det_faces[0].pose` is also
  None, silently skipping the yaw gate. No assertion checks that `det_app` was built with
  the pose module.

**3. `embed_aligned()` method added to both `InsightFaceEmbedder` and `AdaFaceEmbedder`**

Both embedders gain a method to compute an embedding from a pre-aligned 112Ã—112 crop without
re-running face detection. `InsightFaceEmbedder.embed_aligned()` iterates `app.models.values()`
looking for `hasattr(model, "get_feat")`. `AdaFaceEmbedder.embed_aligned()` directly normalises
and calls the `rec_model` forward pass. These bypass detection entirely. They are used by the
face extractor worker path where alignment is done in the CPU pool and only recognition runs on
the GPU. If `get_feat` is absent (e.g. non-standard InsightFace build), the InsightFace fallback
is `extract_best_face(aligned_112)`, which re-runs detection on a 112Ã—112 patch â€” the detector
was not designed for sub-face-sized crops and will likely produce unreliable results.

---

#### D. `src/prepare_adaface_players_db.py` (+33 lines)

Two additions:

**1. TTA (test-time augmentation) via horizontal flip**

For each enrolled player photo, the embedding is computed from the original AND a horizontally
flipped version. If the flip result has `det_score â‰¥ 0.3`, the embeddings are vector-averaged
and re-normalised before storing. This is a sound practice: horizontal flip is a natural
augmentation for faces (left/right symmetry). The det_score threshold of 0.3 is low enough to
accept marginal detections, but since this is gallery enrollment (not match extraction), one
bad flip embedding averaged in degrades the gallery vector for that player.

**2. Yaw gate at enrollment (`GALLERY_MAX_YAW=60.0Â°`)**

Rejects photos where the detected face yaw exceeds 60Â°. As noted under `face_embedder.py`
above: this gate silently fails if the pose module is not loaded into `det_app`. The failure
mode is that back-facing or strongly side-facing player enrollment photos pass through with
`yaw=0.0` (treated as frontal) and contaminate the gallery. No log line confirms whether the
yaw gate actually fired for any photo.

---

#### E. `requirements.runpod.txt` (new, 45 lines)

Reveals a BoxMOT compatibility note that is architecturally significant:

> "BoxMOT's built-in YOLO wrapper (boxmot track CLI) has known incompatibilities with
> ultralytics â‰¥8.3. This project is IMMUNE because we never call BoxMOT's YOLO code â€”
> `detect_yolo.py` runs YOLO11 separately and writes a parquet; `track_boxmot.py` only calls
> `tracker.update(numpy_array, frame)`."

This is the stated reason the detection and tracking are **decoupled into separate scripts**
rather than using BoxMOT's integrated CLI. It is an API-incompatibility workaround, not a
design-first decision. The implication: the `det_idx` join between detection and keypoint
parquets is the only coupling point between YOLO11 outputs and the tracker. If BoxMOT ever
fixes the YOLO integration, the two-parquet design would still be retained for the keypoint
join â€” but the workaround origin is not otherwise documented in the code.

Also notable: CLIP is pinned to `git+https://github.com/openai/CLIP.git` (no version pin).
This is a floating HEAD install. Any upstream change to the CLIP API or normalization
constants between pod provisioning runs could silently change embedding geometry. Parquets
from different pod runs may not be comparable.

---

#### F. Tracker iteration â€” per-commit reconstruction

The tracker went through three backends in 13 commits (June 3 â†’ June 12 2026):

| Era | Commits | Tracker | Outcome |
|---|---|---|---|
| Initial (`13abd52`) | 1 | DeepOCSORT (`track_deep_ocsort.py`) | Standalone, quickly replaced |
| DeepOCSORT via BoxMOT (`2be1e03`+4) | 5 | DeepOCSORT in `track_boxmot.py` | Tuned over 5 commits, then abandoned |
| OccluBoost first attempt (`21314f2`) | 3 | OccluBoost + raw CLIP ViT-B/16 | ReID weights wrong (raw encoder, not re-ID model) |
| OccluBoost rewrite (`eb8baf6`) | 1 | OccluBoost + `clip_msmt17.pt` | Reported 14 unique IDs on 300-frame test |
| BoostTrack attempt (`d71da4b`+3) | 4 | BoostTrack | All boost modes disabled in YAML tune commits, then reverted |
| Final OccluBoost + ReID disabled | 2 | OccluBoost, `with_reid=False` | Current branch tip |

**Key evidence from per-commit diffs:**

- **DeepOCSORT abandonment (inferred):** DeepOCSORT was switched to "for improved long-term
  stability" (`2be1e03`) but abandoned without an explicit failure commit. The transition to
  OccluBoost comes without a DeepOCSORT failure message; the OccluBoost commit message cites
  SportsMOT benchmark IDF1 (89.36 vs 79.59) as justification.

- **OccluBoost first attempt failed on weight format (`7c84646`, `44ca86d`):** The first
  OccluBoost attempt used `ViT-B-16.pt` â€” a raw TorchScript CLIP encoder, not a re-ID model.
  Commit `7c84646` added a `scripts/convert_reid_weights.py` to convert TorchScript â†’ state-dict.
  Commit `44ca86d` added a symlink. Commit `eb8baf6` ("rewrite tracker") explains the real fix:
  "ViT-B-16.pt is a raw CLIP encoder, not a ReID model; replaced with `clip_msmt17.pt`."
  Three commits were spent on a weight format problem before the correct model was identified.

- **BoostTrack was added (commit `d71da4b`) the same day as the OccluBoost rewrite** (both
  dated June 11, 08:43 and 09:36), suggesting BoostTrack was tried as an alternative
  immediately after. The three BoostTrack tune commits (`2e5a6f8`, `d1c2f14`, `3feabad`) all
  *disabled* boost features: shape boost (`sb`) disabled ("false merges in crowds"), velocity
  tracking (`vt`) disabled ("overshoots when players stop/turn"), two confidence-boost flags
  disabled ("over-boosting causes false ID merges"), `cmc_method=none`. After disabling all
  the features that distinguish BoostTrack from a plain IoU tracker, the branch reverted to
  OccluBoost.

- **ReID disabled via ISSUE-006 (inferred, no explicit failure commit):** The final state has
  `with_reid=False` and `embedding_off=True` hardcoded in both the YAML and the param
  verification dict. No commit explicitly names the failure; the closest is `53dd27e`
  ("switch to `osnet_ibn_x1_0_msmt17` as `clip_msmt17` does not exist in boxmot zoo"),
  suggesting a model download error. ISSUE-006 is referenced as "interim" â€” ReID was disabled
  as a workaround, not as a final decision, pending a domain-appropriate model.

- **Face extraction CPU/GPU flip-flop (`6b444b9` â†’ `89158c8`):** Commit `6b444b9` removed the
  multiprocessing pool entirely (`mp.Pool` â†’ list comprehension loop) after a CUDA deadlock.
  Commit `89158c8` then switched the now-sequential worker from
  `CPUExecutionProvider` back to `CUDAExecutionProvider`. The final state is: sequential
  (no pool), GPU inference. This is the opposite of the `p1-hardening` branch's design
  (pool + CPU), and is effectively a reversion to the pre-pooling architecture with GPU,
  plus the keypoint-guided crop logic on top. The parallelism experiment in `p1-hardening`
  was abandoned on `bodyreid` after five commits of instability.

---

#### G. Color fingerprints â€” created and deleted within the branch

`src/extract_color_fingerprints.py` was added in commit `5c837c1` (June 7) as a
48-dim 4-zone HS histogram extractor (zones: head 0â€“15%, torso 15â€“50%, legs 50â€“80%,
feet 80â€“100% of bbox height; 8-bin Hue + 4-bin Sat per zone = 12 Ã— 4 = 48 dims).
The Hungarian cost function at that point used a "0.3 face + 0.7 color" blend
(visible in the `fc846a4` overhaul comment: "CLIP body similarity score (50/50 blend â€”
was 0.3 face + 0.7 color)").

`extract_color_fingerprints.py` was deleted in commit `74a64d4` ("replace OSNet with
CLIP ViT-B/16") alongside `extract_body_embeddings.py`. The color histogram approach was
created, briefly used as the dominant (70%) signal, and then fully replaced by CLIP within
4 days (June 7 â†’ June 10). No commit message explains what went wrong with the color
approach. The replacement rationale ("CLIP ViT-B/16 â€¦ replaces OSNet") targets OSNet
specifically; the color fingerprint deletion is bundled without comment. This is a
significant finding: the 0.7-weight color signal was discarded without an explicit
documented failure, meaning the CLIP replacement hypothesis was adopted by analogy
(CLIP > color, generally) rather than from a measured failure of the color signal on
this specific dataset.

---


---

## Stage: reid

**Diff base:** `e5617bb` ("Updated readme + added docs to .gitignore") â€” the shared fork point.
`bodyreid` and `reid` are **siblings**; `reid` is NOT a descendant of `bodyreid`.
**Commits above fork point:** 28 (per `git log e5617bb..reid --oneline`).
**Scale:** 68 files changed, +15,656 / âˆ’2,004 lines â€” the largest single architectural addition in the repository.
**Active branch:** yes â€” this is the current working branch.

---

### Approach implemented

`reid` is a complete architectural pivot. Everything face-based â€” InsightFace detection,
AdaFace embedding, AdaFace gallery enrollment, the two-phase `extract_track_face_embeddings_fast.py`
runner â€” is deleted. BoxMOT's pre-built tracker backends (DeepOCSORT, BoostTrack, OccluBoost)
are replaced with a hand-written SORT-family tracker. The result is a custom nine-stage
**offline, checkpoint-based, detection-and-tracking pipeline** under `src/exp_det_track/`.

The pipeline entry point is `src/exp_det_track/run.py` (769 lines). Each stage reads the
previous stage's Parquet, does one job, writes its own Parquet, and is **idempotent** â€”
if the output file exists and `PIPELINE_FORCE_RERUN=False`, the stage is skipped.

---

#### Stage 1 â€” YOLO Detection (`stage_1_detect.py`, `detection/detector_adapter.py`)

`detector_adapter.py` (419 lines) wraps both the YOLO26 and YOLO11 families behind a
uniform `make_detector(backend, model_path, conf, img_size)` factory. The live config sets
`DETECTOR_BACKEND=yolo26`, `PLAYER_MODEL_PATH=models/yolo26l.pt` (non-pose, 53 MB), and
`IMG_SIZE=1920`. YOLO is moved from the bodyreid integrated `detect_yolo.py` into a clean
adapter layer so the detection backend is swappable without touching the downstream pipeline.

Batch size is **VRAM-driven** (`estimate_batch_size(img_size=IMG_SIZE)`) â€” `DETECT_BATCH_SIZE=4`
in config is not read by Stage 1 (confirmed unused, `PIPELINE_STATE.md` discrepancy 5).

**Output schema:** `stage_1_detections.parquet` â€” columns `frame_id i64, det_idx i64,
x1/y1/x2/y2 f32, conf f32`. No track IDs at this stage.

---

#### Stage 2 â€” Second-Pass NMS (`stage_2_nms.py`, 201 lines)

Runs `torchvision.ops.nms()` independently of YOLO's built-in NMS. Decouples NMS threshold
tuning from GPU inference: you can re-run Stage 2 in seconds without re-detecting.
Thresholds: `NMS_IOU_THRESH=0.5`, `NMS_CONF_THRESH=0.35`. Adds `nms_kept bool` column;
the full pre-NMS set is preserved for traceability.

**Output schema:** `stage_2_nms_detections.parquet` â€” same columns + `nms_kept bool`.
Stages 3/4 load only `nms_kept==True` rows.

---

#### Stage 2b â€” PRTreID Body Embedding Producer (`stage_2b_embed.py`, 713 lines)

A per-detection body embedding precompute stage inserted **between Stage 2 and Stage 3**,
gated by `REID_EMBED_ENABLED=False` (default off). Reads NMS-kept detections, crops full-res
frames, runs the PRTreID/BPBReID model, writes `stage_2b_embeddings.parquet`.

**Model:** PRTreID / BPBReID with HRNet-W32 backbone.
Checkpoint: `prtreid-soccernet-baseline.pth.tar` (Zenodo 10653453, ~396 MB, MD5
`9633825...`, 120 epochs on SoccerNet GSR, rank-1=73.5%, mAP=56.9%).
Architecture resolved from the checkpoint's embedded `yacs` CfgNode (`ckpt['config']`),
not from hardcoded defaults: `masks.parts_num=1`, `dim_reduce_output=256`,
`learnable_attention_enabled=False`, `pooling='gwap'`, `normalization='identity'`,
`last_stride=1`. This is a **single foreground-body embedding** (K=1), not the multi-part
(K=5+) version BPBReID is capable of. The SoccerNet baseline intentionally uses K=1.

**Crop preprocessing:** full-res frame â†’ bbox crop â†’ resize to `REID_INPUT_H x REID_INPUT_W`
= 384Ã—128 (stretched, not aspect-preserving) â†’ BGRâ†’RGB â†’ divide by 255 â†’ ImageNet
mean/std normalization â†’ float32 tensor. FP16 conversion happens **only at the storage
boundary**, not during inference. Min-crop height gate: `REID_MIN_BBOX_H=96 px`; detections
below this threshold produce a zero-filled embedding with `embed_valid=False` and
`embed_skip_reason='below_min_height'`.

**GPU-validated 2026-06-24 on RunPod A100-class pod:**
16,176 rows == NMS-kept count; 82.95% valid (`embed_valid=True`); zero NaN; unique
`(frame_id, det_idx)` keys asserted; VRAM peak 1.1 GB; model freed + `empty_cache()`
before return (0.8 GB residual); dim-mismatch assert present.

**Output schema:** `stage_2b_embeddings.parquet` â€”
`frame_id i64, det_idx i64, embedding list<f16>[256], part_visibility list<f16>[1],
embed_valid bool, embed_skip_reason str`.

**Critical gap:** Stage 2b output is currently **unconsumed**. Neither the tracker
(Stages 3/4) nor the stitcher (Stage 6) reads `stage_2b_embeddings.parquet`. The
embedding GPU compute produces zero benefit to tracking quality in current runs.

---

#### Stage 3 / Stage 4 â€” Forward and Backward Tracker

Both stages use the same `BoostTracker` class with identical config. The key difference is
the **direction of iteration**: Stage 3 processes frames 0â†’N (forward), Stage 4 processes
frames Nâ†’0 (backward). Both read from `stage_2_nms_detections.parquet` â€” no shared mutable
state â€” enabling concurrent execution.

**Concurrency model (`run.py`):**
- `CONCURRENT_TRACKER_PASSES=True` (default): Stages 3 and 4 run as **separate OS processes**
  (`multiprocessing.Process`). The parent joins both before reading results. Queue carries
  only `(stage_name, elapsed_s)` tuples â€” no DataFrames over IPC.
- `TRACKER_N_CHUNKS > 1`: Divides video into N segments, spawns 2N processes
  (N forward + N backward chunks). IPC design: **files-only** â€” chunk Parquets written to
  disk; queue carries only `(chunk_idx, pass_name, elapsed_s)`. All processes joined before
  queue is drained; exit codes checked after drain. This is an explicit deadlock-free IPC
  guarantee in the module docstring.

**Chunk ID namespace** (when N>1):
- `ID_BLOCK=1000`, `CHUNK_STRIDE=10000`, `BWD_OFFSET=100001`
- Forward, chunk c: IDs in `[c*10000+1, c*10000+1000]`
- Backward, chunk c: IDs in `[c*10000+100001, c*10000+101000]`
- Players at boundaries receive new IDs in the adjacent chunk â€” explicitly acknowledged in
  the module comment as "expected and handled by Stage 5 + Stage 6." Untested with N>1 in
  practice (`PIPELINE_STATE.md`).

**Backward-pass video read cache:**
Stage 4 iterates frames in reverse, so sequential `cv2.VideoCapture` seeks are frequent.
`_VideoFrameReader` in `stage_4_track_backward.py` uses a **150-frame block cache**:
on a cache miss, reads 150 consecutive frames forward from `cache_start` and caches them;
pops the requested frame (freeing it immediately). This amortises seek cost across 150-frame
windows while keeping RAM bounded.

**Track ID offset:** Stage 4 adds `TRACK_ID_OFFSET=100_000` to all backward-pass IDs to
prevent namespace collision with forward-pass IDs before Stage 5 merges them.

---

#### The Custom Tracker (`tracker/boosttrack.py`, `kalman_filter.py`, `matching.py`, `gmc.py`)

This is a ground-up reimplementation of the SORT family, not a wrapper around BoxMOT.

##### KalmanFilter (`kalman_filter.py`, 304 lines)

**State vector:** `[cx, cy, ar, h, vcx, vcy, var, vh]` (8-dim).
`cx, cy` = bounding box centre; `ar` = aspect ratio (w/h); `h` = height; velocity
components are their first-order time derivatives.

**Motion model:** Constant-velocity linear (`F = I_8 + dt*I_4` block in upper-right).
No acceleration term. `dt = 1.0` (one frame).

**Observation model:** Direct linear observation of `[cx, cy, ar, h]` (`H = [I_4 | 0_4]`).

**Covariance constants (from Deep SORT / BoT-SORT):**
- `_STD_WEIGHT_POSITION = 1/20` â†’ position std = (1/20)*h
- `_STD_WEIGHT_VELOCITY = 1/160` â†’ velocity std = (1/160)*h

**Initiation covariance:**
- Position diagonal: `(2 * STD_POS * h)^2` for cx, cy, h; `1e-2^2` for ar
- Velocity diagonal: `(10 * STD_VEL * h)^2` for vcx, vcy, vh; `1e-5^2` for var
- Initial velocity mean: `np.zeros_like(mean_pos)` â€” always zero-initialised

**Gain computation:** Cholesky solve (`scipy.linalg.cho_factor + cho_solve`) â€” numerically
stable, avoids explicit matrix inversion.

**ROCM velocity decay (from HybridSORT, AAAI 2024):**
In `Track.predict()`, before calling `_KF.predict()`:
```
if self.time_since_update > 0:
    decay = 0.85 ** self.time_since_update
    self.mean[4] *= decay   # vcx
    self.mean[5] *= decay   # vcy
```
This damps horizontal velocity geometrically per missed frame. At t=1: Ã—0.85; t=3: Ã—0.61;
t=5: Ã—0.44. Vertical velocity (vh) and aspect-ratio velocity (var) are **not damped** â€”
only cx/cy components.

**Shared stateless instance:** One `KalmanFilter` object (`_KF = KalmanFilter()`) is
instantiated at module level and shared across all `Track` instances. The filter is
**stateless** â€” state (mean, covariance) is passed in/out on every call.

##### BoostTracker â€” Per-Frame Update (`boosttrack.py`, 323 lines)

Per-frame update sequence (7 steps):

1. **Kalman predict** all alive tracks (including tentative and lost).
2. **GMC warp** â€” if `ORB_GMC` is provided and returns a non-identity affine warp, applies
   it to `cx, cy` components of each track's Kalman mean. Only cx and cy are updated; ar, h,
   and velocity components are left unchanged. The GMC is also called even when no tracks
   exist, to advance its internal frame state.
3. **Cascade matching** â€” two-tier:
   - **Confirmed pool**: tracks with `total_hits >= min_hits` (uses `is_previously_confirmed()`,
     not `is_confirmed()`). Fix from commit `a357cf8`: a track that missed one frame stays
     in the confirmed pool rather than dropping to tentative, preventing re-confirmation lag.
   - **Tentative pool**: remaining non-dead tracks.
   - `cascade_match()` matches confirmed first, then runs a second-pass Hungarian on the
     unmatched residual with tentative tracks.
4. **Update matched tracks** â€” Kalman update + hit counters.
5. **Mark unmatched tracks** â€” `mark_missed()` resets `hit_streak=0`.
6. **Spawn new tracks** for unmatched detections â€” each gets the next sequential `_next_id`.
7. **Kill dead tracks** â€” remove tracks with `time_since_update > max_age`.

**Output filter:**
- During startup (`frame_count <= min_hits`): output all tracks with `time_since_update==0`
  (grace period for early frames).
- Normal: output only tracks with `is_confirmed(min_hits) and time_since_update==0`.
  Confirmed = `hit_streak >= min_hits` (consecutive, not total).

**Config defaults:** `TRACKER_MAX_AGE=60`, `TRACKER_MIN_HITS=3`, `TRACKER_IOU_THRESH=0.3`.

##### Matching Cost â€” HMIoU + Soft BIoU (`matching.py`, 359 lines)

**HMIoU (Height-Modulated IoU):**
```
HMIoU(t, d) = IoU(t, d) Ã— (min(h_t, h_d) / max(h_t, h_d))
```
The height ratio term penalises depth mismatches â€” a near-camera player (large box) being
matched to a far-camera player (small box) gets a lower effective IoU even if they spatially
overlap. In football's wide-angle single-plane view, box height is a reliable depth proxy.

**Soft BIoU (Buffered IoU, from BoostTrack++):**
For track-detection pairs where `HMIoU=0` but centroids are within `BIOU_FRAC * h` of each
other, a small positive similarity (`BIOU_SIM=0.08`) is assigned. Constants:
- `_BIOU_FRAC = 0.25` (buffer = 25% of each box's own height; self-scaling with zoom level)
- `_BIOU_SIM = 0.08` (must be < `TRACKER_IOU_THRESH=0.3` to avoid forcing matches)

Calibrated from 884K real detections: `exp_02` median h=139 px (buffer~35 px);
`exp_test` median h=94 px (buffer~23 px).

**Assignment:** Hungarian (`scipy.optimize.linear_sum_assignment`) on cost = `1 - similarity`.
Matches with similarity < `iou_thresh=0.3` are rejected (unmatched).

##### ORB-GMC (`gmc.py`, 279 lines)

Uses `cv2.ORB_create` + `cv2.FastFeatureDetector_create` on a downscaled frame
(`ORB_GMC_DOWNSCALE=4.0`, giving ~270Ã—480 px search space). Estimates an affine warp via
`cv2.estimateAffinePartial2D` (RANSAC). Applied in Stage 3/4 to shift Kalman-predicted
box centroids before each IoU matching step.

The `warp_predicted_boxes()` function applies the affine to the stacked cx/cy mean vector:
it transforms each `(cx, cy)` pair through the 2Ã—3 matrix and writes the result back to
the track's mean in-place. Velocities and aspect ratio are unchanged.

---

#### Stage 5 â€” Forward/Backward Merge (`stage_5_merge_tracks.py`, 486 lines)

Merges the two track sets (forward from Stage 3, backward from Stage 4) into a single
canonical track space using **mean per-frame IoU + Hungarian assignment**.

**Algorithm:**
1. Build per-track `{frame_id â†’ [x1,y1,x2,y2]}` lookup dicts for both passes.
2. For each `(fwd_id, bwd_id)` candidate pair, compute:
   - `shared_frames` = intersection of the two tracks' active frame sets
   - `mean_iou` = average IoU across shared frames (vectorised per-frame IoU)
   - `overlap_ratio` = `len(shared_frames) / max(len(fwd), len(bwd))`
   - If `overlap_ratio < MERGE_MIN_OVERLAP_RATIO=0.3`: skip (insufficient temporal overlap)
   - Cost entry = `1 - mean_iou`
3. Hungarian assignment on the cost matrix. Accept pairs where `mean_iou >= MERGE_IOU_THRESH=0.25`
   (lowered from 0.35 after 6 borderline orphan tracks were observed at 0.35).
4. Unmatched backward tracks are assigned IDs starting at `ORPHAN_ID_START=200_001`.
5. `box_source='original'` column added to all rows.

The Stage-5 orphan namespace (`200_001+`) is the **suspected origin** of ghost IDs
like `#200025` observed in the event log, though this is listed as unconfirmed in
`PIPELINE_STATE.md` (open item: "one grep to confirm").

---

#### Stage 6 â€” AFLink Stitching (`stage_6_aflink.py`, `postprocess/aflink.py`, 517 lines)

Offline tracklet association. **Not appearance-based** â€” the original StrongSORT trained MLP
is replaced with a purely geometric/temporal heuristic scoring function.

**Algorithm:**
1. Build `TrackletSummary` for each track: `start_frame`, `end_frame`, first/last centroid
   `(cx, cy)`, first/last bounding box area.
2. Enumerate ordered candidate pairs `(A ends before B starts)` that pass three pre-filters:
   - Temporal gap: `0 < (B.start - A.end) <= AFLINK_MAX_GAP_FRAMES=60`
   - Spatial distance (last centroid of A â†’ first centroid of B): `<= AFLINK_MAX_DIST_PX=100 px`
   - Size ratio `(area_A_last / area_B_first)` in `[0.5, 2.0]`
3. Score accepted candidates:
   ```
   spatial_proximity  = 1 - dist / AFLINK_MAX_DIST_PX
   temporal_proximity = 1 - gap  / AFLINK_MAX_GAP_FRAMES
   size_consistency   = 1 - |area_A - area_B| / max(area_A, area_B)
   score = (spatial_proximity + temporal_proximity + size_consistency) / 3
   ```
4. Accept pairs where `score >= AFLINK_SCORE_THRESH=0.5`.
5. **Greedy assignment** (score descending): each tracklet's tail (A) or head (B) can be
   claimed at most once. Lower track_id wins when merging.
6. Write relabelled DataFrame with same schema as input.

`architecture.md` describes Stage 6 as "appearance-based linkage" â€” this is **incorrect**.
`PIPELINE_STATE.md` documents this as Discrepancy 2. No embedding or CNN is loaded in Stage 6.

---

#### Stage 7 â€” Backfill (`stage_7_backfill.py`, 720 lines; four sub-modules)

Fills gaps in track coverage â€” frames where a confirmed track has no box. Four sub-methods
chained in order, each independently toggleable:

| Sub-method | Module | Lines | Default | Trigger |
|---|---|---|---|---|
| 7a â€” linear interpolation | `backfill_interp.py` | 561 | ON | `BACKFILL_INTERP_ENABLED=True` |
| 7b â€” bidirectional Kalman | `backfill_kalman.py` | 733 | ON | `BACKFILL_KALMAN_ENABLED=True` |
| 7c â€” YOLO re-detect | `backfill_redetect.py` | 1054 | OFF | CLI `--enable-redetect` only |
| 7d â€” optical flow | `backfill_optflow.py` | 993 | OFF | CLI `--enable-optflow` only |

All synthetic rows carry `is_synthetic=True`, `box_source` = `'interp'|'kalman'|'redetect'|'optflow'`.

**7b â€” Bidirectional Kalman (`backfill_kalman.py`):**
For each gap (consecutive missing frames within a confirmed track):
- **Forward leg:** init `KalmanFilter` from `last_known_frame`'s box (zero initial velocity).
  Predict `gap_len` steps forward â†’ `fwd[1..gap_len]`.
- **Backward leg:** init `KalmanFilter` from `next_known_frame`'s box (zero initial velocity).
  Predict `gap_len` steps backward â†’ `bwd[gap_len..1]`.
- **Linear blend:** for step s (1-indexed from last_known): `t = s / (gap_len + 1)`;
  `blended = (1-t)*fwd[s] + t*bwd[gap_len+1-s]`. 100% forward at gap start, 100% backward
  at gap end.
- `conf` = mean of boundary-frame confidences.
- **Camera pan warning** in docstring: the Kalman in 7b uses zero initial velocity and no
  GMC compensation. During hard pans the predicted trajectory drifts. Module recommends 7c
  (redetect) for gaps during pans â€” but 7c is off by default.

**Config dead-end:** `BACKFILL_REDETECT_ENABLED` and `BACKFILL_OPTFLOW_ENABLED` are defined in
`config.py` but **not read by `run.py`**. `run.py` passes `enable_redetect=run_redetect` and
`enable_optflow=run_optflow` from CLI flags only (default `False`). Setting the env var has
no effect. Documented as Discrepancy 3 in `PIPELINE_STATE.md`.

**Synthetic flag preservation:** `stage_7_backfill.py` snapshots `is_synthetic=True` rows
before calling each sub-method, then restores any that the sub-method accidentally reset to
`False`. This ensures that earlier sub-methods' synthetic rows are not overwritten by later
sub-methods.

---

#### Stage 8 â€” GSI Smoothing (`stage_8_smooth.py`, 443 lines; `postprocess/gsi.py`, 565 lines)

Applies **Gaussian-Smoothed Interpolation (GSI)** from StrongSORT per track:

1. **Densify:** create a consecutive integer frame grid from `min_frame` to `max_frame`,
   inserting `NaN` at missing frames.
2. **Linear interpolate:** `pandas.DataFrame.interpolate(method='linear', limit_direction='both')`
   fills all NaN positions.
3. **Gaussian smooth:** 1-D Gaussian kernel with half-width `tau` (`GSI_TAU=10` frames;
   kernel length `2*tau+1 = 21` frames). Uses a "valid divisor" boundary trick:
   `smoothed = convolve(signal, kernel) / convolve(ones, kernel)` to avoid edge attenuation.
4. **Trim:** keep only rows whose `frame_id` was in the original input.
5. **Preserve metadata:** `is_synthetic`, `box_source`, and `conf` are copied verbatim â€”
   GSI does not alter metadata or confidence values.

`SMOOTHING_METHOD` also accepts `'rts'` and `'spline'` but both raise `NotImplementedError`
(`stage_8_smooth.py:52-58`). Only GSI is functional.

---

#### Stage 9 â€” Final Emit (`stage_9_emit.py`, 556 lines)

Adds `track_confidence f32` â€” a per-track reliability score computed as the **mean
detection confidence of original (non-synthetic) rows only**:
- If all rows are synthetic (orphan backward-pass tracks): falls back to unweighted mean
  of all conf values (with a warning log).
- `track_confidence` is broadcast to every row by merging on `track_id`.

**Validation gates (run_emit):**
1. Required columns present.
2. No NaN in `track_confidence`.
3. No NaN in coordinate columns.
4. Out-of-bounds warning (not hard error) for boxes outside 1920Ã—1080.

---

### Commit timeline and iteration sequence

| Commit | Message (abbreviated) | What it reveals |
|---|---|---|
| `1a96867` | "promote face_extract package as sole face pipeline, delete old flat extractor" | Complete deletion of face-based subsystem |
| `ed551b0` | "swap YOLO11l-pose to YOLO26l-pose with clean adapter layer" | Detector swap + adapter abstraction introduced |
| `f336997` | "restructure pipeline into specific stages and consolidate config" | Initial 9-stage scaffold |
| `c1f6077` | "standalone now" | Pipeline made independently executable |
| `8236338` | "Switch to yolo26l non-pose, imgsz=1920, remove keypoints" | Pose skeleton dependency fully dropped |
| `31787a6` | "Update .env.example with new model defaults" | Config consolidation |
| `f75af6c` | "added YoloV26L online detector" | Detector adapter extended |
| `1ffd0f2` | "Session 3+4: tracker core, stage3 forward, stage4 backward" | Core tracker built in one session |
| `830b5d8` | "stage_5: forward/backward IoU+Hungarian merge + HMIoU tracker upgrade" | Merge logic + HMIoU cost function |
| `d1e17ef` | "AfLink" | Stage 6 heuristic AFLink stitcher |
| `1bc8d1f` | "Backfill" | Stage 7 interp+Kalman backfill |
| `20c07c4` | "gsi added" | Stage 8 GSI smoothing |
| `bc99c9b` | "Updated config" | Config consolidation |
| `1bd8d81` | "Req" | Requirements pinning |
| `58b8247` | "Test scripts" | Scratch test harnesses |
| `d7dd8cd` | "chore: cleanup" | Cleanup |
| `ac45eb7` | "add chunk-parallel tracker for stages 3+4" | Chunk-parallel orchestrator + runner |
| `3999daa` | "fix: TypeError None-int in chunk runner seek logic" | Seek ternary-precedence bug fixed |
| `7b7080d` | "fix: backward chunk pass must always seek" | Backward seek correctness |
| `0aa3c38` | "implement O(1) mini-RAM cache for backward tracker passes" | 150-frame block cache |
| `c399e4b` | "tracker: ROCM velocity decay + Soft BIoU + GMC speedup + config tuning" | ROCM decay, BIoU, GMC downscale 2â†’4 |
| `a357cf8` | "fix(tracker): keep previously-confirmed tracks in the confirmed cascade pool" | Fix for re-confirmation lag |
| `45a5fdf` | "feat(reid): Stage 2b PRTreID/BPBReID embedding precompute (producer, gated off)" | PRTreID producer built |
| `b817b86` | "chore(reid): pod bring-up runbook + S3 input-sync helper for Stage 2b" | RunPod ops tooling |
| `6a8278c` | "chore(reid): sync ReID weights via S3 + root pod runbook" | Weight distribution |
| `44ae64b` | "chore(reid): pod preflight dependency + pipeline-readiness check" | `preflight_check.py` |
| `db284c1` | "fix(reid): prtreid needs monai/wandb/tensorboard at import" | Dependency fix |
| `d4227cd` | "fix(deps): pin numpy<2 (torch 2.2 base image)" | Numpy ABI compatibility |
| `b65c4c1` | "fix(reid): Stage 2b float16 parquet write â€” pass np.float16 rows, not .tolist()" | PyArrow float16 fix |

Pattern: the 9-stage pipeline infrastructure (Stages 1â€“9) was built in approximately 14
commits spanning one session (`1ffd0f2` through `58b8247`). The following 14 commits are
refinements, bug fixes, and Stage 2b addition â€” not new pipeline stages.

---

### Stated or inferable hypothesis

**From commit messages (explicit):**

- `f336997` ("restructure pipeline into specific stages"): multi-stage offline pipeline
  separates concerns that were entangled in the bodyreid jobs pipeline. Each stage is
  independently re-runnable from checkpoint.
- `8236338` ("remove keypoints from detect.py"): face detection and pose skeleton
  extraction are dropped wholesale. The implicit hypothesis: identity association can be
  achieved without facial biometrics.
- `45a5fdf` ("Stage 2b PRTreID/BPBReID embedding precompute"): the commit explicitly names
  the SoccerNet GSR / CVPRW 2024 checkpoint. Hypothesis: a model trained on broadcast
  football footage will generalise better than CLIP ViT-B/16 adapted for body re-ID without
  any sport-domain fine-tuning.
- `c399e4b` ("ROCM velocity decay + Soft BIoU + GMC speedup"): references HybridSORT
  AAAI 2024 and BoostTrack++ explicitly. Hypothesis: exponential velocity decay + near-miss
  BIoU softening reduces ID switches during partial occlusions more than the binary 0.5Ã—
  SORT decay.
- `a357cf8` ("keep previously-confirmed tracks in confirmed cascade pool"): fix for a
  specific failure class where a confirmed track that missed one frame fell to the tentative
  pool and lost priority in cascade matching, allowing a new detection to spawn a duplicate
  track. Fix changes the cascade criterion from `is_confirmed()` (streak-based) to
  `is_previously_confirmed()` (total-hits-based).
- `0aa3c38` + `ac45eb7`: forward + backward passes catch complementary track fragments.
  Hypothesis: a player disappearing from the forward pass (e.g. behind a referee) may be
  caught by the backward pass from the re-appearance end; Stage 5 resolves the two fragments
  into a single consistent track ID.

**Inferred from diff, not stated in commits:**

- Dropping InsightFace face detection, AdaFace gallery, and BoxMOT in favour of a
  hand-written tracker implies the acknowledged failure mode from bodyreid â€” faces ~15â€“18 px
  at p50, too small for reliable face-based identity â€” was not recoverable within that
  architecture. No commit says "face too small"; the deletion of the entire face subsystem
  without comment implies it was a shared understanding by this point.
- `AFLINK_MAX_GAP_FRAMES=60` exactly matches `TRACKER_MAX_AGE=60`. This symmetry implies
  the hypothesis that re-entrant players who drop out of the tracker for up to 2 seconds
  should be re-stitchable by the geometric AFLink scorer. The parameter choice was not
  stated as a deliberate design target but is visible from the value alignment.
- The backward-pass architecture implies awareness of the minimum-hits confirmation latency
  problem: with `min_hits=3`, a player who enters at frame F and exits at frame F+2 is
  never output by the forward pass. The backward pass confirms the same player from their
  exit end and Stage 5's merge recovers the 3-frame window the forward pass missed.
- Stage 2b being built as "producer only, gated off" implies the team recognised that
  wiring an unconsumed embedding model into the live pipeline path would be premature â€” the
  consumer design (how to blend cosine similarity into the HMIoU cost matrix) was deferred
  to a later session.

---

### Concrete limitations found in the code

**1. Kalman filter: constant-velocity with no acceleration term.**
`kalman_filter.py` uses `F = I + dt` (constant-velocity). Football players accelerate
and decelerate on 3â€“8 frame timescales (0.12â€“0.32 s at 25 fps). Under occlusion the
predicted box drifts linearly at the last observed velocity. ROCM decay (`0.85^t`) attenuates
velocity but from whatever instantaneous value existed at the last detection â€” a player
sprinting into a screen will have a decayed prediction pointing in the wrong direction.
The constants `_STD_WEIGHT_POSITION=1/20` and `_STD_WEIGHT_VELOCITY=1/160` are from the
original Deep SORT pedestrian domain and have not been recalibrated for football footage.

**2. Kalman initiation: zero velocity assumption.**
`KalmanFilter.initiate()` always sets `mean_vel = np.zeros_like(mean_pos)`. A player
running at ~8 m/s in pitch-space moves approximately 50â€“70 px/frame at standard broadcast
zoom. After one Kalman predict step from zero velocity, the predicted box is 50â€“70 px from
the actual position. If the next detection lands outside the Kalman gate (Mahalanobis
distance > `CHI2INV95[4]=9.49`), the tracker may spawn a duplicate rather than continuing
the existing track. This is most severe for fast-moving players at the start of a new track
(first frame hit only, before velocity estimates build up).

**3. ROCM decay: only cx/cy are damped, not vy or vh.**
In `Track.predict()`, only `mean[4]` (vcx) and `mean[5]` (vcy) are decayed:
```python
self.mean[4] *= decay   # vcx only
self.mean[5] *= decay   # vcy only
```
`mean[6]` (var â€” aspect-ratio velocity) and `mean[7]` (vh â€” height velocity) are not
decayed. In practice `var` and `vh` are small, but during zoom changes or players
moving toward/away from camera, this asymmetry means height predictions drift while
centroid predictions stabilise.

**4. Stage 2b: embedding unconsumed, quality gain = zero today.**
Stage 2b is GPU-validated and parquet-written, but no downstream module reads it. The
`REID_EMBED_ENABLED` gate is `False` by default. Until a consumer is built (Aâ†’3 in
`REID_BUILD_SPEC.md`), every Stage 2b run wastes GPU time. The two P0 items from
`FINDINGS_AND_DECISIONS.md` (OCCLUSION ~28%, REENTRY ~29% of tracked error) remain
entirely unaddressed by the current pipeline.

**5. Stage 2b: `num_parts=1` is a deliberate SoccerNet baseline choice, but limits occlusion handling.**
BPBReID's multi-part decomposition (K=5+) is designed precisely for partially occluded
players â€” each body part gets a separate embedding, and visibility scores gate which parts
are used in similarity. With K=1, the single foreground embedding is degraded by occlusion
in the same way a global descriptor is. If the 17% below-height-gate crops correspond
disproportionately to partially occluded players (the most important case for appearance
re-ID), the valid-crop rate understates the effective coverage.

**6. Stage 2b: direct stretch resize to 384Ã—128, not aspect-preserving.**
All crops are stretched to the fixed `REID_INPUT_HÃ—REID_INPUT_W=384Ã—128` ratio. A player
in a very wide stance (width >> height) will have their appearance distorted significantly.
The SoccerNet baseline was presumably trained on similarly resized crops, so the model is
conditioned on this distortion â€” but mismatches between training-time and inference-time
aspect ratios of the same player across frames may degrade similarity scores. No padding or
letterbox resize is applied.

**7. Stage 5 merge: mean IoU is unstable at short temporal overlaps.**
`MERGE_MIN_OVERLAP_RATIO=0.3` accepts pairs where as few as 30% of frames overlap.
For typical track lengths of 30â€“60 frames, this can be as few as 9â€“18 shared frames.
Mean IoU over 9 frames has high variance â€” a single frame where the Kalman prediction
diverges from the backward pass (because the two trackers have different velocity estimates
at that point) can pull the mean below `MERGE_IOU_THRESH=0.25` and produce an orphan
backward track. The lowering of the threshold from 0.35 to 0.25 mitigated this for 6
observed cases but increases the risk of false merges near the new threshold.

**8. Stage 6 AFLink: raw pixel centroid distances are not camera-pan-compensated.**
The spatial distance filter (`AFLINK_MAX_DIST_PX=100 px`) is applied to raw pixel
centroids. At a moderate pan rate of 5â€“10 px/frame over a 60-frame gap (the max AFLink
window), a player stationary on the pitch has moved 300â€“600 px in camera space. This
means genuine re-entries after a camera pan that sweeps the view will be rejected by the
spatial filter. The `aflink.py` docstring explicitly acknowledges this: "For a high-pan
match, raise AFLINK_MAX_DIST_PX in config." But raising it also increases the false-match
rate between nearby players. The ORB-GMC compensates for pan during active tracking in
Stages 3/4 but produces no pan-correction estimate for Stage 6.

**9. AFLink scoring: equal-weight geometric heuristic cannot distinguish crossing players.**
The three scoring components are averaged `1/3` each. No appearance signal is included.
When two players cross paths and re-enter the same region after a gap, both candidate
tracklets may pass all three pre-filters with similar scores. The greedy assignment picks
the geometrically nearest, with no way to verify identity. In football, crossings are
common (contested ball situations, set pieces). This is precisely the P0 REENTRY class
that Stage 2b embeddings were built to address â€” but the consumer doesn't exist yet.

**10. TRACKER_MAX_AGE=60: ghost tracks persist 2.4 s without detection.**
In an offline pipeline, 60-frame ghost tracks are tolerable because Stage 5 and Stage 6
are designed to correct orphan tracks post-hoc. However, 60-frame ghosts add false rows to
the Stage 5 cost matrix â€” more orphan backward tracks inflate the Hungarian matrix and
increase the chance of incorrect merges when a ghost track's Kalman extrapolation
happens to overlap a different real player's backward track position.

**11. Chunk-parallel tracker: seam identity fragmentation is unresolved.**
The chunk runner comment explicitly states: "Players at chunk boundaries will receive new
track IDs in the adjacent chunk. This is expected and handled by Stage 5 (Hungarian merge)
and Stage 6 (AFLink stitching)." However, Stage 5 merges forward and backward passes
**within the same chunk** â€” it has no mechanism to merge a forward track from chunk N with
a forward track from chunk N+1. Stage 6 AFLink may stitch across chunk boundaries if the
temporal and spatial gaps fall within the configured limits, but this depends on the chunk
size vs `AFLINK_MAX_GAP_FRAMES=60`. For short chunks, players active at boundaries will
have fragmented track IDs in the final output. `TRACKER_N_CHUNKS=1` (default) avoids the
problem entirely; N>1 is listed as untested in `PIPELINE_STATE.md`.

**12. Backfill 7c/7d config dead-end.**
`BACKFILL_REDETECT_ENABLED` and `BACKFILL_OPTFLOW_ENABLED` in `config.py` are not read
by `run.py`. Only the CLI flags `--enable-redetect` and `--enable-optflow` (default `False`)
control sub-methods 7c and 7d when running through the standard orchestrated entry point.
Setting the env var has no effect. Documented as Discrepancy 3 in `PIPELINE_STATE.md` but
not yet fixed. The config keys exist, mislead operators, and should either be wired or removed.

**13. Stage 9 track_confidence is mean raw detection confidence â€” not calibrated.**
`compute_track_confidence()` uses `mean(conf)` of original-rows-only. YOLO confidence
scores are uncalibrated logits (not posterior probabilities), and their magnitude varies
with model checkpoint, NMS threshold, and player size. A high-confidence orphan backward
track and a low-confidence but correctly-merged forward+backward track may receive nearly
identical `track_confidence` values. The score is useful as a relative signal within one
run but not as an absolute reliability threshold.

---

### System-level architectural decisions with open questions

**Face pipeline status:** The `src/face_extract/`, `src/core/face_embedder.py`, and
`src/merge_render/` packages **remain in the repository** in the `reid` branch.
`requirements.prod.txt` includes face-related dependencies. `PIPELINE_STATE.md` notes
the face/body ReID identity pipeline as "out of scope" for the 9-stage tracker. The
9-stage pipeline is the **tracking** layer only; face-based identity assignment
(matching tracks to player rosters) is still the intended role of the retained face code.
The two subsystems are **parallel** pipelines, not merged.

**architecture.md describes AFLink (Stage 6) as "appearance-based."** This contradicts
the actual implementation (pure geometric heuristic). `PIPELINE_STATE.md` flags this as
Discrepancy 2. Any external reader of `architecture.md` will have a materially wrong
understanding of Stage 6's current capability.

**The two-Parquet design from the BoxMOT API workaround is retained.** The bodyreid
`requirements.runpod.txt` comment ("BoxMOT's YOLO wrapper has known incompatibilities with
ultralytics â‰¥8.3; this project is IMMUNE because we call YOLO separately") is the origin
of the separated detection+tracking design. In the `reid` branch, BoxMOT is gone, but
the same detect-separately-then-track design is maintained â€” now as an intentional
architectural choice (offline detection enables the forward/backward pass pattern).

---

### Why this stage likely transitioned / current status

**Status:** `reid` is the **active branch**. No successor branch exists. The pipeline is
operationally complete and GPU-validated end-to-end on RunPod A100 hardware for Stages 1â€“9.
Stage 2b embedding producer is validated and wired (gated off).

**What remains unbuilt (from `FINDINGS_AND_DECISIONS.md`):**

| Priority | Item | Status |
|---|---|---|
| P0 | In-tracker appearance cost (embedding â†’ Stage 3/4 HMIoU blend) | Not started â€” blocked on consumer design |
| P0 | Appearance-augmented AFLink + face-gallery re-entry | Not started â€” blocked on Stage 6 consumer |
| P1 | Stage 2b crop pipeline (embedding producer) | **DONE (2026-06-24)** |
| P1 | Lifecycle/max_age + appearance-gated re-acquisition | Not started |
| P2 | ORB-GMC loud failure logging | Not started |
| P3 | Disambiguate "Stage-5 chunk seam" ghost ID tag | Not started (one grep needed) |
| Parked | Homography repair | Separate branch, not blocking |

The two P0 items together own approximately **57% of the measured tracking error budget**
(OCCLUSION ~28% + REENTRY ~29%). Both are blocked on the same missing component: the
Stage 2b embedding consumer. The embedding infrastructure is built and tested; the quality
improvement it targets has not yet been realised in any run.

**Why this branch has not "ended" (unlike prior stages):**
Earlier stages (`experiment/post-analysis`, `faster/p1-hardening`, `bodyreid`) each
reached a point where the approach was exhausted and a new branch was started. The `reid`
branch is mid-execution on a planned roadmap (`REID_BUILD_SPEC.md` specifies Aâ†’1 through
Aâ†’5). Aâ†’1 (embedding producer) is done. Aâ†’3 (tracker consumer) is the next planned step.
The branch transitions when either (a) the appearance-augmented pipeline reaches a
satisfactory tracking quality metric, or (b) the embedding-blending approach is found to
be insufficient and a new architectural hypothesis is required.

**Three open questions that determine whether the current architecture succeeds or pivots:**
1. Whether a single `(num_parts=1, embed_dim=256)` SoccerNet-baseline body embedding
   at 384Ã—128 crop resolution has sufficient inter-player discriminability for grassroots
   football footage â€” where players wear random clothes (higher variance than kits, an asset)
   but the video is broadcast-zoom (lower resolution than SoccerNet's controlled cameras).
   rank-1=73.5% on SoccerNet does not directly predict discriminability on this footage.
2. Whether a heuristic geometric AFLink can be augmented with an appearance similarity
   term (cosine distance on Stage 2b embeddings) without retraining a linkage MLP.
   The `score_pair()` function is documented as pluggable for this purpose.
3. Whether the Stage 5 forward/backward merge successfully eliminates ghost-track
   fragmentation caused by `TRACKER_MAX_AGE=60`, or whether the orphan `200_001+` namespace
   persists into the final output as identity-fractured ghost tracks.

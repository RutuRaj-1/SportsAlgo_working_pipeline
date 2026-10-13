# Football Vision — Pipeline Redesign Instructions
## Identity Merge System: From Scratch

---

## 0. Why This Document Exists

The current merge pipeline has three compounding problems:

1. **Face extraction is feeding ~75% noise** into the vote tally (yaw bug, body false-fires, low blur gate)
2. **Color fingerprints are not discriminative** for casual clothing — 3 reds, 2 blacks, various blues means `color_sim()` scores between different players are nearly identical, making the Hungarian matrix degenerate
3. **OSNet body embeddings** are out-of-distribution for overhead/panoramic footage of casual-clothing players and remain debug-only

The redesign replaces color fingerprints with CLIP full-body embeddings, fixes the face extraction to produce genuinely usable crops, simplifies the negative graph to its one reliable constraint, and restructures the merge stages into a logical order.

---

## 1. Canonical Pipeline Execution Order

This is the correct order. Everything operates on **raw tracks** (BoxMOT output), not on merged tracks, until the merge step itself.

```
1. yolo_detect.py           → detections_{MATCH_ID}.parquet
2. track_boxmot.py          → players_{MATCH_ID}.parquet         (raw track IDs, many)
3. extract_face_embeddings.py   → track_face_embeddings_{MATCH_ID}.parquet
4. extract_clip_body_embeddings.py  → clip_body_embeddings_{MATCH_ID}.parquet
5. merge_tracks.py          → merged_tracks_{MATCH_ID}.parquet   (track_id → player_id)
```

**Do not run face/body extraction after merging** (circular dependency). The one exception is the optional `FACE_CANONICAL_POOL` re-run for post-merge validation only — never used as input back into merge.

**Delete / retire:**
- `extract_color_fingerprints.py` — retired entirely
- `extract_body_embeddings.py` (OSNet) — replaced by `extract_clip_body_embeddings.py`
- `COLOR_FINGERPRINTS_PATH` references in `merge_tracks.py`

---

## 2. Face Embedding Extraction — Full Redesign

### 2.1 The Core Problem With the Current Approach

Three bugs cause ~75% of extracted crops to be noise:

**Bug A — yaw=None silent passthrough.** When InsightFace detects a back-of-head or profile, `pose` often returns `None`. The current code defaults `yaw = 0.0`, which passes the 45° gate as if frontal. Every dark blurry side-profile you see in the crop images comes from this path.

**Bug B — Body false-fires.** InsightFace detects torso/clothing patterns as faces (see the orange jersey crop `T298_F36371`). It passes `det_score`, `min_face_size`, AND `blur_score` because clothing has enough texture. No sanity check exists to catch this.

**Bug C — Blur gate set too low.** `FACE_MIN_BLUR_SCORE = 15.0` in the batched path allows near-uniform dark crops through. Laplacian variance on a noisy dark image can exceed 15 while still being useless for recognition.

### 2.2 Candidate Frame Selection — Redesign

**Current behavior:** Select top-K frames by `bbox_h`, spread across `FACE_CANDIDATE_TEMPORAL_BINS` bins. Simple and fast but blind to quality.

**New approach — ranked candidate selection per track:**

For each track, score every frame with a composite isolation-quality score:

```
frame_score = bbox_h × isolation_weight × stability_weight

bbox_h:           raw bbox height in pixels (bigger = closer = better face resolution)

isolation_weight: 1.0 if no neighbor bbox overlaps this player's bbox by > 5% IOU
                  0.0 otherwise (completely skip occluded frames)
                  (the body extractor already computes this — reuse the same logic)

stability_weight: computed per-frame as 1 / (1 + velocity)
                  velocity = Euclidean distance in cx/cy from previous frame
                  Low velocity → player is relatively stationary → less motion blur
                  Compute over a 3-frame rolling window
```

Divide the track timeline into `N_BINS = 5` equal temporal segments. Within each bin, take the top-scoring frame only. This gives exactly 5 candidate frames per track, selected for size + isolation + low motion. You get temporal spread without the wasteful 3-head-fraction attempts per frame.

**Why this reduces false negatives:** You are now preferring frames where the player is close (large bbox), not being occluded, and momentarily stationary. These are exactly the conditions under which a frontal face is most likely visible. The current approach misses these because it just picks large bboxes regardless of motion state or occlusion.

### 2.3 Head Crop Strategy — Replace Fixed Fractions

**Current behavior:** Try `HEAD_FRACS = [0.25, 0.45, 0.60]` — crop the top 25%, 45%, 60% of the bbox and attempt face detection on each. First hit wins.

**New approach — Detect-first, crop-second:**

Run InsightFace detection on the **full player bbox** (not a head fraction). If InsightFace fires on the upper portion of the full bbox, take that face bbox directly — no fixed fraction guessing. The face detector itself knows where the face is.

If detection fails on the full bbox, try twice more: once on the top 40% crop, once on the top 55% crop. This is the same idea as HEAD_FRACS but guided by detection outcome rather than hoping a fraction hits.

This eliminates false-fire-on-torso because: when you run detection on the full bbox and a face bbox comes back spanning the entire crop (i.e., the "face" is as large as the whole person), that's clearly a body false-fire.

### 2.4 Quality Gates — The Corrected Set

Apply these in order. **Reject if any gate fails:**

```
Gate 1 — Pose must exist:
    if pose is None → REJECT (do not default to yaw=0.0)

Gate 2 — Yaw within ±35°:
    if abs(yaw) > 35 → REJECT
    (tighter than current 45° — side profiles still leak at 40-45°)

Gate 3 — Pitch within ±30°:
    if abs(pitch) > 30 → REJECT
    (catches downward-facing heads; current code ignores pitch entirely)

Gate 4 — det_score ≥ 0.55:
    (raise from 0.40 for query crops; gallery can stay at 0.35 for enrollment)

Gate 5 — Face minimum size ≥ 40px both dimensions:
    if face_w < 40 or face_h < 40 → REJECT
    (raise from 30px; smaller faces embed poorly at this resolution)

Gate 6 — Blur ≥ 50 (Laplacian variance):
    (raise from 15; real faces at reasonable distance clear this easily)

Gate 7 — Face-to-crop area ratio < 0.65:
    face_area = face_w × face_h
    crop_area = crop_h × crop_w
    if face_area / crop_area > 0.65 → REJECT
    (body false-fires produce a "face" that fills almost the entire crop)
```

### 2.5 Embedding Aggregation — Quality-Weighted Instead of Count-Limited

**Current behavior:** Accept up to `MAX_EMB_PER_TRACK = 8` embeddings in arrival order (first valid crops found).

**New approach:**

For each track, collect ALL embeddings that pass quality gates (no MAX limit during collection). Then:

1. Compute a quality weight per embedding: `q = det_score × min(blur_score, 200) / 200 × max(0, 1 - abs(yaw)/35)`
2. Compute the quality-weighted mean embedding across all collected embeddings for the track
3. L2-normalize the result

This is better than taking the first 8 because:
- A track with 2 excellent frontal frames beats one with 8 marginal frames
- The weighted mean naturally down-weights garbage crops that slip through
- You're not throwing away the 9th good crop just because 8 noisy ones came first

**Max embeddings to store per track for the parquet:** 12 (store individual embeddings for voting, but aggregate separately). The voting logic in `merge_tracks.py` benefits from seeing individual votes, not just the mean.

### 2.6 Fallback for Low-Coverage Tracks

If a track produces **zero embeddings** after strict gates, try one looser pass:
- Relax blur to 25, yaw to 50°, det_score to 0.45, pitch to 40°, size to 30px
- Take at most 2 embeddings from this pass
- Mark them in the parquet with a `quality_tier = "loose"` flag

In `merge_tracks.py`, loose-tier embeddings still contribute to voting but with half weight. This reduces false negatives on short/distant tracks without poisoning the tally for well-covered tracks.

---

## 3. CLIP Body Embedding Extraction — Redesign

### 3.1 Replace OSNet With CLIP ViT-B/16 or 32

**Why OSNet fails here:**
OSNet was trained on Market1501, DukeMTMC, and similar surveillance pedestrian datasets — people in controlled clothing (office buildings, campuses), consistent straight-ahead angles, good resolution. Your overhead panoramic footage of casual-clothing grassroots players is deeply out-of-distribution. This is why OSNet stays in debug-only mode.

**Why CLIP works here:**
CLIP ViT-B/32 was trained on 400M diverse internet image-text pairs including people in casual clothes, outdoor sports, various angles. Its clothing and appearance generalization to your domain is meaningfully better. It also naturally encodes the holistic appearance: shirt color AND texture AND shorts AND hair AND build — all together in one 512-dim vector.

**Target input:** Full player bounding box crop (not a head fraction, not a torso fraction — the whole person). Resize to 224×224 RGB. CLIP's normalization: mean `[0.48145, 0.4578, 0.40821]`, std `[0.26862, 0.26130, 0.27577]` (OpenAI CLIP values, different from ImageNet).

### 3.2 Candidate Frame Selection for Body

Reuse the same isolation-quality score from face extraction (2.2) but with a simpler version — you do not need the stability weight for body (motion blur matters much less for color/appearance than for face recognition):

```
frame_score = bbox_h × isolation_weight

isolation_weight: 1.0 if max IOU with any neighbor < 0.10 (same as current code)
                  0.0 otherwise
```

Select `BODY_CROPS_PER_TRACK = 12` frames, spread across 4 temporal bins (3 per bin), prioritized by `frame_score` within each bin.

**Keep the existing IOU occlusion filter from `build_frame_to_candidates`.** It is well-designed and correct. Just replace the OSNet model with CLIP.

### 3.3 Crop Preprocessing

```
1. Extract full bbox with 3% padding (small, just to avoid clipping jersey edges)
2. Resize to 224×224 (CLIP's expected size)
3. Convert BGR → RGB
4. Normalize with OpenAI CLIP stats (not ImageNet stats)
5. Run CLIP image encoder → 512-dim embedding
6. L2-normalize
```

No blur gate, no pose gate — body crops do not need these. The IOU filter already handles the worst occlusion cases.

### 3.4 Aggregation

Weighted mean over all crop embeddings for the track, weighted by `crop_area` (larger bbox = closer = more reliable appearance). L2-normalize the result. This is already correct in the existing `compute_weighted_embedding()` function — keep it as-is, just plug in CLIP.

**Output:** `clip_body_embeddings_{MATCH_ID}.parquet` with columns `track_id, embedding (512-dim), n_crops, mean_area`.

---

## 4. Color Fingerprints — Retire

**Delete `extract_color_fingerprints.py` from the pipeline entirely.**

**Reason:** In casual clothing, the 48-dim HS histogram produces near-identical fingerprints between unrelated players (3 red shirts, 2 black shirts, multiple blues). The histogram intersection similarity between a red-shirt player and a different red-shirt player approaches 0.75-0.85. With color carrying 70% of the Hungarian cost weight, the matrix becomes degenerate and produces near-random assignments — which is exactly what the 18% accuracy figure shows.

CLIP body embeddings replace color fingerprints and are strictly superior: they encode color AND texture AND pattern AND spatial layout, all learned from a rich training distribution. If two players wear the same color shirt but different textures or cuts, CLIP captures that difference. Color histograms cannot.

**Remove from `merge_tracks.py`:** all `COLOR_FINGERPRINTS_PATH` references, `_load_color_fingerprints()`, `color_sim()`, and the `c_score` term in the Hungarian cost.

---

## 5. Merge Logic — Redesign

### 5.1 What to Keep, What to Remove From the Negative Graph

**Keep — Temporal overlap** (the only hard physical constraint):
A single player cannot be in two places simultaneously. If track A and track B overlap in time by more than 3 frames, they cannot be the same player. This is correct and cheap.

**Remove — Height mismatch:**
Perspective-corrected height is too noisy at wide angles and in a panoramic stitch. Players leaning, jumping, or crouching at different distances produce bad height estimates. This generates false negatives (blocking correct merges) without providing reliable signal.

**Remove — Transitive player blocks:**
These propagate errors. A single wrong face vote causes a cascade of incorrect blocks. Too fragile for casual clothes / noisy face recognition.

**Simplify — Gallery cross-match:**
Keep this only for face votes with confidence ≥ 0.70 (vote ratio, not raw score). Below that threshold, a different face vote is more likely noise than a real different-player signal.

**Result:** The negative graph becomes a single rule — temporal overlap. Clean and reliable.

### 5.2 New Stage-by-Stage Merge Logic

#### Stage 1 — Prune (unchanged)
Remove tracks below `MIN_TRACK_DETECTIONS = 10` and `MIN_TRACK_DURATION_SEC = 0.5`. Remove static tracks (very low cx/cy std over a long duration). No change from current but we als need to think about goal keepers.

#### Stage 2 — CLIP-Based Track Chaining (new)

Before any player assignment, link temporally adjacent raw tracks that are likely the same player due to tracker ID switches (common around occlusion, crowding, fast motion).

**For each pair of tracks A and B where:**
- They do not temporally overlap (gap ≥ 0 frames)
- The gap between A's last frame and B's first frame is ≤ `CHAIN_GAP_MAX_FRAMES` (suggest: 75 frames = 3 seconds at 25fps)
- The velocity gate passes: Euclidean distance from A's end position to B's start position ≤ `MAX_PIXELS_PER_FRAME × gap_frames`
- CLIP body cosine similarity between A and B ≥ `CLIP_CHAIN_THRESHOLD` (suggest: 0.82)

**Then:** mark A→B as a "chain link candidate."

Build connected components over all chain link candidates. Each component becomes a **super-track** — a set of raw track IDs that are likely the same physical player across ID switches. All downstream stages operate on super-tracks, not raw tracks.

**Why this matters:** A player who gets re-identified 5 times during a match produces 5 separate raw tracks. Previously, each was face-voted independently with at most 8 face crops each. Now they share a pool of up to 60 face crops. Face vote coverage jumps significantly.

**Important:** The chain threshold (0.82) should be conservative. Better to miss some chains than to incorrectly merge different players. You can lower it later if you see confirmed same-player tracks being split.

#### Stage 3 — Face Vote Assignment

For each super-track, pool all face embeddings from all constituent raw tracks. Run `compute_face_votes()` on this pooled set.

**Assignment criteria (same thresholds, but now applied to pooled votes):**
- Winning player_id gets ≥ 55% of total votes
- At least 3 total votes (raise from 2 — with pooled tracks you have more candidates)
- Best vote score ≥ 0.45, margin vs second-best ≥ 0.08
- `loose`-tier embeddings count as 0.5 votes each

**Result:** `face_vote` assignments for high-confidence super-tracks. These become anchors.

#### Stage 4 — Anchor-Based Body Similarity (new, replaces gap_fill)

For each player P with at least one face-voted super-track:
- Compute the **player body prototype**: mean of CLIP embeddings of all face-voted super-tracks assigned to P
- For each unassigned super-track U:
  - If U does not temporally overlap any already-assigned super-track for P
  - And CLIP cosine similarity between U and player P's prototype ≥ `BODY_SIM_THRESHOLD` (suggest: 0.78)
  - And the velocity gate from the nearest temporally adjacent assigned super-track passes
  - Then assign U to P, source = `body_sim`
  - Update the player prototype (running mean) to include U

Run this iteratively (multiple passes) until no new assignments are made. Each pass expands the player prototype as more tracks get confirmed, improving assignment quality for the next pass. Cap at 5 iterations.

**This replaces gap_fill** and is more principled: gap_fill was restricted to tracks strictly within temporal gaps between two confirmed intervals, which is why it produced zero assignments (most players have only 1-2 face-voted super-tracks with no temporal gap between them). Anchor-based body similarity does not have this restriction.

#### Stage 5 — Hungarian for Remaining (simplified)

For super-tracks still unassigned after Stages 3-4:

**Cost matrix:**
```
combined_score = 0.5 × face_score + 0.5 × clip_score

face_score:  weak face vote for this player (vote ratio, can be 0 if no votes)
clip_score:  CLIP cosine similarity between this super-track and this player's prototype
             (only computable if player has at least one body_sim or face_vote anchor)
```

**Hard constraints (per cell):**
- Temporal overlap with any already-assigned super-track for this player → cost = INFEASIBLE
- No player prototype exists for this player yet → cost = INFEASIBLE (cannot assign blindly)

**Threshold:** Only accept assignments where `combined_score ≥ HUNGARIAN_MIN_SCORE = 0.55`.

**If a player has no prototype** (no face votes, no body_sim assignments): cannot be assigned via Hungarian. These players stay unassigned. This is correct — a player you have literally no appearance signal for cannot be assigned without risking noise cascades.

**Run iteratively** (same as current — up to 50 rounds) because each round confirms more tracks and expands prototypes.

#### Stage 6 — Mark Unassigned

All remaining super-tracks → `player_id = -1`, source = `unassigned`. Do not force-assign.

### 5.3 Output Format

Same as current merged_tracks parquet, but add two columns:
- `super_track_id`: which chain this raw track belongs to
- `n_raw_tracks_in_chain`: how many raw track IDs were chained into this super-track

This lets downstream metric computation know which raw tracks are the same player without losing the raw track timing information.

---

## 6. Things Not In The Current Pipeline Worth Considering

### 6.1 Frame-Level Quality Pre-Scoring

A cheap one-time pass over the full video to compute per-frame sharpness (Laplacian variance of the full frame, not a crop). Frames where the camera is panning quickly or jittering have low global sharpness. These frames produce bad crops for both face and body extraction.

Store as `frame_quality_{MATCH_ID}.parquet` with columns `frame_id, sharpness_score`. Both face and body extractors can skip frames below a sharpness threshold without loading any other models. Very fast (pure numpy), saves significant compute in the extraction passes.

### 6.2 Referee and Spectator Filtering

If your YOLO model is not class-filtering, referees (usually in black or bright yellow) can leak into the tracking parquet and consume player ID slots in the Hungarian assignment. If you have a small_sided match with N_PLAYERS=14 and there are 16 tracks in the Hungarian matrix, 2 of them might be the referee and an official. Adding a height gate (referee is usually taller in the bbox because they stand more upright at distance, or conversely shorter because they're at the edge), or a class filter (if YOLO distinguishes referee), prevents this.



### 6.3 Post-Merge Validation Metrics

After running merge_tracks, compute and log:
- Coverage: what fraction of total raw track frames are assigned to a player_id
- Conflict rate: any super-track assigned to a player who already has another super-track that temporally overlaps it (should be zero if negative graph is correct)
- Prototype quality: mean intra-player CLIP similarity (all pairs of super-tracks assigned to same player). If this drops below 0.70 for any player, their assignments are suspect.

These three numbers let you quickly diagnose regressions when you change thresholds.

---

## 7. Thresholds Summary

| Parameter | Old Value | New Value | Reason |
|-----------|-----------|-----------|--------|
| `FACE_MIN_BLUR_SCORE` (query) | 15.0 | 50.0 | Too many dark/noisy crops passing |
| `FACE_MIN_DET_SCORE` (query) | 0.40 | 0.55 | Stricter quality for query crops |
| `FACE_MIN_FACE_SIZE` (query) | 30px | 40px | Sub-30px faces embed unreliably |
| `FACE_MAX_YAW` | 45° | 35° | Side profiles still leak at 40-45° |
| Pitch gate | none | ±30° | Downward-facing heads currently pass |
| Pose=None behavior | yaw=0.0 | REJECT | The main source of garbage crops |
| Face/crop area ratio gate | none | < 0.65 | Body false-fire filter |
| `FACE_VOTE_MIN_COUNT` | 2 | 3 | With pooled super-track embeddings |
| `CLIP_CHAIN_THRESHOLD` | N/A | 0.82 | Conservative track chaining |
| `BODY_SIM_THRESHOLD` | N/A | 0.78 | Anchor-based body assignment |
| `HUNGARIAN_MIN_SCORE` | 0.55 | 0.55 | Keep — seems well-calibrated |
| Hungarian cost weights | 30% face + 70% color | 50% face + 50% CLIP | Color removed, CLIP replaces it |
| Height mismatch gate | active | removed | Too noisy for overhead panoramic |
| Transitive player blocks | active | removed | Propagates errors |

---

## 8. Questions Before Implementation

A few things that affect design decisions and I don't yet have clarity on:

**Q1 — Match format:** Is this 7v7 (N_PLAYERS=14) or something else? This matters because the Hungarian matrix size, the number of expected super-tracks per player, and the coverage expectations all change.
ANS: The match format is not fixed, it can change depending on us. Number of refree etc is also not fixed, for practices, no refree.

**Q2 — Camera type:** Is the panoramic video from a fixed stitched camera or does it pan/zoom? If it pans, the velocity gate in chaining needs to be computed in pitch-corrected coordinates, not raw pixel coordinates (a player standing still has large pixel velocity if the camera pans).
The footage is a zoomed and cropped version of pixellot stitched footage.

**Q3 — Non-player leak:** Are referees, coaches, or spectators making it into the tracking parquet? If yes, are they distinguishable by YOLO class or do they appear as `player` class detections?

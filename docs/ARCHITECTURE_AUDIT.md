# Football Vision Architecture Audit


## High-Level Evolution at a Glance

| Period | Big Shift | Why We Moved On |
|--------|-----------|----------------|
| Mar – Apr 2026 | Built the first working pipeline end-to-end | Face matching accuracy was too low on match footage; needed a better model |
| May 27 2026 | Upgraded the face recognition model | The original model wasn't built for small, low-quality faces at distance |
| May 30 – Jun 3 2026 | Added body recognition + track stitching | Face coverage was limited; needed a second identity signal and a way to reconnect fragmented tracks |
| Jun 3 – Jun 7 2026 | Switched trackers (three times) | Original tracker produced excessive track fragmentation on our zoomed footage |
| Jun 10 2026 | Biggest single-day redesign of the whole pipeline | Multiple bugs were silently inflating errors; needed a clean rebuild |
| Jun 10 – Jun 11 2026 | Added real-world pitch mapping | Speed/distance metrics were wrong due to lens distortion |
| Jun 11 – Jun 17 2026 | Stability fixes for production GPU infrastructure | Cloud GPU environment (128-core pods) caused deadlocks and crashes |

---

## First Working Pipeline (Mar–Apr 2026)

### What We Built

The first complete end-to-end system: video in → player identities and analytics out.

**Pipeline flow:**

```
Video → Detect players → Track players → Crop faces → Match to enrolled DB → Store analytics
```

**How identity matching worked:**
- Each player in the enrolled database had a photo taken via web camera
- For each tracked player in the match, we cropped their face from multiple frames
- We generated a mathematical embedding of the face
- The player in the database with the closest fingerprint = assigned identity



---

## Upgrading Face Recognition (May 27 2026)

### The Problem With the Original Face Model

The original model (InsightFace buffalo_l) was a general-purpose face recognition system trained on typical portrait-quality photos. Football players at the far end of a pitch appear as 20–60 pixel tall figures — the equivalent of a postage stamp. The model wasn't designed for this.

### What Changed

**We replaced the recognition engine with AdaFace.**

AdaFace is specifically designed to handle low-quality images. Its key innovation: it *automatically adjusts how harshly it judges a face* based on image quality. A blurry, far-away face gets a more lenient embedding; a sharp, close face gets a stricter one. This makes it dramatically more accurate on exactly the kind of footage we're processing.

| | Old Model | New Model (AdaFace) |
|--|-----------|-------------------|
| Designed for | Portrait photos | Low-quality / small faces |
| Training data | 600K photos | 12 million photos |
| Accuracy on distant players | Poor | Significantly better |
| Quality-aware | No | Yes |

**Also improved in this era:**

| Improvement | What It Did |
|-------------|-------------|
| GPU batching | Instead of processing one face at a time, batch 1,024 faces through the GPU simultaneously — ~50× faster |
| Frontality filter | Automatically discard side-facing and back-of-head faces before trying to embed them |
| Faster matching | Replaced slow Python loop comparison with matrix multiplication — no accuracy change, ~100× faster |

### What We Tried and Abandoned

| Approach | Why It Was Dropped |
|----------|--------------------|
| AdaFace IR-50 (smaller backbone) | Upgraded to IR-101 (larger, trained on more data) shortly after — meaningful accuracy gain |
| 6 crop positions per player per frame | Redundant — most crops were noise. Reduced to 3, then fully removed in the pipeline redesign |

---

## Adding Body Recognition + Track Stitching (May 30–Jun 3 2026)

### The Problem

Even with a better face model, we had two persistent issues:

1. **Face matching coverage was limited** — many players never show their face clearly to the camera. They're looking at the ball, running away, or occluded. These players got no identity.
2. **The tracker was producing too many short fragments** — a player who runs behind another for 2 seconds becomes two separate track records. With our zoomed footage and frequent partial occlusions, this fragmentation was significant. We were treating the same person as multiple different entities.

### What Changed

**Body recognition added.** We started extracting embeddings from the full player silhouette rather than just the face. This gave us a second identity signal that works even when the player's back is turned.

**Track stitching introduced.** After generating body embeddings, we developed a multi-pass merging process to reconnect fragments that belong to the same player:

| Stitching Pass | Logic |
|----------------|-------|
| Pass 0 | Remove non-player detections (cameras, referees, etc.) |
| Pass 1 | Merge fragments that were spatially adjacent with < 2 second gap |
| Pass 2 | Merge fragments with similar body embedding, < 30 second gap |
| Pass 4 | Reinforce merges using confirmed face identities |
| Pass 5 | Propagate body similarity from face-confirmed tracks outward |

**Result of adding stitching (on match_004):**
- Raw tracker output: **611 track fragments**
- After stitching: **334–482 canonical players** (21–45% reduction depending on pass configuration)

**Identity coverage improved with two-tier approach:**
1. Face vote — high confidence, limited coverage
2. Body expansion — lower confidence, much wider coverage

| Stage | Identities Assigned | Method |
|-------|---------------------|--------|
| Face matching alone | 25–79 tracks | Cosine similarity on face embeddings |
| After body expansion | 90–255 tracks | Propagate identity to adjacent similar-body tracks |

### What We Tried and Abandoned

| Approach | Why It Was Dropped |
|----------|--------------------|
| **Colour histogram fingerprints** (jersey colour) | 48-point colour histogram can't distinguish players in the same team jersey. Useless. Removed. |
| **Height gate** (only merge tracks of similar heights) | A player at the far end of the pitch appears very short; same player close up appears tall. No reliable height signal without camera calibration. Removed. |
| **OSNet body recognition model** | Trained on pedestrian Re-ID datasets (shopping centres, train stations). Doesn't generalise well to football. Replaced later with CLIP. |

---

## Tracker Overhaul (Jun 3–7 2026)

### The Problem

The original tracker (ByteTrack) connects detections between frames using only **position overlap** , if two bounding boxes in consecutive frames overlap enough, they're considered the same player. This works on simple close-range footage, but with our zoomed, cropped broadcast footage it produced **excessive fragmentation**:

- **Partial occlusions** — players frequently pass behind each other. Every occlusion event risked creating a new track ID on reappearance
- **Small bounding boxes** — players at distance have small bounding boxes; slight detection jitter breaks overlap-based association
- **Long occlusions** — a player blocked for 3 seconds got a completely new track ID, treating the same person as a new player

### The Three Tracker Switches

This era involved more iteration than anywhere else in the project:

| Switch | What We Moved To | Why | What Went Wrong |
|--------|-----------------|-----|-----------------|
| 1 | **DeepOCSORT** | Adds appearance (body look) to overlap matching, so re-identification after occlusions works | BoxMOT library API was unstable; multiple integration bugs |
| 2 | **OccluBoost** | Designed specifically for occlusion-heavy scenes; holds IDs longer | Too aggressive on our footage — caused noisy re-associations |
| 3 | **DeepOCSORT (again)** | Back to DeepOCSORT with better config and fixes | — (current state) |

**Key insight from this era:** Camera motion compensation (ECC) — which tries to correct for the camera panning — was causing *more* fragmentation than it fixed. On grass pitches, the uniform green surface tricks the algorithm into thinking the camera is moving when it isn't. We permanently disabled it.

**Football-specific tracker settings tuned:**

| Setting | Value | Why |
|---------|-------|-----|
| Max track age | 90 frames (3.6 sec) | Hold an ID alive for up to 3.6 seconds without a detection |
| Association function | Hybrid IoU | Better handling of partially-visible boxes at pitch boundaries |
| Detection threshold | 0.5 | Don't try to track very uncertain detections |
| Min overlap for association | 0.1 | Small distant boxes barely overlap even when it's the same player |

---

## Full Pipeline Redesign (Jun 10 2026)

### Why a Full Redesign?

After running several experiments, we identified **multiple bugs that had been silently making results worse the entire time**, plus the recognition pipeline wasn't using the information it could have been (pose keypoints from the detector, quality metadata from each face detection).



### Phase 1 — Fix the Silent Bugs

Two bugs were corrupting embeddings without anyone knowing:

| Bug | What Was Happening | Impact |
|-----|-------------------|--------|
| **Back-of-head passthrough** | When InsightFace couldn't determine the face angle (back of head, extreme profile), the code was silently treating it as a *frontal face* and embedding it anyway | Estimated ~30–40% of all face embeddings were noise from side/back-of-head crops |
| **Body false-fire** | When the crop included too much of the body below the head, InsightFace would sometimes detect t-shirt prints as a face, creating a garbage embedding | Unknown number of false face detections |

**Threshold tightening (all based on analysis of real data):**

| Parameter | Before | After | Reason |
|-----------|--------|-------|--------|
| Minimum detection confidence | 0.40 | 0.55 | Real data showed P10 was already >0.55 — old threshold was too lenient |
| Minimum sharpness score | 15.0 | 50.0 | Old threshold was accepting almost every frame |
| Maximum face angle (side) | 45° | 35° | Side profiles were leaking through at 40–45° |
| Maximum face angle (down) | None | 30° | New: players looking at the ball produce unusable crops |

### Phase 2 — Smarter Player Detection

Detection model upgraded to include **pose estimation** — 17 body keypoints (nose, shoulders, knees, ankles, etc.) per detected player, at essentially no extra compute cost.

This unlocked **zero-cost facing-away rejection**: if the player's nose and eyes are not visible in the keypoints, they're facing away. We skip that frame entirely without even running the face detector. Much cheaper than detecting a face and then rejecting it(But this approach is not perfect either, because keypoint estimation is fragile on our current case of conditions of footage).

### Phase 3 — Better Body Recognition (OSNet → CLIP)

We replaced the body recognition model entirely.

| | OSNet | CLIP ViT-B/16 |
|--|-------|--------------|
| What it was trained on | Pedestrian Re-ID (shopping centres, transit hubs) | 400 million image-text pairs from the internet |
| Generalisation | Narrow — pedestrian-specific | Broad — understands clothing, texture, patterns generally |
| Football-specific testing | Not validated for sport | Not validated for sport — but far broader training base |
| Embedding quality on our footage | Inconsistent | More consistent intra-player similarity |

### Phase 4 — Smarter Face Cropping

**Old approach:** Guess where the head is by cropping the top 25%, 45%, and 60% of the bounding box. Send 3 crops to the face detector. Keep the best.

**Problems:** 3× the work. Many crops land on shoulders or torso. Detector has to search a big area.

**New approach:** Use the pose keypoints from Phase 2 to compute exactly where the head is. Send one tight crop centred on the detected head. If the player is facing away (from keypoints), skip entirely.

| | Old Cropping | New Cropping |
|--|-------------|-------------|
| Crops per player per frame | 3 | 1 |
| Crop location | Heuristic guess (top fraction of box) | Exact head location from keypoints |
| Facing-away rejection | After crop (expensive) | Before crop (free) |
| Upsampling method | Bilinear (blurry at small sizes) | Lanczos (preserves edges, better for small faces) |

**Quality tiers introduced:** Each face crop is now scored and labelled.
- **Strict tier** — good quality, landmark-aligned, ≥30px face size
- **Loose tier** — fallback for small faces (18–30px) where landmark detection fails

### Phase 5 — Smarter Identity Merging

The identity merge pipeline was rebuilt from scratch.

**Old pipeline stages:**

| Stage | Method | Why It Was Removed |
|-------|--------|--------------------|
| Face votes | Simple threshold | Kept (improved with quality weighting) |
| Colour similarity gate | Jersey histogram comparison | Useless for same-jersey team members |
| Height compatibility | Height must match | Unreliable without camera calibration |
| Gap fill | Fill identity gaps between tracks | Never produced a single valid assignment in testing |

**New pipeline stages:**

| Stage | Method |
|-------|--------|
| 1 | Remove ghost/noise tracks |
| 2 | Quality-weighted face votes (higher-quality face crops count more) |
| 3 | Anchor-based body similarity using CLIP embeddings |
| 4 | Hungarian algorithm for remaining tracks (50% face + 50% body signal) |
| 5 | Validation metrics |

---



## Current System State

| Component | What We Use | Why This Choice |
|-----------|------------|----------------|
| **Player detection** | YOLO11l-Pose | Fast, accurate, gives us 17 body keypoints per player for free |
| **Player tracking** | DeepOCSORT | Combines position + appearance; holds IDs across occlusions |
| **Face detection** | InsightFace buffalo_l | Best-in-class face detector; runs on every player crop |
| **Face recognition** | AdaFace IR-101 | Optimised for low-quality images; our primary identity signal |
| **Body recognition** | CLIP ViT-B/16 | Broad generalisation; secondary identity signal for players without visible faces |



---

## Results Across Experiment Runs

### Track Stitching 

| Run | Raw Tracker Fragments | After Stitching | Reduction |
|-----|-----------------------|----------------|-----------|
| occlu_v3 (body ReID only) | 611 | 482 | 21% |
| occlu_v3 (+ face-guided pass) | 611 | 334 | 45% |
| occlu_v4 (conservative) | 611 | 482 | 21% |
| occlu_v5 (evidence-first) | 611 | 482 | 21% |

> The face-guided stitching pass (45% reduction) was aggressive and risked over-merging. Later experiments deliberately ran more conservative stitching.

---

### Face Coverage — What % of Tracked Players Got a Face Embedding

| Experiment | Players With a Face | Total Tracked Players | Coverage |
|-----------|--------------------|-----------------------|---------|
| All runs | 456 | 611 | **74.6%** |

> The 25% without faces are: players permanently facing away, players too far away (<20px height), and very short tracks (appeared for < 5 frames).
This does include the large number of false positives because of garbage embeddings so coverage is achieved but not reliable enough.
---

### Identity Assignment — How Confident Are the Matches?

Face similarity scores range from 0 (no match) to 1 (identical). Distribution across all 456 players with faces:

| Similarity Threshold | Players Above Threshold | % of Total |
|---------------------|------------------------|-----------|
| ≥ 0.25 (low confidence) | 262 | 57% |
| ≥ 0.40 (medium confidence) | 111 | 24% |
| ≥ 0.50 (high confidence) | 28 | 6% |
| ≥ 0.60 (very high confidence) | 2 | <1% |

> Most matches cluster at 0.25–0.40. This is expected for the footage — players rarely present a frontal, gallery-quality face at match distance.

---

### Identity Accuracy — Manual Review (merge_v2 run, 292 assignments judged)

We manually reviewed 292 track→player assignments from the merge_v2 experiment:

| How Track Was Assigned | Assignments | Correct | Incorrect | Correct Rate |
|-----------------------|-------------|---------|-----------|-------------|
| High-confidence face match | 62 | 36 | 19¹ | **65%** |
| Body similarity (no face) | 230 | 54 | 135 | **24%** |
| **Overall** | **292** | **90** | **154** | **37%** |

¹ *7 additional assignments were marked "Unsure" and excluded from precision calculation.*

> This clearly shows that **face matches are far more reliable than body-only assignments**. Body expansion covers more players but at a significant accuracy cost. This trade-off is the central open problem: we want coverage without sacrificing precision.

---

### Identity Coverage by Pipeline Version

| Pipeline Version | Face-Confirmed Tracks | Body-Expanded Tracks | Total Assigned | Of How Many Canonical Tracks | Coverage |
|-----|----------------------|---------------------|----------------|------------------------------|---------|
| occlu_v3 | 25 | 76 | 101 | 334 | 30% |
| occlu_v4 | 79 | 11 | 90 | 486 | 19% |
| occlu_v5 | 73 | 25 | 98 | 486 | 20% |

> occlu_v3's high coverage came from aggressive stitching (fewer canonicals) + aggressive body expansion. Later runs traded coverage for precision.

---



---

## exp_01 — First Run of the Redesigned Pipeline

**Context:** The first run using the fully redesigned pipeline (Jun 10+). New components: YOLO11l-Pose detections, CLIP ViT-B/16 body embeddings, keypoint-guided face cropping. The identity merge pipeline is also the new v2 version (quality-weighted face votes → CLIP body similarity → Hungarian).

### What Changed vs. All Previous Runs

| Component | occlu_v3 / v4 / v5 | exp_01 |
|-----------|-------------------|--------|
| Detection | YOLOv8 (bboxes only) | YOLO11l-Pose (+ 17 body keypoints per player) |
| Face cropping | 3 guessed crops per player per frame (top fraction of bbox) | 1 keypoint-guided tight head crop per frame |
| Facing-away rejection | After face detection attempt | Before it — free via keypoint visibility check |
| Face upsampling | Bilinear | Lanczos (better for small faces) |
| Body recognition | OSNet (pedestrian ReID) | CLIP ViT-B/16 ⚠️ caused false positives — see findings |
| Identity merge | Face threshold → iterative body expansion | Quality-weighted face votes → CLIP body sim → Hungarian |

---

### Identity Assignment Results

| Stage | Mechanism | Tracks Assigned | Players Covered |
|-------|-----------|----------------|----------------|
| Face vote | Face similarity against enrolled gallery | **13** | 5 players (14, 41, 46, 47, 51) |
| Body similarity | CLIP cosine similarity ≥ 0.78 threshold | **1,502** | 5 players (14, 41, 46, 47, 51) |
| Hungarian | Remaining unassigned tracks | **0** | — |
| **Total** | | **1,515** | **5** |

> Only 5 players were identified in this run — the same 5 that received face votes. Body similarity expansion propagated those 5 identities outward but never introduced new ones. Players with no face vote got no identity at all. The 1,502 body-expanded assignments also include **false positives**: CLIP is not discriminative enough to distinguish players wearing similar clothing, so it can incorrectly anchor one player's body appearance to another player's tracks.

---

### CLIP Body Similarity — Why It Failed Here

| Metric | Value |
|--------|-------|
| Assignments via body similarity | 1,502 |
| Min CLIP cosine similarity | 0.780 (threshold floor) |
| 25th percentile | 0.868 |
| Median | 0.903 |
| 75th percentile | 0.927 |
| Max | 0.973 |
| Mean | 0.896 |

**Why high scores ≠ correct assignments:**

| Problem | Explanation |
|---------|-------------|
| Similar clothing confusion | CLIP embeds visual appearance holistically. In casual football footage, players wearing similar clothing (e.g., two different people wearing black t-shirts) produce very similar CLIP embeddings, leading to false positives. |
| No person-level discrimination | CLIP was trained to match images to text descriptions, not to distinguish between specific individuals. It cannot tell "player 47" from "player 51" if they happen to wear similar coloured shirts. |
| High threshold does not help | Even at cosine similarity ≥ 0.78, two players in similar clothing produce scores in the 0.85–0.92 range, well above the threshold. The threshold alone cannot filter false positives. |
| Volume without validity | 1,502 body-expanded assignments sound like high coverage, but an unknown fraction of these are wrong player assignments made confidently. No ground truth labels exist for exp_01 to quantify exactly how many. |

> **Verdict:** CLIP ViT-B/16 is not a suitable body ReID model for our identity assignment because it heavily confuses people wearing similar casual clothing. It is being evaluated for replacement with a model that has true person-level discriminative training.

---

### Identity per Player

| Player | Tracks via Face Vote | Tracks via Body Sim | Total Tracks |
|--------|---------------------|--------------------|--------------|
| 47 | 3 | 330 | **333** |
| 51 | 3 | 315 | **318** |
| 14 | 4 | 309 | **313** |
| 41 | 2 | 283 | **285** |
| 46 | 1 | 265 | **266** |

---

### Cross-Experiment Comparison

| Experiment | Face Confirmed | Body Expanded | Total Assigned | Players Identified | Notes |
|-----------|---------------|--------------|----------------|--------------------|-------|
| occlu_v3 | 25 | 76 | 101 | 12 | Aggressive stitching; old OSNet body expansion |
| occlu_v4 | 79 | 11 | 90 | 13 | Conservative body expansion; tighter margin |
| occlu_v5 | 73 | 25 | 98 | 12 | Roster-filtered gallery; two-tier expansion |
| **exp_01** | **13** | **1,502 (⚠️ false positives)** | **1,515** | **5** | CLIP body sim produces high-confidence but incorrect cross-player assignments on players in similar clothing |

> The 1,502 body-expanded assignments look like high coverage but are not reliable. CLIP cannot distinguish players in similar clothing — it embeds general colour and body shape, which leads to confusion. The drop from 12–13 players identified (old pipeline) down to 5 is partly because the new pipeline requires a face anchor before body expansion starts, and partly because the CLIP threshold, even at 0.78, does not prevent these false positives. **CLIP as a body ReID signal is being reconsidered.**

---



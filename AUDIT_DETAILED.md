# Technical Audit — Football Vision CV Pipeline

**Scope:** Four-generation engineering history of the SportsAlgo football tracking pipeline
**Date:** 2026-06-24
**Inputs:** Problem statement (ps.md v2), branch-by-branch engineering audit (AUDIT.md)

---

## 0. Footage Constraints and Why They Matter

The footage source is a dual-module wide-angle camera that stitches two ~180° sensors into a single panoramic image on-device. The "zoom" 1080p stream that the pipeline processes is not a separate physical camera — it is a digital crop window panned over that stitched panorama. Understanding this matters because it makes three constraints structural rather than incidental:

**Inherited panoramic artefacts.** The stitch seam between the two sensor panels and the residual wide-angle distortion of both lenses are present in every frame of the zoom stream. Any algorithm treating the video as a clean pinhole-camera recording will encounter distortion artefacts it cannot model and cross-seam appearance discontinuities that break visual consistency.

**Continuous, biaxial camera motion.** The crop window shifts at all times — both horizontally and vertically — and occasionally swings fast, with peak inter-frame displacements around 90 pixels/frame. This is not sporadic event-triggered camera movement; the baseline is constant drift. Any tracking or stitching logic operating in raw pixel coordinates without explicit motion compensation will lose associations as the "camera" moves, not because players are doing anything unusual.

**Casual clothing, not standardised kits.** Players wear their own clothing. Jersey colour is not a reliable signal for grouping by team, which eliminates a common shortcut. However, casual clothing raises inter-player appearance variance — two random outfits are more individually distinct than two identical team jerseys. This is an asset for re-identification if the system can exploit it.

**Key measurements from the problem statement:**
- Player bounding-box height: median ~134 px, p5 = 79 px, p95 = 302 px
- Player bounding-box width: median ~58 px; roughly 59% of boxes are under 64 px wide
- At median player width (58 px), face width is structurally ~15–25 px — below the typical reliable detection gate
- Peak camera pan: ~90 px/frame (measured)
- Panoramic-to-world homography is non-functional; crop-window-to-panoramic registration requires feature matching (camera API does not expose crop metadata)

---

## 1. Executive Summary

The pipeline targets per-player analytics (distance, speed, heatmaps, sprint events, ball possession) from grassroots football footage. The core technical challenge is multi-player tracking with identity assignment: detecting all players per frame, maintaining consistent IDs across occlusions and pans, and associating each track with a specific enrolled player.

Four architectural generations iterated across four git branches. The first (`experiment/post-analysis`) centred on face recognition: swapping detection models, tightening then relaxing quality gates, and implementing pairwise embedding matching. A short optimisation branch (`faster/p1-hardening`) added concurrent detection threading and hardware-accelerated decode. The third generation (`bodyreid`) pivoted substantially: body-level embeddings using CLIP replaced face-only matching, the tracker was rewritten three times across a ~60-commit branch, and a five-stage offline merge pipeline replaced threshold-based matching. The fourth and current generation (`reid`) is a ground-up rewrite: the entire face subsystem deleted, the third-party tracker library replaced with a hand-built custom tracker, and a nine-stage checkpoint-based offline pipeline introduced.

The `reid` branch is operationally complete and GPU-validated end-to-end. Its two highest-priority failure classes — occlusion-induced ID switches (~28% of tracking errors) and re-entry fragmentation (~29%) — remain unaddressed because the body embedding producer (Stage 2b) has no consumer wired into Stages 3/4 or Stage 6. The appearance signal infrastructure is validated and producing correct output; nothing reads it.

---

## 2. Architecture Evolution

```mermaid
graph LR
    A["experiment/post-analysis<br/>AdaFace + pairwise<br/>face matching"]
    B["faster / p1-hardening<br/>ThreadPool detection<br/>+ GPU video decode"]
    C["bodyreid<br/>CLIP body ReID<br/>+ OccluBoost tracker<br/>+ 5-stage merge"]
    D["reid (ACTIVE)<br/>Custom BoostTracker<br/>+ 9-stage offline pipeline<br/>+ PRTreID producer"]

    A -->|"Face too small for reliable<br/>detection at typical distance;<br/>too few tracks get matches"| B
    B -->|"Throughput improved but<br/>face coverage ceiling unchanged<br/>(~15–18 px faces)"| C
    C -->|"CLIP not discriminative<br/>for person ReID;<br/>tracker ReID disabled (ISSUE-006);<br/>3 tracker rewrites abandoned"| D

    style A fill:#2D3748,stroke:#718096,color:#E2E8F0
    style B fill:#1A365D,stroke:#2B6CB0,color:#BEE3F8
    style C fill:#1C3D2E,stroke:#276749,color:#C6F6D5
    style D fill:#44337A,stroke:#6B46C1,color:#E9D8FD
```

---

## 3. Per-Stage Technical Breakdown

---

### Stage 1: `experiment/post-analysis`

**Commits:** 18 | **Change volume:** +1,249 / −544 lines across 15 files

#### Architecture

```mermaid
graph TD
    subgraph "Face Extraction"
        VR["Video frame reader"] --> CC["Per-track head crops<br/>(3 fixed fractions of<br/>bounding box height)"]
        CC --> QG["Quality gates<br/>confidence ≥ 0.35<br/>face size ≥ 30 px<br/>blur score ≥ 10<br/>yaw ≤ 45°"]
        QG --> P1["Phase 1: InsightFace<br/>Face detection + landmarks<br/>(CPU, sequential)"]
        P1 --> P2["Phase 2: AdaFace (IR-50)<br/>512-dim embeddings<br/>(GPU, batch=256)"]
    end
    subgraph "Identity Matching"
        P2 --> TM["Top-N embeddings<br/>per track (N=4)"]
        EN["Enrolled player gallery<br/>(AdaFace embeddings)"] --> PM
        TM --> PM["Pairwise cosine similarity<br/>max(track_embs @ gallery_embs.T)"]
        PM --> TH["Threshold = 0.35"]
        TH --> TC["Greedy conflict resolution<br/>(highest-score assignment first)"]
    end

    style P1 fill:#1A365D,stroke:#2B6CB0,color:#BEE3F8
    style P2 fill:#1C3D2E,stroke:#276749,color:#C6F6D5
    style PM fill:#44337A,stroke:#6B46C1,color:#E9D8FD
```

#### Approach

InsightFace (`buffalo_l`) handles face detection and landmark extraction on CPU; AdaFace (`ir_50`) generates 512-dimensional embeddings via a separate GPU-batched recognition path. Per-track crops are scored by quality gates, and the top-N per track are matched against an enrolled player gallery using pairwise cosine similarity (taking the maximum across all N×M pairs). Greedy conflict resolution assigns identities in descending score order, blocking reassignment once a player identity is taken.

#### Why This Approach

The commit history shows a deliberate sequence of improvements: the face model was upgraded from buffalo_l to AdaFace's adaptive-margin variant on the assumption that AdaFace would handle low-resolution, non-frontal faces better. Quality gates were progressively tuned — reducing head-crop candidates from 6 to 3 fractions per track to reduce noise, then adding a yaw filter to exclude non-frontal faces. The similarity threshold was lowered from 0.60 to 0.35 (no stated justification, inferred from insufficient matches at the higher value).

#### How This Holds Up Against the Footage Constraints

| Footage constraint | What the system assumed | Assessment |
|---|---|---|
| Casual clothing, not kits | Face-based identity — clothing is irrelevant | No contradiction; face identity correctly bypasses the clothing problem |
| Player width median ~58 px | `min_face_size = 30 px` allows small crops | **Coverage gap.** Face width inside a 58 px body box is typically 15–25 px — below the gate for most players at typical distance |
| Continuous biaxial panning, peak ~90 px/frame | No camera-motion compensation in extraction | No direct contradiction for crop-based extraction, but motion blur during fast pans degrades face quality. The blur threshold of 10.0 is extremely permissive and will accept motion-blurred crops |
| Zoom is digital crop of stitched panorama | No stitch-seam handling | Unlikely to be significant in practice — face detection is local and the seam occupies a small image region |

The system has no fundamental design contradictions, but it has a physical feasibility gap: at median player dimensions, the face occupies roughly 15–25 px of width. That is structurally below the reliable operating range for face detection and 512-dimensional embedding, regardless of model quality or gate settings.

#### What Failed and Why

The face-size ceiling is intrinsic to the footage: it follows directly from the measured player dimensions in the problem statement. No threshold relaxation can produce face identity from 15 px of facial information. The pairwise max-score metric compounded this by introducing a systematic bias — a well-enrolled player with many gallery images has more pairs to maximise over, giving them disproportionate probability of a false high-score match against any arbitrary track embedding. The similarity threshold of 0.35 was not validated against a held-out match, making the false-positive rate unknown.

The greedy conflict resolver is a secondary failure: if a false-positive match produces the highest score in a frame, the wrong track permanently claims that player identity with no mechanism for revision.

#### Failure Severity

- **Face coverage gap** — Critical severity, confirmed. Follows directly from ps.md measurements.
- **Pairwise max-score bias** — Moderate severity, confirmed. Visible in the code; no gallery-size normalisation.
- **Threshold uncalibrated** — Moderate severity, confirmed. Changed without a documented measurement.
- **Greedy conflict resolution** — Moderate severity, inferred. No measured cascaded failure recorded, but the mechanism is structurally order-dependent.

---

### Stage 2: `faster` / `p1-hardening`

**Commits:** 1 | **Change volume:** +200 / −190 lines across 4 files

#### Architecture

```mermaid
graph TD
    subgraph "Optimised Face Extraction"
        HW["Video reader with<br/>GPU decode hint<br/>(advisory, unverified)"] --> FR["Sequential frame read<br/>(cap.read() blocking loop)"]
        FR --> PL["ThreadPoolExecutor<br/>4 parallel workers"]
        PL --> W1["Worker path A:<br/>Full detection + embedding<br/>(serial per crop)"]
        PL --> W2["Worker path B:<br/>Detection + alignment only<br/>(batched embedding separately)"]
        W2 --> P2["AdaFace embeddings<br/>batch = 128 (halved from 256)"]
    end

    style HW fill:#1C3D2E,stroke:#276749,color:#C6F6D5
    style PL fill:#7B341E,stroke:#C05621,color:#FEEBC8
```

#### Approach

A single commit wrapping the face detection loop in a `ThreadPoolExecutor` for intra-frame parallelism, plus an advisory flag enabling hardware-accelerated video decoding. Frame reading remained sequential — the parallelism was fan-out within a single frame's crops, not a pipelined architecture. The AdaFace batch size was halved from 256 to 128, apparently to reclaim VRAM headroom under the new threading model.

#### What Failed and Why

Throughput improvement was real. The fundamental problem — low face detection recall — was not changed in any way. When processing completed faster, it produced the same low match count, just sooner. The stage is useful as a controlled experiment: it eliminated throughput as a cause of the accuracy problem and redirected effort toward the coverage ceiling.

A separate technical issue: the shared face analysis object was passed to all pool workers without any per-thread isolation or locking. The underlying ONNX Runtime sessions are documented as thread-safe for concurrent inference, but the higher-level wrapper maintains internal NMS state buffers. This is a potential data race that could produce silently wrong detections under concurrent access — no failure was observed in the commit history, but no correctness test was added either.

#### Failure Severity

- **Sequential I/O bottleneck unchanged** — Moderate, confirmed. `cap.read()` remains blocking per frame.
- **Shared embedder thread safety** — High severity if triggered, inferred. No lock or per-thread instance; no observed failure.
- **GPU decode hint unverified** — Minor, confirmed. The flag is advisory; no post-open verification of actual acceleration.

---

### Stage 3: `bodyreid`

**Branch relationship:** `experiment/post-analysis` → `bodyreid` (sibling branch, NOT a continuation of `faster`)
**Commits:** ~60 | **Change volume:** +4,534 / −1,458 lines across 21 files

#### Architecture

```mermaid
graph TD
    subgraph "Detection"
        YP["YOLO11l-Pose"] --> DP["Detections parquet"]
        YP --> KP["Keypoints parquet"]
    end
    subgraph "Tracking"
        DP --> OB["OccluBoost (BoxMOT)<br/>⚠ ReID disabled (ISSUE-006)<br/>⚠ ECC disabled (grass texture)<br/>max_age = 90 frames"]
        OB --> TP["Tracks parquet"]
    end
    subgraph "Face Extraction (keypoint-guided)"
        KP --> KA["Keypoint-to-track assignment<br/>(Hungarian per frame)"]
        TP --> KA
        KA --> FE["AdaFace — strict tier<br/>confidence ≥ 0.55, size ≥ 30 px<br/>blur ≥ 50, yaw ≤ 35°<br/>+ loose tier<br/>confidence ≥ 0.45, size ≥ 18 px<br/>blur ≥ 25, yaw ≤ 50°"]
    end
    subgraph "Body Embedding"
        TP --> CE["CLIP ViT-B/16<br/>512-dim, L2-normalised<br/>area-weighted mean of 12 crops/track"]
    end
    subgraph "5-Stage Identity Merge"
        S1P["1. Prune short tracks<br/>(< 10 detections or < 0.5 s)"] --> S2F["2. Face votes<br/>(≥ 55% share, ≥ 3 votes,<br/>margin ≥ 0.08)"]
        S2F --> S3N["3. Conflict graph<br/>(temporal overlap or<br/>contradicting face IDs)"]
        S3N --> S3B["4. Anchor-based body assignment<br/>(CLIP cosine ≥ 0.78, iterative, max 5 passes)"]
        S3B --> S4H["5. Hungarian fallback<br/>(0.5 × face + 0.5 × body,<br/>min combined score 0.55)"]
    end
    FE --> S2F
    CE --> S3B
    CE --> S4H

    style OB fill:#742A2A,stroke:#C53030,color:#FED7D7
    style CE fill:#1A365D,stroke:#2B6CB0,color:#BEE3F8
    style S3B fill:#1C3D2E,stroke:#276749,color:#C6F6D5
```

#### Approach

Four interleaved subsystems built across roughly 60 commits:

**1. Three tracker rewrites.** DeepOCSORT was adopted first (one standalone commit, then BoxMOT integration, five more commits of tuning before abandonment). BoostTrack was tried next (four commits, all distinguishing features progressively disabled, reverted). OccluBoost was selected citing IDF1=89.36 on a sports benchmark. OccluBoost's camera-motion compensation (ECC) was disabled immediately after integration because uniform grass texture caused the algorithm to produce wildly incorrect warp estimates. OccluBoost's built-in ReID module was disabled (tracked as ISSUE-006) due to integration problems. What remained was a pure IoU/motion tracker.

**2. YOLO11-Pose + keypoint-guided face crops.** Skeletal keypoints from the pose estimator provided nose, eye, and ear coordinates, replacing the fixed head-fraction crops from Stage 1. Dual quality tiers (strict and loose) were introduced to capture more faces without lowering the gate uniformly.

**3. CLIP ViT-B/16 body embeddings.** Colour histograms (48-dimensional, originally carrying ~70% weight in the merge score) and OSNet body ReID features were both replaced by CLIP. The rationale cited in the commit was avoiding the torchreid dependency; no failure analysis of the colour signal on this specific footage was documented.

**4. Five-stage offline merge pipeline.** Track pruning → face-based identity votes (with margin check) → negative constraint graph (tracks that overlap temporally or have conflicting face identities cannot be merged) → iterative anchor-based body similarity assignment (CLIP cosine ≥ 0.78, up to 5 iterations) → Hungarian fallback blending face and body scores equally.

#### How This Holds Up Against the Footage Constraints

| Footage constraint | What the system assumed | Assessment |
|---|---|---|
| Casual clothing, not kits | CLIP body threshold 0.78, no second-best margin check in body assignment | **Misalignment.** The system behaves as though kit-level visual similarity applies. The footage actually has higher inter-player variance (an asset per ps.md), but the thresholds were not calibrated for it. The anchor-based body assignment loop has no margin guard — a wrong first-iteration assignment drifts the anchor embedding and cascades through remaining iterations with no rollback |
| Continuous panning, ~90 px/frame peak | OccluBoost with ECC disabled, max_age = 90 frames | **Partial failure.** With no camera-motion compensation, the IoU tracker loses associations during fast pans. The generous max_age (3.6 s) provides a re-acquisition window but generates ghost tracks during panning sequences |
| Zoom is digital crop of panoramic | No stitch-seam awareness | No direct contradiction, but stitch-seam crossings cause detection flickering that produces short fragmented tracks, stressing the merge pipeline |
| Player height median ~134 px | CLIP crops resized from ~150×400 px to 224×224 | No contradiction — modest upscaling |

#### What Failed and Why

**CLIP was the wrong model for person re-identification.** CLIP learns a shared embedding space for images and text descriptions — it was trained to answer "does this image match this caption?" It was not trained to be invariant to viewpoint and illumination changes for the same person. At cosine similarity 0.78, CLIP is an unreliable identity gate for re-identification, where the required property is that "same person, different frame" scores higher than "different person, similar colour scheme." CLIP has no such guarantee.

**The tracker lost its distinguishing features.** ECC disabled, ReID disabled — the remaining tracker is a motion-only associator indistinguishable from a simpler baseline. The three-backend iteration consumed a large portion of the branch's development effort for no net tracking quality gain.

**A high-weight signal was removed without measurement.** The colour histogram feature contributed roughly 70% of the merge score in the original pipeline. It was deleted in the same commit that introduced CLIP, without any documented measurement of whether colour was the failing component on this footage. The commit replaced OSNet with CLIP as its stated motivation, but the colour signal was silently removed alongside it.

**Face extraction parallelism was unstable.** Five consecutive commits oscillated between CPU/GPU, pooled/sequential extraction paths before settling on sequential GPU — effectively reverting to the pre-pooling architecture. The parallelism experiment was abandoned without resolution.

#### Failure Severity

- **CLIP re-ID domain mismatch** — Critical, confirmed. CLIP's training objective is fundamentally different from person re-ID contrastive training.
- **Tracker ReID disabled** — Critical, confirmed. Verified in config and code.
- **Anchor prototype drift** — Moderate, inferred. The mechanism is structurally present; no measured cascade failure recorded.
- **Colour signal removed without analysis** — Moderate, confirmed. Committed without separate rationale.

---

### Stage 4: `reid` (Active Branch)

**Branch relationship:** `experiment/post-analysis` → `reid` (sibling of `bodyreid`, not its descendant)
**Commits:** 28 | **Change volume:** +15,656 / −2,004 lines across 68 files

#### Architecture

```mermaid
graph TD
    subgraph "Stage 1 — Detection"
        V["Video (1080p zoom)"] --> DET["YOLO v11 (non-pose)<br/>imgsz = 1920"]
        DET --> S1["stage_1_detections.parquet"]
    end
    subgraph "Stage 2 — Second-Pass NMS"
        S1 --> NMS["torchvision NMS<br/>IoU = 0.5, confidence = 0.35"]
        NMS --> S2["stage_2_nms_detections.parquet"]
    end
    subgraph "Stage 2b — Body Embeddings (gated off)"
        S2 --> EMB["PRTreID / BPBReID<br/>HRNet-W32 backbone<br/>K=1 (single foreground part)<br/>256-dim, crop 384×128"]
        EMB --> S2B["stage_2b_embeddings.parquet<br/>⚠ PRODUCED BUT UNCONSUMED"]
    end
    subgraph "Stages 3 & 4 — Bidirectional Tracking (parallel OS processes)"
        S2 --> FWD["Stage 3: Forward BoostTracker"]
        S2 --> BWD["Stage 4: Backward BoostTracker"]
    end
    subgraph "Custom BoostTracker (per-frame update sequence)"
        KF["1. Kalman predict<br/>(8-state, constant-velocity<br/>ROCM decay: 0.85^t on cx/cy)"]
        GMC["2. ORB-GMC<br/>(affine warp, 4× downscale<br/>applied to box centres)"]
        HM["3. HMIoU + Soft BIoU<br/>(height-ratio penalty<br/>+ near-miss buffer = 25% of height)"]
        CM["4. Cascade match<br/>(confirmed tracks first via<br/>cumulative-hits gate,<br/>then tentative)"]
        UP["5. Kalman update<br/>+ track state transitions"]
        KF --> GMC --> HM --> CM --> UP
    end
    subgraph "Stage 5 — Bidirectional Merge"
        FWD --> M5["Hungarian assignment<br/>cost = mean IoU on shared frames<br/>threshold = 0.25, min overlap = 30%"]
        BWD --> M5
        M5 --> S5["Merged tracks"]
    end
    subgraph "Stage 6 — AFLink Stitching"
        S5 --> AF["Geometric heuristic only<br/>spatial proximity + temporal gap<br/>+ size consistency (equal weights)<br/>score ≥ 0.5, max gap = 60 frames<br/>⚠ NO appearance signal<br/>⚠ NO camera-motion correction"]
        AF --> S6["Stitched tracks"]
    end
    subgraph "Stage 7 — Gap Fill"
        S6 --> BF["7a: Linear interpolation ✅<br/>7b: Bidirectional Kalman ✅<br/>7c: YOLO re-detection ❌ (CLI flag only)<br/>7d: Optical flow ❌ (CLI flag only)"]
        BF --> S7["Gap-filled tracks"]
    end
    subgraph "Stage 8 — Gaussian Smoothing"
        S7 --> GSI["Gaussian Smoothed Interpolation<br/>τ = 10 frames"]
        GSI --> S8["Smoothed tracks"]
    end
    subgraph "Stage 9 — Emit"
        S8 --> EM["track_confidence = mean(original conf)<br/>synthetic fallback scoring<br/>validation gates"]
        EM --> S9["stage_9_final.parquet"]
    end

    style S2B fill:#742A2A,stroke:#C53030,color:#FED7D7
    style AF fill:#7B341E,stroke:#C05621,color:#FEEBC8
    style BF fill:#2D3748,stroke:#718096,color:#E2E8F0
```

#### Approach

A complete architectural rewrite. The face subsystem was deleted in full. BoxMOT was replaced with a hand-written tracker. The nine-stage pipeline provides checkpoint-based reproducibility: each stage writes a parquet file, so reruns can start from any intermediate point.

**Custom BoostTracker:** 8-dimensional Kalman filter (constant-velocity model, Deep SORT covariance constants, ROCM velocity decay at `0.85^t` applied to centre-x and centre-y only), ORB-GMC camera-motion compensation (feature-based affine estimation, applied to box centres), HMIoU matching cost (IoU with a height-ratio penalty to prevent cross-player box absorption), Soft BIoU (height-proportional buffer adding a near-miss association score), two-tier cascade matching (confirmed tracks via cumulative-hits gate go first, then tentative tracks).

**Bidirectional tracking:** Forward and backward passes run as separate OS processes on the same NMS-filtered detections. Stage 5 merges them via Hungarian assignment on mean per-frame IoU across all frames where both passes have an observation.

**AFLink stitching (Stage 6):** Three geometric features — spatial proximity, temporal proximity, and size consistency — averaged equally into a score ≥ 0.5 required to stitch two track fragments. No appearance signal. The internal documentation in `architecture.md` describes this as "appearance-based" — that is incorrect; it is purely geometric.

**Backfill (Stage 7):** Linear interpolation and bidirectional Kalman both run by default. YOLO re-detection and optical flow are implemented but off by default — they can only be enabled via CLI flags, not via environment variables (the corresponding config keys are disconnected from `run.py`).

**PRTreID body embeddings (Stage 2b):** HRNet-W32 backbone with a SoccerNet GSR domain-specific checkpoint (rank-1 = 73.5%, mAP = 56.9%). Single foreground body part (K=1), 256-dimensional output, crops resized to 384×128. GPU-validated: produces 16,176 correct rows (82.95% valid, 17.05% rejected for below-height gate). No downstream stage reads this output.

#### How This Holds Up Against the Footage Constraints

| Footage constraint | What the system assumed | Assessment |
|---|---|---|
| Continuous panning, ~90 px/frame peak | ORB-GMC compensates during tracking (Stages 3/4). Stage 6 uses raw pixel centroids with max_dist = 100 px. Stage 7b Kalman uses zero initial velocity and no GMC | **Partial contradiction.** At 5 px/frame (moderate pan) over a 60-frame gap, a stationary player shifts 300 px in camera space — well beyond the 100 px Stage 6 limit. Genuine re-entries after pan sequences are silently rejected. The Stage 7b docstring explicitly warns about drift during hard pans and recommends Stage 7c, which is off |
| Casual clothing (high inter-player variance) | No appearance signal in tracker or stitcher | No contradiction — but a missed opportunity. The pipeline is positioned to exploit appearance variance but discards it |
| Player height median ~134 px | `REID_MIN_BBOX_H = 96 px` gates Stage 2b crops; 17% rejected | No contradiction, but the 17% excluded crops disproportionately include partially-occluded players — the most important re-ID cases |
| Zoom is digital crop of panoramic | ORB-GMC estimates affine warp per frame | No contradiction. The GMC correctly models pan motion. Stitch-seam crossings produce non-affine local distortion that could bias the warp estimate, but this has not been confirmed as a failure mode |
| Homography non-functional | Pipeline operates entirely in pixel space | No contradiction |
| Players sprint at ~50–70 px/frame | `_STD_WEIGHT_VELOCITY = 1/160` (from Deep SORT pedestrian calibration) | **Domain transfer risk.** Pedestrian velocity covariance may be too tight for football sprint speeds. The Mahalanobis gate could reject fast-moving players during sprints, spawning duplicate tracks. Not a confirmed failure, but a structural concern |

#### What Failed and Why

The current pipeline's primary gap is not a bug — it is an incomplete build. The two largest error classes (OCCLUSION ~28%, REENTRY ~29%) are exactly what appearance-augmented association targets. The embedding infrastructure is built and validated; the consumer is not.

**Secondary failure modes in the purely geometric pipeline:**

**Kalman zero-velocity initialisation.** A player's first track frame is initialised with zero predicted velocity. At sprint speed (~60 px/frame), the next-frame prediction can be 60+ pixels from the actual detection position. If the Mahalanobis gate rejects that distance, a new duplicate track is spawned rather than extending the existing one.

**AFLink pixel-space centroids during pans.** A 60-frame gap during a 5 px/frame pan produces 300 px of apparent displacement for a stationary player. The 100 px spatial filter rejects this as a non-match. Raising the filter increases false-match rate between genuinely different players at similar field positions. The correct fix is to apply the same ORB-GMC that Stages 3/4 use, but that output is not forwarded to Stage 6.

**Stage 5 merge instability at short overlaps.** With minimum overlap ratio 0.3, as few as 9 shared frames determine whether two tracks merge. A single divergent Kalman prediction can pull mean IoU below the threshold, producing orphan backward-only tracks that carry the 200k+ ID namespace prefix — the likely origin of observed ghost IDs.

**Stage 7b backfill has no camera-motion correction.** The bidirectional Kalman gap-fill uses zero initial velocity and no GMC access. During panning sequences, predicted trajectories drift in camera space. The Stage 7c alternative (YOLO re-detection) is implemented and would be more robust during pans, but it is off by default and its enabling environment variable is disconnected from the run orchestrator.

#### Failure Severity

- **Stage 2b embedding unconsumed** — Critical, confirmed. No downstream code reads `stage_2b_embeddings.parquet`.
- **AFLink pixel-space during pans** — Critical, confirmed. Arithmetic follows directly from ps.md pan measurements vs. the 100 px limit.
- **Kalman zero-velocity init** — Moderate, inferred. Mechanism is clear; no measured ID-switch rate cited.
- **Stage 7c/7d config dead-end** — Minor, confirmed. Documented as a known discrepancy.
- **Stage 5 merge instability** — Moderate, confirmed. Threshold was lowered from 0.35 → 0.25 to address six observed orphan cases, confirming real false-reject events.

---

## 4. Cross-Stage Patterns

### Pattern 1: The Face-Size Domino

**Root constraint:** Player width median ~58 px → face width ~15–25 px at typical distance.

| Branch | How it manifested | Response |
|---|---|---|
| `experiment/post-analysis` | Too few identity matches at threshold 0.60; gates progressively relaxed to 0.35 / 30 px / 10.0 | Relaxed all quality gates until nearly any detection passes |
| `faster/p1-hardening` | Faster extraction produced the same low match count — speed was not the constraint | Added body embeddings in next generation |
| `bodyreid` | Keypoint-guided crops improved localisation but face pixel count remained intrinsically low; dual-tier gates added | Eventually abandoned the face subsystem entirely |
| `reid` | Face pipeline deleted wholesale; no face detection component in the 9-stage pipeline | Pivoted to body-only appearance (PRTreID) |

The measured player dimensions in the problem statement imply directly that face detection and embedding would fail at typical distances. This single physical fact drove four branches of increasingly complex workarounds before the constraint was finally accepted.

### Pattern 2: Camera-Motion Compensation Applied Locally

**Root constraint:** Continuous biaxial panning, measured peaks ~90 px/frame.

| Stage | Compensation applied | Result |
|---|---|---|
| `bodyreid` — OccluBoost | ECC (texture-based) | Disabled immediately — uniform grass breaks the estimation |
| `reid` Stages 3/4 — BoostTracker | ORB-GMC (feature-based affine) | Working correctly |
| `reid` Stage 6 — AFLink stitcher | None | Raw pixel centroids, 100 px limit — rejects true re-entries during pans |
| `reid` Stage 7b — Kalman backfill | None | Zero-velocity initialisation, no GMC — trajectory drifts during pans |

ORB-GMC was added to the tracker core and works. It was never forwarded to the two downstream stages that have the same problem. Both Stage 6 and Stage 7b have code comments acknowledging the gap.

### Pattern 3: Appearance Signals Built Then Stranded

| Branch | Appearance signal | What happened |
|---|---|---|
| `experiment/post-analysis` | AdaFace face embeddings | Used — face coverage structurally too low |
| `bodyreid` | 48-dim colour histograms (70% merge weight) | Built, used for ~4 days, deleted without documented failure analysis |
| `bodyreid` | OSNet body ReID | Briefly used, replaced by CLIP |
| `bodyreid` | CLIP ViT-B/16 body embeddings | Used in merge — domain mismatch, not a re-ID model |
| `bodyreid` | OccluBoost in-tracker ReID | Disabled (ISSUE-006 interim) — never re-enabled |
| `reid` | PRTreID body embeddings (Stage 2b) | Built, GPU-validated, producing correct output — **unconsumed** |

Every generation built at least one appearance signal. None survives into the live code path. The pipeline today runs on geometry alone.

### Pattern 4: Tracker Backend Churn

| Branch | Tracker | Commits | Outcome |
|---|---|---|---|
| `bodyreid` | ByteTrack (inherited) | 0 | Replaced |
| `bodyreid` | DeepOCSORT (standalone) | 1 | Replaced quickly |
| `bodyreid` | DeepOCSORT (BoxMOT) | 5 | Tuned, abandoned |
| `bodyreid` | OccluBoost + CLIP weights | 3 | Wrong weight format |
| `bodyreid` | OccluBoost + sports weights | 1 | 14 IDs on 300-frame test, then ReID disabled |
| `bodyreid` | BoostTrack | 4 | All distinguishing features disabled, reverted |
| `bodyreid` | OccluBoost with ReID off | 2 | Final `bodyreid` state |
| `reid` | Custom BoostTracker | ~14 | Current — hand-written, no BoxMOT |

Eight distinct configurations across two branches. The recurring cycle: adopt a pre-built backend → discover football-specific incompatibility → tune parameters → disable the distinguishing features → abandon. The project found better results building a tracker from specific algorithmic components (HMIoU, Soft BIoU, ROCM decay from published papers) than adapting any complete pre-built solution.

---

## 5. Open Risks in the Current Architecture

### Risk 1 — Stage 2b Consumer Does Not Exist
**Scope:** OCCLUSION (~28%) + REENTRY (~29%) = ~57% of measured tracking error budget.

The PRTreID producer is validated and runs on every pipeline execution. No downstream stage reads its output. Every GPU-hour spent on Stage 2b currently produces zero quality benefit. The consumer design (blending cosine similarity with HMIoU in the cascade match cost) is specified but not implemented.

**Severity: 🔴 Critical**

### Risk 2 — AFLink Cannot Stitch Across Camera Pans
**Scope:** All re-entries occurring during or after panning sequences are silently missed.

At moderate pan speed (5 px/frame) over the maximum allowed gap (60 frames), a stationary player shifts 300 px in camera space. The AFLink spatial filter (100 px) rejects this. At fast pan (~36 px/frame), the displacement is 2,160 px — two orders of magnitude beyond the filter. The ORB-GMC that correctly handles this in Stages 3/4 produces no output accessible to Stage 6.

**Severity: 🔴 Critical**

### Risk 3 — Kalman Backfill Drifts During Pans
**Scope:** All gap-filled segments during panning sequences carry positional drift.

Stage 7b's bidirectional Kalman uses zero initial velocity and has no access to camera-motion estimates. During pan sequences, the predicted box positions drift from the true player positions. These segments are marked `is_synthetic = True` in the output, but no downstream consumer currently uses this flag to filter or weight accordingly.

**Severity: 🟡 Moderate**

### Risk 4 — Single-Part Embedding for Partial Occlusion
**Scope:** The 17% of crops rejected by the height gate disproportionately include partially-occluded players.

The PRTreID model is configured with K=1 (single foreground body embedding), the SoccerNet baseline configuration. The multi-part variant (K=5+) with per-part visibility gating is designed specifically for partial occlusion — each visible body part generates a separate embedding, and occluded parts are masked from the similarity computation. K=1 degrades under occlusion identically to a global descriptor. This risk is partially mitigated by K=1 being the validated football baseline; it may be sufficient for full-body crops.

**Severity: 🟡 Moderate**

### Risk 5 — Chunk-Parallel Tracker Seam Fragmentation (Latent)
**Scope:** Long matches requiring `TRACKER_N_CHUNKS > 1` would introduce identity breaks at chunk boundaries.

With the default `TRACKER_N_CHUNKS = 1`, forward and backward tracking each run as a single full-length pass. The chunked architecture exists but is untested at N > 1 — players active at chunk boundaries receive new track IDs and Stage 6 stitching may not reconnect them reliably (Stage 6 is appearance-blind and has the pan-compensation gap). This risk is not triggered at default settings.

**Severity: 🟡 Moderate (latent)**

### Risk 6 — Kalman Constants Not Calibrated for Football
**Scope:** Association quality during sprints, especially at track initialisation.

The Kalman velocity covariance constants come from the original Deep SORT pedestrian tracking research. Pedestrian walking speeds are roughly 1–2 m/s; football sprint speeds are roughly 8 m/s, corresponding to 50–70 px/frame at standard zoom. The velocity covariance may be too tight for football, causing the Mahalanobis-gated association to reject a sprinting player as "too far from prediction," spawning a duplicate track. The `TRACKER_MAX_AGE = 60` frames provides a re-acquisition window, at the cost of 2.4 seconds of ghost-track lifetime.

**Severity: 🟡 Moderate**

### Risk 7 — Casual Clothing Advantage Unexploited
**Scope:** Upside opportunity, not a failure mode.

ps.md explicitly notes that casual clothing raises inter-player appearance variance, making individuals more separable than they would be in identical kits. The current pipeline uses no appearance signal. Once the Stage 2b consumer is wired, the embedding thresholds should be calibrated for this footage's higher discriminability rather than assuming kit-level visual similarity. The risk is that the consumer is tuned too conservatively, discarding a genuine advantage.

**Severity: 🟢 Low (upside opportunity)**

---

*End of technical audit.*

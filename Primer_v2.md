# SportsAlgo CV Pipeline — Project Primer (Research Reference) — v2

> **v2 update (2026-06-22):** corrected against diagnosed findings. Lines that contradicted
> measured evidence are fixed; new operational findings are summarized here and detailed in
> the companion `FINDINGS_AND_DECISIONS.md`. Changes are itemized in the changelog handed
> over with this file.

## What this is
Computer vision pipeline for grassroots football analytics: player detection, tracking, and identity assignment, producing per-player stats (distance, speed, heatmaps, sprint count/distance, ball possession, pass/shot/touch events). Built as an internship project for SportsAlgo / ClayGrounds.

## Input data and footage characteristics
- Pixellot **Air NXT** dual-stream footage. The camera head has **two wide-angle modules** (~180° combined); the VPU **stitches** them into a single panoramic, and the zoom stream is a **digital crop from that stitched panorama**:
  - **Panoramic stream**: ~3840×900, static wide-angle, covers full pitch. Intended for geometry/world-coordinates via homography — **but the homography is currently non-functional** (see "Geometry / homography status" below). It is a *stitched, wide-angle (distorted) composite*, not a clean single-pinhole image.
  - **Zoom stream**: 1080p — a digital crop/pan window over the static panoramic source, **not** an independently moving physical camera. The "panning" is crop-window movement over a static image. The stitch **seam** and residual wide-angle **lens distortion** of the panoramic are inherited by the zoom because the zoom is cropped from it.
- Pan characteristics: continuous (not intermittent/event-based), biaxial (horizontal AND vertical). Pace is **predominantly slow-to-medium, with a fast tail during play/ball transitions** — fast pans do occur (measured: ~36 px/frame at one peak, ~49–54 px/frame on counter-swing, a ~90 px/frame peak-to-counter swing). *(Corrects v1 "never fast.")*
- Pixellot API does not expose crop-window metadata — zoom-to-panoramic registration requires feature matching (ORB/SIFT), not a direct coordinate mapping.
- **Players wear casual/non-uniform clothing**, not standardized team kits — grassroots, not pro. Jersey color/pattern is NOT a reliable grouping/disambiguation signal. Any approach relying on clothing-color clustering or team-kit grouping will not transfer. **Nuance added in v2:** casual clothing *raises* inter-player appearance variance, which is an **asset for intra-match individual ReID** (two players in random clothes are more separable than two in identical kits). It is only a liability for (a) team grouping — not needed here — and (b) long-term same-player-across-matches identity — the face gallery's job.
- Player size in frame is now quantified (was qualitative in v1). On a representative clip: box **height** p50 ≈ 134 px (p5 79, p95 302); **width** p50 ≈ 58 px. Only ~2% of boxes are <64 px tall; ~82% are ≥96 px tall. Width is the tight dimension (~59% are <64 px wide). Detector confidence correlates with apparent size/distance.
- Lighting: floodlit, can have uneven shadow zones.

## Hardware
- Primary processing: RunPod RTX 6000 Ada, 48GB VRAM total — working ceiling kept at 40GB.
- Secondary/local: Quadro T1000, 4GB VRAM — lighter work, debugging, instrumentation only.
- Three-machine architecture: local laptop (SSH/control), VPS (Docker Compose services), RunPod (GPU via Python venv + RQ worker).

## Architecture — core split
- **Panoramic stream → geometry**: homography, world-coordinate mapping, anonymous blob tracking. *(Currently blocked — see geometry status.)*
- **Zoom stream → identity**: ReID, ball tracking, possession detection.
- **Fusion**: combining both streams in world-coordinate space.

## Detector
- YOLO26-L, run on the zoom stream only. Inference image size 1920.
- **Pose note:** YOLO26-pose-L was tried and **dropped detections on small players** (keypoint head fails at p50 width ~58 px). Anything pose-derived (pose-ReID, skeleton features, pose-guided association) inherits this failure and is **off the table** until detection resolution is solved.

## Current pipeline stage (active work)
9-step detector/tracker pipeline on the zoom stream:
1. YOLO26-L detection
2. Cached detections (Stage-2 NMS)
3. Forward pass — BoostTrack++ with ORB-GMC
4. Backward pass — BoostTrack++ with ORB-GMC
5. Merge forward/backward
6. AFLink stitching — **geometric/temporal heuristic, NOT appearance-based** (despite any older text calling it an "appearance-based linkage model"). `score_pair()` is a pure spatial/temporal/size heuristic on pixel centroids; the interface was explicitly left pluggable for a model-based scorer later. **This is the planned long-term appearance injection point.**
7. Backfill
8. Smoothing
9. New fields: `box_source`, `is_synthetic`, `track_confidence`

## Diagnosed failure modes (quantified — new in v2)
From an overlay-tagged analysis of 94 new-ID events on a representative clip:

| Cause | Count | % | Notes |
|---|---|---|---|
| REENTRY | 27 | 28.7% | player returns from edge — **appearance-addressable** |
| OCCLUSION | 26 | 27.7% | hidden behind another player — **appearance-addressable, in-tracker only** |
| NEW_PLAYER | 13 | 13.8% | genuinely new person — *should* create an ID, not a defect |
| PAN_ARTIFACT | 7 | 7.4% | mostly edge-of-FOV Kalman coasting, **not** GMC failure (see below) |
| CHUNK_STITCH | 6 | 6.4% | tagged "Stage-5 seam" — needs disambiguation (fwd/bwd merge seam vs video chunk) |
| SPLIT | 5 | 5.3% | tracker lost then re-found |
| NOISE | 5 | 5.3% | ghost/1-frame detection |
| CHUNK_GHOST | 5 | 5.3% | 1-frame seam artifact |

**Headline:** REENTRY + OCCLUSION = **56% of all new IDs (65% of spurious, non-NEW_PLAYER events)** — appearance is aimed at the dominant failure mode. Motion-side (PAN_ARTIFACT + SPLIT) ≈ 12–15%. The ~50/50 REENTRY-vs-OCCLUSION split is why appearance must enter at **two** points (in-tracker cost for OCCLUSION; AFLink scorer + face gallery for REENTRY).

## Geometry / homography status (new in v2)
- The panoramic is a **two-module, wide-angle, stitched composite**. A single global planar homography cannot be globally correct across the stitch seam, and wide-angle lens distortion violates the pinhole-plane assumption a homography requires.
- Current symptom: undistortion is broken → world transforms produce **impossible velocities** (~25 km/h, 0, garbage). This is the *expected* result of fitting one homography to a stitched distorted image, not a one-line bug.
- **This caps the stats deliverable** (speed/distance/sprints) independently of tracking quality. It is a **separate workstream on the `homography` branch — do not merge into `reid`.**
- Eventual principled fix: register against **known pitch geometry** (center circle, penalty boxes, goal lines have standard dimensions → correspondences to fit distortion+homography jointly), possibly a **two-region/piecewise** homography split at the seam. Status: **parked, audit-only** until tracker work lands.
- Note: ORB-GMC is a **4-DOF similarity transform** (`estimateAffinePartial2D`) between consecutive zoom frames — it is NOT a homography and produces no world coords or velocities. It is unrelated to the velocity bug.

## Crop-window-over-static-panorama (diagnostic frame — new in v2)
Because the zoom is a digital crop over a static panorama, a large share of REENTRY and the edge-coasting "PAN_ARTIFACT" are **the crop window sweeping off stationary players**, not true player exits or true camera motion. A player who never moved gets a new ID purely because the window swept away and back. Implication: world-coordinate tracking on the panorama would dissolve much of REENTRY (the player never leaves the pano frame) — a third dividend of fixing the homography, alongside stats accuracy and future ground-plane association. Does **not** help OCCLUSION (see decisions).

## Hard constraints (do not propose changes that violate these without flagging it explicitly)
- 40GB VRAM ceiling on RunPod (48GB card).
- Config-driven parameters — no hardcoded magic numbers in tracker logic.
- **Loud failure on anomalies — silent fallbacks/defaults are bugs.** (Active violation found: ORB-GMC logs all four failure-return paths at DEBUG, invisible in production. Fix to loud; low-impact but a rule violation.)
- System-wide fixed enrollment gallery for ReID (fixed constraint). **Role clarified:** the gallery is the **long-term, cross-match identity anchor** (face-based). Body ReID is **intra-match short-term** tracker glue and need only be *locally* discriminative (~22 people), not globally unique.
- Aggressive safe parallelism is the top speed lever — fwd/bwd passes run in parallel where possible.
- Casual clothing means appearance/color-based **grouping** is unreliable as a primary signal — flag any jersey-color/pattern fix as a constraint violation. (Per-person appearance *embeddings* are allowed and are the plan; team-kit *color clustering* is not.)

## What's been tried (do not re-suggest without checking this first)
- **Tracker evolution**: DeepOCSORT (`embedding_off`, `cmc_off` — bare IoU on a panning camera) → diagnosed root cause of fragmentation → OccluBoost/BoxMOT + clip_market1501.pt ReID (YAML silent-ignore bug, TorchScript weight extraction error, CMC contradiction) → current YOLO26L + BoostTrack++ + AFLink.
- **Body ReID (old `bodyreid` branch, intra-match)**: used **OpenAI CLIP ViT-B/16** as the body embedding (worst-case: zero-shot CLIP image features rank near-bottom for ReID), **224×224 square resize** (distorts 2.3:1 players), and was **post-hoc only** (embeddings never seen by the tracker → structurally could not touch mid-track OCCLUSION swaps). Matched dissimilar players (e.g., all-black ↔ black-socks). **Salvageable primitive: the negative graph** (tracks overlapping >3 frames can't share an identity).
- **Face ReID (global gallery)**: InsightFace buffalo_l + AdaFace — bottlenecked at ~12% of tracks with face detections, 0.38% reaching the 3-vote threshold. **v2 nuance:** not only a crop-extraction bug — at p50 player height ~134 px the face region is ~15–18 px, near the floor for AdaFace/ArcFace. Face is a **low-recall, high-precision long-term booster**, not a short-term association cue.
- **Camera motion compensation**: ORB-GMC. **Corrected in v2:** pan is biaxial and *does* go fast on transitions, but **GMC is robust to it** — measured inliers stayed ≥529 through a ~90 px/frame swing; it correctly compensated at the frame previously blamed for a "GMC failure." GMC is **not** a current fragmentation suspect and needs no robustness tuning. (Only fix: make its silent DEBUG failure-returns loud.)
- **Detection confidence investigated and cleared**: no horizontal-position bias; vertical effect was a distance/bbox-size confound, not a positional bug. Detection layer sound, not a suspect.
- **Chunk boundaries** *(was "undiagnosed open variable" in v1)*: **tested.** On the single-chunk (`N_CHUNKS=1`) run there are no internal boundaries, so it is a non-issue there. Two real defenses confirmed: 120-frame overlap per chunk side, and AFLink running **once over the whole post-merge table** (so it can stitch any seam). **Caveat:** the multi-chunk RunPod path (N>1) was **not** exercised, so chunk fragmentation is "low-risk, untested for N>1," not "ruled out." Re-test only when running multi-chunk on RunPod.

## Note on current matching approach (updated decision in v2)
The detection-to-track assignment was being reconsidered. **Decision:** do **not** swap BoostTrack++. It is already a competitive sports *motion* tracker (Soft-BIoU buffer = 0.25·box_height is conceptually the ExpansionIoU lever; it has ORB-GMC and ROCM velocity decay). The actual missing capability is the **appearance modality**, injected as a **gated** signal at two points (Stage 3/4 cost + AFLink scorer). Hungarian (`linear_sum_assignment`) stays — it is optimal per-frame; the change is the **cost** and the **gating**, not the solver. Reserve lever if dense scrums stay noisy: SparseTrack-style **pseudo-depth cascade** (appearance-free decomposition of the contested set before the solve).

## ReID model decision (new in v2)
- **Do not** use: Market-1501 OSNet (cross-domain collapse), frozen DINOv2/CLIP/SigLIP2 as ranking embeddings (benchmark-poor zero-shot), or the old CLIP ViT-B/16 body path.
- **Use (inference-only):** a **part-based sports ReID** model — **PRTreID / BPBReID**. Part-based → per-region embeddings with visibility weighting → **occlusion-robust by design** (down-weights the occluded region instead of pooling the occluder in). Sports-pretrained → in-domain. Released weights → satisfies "inference only" (which means *no training*, not *self-supervised zero-shot*). **Ignore PRTreID's team-affiliation head** (trained on kits — meaningless on casual clothing).
- **Gating is as important as the model.** Motion proposes the candidate set; appearance only disambiguates among motion-plausible candidates; appearance is weighted **below** a confident motion match, **never frame-global, never an override.** Skip the appearance term for crops below ~96 px tall and **log the skip loudly.** The old "all-black ↔ black-socks" error was primarily a gating failure, not only a model failure.

## Track lifecycle / max_age decision (new in v2)
`TRACKER_MAX_AGE=60` is likely **too long** for a panning crop window: a player swept off-edge coasts ~60 frames (2.4 s @ 25 fps) generating **phantom Kalman boxes**, which create **false temporal overlaps that poison the negative-graph** mutual-exclusion constraint. **Decision: ghost coast tracks are unacceptable** → lifecycle goes **appearance-gated / shorter**, not "coast long and clean up post-hoc." With a reliable embedding, re-acquisition is appearance-gated rather than blind-IoU-gated, so we don't need a long blind coast.

## Dev environment
- Antigravity IDE: custom Rules (investigation-before-proposing, immutable constraints, no silent concurrency changes, token discipline), Workflows.
- Claude Code: terminal-based agentic work alongside Antigravity, `CLAUDE.md` at repo root.

## Working style / what good help looks like here
- Confirm understanding of stated constraints before proposing architectural changes.
- Ask what's already been tried and failed before recommending models/tools/fixes.
- Don't collapse a stated range of values into a single worst-case assumption.
- Flag issues by severity, be direct and technical, skip the padding.
- Don't propose a fix until the failure mode / root cause is actually established — investigate first.
- Treat casual-clothing/non-uniform-kit footage as a hard constraint on any appearance-based **grouping**, not an edge case.

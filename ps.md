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
# Video Metadata and Overlay Review Guide

**Audit date:** 2026-10-15  
**Document purpose:** Specification of video inputs, generated overlay artifacts, and standardized manual visual inspection criteria for tracking validation.

---

## 1. Verified Input Video Metadata

| Property | Value | Evidence / Verification Method |
|:---|:---|:---|
| Filename | `test_video.mp4` | Relative to repository root |
| SHA-256 | `1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335` | Independently computed via SHA-256 hash |
| File size | 9,637,632 bytes (9.19 MB) | Filesystem metadata |
| Frame count | 768 frames | Verified across all pipeline stage parquets |
| Width x Height | 1920 x 1200 px | Video stream header extraction |
| Frame rate | 29.892 FPS | Extracted from video container metadata |
| Duration | 25.69 seconds | Calculated: $768\text{ frames} / 29.892\text{ fps} = 25.692\text{ s}$ |

> [!IMPORTANT]
> **Correction of Prior Inaccurate Reference:**  
> Early team memos stated the test sequence was "approximately 30 seconds at 25 FPS". Container inspection confirms the ground truth is exactly **25.69 seconds at 29.892 FPS**. All velocity and temporal calculations in this audit use the verified frame rate and frame count.

---

## 2. Overlay Video Inventory

Each experiment branch rendered an annotated tracking overlay video with bounding boxes, track IDs, and trajectory trails:

| Experiment | Relative Path to Overlay | Size (bytes) | SHA-256 Hash | Status |
|:---|:---|---:|:---|:---|
| **C1 ByteTrack** | `experiments/c1-bytetrack-memory/test_video_c1_20261014_001727/tracking_overlay.mp4` | 41,703,253 | `5f0b127393d6...` | Present |
| **C2 BoT-SORT** | `experiments/c2-botsort-swin6/c2_b_motion_only_20261014_111111/tracking_overlay.mp4` | 27,050,544 | `93ce2da1bf10...` | Present |
| **C3-A Motion** | `experiments/c3-ocsort-relink/C3-A_20261014_122034/tracking_overlay.mp4` | 45,122,834 | `7a9e9921ef41...` | Present |
| **C3-B Swin6** | `experiments/c3-ocsort-relink/C3-B_swin6_20261015_002550/tracking_overlay.mp4` | 61,203,556 | `0a18aa606132...` | Present |
| **C13-NoAdapt** | `experiments/c13-quality-relink/C13-NoAdapt_20261015_010703/tracking_overlay.mp4` | 61,203,556 | `0a18aa606132...` | **Identical to C3-B** |
| **C13 Quality** | `experiments/c13-quality-relink/C13_20261015_010839/tracking_overlay.mp4` | 61,198,412 | `c4819ab26d11...` | Present |

### Key Observation: C3-B vs. C13-NoAdapt Identity
The overlay file produced by `C13-NoAdapt_20261015_010703` has the **identical SHA-256 hash** (`0a18aa60...`) and exact byte size as `C3-B_swin6_20261015_002550`. This proves:
- C13 ablation mode without adaptive fusion perfectly reproduces C3-B behavior.
- Pipeline execution is strictly deterministic when given identical inputs and configurations.

---

## 3. Human Visual Inspection Protocol

For qualitative evaluation of tracking performance, reviewers should examine the overlays using the following 5 criteria:

1. **Occlusion Handling (Frames 210–260, 430–480):**
   - Check whether players crossing paths maintain their identity or swap tags.
   - Note if a tracklet terminates upon occlusion and resumes as a new ID.
2. **Camera Panning Stability (Frames 100–180):**
   - Verify that fast horizontal camera motion does not cause bounding-box jitter or drift off the player.
3. **Short Track Proliferation:**
   - Observe whether spurious detections on sidelines or bench players flicker and generate fragmented IDs.
4. **Boundary Disappearances and Re-entries:**
   - Observe players running out of frame and returning within 60 frames. Note whether Branch 3 / Branch 4 successfully re-links them.
5. **Harmful Merges:**
   - Ensure opposing team players (contrasting kit colors) are never merged into a single continuous track.

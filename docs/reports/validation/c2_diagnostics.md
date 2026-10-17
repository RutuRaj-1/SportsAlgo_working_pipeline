# C2 Diagnostics: BoT-SORT Execution and Blocker Audit

**Audit date:** 2026-10-15  
**Experiment label:** C2-B (BoT-SORT + Swin6 with GMC ON)  
**Run directory:** `experiments/c2-botsort-swin6/c2_b_motion_only_20261014_111111`  
**Branch:** `exp/02-botsort-swin6`  
**Commit at execution:** `8398667c2d1bca854eead4fc73f8b80fc222f281`  

---

## 1. Executive Summary

The experiment conducted on `exp/02-botsort-swin6` is designated `c2_b_motion_only_20261014_111111`. While intended to evaluate BoT-SORT with Swin6 appearance feature fusion and Global Motion Compensation (GMC), **appearance fusion was never exercised on real data**.

An explicit runtime blocker forced execution into a `PRELIMINARY_MOTION_ONLY` fallback mode. Consequently, all reported metrics for C2 represent a geometry-only BoT-SORT tracker with camera motion compensation, rather than an appearance-enhanced multi-object tracker.

---

## 2. Evidence of the External Blocker

The execution log at `experiments/c2-botsort-swin6/c2_b_motion_only_20261014_111111/logs/c2_run.log` records the following warning at startup (11:11:11):

```text
[WARNING] EXTERNAL BLOCKER: Swin6 checkpoint 'models/reid/swin6_from_test2_390549449.pth.tar' 
and precomputed 'stage_2b_embeddings.parquet' are missing from local environment. 
Dependencies timm and prtreid are not installed. 
Operating under PRELIMINARY_MOTION_ONLY fallback.
```

### Fact Verification:
1. **Checkpoint missing:** The required model checkpoint `models/reid/swin6_from_test2_390549449.pth.tar` was absent from the local filesystem.
2. **Precomputed embeddings missing:** Unlike Branch 3 and Branch 4 (which had `stage_2b_embeddings.parquet`), Branch 2 had no cached embedding parquet.
3. **Missing dependencies:** The packages `timm` and `prtreid` were not installed in the execution environment at that time.
4. **Execution impact:** The appearance distance function was set to `None` (`app_distance_fn=None`), causing `botsort_match()` in `src/exp_det_track/tracker/matching.py` to evaluate only IoU distance and motion, completely ignoring `BOTSORT_APP_WEIGHT = 0.2`.

---

## 3. Independently Computed Metrics

From the output parquet artifact `experiments/c2-botsort-swin6/c2_b_motion_only_20261014_111111/pipeline/stage_9_final.parquet` (SHA-256: `631eeb36e6ea9c2184f981ffba18fb8f921f0084f71a067f9d8544c0175b565a`, size: 405,103 bytes):

| Metric | C2 Manifest Value | Independently Computed | Verification Status |
|:---|---:|---:|:---|
| Total rows | 14,129 | 14,129 | **VERIFIED** |
| Synthetic rows (`is_synthetic=True`) | Not stated | 1,850 | **NEW CALCULATION** |
| Real detection rows | Not stated | 12,279 | **NEW CALCULATION** |
| Unique tracks | 80 | 80 | **VERIFIED** |
| Mean track length (TOTAL incl. synth) | 176.61 f | 176.61 f | **VERIFIED** |
| Median track length (TOTAL) | 136.5 f | 136.5 f | **VERIFIED** |
| P25 track length (TOTAL) | 26.5 f | 26.5 f | **NEW CALCULATION** |
| P75 track length (TOTAL) | 264.0 f | 264.0 f | **NEW CALCULATION** |
| P90 track length (TOTAL) | 488.5 f | 488.5 f | **NEW CALCULATION** |
| Min track length (TOTAL) | 1 f | 1 f | **VERIFIED** |
| Max track length (TOTAL) | 768 f | 768 f | **VERIFIED** |
| Short tracks < 5 f (TOTAL) | 4 | 4 | **VERIFIED** |
| Short tracks < 10 f (TOTAL) | 6 | 6 | **VERIFIED** |
| Short tracks < 20 f (TOTAL) | 18 | 18 | **VERIFIED** |
| Duplicate (frame_id, track_id) keys | 0 | 0 | **VERIFIED** (Clean key integrity) |
| Mean track length (REAL detections only) | — | 153.49 f | **NEW CALCULATION** |
| Median track length (REAL detections only) | — | 108.5 f | **NEW CALCULATION** |

---

## 4. Root Cause of Row Count Reduction (16,678 → 14,129)

Prior informal discussions speculated whether C2 suffered from row dropping or missing detections. The independent investigation reveals the actual algorithmic cause:

1. **Two-stage confidence thresholding:**
   - BoT-SORT partitions detections into high-confidence (`conf >= BOTSORT_HIGH_CONF_THRESH = 0.60`) and low-confidence (`0.35 <= conf < 0.60`).
   - Unmatched low-confidence detections are explicitly discarded; they are **never allowed to initiate new tracks**.
2. **Fewer stage-3 tracklets:**
   - In baseline, all detections above confidence threshold initiate tracks, resulting in 158 stage-3 tracklets.
   - In C2, the conservative track initiation yields only 103 stage-3 tracklets.
3. **Reduced downstream synthetic backfilling:**
   - With 55 fewer tracklets, stage-7 interpolation and stage-8 smoothing generate fewer synthetic bridge frames (1,850 synthetic rows in C2 vs. 2,223 in baseline).
   - Real detections assigned to tracks are 12,279 in C2 vs. 14,455 in baseline. The 2,176 unassigned real detections were low-confidence noise or false positives rejected by the stricter initiation threshold.
4. **No data corruption:**
   - Every row present in stage 9 traces back to a valid stage-1 detection or valid synthetic interpolation. There is zero evidence of unhandled dropouts or pipeline corruption.

---

## 5. Runtime Discrepancy Analysis

- **Documented in team chats:** "495.62 seconds".
- **Observed in actual run log:** Stages 3–9 executed in **17.8 seconds**.
- **Explanation:** The 495.62 s figure includes offline GPU feature extraction (stage 1 detection + stage 2b embedding inference on 768 frames). Because C2 was executed starting at stage 3 using cached inputs without running local Swin6 inference, the actual runner completed in under 18 seconds.

---

## 6. Audit Verdict

- **Classification:** **SUPPORTED (Motion-Only Path Only) / BLOCKED (Appearance Path)**.
- **Experimental validity:** The geometry-only BoT-SORT implementation is verified and produces valid tracking data without crashes or corrupt keys. However, the claim of evaluating Swin6 appearance fusion in BoT-SORT is unsupported because the required model and feature extraction never executed.

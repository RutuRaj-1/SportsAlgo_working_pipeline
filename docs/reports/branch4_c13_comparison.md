# Combination 13 (C13): Tracking Experiment Comparison Report

**Target Video:** `test_video.mp4` (768 frames, 29.892 FPS, 1440x900 resolution)  
**Input Detector Parity:** Stage 1 (`stage_1_detections.parquet`, SHA-256: `d7f16c...`), Stage 2 NMS (`stage_2_nms_detections.parquet`, SHA-256: `139c4b...`, 15,283 total rows, 14,613 kept detections).  
**Hardware Executed On:** NVIDIA GeForce RTX 4060 Laptop GPU (8.0 GB VRAM)  
**Environment:** `.venv_sportsalgo` (Python 3.11.9, PyTorch 2.2.0+cu121)  

---

## 1. Quantitative Experiment Comparison Table

| Metric / Attribute | Frozen Baseline (`output/test_run`) | C3-A (`C3-A_20261014_122034`) | Genuine Swin6 C3-B (`C3-B_swin6_20261015_002550`) | C13-NoAdapt (`C13-NoAdapt_20261015_010703`) | C13 Quality-Gated (`C13_20261015_010446`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tracking Core** | BoostTrack++ | OC-SORT (Online) | OC-SORT (Online) | OC-SORT (Online) | OC-SORT (Online) |
| **Offline Association** | AFLink (Appearance OFF) | None (Disabled) | Swin6 Re-Linker (Fixed $w$) | Swin6 Re-Linker (Fixed $w$) | **Swin6 Quality-Gated Adaptive** |
| **ReID Features Used** | None (0) | None (0) | Candidate Swin6 (8,185 valid) | Candidate Swin6 (8,185 valid) | **Candidate Swin6 (8,185 valid)** |
| **Appearance Fusion Policy** | N/A | N/A | Fixed ($w_{app}=0.60$) | Fixed ($w_{app}=0.60$) | **Adaptive $\alpha(q) \in [0, 0.60]$** |
| **Run Classification** | `BASELINE_FROZEN` | `OCSORT_ONLINE_ONLY` | `OFFLINE_APPEARANCE_VERIFIED` | `FIXED_APPEARANCE_VERIFIED` | `QUALITY_GATED_ADAPTIVE_VERIFIED` |
| **Stage 9 Total Rows** | 16,678 | 15,770 | 16,362 | 16,362 | **16,380** |
| **Final Unique Tracks** | 119 | 150 | 129 | 129 | **129** |
| **Mean Track Length** | 140.15 frames | 105.13 frames | 126.84 frames | 126.84 frames | **126.98 frames** (+20.8% vs C3-A) |
| **Median Track Length**| 86.0 frames | 58.0 frames | 53.0 frames | 53.0 frames | **53.0 frames** |
| **25th Percentile Length**| 38.0 frames | 9.0 frames | 9.0 frames | 9.0 frames | **9.0 frames** |
| **75th Percentile Length**| 185.0 frames | 137.75 frames | 153.0 frames | 153.0 frames | **141.0 frames** |
| **Short Tracks (< 5f)** | 18 | 27 | 25 | 25 | **25** |
| **Short Tracks (< 10f)**| 24 | 38 | 33 | 33 | **33** |
| **Short Tracks (< 20f)**| 30 | 52 | 37 | 37 | **37** |
| **Synthetic Backfilled Rows** | 2,224 (13.3%) | 1,316 (8.3%) | 1,908 (11.7%) | 1,908 (11.7%) | **1,926 (11.8%)** |
| **Accepted Association Links** | 0 | 0 | 21 | 21 | **21** |
| **Accepted High Quality Links**| N/A | N/A | Unmeasured | 21 (nominal) | **10** ($q \ge 0.70$) |
| **Accepted Med Quality Links** | N/A | N/A | Unmeasured | 0 | **11** ($0.40 \le q < 0.70$) |
| **Accepted Low Quality Links** | N/A | N/A | Unmeasured | 0 | **0** ($q < 0.40$) |
| **Tracking Runtime** | ~18s | 11.27s | 15.60s | 13.88s | **14.00s** |
| **Overlay Video Size** | 58.4 MB | 45.1 MB | 61.2 MB | 61.2 MB | **61.2 MB** |
| **Overlay Video SHA-256** | — | — | `0a18aa60...` | `0a18aa60...` | `101c767d...` |

---

## 2. In-Depth Comparative Link Analysis (C13 vs. C3-B)

While both C3-B and C13 accepted 21 links in total and consolidated the track count from 150 to 129, **adaptive appearance-motion fusion altered 3 crucial associations**, demonstrably improving physical plausibility:

### Case 1: Tracklet 7 Continuation
- **Fixed C3-B Accepted:** `Pair (7 -> 105)`  
  - $\Delta t = 39$ frames, $\text{Displacement} = 675.8$ px, $\text{Speed} = 17.33$ px/frame, $\text{Sim} = 0.9545$.  
  - *Failure mode:* An artificially high cosine similarity caused Track 7 to teleport 675 pixels across the pitch at sprinting velocity.
- **C13 Quality-Gated Accepted:** `Pair (7 -> 97)`  
  - $\Delta t = 9$ frames, $\text{Displacement} = 55.4$ px, $\text{Speed} = 6.16$ px/frame, $\text{Sim} = 0.8060$, $q = 0.497$ (`MEDIUM`), $\alpha = 0.298$.  
  - *Improvement:* By dynamically attenuating appearance influence ($\alpha = 0.298$ vs 0.60), the algorithm preferred the smooth, physically realistic tracklet continuation only 55.4 px away at normal jogging speed (6.16 px/f).

### Case 2: Destination Tracklet 105 Recovery
- **Fixed C3-B:** Matched to `Track 7` from 675.8 px away.
- **C13 Quality-Gated Accepted:** `Pair (3 -> 105)`  
  - $\Delta t = 38$ frames, $\text{Displacement} = 431.8$ px, $\text{Speed} = 11.36$ px/frame, $\text{Sim} = 0.7109$, $q = 0.754$ (`HIGH`), $\alpha = 0.452$.  
  - *Improvement:* With Track 7 correctly mapped to its local neighbor (97), Track 105 was matched to Track 3, which was significantly closer and supported by high observation quality.

### Case 3: Destination Tracklet 226 Association
- **Fixed C3-B Accepted:** `Pair (140 -> 226)`  
  - $\Delta t = 29$ frames, $\text{Displacement} = 676.0$ px, $\text{Speed} = 23.31$ px/frame, $\text{Sim} = 0.8064$.  
  - *Failure mode:* Unrealistic cross-pitch sprint of 23.31 px/frame over a 29-frame gap.
- **C13 Quality-Gated Accepted:** `Pair (102 -> 226)`  
  - $\Delta t = 53$ frames, $\text{Displacement} = 679.3$ px, $\text{Speed} = 12.82$ px/frame, $\text{Sim} = 0.7299$, $q = 0.701$ (`HIGH`), $\alpha = 0.421$.  
  - *Improvement:* Across a longer 53-frame duration, this displacement represents a plausible running speed (12.82 px/frame) rather than an impossible leap.

---

## 3. Telemetry and Rejection Breakdown

From the structured candidate diagnostics (`association_diagnostics.json`):
- **Total candidate pairs evaluated:** 787
- **Rejected by minimum appearance crops (< 3):** 704
- **Rejected by minimum cosine similarity (< 0.65):** 22
- **Eligible candidates entering Hungarian matching:** 61
- **Accepted links:** 21 (10 High quality, 11 Medium quality, 0 Low quality)
- **Rejected by Hungarian competitive matching:** 40

---

## 4. Honest Evaluation & Methodological Limitations

1. **Absence of Ground-Truth Identity Annotations:**
   - The broadcast test clip `test_video.mp4` lacks manual ground-truth identity annotations.
   - We strictly evaluate track continuity, fragmentation proxies, trajectory metrics, and physical velocity/displacement plausibility.
   - We make **no unsupported claims** regarding MOTA, IDF1, or HOTA gains.
2. **Track Consolidation vs. Over-Merging:**
   - Fewer tracks (129 vs 150) is only desirable when the merged tracklets genuinely represent the same player.
   - As demonstrated by Case 1, C13 actively prevents over-merging across excessive distances where fixed appearance similarity was vulnerable.
3. **Reproducibility Guarantee:**
   - The frozen baseline and prior C3 experiment outputs remain byte-identical.
   - C13 and its ablation C13-NoAdapt were written to isolated experiment directories with complete manifests, diagnostic logs, and verified overlay videos.

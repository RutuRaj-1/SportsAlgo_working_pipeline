# Four-Branch Comparative Results

**Data source:** Independently recomputed from stage_9_final.parquet for each run.  
**Track length convention:** TOTAL (includes synthetic backfilled rows) unless marked REAL.  
**Video:** `test_video.mp4` — 768 frames, 29.892 FPS, 1920×1200, 25.69 s.

---

## Primary Results Table

| Metric | Baseline | C1 ByteTrack | C2 BoT-SORT | C3-A Motion | C3-B Swin6 | C13-NoAdapt | C13 QualGated |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **Run ID** | baseline | `20261014_001727` | `20261014_111111` | `20261014_122034` | `20261015_002550` | `20261015_010703` | `20261015_010446` |
| **Branch** | `main` | `exp/01` | `exp/02` | `exp/03` | `exp/03` | `exp/04` | `exp/04` |
| **Commit** | `0ffbede` | `e12d0d8` | `8398667` | `13f2ee3` | `400c3b0` | `400c3b0` | `0761b11` |
| **Appearance active** | No | No | No¹ | No | Yes | Yes | Yes |
| **Total rows** | 16,678 | 14,228 | 14,129 | 15,770 | 16,362 | 16,362 | 16,380 |
| **Synthetic rows** | 2,223 | 936 | 958 | 1,316 | 1,908 | 1,908 | 1,926 |
| **Real rows** | 14,455 | 13,292 | 13,171 | 14,454 | 14,454 | 14,454 | 14,454 |
| **Unique tracks** | 119 | 79 | 80 | 150 | 129 | 129 | 129 |
| **Mean TL (TOTAL)** | 140.15 f | 180.10 f | 176.61 f | 105.13 f | 126.84 f | 126.84 f | 126.98 f |
| **Median TL (TOTAL)** | 86.0 f | 136.0 f | 136.5 f | 58.0 f | 53.0 f | 53.0 f | 53.0 f |
| **P25 (TOTAL)** | 20.0 f | 62.0 f | 60.8 f | 15.2 f | 9.0 f | 9.0 f | 9.0 f |
| **P75 (TOTAL)** | 208.5 f | 235.0 f | 240.5 f | 134.2 f | 153.0 f | 153.0 f | 141.0 f |
| **Max TL (TOTAL)** | 768 f | 686 f | 686 f | 768 f | 768 f | 768 f | 768 f |
| **Short < 5 f** | 18 | 6 | 6 | 25 | 25 | 25 | 25 |
| **Short < 10 f** | 25 | 6 | 6 | 33 | 33 | 33 | 33 |
| **Short < 20 f** | 30 | 9 | 10 | 42 | 37 | 37 | 37 |
| **Accepted links** | N/A | N/A | N/A | 0 | 21 | 21 | 21 |
| **Runtime (stages 3–9)** | ²N/A | 17.7 s | 17.8 s | 11.27 s | 15.60 s | 13.88 s | 14.00 s |
| **SHA-256 verified** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

¹ C2 Swin6 appearance was blocked by missing checkpoint; motion-only fallback only.  
² Baseline runtime is the full pipeline (stages 1–9, includes detection + NMS); not comparable.

---

## Real Track Length Table (Excluding Synthetic Rows)

| Metric | Baseline | C1 | C2 | C3-A | C3-B | C13-NoAdapt | C13 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Mean TL (REAL) | 121.47 f | 168.25 f | 164.64 f | 96.36 f | 112.05 f | 112.05 f | 112.05 f |
| Median TL (REAL) | 58.0 f | 121.0 f | 119.5 f | 44.0 f | 41.0 f | 41.0 f | 41.0 f |
| P25 (REAL) | 8.0 f | 49.0 f | 50.8 f | 8.5 f | 8.0 f | 8.0 f | 8.0 f |
| P75 (REAL) | 188.5 f | 227.5 f | 229.0 f | 125.8 f | 129.0 f | 129.0 f | 126.0 f |

---

## Key Observations

### C1 vs C2 Comparison
Both experiments ran in purely motion-only mode with identical input detections. The marginal differences (79 vs. 80 tracks, 14,228 vs. 14,129 rows) reflect slightly different two-pass detection partitioning strategies:
- ByteTrack (C1): stricter lost-bank memory gate (`lost_iou_thresh=0.5`); lost-bank reactivations: 3.
- BoT-SORT (C2): appearance-fusion path inactive; GMC enabled but effect unquantified.
These are not meaningfully different in motion-only mode.

### C3-A vs C3-B Comparison
The offline Swin6 appearance relinking adds 21 accepted links, reducing tracks (150→129) and increasing mean total TL by +21.71 f (+20.7%). The real-row count is unchanged — relinking merges tracklets, it does not add detections.

### C3-B vs C13 Comparison
C13 quality-gated adaptive fusion changes 3 of the 21 accepted links, adding 18 synthetic rows (+0.11%). The C13-NoAdapt ablation confirms exact C3-B parity when adaptive fusion is disabled.

---

## Non-Comparable Measurements

The following comparisons are **NOT valid** across all experiments:

| Measurement | Reason for non-comparability |
|:---|:---|
| C2 Swin6 appearance metrics | Swin6 never ran for C2 |
| Baseline vs. experiment runtime | Different pipeline stage boundaries |
| C1/C2 vs. C3/C13 track length directly | Different association algorithms affect fragmentation counts differently; track count difference makes direct length comparison misleading |
| Any experiment vs. "146 tracks / 18,900 rows" baseline | Those figures are unverifiable from available artifacts |

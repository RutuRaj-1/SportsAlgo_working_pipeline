# Baseline Integrity Audit

**Audit date:** 2026-10-15  
**Artifact:** `output/test_run/stage_9_final.parquet`  
**Commit:** `0ffbede5ff4cc29e11f8dab2b6b095edac45af59` (tag: `mot-baseline-v1`)

---

## Verified Artifact Identity

| Field | Value |
|:---|:---|
| SHA-256 | `1305c6775c92185f65d14cbc692bb8ff6bd12401bcb45dc9e6d09b477866bbdf` |
| Size | 506,606 bytes |
| Input video SHA-256 | `1ebf52fe617a591616f090b355fe745934a1c3eeafdf53edb5be32e0085ac335` |
| Stage-1 detections SHA-256 | `d7f16c58ba42f0b0419745d46c2625a4aa9cc0d2bd0ae58107f91f63efdf93ad` |
| Stage-2 NMS SHA-256 | `139c4b35faacd13a6d6d23ac65747514e38293b0c6e1732263275bf46d9e4591` |

## Independently Computed Metrics (from parquet)

| Metric | Value |
|:---|---:|
| Total rows | 16,678 |
| Synthetic rows (`is_synthetic=True`) | 2,223 |
| Real detection rows | 14,455 |
| Unique tracks | 119 |
| Mean track length (TOTAL incl. synthetic) | 140.15 f |
| Median track length (TOTAL) | 86.0 f |
| P25 (TOTAL) | 20.0 f |
| P75 (TOTAL) | 208.5 f |
| P90 (TOTAL) | 385.2 f |
| Min track length (TOTAL) | 1 f |
| Max track length (TOTAL) | 768 f |
| Short tracks < 5 f (TOTAL) | 18 |
| Short tracks < 10 f (TOTAL) | 25 |
| Short tracks < 20 f (TOTAL) | 30 |
| Duplicate (frame_id, track_id) keys | 0 |
| Mean track length (REAL detections only) | 121.47 f |
| Median track length (REAL) | 58.0 f |
| P25 (REAL) | 8.0 f |
| P75 (REAL) | 188.5 f |

## Discrepancy Investigation

Prior team messages referenced:
- "C2 baseline: 146 tracks, 18,900 rows"
- "C4 baseline: 144 tracks, 18,875 rows"

These figures do NOT match the verified baseline artifact. The only baseline in this repository is **119 tracks, 16,678 rows**. The 146/18,900 and 144/18,875 figures are unverifiable from available artifacts — they may refer to:
- A longer input clip.
- A different pipeline configuration.
- An intermediate pipeline stage (e.g., stage-5 merged).
- A separate external experiment outside this repository.

**All comparisons in this audit use the verified 119-track / 16,678-row baseline.**

## mot-baseline-v1 Tag Integrity

| Field | Value |
|:---|:---|
| Tag name | `mot-baseline-v1` |
| Tag object SHA | `bd617dcff8fbbba5937a0d47b4ad22ee9836bbf8` |
| Tagged commit | `0ffbede5ff4cc29e11f8dab2b6b095edac45af59` |
| Commit message | "Initial commit: Football Vision tracking and analytics pipeline" |
| Remote tracking | `origin/main` and `origin/reid_experimental` also point to `0ffbede` |
| Status | **INTACT** — tag not modified or deleted |

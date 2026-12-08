# SportsAlgo Semi-Automated Identity & Track Lineage Architecture

> **Scope:** Foundational Architecture Implemented in **Prompt 02** on branch `semiautomated-workflow`  
> **Baseline Reference:** [`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`](./SPORTSALGO_IDENTITY_BASELINE_AUDIT.md) (`a5fa78f`)  
> **Status Distinction:** This document clearly distinguishes **Implemented in Prompt 02** components from **Planned (Prompts 03–07)** components.

---

## 1. Purpose & Baseline Resolution Summary

Prompt 01 (`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`) diagnosed four structural blockers preventing reliable player re-identification and human-in-the-loop verification:

| # | Baseline Finding (`match_5a8abb57` / `job_6fb903d0`) | Prompt 02 Resolution (**Implemented**) |
|---|---|---|
| 1 | **UI Visibility Paradox (`513` vs `"No tracklets available"`):** `AnalysisWorkspacePage` showed `513` Stage 9 tracks from `/analysis` while `/tracklets` returned `initialized: false`, `limit=50` truncated results, and `/tracklets/{track_id}` stopped at `500`. | Explicit `identity_initialized` & `initialized` state separation, `50`-per-page backend pagination (`offset`/`limit`), full-scan `/tracklets/{track_id}` lookup, aligned `lifecycle_state` / `review_status` filters, and explicit Error/Uninitialized UI states in `AnalysisWorkspacePage.tsx` and `HumanReviewPage.tsx`. |
| 2 | **Opaque Track Merging (`513` vs `237` track counts):** Stage 5 and Stage 6 rewrote `track_id` in Parquet files without saving reversible source-to-target mappings (`LEVER_LOG_ENABLED=False`). | Added persistent `stage_5_lineage.json` and `stage_6_lineage.json` sidecar manifests plus composition utility (`compose_track_lineage`) and `GET /api/matches/{match_id}/jobs/{job_id}/lineage`. |
| 3 | **Stage 6 Overlap Collisions (`101` duplicate rows):** GAEC Multicut with `NEG_GRAPH_MIN_OVERLAP=3` merged tracklets sharing `<= 3` frames, producing duplicate `(track_id, frame_id)` keys (`stage_6` -> `stage_8` silently dropped `101` genuine boxes). | Hard `UNIQUE(track_id, frame_id)` invariant checks via Union-Find frame-set intersection inside `aflink.py` (`_greedy_assign_safe`), `multicut.py` (`gaec_seeded_merge`), Stage 6 Gate 6 (`assert_unique_track_frame`), and Stage 7 input validation. |
| 4 | **Weak Cross-Layer Identity Contracts:** Downstream identity code relied loosely on numeric `track_id` without formal separation of detections, Stage 9 tracklet lineage, and verified canonical roster identities. | Formalized `DetectionRef`, `TrackletLineageSummary`, `TrackletRef`, `CanonicalPlayerRef`, and `IdentityAssociationContract` in `src/identity/contracts.py`. |

---

## 2. End-to-End Architecture & Artifact Flow (**Implemented in Prompt 02**)

```mermaid
flowchart TD
    S12["Stage 1 Detect & Stage 2 NMS\n(frame_id, det_idx)"] --> S2B["Stage 2b Swin6 Embeddings\n(stage_2b_embeddings.parquet)"]
    S2B --> S3["Stage 3 Forward Deep-EIoU\n(stage_3_tracks_forward.parquet)"]
    S2B --> S4["Stage 4 Backward Deep-EIoU\n(stage_4_tracks_backward.parquet)"]
    S3 --> S5["Stage 5 Bidirectional Merge\n(stage_5_tracks_merged.parquet)"]
    S4 --> S5
    S5 --> L5["stage_5_lineage.json\n(matched pairs, orphans, S1 dedup drops)"]
    S5 --> S6["Stage 6 AFLink / App-Lead / Multicut\n(JERSEY_MODE conservative guard + frame-conflict veto)"]
    S6 --> G6{"Gate 6:\nUNIQUE(track_id, frame_id)"}
    G6 -->|Pass| L6["stage_6_lineage.json\n(accepted/rejected edges, components)"]
    G6 -->|Fail| FAIL["Abort before write\n(DUPLICATE_TRACK_FRAME_CONFLICT)"]
    S6 --> S7["Stage 7 Backfill\n(Input asserts UNIQUE invariant)"]
    S7 --> S8["Stage 8 GSI Smoothing"]
    S8 --> S9["Stage 9 Final Tracks\n(stage_9_final.parquet)"]
    S9 --> EVAL["Evaluator Diagnostics\n(dup_tf + zero-vis warning + lineage index)"]
    S9 --> IDGEN["POST /identity/generate\ntracklets_index.json + Identity Contracts"]
    L5 --> API["FastAPI Router\n/analysis, /tracklets, /lineage"]
    L6 --> API
    IDGEN --> API
    API --> UI["React UI\nAnalysisWorkspacePage & HumanReviewPage"]
```

---

## 3. Formal Identity Data Contracts (`src/identity/contracts.py`)

**Implemented in Prompt 02.** All downstream identity and API layers separate observation-level coordinates from canonical roster identities:

1. **`DetectionRef`** — Immutable composite reference `(job_id, frame_id, det_idx)` tying detections strictly to Stage 1/Stage 2b parquet keys (`src_det_idx`). Tracklet indexing stores `sample_detection_refs` and total `detection_ref_count`.
2. **`TrackletRef`** — Job-scoped tracklet identity `(job_id, tracklet_id="track_XXXX", source_stage="stage_9", source_track_id, lineage: TrackletLineageSummary)`. Note that `source_track_id` (`int`) is strictly preserved alongside `tracklet_id`.
3. **`CanonicalPlayerRef`** — Roster-anchored player reference `(match_id, player_id, team_id)` whose `player_id` MUST remain `None` unless the tracklet holds a human-verified state (`CONFIRMED` or `MANUALLY_ASSIGNED`).
4. **`IdentityAssociationContract`** — Versioned (`1.0.0`) record binding `TrackletRef`, `CanonicalPlayerRef`, `canonical_player_id` (`Optional[str]`, strictly `None` on `UNREVIEWED`, `CANDIDATE_AVAILABLE`, `REJECTED`, `UNKNOWN`, `DEFERRED`), `lifecycle_state`, `human_review_action`, `rejected_candidate_ids`, and review metadata (`decision_id`, `reviewed_at`).

---

## 4. Stage 5 & Stage 6 Structured Lineage Architecture

**Module:** [`src/exp_det_track/postprocess/lineage.py`](./src/exp_det_track/postprocess/lineage.py)

### 4.1 Stage 5 Sidecar (`stage_5_lineage.json`)
Generated atomically alongside `stage_5_tracks_merged.parquet` inside `stage_5_merge_tracks.py`:
- **Matched Pairs (`hungarian_iou`):** Records `Stage5SourceTrack(stage="stage_3", track_id, direction="forward")` + `Stage5SourceTrack(stage="stage_4", track_id, direction="backward")`, `output_track_id`, `overlap_frames`, `overlap_ratio`, and `mean_iou`.
- **Rejected Pairs:** Captures below-threshold IoU pairs and appearance-vetoed pairs with rejection reasons.
- **Unmatched Tracks & Orphans:** Records `unmatched_forward` and `unmatched_backward_orphan` (`ORPHAN_ID_START = 200_001`).
- **S1 Per-Detection Dedup Attribution:** When `STAGE5_DEDUP_ENABLED=True` drops every frame belonging to a track (as with redundant backward orphans), `dedup_dropped_completely=True` and `output_track_id=None`, ensuring every Stage 3 and Stage 4 ID still appears cleanly in `source_to_output_map`.

### 4.2 Stage 6 Sidecar (`stage_6_lineage.json`)
Generated atomically alongside `stage_6_tracks_stitched.parquet` inside `stage_6_aflink.py`:
- Captures exact `methods_applied` (`aflink_geometric`, `aflink_appearance_lead`, `gaec_multicut`, `swin6_offline_relink`, or `passthrough_disabled`) and `appearance_policy` flags (`jersey_mode`, `part_visibility_all_zero_warning`, etc.).
- Composes Stage 5 -> Stage 6 transitions sequentially across multiple passes (`aflink_id_map`, `app_lead_id_map`, `multicut_id_map`) into `source_to_output_map`, `edges_accepted`, `edges_rejected`, and `components`.

### 4.3 Composition & Legacy Handling (`load_job_lineage`)
- `compose_track_lineage()` validates both sidecars via Pydantic and traces every Stage 6/9 output `track_id` back to its `stage_5_track_ids`, `stage_3_forward_ids`, and `stage_4_backward_ids`.
- For historical runs generated before Prompt 02 (e.g., `job_6fb903d0`), `load_job_lineage()` returns `lineage_available: false` without fabricating provenance.

---

## 5. `UNIQUE(track_id, frame_id)` Integrity Invariant

**Invariant:** No stage downstream of Stage 5 may assign two bounding boxes in the same `frame_id` to the same `track_id`.

1. **AFLink Conflict Safety (`postprocess/aflink.py`):** `_greedy_assign_safe()` maintains a Union-Find partition with cumulative frame sets (`cluster_frames[root]`). Both `run_aflink` and `run_aflink_appearance_lead` veto any transitive or pairwise merge where `cluster_frames[ra] & cluster_frames[rb]` is non-empty, logging `DUPLICATE_TRACK_FRAME_CONFLICT`.
2. **GAEC Multicut Conflict Safety (`postprocess/multicut.py`):** `gaec_seeded_merge()` checks both hard `CANNOT_LINK_CO_PRESENT` neighbors AND `cluster_frames[ra] & cluster_frames[rb]`. Conflicting cluster merges are rejected without dropping rows.
3. **Stage 6 Gate 6 & Stage 7 Input Guard:** `stage_6_aflink.py` executes `assert_unique_track_frame(out_df, "Stage 6")` before writing Parquet, and `stage_7_backfill.py` executes `assert_unique_track_frame(in_df, "Stage 7 Input (Stage 6)")` before backfilling.
4. **Evaluator Auditing (`src/pipeline/evaluator.py`):** Emits `duplicate_track_frame_groups` (`dup_tf`), `duplicate_track_frame_excess_rows`, `unique_track_frame_valid` per stage, `stage_6_duplicate_track_frame_*`, and `final_duplicate_track_frame_*`, plus `part_visibility_all_zero_warning` on `reid_swin6`.

---

## 6. Frontend Tracklet Visibility, Pagination & API Contract

### Backend Endpoints (`src/api_router.py`)
- **`GET /api/matches/{match_id}/analysis`:** Exposes `identity_initialized` and `lineage_available` alongside `total_tracklets`.
- **`GET /api/matches/{match_id}/tracklets`:** Supports `limit` (up to `500`), `offset` (default `0`), `team`, `lifecycle_state`, and `review_status` (preserving canonical `"mark_unknown"` <-> `"unresolved"` equivalence), plus explicit `initialized: false` payload when `tracklets_index.json` has not been generated yet.
- **`GET /api/matches/{match_id}/tracklets/{track_id}`:** Searches the complete job tracklet index rather than capping lookup at the first `500` items.
- **`GET /api/matches/{match_id}/jobs/{job_id}/lineage`:** Returns composed Stage 3/4 -> Stage 5 -> Stage 6 lineage or `lineage_available: false` for legacy jobs.

### Frontend State Machine (`frontend/src/lib/trackletState.ts`, `AnalysisWorkspacePage.tsx`, `HumanReviewPage.tsx`)
1. **`identity_uninitialized` (State A):** When `/analysis` shows CV tracks exist (`total_tracklets > 0`) while `/tracklets` returns `initialized: false`, displays a clear banner explaining that crop extraction & candidate generation have not been run yet, with an inline **Generate Tracklet Crops & Candidates** action.
2. **`ready` / `filtered_empty` (State B):** Server-side `limit=50` pagination with `First`, `Prev`, `Next`, `Last` controls (`"Showing X–Y of N"`), lifecycle-state + review-action filters, lazy-loaded crop thumbnails (`loading="lazy"`), and an inline Tracklet Lineage Inspector showing Stage 3 Forward, Stage 4 Backward, Stage 5, and Stage 6 method provenance.
3. **`error` (State C):** Network/API errors remain isolated in `summaryError` / `trackletsError` and render a dedicated Retry banner instead of collapsing into an empty filter state.
4. **`submitIdentityReview` Fix (`frontend/src/services/api.ts`):** Preserves `job_id`, `assigned_player_id`, and `acknowledge_overlap` on `POST /api/matches/{match_id}/reviews`.

---

## 7. Scientific Safety Boundaries (**Preserved**)

- `JERSEY_MODE = True` on `"Standard Jerseys"`: Stage 6 Swin6 appearance-led linking and GAEC Multicut remain disabled unless distinct kit/bib regimes explicitly permit them.
- `MatchCalibrator` remains `NOT_CALIBRATED`; similarity scores remain uncalibrated cosine evidence.
- `GLOBAL_RECONCILIATION_MODE` remains `SHADOW_MODE`; AI proposals never auto-confirm player identities.
- `canonical_player_id` remains `None` for all unverified tracklets.

---

## 8. Roadmap Boundaries: Prompt 02 vs Planned Prompts 03–07

| Capability | Status | Notes |
|---|---|---|
| Stage 5 & 6 structured lineage manifests (`stage_5_lineage.json`, `stage_6_lineage.json`) | **Implemented (Prompt 02)** | Reversible provenance for all merged/unmatched/orphan/dropped IDs |
| `UNIQUE(track_id, frame_id)` enforcement in AFLink, Multicut, Stage 6 & Stage 7 | **Implemented (Prompt 02)** | Rejects overlapping clusters before writing Stage 6 Parquet |
| Formal `DetectionRef`, `TrackletRef`, `CanonicalPlayerRef`, `IdentityAssociationContract` | **Implemented (Prompt 02)** | Attached via `/tracklets` and `/tracklets/{track_id}` |
| Paginated (`limit=50`), filter-aligned Analysis & Human Review UI + API error/init state separation | **Implemented (Prompt 02)** | Works across 513+ tracklets |
| Ground-truth evaluation curation & quantitative IDF1/HOTA/purity benchmarks | **Planned (Prompt 03)** | Enables calibrated precision/recall reporting |
| Short-term `frame_id`-window appearance memory & re-identification | **Planned (Prompt 04)** | Will consume `TrackletRef` & verified Swin6 quality gates |
| Long-term persistent multi-exemplar `IdentityMemoryBank` gallery (`confirmed_gallery`) | **Planned (Prompt 05)** | Will anchor long-gap (`15–30s`) recovery strictly to human confirmations |
| Periodic `20s` Stage 1 visual snapshots & unified analytics export | **Planned (Prompts 06–07)** | Zero-redecode Stage 1 hooks + annotated video/report export |

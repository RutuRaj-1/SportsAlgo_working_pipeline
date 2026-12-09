# SportsAlgo Semi-Automated Identity & Track Lineage Architecture

> **Scope:** Identity contracts, track lineage, and evidence sampling on branch `semiautomated-workflow`
> **Baseline Reference:** [`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`](./SPORTSALGO_IDENTITY_BASELINE_AUDIT.md) (`a5fa78f`)  
> **Status:** Prompts 02–06 are implemented (`REAL_MATCH_REID_ACCURACY = NOT_MEASURED`). Ground-truth evaluation & benchmark curation (Prompt 07) remain planned.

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

## 8. Roadmap

| Capability | Status | Notes |
|---|---|---|
| Stage 5 & 6 structured lineage manifests (`stage_5_lineage.json`, `stage_6_lineage.json`) | **Implemented (Prompt 02)** | Reversible provenance for all merged/unmatched/orphan/dropped IDs |
| `UNIQUE(track_id, frame_id)` enforcement in AFLink, Multicut, Stage 6 & Stage 7 | **Implemented (Prompt 02)** | Rejects overlapping clusters before writing Stage 6 Parquet |
| Formal `DetectionRef`, `TrackletRef`, `CanonicalPlayerRef`, `IdentityAssociationContract` | **Implemented (Prompt 02)** | Attached via `/tracklets` and `/tracklets/{track_id}` |
| Paginated (`limit=50`), filter-aligned Analysis & Human Review UI + API error/init state separation | **Implemented (Prompt 02)** | Works across 513+ tracklets |
| Periodic Stage 1 context snapshots and quality-gated evidence | **Implemented (Prompt 03)** | Job-scoped thumbnails, crop manifests, and paginated contact sheets |
| Ground-truth evaluation curation and quantitative IDF1/HOTA/purity benchmarks | **Deferred to Prompt 07** | Enables measured tracking and identity accuracy reporting |
| Media-time rolling cache and persistent multi-exemplar player memory | **Implemented (Prompt 04)** | Consumes compatible, verified evidence samples and human review events |
| Long-gap tracklet reconciliation & shadow-mode candidate matching | **Implemented (Prompt 05)** | Short-term recent cache + persistent gallery candidate proposals (human confirmation required) |
| Rich candidate comparison & memory UI visualization | **Implemented (Prompt 06)** | Reconciliation Overview, CAUSAL/RETROSPECTIVE controls, Candidate Queue, Split Crop Evidence Comparison & Human Review Bar |
| Unified analytics export | **Deferred to Prompt 06–07** | Annotated video and report export |

## 9. Prompt 03 context thumbnails

The local CV worker passes a callback into the Stage 1 detector. It consumes frames from the existing bounded prefetch queue before inference, resize, or mutation by the detector. It opens no additional decode stream. The callback writes only scheduled frames and retains no extra full-resolution frames. Each file is written atomically as a JPEG at quality 85 and at most 480 px wide while preserving aspect ratio without upscaling.

The validated `context_snapshot_interval_seconds` job parameter defaults to 20. Starting at frame 0, the sampler uses `floor(k × interval_seconds × fps + 0.5)` while the computed frame is below the verified frame count. Sub-frame intervals sample each frame once. The schedule never adds an end-of-video frame. At 30 FPS with 9,049 frames it schedules 16 thumbnails at frames 0 through 9000 in increments of 600.

OpenCV provides nominal FPS and decoder presentation positions. The manifest labels timestamps as `decoder_pts` where available or `nominal_fps_estimate` otherwise. Variable-frame-rate video still uses nominal FPS for the frame schedule, so its presentation-time intervals can vary. Manifest duration is the nominal frame count divided by FPS. Missing decodes and failed JPEG writes are recorded individually. The worker reports failures as diagnostic events.

`context_snapshots/manifest.json` records scope, video SHA-256, schedule, image dimensions, image checksums, counts, and elapsed capture time. The pipeline manifest records its checksum. Full-frame thumbnails support match navigation and scene inspection. Identity reference indexing only uses the separate player reference library.

## 10. Prompt 03 tracklet evidence

Identity generation replaces the old early/middle/late crop selection with the following policy.

1. Group Stage 9 rows by their original track ID. Exclude synthetic rows before planning and record `NO_GENUINE_OBSERVATIONS` for tracks containing only synthetic rows.
2. Keep genuine, in-bounds boxes with at least 2 px width, the job's configured Re-ID minimum height (96 px by default), confidence of at least 0.35, and a valid source detection index. Join existing Stage 2b rows by exact `(frame_id, src_det_idx) = (frame_id, det_idx)`. Reject ambiguous keys, invalid flags, malformed vectors, non-finite values, and zero vectors. The sampler performs no appearance inference. Reference indexing retains its existing behavior for roster photos.
3. Require the job's recorded source video hash and matching Stage 9, Stage 2b, and checkpoint provenance before selecting embedding-backed evidence. Older jobs with insufficient provenance and jobs without embeddings yield explicit feature status and no new evidence crops. An all-zero visibility mask is recorded as `ALL_ZERO_UNAVAILABLE` while the valid 3,072-element vector remains eligible. Malformed masks are recorded separately. No model or visibility-head behavior is changed.
4. Split the genuine frame range into thirds. Pre-rank by confidence, height, and stable frame/detection IDs. Keep at most four valid candidates per region by default. Seek to shortlisted original frames, verify decoder position and the pixel bounds, and reject images below a Laplacian variance of 50 by default. The remainder are ordered by sharpness, confidence, size, and stable IDs. Prefer one early, middle, and late crop, with at least five frames between samples by default. Two additional crops require separation and a minimum cosine distance of 0.10 from every selected crop. Cosine distance is used for crop diversity and carries no identity decision. Identical encoded images are skipped.
5. Publish up to five checksummed crops under the existing review crop tree. The versioned `identity/evidence_samples/manifest.json` records hashes for input artifacts, timings, bytes, examined crop counts, per-tracklet status, rejected observation counts, and each selected sample's Stage 2b key, original box, timestamp source, image dimensions, confidence, sharpness, visibility status, and selection reason. The existing tracklet index exposes the selected images to the review UI. Stage 9 and Stage 2b files remain immutable during extraction.

The sampler scans Stage 2b in batches, retaining feature vectors only for bounded regional shortlists. JPEG buffers are limited to one tracklet at a time. Contact sheets render one page at a time, defaulting to 40 original tracklets per page, with frame IDs, quality status, and visibility flags. Missing crop tiles are marked explicitly. `identity/tracklet_contact_sheets/manifests/<evidence-sha256>.json` binds pages to the corresponding evidence manifest. The evidence manifest is published after the contact manifest, so a failed replacement leaves the previous collection available. Content-addressed images are reused on repeated generation with identical inputs.

## 11. Artifact access and consumption

Under `GET /api/matches/{match_id}/jobs/{job_id}` the suffixes are:

| Suffix | Result |
|---|---|
| `/context-snapshots` | Context manifest, counts, frame timestamps, and existing media URLs |
| `/identity/evidence-samples` | Evidence manifest metadata and paginated tracklets, each with selected crop URLs |
| `/identity/evidence-contact-sheets` | Contact sheet manifest metadata and paginated pages with image URLs |

Evidence and contact sheets accept `offset` and `limit` and return `total` for the full collection. Missing historical manifests return `initialized: false`. Changed video, Stage 9, Stage 2b, or checkpoint provenance marks affected evidence stale. Stale manifests omit image URLs and the existing media and crop handlers reject stale image requests. Image access also requires job ownership, a confined path, a manifest entry, and a matching file digest.

Prompt 04 loads a fresh `EvidenceManifest`, requires `VERIFIED` feature provenance, and follows each sample's composite detection key back to the versioned Stage 2b artifact. Player identity and review state continue to come from the existing identity contracts. Prompt 03 produces job-scoped evidence with local tracklet IDs.

## 12. Prompt 04 rolling appearance memory

`RollingAppearanceMemory` deterministically replays finalized Prompt 03 evidence, scoped to a match and CV job. The validated `identity_memory_short_window_seconds` job parameter defaults to 30 seconds through the memory policy. This covers a proposed 15–20-second disappearance within the initial experiment window. At 30 FPS, 30 seconds corresponds to 900 nominal frames. The clock is the actual sample presentation timestamp or the FPS estimate documented by Prompt 03. The window includes both endpoints. Expiry uses each tracklet's latest eligible evidence timestamp. The cache caps its entries at 256 and their serialized payload at 1 MiB by default. It holds evidence references and metadata. Expiring entries leaves the long-term gallery intact.

`get_recent_tracklets(job_id, as_of_timestamp=..., mode="CAUSAL")` excludes all samples after the cutoff and suppresses post-match roster links and review IDs. This is causal feature availability over offline-selected observations. Crop selection itself used the finalized tracklet. `RETROSPECTIVE` exposes current review associations. `get_retrospective_evidence(job_id)` exposes the complete reviewed evidence stream explicitly in retrospective mode. No frames, video decode, or repeated Swin6 inference are required by the memory service.

## 13. Verified gallery, review projection and quarantine

`PlayerIdentityMemory` projects the match-level review audit in append order, deduplicating review IDs. Explicit confirm, manual assign, and reassign actions establish eligibility for an active roster player. The saved association remains valid when its evidence is withheld. Reassignment reconstructs the former and new galleries from the current review projection. Rejection retains the source job, player, tracklet, review ID, reason, and evidence in the cannot-link collection. Older explicit rejections lacking a recorded player ID cannot be reconstructed as player pairs. Unknown, deferred, and unreviewed evidence can enter the anonymous rolling cache when otherwise eligible, and remain outside the trusted gallery.

The static gallery reuses compatible features from the existing reference index. It includes explicit, unambiguous links from active players to individual body photographs, with asset, image, feature and reference-index checksums. The confirmed gallery holds normalized, job-scoped Stage 2b samples linked to review events. Synthetic or ambiguous Stage 9/2b keys, missing or changed crops, low quality, Stage 2b crop flags, and acknowledged temporal conflicts lead to quarantine. An all-zero mask stays unavailable while its valid appearance vector remains eligible.

Production reuses the research peer-agreement medoid function, per-part cosine implementation, and existing redundancy and outlier guard values. The earliest still-active admitted review group supplies a protected medoid, with measured sharpness, detection confidence, and height as deterministic tie-breakers. Later compatible and diverse observations may fill the configured five-prototype cap without evicting existing anchors. Crop hashes deduplicate repeated jobs for the same player and feature scope. These comparisons govern prototype quality and diversity. Human review remains the source of canonical identity.

## 14. Provenance, storage and diagnostics

A scope binds the match, active video SHA-256, verified Swin6 checkpoint, backend, dimensions, source and normalized storage dtype, preprocessing and feature-extraction versions, and evidence schema. Stage 2b now records producer provenance in Parquet metadata. Older artifacts with unverifiable producer preprocessing remain available through the Prompt 03 review workflow. Their vectors are withheld from trusted memory. Compatible reprocessed jobs can reuse earlier verified observations with current source checksums.

Local persistence lives in `matches/<match_id>/identity_memory/`. The versioned scope manifest separates static references, confirmed prototypes, quarantine, cannot-link decisions and the rolling checkpoint. A checksummed, content-addressed NPZ holds the approved arrays and is loaded without pickle. Source images stay in their original artifact directories. The active pointer and manifests use atomic writes. `memory_events.jsonl` preserves import, admission, quarantine, revocation, reassignment, cannot-link, incompatibility, staleness and rebuild events.

Review and identity generation refresh the projection. A failed projection leaves the saved review in the authoritative audit and reports recovery required. `rebuild_from_review_history` reconstructs it deterministically, including after restart. Stale and corrupt scopes withhold trusted reads until rebuilt. Review submissions can carry an `idempotency_key` to receive the original decision after a retry.

The read-only diagnostics endpoints `GET /api/matches/{match_id}/identity-memory` and `GET /api/matches/{match_id}/identity-memory/players/{player_id}` expose counts, health, visibility and timestamps. They return metadata only. For Prompt 05, the production service exposes media-time replay, retrospective verified prototypes with an explicit expected feature space, and cannot-link history. Prompt 05 owns reconciliation, Prompt 06 owns the fuller visualization, and Prompt 07 owns ground-truth accuracy validation.

---

## 15. Prompt 05 shadow-mode long-gap reconciliation

Implemented in [`src/identity/reconciliation.py`](./src/identity/reconciliation.py) (`ShadowReconciliationService`) using Prompt 03 evidence contracts and Prompt 04 `PlayerIdentityMemory` + `RollingAppearanceMemory`:

1. **Separated Identity Operations:** Explicitly distinguishes **Tracklet-to-Player candidate matching** (`PLAYER_REAPPEARANCE_CANDIDATE`, matching incoming tracklet evidence against verified active roster player galleries), **Tracklet-to-Tracklet candidate matching** (`TRACKLET_REAPPEARANCE_CANDIDATE`, comparing against eligible recent rolling-cache tracklets without assigning a `target_player_id` or propagating any unverified chain into a `canonical_player_id`), and **Canonical Identity Association** (`HUMAN_CONFIRMED_ASSOCIATION`, exclusively controlled by human actions via `submit_identity_decision`).
2. **Dual-Path Retrieval & 15–20s Reappearance Handling:**
   - **Path 1 — Short-Term Recent Tracklet Retrieval (`RollingAppearanceMemory`):** Uses configurable `identity_memory_short_window_seconds` (default `30s`, covering `~900` frames at `30 FPS`) and `decoder_pts` / `nominal_fps_fallback` timestamps (`gap_seconds = second.first_seen_timestamp - first.last_seen_timestamp`). Tracklets reappearing after `15s` or `20s` (up to `30s`) retrieve recent compatible tracklets; tracklets past expiry (`> 30s`) are excluded (`EXCEEDED_SHORT_WINDOW`).
   - **Path 2 — Persistent Player-Memory Retrieval (`PlayerIdentityMemory`):** Retrieves all compatible `CONFIRMED_TRACKLET` prototypes and `STATIC_REFERENCE` assets independently of the rolling cache TTL, enabling proposals after `30s+` disappearances while keeping `source_gallery_type` (`CONFIRMED_TRACKLET`, `STATIC_REFERENCE`, `HYBRID_CONFIRMED_AND_STATIC`) and per-prototype provenance explicit.
3. **Causal vs Retrospective Modes:** `CAUSAL` bounds every query tracklet `Q` strictly to timestamps `<= min(as_of_timestamp, Q.first_seen_timestamp)` and withholds same-job future `CONFIRMED_TRACKLET` prototypes (`CAUSAL_FUTURE_PROTOTYPE_WITHHELD`) plus review labels from rolling cache entries. `RETROSPECTIVE` evaluates completed-match evidence and tags candidates explicitly as `reconciliation_mode="RETROSPECTIVE"`.
4. **Feature Comparison, Multi-Prototype Aggregation & Mask Safeguards:** Reuses `masked_cosine_with_unmasked_fallback` and `exemplar_peer_scores`. Each query sample `q_i` takes its best similarity across diverse target prototypes (`max_j`), aggregated by sample median (`median_over_query_samples_of_max_prototype_cosine`), alongside `best_exemplar_similarity`, `median_pair_similarity`, and `medoid_similarity`. Full-scene snapshots, synthetic backfill rows, NaN/Inf/wrong-dim vectors, and incompatible feature spaces/checkpoints are rejected cleanly. Whenever `part_visibility` is `[0]*6`, `visibility_mask_status="ALL_ZERO_UNAVAILABLE"` and `used_unmasked_fallback=True` are surfaced with an explicit warning.
5. **Candidate Ranking, Calibration & Jersey Safeguards:** Retains `MatchCalibrator = NOT_CALIBRATED` (`similarity_is_probability=False`), `SHADOW_MODE=True`, and `auto_confirm_enabled=False`. Top-`K` ranking breaks ties deterministically (`appearance_similarity`, `best_exemplar_similarity`, `PLAYER` before `TRACKLET`, `valid_comparison_count`, target ID) and flags narrow margins (`< 0.04`) with `ambiguity_flag=True`. Shared kits (`Standard Jerseys` / `Mixed Equipment`) carry uniform warnings and team photos never enter individual player comparisons.
6. **Conflict Detection & Human Review Integration:** Enforces Prompt 04 `cannot_link` history (`CANNOT_LINK_REJECTED`, retaining prior `review_id`), simultaneous frame/time overlap checks (`CONFIRMED_PLAYER_TEMPORAL_OVERLAP`, `TEMPORAL_OVERLAP_CONFLICT`, `NON_POSITIVE_TEMPORAL_GAP`), and existing human confirmations (`EXISTING_CONFIRMED_IDENTITY_CONFLICT`). `submit_identity_decision` confirms or rejects Prompt 05 `candidate_id` values directly through `/api/matches/{match_id}/reviews`, leaving authoritative reviews intact across crashes and rebuilds.

## 16. Prompt 05 persistence, APIs, evaluation boundaries & Prompt 06–07 handoff

- **Isolated Persistence:** Results persist atomically under `matches/<match_id>/identity_reconciliation/runs/<reconciliation_run_id>/` (`manifest.json`, `candidates.jsonl`, `comparisons.jsonl`, `exclusions.jsonl`, `run_metrics.json`) and `latest_by_job/<job_id>.json`, indexed by SHA-256 checksums (`artifact_checksums`), without modifying `stage_1..9` Parquets or raw `tracklet_id`s, and without serializing raw `(6, 512)` vectors. Repeated identical runs reuse the deterministic run idempotently; changed memory revisions preserve historical runs and flag prior runs as `STALE` / `CORRUPT` cleanly.
- **FastAPI Routes (`src/api_router.py`):**
  - `POST /api/matches/{match_id}/jobs/{job_id}/identity/reconciliation`
  - `GET /api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/status`
  - `GET /api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/candidates`
  - `GET /api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/candidates/{candidate_id}`
- **Resource & Metric Honesty:** Reuses Stage 2b vectors via bounded streaming reads once per run and records inspection/comparison counts, latency, and byte sizes in `run_metrics.json`. Real-match Re-ID accuracy remains **unmeasured (`REAL_MATCH_REID_ACCURACY = NOT_MEASURED`)** pending Prompt 07 ground-truth annotation evaluation (Recall@1/5/10, Top-1 accuracy, false merge/split, IDF1/HOTA). Prompt 06 will consume `/identity/reconciliation/*` endpoints to render candidate timelines and memory inspector cards.

---

## 17. Prompt 06 Semi-Automated Identity Review Workspace

Integrated directly into [`HumanReviewPage.tsx`](./frontend/src/pages/HumanReviewPage.tsx) (`Reappearance Reconciliation Workspace` tab alongside the paginated `Tracklet Queue`):

1. **Components & State Separation:**
   - [`ReconciliationOverviewPanel.tsx`](./frontend/src/components/identity/ReconciliationOverviewPanel.tsx): Match/job selector across completed CV jobs, active `reconciliation_run_id` & health status (`UNINITIALIZED`, `HEALTHY`, `STALE`, `CORRUPT`), read-only Prompt 04 **Identity Memory Summary** (confirmed players, prototypes, static references, rolling cache entries, quarantined samples, cannot-link count, `memory_revision`), explicit `CAUSAL` (default, no future leakage) vs `RETROSPECTIVE` mode selector, window/top-K/`as_of_timestamp` inputs, and explicit run button (never triggered automatically on mount or filter changes).
   - [`CandidateReviewTable.tsx`](./frontend/src/components/identity/CandidateReviewTable.tsx): Server-paginated (`limit=50`) candidate review table with filters (`tracklet_id`, `candidate_type`, `review_status`, `eligible_only`, `has_conflict`), preserved backend ordering, uncalibrated cosine/best/medoid metrics (never presented as `%` probabilities), ambiguity/conflict badges, and explicit distinct empty/uninitialized/stale/corrupt/error UI states.
   - [`CandidateComparisonPanel.tsx`](./frontend/src/components/identity/CandidateComparisonPanel.tsx): Side-by-side split evidence viewer comparing Prompt 03 quality-gated query crops (`GET .../identity/evidence-samples?tracklet_id=...`) against retrieved candidate evidence (`STATIC_REFERENCE` photos via `/api/reference-images/{id}/file` and `CONFIRMED_TRACKLET`/`RECENT_TRACKLET` samples via `evidence-samples`), lazy loading with zoom lightbox and explicit missing-image fallbacks, dedicated `ALL_ZERO_UNAVAILABLE` unmasked-fallback disclosure, conflict/exclusion explanation panel, lazy-loaded **Tracklet Contact Sheets**, and strictly non-identity **Match Context Snapshots**.
   - [`reconciliationState.ts`](./frontend/src/lib/reconciliationState.ts) & [`api.ts`](./frontend/src/services/api.ts): Pure state machine & capability gating ensuring `TRACKLET_REAPPEARANCE_CANDIDATE` (`target_player_id=null`) never exposes a direct canonical `Confirm Association` button and cannot-link blocked pairs keep confirm disabled until overridden via explicit roster actions.
2. **Backend Contract Addition (`src/api_router.py`):** Added optional `tracklet_id` query filter to `GET /api/matches/{match_id}/jobs/{job_id}/identity/evidence-samples` for O(1) crop lookup across large 500+ tracklet jobs without changing default full pagination behavior.
3. **Human Review Flow & Limitations:** Consequential `Confirm Association` and `Reject Candidate` actions require `ConfirmModal` confirmation, block duplicate submission, update authoritatively on the server (`POST /api/matches/{match_id}/reviews`), and reload candidate list, detail, memory summary, and immutable audit logs after server response. Real-match UI verification and Re-ID accuracy remain **unmeasured (`REAL_MATCH_REID_ACCURACY = NOT_MEASURED`)** pending Prompt 07 ground-truth evaluation.

---

## 18. Prompt 07 Blind Ground-Truth Annotation & Quantitative Re-ID Evaluation Framework

Implemented across [`src/identity/ground_truth.py`](./src/identity/ground_truth.py), [`src/identity/evaluation.py`](./src/identity/evaluation.py), [`src/api_router.py`](./src/api_router.py), and [`HumanReviewPage.tsx`](./frontend/src/pages/HumanReviewPage.tsx):

1. **Strict Blind Ground-Truth Annotation (`GroundTruthAnnotationService`):**
   - Persists `GroundTruthDatasetManifest`, `GroundTruthIdentity` (`GT_PLAYER_001`..), `GroundTruthTrackletAnnotation` (`IDENTIFIED`, `UNKNOWN`, `AMBIGUOUS`, `INSUFFICIENT_VISUAL_EVIDENCE`, `CONTAMINATED_TRACKLET`, `NOT_EVALUABLE`, optional environmental `condition_tags`, evidence refs, `supersedes_event_id`), and append-only `annotation_events.jsonl` with SHA-256 `checksums.json` under `matches/<match_id>/evaluation/ground_truth/datasets/<dataset_id>/`.
   - **Zero Prediction Leakage:** Never reads `identity_reconciliation/` or `player_candidates/`, and falls back safely to read-only Stage 9 Parquet inspection when Prompt 03 crops have not yet been generated (as verified on `match_5a8abb57` / `job_6fb903d0`, `513` tracklets, `evidence_available=False`).
   - **Double Annotation & Immutable Freezing:** Tracks per-annotator submissions (`SINGLE_ANNOTATOR`, `AGREED`, `DISAGREEMENT`, `ADJUDICATED`), blocks `freeze_dataset()` while any unresolved disagreement exists or when empty, locks `FROZEN` revisions immutably, and clones new `DRAFT` revisions on demand without altering frozen snapshots.
2. **Quantitative Re-ID Evaluation Engine (`ReIDEvaluationService`):**
   - Validates `FROZEN` dataset revision integrity, source video SHA-256, Swin6 checkpoint hash compatibility, `run_health == "HEALTHY"`, and `validate_no_split_leakage` (`HOLDOUT` vs `PILOT`/`DEVELOPMENT` source video overlap).
   - Evaluates Prompt 05 candidates strictly separated across `TRACKLET_REAPPEARANCE_CANDIDATE`, `PLAYER_REAPPEARANCE_CANDIDATE`, `STATIC_REFERENCE`, `CONFIRMED_TRACKLET`, and `HYBRID_CONFIRMED_AND_STATIC` (`Recall@1`, `Recall@5`, `Precision@1`, `Precision@5`, `Top-1 accuracy`, `MRR`, `Candidate coverage`, `Wrong-identity candidate rate`).
   - Stratifies queries across 7 required non-overlapping temporal gap buckets (`0_to_2_seconds`, `2_to_5_seconds`, `5_to_10_seconds`, `10_to_15_seconds`, highlighted `15_to_20_seconds`, `20_to_30_seconds`, `above_30_seconds`), excludes non-positive/overlapping gaps, reports `INSUFFICIENT_EVALUATION_DATA` / `INSUFFICIENT_GROUND_TRUTH` honestly rather than fake zeros, and keeps `FRAME_LEVEL_TRACKING_METRICS = NOT_MEASURED`.
   - Exports checksum-verified `JSON`, `CSV`, and `Markdown` reports with `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`, `auto_confirm_enabled = False`, and zero raw embeddings.
3. **Frontend Tabs (`GroundTruthAnnotationSection.tsx` & `EvaluationDashboardSection.tsx`):** Integrated as dedicated `Ground Truth (Blind)` and `Re-ID Evaluation` tabs inside [`HumanReviewPage.tsx`](./frontend/src/pages/HumanReviewPage.tsx).

# SportsAlgo — Complete Semi-Automated Player Identity & Football Video Analysis Workflow

**Canonical Master Reference** · **Branch:** `semiautomated-workflow` (`36601b5`) · **Core Principle:** *AI proposes. Evidence supports. Humans verify. The system records.*
**Implementation Status Labels Used Throughout:** `IMPLEMENTED` · `TESTED` · `SYNTHETICALLY VERIFIED` · `REAL-MATCH VERIFIED` · `PARTIALLY IMPLEMENTED` · `NOT IMPLEMENTED` · `PLANNED` · `NOT MEASURED` · `NOT VERIFIED`

---

## 1. Executive Summary

### The Grassroots Football Intelligence Gap

Grassroots and amateur football generate large volumes of single-camera match video, yet nearly all of that footage remains unused for structured player identification, team visibility analysis, and future match intelligence. Turning raw video into reliable player-level insights is hard because broadcast cuts, touchline occlusions, camera pans, similar team kits, and distant player crops repeatedly break computer-vision (CV) tracking trajectories into disconnected fragments.

While **SportsAlgo's long-term product vision** spans player identification, match understanding, performance analytics, highlights, and broadcast/media workflows, the **seven-prompt engineering program (`Prompts 01–07`) documented on `semiautomated-workflow`** focuses squarely on solving the foundational bottleneck:

> **Semi-Automated Player Identity Continuity & Long-Gap Re-Identification (`15–20s+`)** — plus the track lineage, visual evidence, hierarchical appearance memory, human review UI, and blind ground-truth evaluation machinery required to measure and trust identity associations before any automation is enabled.

### Current System State at a Glance

| Domain | Status Label | Verified Fact in Codebase (`36601b5`) |
|---|---|---|
| Local-first zero-DB storage & job orchestration | `IMPLEMENTED`, `TESTED` | Atomic JSON/JSONL, Parquet, NPZ, JPEG storage via `LocalStorageService` (`src/storage/local_store.py`); bounded single-GPU subprocess runner (`PipelineRunner`, `max_workers=1`). |
| Input Intelligence & pre-flight Readiness Gate | `IMPLEMENTED`, `TESTED` | OpenCV decode sampling, SHA-256 duplicate checks, reference QA, `ReadinessState` (`READY`..`BLOCKED`), staleness `HTTP 409` gate (`src/preprocessing/`). |
| Stage 1–9 + 2b CV tracking pipeline (`Deep-EIoU` + `Swin6`) | `IMPLEMENTED`, `REAL-MATCH VERIFIED` *(tracking)* | Executed on real matches (`match_5a8abb57/job_6fb903d0` `9,049` frames -> `513` tracks; `match_a2cb3684` `150` frames -> `9` tracks); preserves `JERSEY_MODE=True` safety on `"Standard Jerseys"`. |
| Reversible Stage 5/6 lineage & `UNIQUE(track_id, frame_id)` gate | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | Prompt 02 (`stage_5_lineage.json`, `stage_6_lineage.json`, Gate 6 collision rejection). Historical `job_6fb903d0` predates sidecars (`lineage_available=false`). |
| Context snapshots & quality-gated tracklet evidence | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | Prompt 03 (`Stage 1` periodic `20s` thumbnails; up to `5` genuine crops per tracklet joined via `(frame_id, src_det_idx)` + `40`-tracklet contact sheets). |
| Hierarchical player identity memory (`30s` rolling + persistent) | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | Prompt 04 (`RollingAppearanceMemory` default `30s` media-time FIFO cache + `PlayerIdentityMemory` confirmed/static galleries, quarantine, cannot-link, rebuildable projection). |
| Shadow-mode long-gap candidate reconciliation (`CAUSAL`/`RETROSPECTIVE`) | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | Prompt 05 (`ShadowReconciliationService`: Path 1 recent rolling tracklets + Path 2 confirmed/static prototypes, `SHADOW_MODE=True`, `auto_confirm_enabled=False`). |
| Phase 9A frontend workflow (automated workflow, overview, group review, canonical identities, video outputs) | `IMPLEMENTED`, `BROWSER-TESTED` *(real local backends, isolated copies + controlled fixtures)* | See §22 and `SPORTSALGO_FRONTEND_OPERATOR_GUIDE.md`. |
| Semi-automated Operator Review, Blind Ground Truth & Re-ID Evaluation UI | `IMPLEMENTED`, `TESTED` *(unit + mock API)* | Prompts 06–07 in `HumanReviewPage.tsx` (`Reappearance Reconciliation`, `Ground Truth (Blind)`, `Re-ID Evaluation`, `Tracklet Queue`). |
| Real-match Re-ID accuracy (`match_5a8abb57/job_6fb903d0`) | `NOT MEASURED` | Prompt 03 crops (`evidence_available=False`), Prompt 04 memory, Prompt 05 reconciliation (`rec_initialized=False`), and Prompt 07 evaluation (`eval_runs=0`) have **not yet been run** on `job_6fb903d0`. |
| Threshold calibration & automatic canonical confirmation | `NOT CALIBRATED` / `DISABLED` | `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`, `auto_confirm_enabled = False`. |
| Frame-level MOTA / IDF1 / HOTA / AssA | `NOT MEASURED` | Tracklet-level GT framework exists; dense frame-level GT annotations do not exist. |

---

## 2. The Problem, Original Ideation & Three-Level Identity Model

### Realistic Football Reappearance Scenario

Suppose **Player #10** sprints down the wing from `02:10` to `02:16` (`Tracklet A`). The player then leaves the camera view or becomes occluded inside a penalty-box crowd for **`15–20 seconds`**. At `02:34`, the player steps back into clear view and Deep-EIoU spawns a brand-new **`Tracklet B`**.

Even when YOLO detects every frame cleanly and Deep-EIoU tracks `Tracklet B` without error, `Tracklet A` and `Tracklet B` carry distinct numeric tracker IDs (for example `track_id = 104` and `track_id = 218`). Previously, SportsAlgo could neither remember `Tracklet A`'s appearance across a `15–20s` absence (`450–600` frames at `30 fps`) nor systematically propose that `Tracklet B` might belong to the same physical player as `Tracklet A` or a previously confirmed roster player.

### Three Distinct Identity Abstractions (Never Interchangeable)

| Abstraction Level | Identifier Format & Scope | Authoritative Owner | Semantics & Guarantees |
|---|---|---|---|
| **Detection ID** (`DetectionRef`) | `(job_id, frame_id, det_idx)` in `stage_1` / `stage_2b` | YOLO + Stage 2 NMS | Single-frame player bounding box and optional Stage 2b Swin6 embedding. Synthetic Stage 7 backfill rows carry `src_det_idx = -1` and never act as Swin6 appearance evidence. |
| **Tracklet ID** (`TrackletRef`) | `trk_<NNNN>` wrapping `source_track_id: int` inside `stage_9_final.parquet` | Deep-EIoU + Stages 5–9 | Spatiotemporal trajectory fragment. May break across long occlusions/exits; **never rewritten** during downstream identity reconciliation, human review, or ground-truth evaluation. |
| **Canonical Player ID** (`CanonicalPlayerRef`) | Roster `player_id` (e.g. `plr_<slug>_<hex>`) anchored in `RosterManager` | Authoritative Human Review (`reviews/audit_history.jsonl`) | Persistent real-world roster identity. **Strictly `null` unless established by an explicit human decision** (`confirm`, `manual_assign`, `reassign`). Unverified tracklet-to-tracklet matches never propagate a canonical player ID. |

*(For evaluation, Prompt 07 adds a **fourth, strictly separate** dataset-scoped label — Ground-Truth Identity `gt_identity_key`, e.g., `GT_PLAYER_001` — so independent ground truth is never conflated with unverified production identities.)*

### Six Distinct Operations Along the Pipeline

1. **Detecting a player:** Locating foreground person boxes in frame `t` (YOLO + NMS).
2. **Tracking a player:** Associating consecutive detections geometrically while visible (Deep-EIoU + AFLink).
3. **Creating a tracklet:** Emitting a finalized trajectory fragment (`stage_9_final.parquet`) with `DetectionRef` links.
4. **Re-identifying the player:** Retrieving prior compatible tracklet or gallery appearance evidence across time (`RollingAppearanceMemory` / `PlayerIdentityMemory` -> ranked shadow candidates).
5. **Assigning a canonical player identity:** Proposing or linking a candidate to an active roster `player_id` (`PLAYER_REAPPEARANCE_CANDIDATE`).
6. **Human-confirming an identity:** An operator inspecting visual evidence and recording an audited decision (`confirm` / `manual_assign` / `reassign`) that authorizes memory enrollment and player analytics.

### Why Fewer Track IDs Does Not Equal Better Tracking

Reducing final track count (`513 -> 237` in the historical Nov 11 night-match experiment) without ground-truth measurement can **silently degrade identity accuracy**. In `"Standard Jerseys"` matches, teammates share indistinguishable shirts; aggressive appearance clustering (such as forcing `JERSEY_MODE=False` + GAEC Multicut) merges distinct teammates (`up to 52 tracklets -> 1 ID`) while masking false merges behind a smaller track count. SportsAlgo keeps geometric tracklets conservative and pushes cross-gap identity resolution into **explainable shadow-mode candidates + human review**.

---

## 3. Seven-Prompt Evolution & Dependency Chain

Each prompt on `semiautomated-workflow` (`a5c9178` -> `36601b5`) solved a prerequisite dependency before the next layer could be safely constructed:

```mermaid
flowchart LR
    P01["Prompt 01 (a5fa78f)\nRead-Only Baseline Audit\nDiagnosed 513 vs 237, UI 50-limit,\n101 dup_tf collisions, 0-vis head"] --> P02["Prompt 02 (929f212)\nLineage & UI Repair\nstage_5/6 lineage JSON, Gate 6 dup_tf=0,\n50/page UI, Identity Contracts"]
    P02 --> P03["Prompt 03 (1b717b1)\nContext & Tracklet Evidence\nStage 1 20s snapshots, up to 5 genuine\ncrops + contact sheets + provenance"]
    P03 --> P04["Prompt 04 (abca460)\nHierarchical Identity Memory\n30s Rolling Cache + Confirmed Gallery,\nStatic Refs, Quarantine, Cannot-Link"]
    P04 --> P05["Prompt 05 (38c03cf)\nShadow Reconciliation\n15-20s+ Dual-Path Retrieval,\nCAUSAL vs RETROSPECTIVE, Conflicts"]
    P05 --> P06["Prompt 06 (a0b72ec)\nReview Workspace UI\nOverview, Candidate Queue, Split Crop\nComparison, Confirm/Reject Flow"]
    P05 --> P07["Prompt 07 (36601b5)\nBlind GT & Evaluation\nFrozen GT Revisions, 7 Gap Buckets,\nRecall@K / Precision@K / MRR Exports"]
    P06 --> P07
```

### Verified Git Commit Sequence (`git log 36601b5`)

| Prompt | Commit SHA | Timestamp (`+0530`) | Exact Commit Subject | Dependency Role |
|---|---|---|---|---|
| Baseline Checkpoint | `a5c9178` | `2026-12-06 08:50` | `feat: checkpoint SportsAlgo semi-automated workflow` | Unified LocalStorage, Input Intelligence, 9-stage CV runner, basic React SPA & single-pass ranker. |
| **Prompt 01** | `a5fa78f` | `2026-12-08 12:19` | `Improve Semi-automated Workflow` | Produced `SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`, exposing silent UI truncation, missing lineage, `dup_tf=101`, all-zero vis head, and disconnected memory. |
| **Prompt 02** | `929f212` | `2026-12-09 00:46` | `feat: add track lineage and repair identity review workflow` | Fixed pagination/error states, added structured Stage 5/6 reversible lineage sidecars, enforced `UNIQUE(track_id, frame_id)`, and defined `IdentityAssociationContract`. |
| **Prompt 03** | `1b717b1` | `2026-12-09 10:22` | `feat: add video context snapshots and tracklet evidence sampling` | Added bounded single-decode periodic context frames plus quality-gated genuine crop manifests and `40`-tracklet contact sheets joined to `stage_2b` by SHA-256. |
| **Prompt 04** | `abca460` | `2026-12-09 10:41` | `feat: add hierarchical long-term player identity memory` | Built `RollingAppearanceMemory` (`30s` media window) and rebuildable `PlayerIdentityMemory` (confirmed prototypes, static refs, quarantine, cannot-link). |
| **Prompt 05** | `38c03cf` | `2026-12-09 11:06` | `feat: add shadow-mode long-gap identity reconciliation` | Connected Prompts 03 & 04 into dual-path long-gap candidate retrieval (`CAUSAL` / `RETROSPECTIVE`) while keeping `SHADOW_MODE=True` and `NOT_CALIBRATED`. |
| **Prompt 06** | `a0b72ec` | `2026-12-09 11:51` | `feat: add identity reconciliation review workspace` | Built operator-facing reconciliation workspace, split visual evidence inspection, conflict alerts, and server-authoritative confirm/reject actions. |
| **Prompt 07** | `36601b5` | `2026-12-09 12:16` | `feat: add ground-truth player reid evaluation framework` | Added blind ground-truth annotation (`DRAFT`/`FROZEN`), double-annotation adjudication, 7-bucket gap evaluation engine, dashboard tab, and CSV/JSON/MD exports. |

*(No subsequent source changes exist after `36601b5`; pre-existing uncommitted `M README.md` sits outside commits and must remain preserved.)*

---

## 4. Complete System Architecture (Verified Diagrams)

### Diagram 1 — Full End-to-End Processing, Operational Review & Blind Evaluation Workflow

```mermaid
flowchart TD
    Ingest["Match Setup + Video + Refs + Roster\n(LocalStorageService + RosterManager)"] --> Prep["Input Intelligence (InputAnalyzer)\nReadinessState Gate + SHA-256 Staleness"]
    Prep -->|"Non-stale & video_ready=true"| Dispatch["PipelineRunner (max_workers=1)\nworker_entry.py Isolated Child Process"]
    Dispatch --> CV["Stages 1-9 + 2b CV Pipeline\nYOLO -> NMS -> Swin6 -> Deep-EIoU Fwd/Bwd -> Merge -> AFLink -> Backfill -> GSI -> Emit"]
    CV -->|"Stage 1 periodic hook (default 20s)"| Ctx["Context Snapshots (Scene Navigation Only)\ncontext_snapshots/manifest.json"]
    CV -->|"stage_5_lineage.json + stage_6_lineage.json + stage_9_final.parquet"| EvalCV["evaluator.py\ntracking_metrics.json + dup_tf Gate"]
    CV -->|"Explicit Trigger: POST /identity/generate"| EvGen["Prompt 03 Evidence & Crops\nevidence_samples/manifest.json + contact_sheets + reference_index"]
    EvGen --> Mem["Prompt 04 Identity Memory (matches/<id>/identity_memory/)\nRollingAppearanceMemory (30s) + PlayerIdentityMemory"]
    Mem -->|"Explicit Trigger: POST .../reconciliation"| Recon["Prompt 05 ShadowReconciliationService\n(CAUSAL default / RETROSPECTIVE)"]
    Recon -->|"candidates.jsonl + exclusions.jsonl (canonical_player_id=null)"| ReviewUI["Prompt 06 Reconciliation Workspace\nSplit Evidence + Conflict Panel + Confirm/Reject"]
    ReviewUI -->|"POST /reviews -> reviews/audit_history.jsonl (Authoritative)"| MemRefresh["Rebuildable Memory Projection & Player Analytics\n(Frame-Union Observed Duration)"]
    MemRefresh --> Mem
    EvGen -.->|"Source Tracklets Only (Blind: Zero Predictions)"| BlindGT["Prompt 07 Ground Truth (Blind Tab)\nGroundTruthAnnotationService (DRAFT -> FROZEN)"]
    CV -.->|"Stage 9 Read-Only Fallback (if crops not yet generated)"| BlindGT
    BlindGT -->|"Frozen Immutable GT Revision"| EvalEng["Prompt 07 ReIDEvaluationService\nRecall@1/5, Precision@1/5, MRR, 7 Gap Buckets"]
    Recon -->|"Persisted Reconciliation Run (match/video/ckpt matched)"| EvalEng
```

### Diagram 2 — Identity Abstraction Hierarchy (`Detection -> Tracklet -> Canonical Player Identity`)

```mermaid
flowchart LR
    D1["DetectionRef\n(job_id, f=312, det=4)"] --> T104["TrackletRef trk_0104\nsource_track_id=104 (frames 310..420)"]
    D2["DetectionRef\n(job_id, f=345, det=7)"] --> T104
    D3["DetectionRef\n(job_id, f=910, det=2)"] --> T218["TrackletRef trk_0218\nsource_track_id=218 (frames 905..1020)"]
    D4["DetectionRef\n(job_id, f=1450, det=6)"] --> T412["TrackletRef trk_0412\nsource_track_id=412 (frames 1445..1610)"]

    T104 -->|"Human Review: confirm / manual_assign"| P1["CanonicalPlayerRef\nplayer_id='plr_alpha_10' (Roster Active)"]
    T218 -.->|"Prompt 05 Candidate (canonical_player_id=null until review)"| P1
    T412 -.->|"Prompt 05 Tracklet Candidate -> trk_0218\n(CANNOT set canonical_player_id automatically)"| Unres["Unverified Correspondence Only"]
```

### Diagram 3 — Hierarchical Player Identity Memory Architecture (`src/identity/`)

```mermaid
flowchart TD
    Rev["Authoritative Human Review Audit\n(matches/<id>/reviews/audit_history.jsonl)"] -->|"confirm / manual_assign / reassign"| ConfGal["Confirmed Tracklet Gallery\nUp to 5 prototypes/player + protected medoid\nProvenance-checked Stage 2b vectors"]
    Rev -->|"reject (with target player_id)"| CannotLink["Cannot-Link History\nPrevents re-proposing rejected pairs"]
    Refs["Uploaded 'Individual player photographs'\n(reference_index.py body-only gate)"] --> StatGal["Static Player Reference Gallery\nAsset + feature SHA-256 checksummed"]
    Ev["Prompt 03 Verified EvidenceManifest\n(genuine ~is_synthetic, bbox>=96, blur>=50)"] -->|"Media-time FIFO replay\ndefault window = 30s (max 256 entries / 1 MiB)"| Roll["RollingAppearanceMemory\nTemporary Recent Tracklet Cache\n(Expires >30s; does NOT delete persistent gallery)"]
    Ev -->|"Quarantine Gate:\nCorrupt crop / low quality / overlap / missing"| Quar["Quarantine Collection\nExcluded from matching; auditable in diagnostics"]
    ConfGal --> Bank["PlayerIdentityMemory Manifest & NPZ\n(Derived Rebuildable Projection — Zero Pickle)"]
    StatGal --> Bank
    CannotLink --> Bank
    Roll --> Bank
    Quar --> Bank
```

### Diagram 4 — Shadow-Mode Reconciliation Decision Workflow (`ShadowReconciliationService`)

```mermaid
flowchart TD
    Q["Query Tracklet Q\n(eligible Prompt 03 Stage 2b samples)"] --> P1["Path 1: RollingAppearanceMemory\nRecent tracklets where 0 < gap <= max_short_window_seconds (30s)\nand first.last_seen_frame < Q.first_seen_frame"]
    Q --> P2["Path 2: Persistent Player Gallery\nAll compatible CONFIRMED_TRACKLET + STATIC_REFERENCE targets\n(unbounded beyond 30s cache expiry)"]
    Q --> Mode{"reconciliation_mode?"}
    Mode -->|"CAUSAL (Default)"| Causal["Enforce <= min(as_of_timestamp, Q.first_seen_timestamp)\nWithhold future CONFIRMED prototypes (CAUSAL_FUTURE_PROTOTYPE_WITHHELD)"]
    Mode -->|"RETROSPECTIVE"| Retro["Inspect full completed-match timeline\n(explicitly flagged non-causal)"]
    P1 --> Checks["Temporal + Feature Space + Conflict Gates\n(Cannot-link, player frame overlap, non-positive gap, existing assignment)"]
    P2 --> Checks
    Causal --> Checks
    Retro --> Checks
    Checks -->|"Blocked / Conflicting"| Excl["Persist to exclusions.jsonl\n(with suppressed similarity diagnostic)"]
    Checks -->|"Eligible"| Cmp["Multi-Prototype Cosine Comparison\nMedian of per-query-sample max prototype cosine\n(+ best exemplar, medoid, ALL_ZERO_UNAVAILABLE fallback warning)"]
    Cmp --> Rank["Deterministic Top-K Rank + Ambiguity Check (margin < 0.04)\nShadow Persist (SHADOW_MODE=True, NOT_CALIBRATED)"]
    Rank --> Op["Human Operator Decision in Review Workspace\n-> Refreshes Authoritative Audit & Memory Projection"]
```

### Diagram 5 — Independent Blind Ground Truth vs Operational Candidate Flow

```mermaid
flowchart LR
    subgraph OperationalPath["Operational Identity Prediction Path (Shadow Mode)"]
      MemP["Identity Memory"] --> ReconP["Prompt 05 Candidate Engine\n(Produces predictions & rankings)"]
      ReconP --> RevP["Prompt 06 Human Review\n(Sees model suggestions & similarity)"]
    end
    subgraph EvaluationPath["Independent Ground-Truth Evaluation Path (Strictly Isolated)"]
      TrackSrc["Stage 9 Tracklets + Prompt 03 Crops\n+ Static Refs + Context Snapshots (Scene Only)"] --> BlindUI["Prompt 07 Blind Annotation UI\n(predictions_withheld=true, blind_mode=true)"]
      BlindUI -->|"GT_PLAYER_xxx / UNKNOWN / AMBIGUOUS /\nCONTAMINATED_TRACKLET / NOT_EVALUABLE"| Freeze["Immutable FROZEN GT Revision\n(SHA-256 Checksummed, Double-Annotator Adjudicated)"]
    end
    ReconP -->|"Persisted reconciliation_run_id\n(Checked: match, job, video SHA, Swin6 ckpt)"| EvalEngine["ReIDEvaluationService\nSeparates Tracklet vs Player vs Static vs Hybrid\nStratifies 7 Gap Buckets (15-20s highlighted)"]
    Freeze --> EvalEngine
    EvalEngine --> Metrics["Evaluation Metrics & Reports (JSON/CSV/MD)\nRecall@1/5, Precision@1/5, MRR, Coverage, Exclusions\nFRAME_LEVEL_TRACKING_METRICS = NOT_MEASURED"]
```

### Diagram 6 — Frontend / Backend / Storage Integration Architecture

```mermaid
flowchart LR
    SPA["HumanReviewPage.tsx (4 Workspace Tabs)\n1. Reappearance Reconciliation (Prompt 06)\n2. Ground Truth Blind (Prompt 07)\n3. Re-ID Evaluation (Prompt 07)\n4. Tracklet Queue 50/page (Prompt 02)"] -->|"Vite Proxy /api/* -> :8000"| Router["src/api_router.py (FastAPI --workers 1)"]
    Router --> Services["src/identity/ Services\nworkflow.py · reconciliation.py · player_memory.py\nhuman_review.py · ground_truth.py · evaluation.py"]
    Services --> Store["LocalStorageService (RLock + safe_resolve + atomic_write)\ndata/sportsalgo_local/matches/<match_id>/..."]
    Router -->|"FileResponse (SHA-256 & manifest verified)"| Media["Crop JPEGs, Contact Sheets, Context Snapshots, Static Refs"]
```

---

## 5. Complete 9-Stage CV Pipeline Walkthrough (`Stages 1–9 + 2b`)

Executed inside an isolated GPU subprocess via `worker_entry.py` -> `src/exp_det_track/run.py`. Hardware detection (`detect_hardware_profile()`, `local_8gb_cuda` for `<= 9.0 GB` VRAM) configures `detect_batch_size=4`, `reid_batch_size=16`, `reid_use_fp16=True`, and serial Stages 3/4 so peak VRAM stays cleanly bounded (`1330.11 MB` observed on RTX 4060 Laptop 8 GB).

| Stage | Module | Inputs | Processing Performed | Output Artifacts & Schema Keys | Identity Problem Solved & Safeguards |
|---|---|---|---|---|---|
| **1** | `stage_1_detect.py` | Active match video | Prefetched batched Ultralytics YOLO inference (`classes=[0]`, `IMG_SIZE=1920`, `PLAYER_CONF=0.35`, `PLAYER_IOU=0.50`). Runs optional single-decode `on_frame` hook every `20s` for Prompt 03 context thumbnails. | `stage_1_detections.parquet` (`frame_id`, `det_idx`, `x1..y2`, `conf`) + `context_snapshots/` | Assigns stable composite detection identity `(frame_id, det_idx)` before any tracking or smoothing. Zero duplicate video decode. |
| **2** | `stage_2_nms.py` | `stage_1_detections.parquet` | Confidence gate (`NMS_CONF_THRESH`) + per-frame `torchvision.ops.nms(NMS_IOU_THRESH=0.50)`. | `stage_2_nms_detections.parquet` (+ `nms_kept` bool) | Suppresses duplicate detector overlapping boxes prior to feature extraction and online tracking. |
| **2b** | `stage_2b_embed.py` | Video + `stage_2` (`nms_kept=True`) | Crops detections `>= REID_MIN_BBOX_H` (`96 px`), extracts Swin-B BPBReID (`6x512 = 3072-d` float16 + `6`-dim `part_visibility`), writes Parquet with producer metadata, **frees GPU model & calls `empty_cache()` before Stage 3**. | `stage_2b_embeddings.parquet` (`frame_id`, `det_idx`, `embedding`, `part_visibility`, `embed_valid`, `embed_skip_reason`, pyarrow schema provenance) | Extracts consistent appearance descriptors once without holding detector + Re-ID models in VRAM simultaneously. Skips below-min-height distant crops (`95.15%` valid in `job_6fb903d0`). |
| **3** | `stage_3_track_forward.py` | `stage_2` (`nms_kept=True`) | Forward pass `0..N-1` via `DeepEIoUTracker` (`tracker_iou=0.30`, `max_age=20`, `min_hits=3`, two-stage `0.60`/`0.10` conf matching, iterative scale-up `1.0..1.3`, ORB-GMC off for Deep-EIoU; `BoostTrack++` optional). | `stage_3_tracks_forward.parquet` (`track_id` `1..`, `src_det_idx`) | Builds forward local trajectory fragments while avoiding Kalman overshoot on sudden direction changes (**Mode A geometric-only**). |
| **4** | `stage_4_track_backward.py` | `stage_2` (`nms_kept=True`) | Identical tracker executed on reversed frames `N-1..0` (`TRACK_ID_OFFSET = 100_001`). | `stage_4_tracks_backward.parquet` (`track_id` `100001..`, `src_det_idx`) | Recovers fragmented entry frames missed during forward initialization or occlusion exit. |
| **5** | `stage_5_merge_tracks.py` | `stage_3` + `stage_4` | Hungarian IoU assignment (`MERGE_MIN_OVERLAP_RATIO=0.30`, `MERGE_IOU_THRESH=0.25`) merges overlapping fwd/bwd pairs; unmatched bwd tracks become orphans (`ORPHAN_ID_START=200_001`); S1 `_dedup_assignments` enforces `(frame_id, src_det_idx) -> 1 track`. | `stage_5_tracks_merged.parquet` (`box_source="original"`) + **`stage_5_lineage.json`** | Unifies directional passes and preserves reversible `Stage 3/4 -> Stage 5` attribution (matched, rejected, unmatched fwd, orphan bwd, dedup-dropped). |
| *(5b/5c)* | `stage_5b_embed.py` / `stage_5c_split.py` | Optional CLI/env flags (`False` by default in web jobs) | Sampled tracklet embedding / purity split. | Inactive in default web pipeline | Preserved for research experiments only. |
| **6** | `stage_6_aflink.py` | `stage_5` + conditional `stage_2b` | Geometric AFLink stitching (`gap <= 60` frames / `2.0s` @ `30fps`, `dist <= 100 px`, `score >= 0.50`). `JERSEY_MODE=True` **force-disables** `REID_APP_CONSUMER_ENABLED`, `AFLINK_APP_LEAD_ENABLED`, and `STAGE6_MULTICUT_ENABLED`. Union-Find frame-set intersection vetoes overlapping merges (`DUPLICATE_TRACK_FRAME_CONFLICT`), followed by **Gate 6 `assert_unique_track_frame`**. | `stage_6_tracks_stitched.parquet` + **`stage_6_lineage.json`** | Stitches brief geometric gaps without overwriting provenance and physically prevents duplicate `(track_id, frame_id)` collisions from entering Stage 7. |
| **7** | `stage_7_backfill.py` | `stage_6_tracks_stitched.parquet` | Input asserts `UNIQUE(track_id, frame_id)`. Fills internal gaps `<= 60` frames via linear interpolation + Kalman prediction (`optflow` off by default), marking every generated row `is_synthetic=True`, `src_det_idx=-1`, `box_source` in `{"interp","kalman"}`. | `stage_7_tracks_backfilled.parquet` | Produces smooth visual continuity inside tracks while strictly isolating synthetic boxes from Swin6 embeddings and human identity evidence. |
| **8** | `stage_8_smooth.py` | `stage_7_tracks_backfilled.parquet` | StrongSORT GSI (`tau=10`): dense grid + linear fill + `2*tau+1` Gaussian convolution, keeping original rows, `conf`, `src_det_idx`, and `is_synthetic` intact. Defensive dedup guard logs `WARNING` if upstream ever violated uniqueness. | `stage_8_tracks_smoothed.parquet` | Smooths bounding-box jitter without fabricating observations or losing synthetic tags. |
| **9** | `stage_9_emit.py` | `stage_8_tracks_smoothed.parquet` | Computes `track_confidence` solely over `~is_synthetic` genuine detections (`fallback` on 100% synthetic orphan tracks) and enforces 5 schema/integrity checks. | `stage_9_final.parquet` -> triggers `evaluator.py` (`tracking_metrics.json`, `pipeline_manifest.json`) | Final immutable tracking artifact separating genuine vs synthetic detections and feeding downstream identity extraction. |

### Tracklet Merging vs Canonical Player Identity Reconciliation

- **Tracklet Merging (Stages 5–6):** Short-horizon geometric/offline tracklet maintenance operating inside tracking (`<= 60` frames geometric gap), creating finalized `track_id`s inside `stage_9_final.parquet`. Must obey strict physical non-overlap (`UNIQUE(track_id, frame_id)`).
- **Canonical Player Identity Reconciliation (Prompts 04–06):** Post-tracking, multi-second (`15–30s+`) appearance retrieval over Prompt 03 evidence crops and Prompt 04 memory prototypes, generating **non-destructive shadow candidates** (`canonical_player_id = null` until human confirmation) that leave `stage_9_final.parquet` byte-for-byte untouched.

---

## 6. Prompt 01 — Baseline Audit & Night-Match Reconciliation (`513` vs `237`)

Before modifying any algorithm, Prompt 01 (`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`, `a5fa78f`) audited the repository read-only and reconciled why two screenshots of the **exact same `9,049`-frame (`301.63s` @ `30.0 fps`, `1920x1080`) `Video_Jersey_Night.mp4`** (`sha256: 2a2ae97bd0101aca1d578323c840847233316a48f6bd89e4afca595eb9e270cb`) reported **`513`** vs **`237`** final tracks:

| Comparison Field | Observation A (`match_5a8abb57` / `job_6fb903d0`, `2026-12-06`) | Observation B (`Video_Jersey_Night`, `2026-11-11`, `08e486f`) | Verified Root Cause |
|---|---|---|---|
| **Detector Checkpoint** | `yolo26m.pt` (`85,857` raw dets) | `yolov8m.pt` (`85,244` raw dets) | Different detectors changed upstream box counts (`805/802` fwd/bwd vs `822/818`). |
| **Effective Stage 6 Flags** | `player_identification_conditions="Standard Jerseys"` -> **`JERSEY_MODE=True`** (geometric AFLink only; app consumer/lead/Multicut all `False`) | **`JERSEY_MODE=False`**, `REID_APP_CONSUMER_ENABLED=True`, `AFLINK_APP_LEAD_ENABLED=True`, `STAGE6_MULTICUT_ENABLED=True` | **Primary driver of `513` vs `237`:** Nov 11 GAEC Multicut collapsed `497` uniform-jersey clusters (`734 -> 237`), merging up to `52` tracklets into 1 ID (`track_id=8`). *(Obs B's `resolved_config.json` erroneously wrote `merge_iou=0.5`, `aflink_gap=30`, contradicting `pipeline_execution.log` which proved `0.25` / `60` ran.)* |
| **Stage 5 -> 6 -> 9 Track IDs** | `1,084` -> `513` (`-52.68%`) -> `513` | `1,096` -> `734` (geom) -> `734` (app-lead) -> `237` (`-78.38%`) | Geometric-only vs unconstrained Multicut contraction. |
| **Final Rows (`Gen / Synth`)** | `91,302` (`82,803 / 8,499` synthetic) | `90,700` (`81,595 / 9,105` synthetic; `Stage 7` had `90,801`!) | **Obs B `dup_tf = 101` collisions:** `NEG_GRAPH_MIN_OVERLAP=3` merged slightly overlapping clusters; Stage 8 GSI silently deduplicated `-101` genuine boxes. |
| **Swin6 Visibility Masks** | `81,691` valid (`95.15%`); **`100%` `[0,0,0,0,0,0]`** | `80,666` valid (`94.63%`); **`100%` `[0,0,0,0,0,0]`** | Visibility head emitted all-zero masks across 100% of valid detections, forcing `masked_cosine_with_unmasked_fallback()` into unweighted fallback. |
| **Max Geometric Gap Supported** | `max_age=20` (`0.67s`), `aflink_gap=60` (`2.0s`) | Unconstrained via unsafe Multicut | `15–30s` (`450–900` frames) reappearance was completely unimplemented under safe `JERSEY_MODE=True`. |
| **Frontend `513` vs Empty Table** | Displayed `513` from `/analysis` while `/tracklets` returned `initialized: false`, truncated at `limit=50`, and filtered `confirm`/`reject` instead of `lifecycle_state`. | CLI/batch only | Fixed in Prompt 02. |

---

## 7. Prompt 02 — Tracklet Lineage, Collision Integrity & UI Repair

Commit `929f212` implemented four structural integrity fixes (`src/exp_det_track/postprocess/lineage.py`, `src/identity/contracts.py`, `src/api_router.py`, `frontend/src/lib/trackletState.ts`):

1. **Structured Stage 5 & Stage 6 Lineage Sidecars:**
   - **`stage_5_lineage.json`:** Persists every Hungarian matched forward/backward pair (overlap frames, overlap ratio, mean IoU), rejected pairs, unmatched forward tracks, `ORPHAN_ID_START=200_001` backward orphans, and S1 `_dedup_assignments` zeroed drops (`dedup_dropped_completely=True`, `output_track_id=None`).
   - **`stage_6_lineage.json`:** Persists `methods_applied`, `appearance_policy` flags, sequential sub-stage transitions (`aflink_geometric`, `aflink_appearance_lead`, `gaec_multicut`), accepted/rejected edges, collision vetoes (`DUPLICATE_TRACK_FRAME_CONFLICT`), and `source_to_output_map`.
   - **`compose_track_lineage()` & `GET /api/matches/{match_id}/jobs/{job_id}/lineage`:** Composes `Stage 3/4 -> Stage 5 -> Stage 6 -> Stage 9` reversibly (`lineage_available: false` cleanly returned for pre-Prompt-02 jobs like `job_6fb903d0`).
2. **Hard `UNIQUE(track_id, frame_id)` Collision Prevention (`dup_tf == 0`):**
   - `_greedy_assign_safe()` in `aflink.py` and `gaec_seeded_merge()` in `multicut.py` track Union-Find cumulative frame sets (`cluster_frames[root]`), rejecting any merge where `cluster_frames[ra] & cluster_frames[rb]` is non-empty.
   - Stage 6 Gate 6 (`assert_unique_track_frame`) and Stage 7 input validation enforce zero duplicates (`duplicate_track_frame_groups == 0`, `duplicate_track_frame_excess_rows == 0`) before backfill, and `evaluator.py` surfaces `unique_track_frame_valid` + `part_visibility_all_zero_warning`.
3. **Formal Cross-Layer Identity Contracts (`src/identity/contracts.py`):** Defines immutable Pydantic models `DetectionRef`, `TrackletLineageSummary`, `TrackletRef`, `CanonicalPlayerRef`, and `IdentityAssociationContract` enforcing `canonical_player_id = None` unless lifecycle state is `CONFIRMED` or `MANUALLY_ASSIGNED`.
4. **Repaired UI Visibility & Server Pagination (`AnalysisWorkspacePage.tsx` & `HumanReviewPage.tsx`):** Explicitly distinguishes `identity_uninitialized` (with one-click **Extract Crops & Candidates**), `ready` / `filtered_empty` (`limit=50` pagination across all `513+` tracks, full-scan `/tracklets/{track_id}`, `lifecycle_state` + `review_status` alignment), and `error` (`Retry` banner).

---

## 8. Prompt 03 — Context Snapshots & Quality-Gated Tracklet Evidence

Commit `1b717b1` introduced bounded visual evidence without re-decoding video or running redundant Swin6 inference (`src/pipeline/context_snapshots.py`, `src/identity/tracklet_crops.py`, `src/identity/contact_sheets.py`, `src/identity/evidence_contracts.py`, `src/identity/evidence_provenance.py`, `src/identity/evidence_access.py`):

### A. Periodic Context Snapshots (**Scene Navigation Only**)
- Hooked into `stage_1_detect.py` prefetch buffer before YOLO mutation (`context_snapshot_interval_seconds = 20.0` default; `floor(k * interval * fps + 0.5)`). At `30.0 fps` over `9,049` frames, this schedules `16` JPEGs (`frames 0..9000` step `600`, max `480 px` wide, JPEG quality `85`).
- Labels timestamps `decoder_pts` when available or `nominal_fps_estimate` otherwise. Written under `outputs/<job_id>/context_snapshots/` with SHA-256 checksums.
- **Explicit Distinction:** Full-frame scene snapshots assist human operators with match-time orientation (`Scene Navigation Only — NOT Player Identity Evidence`) and never enter player appearance comparison or identity reference galleries.

### B. Quality-Gated Tracklet Evidence Samples & Contact Sheets
- Executed via `POST /api/matches/{match_id}/identity/generate` (`run_identity_generation` / `extract_tracklet_crops`):
  1. Excludes all `is_synthetic=True` rows (`NO_GENUINE_OBSERVATIONS` recorded if none remain).
  2. Joins genuine boxes (`width >= 2 px`, `height >= REID_MIN_BBOX_H=96`, `conf >= 0.35`, valid `src_det_idx`) against `stage_2b_embeddings.parquet` using **exact composite key `(frame_id, src_det_idx) = (frame_id, det_idx)`**.
  3. Validates non-empty, finite, non-zero `3,072`-dim vectors and matches `source_video_sha256`, `stage_9_sha256`, `stage_2b_sha256`, and `swin6_checkpoint_sha256`. Marks `[0,0,0,0,0,0]` masks explicitly as `visibility_mask_status = "ALL_ZERO_UNAVAILABLE"` without inventing synthetic part visibility.
  4. Splits genuine frame span into `early`/`middle`/`late` thirds, filters decoded crops with Laplacian sharpness variance `>= 50.0`, selects up to `5` crops (`max_crops_per_track` API default `3`, max `5`) separated by `>= 5` frames with `>= 0.10` cosine diversity for `extra_1` / `extra_2`.
  5. Writes checksummed content-addressed JPEGs (`identity/tracklets/<trk_id>/crops/<sha256>/<slot>.jpg`), `identity/evidence_samples/manifest.json` (`EvidenceManifest`), and `40`-tracklet paginated contact sheets (`identity/tracklet_contact_sheets/manifests/<evidence_sha256>.json`).
- **Staleness & Digest Security (`evidence_access.py`):** Changing video, Parquets, or checkpoint hashes marks manifests stale and causes `/api/matches/{id}/jobs/{job_id}/identity/crop/...` and `/media/...` to block stale or unmanifested image reads cleanly (`409` / `404` / `403`).

---

## 9. Prompt 04 — Hierarchical Player Identity Memory

Commit `abca460` implemented persistent & rolling appearance memory under `src/identity/player_memory.py`, `src/identity/rolling_memory.py`, and `src/identity/memory_sources.py`:

| Component | Storage / Policy | Behavior & Provenance Guarantees |
|---|---|---|
| **`RollingAppearanceMemory`** | `identity_memory_short_window_seconds = 30.0` (max `256` entries, `1 MiB` serialized budget) | Deterministic media-time FIFO replay over Prompt 03 genuine samples (using `decoder_pts` or FPS fallback — **never computer wall-clock time**). Covers `15–20s` reappearances (`450–600f` @ `30fps`). Expiring after `>30s` evicts only the temporary cache, leaving Parquets and persistent player memory untouched. `CAUSAL` mode suppresses samples after `as_of_timestamp` and hides post-match canonical IDs. |
| **`PlayerIdentityMemory` (Confirmed Gallery)** | `matches/<match_id>/identity_memory/` (versioned scope manifest, `memory_events.jsonl`, SHA-256 pickle-free `.npz`) | Projects authoritative human review history (`confirm`, `manual_assign`, `reassign`) in append order. Stores up to `5` normalized, diverse Swin6 prototypes per player plus a protected earliest-confirmed medoid anchor (`medoid` + redundancy/outlier gates). Never poisoned by unverified or synthetic observations. |
| **Static Reference Gallery** | Linked `Individual player photographs` from `reference_index.py` | Reuses body-only player photos only when Swin6 checkpoint/feature preprocessing matches the scope. Excludes team photos, bibs, kits, and face close-ups (`reference_index.py`). |
| **Quarantine Collection** | Scope manifest (`quarantine`) | Holds detections/crops failing digest checks, genuine-key verification, sharpness `< 50`, height `< 96`, or unacknowledged overlap conflicts so poor evidence never corrupts confirmed prototypes. |
| **Cannot-Link History** | Scope manifest (`cannot_link`) | Persists operator-rejected `(tracklet_id, player_id, review_id, reason)` pairs across rebuilds so Prompt 05 never re-proposes already rejected associations unless explicitly overridden via roster tools. |
| **Rebuildable Projection Principle** | `reviews/audit_history.jsonl` is **authoritative** | Memory scope binds `(match_id, video_sha256, checkpoint_sha256, feature_space)`. `rebuild_from_review_history()` reconstructs everything cleanly across crashes or restarts; `GET /identity-memory` exposes health (`READY` / `UNINITIALIZED` / `STALE` / `CORRUPT`) without raw embedding arrays. |

---

## 10. Prompt 05 — Shadow-Mode Long-Gap Reconciliation (`15–20s+`)

Commit `38c03cf` (`src/identity/reconciliation.py`, `ShadowReconciliationService`) connects Prompts 03 and 04 to generate explainable reappearance candidates without touching original CV tracklets or auto-confirming identities:

1. **Dual-Path Candidate Retrieval:**
   - **Path 1 — Short-Term Recent Tracklets (`RollingAppearanceMemory`):** Compares Query Tracklet `Q` against eligible recent tracklets within `max_short_window_seconds` (`30.0s` default; configurable up to `600.0s`), generating **`TRACKLET_REAPPEARANCE_CANDIDATE`** (`target_player_id = null`, `canonical_player_id = null`). Never infers or propagates canonical player identities along unverified tracklet chains!
   - **Path 2 — Persistent Player Gallery (`PlayerIdentityMemory`):** Compares `Q` against **all** compatible `CONFIRMED_TRACKLET` prototypes and `STATIC_REFERENCE` assets independently of rolling expiry (recovering players even after `30s–300s+` absences), generating **`PLAYER_REAPPEARANCE_CANDIDATE`** (`source_gallery_type` in `{"CONFIRMED_TRACKLET", "STATIC_REFERENCE", "HYBRID_CONFIRMED_AND_STATIC"}`).
2. **Temporal Compatibility (`validate_temporal_compatibility`):** Computes `gap_seconds = Q.first_seen_timestamp - prev.last_seen_timestamp` (preferring `decoder_pts`, fallback `nominal_fps_fallback`). Enforces strictly sequential `prev.last_seen_frame < Q.first_seen_frame` and `gap_seconds > 0`; overlapping or non-positive pairs are pushed to `exclusions.jsonl`.
3. **CAUSAL vs RETROSPECTIVE Bounds:**
   - `CAUSAL` (default): Uses only evidence at `<= min(as_of_timestamp, Q.first_seen_timestamp)`, hides future target review labels from rolling cache entries, and withholds same-job future confirmed prototypes (`CAUSAL_FUTURE_PROTOTYPE_WITHHELD`).
   - `RETROSPECTIVE`: Permitted to inspect completed-match evidence across the whole job and visibly tagged `reconciliation_mode = "RETROSPECTIVE"`.
4. **Multi-Prototype Comparison & Safeguards (`compare_tracklet_evidence`):** Reuses `masked_cosine_with_unmasked_fallback` and `exemplar_peer_scores`. Computes `appearance_similarity` (`median_over_query_samples_of_max_prototype_cosine`), `best_exemplar_similarity`, `median_pair_similarity`, and `medoid_similarity`. Flags `[0]*6` masks (`ALL_ZERO_UNAVAILABLE`) with unmasked-fallback warnings, and flags top-2 margins `< 0.04` with `ambiguity_flag = True`.
5. **Candidate States & Conflict Codes Emitted:**
   - States (`ReconciliationCandidateType` / `ReconciliationDecisionState`): `PLAYER_REAPPEARANCE_CANDIDATE`, `TRACKLET_REAPPEARANCE_CANDIDATE`, `HUMAN_CONFIRMED_ASSOCIATION`, `UNRESOLVED_IDENTITY`, `REJECTED_ASSOCIATION`, `INELIGIBLE_EVIDENCE`.
   - Conflict codes: `CANNOT_LINK_REJECTED`, `CONFIRMED_PLAYER_TEMPORAL_OVERLAP`, `TEMPORAL_OVERLAP_CONFLICT`, `NON_POSITIVE_TEMPORAL_GAP`, `NEGATIVE_TEMPORAL_GAP`, `EXISTING_CONFIRMED_IDENTITY_CONFLICT`, `CAUSAL_FUTURE_PROTOTYPE_WITHHELD`, `EXCEEDED_SHORT_WINDOW`, `ALL_ZERO_UNAVAILABLE`.
6. **Shadow-Mode Invariant:** Persists runs atomically under `matches/<match_id>/identity_reconciliation/runs/<run_id>/` with SHA-256 `artifact_checksums`, `MatchCalibrator = NOT_CALIBRATED`, `shadow_mode = True`, `auto_confirm_enabled = False`, and `similarity_is_probability = False`.

---

## 11. Prompt 06 — Semi-Automated Human Review Workspace

Commit `a0b72ec` exposed Prompts 03–05 cleanly inside [`HumanReviewPage.tsx`](frontend/src/pages/HumanReviewPage.tsx) (`Reappearance Reconciliation Workspace` tab alongside `Tracklet Queue`):

- **[`ReconciliationOverviewPanel.tsx`](frontend/src/components/identity/ReconciliationOverviewPanel.tsx):** Displays match/job selectors, reconciliation run status (`UNINITIALIZED`, `HEALTHY`, `STALE_*`, `CORRUPT`), Prompt 04 read-only **Identity Memory Summary** (confirmed players, prototypes, static references, rolling entries, quarantined samples, cannot-link count, `memory_revision`), explicit `CAUSAL` / `RETROSPECTIVE` controls, window/top-K inputs, and manual **Run Reconciliation** action (never auto-runs on page mount or filter changes).
- **[`CandidateReviewTable.tsx`](frontend/src/components/identity/CandidateReviewTable.tsx):** Server-paginated (`limit=50`) candidate list filterable by `tracklet_id`, `candidate_type`, `review_status`, `eligible_only`, and `has_conflict`. Displays cosine metrics as raw similarity numbers (never calibrated `%` probabilities), ambiguity/conflict badges, and explicit `UNINITIALIZED` / `STALE` / `CORRUPT` / error banners.
- **[`CandidateComparisonPanel.tsx`](frontend/src/components/identity/CandidateComparisonPanel.tsx):** Side-by-side query vs retrieved evidence inspector (`?tracklet_id=...` O(1) crop lookup, static reference photos, lazy-loaded `40`-tracklet contact sheets, zoom modal, nearest scene-navigation context snapshot clearly labeled `NOT Player Identity Evidence`, `ALL_ZERO_UNAVAILABLE` warning, and full conflict/exclusion explanations).
- **Safe Action Semantics (`reconciliationState.ts` + `ConfirmModal.tsx`):**
  - Direct **Confirm Association** is permitted *only* when the candidate is an eligible `PLAYER_REAPPEARANCE_CANDIDATE` with a non-null `target_player_id` and no cannot-link block.
  - A `TRACKLET_REAPPEARANCE_CANDIDATE` (`target_player_id = null`) **cannot** be blindly confirmed into a canonical identity — the operator inspects it to verify correspondence and uses **Manual Roster Assign** (`manual_assign`) / **Reassign** / **Reject Candidate** / **Mark Unknown** / **Defer**.
  - Consequential actions require explicit `ConfirmModal` confirmation, block duplicate submission, persist via `POST /api/matches/{match_id}/reviews`, and refresh candidate list, detail, memory health, and audit log from the server.

---

## 12. Prompt 07 — Blind Ground Truth & Quantitative Evaluation Framework

Commit `36601b5` added [`src/identity/ground_truth.py`](src/identity/ground_truth.py), [`src/identity/evaluation.py`](src/identity/evaluation.py), [`GroundTruthAnnotationSection.tsx`](frontend/src/components/identity/GroundTruthAnnotationSection.tsx), and [`EvaluationDashboardSection.tsx`](frontend/src/components/identity/EvaluationDashboardSection.tsx):

### A–E. Independent Blind Ground-Truth Annotation (`GroundTruthAnnotationService`)
- **Independence Rule:** The reconciliation engine must never verify its own predictions. All ground-truth queues and detail endpoints strictly avoid reading `identity_reconciliation/` and `player_candidates/`, returning `blind_mode: true`, `predictions_withheld: true` (zero candidate ranks, cosine scores, or target player proposals).
- **Match-Scoped Ground-Truth Identities (`GT_PLAYER_001`..):** Physical identities live in `identities.json` with optional `roster_player_id` linkage (validated against `RosterManager`), separate from production `canonical_player_id`.
- **Supported Tracklet Label States (`GroundTruthLabelStatus`):**
  - `IDENTIFIED` *(requires valid `gt_identity_key`)*
  - `UNKNOWN`, `AMBIGUOUS`, `INSUFFICIENT_VISUAL_EVIDENCE`, `CONTAMINATED_TRACKLET`, `NOT_EVALUABLE` *(all prohibit assigning a fabricated `gt_identity_key`)*
- **Tracklet Fallback:** If Prompt 03 evidence crops have not been extracted yet for a historical CV job (such as `job_6fb903d0`), `GroundTruthAnnotationService` safely inspects `stage_9_final.parquet` read-only (`evidence_available=False`) so tracklet spans remain visible while explicitly explaining that crops must be generated for crop-based annotation.
- **Double Annotation, Adjudication & Frozen Immutability:** Captures optional environmental `condition_tags` (`NIGHT`, `HEAVY_OCCLUSION`, `SIMILAR_KIT_APPEARANCE`, etc.) and per-annotator submissions (`SINGLE_ANNOTATOR`, `AGREED`, `DISAGREEMENT`, `ADJUDICATED`). Unresolved `DISAGREEMENT` or zero-annotation datasets cannot freeze. Once `FROZEN`, SHA-256 `checksums.json` locks the revision permanently; subsequent changes require cloning an editable `DRAFT` revision (`dataset_revision + 1`) while audit events record `supersedes_event_id` in `annotation_events.jsonl`.

### F–K. Quantitative Re-ID Evaluation Engine (`ReIDEvaluationService`)
- **Strict Preconditions & Leakage Guards:** Refuses `DRAFT` datasets (`409 Conflict`), corrupt checksums, incompatible `match_id` / `job_id` / `source_video_sha256` / `swin6_checkpoint_sha256`, unhealthy reconciliation runs, and synthetic marker inputs (`synthetic_*`). `validate_no_split_leakage()` blocks evaluation if `HOLDOUT` datasets share `source_video_sha256` with `PILOT` or `DEVELOPMENT`. Single-match runs carry explicit `split_scope = "SINGLE_MATCH_PILOT"` caveats.
- **Strict Category Separation (`by_candidate_type`):** Computes metrics separately across `OVERALL_RECONCILIATION`, `TRACKLET_REAPPEARANCE_CANDIDATE`, `PLAYER_REAPPEARANCE_CANDIDATE`, `STATIC_REFERENCE`, `CONFIRMED_TRACKLET`, and `HYBRID_CONFIRMED_AND_STATIC` without ever collapsing tracklet-vs-player categories.
- **Metric Definitions (Computed over `N` Evaluable Queries):**
  - **`Recall@1` / `Recall@5`:** Fraction of all `N` evaluable GT reappearance queries where the correct GT physical identity appears at rank 1 (or within ranks `1..5`).
  - **`Top-1 Accuracy`:** Among queries where the engine returned `>= 1` candidate, fraction whose rank-1 candidate is `CORRECT`.
  - **`Precision@1` / `Precision@5`:** Among returned candidates at rank 1 (or top 5) with known GT (`CORRECT` or `WRONG_IDENTITY`, excluding `TARGET_GT_UNRESOLVED`), fraction matching the query GT person.
  - **`MRR` (Mean Reciprocal Rank):** Mean across `N` queries of $1 / \text{rank}_{\text{first\_correct}}$ (`0` when no correct candidate is retrieved).
  - **`Candidate Coverage`:** Fraction of `N` evaluable queries that produced `>= 1` candidate.
  - **`Wrong-Identity Candidate Rate`:** Fraction of known-GT returned candidates identifying a different physical GT person (`wrong_identity_candidates_total / known_gt_candidates_total`).
- **Seven Non-Overlapping Temporal Gap Buckets (`GAP_BUCKET_SPECS`):**
  1. `0_to_2_seconds`: $(0.0, 2.0)\text{ s}$
  2. `2_to_5_seconds`: $[2.0, 5.0)\text{ s}$
  3. `5_to_10_seconds`: $[5.0, 10.0)\text{ s}$
  4. `10_to_15_seconds`: $[10.0, 15.0)\text{ s}$
  5. **`15_to_20_seconds`: $[15.0, 20.0)\text{ s}$ (`is_primary_target = True`)**
  6. `20_to_30_seconds`: $[20.0, 30.0)\text{ s}$
  7. `above_30_seconds`: $[30.0, \infty)\text{ s}$
  - Non-positive (`gap <= 0`) or overlapping sightings are excluded under `INVALID_NON_POSITIVE_GAP`; empty buckets report `metric_status = "INSUFFICIENT_EVALUATION_DATA"` with `null` rates (never fake `0.0`); datasets with 0 evaluable reappearance queries return `evaluation_status = "INSUFFICIENT_GROUND_TRUTH"` and `real_match_reid_accuracy_status = "NOT_MEASURED"`.
- **Explicit Frame-Level Tracking Boundary:** `frame_level_tracking_metrics = {"status": "NOT_MEASURED", ...}` because Prompt 07 annotates tracklet-level identities rather than dense frame-by-frame boxes required for IDF1, HOTA, AssA, and MOTA.

---

## 13. Complete End-to-End Walkthrough (Hypothetical Match Trace)

Assume **Match M1** (`Alpha FC` vs `Beta United`, `"Standard Jerseys"`, `30.0 fps`), where **Player Alpha #10** appears across three separated trajectory segments: `trk_0104` (`02:10–02:16`, frames `3900–4080`), `trk_0218` (`02:34–02:39`, frames `4620–4770`, **`18s` gap**), and `trk_0412` (`04:15–04:22`, frames `7650–7860`, **`96s` gap**).

1. **Match Setup & Input Intelligence:** Video streamed to `original_video.mp4` (`SHA-256` hashed), Alpha #10 created in `RosterManager` with a body-shot reference linked; `InputAnalyzer` confirms `video_ready = true`.
2. **CV Processing:** `PipelineRunner` executes `yolo26m.pt` + Stage 2 NMS + Stage 2b Swin6 embeddings + Forward/Backward Deep-EIoU (`JERSEY_MODE=True`, Stage 6 geometric AFLink, Gate 6 `dup_tf=0`, Backfill, GSI) -> emits `stage_5_lineage.json`, `stage_6_lineage.json`, and immutable `stage_9_final.parquet` containing `trk_0104`, `trk_0218`, and `trk_0412`.
3. **Evidence Extraction (Prompt 03):** `POST /api/matches/M1/identity/generate` extracts genuine `>=96 px`, sharpness `>=50` crops joined via `(frame_id, src_det_idx)` for `trk_0104`, `trk_0218`, and `trk_0412` alongside periodic `20s` scene context snapshots.
4. **Operator Confirms Earlier Tracklet (Prompt 04 & 06):** Analyst reviews `trk_0104` and submits `manual_assign` -> `Alpha #10` (`POST /reviews`). Authoritative audit updates `PlayerIdentityMemory` so `trk_0104`'s verified crops enroll into Alpha #10's confirmed gallery (and all genuine tracklets enter the `30s` rolling replay stream).
5. **Long-Gap Candidate Generation (Prompt 05):** On `POST .../reconciliation` (`CAUSAL` mode):
   - For **`trk_0218`** (`18s` after `trk_0104`), **Path 1** (`RollingAppearanceMemory`) retrieves `trk_0104` (`<= 30s` window) as a `TRACKLET_REAPPEARANCE_CANDIDATE`, **and Path 2** (`PlayerIdentityMemory`) retrieves confirmed `Alpha #10` as a `PLAYER_REAPPEARANCE_CANDIDATE`.
   - For **`trk_0412`** (`96s` later), Path 1 rolling cache has already expired (`EXCEEDED_SHORT_WINDOW` beyond `30s`), **yet Path 2** persistent gallery still retrieves `Alpha #10`!
   - Crucially, `trk_0104`, `trk_0218`, and `trk_0412` remain three separate anonymous tracklets inside `stage_9_final.parquet` with `canonical_player_id = null` until human confirmation.
6. **Operational Decision & Analytics (Prompt 06):** Operator inspects `trk_0218` and `trk_0412` crops side-by-side against `Alpha #10` references in Human Review and clicks `Confirm`. `player_analytics.py` computes `Observed Player Duration` using the exact frame-set union of `3900..4080`, `4620..4770`, and `7650..7860`.
7. **Independent Blind Ground Truth & Quantitative Evaluation (Prompt 07 — Separate Path):** Independently, without seeing any cosine scores or candidate rankings, an annotator opens **Ground Truth (Blind)**, creates `GT_PLAYER_001` (optionally linked to `Alpha #10`), independently assigns `trk_0104`, `trk_0218`, and `trk_0412` to `GT_PLAYER_001`, freezes the dataset revision, and executes **Re-ID Evaluation** against the persisted `CAUSAL` reconciliation run — measuring `Recall@1` specifically inside the `15_to_20_seconds` (`18s` -> `trk_0218`) and `above_30_seconds` (`96s` -> `trk_0412`) buckets without rewriting any production IDs or Parquets.

---

## 14. Storage Layout, Data Models & Complete Verified API Map

### Actual Local Filesystem Tree (`data/sportsalgo_local/`, verified against `LocalStorageService` & `match_5a8abb57`)

```text
data/sportsalgo_local/
├── store_manifest.json
├── .trash/
└── matches/<match_id>/
    ├── match.json                                   # MatchManifest (teams, conditions, video refs)
    ├── input/video/{original_video.mp4, video_metadata.json}
    ├── references/{manifest.json, team_a/, team_b/, kits/, players/, other/}
    ├── roster/{roster.json, teams/*.json, players/*.json}         # RosterManager
    ├── knowledge/operator_knowledge.json
    ├── preprocessing/{latest.json, runs/<analysis_id>/...}        # InputAnalyzer
    ├── jobs/<job_id>/{job.json, job_spec.json, events.jsonl, logs/job.log}
    ├── outputs/<job_id>/
    │   ├── {effective_config.json, pipeline_manifest.json, diagnostics/tracking_metrics.json}
    │   ├── {stage_1..9*.parquet, stage_5_lineage.json, stage_6_lineage.json}
    │   ├── context_snapshots/{manifest.json, frames/*.jpg}        # Prompt 03 Scene Context
    │   └── identity/
    │       ├── {identity_manifest.json, tracklets_index.json, tracklet_embeddings.npz}
    │       ├── evidence_samples/manifest.json                     # Prompt 03 EvidenceManifest
    │       ├── tracklets/<trk_id>/crops/<sha256>/<slot>.jpg       # Genuine Crops (Prompt 03)
    │       ├── tracklet_contact_sheets/{manifests/<sha>.json, pages/*.jpg}
    │       ├── reference_index/{manifest.json, reference_embeddings.npz}
    │       ├── player_candidates/{candidates_summary.json, <trk_id>.json}
    │       ├── review_results/decisions.json
    │       └── analytics/player_analytics.json
    ├── reviews/{reviews.json, audit_history.jsonl}                # Authoritative Human Review Log
    ├── identity_memory/                                           # Prompt 04 Derived Projection
    │   ├── active_scope.json
    │   └── scopes/<scope_id>/{manifest.json, memory_events.jsonl, embeddings.npz, rolling_checkpoint.json}
    ├── identity_reconciliation/                                   # Prompt 05 Shadow Runs
    │   ├── latest_by_job/<job_id>.json
    │   └── runs/<run_id>/{manifest.json, candidates.jsonl, comparisons.jsonl, exclusions.jsonl, run_metrics.json}
    └── evaluation/                                                # Prompt 07 GT & Benchmark Runs
        ├── ground_truth/{latest_by_job/<job_id>.json, datasets/<dataset_id>/{manifest.json, identities.json, annotations.json, annotation_events.jsonl, checksums.json}}
        └── runs/<evaluation_run_id>/{evaluation_manifest.json, evaluation_metrics.json, query_records.jsonl, exclusions.json, checksums.json}
```

### Verified Complete FastAPI Route Map (`src/api_router.py`, mounted at `/api`)

#### 1. System, Match, Reference, Video & Pre-Processing
| Method | Route | Access | Important Params / Request | Purpose |
|---|---|---|---|---|
| `GET` | `/api/health`, `/api/system/capabilities`, `/api/dashboard/stats`, `/api/pipelines`, `/api/reference-categories` | Read-Only | — | Server/storage health, GPU profile, weight verification, stats, category list |
| `GET` / `POST` / `DELETE` | `/api/matches`, `/api/matches/{match_id}` | Read / Mutate | `MatchCreateRequest` | Match catalog, creation, detail manifest, `.trash/` archival |
| `GET` / `POST` / `DELETE` | `/api/matches/{match_id}/reference-images`, `/api/reference-images/{image_id}/file` | Read / Mutate | Multipart `file <=20 MB`, `category` | Upload/list/stream/delete reference images; mutates Input Analysis staleness |
| `GET` / `PUT` | `/api/matches/{match_id}/knowledge` | Read / Mutate | `OperatorKnowledgeUpdateRequest` | Operator notes (`knowledge/operator_knowledge.json`) |
| `POST` / `GET` | `/api/matches/{match_id}/video` *(alias `/upload-video`)*, `/video-metadata` | Mutate / Read | Multipart video (`<=4096 MB`) | Stream video to disk with SHA-256 + OpenCV metadata probe |
| `POST` / `GET` | `/api/matches/{match_id}/input-analysis`, `/{analysis_id}`, `/asset/{asset_path:path}` | Mutate / Read | `InputAnalysisRequest` | Run or inspect Input Intelligence `ReadinessState`, contact sheet & previews |

#### 2. CV Processing, Tracking, Lineage & Context Evidence
| Method | Route | Access | Important Params / Request | Purpose |
|---|---|---|---|---|
| `POST` / `GET` | `/api/matches/{match_id}/process`, `/jobs`, `/jobs/{job_id}`, `/events`, `/manifest`, `/outputs` | Mutate / Read | `ProcessMatchRequest` (`parameters`, `acknowledge_warnings`) | Readiness-gated GPU CV job dispatch, polling, logs/events, manifests |
| `GET` | `/api/matches/{match_id}/analysis` | Read-Only | Optional `?job_id=` | Stage 1–9 telemetry, `identity_initialized`, `lineage_available`, track counts |
| `GET` | `/api/matches/{match_id}/tracklets`, `/tracklets/{track_id}` | Read-Only | `?job_id=`, `?limit=50` (`<=500`), `?offset=0`, `?team=`, `?lifecycle_state=`, `?review_status=` | Server-paginated enriched tracklets & full-index single-track detail |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/lineage` | Read-Only | — | Composed `Stage 3/4 -> Stage 5 -> Stage 6 -> Stage 9` lineage sidecars |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/context-snapshots` | Read-Only | — | Periodic Stage 1 full-frame thumbnails (`Scene Navigation Only`) |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/identity/evidence-samples`, `/evidence-contact-sheets`, `/crop/{crop_rel_path:path}` | Read-Only | `?tracklet_id=`, `?offset=`, `?limit=` | Quality-gated Prompt 03 crops, `40`-track contact sheets & verified JPEG streaming |
| `GET` | `/api/media/{file_path:path}` | Read-Only | — | Confined local store media streaming (verifies manifests/digests on managed crops) |

#### 3. Roster, Identity Memory, Reconciliation & Human Review
| Method | Route | Access | Important Params / Request | Purpose |
|---|---|---|---|---|
| `GET` / `POST` / `PUT` / `DELETE` | `/api/matches/{match_id}/roster`, `/teams`, `/players`, `/players/{player_id}/references` | Read / Mutate | `Team*Request`, `Player*Request`, `asset_id` | Match Team A/B roster management, image linking, duplicate jersey conflicts |
| `POST` / `GET` | `/api/matches/{match_id}/identity/generate`, `/jobs/{job_id}/identity` | Mutate / Read | `IdentityGenerateRequest` | Extract crops, index body references, rank candidates, initialize/refresh memory |
| `GET` | `/api/matches/{match_id}/identity-memory`, `/players/{player_id}` | Read-Only | — | Prompt 04 scope health, confirmed/static/rolling/quarantine/cannot-link counts (no raw vectors) |
| `POST` | `/api/matches/{match_id}/jobs/{job_id}/identity/reconciliation` | Mutate | `ReconciliationRunRequest` (`CAUSAL`/`RETROSPECTIVE`, `max_short_window_seconds`, `top_k`, `as_of_timestamp`) | Explicit shadow-mode Prompt 05 candidate generation run |
| `GET` | `/api/matches/{match_id}/jobs/{job_id}/identity/reconciliation/status`, `/runs`, `/candidates`, `/candidates/{candidate_id}` | Read-Only | `?run_id=`, `?tracklet_id=`, `?candidate_type=`, `?review_status=`, `?eligible_only=`, `?has_conflict=`, `?limit=50`, `?offset=0` | Inspect reconciliation health, list runs, paginate candidates & comparison details |
| `GET` / `POST` | `/api/matches/{match_id}/reviews`, `/reviews/history`, `/players/associations`, `/player-analytics`, `/verified-references` | Read / Mutate | `HumanReviewRequest` (`track_id`, `action`, `candidate_id`, `assigned_player_id`, `acknowledge_overlap`, `idempotency_key`) | Authoritative human decisions, overlap protection (`409`), audit history & frame-union analytics |

#### 4. Prompt 07 Blind Ground-Truth & Evaluation Endpoints
| Method | Route | Access | Important Params / Request | Purpose |
|---|---|---|---|---|
| `POST` / `GET` | `/api/matches/{match_id}/jobs/{job_id}/ground-truth/datasets`, `/matches/{match_id}/ground-truth/datasets`, `/{dataset_id}` | Mutate / Read | `GroundTruthDatasetCreateRequest` (`annotator_id`, `dataset_split`, `double_annotation_enabled`) | Create/list/load blind GT dataset revisions |
| `POST` | `/api/matches/{match_id}/ground-truth/datasets/{dataset_id}/identities` | Mutate | `GroundTruthIdentityCreateRequest` | Create `GT_PLAYER_xxx` physical identities (optional validated `roster_player_id`) |
| `GET` / `POST` | `/api/matches/{match_id}/ground-truth/datasets/{dataset_id}/tracklets`, `/{tracklet_id}`, `/{tracklet_id}/annotate` | Read / Mutate | `GroundTruthAnnotateRequest`, `?annotation_status=`, `?gt_identity_key=`, `?adjudication_status=`, `?limit=50` | Strictly BLIND queue/evidence view (`predictions_withheld=true`) & label submission/adjudication |
| `GET` / `POST` | `/api/matches/{match_id}/ground-truth/datasets/{dataset_id}/events`, `/completeness`, `/freeze`, `/new-revision` | Read / Mutate | `GroundTruthFreezeRequest`, `GroundTruthNewRevisionRequest` | Audit events, completeness progress, freeze immutable snapshot, or clone next `DRAFT` revision |
| `POST` / `GET` | `/api/matches/{match_id}/evaluation/runs`, `/{eval_run_id}`, `/{eval_run_id}/queries`, `/{eval_run_id}/export` | Mutate / Read | `ReIDEvaluationRunRequest` (`dataset_id`, `reconciliation_run_id`), `?gap_bucket=`, `?verdict=`, `?format=json\|csv\|markdown` | Evaluate frozen GT vs persisted reconciliation run; inspect queries & download reports |

### Pre-Flight Readiness & Identification Profile Matrix

- **Input Intelligence Gate (`POST /api/matches/{id}/process`):** `InputAnalyzer` verifies decode readiness (`BLOCKED` -> hard `HTTP 400`, `NEEDS_OPERATOR_REVIEW` -> requires `acknowledge_warnings: true`, stale inputs -> `HTTP 409`).
- **Condition-Driven Stage 6 Profile (`resolve_identification_profile()` for `deep_eiou_swin6`):**

| `player_identification_conditions` | `JERSEY_MODE` | `REID_APP_CONSUMER` (Veto) | `AFLINK_APP_LEAD` | `STAGE6_MULTICUT` | Rationale |
|---|---|---|---|---|---|
| `"Standard Jerseys"` / `"Mixed Equipment"` / `"Unknown"` | `True` | `False` | `False` | `False` | Identical/unknown teammate kits cannot safely drive automated cross-track linking. |
| `"Training Bibs"` | `False` | `True` *(if Swin6 verified)* | `False` | `False` | Enables mismatch veto only without aggressive clustering. |
| `"No Standard Kit"` | `False` | `True` *(if Swin6 verified)* | `True` | `True` | Distinct casual attire permits constrained V1 veto + G1 app-lead + GAEC Multicut (`Gate 6` enforces `dup_tf=0`). |

### Startup & Troubleshooting Quick Reference

```powershell
# Terminal 1 — FastAPI Backend (strictly --workers 1 for RLock & single-GPU runner)
.\.venv_sportsalgo\Scripts\python.exe -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — React 19 + Vite Frontend (:5173 proxies /api/* -> :8000)
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

| Symptom / Error | Root Cause | Resolution |
|---|---|---|
| Blank `/app` route or `"Backend unreachable"` | Vite builds root `/` assets (`base: "/"`) or `:8000` is stopped | Open Vite `:5173` (or `:4173` preview) with Uvicorn `--workers 1` running on `:8000`. |
| `409 Conflict: Input Analysis is STALE` | Match video, references, roster, or notes changed after last analysis | Re-run **Input Analysis** before submitting CV processing. |
| `models/yolo26l.pt missing` notice | Unused `config.py` default weight missing on disk | Select verified `yolo26m.pt` (`Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt`). |
| `409 Conflict` confirming tracklet review | Tracklet overlaps frames with an already confirmed tracklet for the same player | Inspect frames; pass `acknowledge_overlap: true` only when intentional. |

---

## 15. Complete Frontend Operator Walkthrough (`HumanReviewPage.tsx`)

*(Items 1–13 represent the operational Prompt 06 workflow; items 14–23 represent the blind Prompt 07 workflow. Executing steps 7–23 requires completed Prompt 03 evidence, Prompt 04 memory initialization, and human-entered GT labels on the chosen match/job.)*

1. Open `http://127.0.0.1:5173/` (`Dashboards / Overview` shows backend & GPU health).
2. Click **Human Review** in the sidebar (or navigate to `/matches/:matchId/review`).
3. Select the active **Match** from the top bar.
4. Confirm the completed **CV Job** in the job selector (and verify whether identity crops & candidates are already generated; if uninitialized, click **Extract Crops & Candidates** to invoke `POST /identity/generate`).
5. Switch briefly to the **Tracklet Queue** tab (`Tracklet Queue (N)`) to browse paginated `50`-per-page Stage 9 tracklets and inspect Stage 5/6 **Tracklet Lineage**.
6. Return to **Reappearance Reconciliation Workspace** and inspect the **Identity Memory Summary** panel (`READY` vs `UNINITIALIZED`/`STALE`/`CORRUPT`, confirmed prototypes, static references, rolling cache entries, quarantine, cannot-link count).
7. Leave mode on **`CAUSAL`** (no future evidence leakage) unless explicitly performing completed-match **`RETROSPECTIVE`** post-hoc analysis, set rolling window (`30s` default) / top-K (`5`), and click **Run Reconciliation**.
8. Browse paginated candidates in the **Candidate Review Table**, filtering by `tracklet_id`, candidate type, review state, eligibility, or conflicts.
9. Select any candidate row to open the split **Candidate Detail & Evidence Comparison** panel.
10. Inspect Query Tracklet crops (`frame_id`, `decoder_pts`, sharpness, eligibility) side-by-side against the retrieved candidate evidence (earlier rolling tracklet crops, confirmed player prototypes, or static player reference photos — zoomable via modal; contact sheets & scene snapshots available below).
11. Review cosine similarity metrics (`appearance_similarity`, `best_exemplar_similarity`, `medoid_similarity`), `temporal_gap_seconds`, `ALL_ZERO_UNAVAILABLE` fallback disclosure, and conflict badges (`CANNOT_LINK_REJECTED`, `TEMPORAL_OVERLAP_CONFLICT`, `CAUSAL_FUTURE_PROTOTYPE_WITHHELD`).
12. Click **Confirm Association** *(only enabled for eligible `PLAYER_REAPPEARANCE_CANDIDATE`)*, **Reject Candidate** *(records cannot-link)*, **Manual Roster Assign** / **Reassign**, **Mark Unknown**, or **Defer** inside the `ConfirmModal`.
13. Verify that the **Audit History** and **Identity Memory Summary** refresh immediately from the backend (`POST /reviews` -> authoritatively persisted).
14. Switch to the **Ground Truth (Blind)** tab (note the `BLIND_MODE · PREDICTIONS WITHHELD` banner guaranteeing zero model predictions are shown).
15. Select an existing `DRAFT` dataset or enter Split (`PILOT`/`DEVELOPMENT`/`HOLDOUT`), optional dual-annotator tracking, and click **New Blind Dataset**.
16. Select each tracklet in the deterministic **Source Tracklet Queue**, inspect its crops + scene snapshot + unverified static references, create a new `GT_PLAYER_xxx` if needed, choose `IDENTIFIED` (with `GT_PLAYER_xxx`) or unresolved (`UNKNOWN`, `AMBIGUOUS`, `INSUFFICIENT_VISUAL_EVIDENCE`, `CONTAMINATED_TRACKLET`, `NOT_EVALUABLE`), attach optional condition tags (`NIGHT`, `HEAVY_OCCLUSION`, etc.), and save.
17. If dual-annotation produced a `DISAGREEMENT`, inspect both submissions and check **Submit as Adjudicator Decision** to resolve it.
18. Click **Freeze Dataset** once complete (locking an immutable SHA-256 snapshot; use **New Editable Revision** if future edits are needed).
19. Open the **Re-ID Evaluation** tab.
20. Choose the **Frozen Ground-Truth Dataset** and an existing **Reconciliation Run** (`CAUSAL` / `RETROSPECTIVE`).
21. Click **Run Re-ID Evaluation** (never triggers a new CV or reconciliation run).
22. Inspect the KPI strip (`Recall@1`, `Recall@5`, `Precision@1`, `MRR`, `Coverage`, `Wrong-ID Rate`), separated **Candidate Category** table, **7-Bucket Temporal Gap** table (focusing on `15–20s (Primary Target)`), **Quality & Condition Strata**, **Exclusions**, and paginated **Per-Query Inspector**.
23. Click **JSON**, **CSV**, or **MARKDOWN** to export reproducible benchmark reports containing explicit `NOT_CALIBRATED`, `SHADOW_MODE`, and `FRAME_LEVEL_TRACKING_METRICS = NOT_MEASURED` disclosures.

---

## 16. Real-Match Pilot State (`match_5a8abb57` / `job_6fb903d0`) & Honest Limitations

Read-only inspection executed during Prompt 07 verification against local storage (`data/sportsalgo_local/matches/match_5a8abb57/`):

| Verified Real-Match Fact | Observed Value | Operational Meaning |
|---|---|---|
| **Match & Completed CV Job** | `match_5a8abb57` (*"Night Jersey Video Analysis Trial"*) / `job_6fb903d0` | `9,049` frames (`301.63s` @ `30.0 fps`), `yolo26m.pt` (`85,857` dets) + `bpbreid_swin6_candidate` (`81,691` valid vectors, `100%` all-zero vis masks), `513` Stage 9 tracklets. |
| **Stage 9 Blind Read-Only Tracklets Resolved** | `513` tracklets | Prompt 07 `GroundTruthAnnotationService._inspect_job_sources_blind("job_6fb903d0")` cleanly reads all `513` Stage 9 tracklets without mutating Parquets. |
| **Prompt 03 Evidence Crops (`identity/`)** | `evidence_available = False` | Crop extraction & `evidence_samples/manifest.json` have **not** been generated yet on `job_6fb903d0`. |
| **Prompt 04 Memory & Prompt 05 Reconciliation** | `rec_initialized = False` | Identity memory and shadow reconciliation have **not** been executed on `job_6fb903d0`. |
| **Prompt 07 Ground Truth & Evaluation Runs** | `eval_runs = 0` | Zero human GT labels or quantitative evaluation runs exist for `match_5a8abb57`. |
| **Official Accuracy & Calibration Status** | **`NOT MEASURED`** / **`NOT CALIBRATED`** | `REAL_MATCH_REID_ACCURACY = NOT_MEASURED`, `FRAME_LEVEL_TRACKING_METRICS = NOT_MEASURED`, `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`, `auto_confirm_enabled = False`. |

### Exact Prerequisites Before Claiming Real-Match Re-ID Numbers on `match_5a8abb57`
1. Execute `POST /api/matches/match_5a8abb57/identity/generate` for `job_6fb903d0` to generate Prompt 03 crops, contact sheets, and tracklet manifests.
2. Create/link roster players (if testing roster-backed retrieval) and initialize Prompt 04 `PlayerIdentityMemory`.
3. Run Prompt 05 `POST .../identity/reconciliation` (`CAUSAL` default).
4. In **Ground Truth (Blind)**, independently label a representative tracklet set (including `15–20s` reappearances and occluded/ambiguous cases) without fabricating roster guesses.
5. Freeze the ground-truth dataset and execute **Re-ID Evaluation** against the persisted reconciliation run, reporting exact `evaluable_query_count`, `15_to_20_seconds` numerator/denominator, wrong-ID rate, and exclusions.

---

## 17. Testing, Validation & Documentation Reconciliation History

### Historical Milestone Summary (Prompts 01–07)

*Note: Each prompt expanded test modules/fixtures; reported totals below are per-stage verification snapshots and must **not** be summed into one cumulative test count, nor equated with real-match identity accuracy.*

| Prompt | Reported Verification Scope | Latest Prompt 07 Verified Status |
|---|---|---|
| **Prompt 01** (`a5fa78f`) | Read-only baseline audit & in-memory Parquet analysis (`match_5a8abb57` + `Video_Jersey_Night`) | Baseline findings preserved in `SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`. |
| **Prompt 02** (`929f212`) | Reported `136` Python tests + `4` frontend tests + Vite/tsc build | Regression-covered in Prompt 07 suite (`test_lineage_and_integrity.py`, `trackletsWorkflow.test.ts`). |
| **Prompt 03** (`1b717b1`) | Reported `285` Python tests + `4` frontend tests + Vite/tsc build | Regression-covered in `test_video_evidence_sampling.py` & API integration suites. |
| **Prompt 04** (`abca460`) | Reported `10` new memory tests (`test_player_memory.py`) before Prompt 05 | Regression-covered in `test_player_memory.py`. |
| **Prompt 05** (`38c03cf`) | Reported `135` Python tests (`test_shadow_reconciliation.py`, `test_player_memory.py`, core suites) | Regression-covered in `test_shadow_reconciliation.py`. |
| **Prompt 06** (`a0b72ec`) | Reported `57` Python regression tests + `8` frontend tests (`reconciliationWorkflow.test.ts` + `trackletsWorkflow.test.ts`) + build + oxlint (`0` errors) | Re-verified & extended in Prompt 07. |
| **Prompt 07** (`36601b5`) | **Direct session verification:** `.\.venv_sportsalgo\Scripts\python.exe -m pytest` across `10` production/Prompt 02–07 suites -> **`62 passed`** (`test_ground_truth_and_evaluation.py` `5/5`, `test_shadow_reconciliation.py`, `test_player_memory.py`, `test_lineage_and_integrity.py`, `test_video_evidence_sampling.py`, `test_identity_workflow.py`, `test_pipeline_integration.py`, `test_local_storage.py`, `test_api_integration.py`, `test_security_and_reliability.py`). Frontend: `npm test` (`12/12` passed across `evaluationWorkflow.test.ts`, `reconciliationWorkflow.test.ts`, `trackletsWorkflow.test.ts`), `npm run build` (`tsc -b && vite build`, `0` errors), `npm run lint` (`oxlint`, `0` errors, `25` warnings). | **Current verified HEAD (`36601b5`)**. Live full-browser interactive QA on newly processed GPU match still pending. |

### Contradictions Reconciled During Documentation Audit
1. **Stale Storage Paths in Prior `semiautomated-workflow.md`:** Old diagram/tree listed `references/reference_manifest.json`, `knowledge/roster.json`, and `preprocessing/latest_summary.json`. Source verification (`local_store.py`, `roster_manager.py`, and `match_5a8abb57`) confirmed exact paths are **`references/manifest.json`**, **`roster/roster.json`** (`roster/teams/`, `roster/players/`), and **`preprocessing/latest.json`**.
2. **Stale Pre-Prompt-02 Narrative in Prior `semiautomated-workflow.md`:** Old master doc described `limit=50` unpaginated review, `early/middle/late` 3-crop limit, zero memory/reconciliation, and absent GT/evaluation UI. Reconciled against current `src/` and `frontend/`.
3. **Obs B Config Drift (`Video_Jersey_Night`):** `resolved_config.json` & Markdown reported `MERGE_IOU_THRESH=0.50` / `aflink_gap=30`, contradicted by `pipeline_execution.log` (`0.25` / `60` / `JERSEY_MODE=False` / Multicut ON). Documented transparently.
4. **`config.py` Legacy vs UI Defaults:** `src/config.py` holds defaults (`yolo26l.pt` absent on disk, legacy `bytetrack.yaml` for `src/track.py`), whereas web jobs resolve checkpoints dynamically via `model_registry.py` (`yolo26m.pt` present) and `profile_resolver.py` (`Deep-EIoU`).

---

## 18. Security, Safety & Data Integrity Guarantees

- **Immutable Original Tracking:** Prompts 03–07 never mutate `stage_1..9*.parquet` or rewrite original `track_id`s. Composite keys `(frame_id, src_det_idx)` trace Stage 9 boxes back to Stage 1/2b detections cleanly.
- **Lineage & Physical Overlap Protection:** `stage_5_lineage.json` & `stage_6_lineage.json` record reversible merges; Gate 6 enforces `UNIQUE(track_id, frame_id)` before backfill.
- **Authoritative Human Audit & Rebuildable Projections:** `reviews/audit_history.jsonl` (including `acknowledge_overlap` & `idempotency_key` enforcement) is source-of-truth; `PlayerIdentityMemory` is deterministically rebuildable, rejects conflicting `video_sha256` / `swin6_checkpoint_sha256` / preprocessing specs, quarantines invalid evidence, and remembers `cannot_link` rejections.
- **Shadow & Calibration Discipline:** Cosine similarities never masquerade as probabilities; `MatchCalibrator = NOT_CALIBRATED`, `SHADOW_MODE = True`, `auto_confirm_enabled = False`, and `UNKNOWN` / `DEFERRED` states are first-class choices.
- **Blind GT & Reproducible Evaluation:** GT APIs strip all prediction fields; `FROZEN` datasets are immutable behind SHA-256 `checksums.json`; corrupt/stale files trigger explicit `StorageConflictError` (`HTTP 409`) instead of silent degradation; `HOLDOUT` video-SHA overlap and future-data `CAUSAL` leakage are rejected cleanly.
- **Path & Execution Safety:** `safe_resolve()` / `_SAFE_ID_RE` prevent traversal (`HTTP 403`), uploads stream cleanly (`1 MB` chunks, magic-byte validation), `--workers 1` protects `RLock` and single-GPU queue execution (`max_workers=1`). Localhost-only / unauthenticated single-operator scope (no RBAC/TLS).

---

## 19. Current Capabilities vs Proposed Future Roadmap

| Capability | Current Verified State | Implementation Evidence |
|---|---|---|
| Local zero-DB atomic filesystem storage & job lifecycle | `IMPLEMENTED`, `TESTED` | `src/storage/local_store.py`, `schemas.py` |
| Video-based YOLO detection & Deep-EIoU / BoostTrack++ tracking | `IMPLEMENTED`, `REAL-MATCH VERIFIED` | `src/exp_det_track/stage_1..9`, `run.py` (`match_5a8abb57` & `match_a2cb3684`) |
| Stage 5/6 structured lineage & `UNIQUE(track_id, frame_id)` gate | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | `src/exp_det_track/postprocess/lineage.py`, Gate 6 |
| Stage 1 periodic context snapshots (`20s`) | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | `src/pipeline/context_snapshots.py` (subject to job run) |
| Quality-gated genuine tracklet evidence crops & contact sheets | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | `src/identity/tracklet_crops.py`, `contact_sheets.py` (subject to `identity/generate`) |
| Hierarchical `30s` rolling + persistent player identity memory | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | `src/identity/rolling_memory.py`, `player_memory.py` |
| Shadow-mode long-gap (`15–20s+`) reconciliation (`CAUSAL` / `RETROSPECTIVE`) | `IMPLEMENTED`, `SYNTHETICALLY VERIFIED` | `src/identity/reconciliation.py` |
| Human Identity Review & Candidate Reconciliation UI | `IMPLEMENTED`, `TESTED` | `frontend/src/pages/HumanReviewPage.tsx`, `src/components/identity/` |
| Blind independent Ground-Truth Annotation UI & API | `IMPLEMENTED`, `TESTED` | `src/identity/ground_truth.py`, `GroundTruthAnnotationSection.tsx` |
| Quantitative Re-ID Evaluation Engine & Report Exports (`JSON`/`CSV`/`MD`) | `IMPLEMENTED`, `TESTED` | `src/identity/evaluation.py`, `EvaluationDashboardSection.tsx` |
| **Real-match Re-ID accuracy (`Recall@1/5`, `MRR`, etc.)** | **`NOT MEASURED`** | Pending Pilot Execution on `match_5a8abb57` or curated matches |
| **Frame-level `HOTA` / `IDF1` / `AssA` / `MOTA`** | **`NOT MEASURED`** | Requires dense frame-level box annotations (not tracklet labels) |
| **Threshold calibration (`MatchCalibrator`)** | **`NOT CALIBRATED`** | `MatchCalibrator` exists in research code (`match_calibrator.py`) awaiting verified GT calibration splits |
| **Automatic canonical identity confirmation / tracklet auto-merging** | **`DISABLED` / `NOT ENABLED`** | Deliberately blocked (`SHADOW_MODE=True`, `auto_confirm_enabled=False`) until calibrated & validated |
| **Player duration & team frame coverage analytics** | `IMPLEMENTED` *(scoped)* | `player_analytics.py` frame-union `Observed Player Duration` (`time_on_pitch`, `distance`, `speed` explicitly unsupported) |
| **Football event detection (passes/shots/goals) & highlights & broadcast** | **`NOT IMPLEMENTED`** | Zero match-event/highlight/broadcast modules exist in `src/` (only CLI overlay `render_overlay.py` + `ball.py` / `ball_track.py` separate scripts) |
| **Jersey-number OCR & Face recognition** | **`NOT IMPLEMENTED`** | `face_arcface_pipeline` marks `Unavailable`; no jersey OCR runtime integrated |

### Proposed Next-Stage Roadmap *(Explicitly `PLANNED` — Not Yet Executed)*
1. **Real-Match Evidence & Blind Pilot (`match_5a8abb57` + new matches):** Run `identity/generate`, initialize memory, run `CAUSAL` reconciliation, annotate representative tracklets blindly across `15–20s` gaps, freeze GT, and publish real measured numbers.
2. **Multi-Match Dataset Expansion (`DEVELOPMENT` & `HOLDOUT`):** Accumulate diverse daylight/night/same-kit/bib clips with verified zero-leakage video splits.
3. **Swin6 Visibility Head / Calibrated Scoring:** Investigate why `part_visibility` outputs all zeros on current checkpoint (`swin6_from_test2`), calibrate `MatchCalibrator` strictly on verified `DEVELOPMENT` consensus data, and test on `HOLDOUT`.
4. **Controlled Identity Automation & UI Overlay Export:** Evaluate conservative high-confidence thresholds only after calibrated `HOLDOUT` validation; wire optional `render_overlay.py` MP4 export + spatial pitch/event analytics in later product phases.

---

## 20. Meeting-Ready Technical Walkthrough (For Sanidhya Sir & SportsAlgo Team)

### A. Five-Minute Executive Overview
- **Problem:** Football cameras lose players during `15–20s` crowds/exits, breaking one player across multiple tracklets (`trk_104`, `trk_218`), while naive aggressive tracking merges (`513 -> 237`) silently corrupt teammates wearing the same jerseys.
- **Solution (`Prompts 01–07`):** Instead of dangerously auto-merging tracks in the CV stage, we built a **non-destructive, human-verified semi-automated identity stack**:
  1. Preserved exact tracking lineage (`stage_5/6_lineage.json`) and prevented overlapping track collisions (`dup_tf = 0`).
  2. Extracted quality-gated `>=96px` genuine Swin6 evidence crops + `20s` scene navigation snapshots without re-decoding video.
  3. Built a **two-layer player memory** (`30s` rolling media-time cache for recent reappearances + persistent gallery for confirmed players & static photos), protected by quarantine and cannot-link history.
  4. Added **shadow-mode long-gap reconciliation (`CAUSAL` default)** and a visual split-comparison review workspace.
  5. Added an **independent blind Ground Truth & Re-ID Evaluation tab** across 7 temporal gap buckets (highlighting `15–20s`) so we can measure real-match accuracy scientifically instead of guessing.
- **Honest Headline:** All 7 software layers are implemented and verified in `62` Python tests + `12` frontend tests, while **real-match Re-ID accuracy on the `513`-tracklet night video remains `NOT MEASURED`** pending real-match evidence extraction and blind human labeling.

### B. Ten-Minute Technical Narrative
1. **What existed before:** Single-pass YOLO + Deep-EIoU + Swin6 worked locally, and `player_analytics.py` deduplicated confirmed tracks — but post-CV identity had only one static photo lookup and no long-gap reappearance retrieval.
2. **Prompt 01 Baseline Audit:** Proved why Dec `513` vs Nov `237` tracks came from `JERSEY_MODE=False` GAEC Multicut over-merging `497` uniform-kit pairs (and introducing `101` duplicate track-frame collisions), why the UI showed `513` vs an empty table (`initialized: false` + `limit=50`), and why Swin6 part-visibility emitted all zeros.
3. **Prompt 02 Lineage & UI Integrity:** Added `stage_5/6_lineage.json`, `UNIQUE(track_id, frame_id)` gates before Stage 7, `IdentityAssociationContract`, and true 50-per-page pagination.
4. **Prompt 03 Evidence Layer:** Captured periodic `20s` scene thumbnails inside Stage 1 decode, plus up to `5` sharpness/diversity-gated genuine crops and contact sheets linked cleanly by `(frame_id, src_det_idx)`.
5. **Prompt 04 Memory Separation:** Separated temporary `30s` rolling FIFO media replay (for `15–20s` recent fragments) from persistent human-confirmed prototypes, static body photos, quarantine, and cannot-link rejections — all rebuildable from authoritative review JSONL.
6. **Prompt 05 Long-Gap Reconciliation:** Implemented dual-path similarity lookup (`TRACKLET_REAPPEARANCE_CANDIDATE` vs `PLAYER_REAPPEARANCE_CANDIDATE`) with strict `CAUSAL` no-future-leakage bounds, non-propagation rules, and conflict detection while holding `SHADOW_MODE=True`.
7. **Prompt 06 Operator UI:** Connected Prompt 03–05 APIs into **Human Review** so operators inspect side-by-side crops, gap seconds, conflict codes, and `ALL_ZERO_UNAVAILABLE` warnings before confirming or rejecting via `ConfirmModal`.
8. **Prompt 07 Blind GT & Evaluation:** Built a model-blind tracklet annotation workflow (`DRAFT -> FROZEN`) and evaluation engine measuring `Recall@1/5`, `Precision@1/5`, `MRR`, coverage, and wrong-ID rates across 7 gap intervals.
9. **Verified Today:** Codebase architecture, API contracts, safety bounds, and read-only loading of `match_5a8abb57` (`513` tracks).
10. **Pending Next:** Running Prompts 03–05 + blind GT annotation pilot on `match_5a8abb57` and new multi-match footage to establish real accuracy baselines and calibrate thresholds.

### C. Plain-Language Technical Glossary
| Term | Plain Technical Explanation |
|---|---|
| **Detection** | Single player bounding box predicted by YOLO in one specific video frame (`(frame_id, det_idx)`). |
| **Tracklet** | One continuous or short-gap-stitched sequence of boxes over time (`trk_0104`), representing a local trajectory, **not** necessarily a unique player. |
| **Canonical Player ID** | Persistent match roster ID (`player_id`) assigned to a real human player — populated strictly after human review confirmation. |
| **Re-ID Embedding** | A `3,072`-number visual appearance fingerprint computed by Swin6 from a clear player crop (`height >= 96 px`). |
| **Cosine Similarity** | Uncalibrated geometric similarity score (`-1` to `1`) comparing two appearance vectors — **not** a probability percentage. |
| **Multi-Prototype Memory** | Storing up to `5` diverse visual snapshots per confirmed player (plus a protected medoid) instead of averaging one blurry vector. |
| **Rolling FIFO Cache** | Temporary `30`-second video-time buffer holding recent tracklets so `15–20s` reappearances stay searchable; expiry never deletes original data. |
| **Persistent Gallery** | Match-long collection of human-confirmed player prototypes and uploaded body photos surviving well past `30s`. |
| **Cannot-Link History** | Memory of human-rejected matches (`Tracklet X != Player Y`) preventing the system from repeating bad suggestions. |
| **Shadow Mode** | Safe generation mode where candidates are ranked, saved, and shown to operators, with **zero automatic identity confirmation or track merging**. |
| **CAUSAL vs RETROSPECTIVE** | `CAUSAL` hides all future video frames/reviews when scoring a query tracklet (`t <= Q.first_seen_timestamp`); `RETROSPECTIVE` views the full finished match. |
| **Candidate Coverage** | Percentage of evaluable reappearances for which the engine produced at least one candidate suggestion. |
| **`Recall@1` / `Recall@5`** | Fraction of all evaluable reappearances where the right physical person ranked `#1` (or inside `#1..#5`). |
| **MRR (Mean Reciprocal Rank)** | Average of `1 / rank` for the first correct candidate across queries (`1.0` = always rank #1, `0.5` = rank #2, `0` = missed). |
| **Ground Truth (`GT_PLAYER_xxx`)** | Independent human labels created **blind** (with model predictions hidden) to benchmark accuracy fairly. |
| **Dataset Leakage** | Error of evaluating/calibrating on tracks or clips from the same source video used to tune/fit (`HOLDOUT` checks `source_video_sha256`). |
| **Calibration (`MatchCalibrator`)** | Future statistical step mapping raw cosine/motion/gap cues to true probabilities — currently `NOT_CALIBRATED`. |

### D. Likely Technical Questions & Grounded Answers (`Sanidhya Sir Q&A`)

1. **Why can't we simply merge all fragmented tracking IDs into `11` or `22` IDs?**
   Because when teammates wear `"Standard Jerseys"`, aggressive Stage 6 merging (`513 -> 237` in Nov 11) creates silent false merges (`up to 52 tracklets -> 1 ID`) and overlapping frame collisions (`101` dropped boxes). Lower track counts hide identity switches instead of fixing them.
2. **How does the system remember a player after a `15–20s` disappearance?**
   Through two complementary paths: if the player was unconfirmed previously, the **`30s` rolling media-time cache** (`~900` frames at `30 fps`) keeps `Tracklet A` available for comparison; if the player was already human-confirmed or has a static photo, **persistent gallery memory** retrieves them across any duration (`15s`, `90s`, or the full match).
3. **What happens if two teammates wear identical jerseys?**
   `profile_resolver.py` keeps `JERSEY_MODE=True`, disabling automatic Stage 6 appearance merging. During reconciliation, shared-kit warnings appear, ambiguous close scores (`margin < 0.04`) are flagged, and an operator verifies crops, context frames, or angles manually rather than letting AI merge teammates.
4. **Why are there two kinds of reappearance candidates (`PLAYER` vs `TRACKLET`)?**
   `PLAYER_REAPPEARANCE_CANDIDATE` compares against a **known roster player's confirmed gallery or static photo**. `TRACKLET_REAPPEARANCE_CANDIDATE` compares against an **earlier anonymous tracklet** (`target_player_id=null`) — helpful for linking fragments across `15–20s` without falsely propagating an unverified player identity.
5. **What happens when similarity scores are low, blurry, or ambiguous?**
   Crops `< 96 px` or Laplacian sharpness `< 50` are gated out/quarantined (`APPEARANCE_STARVED` / `INELIGIBLE_EVIDENCE`), synthetic backfill rows are excluded, narrow top-2 gaps (`< 0.04`) raise `ambiguity_flag`, and uncertain tracklets can be explicitly marked `UNKNOWN` or `DEFERRED`.
6. **Why isn't the model automatically confirming identities?**
   Because `REAL_MATCH_REID_ACCURACY` has not yet been measured on annotated football data, Swin6's part-visibility head emits all-zero masks on current night weights, and `MatchCalibrator` is `NOT_CALIBRATED`. `SHADOW_MODE=True` ensures human authority until calibrated `HOLDOUT` precision proves safe automation bounds.
7. **How does an operator "teach" the system?**
   By confirming, manually assigning, or rejecting candidates in the Review UI. Every human decision writes to `reviews/audit_history.jsonl`, enrolling clean crops into that player's `5`-prototype gallery (`PlayerIdentityMemory`) and recording `cannot_link` entries for rejections.
8. **What happens after an operator rejects a proposed player match?**
   The rejection is persisted in the audit log and projected into the **Cannot-Link History**, blocking the same `(tracklet, player)` suggestion from reappearing in subsequent reconciliation runs while leaving original tracklets and audit records intact.
9. **What is the exact difference between rolling memory and persistent memory?**
   **Rolling memory** is temporary (`30s` media-time FIFO), stores recent tracklets (including unconfirmed ones), and only returns recent appearances; **persistent memory** holds verified confirmed tracklet prototypes and static player photos permanently across the entire match for a specific video + Swin6 feature space.
10. **How do we measure whether Re-ID is actually accurate?**
    Using Prompt 07's **blind** annotation tab to label physical identities (`GT_PLAYER_xxx`) independently of AI scores, freezing the dataset revision, and running **Re-ID Evaluation** against a persisted `CAUSAL` reconciliation run to compute `Recall@1/5`, `Precision@1/5`, `MRR`, and wrong-ID rates across the 7 gap buckets (especially `15–20s`).
11. **Have we tested the real night-match video through this complete workflow yet?**
    CV Stages 1–9 ran on the `9,049`-frame night match (`match_5a8abb57`/`job_6fb903d0`, `513` tracklets), and Prompt 07's read-only loader inspected those `513` tracklets cleanly. However, Prompts 03–07 artifacts (`crops`, `memory`, `reconciliation`, and real `GT labels`) have **not** yet been generated on `job_6fb903d0`, so real-match Re-ID accuracy is **`NOT MEASURED`**.
12. **What remains before claiming useful real-match Re-ID performance?**
    Generating Prompt 03 crops on real matches, running `CAUSAL` reconciliation, curating independent blind GT across multiple gap intervals (`15–20s` cohort included), reporting exact denominator/hit/error counts, and calibrating thresholds without video leakage.

### E. Safe Live Demo Sequence
1. Start Backend (`--workers 1`) & Vite Frontend (`:5173`). *(Do **not** launch a live `9,049`-frame GPU CV job during a meeting.)*
2. Open **`Analysis`** on existing `match_5a8abb57` (`Night Jersey Video Analysis Trial`) to show the real `513` Stage 9 tracks, `95.15%` Swin6 coverage, `0`-collision metrics, and **honest uninitialized state banner** (proving old UI truncation is fixed and no fake tracklets appear).
3. Open **`Human Review`** (`Reappearance Reconciliation Workspace` -> `Ground Truth (Blind)` -> `Re-ID Evaluation` -> `Tracklet Queue`) to demonstrate the 4-tab operator cockpit: explain `SHADOW_MODE` / `NOT_CALIBRATED`, show `BLIND_MODE` withholding AI scores on the `513` read-only Stage 9 tracklets, and explain the 7-bucket evaluation dashboard & export controls (using a synthetic test workspace if showing populated crops/metrics live without altering `match_5a8abb57`).

---

## 21. Complete Source-to-Code & Documentation Reference Map

### Source Code Navigation (`src/` & `frontend/`)
| Layer | Core Files & Responsibilities |
|---|---|
| **CV Pipeline Stages** | [`src/exp_det_track/run.py`](src/exp_det_track/run.py) (orchestrator), [`stage_1_detect.py`](src/exp_det_track/stage_1_detect.py) .. [`stage_9_emit.py`](src/exp_det_track/stage_9_emit.py), [`stage_2b_embed.py`](src/exp_det_track/stage_2b_embed.py) |
| **Tracking & Lineage** | [`src/exp_det_track/tracker/deep_eiou.py`](src/exp_det_track/tracker/deep_eiou.py), [`boosttrack.py`](src/exp_det_track/tracker/boosttrack.py), [`neg_graph.py`](src/exp_det_track/tracker/neg_graph.py), [`postprocess/aflink.py`](src/exp_det_track/postprocess/aflink.py), [`postprocess/multicut.py`](src/exp_det_track/postprocess/multicut.py), [`postprocess/lineage.py`](src/exp_det_track/postprocess/lineage.py) |
| **Pipeline Execution & QA** | [`src/pipeline/cv_runner.py`](src/pipeline/cv_runner.py), [`worker_entry.py`](src/pipeline/worker_entry.py), [`job_config.py`](src/pipeline/job_config.py), [`profile_resolver.py`](src/pipeline/profile_resolver.py), [`model_registry.py`](src/pipeline/model_registry.py), [`feature_space.py`](src/pipeline/feature_space.py), [`evaluator.py`](src/pipeline/evaluator.py), [`context_snapshots.py`](src/pipeline/context_snapshots.py) |
| **Storage & Pre-Processing** | [`src/storage/local_store.py`](src/storage/local_store.py), [`schemas.py`](src/storage/schemas.py), [`src/preprocessing/input_analyzer.py`](src/preprocessing/input_analyzer.py), [`readiness_assessor.py`](src/preprocessing/readiness_assessor.py), [`video_inspector.py`](src/preprocessing/video_inspector.py) |
| **Evidence Extraction** | [`src/identity/evidence_contracts.py`](src/identity/evidence_contracts.py), [`evidence_provenance.py`](src/identity/evidence_provenance.py), [`evidence_access.py`](src/identity/evidence_access.py), [`tracklet_crops.py`](src/identity/tracklet_crops.py), [`contact_sheets.py`](src/identity/contact_sheets.py), [`tracklet_layer.py`](src/identity/tracklet_layer.py) |
| **Memory & Reconciliation** | [`src/identity/rolling_memory.py`](src/identity/rolling_memory.py), [`player_memory.py`](src/identity/player_memory.py), [`memory_sources.py`](src/identity/memory_sources.py), [`reference_index.py`](src/identity/reference_index.py), [`candidate_ranker.py`](src/identity/candidate_ranker.py), [`reconciliation.py`](src/identity/reconciliation.py) |
| **Review, Analytics, Contracts** | [`src/identity/contracts.py`](src/identity/contracts.py), [`human_review.py`](src/identity/human_review.py), [`roster_manager.py`](src/identity/roster_manager.py), [`player_analytics.py`](src/identity/player_analytics.py), [`workflow.py`](src/identity/workflow.py) |
| **Prompt 07 Blind GT & Evaluation** | [`src/identity/ground_truth.py`](src/identity/ground_truth.py), [`src/identity/evaluation.py`](src/identity/evaluation.py) |
| **FastAPI API Layer** | [`src/server.py`](src/server.py), [`src/api_router.py`](src/api_router.py) |
| **Frontend Workspace** | [`frontend/src/App.tsx`](frontend/src/App.tsx), [`services/api.ts`](frontend/src/services/api.ts), [`types/index.ts`](frontend/src/types/index.ts), [`pages/HumanReviewPage.tsx`](frontend/src/pages/HumanReviewPage.tsx), [`pages/AnalysisWorkspacePage.tsx`](frontend/src/pages/AnalysisWorkspacePage.tsx), [`lib/trackletState.ts`](frontend/src/lib/trackletState.ts), [`lib/reconciliationState.ts`](frontend/src/lib/reconciliationState.ts), [`lib/evaluationState.ts`](frontend/src/lib/evaluationState.ts), `components/identity/` (`Reconciliation*`, `Candidate*`, `GroundTruthAnnotationSection.tsx`, `EvaluationDashboardSection.tsx`) |
| **Key Tests** | `tests/test_ground_truth_and_evaluation.py`, `test_shadow_reconciliation.py`, `test_player_memory.py`, `test_lineage_and_integrity.py`, `test_video_evidence_sampling.py`, `test_identity_workflow.py`, `test_api_integration.py`, `test_pipeline_integration.py`, `test_local_storage.py`, `test_security_and_reliability.py`; `frontend/tests/{evaluationWorkflow,reconciliationWorkflow,trackletsWorkflow}.test.ts` |

### Key Supporting Markdown Sources Synthesized Here
- [`SPORTSALGO_IDENTITY_BASELINE_AUDIT.md`](SPORTSALGO_IDENTITY_BASELINE_AUDIT.md) — Prompt 01 baseline audit, Obs A vs Obs B night-match Parquet reconciliation, Prompts 02–07 evolution addenda.
- [`SPORTSALGO_IDENTITY_ARCHITECTURE.md`](SPORTSALGO_IDENTITY_ARCHITECTURE.md) — Prompt 02–07 identity data contracts, lineage, evidence policy, rolling/persistent memory, shadow reconciliation, workspace & evaluation contracts.
- [`PIPELINE_STATE.md`](PIPELINE_STATE.md) & [`docs/TRACKING_RESULTS_EVOLUTION_REPORT.md`](docs/TRACKING_RESULTS_EVOLUTION_REPORT.md) — Offline tracker stage internals and historical benchmark context.
- [`docs/FOUNDER_DEMO_GUIDE.md`](docs/FOUNDER_DEMO_GUIDE.md) & [`README.md`](README.md) — Local startup commands, operational guardrails, and demo steps.
- Research-phase architecture specs (`docs/reid_implementation/*`, `Video Testing (Jersey and Bibs)/Outputs/DeepEIoU_Jersey_Bibs_Run_20261111_193000/*`) — Legacy offline experiment context reconciled against current runtime code.

---

## 22. Phase 9A Frontend Operator Flow (2026-12-18)

The analyst can now run the whole semi-automated process from the browser, with no JSON editing and no backend
commands. Step-by-step instructions: `SPORTSALGO_FRONTEND_OPERATOR_GUIDE.md`. API contract:
`SPORTSALGO_FRONTEND_API_REFERENCE.md`.

| Sidebar step | Page | Backend capability used |
|---|---|---|
| 1 · Match setup | Match, roster, reference photos, input intelligence | Read-only roster GETs (D18), explicit `POST /roster/initialize`; cue-support table (jersey OCR, team and camera cues NOT_IMPLEMENTED) |
| 2 · Video processing | Automated identity workflow panel | Phase 8B workflows: start / reuse / resume, real stage status (no timer progress), retry, cancel; refresh-safe polling |
| 3 · Analysis workspace | Match identity overview | `GET /overview`: tracking, machine proposals (not authoritative), human-reviewed identities and NOT_MEASURED accuracy, kept separate |
| 4 · Human review | Group review (default), pair review, legacy roster mapping, tracklet queue | Phase 8C plan and batches, dispositions, DIFFERENT_PERSON; verified crops; media-clock seeking of the registered source video |
| 5 · Canonical identities | Identity list and timeline | Canonical timelines and metrics; bind roster, merge, split and revoke through dry-run validation, then the identical submission |
| 6 · Video outputs | RAW / PROPOSED / CANONICAL | Video registry, freshness, explicit render requests and render-job status |
| 7 · Evaluation | Blind ground truth and Re-ID evaluation | Unchanged Phase 7 services; accuracy NOT_MEASURED |

**Safety properties the UI enforces** (unit-tested in `frontend/tests/phase9aLogic.test.ts` and checked in a real
browser by `frontend/e2e/phase9a.e2e.mjs`):
- An explicit reviewer name; there is no default and nothing invents one.
- A backend plan for exactly the current selection before any commit.
- Hard conflicts cannot be overridden.
- A disconnected selection is never bridged automatically.
- One idempotency key per confirmed plan, with exact retries after a refresh.
- Partial batches are shown as resumable, not failed.
- A stale plan is discarded and needs fresh confirmation.
- Exclusion, rejection and deferral never become cannot-links.
- Displayed P-numbers come only from the backend.

## 23. Phase 9B Outputs, Analytics and Exports (2026-12-18)

Phase 9B finishes the frontend product experience before long-video testing. Definitions:
`SPORTSALGO_OUTPUT_AND_ANALYTICS_GUIDE.md`. Contract: `SPORTSALGO_FRONTEND_API_REFERENCE.md` §12. Phase 10 plan:
`SPORTSALGO_LONG_VIDEO_BENCHMARK_PLAN.md`.

| Capability | Page | Backend used |
|---|---|---|
| Identity-aware comparison player (source / RAW / PROPOSED / CANONICAL; 1–3 panes; leader/follower sync with 0.1 s tolerance; SYNCHRONISED vs UNSYNCHRONISED decided from render provenance) | 6 · Video outputs | `GET /videos` (additive provenance: `media_timing`, `source_video_sha256`, job `media_clock`); registered byte-range media only |
| Interactive appearance timelines (genuine vs synthetic; "Not observed" gaps; zoom, pan, range, click-to-seek, keyboard) | Identities, video outputs, inspector | Canonical and proposal timelines (8C) |
| Identity register and player detail workspace | 5 · Canonical identities | Pinned `canonical_identities` export |
| Tracklet identity inspector (backend reason codes only) | Under step 5 | `GET /jobs/{job}/tracklets/{trk}/inspect` (new, read-only) |
| Match analytics (denominators; hypothetical vs reviewed consolidation; gap strata; recorded stage timings) | 3 · Analysis workspace | `GET /analytics` (new, read-only) |
| Revision-pinned exports and Markdown report | Under step 6 | `GET /exports/{dataset}` (new, read-only, fingerprint per page) |
| Phase 10 run diagnostics | API and CLI | `GET /jobs/{job}/diagnostics`, `scripts/benchmark_snapshot.py` |

**Unchanged:**
- **Recognition stack:** models, thresholds, reconciliation and grouping semantics.
- **Identity transactions:** the identity transaction path.
- **Accuracy:** NOT_MEASURED.

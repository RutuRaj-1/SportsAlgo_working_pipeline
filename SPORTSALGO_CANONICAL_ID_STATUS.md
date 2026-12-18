# SportsAlgo Canonical Player Identity Backend: Status

Last updated: 2026-12-18 (Phase 9B COMPLETED: comparison player, timelines, analytics, tracklet inspector, revision-pinned exports, code splitting; Phase 9A COMPLETED; no auto-confirmation; accuracy NOT_MEASURED). Branch `semiautomated-workflow`; Phase 0 baseline `07cb9ed`.
Update this file whenever a plan task lands: task ID, commit, tests run, and result.

## Current phase

**Phase 1: complete** (`ac645b3`). **Phase 2: complete** — 2.1 (`e815d45`), 2.2 (`aa1186d`), 2.3 (`0da00f6`),
2.4 (`f7d55ab`). **Phase 3: Task 3.3 complete** (`c35179b`, implemented before 3.1 on purpose); **Task 3.1
complete** (`57e81cb`); **Phase 3C complete** (`c5f5d5f`); **Phase 3D complete** (3.2 backlog + 3.4 design).
**Phase 3 complete.** **Phase 4A (visibility diagnostic) complete.** **Phase 4.1 (D19) complete.** **Phase 4.2 (D20) complete.**
**Phase 5 (canonical identity store) complete.** **Phase 6 (identity event APIs, event-first transactions, D4/D5/D8)
complete.** **Phase 7A (first real persistent-ID video demonstration): COMPLETED** (preparation `9041adc`; completion audit
§24.8–24.15).

**Phase 9B (outputs, analytics, exports, optimisation): COMPLETED** (audit §32; guides
`SPORTSALGO_OUTPUT_AND_ANALYTICS_GUIDE.md` and `SPORTSALGO_LONG_VIDEO_BENCHMARK_PLAN.md`).
- **Comparison player:** source, RAW, PROPOSED and CANONICAL in 1–3 panes, with a leader/follower sync controller
  (0.1 s tolerance). SYNCHRONISED is claimed only from render provenance (`media_timing`, source SHA, job, frame
  count). Lifecycle and provenance are shown for every output.
- **Timelines:** interactive (genuine vs synthetic, "Not observed", zoom, pan, range, click-to-seek, keyboard),
  rendered in bounded form.
- **Identities and inspection:** an identity register and player workspace; a tracklet inspector that shows backend
  reason codes only.
- **Analytics:** match analytics with denominators, and hypothetical consolidation (Σ size−1) kept separate from
  reviewed consolidation. Gap strata come from `evaluation.GAP_BUCKET_SPECS`.
- **Exports:** ten revision-pinned export datasets (`source_fingerprint`, abort on change, no silent truncation, no
  paths or embeddings, CSV formula protection) and a Markdown report.
- **Diagnostics:** `GET /jobs/{job}/diagnostics` and `scripts/benchmark_snapshot.py`. Unrecorded values stay
  NOT_MEASURED.
- **Code splitting:** initial JS 1,046 KB → 366 KB (271 → 113 KB gzipped). Total JS grew to 1,160 KB for the new
  features.
- **Defects fixed:** a player pause/play inversion during buffering; 390 px overflow on the Analysis page;
  tooltip-only definitions; undisclosed selector truncation.
- **Browser (9B):**
  - 18/18 on real local backends;
  - every previously unverified identity operation committed on the synthetic fixture (bind, merge, refused merge,
    split, revoke, recovery, workflow retry, stale-to-re-render, restart stability);
  - real copies read-only: Night Trial 4 unchanged, and the 7A audit `902d16e7` byte-identical.
- **Browser (9A regression):** 16/16.

**Phase 9A (frontend workflow and interactive Human Review): COMPLETED** (audit §31; operator guide
`SPORTSALGO_FRONTEND_OPERATOR_GUIDE.md`).
- **Navigation:** the sidebar follows the analyst workflow. New pages: Canonical identities, Video outputs and
  Evaluation. Deep links keep match, job, run, group and identity in the URL.
- **Workflow panel:** start, reuse or resume, real stage status, retry and cancel; refresh-safe polling with no fake
  progress.
- **Overview:** machine and human coverage kept separate; NOT_MEASURED accuracy.
- **Group review workspace:**
  - queue with server paging;
  - verified crops and media-clock seeking;
  - backend plan, explicit confirmation, stable idempotency and resumable partial batches;
  - non-authoritative dispositions vs explicit DIFFERENT_PERSON.
- **Identity operations:** previewed by dry run.
- **Defects fixed:**
  - invented reviewer and annotator names (`'Analyst'`, `'Annotator_1'`) are removed;
  - a committed result is no longer cleared from the screen;
  - default-team edit before roster initialisation no longer returns 404 (D18 follow-up).
- **Verification:**
  - Browser: 16/16 scenarios on real local backends (isolated copies + controlled fixtures), 0 console errors.
  - Night Trial 4 copy: unchanged identity state.
  - Phase 7A copy: P1–P4, 8 events, 3 cannot-links and RI1 unchanged.

**Phase 8C (backend product APIs, group-level Human Review, player identity services): COMPLETED** (audit §30;
frontend contract `SPORTSALGO_FRONTEND_API_REFERENCE.md`).
- **Group review** (`src/identity/group_review.py`):
  - **Plan:** a side-effect-free review plan validated as one resulting identity. All planned events are simulated
    together, and disconnected selections are reported, never bridged.
  - **Batches:** a durable, resumable batch journal (`identity_review/batches/`). Each operation is committed
    through the Phase 6 event-first transaction service with deterministic keys, and the batch revalidates on
    unrelated changes. It is not atomic and is reported as such.
  - **Dispositions:** non-authoritative (exclude / reject / defer / reopen), kept separate from the explicit
    DIFFERENT_PERSON cannot-link.
  - **Queue:** a review queue that survives restarts, plus a dry-run `POST /identity/events/validate`.
- **Player services** (`identity_timelines.py`, `match_overview.py`):
  - canonical and proposal timelines (full extent vs genuine observations, media-clock intervals,
    TRACKLET_BOUNDARY vs NOT_OBSERVED gaps);
  - observation metrics (physical metrics explicitly unavailable) and paged image-space observations;
  - a tracklet evidence view;
  - the match dashboard (machine and canonical coverage separate);
  - video discovery (current vs historical, byte-range streaming, HEAD).
- **D18 fixed:** roster GETs are read-only, with an explicit `POST /roster/initialize`.
- **Demonstrations:**
  - On a copy of the Night Trial 4 workspace, all read and plan APIs work, with 0 files changed and no decision
    committed on real footage.
  - The controlled fixture covers §21 A–P.
  - On the 7A copy, P1–P4, the 8 events, the 3 cannot-links and RI1 are unchanged.
- **Frontend:** 19 new routes are typed in the frontend client (`frontend/src/types`, `frontend/src/services/api.ts`).

**Phase 8B (automated backend workflow and proposal video generation): COMPLETED** (audit §29).
- **Workflow.** `src/identity/workflows.py` is a persistent, match-scoped workflow (`matches/<m>/workflows/`). It
  starts from an upload or a completed CV job and chains the existing jobs: input analysis → CV → evidence → memory →
  reconciliation → grouping → proposal video.
  - It is non-blocking (a runner thread; children run in worker subprocesses) and idempotent
    (CREATED/DEDUPLICATED/RESUMED/REUSED_COMPLETED).
  - It is restart-safe and retries from the failed stage, with cancellation and `outputs_freshness`.
  - Processing completion is `READY_FOR_OPTIONAL_REVIEW`; nothing is ever VERIFIED.
- **Profiles.** RAW_TRACKING, APPEARANCE_ONLY (default, frozen fingerprints), EXPERIMENTAL_MULTICUE,
  EXPERIMENTAL_MULTICUE_HISTORICAL and ASSISTED_IDENTITY_PROCESSING, all explicit.
- **Videos.** `src/identity/video_outputs.py` provides a RAW / PROPOSED / CANONICAL registry (`video_outputs/`,
  outside Stage outputs and the pipeline manifest, so D21 holds by construction). Renders are `irv_` jobs: H.264,
  audio, atomic publication, frame-count verified, with provenance. PROPOSED labels are run-scoped `G001 | PROPOSED`
  / `REVIEW REQUIRED`, never P-numbers.
- **Real run (Night Trial 4).**
  - One API request produced a verified 3,103-frame H.264 proposal video (9 groups) in 320 s.
  - Multicue and historical profiles reproduce the Phase 8A groups exactly.
  - Duplicate, restart, failure + retry, dependency change and cancel were all exercised.
  - A 15 s fresh-video GPU CV smoke test ran end to end (189 s).
  - The Phase 7A state is unchanged on a copy.
- **Defects fixed.**
  - Extended grouping could publish a degraded run when evidence was unavailable (a Phase 8A defect).
  - Killed renders left staging directories.
  - Historical enumeration was a full scan.
- **Assets.** `yolo26m.pt` was restored from a sibling SportsAlgo folder after a checksum match with the CV job
  records. `Video_Testing_Day.mp4` is still missing.

**Phase 8A (multi-cue Re-ID intelligence and extended identity retrieval): COMPLETED** (audit §28).
- **New.** `src/identity/multicue.py` with the `relationship_features_v1` contract: appearance, temporal,
  spatial/motion, boundary, scale, camera, team and jersey cues, each with availability, reliability and missing
  reasons. It adds non-destructive tracklet quality diagnostics and bounded historical retrieval (> 30 s, ≤ 300 s,
  capped, causal-safe).
- **Opt-in.** The `MULTICUE_EXPERIMENTAL_V1` profile is opt-in through the existing grouping job and API, with two new
  read-only GETs (relationships, tracklet quality).
- **Legacy unchanged.** The appearance-only profile keeps its frozen fingerprints, run IDs and decisions (verified by
  recomputing all 6 frozen baselines).
- **Real data.** On three matches: 0 violations, deterministic; historical links selected at 33–68 s gaps.
- **No camera, team or jersey data exists**, so those cues are explicitly unavailable.
- **Accuracy:** NOT_MEASURED.

**Phase 7C (blind ground truth and frozen grouping baselines): PARTIAL PILOT EVALUATED, ANNOTATION_REQUIRED**
(audit §27.7–27.9).
- **Revision 2.** `gt_500dee8d86a2`: 26/204 labelled, 7 players, none repeated. Retrieval and grouping are
  INSUFFICIENT_GROUND_TRUTH; 0 false merges on 21 different-player pairs (5 non-trivial). An ingest idempotence defect
  was fixed (§27.10).
- **Pilot.** A 3/204-tracklet Night Trial 4 pilot (Ruturaj; exposure PHASE_7A_CANDIDATE_REVIEW) was imported,
  checked and frozen as `gt_c25dddf3e4f2` (PILOT, PARTIAL), then evaluated against the verified frozen baselines.
  Retrieval and grouping are INSUFFICIENT_GROUND_TRUTH (0 same-player pairs), so accuracy is NOT_MEASURED.
- **Reference Night.** The DEVELOPMENT blind pack is built (513 tasks).
- **Holdout.** `match_88443e23` is **rejected**: a re-encoded, frame-identical copy of the DEVELOPMENT footage. The
  holdout is NOT_AVAILABLE.

Phase 7C preparation (audit §27.1–27.6):
- **Ready.** The unassisted CONSERVATIVE and EXPLORATORY baselines for all three matches are frozen (fingerprints and
  checksums recorded before any label). The blind 204-task Night Trial 4 pack is built (no predictions anywhere).
  Ingestion, freeze and evaluation tools and failure attribution are in place.
- **Not available.** No human labels yet, so retrieval, grouping and attribution are NOT_MEASURED.
- **Holdout.** NOT_AVAILABLE: `match_88443e23` was verified as duplicate footage and rejected (§27.8);
  `match_5a8abb57` is also duplicate footage.
- **Workspace.** `%USERPROFILE%\SportsAlgo_demos\phase7c_ground_truth` (see its README).

**Phase 7B (shadow-mode automatic identity group proposals): COMPLETED** (audit §26).
- **Engine and jobs.** The `constrained_chain_assignment` 1.0.0 engine (`src/identity/grouping.py`; parameters
  UNCALIBRATED_HEURISTIC) runs as `ipg_` background jobs on the CPU lane and is served by 5 API routes. Proposals live
  in `identity_proposals/` and never write review history, canonical identities, memory or galleries.
- **Modes.** UNASSISTED needs a review-free reconciliation run. ASSISTED keeps canonical identities fixed and carries
  review issues.
- **Results.** Unassisted CONSERVATIVE on scratch copies:
  - Reference Night: 9 groups (18 of 513 tracklets);
  - Daytime: 7 groups (15 of 444);
  - Night Trial 4: 5 groups (12 of 204).

  All runs had 0 co-presence and 0 cannot-link violations and were deterministic. Most tracklets stay unresolved
  through abstention.
- **Workspace.** The assisted demonstration left all identity state unchanged; the review pack is in
  `proposal_review_pack/`.
- **Accuracy.** NOT_MEASURED: there is no FROZEN ground truth.

**D21 (render-induced identity memory invalidation): FIXED** (audit §25).
- **Cause.** Identity memory and the evidence-generation fingerprint hashed `pipeline_manifest.json` raw. The
  annotated-video route registers the MP4 there, so every render made memory STALE, which led to a new reconciliation
  run, which made the video "outdated", and re-rendering repeated the cycle.
- **Fix.** A versioned semantic fingerprint (`pipeline_manifest_identity_v1`) that excludes only the render's
  `annotated_video` / `render_overlay` entries and is conservative for everything else.
  - **Migration:** explicit, once, with reason `DEPENDENCY_SCHEMA_MIGRATION`.
  - **Writes:** the render route now writes its metadata and the manifest atomically.
  - **Provenance recorded per video:** canonical and memory revisions, overlay-map checksum, render config and output
    checksum.
- **Validated on the Phase 7A workspace with the real production route.**
  - Migration: memory `4f499764…` (STALE) → `9a67264e…` (READY), semantically identical.
  - Run `recon_344bd96e…`: the 507 candidates are identical in order and score.
  - Two real renders and a restart: memory, run and canonical revision unchanged, and the video current.
  - Both renders are byte-identical to the Phase 7A render.
- **Open review issue RI1.** trk_0786 (P3) may begin on P1's player. A context clip is in the workspace
  (`review_issues/RI1_trk_0786_start/`); no decision was changed.

Phase 7A completion (audit §24.8–24.15):
- **Decisions.** Reviewer Ruturaj answered R1–R8: 5 `SAME_PERSON`, 3 `DIFFERENT_PERSON`, 0 `UNCERTAIN`. All 8 were
  committed through `POST /identity/events` in the workspace (0 refused, 0 conflicts).
- **Identities.** Four PROVISIONAL canonical identities, P1–P4, with 9 tracklets; 195 remain unresolved; three active
  cannot-links.
  - **P1** `cid_d34b55276d17a4d1bbc1d9d1` = trk_0178 → trk_0438 → trk_0765, with genuine gaps of 27.667 s and 18.733 s.
  - P1's ID and number were unchanged when the third tracklet was added.
- **Persistence.** Restart persistence was verified twice. An idempotent retry returned `ALREADY_COMMITTED` and the
  audit stayed at 8 records. Reconciliation was refreshed through the background job, and earlier runs were kept.
- **Video.** The full 103.43 s video was rendered through the production route and transcoded to H.264 (`imageio-ffmpeg`
  0.8.2; yuv420p, faststart, source audio). It has 3,103 frames, verified frame by frame.
  - Labels were checked on rendered frames: 27/27 samples match, and the text was read by eye.
  - A renderer draw-order fix (identity labels painted last) made P2's first appearance readable: 0/368 → 368/368 frames.
- **Defect found → D21, fixed (audit §25).** Rendering rewrote `pipeline_manifest.json`, which was hashed raw as a
  memory dependency.
- **Local deliverables** (not in Git): `%USERPROFILE%\SportsAlgo_demos\phase7a_night_trial4\` contains
  `video\persistent_identity_demo.mp4`, `video\persistent_identity_highlight.mp4`, `demo_manifest.json`,
  `identity_summary.json`, `appearance_verification.csv`, `screenshots\` and `DEMO_RESULTS.md`.

Phase 7A preparation (audit §24.1–24.7):
- **Workspace.** `%USERPROFILE%\SportsAlgo_demos\phase7a_night_trial4` (outside Git and OneDrive), holding a copy of
  Night Trial 4 `match_a09ff1b0/job_d64aec91`: 204 tracklets, 507 candidates, run `recon_481f6a29feb85df6` HEALTHY.
- **Evidence.** 354/354 crops verified byte-exact against sequential decode, with bbox / det_idx / Stage 2b / media clock
  consistent; no regeneration needed.
- **Overlay map.** One verified memory snapshot per mapping plus a single-page candidate read: night 36.6 s → 6.2 s,
  Night Trial 4 3.1 s → 1.5 s, identical content.
- **Review pack.** 8 shortlisted relationships (6 with 15–20 s gaps; three possible chains) with crops, context frames
  and clips.
- **Human checkpoint.** A named reviewer answered R1–R8 (`review_pack/index.html`); see the completion notes above.
- **Encoding.** OpenCV writes only `mp4v`; H.264 now comes from `imageio-ffmpeg` (installed with approval).

Phase 6 delivered: `src/identity/identity_transactions.py` and the production identity APIs.
- **Event-first commit.** The authoritative audit append + fsync is the commit point. Projections follow in a fixed order
  (decisions/mirror/record view → canonical → memory) and record the history they include. A failure after the commit is
  reported as `projection_status=RECOVERY_REQUIRED`, never as a failed write.
- **Torn-log protection.** A lost newline is terminated safely. A torn final record blocks writes until the explicit
  quarantine (bytes preserved). Interior corruption blocks writes with no automatic repair.
- **APIs.**
  - `POST /identity/events` (link, cannot-link, assign, merge, split, revoke) with required `job_id`, idempotency key and
    reviewer, plus optional expected revision. Positive operations that would create or extend an AMBIGUOUS identity are
    refused; cannot-link is always recorded.
  - Side-effect-free `GET /canonical-identities` (paginated, state filter), `/canonical-identities/{cid}` (aliases,
    retirement, gaps, events, conflicts) and `/jobs/{j}/tracklets/{t}/canonical`.
  - `GET /identity/projection-status` and `POST /identity/recovery`.
- **Legacy `/reviews`.** Uses the same write path with the global canonical check.
- **D4 fixed** (job-scoped review records). **D8 fixed** (422 when several jobs are eligible). **D9** alias deprecated.
- **Verification.**
  - Production-API A–B–C acceptance passed.
  - Process-level crash recovery at all six boundaries (A–F): the event stays committed when the crash is after the append,
    the lag is detected, startup recovery repairs it, the retry reuses the event, and the final state equals a
    deterministic replay.
  - Real matches (scratch copies): reads are side-effect free, every tracklet is UNKNOWN, candidates are identical, and no
    events were appended.
  - Audit §23.

Phase 5 delivered: `src/identity/canonical_store.py`, persistent match-scoped canonical identities projected from the
audit log through the Phase 1 ledger.
- **Identity semantics.**
  - Anonymous PROVISIONAL identities need no roster. Growth, roster binding, restart and rebuild keep the ID and display number.
  - Merge keeps the earliest identity (aliases kept). Split and revoke are deterministic, and obsolete edges cannot rejoin. Numbers are never reused.
- **Global validation.** Transitive cannot-link, roster contradictions and exact genuine-frame co-presence give AMBIGUOUS (never auto-resolved).
- **Persistence.** Immutable checksummed revisions plus a pointer; corrupt or stale projections never read READY. Reads are side-effect free.
- **D5 (partial).** `rebuild_decisions_from_audit` plus startup repair; write ordering stays in Phase 6.
- **Read-side integration.** Candidates carry `source_`/`target_canonical_identity_id` (stored runs and ranking unchanged, never confirmed). The overlay and renderer show VERIFIED / PROVISIONAL (`P<n> (unverified)`) / AMBIGUOUS / UNKNOWN.
- **Gallery.** AMBIGUOUS members never enter the trusted gallery.
- **Verification.** The fixture A–B–C acceptance passed. On the three real matches (scratch copies) every tracklet stays UNKNOWN (no events exist), with candidates identical. Audit §22.

Phase 4.2 delivered: a verified per-job media clock (decoder-PTS timestamp index; CFR/VFR classification; explicit
`NOMINAL_FPS_UNVERIFIED` fallback) used by tracklet extents, genuine retention, memory replay, query cutoffs and gaps;
short-term window enforced on the genuine disappearance gap (inclusive 30 s); reconciliation 2.4.0. The three
matches migrated (daytime evidence reused, no crops regenerated); 0 genuine gaps > 30 s remain (daytime: 2 of the 7
removed, 5 shown to be 29.5–29.9 s on the correct clock). Audit §21.

Phase 4.1 delivered: evidence crops from one frame-accurate sequential decode pass (no seeks), `extraction_algorithm`
provenance + crop schema 1.1.0, no reuse of seek-era evidence/checkpoints/jobs. Daytime evidence regenerated
operationally: 472/472 crops verified exact (was 439/465 wrong), memory refreshed, new run `recon_ba0e1c143aacf1cd`,
old run `STALE_EVIDENCE_MANIFEST` (kept); backup at `identity_backups/pre_phase41_seek_v1`. Audit §20.

Phase 4A found: the production Swin6 candidate checkpoint's visibility head is degenerate (predicts background
everywhere) — UNSUPPORTED_BY_CHECKPOINT, no pipeline defect; the six part embeddings are near-identical (one global
descriptor). New defects: D19 (daytime evidence crops from the wrong frame — 94 % of 465) and D20 (mixed media-time
bases on VFR video). Appearance margins are small (top-1 − top-2 < 0.02 for 43–63 % of multi-candidate queries).
Audit §19.

Phase 3D delivered: the daytime (`match_9eacf882/job_b582a02f`) and Night Trial 4 (`match_a09ff1b0/job_d64aec91`)
backlog processed through the production background services (evidence, READY memory, RETROSPECTIVE runs
`recon_02ff792dbc41377d` / `recon_68bfb30049c3a10c`); legacy `match_5a8abb57` left unprocessed (no lineage, no
feature-space metadata; same footage as `match_5e40ba80`). Fixed before/while running: production `sync` bypass,
three completed-reuse validation gaps, and D17 (generation rewrote roster/knowledge and marked preprocessing stale;
already applied once to the two processed matches, documented, not hand-reverted). Cross-match gallery design in the
plan (implementation deferred to Phase 10). Audit §18.

Phase 3C delivered: reconciliation as persistent background jobs on the Task 3.1 architecture (`irj_` jobs, CPU
lane, no GPU slot). Both POST routes share one submission service → 202 (0.09–0.17 s on the real match); explicit
prerequisite codes; opt-in combined evidence → memory → reconciliation workflow; stale publication refused
(`STALE_EXECUTION`); kill/restart recovery recomputes the same run. Real match: background run IDs and full
candidate/comparison/exclusion/outcome content identical to the synchronous reference in both modes. D7 resolved,
D9 consolidated, D16 (Windows concurrent path/replace) fixed (audit §17).

Task 3.1 delivered: identity evidence generation as persistent, resumable background jobs. `POST
/identity/generate` → 202 (0.10 s on the fixture) with an `igj_` job (records in `matches/<m>/identity_jobs/`,
JobManifest + `events.jsonl`); a worker process owns the job by OS lock, waits for the match generation lock and
a host GPU slot shared with the CV runner, checkpoints evidence per tracklet and completes only after a READY
memory refresh. Kill + restart + resume reproduces the uninterrupted manifest SHA with no duplicate crops. D15
fixed (manifest timings made deterministic). Frontend client polls. Reconciliation is still synchronous (audit §16).

Task 3.3 delivered: cross-process identity storage locking (R2). `src/storage/process_lock.py` (OS lock on an open
handle: `msvcrt.locking` / `fcntl.flock`; reentrant; bounded timeout → 409) and `src/identity/identity_lock.py`
(match-scoped; order generation → `REVIEW_MEMORY_LOCK` → writer). Protected: review submission, memory
refresh/rebuild/publication, reconciliation publication (revalidated), identity generation (single-flight).
25 real multi-process tests pass on Windows; POSIX implemented but not runtime-verified. Real match: run IDs
and candidates identical to 2.4. One Uvicorn worker still required; D5 transactions still open (audit §15).

Task 2.4 delivered: `refresh_from_review_history` with UNCHANGED / DECISION_ONLY_REFRESH / FULL_REBUILD
classification (R1), a shared publish path guaranteeing identical revisions (T-2.6), and the D14 fix. Real match:
no-change refresh 1.1 s instead of a 7.0 s full rebuild, files untouched; candidates identical to 2.3 (audit §14).

Task 2.3 delivered: identity memory now projects `link_tracklets`, `cannot_link_tracklets` and `revoke` events
(job-scoped pairs, explicit conflicts and issues), and reconciliation `2.3.0` blocks cannot-linked and conflicting
pairs. Verified with fixture events in temporary stores: no real match has identity events, and on the real night
match the candidates are identical to 2.2 (audit §13).

Task 2.2 delivered: rolling-cache expiry anchored on each tracklet's last *genuine* Stage 9 observation instead
of its last evidence-crop time (R6), synthetic rows excluded, explicit fallback when unavailable, algorithm
`2.2.0`. Real match: totals unchanged (top-5 saturated), 74 candidates recovered near the window edge (genuine
gap 20–30 s), 0 co-present, 20.5 s. Accuracy still `NOT_MEASURED` (audit §12).

Task 2.1 delivered: one chronological rolling-memory sweep per reconciliation run (`ChronologicalRollingReplay`)
replacing the per-query replay that, in RETROSPECTIVE mode, only ever saw the last 30 s of the match (D1, R4).
Temporal validity now uses full tracklet-index extents; this removed 262 co-present pseudo-reappearances
found by the benchmark. Algorithm version `2.1.0` invalidates older runs (`STALE_ALGORITHM_VERSION`). Real
match (scratch copy): candidate-generating queries now span 0.7–300.8 s instead of 275.6–300.8 s;
runtime 838 s → 28.4 s. Accuracy is still `NOT_MEASURED`; candidate volume is not accuracy (audit §11).

Phase 1 delivered: canonical identity contracts with event-allocated, stable IDs and display numbers
(`contracts.py`, `identity_events.py`); a backward-compatible reader for the existing review audit; fixes for
D2, D3, D6, D10 and the newly found D13. No canonical store, no new write paths and no frontend changes
(those are Phases 5, 6 and 9). Real-match Re-ID accuracy is unchanged and still `NOT_MEASURED`.

## Headline facts

- Production identity event APIs exist (Phase 6) but **no real-match decision has been recorded** (by design: the next
  demonstration uses actual human-inspected relationships).
- Canonical identities on real data: **0** (no authoritative link/review events exist; the store represents every
  Stage 9 tracklet as UNKNOWN — 513 / 444 / 204 on the three scratch-verified matches). Reviews on real data: **0**. Roster players on any real match:
  **0**. Identity evidence + READY memory + a RETROSPECTIVE run now exist for `match_9eacf882` and `match_a09ff1b0`
  (Phase 3D). Every real match is blocked at `canonical_state = ROSTER_EMPTY`.
- Reconciliation runs, GT datasets and evaluation runs on real data: **0 / 0 / 0**. (One audit run on a
  scratch copy of `match_5e40ba80`: 838 s, 282 tracklet candidates, all from the last ~26 s of the video,
  which confirmed D1. Phase 2.1 scratch-copy run: 28.4 s, 2,371 candidates from 477 queries across the whole
  video, 0 co-present. Nothing was written to the real store.)
- `REAL_MATCH_REID_ACCURACY = NOT_MEASURED`.
- Visibility masks: 1,450 of 1,450 evidence samples are `ALL_ZERO_UNAVAILABLE` (unmasked fallback, flagged).
- Tests at Phase 0 baseline: Python 315 passed; frontend 15 passed; `tsc -b` exit 0.
- Tests after Phase 9B: Python **654 passed, 2 skipped, 0 failed (614 s; 646 + 8 new; the 2 skips are unchanged — `Video_Testing_Day.mp4` still missing)**. Frontend `npm test` 95 passed (59 + 36); `tsc -b --noEmit` clean; build OK; `oxlint` 0 errors (64 warnings). Browser: 9B 18/18, 9A 16/16; 0 JavaScript errors (one expected 409 network log for a designed refusal). `git diff --check` clean.
- Tests after Phase 9A: Python **646 passed, 2 skipped**, 0 failed (624 s; 645 + 1 new). Frontend `npm test` 59 passed (30 + 29); `tsc -b --noEmit` clean; `npm run build` OK; `oxlint` 0 errors. Browser: 16/16 scenarios, 0 console errors. The 2 Python skips are unchanged (`Video_Testing_Day.mp4` still missing). `git diff --check` clean.
- Tests after Phase 8C: Python **645 passed, 2 skipped**, 0 failed (628 + 17 new in `tests/test_group_review.py`; 793 s). The 2 skips are the same live GPU tests (`Video_Testing_Day.mp4` still missing). Frontend: `npm test` 30 passed (26 + 4 new), `tsc -b --noEmit` clean, `npm run build` OK. `git diff --check` clean.
- Tests after Phase 8B: Python **628 passed, 2 skipped**, 0 failed (613 + 15 new in `tests/test_workflows.py`; 812 s; run with `-rs`). The 2 skips are the live GPU end-to-end tests (`test_identity_workflow.py:461`, `test_pipeline_integration.py:479`). `yolo26m.pt` is restored, but `Video Testing (Yolo Versions)/Video_Testing_Day.mp4` is still missing. Frontend unchanged (not re-run). `git diff --check` clean.
- Tests after Phase 8A: Python **613 passed, 2 skipped**, 0 failed (575 s; confirmed in a second full run with `-rs`, 546 s). The 2 skips are the live GPU end-to-end tests (`TestLiveGpuIdentityE2E`, `TestLiveGpuPipelineE2E`), whose inputs `Video Testing (Yolo Versions)/Video_Testing_Day.mp4` and `…/YOLO26m/yolo26m.pt` are no longer present in the worktree. That untracked folder existed in earlier runs (both tests passed there) and was not touched by this work. Frontend unchanged (not re-run). `git diff --check` clean.
- Tests after Phase 7C revision 2 (ingest fix): Python 602 passed, 0 failed, 778 s; the existing ingest test was strengthened with a trailing-space note, and fails without the fix. Frozen predictions verified; `git diff --check` clean.
- Tests after Phase 7C evaluation step: focused `tests/test_grouping_baseline_evaluation.py` + `tests/test_identity_grouping.py` → 26 passed; frozen-prediction checksums verified; `git diff --check` clean. No production source change since `2b0c2d5`, so the full suite (602 passed there) was not re-run.
- Tests after Phase 7C: Python 602 passed (594 + 8 new), 0 failed, 822 s. A first full run was interrupted at about 99% with no result and was re-run. `git diff --check` clean. Frontend not re-run (no frontend change).
- Tests after Phase 7B: Python 594 passed (576 + 18 new), 0 failed, 773 s; `git diff --check` clean. Frontend not re-run (no frontend change).
- Tests after D21: Python 576 passed (568 + 8 new), 0 failed, run twice (827 s and 860 s). The first run printed 22 ffmpeg `moov atom not found` lines on stderr after the final summary (a fixture fake video opened at interpreter exit); the rerun printed none, and the D21 file alone and the 13 app-level files (89 passed) printed none. `git diff --check` clean. Frontend not re-run (no frontend change).
- Tests after Phase 7A completion (renderer draw order): Python 568 passed (566 + 2 new), 0 failed, 759 s; `git diff --check` clean. Frontend not re-run (no frontend change since 26 passed / `tsc -b` exit 0 at `9041adc`).
- Tests after Phase 7A (overlay snapshot): Python 566 passed (563 + 3 new), 0 failed; frontend 26 passed; `tsc -b` exit 0; `git diff --check` clean.
- Tests after Phase 6: Python 563 passed (527 + 36 new: 28 API, 8 process-level crash recovery), 0 failed; frontend 26 passed (22 + 4 new); `tsc -b` exit 0; `git diff --check` clean. Negative controls: torn-log guard disabled → 2/2 torn tests fail; deterministic event IDs + idempotency scan disabled → 5/5 idempotency/acceptance tests fail.
- Tests after Phase 5: Python 527 passed (492 + 35 new; 1 expectation updated in `test_memory_refresh.py` for the gallery gate), 0 failed; frontend 22 passed; `tsc -b` exit 0; `git diff --check` clean.
- Tests after Phase 4.2: Python 492 passed (480 + 12 new), 0 failed; frontend 22 passed; `tsc -b` exit 0;
  `git diff --check` clean.
- Tests after Phase 4.1: Python 480 passed (473 + 7 new; 1 seek-guard test replaced), 0 failed; frontend
  22 passed; `tsc -b` exit 0; `git diff --check` clean.
- Phase 4A: diagnostics only (no production code change, no new pytest); checks run: diagnostic scripts on scratch
  stores, `py_compile`, `git diff --check`. Python suite not re-run (no source change since Phase 3D's 473 passed).
- Tests after Phase 3D: Python 473 passed (468 + 5 new), 0 failed; frontend 22 passed; `tsc -b` exit 0; `git diff --check` clean.
- Tests after Phase 3C: Python 468 passed (454 + 14 new), 0 failed; frontend 22 passed (19 + 3 new); `tsc -b` exit 0; `git diff --check` clean.
- Tests after Task 3.1: Python 454 passed (439 + 15 new), 0 failed; frontend 19 passed (15 + 4 new); `tsc -b` exit 0; `git diff --check` clean.
- Tests after Task 3.3: Python 439 passed (414 + 25 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean. Negative control (lock disabled): 7 concurrency tests failed.
- Tests after Task 2.4: Python 414 passed (388 + 26 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean.
- Tests after Task 2.3: Python 388 passed (371 + 17 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean.
- Tests after Task 2.2: Python 371 passed (352 + 19 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean. A, B and C failed on the Task 2.1 code with the premature-expiry symptom.
- Tests after Phase 2.1: Python 352 passed (338 + 14 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean. A, B and D failed on the original reconciliation code; F2 failed with only the span correction disabled.
- Tests after Phase 1: Python 338 passed (315 + 23 new), 0 failed; frontend 15 passed; `tsc -b` exit 0; `git diff --check` clean. The D2, D3 and D6 regression tests failed on unmodified `07cb9ed`, and the D13 assertion failed without the import.

## Component status

| # | Component | Status | Blocking defects |
|---|---|---|---|
| 1 | Evidence Management | VERIFIED (reliability gaps) | D7 |
| 2 | Hierarchical Identity Memory | VERIFIED for Phase 2 scope (2.1–2.4); match-scoped only; cross-process writer lock (3.3) | — |
| 3 | Persistent Identity Gallery | PARTIAL (match scope only) | — |
| 4 | Candidate Generation | PARTIAL (appearance + time only) | — |
| 5 | Candidate Ranking | PARTIAL (single cue, uncalibrated) | — |
| 6 | Reappearance Reconciliation | PARTIAL (whole-video retrieval 2.1, genuine-end retention 2.2; no global consistency yet) | D7 |
| 7 | Canonical Identity Store | VERIFIED (fixtures + production API): event-sourced projection, global validation, persistence/recovery (Phase 5); production event writer and read APIs (Phase 6) | — |
| 8 | Human Review and Governance | VERIFIED (fixtures + 7A real decisions): event-first transactions, torn-log protection, crash recovery A–F, job-scoped records; group-level review plans, resumable batches, dispositions (8C) | — (reviewer identity unauthenticated) |
| 9 | GT and Re-ID Evaluation | VERIFIED (unit) / NOT MEASURABLE (real) | needs frozen GT |
| 10 | API and Orchestration | VERIFIED for local single-user use: identity events, group review, timelines, dashboard, workflows, video registry with range streaming (8B/8C); no authentication; cold dashboard and per-event projection replay latency open | — |

Disconnected research implementations to reuse: `exp_det_track/candidate_generator.py`,
`exp_det_track/multi_cue_fusion.py`, `exp_det_track/identity_reconciliation.py`
(`ComponentConflictValidator`, `TrackletReconciliationGraph`).

## Defect tracker

| ID | Severity | Summary | Phase | State |
|---|---|---|---|---|
| D1 | High | RETROSPECTIVE rolling cache holds only the last 30 s of the match | 2.1 | Fixed (Phase 2.1) |
| D2 | High | Canonical views read status keys that reconciliation never returns | 1.2 | Fixed (Phase 1) |
| D3 | Medium | Canonical views swallow errors as `NOT_RUN` | 1.3 | Fixed (Phase 1) |
| D4 | Medium | Legacy review record keyed by (match, track_id), not job | 6.3 | Fixed (Phase 6): records job-scoped; unscoped legacy records kept in their own scope |
| D5 | Medium | Multi-file review write is not transactional; decisions.json not rebuildable | 5.3, 6.1 | Resolved for the identity write path (Phase 6): event-first commit, torn-log guard, projection provenance, recovery verified at crash boundaries A–F. Projections remain independent writes (not atomic); interior log corruption needs manual inspection |
| D6 | High | GET paths rewrite roster/knowledge files and mark preprocessing stale | 1.5 (new `RosterManager.read_roster`) | Fixed (Phase 1) |
| D7 | Medium | Identity generation and reconciliation run synchronously in HTTP handlers | 3.1, 3C | Fixed (Task 3.1 + Phase 3C) |
| D8 | Low | `/reviews` falls back to the latest job | 6.3 | Fixed (Phase 6): one eligible job → inferred with warning; several → 422 `JOB_ID_REQUIRED`; required on `/identity/events` |
| D9 | Low | Duplicate reconciliation POST route | 3C, 6 | Consolidated (one submission service); alias marked deprecated in OpenAPI (Phase 6) |
| D10 | Low | Missing `Tuple` import in canonical_mapping | 1.4 | Fixed (Phase 1) |
| D13 | Medium | Candidates route raised `NameError` (HTTP 500) when memory not READY | 1 (found during D3) | Fixed (Phase 1) |
| D14 | Medium | Memory revision depended on whether a previous manifest existed (`MemoryPolicy` default 30 vs 30.0) | 2.4 | Fixed (Task 2.4) |
| D15 | Medium | Evidence manifest embedded wall-clock timings, so identical inputs never gave an identical manifest SHA | 3.1 | Fixed (Task 3.1) |
| D16 | Medium | Windows concurrency: `resolve()` returned `\\?\` paths (false path-escape) and `os.replace`/reads hit transient sharing violations | 3C | Fixed (Phase 3C) |
| D17 | Medium | Identity generation used `get_roster()`: rewrote roster/knowledge and marked preprocessing stale | 3D | Fixed (Phase 3D); already applied once to the two backlog matches (audit §18.2) |
| D18 | Low | `GET /matches/{id}/roster` calls `get_roster()` (writes on a GET) | 8C | Fixed (Phase 8C): roster/teams/players GETs use `read_roster()`; explicit `POST /roster/initialize`; file-hash regression + negative control |
| D19 | High | Evidence crops read by frame-index seek: wrong frame on VFR video (daytime: 439/465 crops, timestamps −0.8 s) | 4.1 | Fixed (Phase 4.1); daytime regenerated, 472/472 exact |
| D20 | Medium | Mixed media-time bases (frame/fps vs decoder PTS) — up to 1.5 s error on VFR video | 4.2 | Fixed (Phase 4.2); three matches migrated |
| D11 | Low | Dead `src/identity.py` shadowed by package | later cleanup (needs user approval) | Open |
| D12 | Info | Architecture doc out of date | 1 (doc) | Open |

## Phase checklist

| Phase | Title | State | Evidence |
|---|---|---|---|
| 0 | Audit and blueprint | Done | This file + audit, plan, test matrix, `CLAUDE.md` |
| 1 | Domain models and persistence contracts | Done | T-1.1–T-1.7 pass; commit `ac645b3` (pushed) |
| 2 | Hierarchical memory fixes | Done: 2.1 (`e815d45`), 2.2 (`aa1186d`), 2.3 (`0da00f6`), 2.4 (`f7d55ab`) | 2.1: 14 tests, §11; 2.2: 19, §12; 2.3: 17, §13; 2.4: 26, §14 |
| 3 | Evidence and gallery orchestration | Done: 3.3 (`c35179b`), 3.1 (`57e81cb`), 3C (`c5f5d5f`), 3.2 + 3.4 (3D) | §15–§18; 3D: 5 safety tests + operational backlog |
| 4 | Candidate generation and ranking | 4A, 4.1 (D19), 4.2 (D20) done; 4B deferred (needs GT) | audit §19–§21 |
| 5 | Canonical store and reconciliation | Done | T-5.1–T-5.9 + regressions (35 tests); audit §22 |
| 6 | Review events and APIs | Done | 28 API + 8 process-level crash tests + 4 frontend; audit §23 |
| 7A | Real-footage persistent-ID demonstration | Done (prep `9041adc`; completion: see git log) | overlay snapshot (3) + draw order (2) tests; 8 events committed; 4 identities; verified H.264 MP4; audit §24 |
| D21 | Render metadata isolated from identity dependency fingerprints | Done (see git log) | 8 tests (incl. negative control); real-route workspace validation; audit §25 |
| 7B | Shadow-mode automatic group proposals | Done (see git log) | 18 tests (incl. validator + assignment negative controls); 3-match experiments; assisted demo; audit §26 |
| 7C | Blind GT and frozen grouping baselines | Partial pilot frozen and evaluated (INSUFFICIENT_GROUND_TRUTH); ANNOTATION_REQUIRED | 8 tests; packs for Night Trial 4 (204) and Reference Night (513); audit §27 |
| 8A | Multi-cue relationships, quality diagnostics, historical retrieval | Done (see git log) | 13 tests (incl. validator negative control); 3-match × 3-variant comparison; audit §28 |
| 8B | Automated workflow and proposal videos | Done (see git log) | 15 tests (incl. crash-adoption negative control); Night Trial 4 workflow + §18 exercises; fresh-video smoke; 7A compatibility; audit §29 |
| 8C | Group-level review and product APIs | Done (see git log) | 17 tests (incl. pairwise-validation and D18 negative controls) + 4 frontend; Night Trial 4 API demo (0 files changed); §21 fixture A–P; 7A compatibility; audit §30 |
| 9B | Comparison player, timelines, analytics, inspector, exports, code splitting | Done (see git log) | 36 frontend unit tests + 18 browser scenarios + 8 backend tests; audit §32 |
| 9A | Frontend workflow and interactive review | Done (see git log) | 29 frontend unit tests + 16 browser scenarios on real backends + 1 backend test; audit §31 |
| 7 | GT and evaluation integration | Not started (annotation can start now) | — |
| 8 | End-to-end validation | Not started | — |
| 9 | Frontend integration | 9A and 9B done; next Phase 10 (long-video operational benchmarking) | — |
| 10 | Real-match performance and reliability | Not started | — |

## Human actions needed (cannot be automated)

1. **Review issue RI1 (optional):** look at the start of trk_0786 (P3, R7). At f2637 its box lies on P1's player
   (audit §24.14, §25.6; clip in `review_issues/RI1_trk_0786_start/`). Decide whether a split or revoke is needed;
   nothing was changed automatically.
2. **Phase 7C (blocking):** complete the Night Trial 4 pilot (26/204 done; label later appearances of GT_PLAYER_001–007), preferably with an unexposed reviewer,
   and label the Reference Night DEVELOPMENT pack
   (`phase7c_ground_truth\annotation_packs\blind_match_5e40ba80_job_e9f2f4b9\index.html`). Supply new, unseen footage
   for a HOLDOUT (Trial 3 turned out to be a duplicate).
3. Optional: inspect `proposal_review_pack/index.html` in the Phase 7A workspace (machine proposals; accept only via
   identity events).
4. Decide whether to remove the dead `src/identity.py` (D11).
5. Optional: restore `Video Testing (Yolo Versions)/Video_Testing_Day.mp4` (not found under the SportsAlgo folders) to
   re-enable the two live GPU end-to-end tests; `yolo26m.pt` is already restored and checksum-verified (audit §29.1).
6. Before any hosted or shared use: add authentication with per-user reviewer identity, restrict CORS, add TLS and
   keep the backend off public interfaces until then (audit §30.11). Locally, bind to `127.0.0.1`.

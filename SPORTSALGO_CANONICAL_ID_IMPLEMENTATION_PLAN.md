# SportsAlgo Canonical Player Identity Backend: Implementation Plan

Baseline: `semiautomated-workflow` @ `07cb9ed`. Findings, defect IDs (D1–D13) and risk IDs (R1–R7) are defined in
`SPORTSALGO_CANONICAL_ID_BACKEND_AUDIT.md`. Test IDs (T-x.y) are defined in `SPORTSALGO_CANONICAL_ID_TEST_MATRIX.md`.
Progress is tracked in `SPORTSALGO_CANONICAL_ID_STATUS.md`.

## Guiding decisions

1. **Extend, do not duplicate.** Evidence (Prompt 03), memory (04), shadow reconciliation (05), review UI (06),
   GT/evaluation (07) and canonical views are VERIFIED or PARTIAL and stay. No phase rebuilds them.
2. **One authoritative source.** The append-only review audit becomes the identity event log. Everything else
   (`decisions.json`, identity memory, canonical identities, overlay maps) is a rebuildable projection.
3. **A canonical identity is not a roster player.** Add a match-scoped `CanonicalIdentity` that may or may not
   be bound to a roster player. That lets 15–20 s reappearances be linked even when the roster is empty (as it
   is on every real match today).
4. **No new infrastructure.** Filesystem + atomic writes + an OS-level lock file. Revisit only with a concrete
   multi-host requirement.
5. **Humans decide.** Algorithms produce ranked, explained proposals. Only review events create VERIFIED state.
   `MatchCalibrator` stays `NOT_CALIBRATED` until Phase 7 produces measured data.

Dependency order: 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10. Phases 2 and 3 can overlap once Phase 1 lands. Phase 7's
evaluation extension depends on Phase 5 output; its GT annotation of real matches can start right away
(it is blind and independent).

---

## Phase 1: Identity domain models and persistence contracts — DONE

**Objective.** Define the canonical identity entity, the extended event schema and the allocation contract.
Fix the status and read-path defects that made the canonical views report the wrong state.

| Item | Detail |
|---|---|
| Reuse | `contracts.py` (`TrackletRef` etc.), legacy audit format from `human_review.py`, `local_store.validate_identifier/safe_resolve` |
| Changed | `contracts.py` (models), new `identity_events.py` (event schema, legacy reader, allocation ledger), `canonical_mapping.py` (D2, D3, D10), `roster_manager.py` (new `read_roster`), read paths in `canonical_mapping`, `player_analytics`, `human_review`, `workflow`, `reconciliation`, `ground_truth` (D6), `reconciliation.py` import (D13), `__init__.py` exports |
| Depends on | Nothing |

**Tasks (as implemented)**

- **1.1** `CanonicalIdentityState`, `CanonicalIdentity`, `TrackletIdentityResolution`, `allocate_canonical_identity_id`
  (in `contracts.py`); `IdentityEvent` (schema `2.0.0`), `IdentityEventType`, `parse_identity_event`,
  `read_identity_events`, `CanonicalIdentityLedger` (in `identity_events.py`). Schema 1.x audit rows are read
  unchanged; unknown event types, unsupported schema majors and an interrupted trailing line are skipped
  and reported. Nothing writes to the log yet (Phase 6).
- **1.2** D2: `_inspect_job_reconciliation_status` derives `reconciliation_status` from the real `run_health`
  (`HEALTHY→READY`, `STALE_MEMORY_REVISION→STALE_MEMORY_REVISION`, `STALE_EVIDENCE_MANIFEST` and
  `DEGRADED_MEMORY_NOT_READY→STALE`, `CORRUPT→CORRUPT`, `UNINITIALIZED→NOT_RUN`, other→`ERROR`), reads
  `last_updated` and `excluded_candidate_count`, and adds `run_health`, `staleness_status`,
  `reconciliation_error` and `reconciliation_warnings`. All existing keys are kept.
- **1.3** D3: the broad `except Exception` is gone. Conflict, missing-artifact, JSON and OS errors → `CORRUPT`;
  other `StorageError` → `ERROR`; both carry `reconciliation_error` and the run ID; their candidates are withheld.
- **1.4** D10: `Tuple` imported.
- **1.5** D6: correction to the earlier plan. `get_roster(auto_init_teams=False)` still rewrites `roster.json`
  and operator knowledge (which marks preprocessing stale), so it is not side-effect free. Added
  `RosterManager.read_roster`, which writes nothing; with no team records it returns the deterministic default
  teams in memory only. Switched read paths: canonical workspace, overlay map, player analytics, player
  associations, identity staleness, enriched tracklet listing, reconciliation candidate context and run input,
  and ground-truth roster lookups. Roster routes and identity generation keep `get_roster` (authorised writes).
- **D13** (found while testing D3, previously masked): `reconciliation.py` caught `StorageError` without importing
  it, so listing candidates while identity memory was not READY raised `NameError` (HTTP 500). Import added.

**Canonical identity stability design (corrects the earlier member-hash proposal)**

| Field | Meaning | Changes when |
|---|---|---|
| `canonical_identity_id` | `cid_` + sha256(`match_id`, allocating event ID)[:24]; immutable | Never |
| `display_player_number` | 1, 2, 3 … in event-log order of allocation; never reused | Never |
| `roster_player_id` | Optional binding; present iff `VERIFIED` (optional on `AMBIGUOUS`) | Assign / reassign / revoke events |
| `members` | Job-scoped `TrackletRef`s | Link / split / revoke events |
| `projection_revision` | Digest of the event log + roster the projection was built from | Any input change |

Allocation rules (enforced by `CanonicalIdentityLedger`, replay-deterministic and idempotent per event):
allocate on the founding event; growth and roster binding keep ID and number; merge keeps the earliest-allocated
identity and records `superseded_by_*` on the absorbed one; split keeps the source and allocates the departing
part from the split event; retire never frees an ID or number. UNKNOWN is a tracklet resolution (no identity);
persistent identities are PROVISIONAL, VERIFIED or AMBIGUOUS (AMBIGUOUS must list conflicts). Phase 5 builds
membership on top of this ledger.

**Acceptance criteria (met)**

- Real and hand-written schema-1.0.0 audit rows parse without loss; the reader does not modify the log.
- IDs and display numbers are unchanged by membership growth or roster binding, identical on replay, and merge/
  split/retire follow the rules above.
- `/identity/summary` and `/canonical-players` report `READY`, `STALE`, `STALE_MEMORY_REVISION`, `CORRUPT` and
  `NOT_RUN` correctly; no public key removed.
- GET identity routes leave `matches/<m>/roster`, `knowledge` and `preprocessing` byte- and mtime-identical.

**Tests:** T-1.1 to T-1.7, including T-1.2a–T-1.2f (stable allocation). Commit and results: see STATUS.

---

## Phase 2: Hierarchical identity memory — COMPLETE (2.1–2.4)

**Objective.** Make the rolling and persistent memory correct for completed-match (RETROSPECTIVE) use and
cheaper to refresh. Do not redesign it.

| Item | Detail |
|---|---|
| Reuse | `player_memory.PlayerIdentityMemory`, `rolling_memory.RollingAppearanceMemory`/`replay_evidence`, `memory_sources` |
| Change | `rolling_memory.py`, `reconciliation.py` (Path 1 call site), `player_memory.py` (`_decision_projection` reads Phase 1 events) |
| Depends on | Phase 1 (event reader) |
| Risks | Changing replay semantics invalidates existing run IDs. Mitigation (as built in 2.1): `RECONCILIATION_ALGORITHM_VERSION = "2.1.0"` is part of the run signature and manifest; runs without it (pre-2.1) report `STALE_ALGORITHM_VERSION` and are kept, not deleted. `RECONCILIATION_SCHEMA_VERSION` (record format) is unchanged. |

**Tasks**

- **2.1 (DONE)** Fix D1. `rolling_memory.ChronologicalRollingReplay` advances one `RollingAppearanceMemory`
  through media time; Path 1 calls `advance_to(min(as_of, query.first_seen))` once per query in
  non-decreasing order, in both modes (RETROSPECTIVE keeps review labels, CAUSAL strips them). Each evidence
  sample is applied once per run; the state equals a fresh `replay_evidence` at every cutoff (tested), and a
  decreasing cutoff rebuilds rather than returning a later state. Window, entry cap and byte budget are
  unchanged. Path 1 no longer calls `retrieve_recent_tracklets`, which re-verified the memory manifest
  (including a full video hash) for every query (R4). The public method is kept for compatibility.
  **Necessary correction found by the real-match benchmark:** temporal validity used evidence-crop times
  (≤5 crops), so 262 of 2,390 candidates paired tracklets that were on screen together. Spans now use the
  union of the crop extent and the full tracklet-index extent; co-present candidates dropped to 0.
- **2.2 (DONE)** Anchor rolling-cache expiry on the tracklet's last **genuine** observation (R6). Note:
  `tracklets_index.json` `last_timestamp_s` spans synthetic rows too, so it is *not* used as the anchor.
  `GenuineRetentionIndex` is built from Stage 9 rows with `is_synthetic is False` (frame/FPS, the index
  convention); genuine intervals whose gap is <= the window form one retention segment.
  `RetentionAnchoredRollingMemory` (subclass of `RollingAppearanceMemory`) expires an entry when
  `now - end_of_its_sample's_genuine_segment > window` (inclusive, 1e-9), evicts by the genuine observation
  known *at the current time*, and falls back to the crop-time rule (reported) when Stage 9 is unusable or a
  tracklet has no genuine rows. Crop capture times stay as provenance (`last_evidence_timestamp`). Full-extent
  overlap checks from 2.1 are unchanged (they include synthetic rows, which is conservative). Algorithm
  `2.2.0`; the run signature records `rolling_retention_anchor` and `rolling_retention_status`. The legacy path
  (`retention=None`) is unchanged, so identity-memory snapshots and revisions do not move.
- **2.3 (DONE)** Project identity events into memory (reader side). Schema-1 review rows still go through the
  unchanged `_decision_projection` (legacy records byte-identical). Schema-2 events go through
  `identity_events.project_tracklet_relations`: per job-scoped unordered pair, the active `link_tracklets` and
  `cannot_link_tracklets` events; `revoke` withdraws exactly one earlier pairwise event (same match/job, subject
  in the pair; duplicates idempotent); both kinds active = `CONFLICT` (never last-write-wins); cross-job pairs,
  unresolved tracklet refs, other matches, duplicate IDs, revokes of roster events and merge/split/assign events
  are reported in `decision_projection_issues`, not applied. Pair cannot-links join `cannot_link`
  (`constraint_type: TRACKLET_TRACKLET`); accepted links and conflicts are new collections, included in the
  revision only when present so pre-2.3 manifests stay valid. `decision_state_revision` digests the effective
  decisions independently of gallery content. Anonymous links never admit prototypes. Reconciliation `2.3.0`
  blocks `TRACKLET_CANNOT_LINK` / `TRACKLET_DECISION_CONFLICT` in both modes and annotates accepted links in
  RETROSPECTIVE only.
- **2.4 (DONE)** Incremental refresh (R1). `PlayerIdentityMemory.refresh_from_review_history` classifies each
  refresh: `UNCHANGED` (inputs current, dependencies verified, pointer/marker consistent; nothing written),
  `DECISION_ONLY_REFRESH` (only the review log changed, the previous log is a verified byte prefix — sha256 against
  the checksummed `inputs.review` — and no schema-1 row was appended; static references, confirmed prototypes,
  quarantine, replay samples and the NPZ are reused, decisions re-projected from the whole log), else
  `FULL_REBUILD` with a reason. Both writing paths publish through one `_publish` (revision, source re-check,
  atomic manifest → pointer → marker), so identical inputs give the identical revision (T-2.6).
  `refresh_player_memory` uses the classifier; `rebuild_from_review_history` stays the full reference path.
  New manifest fields `event_log_bytes` and `refresh` are outside the digest; older manifests take the full path
  when they must change. Fixed D14 (revision depended on whether a previous manifest existed). Reconciliation
  algorithm unchanged (`2.3.0`): Task 2.4 does not alter candidate semantics.

**Acceptance criteria**

- On a synthetic 10-minute fixture, a tracklet pair with an 18 s gap at minute 2 produces a
  TRACKLET_REAPPEARANCE candidate in both CAUSAL and RETROSPECTIVE modes; a 35 s gap does not reach Path 1.
- Expiring the rolling cache never changes `confirmed_prototypes` or `static_references`.
- Rebuilt memory after a restart equals the incrementally maintained memory byte-for-byte (same revision).

**Tests:** T-2.1 to T-2.7. **Completion evidence:** tests plus a re-run of the §3.1 audit probe showing
retrospective tracklet candidates distributed across the whole match, not only the final 30 s.

---

## Phase 3: Evidence and gallery integration — COMPLETE (3.3, 3.1, 3C, 3.2, 3.4)

**Objective.** Make evidence generation a tracked, resumable job. Let verified identities seed the
gallery across jobs of the same match, and later across matches.

| Item | Detail |
|---|---|
| Reuse | `workflow.run_identity_generation`, `tracklet_crops`, `reference_index`, `local_store` job records and events, `cv_runner` job model |
| Change | `api_router.py` (`/identity/generate` → enqueue), `workflow.py` (progress events, resumable per-tracklet checkpoints), `worker_entry.py` (optional chained identity generation after Stage 9, off by default), `player_memory.py` (cross-job gallery already supported; add explicit scope report) |
| Depends on | Phase 1 |
| Risks | Long job on a single GPU competes with CV jobs. Mitigation: reuse the existing single-active-job lock. Evidence content must stay byte-identical for identical inputs. |

**Tasks**

- **3.1 — DONE (Phase 3B).** Identity evidence generation runs as a persistent, resumable background job (D7,
  evidence part). `POST /identity/generate` validates cheaply, persists an `identity_generation` job
  (`matches/<m>/identity_jobs/igj_…/`: `job.json` JobManifest, `events.jsonl`, `execution.json`, `result.json`)
  and returns 202; identical requests reuse the active job, an identical completed job returns 200, a failed job
  is resumed. Polling: `GET /identity/jobs[/{id}]` (read-only). A worker process
  (`src/identity/generation_worker.py`) owns the job through an OS lock, verifies the submission fingerprint, waits
  (bounded) for the match generation lock and the host GPU slot (shared with the CV runner), runs the unchanged
  generation with work-based progress, and marks COMPLETED only after evidence, index and a READY memory refresh.
  Evidence extraction checkpoints per tracklet (fingerprinted by verified sources + policy, checksummed, crop
  hashes re-verified). Startup recovery requeues RUNNING jobs whose owner is gone (bounded) and never touches a
  job whose worker is alive. `sync: true` keeps the synchronous path for tests/internal callers. The frontend
  client polls until completion. Reconciliation is still synchronous (Phase 3C).
- **3C — DONE.** Reconciliation runs as a persistent background job on the Task 3.1 architecture (`irj_` jobs in
  `identity_jobs/`, same record/event/execution files, worker process, ownership lock and recovery; CPU dispatcher
  lane, no GPU slot). Both POST routes (`/identity/reconciliation` and the `/run` alias) call one submission service
  → 202 (identical active job reused; identical completed job with an existing run → 200). Execution job ≠
  deterministic run: the job fingerprint covers request + memory pointer revision + evidence SHA + review-log SHA +
  algorithm version; the run ID is unchanged. Structural prerequisite checks at submission (explicit 409 codes),
  full checks in the worker, publication revalidated under the writer lock (stale → `STALE_EXECUTION`). Opt-in
  `ensure_prerequisites` combined workflow: evidence-generation dependency → memory refresh → reconcile. Automatic
  Stage 9 chaining deferred (not default; would need an opt-in hook in `worker_entry`). `sync: true` keeps the
  legacy synchronous path. D7 resolved; D9 consolidated.
- **3.2 — DONE (Phase 3D).** Backlog processed through the production background services: daytime
  `match_9eacf882/job_b582a02f` and Night Trial 4 `match_a09ff1b0/job_d64aec91` now have evidence, READY memory and a
  RETROSPECTIVE reconciliation run (audit §18). `match_5a8abb57/job_6fb903d0` stays `lineage_available=false` with no
  verified feature space; it is the same footage as `match_5e40ba80` and is superseded by `job_e9f2f4b9`.
- **3.3 — DONE (implemented before 3.1, deliberately).** Cross-process file lock for identity writers (R2).
  Order changed so that background identity workers (3.1) are introduced only once filesystem writers are
  coordinated across processes. Implementation: `src/storage/process_lock.py` (`msvcrt.locking` / `fcntl.flock`
  on an open handle, reentrant per thread, bounded timeout → `StorageLockTimeoutError` = 409) and
  `src/identity/identity_lock.py` (match-scoped locks under `matches/<id>/locks/`). Lock order:
  `identity_generation_lock` → `REVIEW_MEMORY_LOCK` → `identity_writer_lock`. Protected: review submission
  (idempotency check, both audit appends, `decisions.json`, memory refresh), memory refresh/rebuild/publication,
  reconciliation run + latest-pointer publication (computed outside the lock, revalidated under it), and
  identity generation (single-flight per match). Reads take no lock. See audit §15 for residual risks.
- **3.4 — DONE (design only; implementation deferred to Phase 10).** See "Task 3.4 design: cross-match roster
  gallery" below.

#### Task 3.4 design: cross-match roster gallery (no code; deferred to Phase 10)

**Identity levels (unchanged and kept separate).**

| Level | Scope | Allocated by | Persists across matches |
|---|---|---|---|
| Detection `(job, frame, det_idx)` | one CV job | Stage 1–9 | no |
| Tracklet `trk_XXXX` | one CV job | Stage 9 | no |
| Match canonical identity `cid_…` + display number | one match | first allocating human event (`CanonicalIdentityLedger`) | **no** — never transferred, even when a later match looks identical |
| Verified roster player | registry entry, optionally bound to a `cid_` per match | a human review binding a `cid_`/tracklet to a roster player | yes (the only cross-match identity) |

**Cross-match player registry (future).** A filesystem record per verified player (`registry/players/<rpid>.json`, no
new database or service), holding stable attributes (name, optional external ID) and a list of per-match
*memberships*: `{match_id, roster_player_id, team_id, jersey_number, kit, valid_from/to, binding_event_id}`.
Jersey number, team and kit are **per-match attributes**, never identity keys: a player can change number or kit
between matches, and two matches can reuse a number. Registry writes are human-review events only (append-only,
revocable), mirroring invariant 3.

**Galleries.**
- *Match gallery* (exists): `identity_memory/<scope>/` where `scope = digest(match_id, source_video_sha256,
  feature_space)`; confirmed prototypes come only from genuine, quality-gated, roster-confirmed tracklets of that
  match; static references from that match's reference photos.
- *Optional cross-match trusted gallery* (future): read-only, derived per player from match galleries; each
  prototype keeps full provenance: `{source_match_id, source_job_id, tracklet_id, sample_id, crop_sha256,
  evidence_manifest_sha256, memory_revision, binding_event_id, feature_space}`. It never feeds the match ledger
  directly: a cross-match match is only ever a *candidate* for human review (shadow mode, `NOT_CALIBRATED`).

**Feature-space compatibility (actual fingerprint, `memory_sources.feature_space`).** A prototype may be compared
across matches only if *all* of these are equal; otherwise it is ineligible (no fallback, no re-normalisation):
- `checkpoint_sha256` (Swin6 weights; different weights = different embedding space, even with the same
  architecture) and `backend` (∈ `REID_SWIN_BACKENDS`);
- `embedding_dimension` (3072 = 6 parts × 512) and the part layout implied by the backend;
- `preprocessing`: `input_h`, `input_w`, `aspect_preserve`, `imagenet_normalized` (must be true),
  `preprocessing_version` (`stage2b_rgb_imagenet_v1`), `feature_extraction_version` (`bpbreid_parts_v1`);
- the comparison policy: vectors are L2-normalised per part in float32 (`embedding_dtype`; float16 storage is
  allowed because it is upcast before normalisation), masked cosine with the same visibility-mask semantics; when
  masks are `ALL_ZERO_UNAVAILABLE` the unmasked fallback must be flagged on both sides;
- `evidence_schema_version` compatible.
A Stage 2b artifact without `sportsalgo.feature_space` metadata (e.g. legacy `match_5a8abb57/job_6fb903d0`) has an
unverified feature space and can never contribute or be compared.

**Static references.** Cross-match reuse only for reference *photos* tied to a verified registry player, re-embedded
under the target feature space (the image is reusable; a stored embedding is reusable only under an identical
fingerprint). Team/kit references are match-scoped (kits change).

**Quarantine and revocation.** Quarantine is per match and per prototype and propagates: a prototype quarantined
or revoked in its source match is removed from every derived cross-match gallery (derivation is a projection,
rebuildable from match galleries + registry events). Revoking a registry binding removes that match's prototypes
from the player's cross-match gallery; it never rewrites the source match's ledger or review history.

**Explicitly out of scope until evaluated:** automatic cross-match identity transfer, anonymous `cid_` carry-over,
jersey-number-based linking, and any confirmation from similarity. Prerequisite: blind ground truth on at least two
matches with the same verified players (Phase 7) to measure whether cross-match appearance similarity is reliable.

**Acceptance criteria:** a client receives 202 within 1 s; progress is visible; killing the API mid-run and
restarting resumes without duplicating crops; identical inputs give an identical evidence manifest SHA.

**Tests:** T-3.1 to T-3.5. **Completion evidence:** tests plus evidence manifests for the two backlog jobs
(run by the user, since this writes real data).

---

## Phase 4: Candidate generation and ranking

**Objective.** Add spatial, motion and team evidence to candidate generation and ranking, using the existing
research implementations. Ranking stays explainable and uncalibrated.

| Item | Detail |
|---|---|
| Reuse | `exp_det_track/candidate_generator.py` (`build_tracklet_summary`, `estimate_tracklet_velocity`, co-presence gating), `exp_det_track/multi_cue_fusion.py` (`MultiCueFeatureExtractor` reliabilities), `reconciliation.compare_tracklet_evidence` |
| Change | `reconciliation.py` (call the generators, attach cue breakdown), new `src/identity/cue_features.py` (thin adapter only) |
| Depends on | Phase 2 (correct Path 1) |
| Risks | Research thresholds (`max_gap_frames=150`, `max_speed_px_per_frame=30`) were tuned for short gaps; pixel speed is camera-dependent. Mitigation: use cues as explained features and soft flags, with hard gates only for physically impossible cases (exit–entry distance / gap exceeding a configured max speed). |

**Tasks**

- **4.1** Adapter computing per-tracklet exit and entry position, velocity and image-border proximity from
  Stage 9 (genuine rows only).
- **4.2** Candidate record gains `cue_breakdown: {appearance, temporal_gap_s, exit_entry_distance_px,
  implied_speed_px_s, border_exit, border_entry, team_consistency}` and `cue_reliabilities`.
- **4.3** Hard gate `IMPOSSIBLE_MOTION` (excluded with reason); everything else is a ranked feature.
- **4.4** Ranking stays lexicographic on appearance, with documented tie-breaks. A combined score is
  displayed but labelled `UNCALIBRATED_HEURISTIC`. Any reweighting waits for Phase 7 data.

**Acceptance criteria:** every candidate carries a cue breakdown; an impossible-motion pair is excluded with
an explanation; with spatial cues disabled the ranking matches the Phase 2 output exactly.

**Tests:** T-4.1 to T-4.6.

---

## Phase 5: Reappearance reconciliation and canonical mapping — COMPLETE (audit §22)

**As built.**
- **Store.** `src/identity/canonical_store.py`: an event-sourced projection on `CanonicalIdentityLedger`, recomputed after every event from the active link / merge / roster edges. Revoke and split are applied deterministically (split suppresses crossing edges; revoking it restores them).
- **Validation.**
  - Global checks run through `ComponentConflictValidator` plus exact Stage 9 genuine-frame co-presence.
  - Persistence and publication: immutable checksummed revisions, an `active.json` pointer, and compute → revalidate-under-lock → publish.
  - Read paths are side-effect free (persisted or in-memory).
- **D5.** `rebuild_decisions_from_audit` and startup recovery. D5 is partially resolved; write ordering stays in Phase 6.
- **Integrations.** Read-side candidate references (stored runs unchanged); the overlay maps all four states; the gallery trust gate excludes AMBIGUOUS members.
- **Deviations from the text below.**
  - The revision also covers Stage 9, the media-index and source-video SHAs.
  - `display` uses `P<n>`, not the raw `cid_…`.
  - Startup does not build projections for matches that never had one.


**Objective.** Persist canonical identities as a projection of the event log, with global consistency
checks, and make all canonical views read from it.

| Item | Detail |
|---|---|
| Reuse | `exp_det_track/identity_reconciliation.ComponentConflictValidator` (and `TrackletReconciliationGraph` for structure), `canonical_mapping.compute_chronological_segment_gaps`, `resolve_overlay_identity_map` |
| Change | New `src/identity/canonical_store.py`; `canonical_mapping.py` reads from it; `human_review.py` gets `rebuild_decisions_from_audit` (D5) |
| Depends on | Phases 1 and 2 |
| Risks | Divergence between the old decisions-based view and the new store during migration. Mitigation: compute both in tests and assert equality for legacy-only event logs. |

**Tasks**

- **5.1** `CanonicalIdentityStore.rebuild(match_id)`: replay `read_identity_events` in log order through the
  Phase 1 `CanonicalIdentityLedger` (event-allocated IDs and display numbers, earliest-allocated merge
  survivor, split keeps the source). Union-find over `link_tracklets` + roster assignments determines membership
  (tracklets bound to the same roster player share a component); apply `revoke`, `merge_identities` and
  `split_identity`. Never derive IDs from membership. Validate
  each component with `ComponentConflictValidator` (cannot-link pairs, temporal overlap) and mark violations
  AMBIGUOUS with explanations. Never resolve them automatically.
- **5.2** Persist to `matches/<m>/identity_canonical/<revision>/identities.json` + `active.json` (atomic,
  checksummed). The revision is a hash of the event log digest + roster digest.
- **5.3** `rebuild_decisions_from_audit` so `decisions.json` is a verified projection; detect and repair
  divergence at startup (D5).
- **5.4** Reconciliation candidates gain `source_canonical_identity_id` / `target_canonical_identity_id`, so a
  tracklet candidate for a member of a VERIFIED identity displays the roster player while staying unconfirmed.
- **5.5** The overlay identity map reads canonical identities (PROVISIONAL shown as `ID cid_… (unverified)`,
  never as a player name).

**Acceptance criteria:** deleting `identity_canonical/` and `decisions.json` and rebuilding reproduces them
exactly, including every `canonical_identity_id` and `display_player_number`; adding a tracklet to an identity
changes neither; a transitive cannot-link (A~B, B~C, A≠C) yields AMBIGUOUS, not a merge; Stage 1–9 file hashes are
unchanged after any number of rebuilds.

**Tests:** T-5.1 to T-5.9.

---

## Phase 6: Human-review event integration and backend APIs — COMPLETE (2026-12-15, audit §23)

**As built.**
- **Event-first write path.** `src/identity/identity_transactions.py`: the authoritative audit append + fsync is the commit point. A torn final record blocks writes until the explicit quarantine. Projections are published afterwards in a fixed order (decisions/mirror/record view → canonical → memory); `projection_status` reports any that still need recovery.
- **Routes.**
  - `POST /identity/events`: required `job_id` / `idempotency_key` / `reviewer`, optional `expected_canonical_revision`. Positive operations are validated by simulating the Phase 5 projection.
  - `GET /canonical-identities[/{cid}]`, `GET /jobs/{j}/tracklets/{t}/canonical`, `GET /identity/projection-status`, `POST /identity/recovery`.
- **Legacy `/reviews`.** Runs on the same write path, adds the global canonical check, and follows the D8 policy.
- **D4.** Records are job-scoped. **D9.** The alias route is deprecated.
- **Deviations from the text below.**
  - **6.4.** `acknowledge_conflict` never overrides a hard conflict (genuine co-presence, cannot-link, roster). It acknowledges warnings only.
  - **T-6.2.** Identity-level roster assignment makes the identity VERIFIED but does not promote unconfirmed member evidence into the gallery. Admission stays per-tracklet human confirmation.
  - **D8.** `/reviews` without `job_id` returns 422 when several jobs are eligible (more than a warning).

**Objective.** Expose the new event types and canonical store safely, and harden the review write path.

| Item | Detail |
|---|---|
| Reuse | `submit_identity_decision` validation (roster, rejected-candidate, overlap), idempotency keys, `ApiError` handling in the frontend |
| Change | `human_review.py` (new actions, single-writer transaction), `api_router.py` (new routes, D8, D9), `local_store.save_review` (D4) |
| Depends on | Phase 5 |
| Risks | Breaking the current UI contract. Mitigation: additive routes; existing `POST /reviews` keeps its shape. |

**Tasks**

- **6.1** Write order: append the event to the match audit (fsync) first, as the commit point; projections
  follow. On startup, or when a projection's recorded `last_event_id` lags behind, rebuild (D5).
- **6.2** New routes:
  - `POST /matches/{m}/identity/events` (`link_tracklets`, `cannot_link_tracklets`, `assign_identity_to_roster`, `revoke`, `split_identity`), returning the new canonical revision
  - `GET /matches/{m}/canonical-identities` (paginated, state filter)
  - `GET /matches/{m}/canonical-identities/{cid}` (members, gaps, events, conflicts)
  - `GET /matches/{m}/jobs/{j}/tracklets/{tid}/canonical` (identity of one tracklet)
- **6.3** D4: key legacy review records by `(job_id, track_id)`. D8: `job_id` becomes required on new event routes and is warned on
  `/reviews` when omitted. D9: mark the alias route deprecated in its OpenAPI description.
- **6.4** `link_tracklets` requires both tracklets to have non-overlapping spans and no cannot-link, unless
  `acknowledge_conflict=true`, which is recorded.

**Acceptance criteria:** linking A→B with an 18 s gap and an empty roster creates one PROVISIONAL identity
with two members; assigning it to a roster player makes it VERIFIED; revoking the link splits it back; every
step appears in the audit log; retries with the same idempotency key are no-ops.

**Tests:** T-6.1 to T-6.10.

---

## Phase 7: Ground-truth and evaluation integration

**Objective.** Measure. Extend evaluation from candidate retrieval to canonical assignment quality, and
produce the first real-match numbers.

| Item | Detail |
|---|---|
| Reuse | `GroundTruthAnnotationService`, `ReIDEvaluationService`, gap buckets, split-leakage guard, export |
| Change | `evaluation.py` (canonical metrics), `ground_truth.py` (no change expected) |
| Depends on | Phase 5 (canonical store) for canonical metrics; annotation itself has no dependency |
| Risks | Annotation effort (513 tracklets). Mitigation: stratified sampling across the 7 gap buckets with priority on 15–20 s pairs. Evaluation must never read GT into training or thresholds of the same split. |

**Tasks**

- **7.1** Canonical metrics against FROZEN GT: pairwise precision/recall of same-identity links, false-merge
  and false-split counts, component purity, coverage, per gap bucket.
- **7.2** First real dataset: annotate `match_5e40ba80/job_e9f2f4b9` (PILOT split) and freeze it. Human work,
  tracked in STATUS.
- **7.3** Report Recall@1/5 for TRACKLET and PLAYER candidates in the 15–20 s bucket, with the all-zero visibility
  caveat attached.

**Acceptance criteria:** an evaluation run on a frozen real dataset produces `real_reid_accuracy_status =
MEASURED_ON_FROZEN_DATASET`; `INSUFFICIENT_GROUND_TRUTH` is reported rather than zero when a bucket is empty.

**Tests:** T-7.1 to T-7.5.

---

## Phase 8: End-to-end backend validation

**Objective.** Prove the whole chain on a real match copy, repeatably.

| Item | Detail |
|---|---|
| Reuse | `tests/test_end_to_end_canonical_overlay.py` pattern, the audit probe approach (scratch storage root) |
| Change | New `scripts/validate_canonical_identity_e2e.py` (scratch-root only), new `tests/test_canonical_identity_e2e.py` (synthetic) |
| Depends on | Phases 1–7 |
| Risks | Real-data runs are slow (~25 min evidence). Mitigation: reuse existing evidence in the scratch copy. |

**Tasks:** a scripted run on a scratch copy covering memory rebuild → RETROSPECTIVE and CAUSAL reconciliation →
scripted review events → canonical rebuild → overlay map → evaluation. It checks Stage 1–9 hashes before and
after, restart and rebuild equality, idempotent re-runs, and wall-clock and memory budgets.

**Acceptance criteria:** script exit 0; JSON report saved; every invariant in `CLAUDE.md` asserted.

**Tests:** T-8.1 to T-8.6.

---

## Phase 9: Frontend integration

**Objective.** Surface canonical identities and the new review actions in the existing UI.

| Item | Detail |
|---|---|
| Reuse | `CanonicalPlayerMappingSection.tsx`, `CandidateComparisonPanel.tsx`, `reconciliationState.ts`, `api.ts`, `types/index.ts` |
| Change | Those files plus new tests in `frontend/tests/` |
| Depends on | Phase 6 routes |
| Risks | Confusing tracking IDs with canonical IDs in labels. Mitigation: distinct badges (`track_0123` vs `cid_…` vs roster name) and state-gated actions. |

**Tasks:** "Link as same person" and "Not the same person" actions on TRACKLET candidates; canonical identity
list and detail with member timeline and gaps; AMBIGUOUS conflict view; revoke/split with confirm modals;
reconciliation status driven by the fixed D2 fields.

**Acceptance criteria:** `npm test` and `tsc -b` pass; a tracklet-only candidate can be linked without a
roster; a confirm action on a cannot-link pair stays disabled.

**Tests:** T-9.1 to T-9.5.

---

## Phase 10: Real-match performance and reliability

**Objective.** Improve measured accuracy and operational robustness, driven by Phase 7 numbers.

| Item | Detail |
|---|---|
| Reuse | Phase 7 evaluation, `MatchCalibrator` (fit only on DEVELOPMENT split), research audits in `scripts/probe_bpbreid/` |
| Change | Determined by measurements |
| Depends on | Phases 7 and 8 |
| Risks | Overfitting to one night match. Mitigation: HOLDOUT split from a different video; `validate_no_split_leakage`. |

**Candidate work items (prioritized by measured error):**

1. Investigate all-zero visibility masks in Stage 2b (model head vs. extraction). Requires checkpoint review;
   no checkpoint change without approval.
2. Cross-match roster gallery (design from 3.4).
3. Calibrate `MatchCalibrator` on DEVELOPMENT GT; switch the displayed score to calibrated only when reliability
   diagrams pass on HOLDOUT. Auto-confirm stays disabled.
4. Performance budgets: reconciliation for 513 tracklets in ≤60 s; review-to-projection latency ≤2 s.

**Acceptance criteria:** improvements demonstrated on a HOLDOUT frozen dataset, with before and after reports.

**Tests:** T-10.1 to T-10.4.

---

## Next task (Phase 9B DONE; next: Phase 10 long-video benchmarking)

**Phase 8A — DONE (§28). Phase 8B — DONE (§29).**
- **What 8B provides.** A match-scoped workflow (`src/identity/workflows.py`) chains input analysis → CV → evidence →
  memory → reconciliation → grouping → proposal video (`src/identity/video_outputs.py`, `irv_` jobs). It is
  persistent, idempotent and recoverable, and it reports processing completion separately from verification.

- **Phase 8C — DONE (§30).** Group-level Human Review is in place: plan, durable resumable batches through the
  event-first transaction service, dispositions, DIFFERENT_PERSON and dry-run validation. Also added: canonical and
  proposal timelines with observation metrics, the match dashboard, video discovery with byte-range streaming, the
  D18 fix and typed frontend contracts.
- **Phase 9A — DONE (§31).** Operational frontend:
  - workflow, overview, group review with plans, batches and recovery;
  - canonical identities with dry-run operations, video outputs and evaluation;
  - browser-verified on real local backends.
- **Phase 9B — DONE (§32).**
  - **Comparison player:** identity-aware, 1–3 panes, with a leader/follower sync controller. SYNCHRONISED is claimed
    only from render provenance.
  - **Timelines:** interactive appearance timelines.
  - **Canonical identities:** an identity register and player workspace.
  - **Tracklet inspector:** shows backend reason codes only.
  - **Match analytics:** hypothetical and reviewed consolidation kept separate; gap strata.
  - **Exports and report:** revision-pinned exports and a Markdown report.
  - **Diagnostics:** run diagnostics and `scripts/benchmark_snapshot.py`.
  - **Performance:** route-level code splitting.
  - **Browser-verified identity operations:** bind, merge, refused merge, split, revoke, stale-to-re-render,
    workflow retry and restart stability.
- **Phase 10 (next).** Progressive long-video operational benchmarking, per `SPORTSALGO_LONG_VIDEO_BENCHMARK_PLAN.md`:
  - checkpoints at 5, 15, 30, 45 and 90 minutes;
  - an external peak-CPU-RAM sampler;
  - no model, threshold or code changes within a series.

  Phase 10 measures operational readiness, not recognition accuracy (NOT_MEASURED). The known bottlenecks to watch:
  - proposal-run freshness re-verifies the identity-memory files on every dashboard request (§32.7);
  - rendering runs at about 2.7× real time on CPU.
- **Phase 9A original brief (for reference).** Build the frontend on `SPORTSALGO_FRONTEND_API_REFERENCE.md`, the
  implementation contract:
  - **screens:** overview, workflow progress, proposal review queue and group timeline, plan / commit / resume,
    canonical player timeline, evidence and video players (RAW / PROPOSED / CANONICAL);
  - **rules:** no auto-acceptance; the reviewer name is explicit operator input.
- **Before any hosted use.** Authentication with per-user reviewer identity, restricted CORS and TLS (§30.11).
- **Kept for later evaluation.** The frozen Phase 7B baselines (§27.3) and the ground-truth revisions
  (`gt_c25dddf3e4f2`, `gt_500dee8d86a2`). Weights stay UNCALIBRATED; real-match accuracy stays NOT_MEASURED.
- **Still open.**
  - A HOLDOUT needs new footage (§27.8).
  - RI1 (§24.14).
  - `Video_Testing_Day.mp4` is missing, so the 2 live GPU tests skip.
  - Rendering is about 2.7× real time at 1080p on CPU (§29.10), which needs attention before long videos.

**Performance follow-up (Phase 10).** `PlayerIdentityMemory._load` re-verifies about 2,900 dependency files on every candidate page (90 s for the night overlay map).

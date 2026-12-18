# CLAUDE.md — SportsAlgo football_vision_worktree

Permanent instructions for agents working in this repository. Keep this file short; detail lives in the
`SPORTSALGO_CANONICAL_ID_*.md` documents.

## Repository facts

- Working branch for identity work: `semiautomated-workflow` (main branch: `main`). Do not create branches,
  reset, clean, rebase or force-push unless the user asks.
- Python 3.11 venv: `.venv_sportsalgo/` (the `python` on PATH in Git Bash resolves to it).
- Backend: FastAPI in `src/api_router.py` + `src/server.py`. CV pipeline: `src/exp_det_track/` stages 1–9,
  launched as a subprocess by `src/pipeline/cv_runner.py` → `src/pipeline/worker_entry.py`.
- Production identity layer: the `src/identity/` package. `src/identity.py` is a legacy face-embedding module
  that is shadowed by the package and unreachable; do not extend it.
- Research identity code lives in `src/exp_det_track/` (`identity_reconciliation.py`, `candidate_generator.py`,
  `multi_cue_fusion.py`, `postprocess/identity_memory.py`, `evaluation/`, `annotation/`). Production imports a
  few helpers from it (masked cosine, exemplar peer scores, `MatchCalibrator`). Reuse these; do not fork them.
- Storage: local filesystem via `src/storage/local_store.py`, root `data/sportsalgo_local/` (override with
  `SPORTSALGO_DATA_ROOT`). Identity writers use cross-process file locks (`src/identity/identity_lock.py`);
  everything else uses in-process `threading` locks. Keep one Uvicorn worker.
- Frontend: `frontend/` (React 19, TypeScript, Vite). Identity UI lives in
  `frontend/src/components/identity/`, `frontend/src/pages/HumanReviewPage.tsx` and `AnalysisWorkspacePage.tsx`.

## Commands

- Python tests: `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` (~2.5 min).
  The Phase 1 suites are `tests/test_canonical_identity_contracts.py` and `tests/test_canonical_state_handling.py`.
- Frontend tests: `cd frontend && npm test`. Type-check: `cd frontend && npx tsc -b --noEmit`.
- Browser tests (Phase 9A): `cd frontend && E2E_OUT=<dir> E2E_FIXTURES=<fixtures.json> node e2e/phase9a.e2e.mjs` against real
  local backends on isolated copies (`vite preview` with `SPORTSALGO_API_PROXY`); see audit §31.5. Phase 9B:
  `e2e/phase9b.e2e.mjs` (ports 4191–4195, `E2E_TOOLS` = folder with `servers.sh`); see audit §32.
- Tests use temporary storage roots. Never point a test or probe at `data/sportsalgo_local/`; copy a match to a
  scratch root and set `SPORTSALGO_DATA_ROOT` instead.

## Identity invariants (non-negotiable)

1. Three identifier levels stay separate: detection `(job_id, frame_id, det_idx)`, tracklet
   (`track_XXXX` + integer `source_track_id`, job-scoped), canonical player identity. A match-scoped canonical
   identity is distinct from a verified roster identity that can persist across matches.
2. Never rewrite, renumber or delete Stage 1–9 Parquet track IDs to reduce counts. Identity association is a
   separate, traceable layer stored outside the stage artifacts. Fewer tracklets is not a quality metric.
3. Only a human review event may make an association authoritative. Never auto-confirm from cosine
   similarity. `MatchCalibrator` is `NOT_CALIBRATED`; similarity is not a probability.
4. Review history (`matches/<id>/reviews/audit_history.jsonl`) is append-only. Projections (decisions.json,
   identity memory, canonical views) must be rebuildable from it.
5. Synthetic (backfilled/interpolated) rows never enter the trusted gallery. Rolling-cache expiry never
   deletes confirmed long-term identity records.
6. All-zero Swin6 visibility masks are reported as `ALL_ZERO_UNAVAILABLE` with the unmasked fallback flagged;
   never hide this.
7. Unknown, ambiguous and cannot-link states are first-class outcomes; do not collapse them into a guess.
8. Ground-truth annotation must stay blind to predictions; evaluation reads only FROZEN datasets.
9. Canonical identity IDs are event-allocated and immutable: `canonical_identity_id` =
   `allocate_canonical_identity_id(match_id, allocating_event_id)`, and `display_player_number` is
   allocated in event-log order and never reused (`src/identity/identity_events.CanonicalIdentityLedger`).
   Never derive either from the member set; adding tracklets or binding a roster player changes neither.
   Merge keeps the earliest-allocated identity; split keeps the source identity.
10. Read paths must be side-effect free. Use `RosterManager.read_roster()` in any GET or projection code;
    `get_roster()` rewrites `roster.json` and operator knowledge (which marks preprocessing stale) and is only
    for authorised roster writes. Identity generation, ranking and reference indexing are derived work and use
    `read_roster()` (D17).
11. Identity writes (review append, `decisions.json`, memory publication, reconciliation publication) run under
    `identity_write_section(store, match_id)`. Lock order: `identity_generation_lock` → `REVIEW_MEMORY_LOCK` →
    `identity_writer_lock`; never acquire outward, never hold the writer lock across long computation or while
    waiting on another process. Compute outside, revalidate inputs under the lock, then publish. Never delete
    lock files. Locks do not replace source checksums or make multi-file writes transactional (D5).
12. Identity evidence generation runs as a background job (`src/identity/generation_jobs.py`, worker
    `generation_worker.py`); records live in `matches/<m>/identity_jobs/`, never in `jobs/`. Only the worker that
    holds the job ownership lock writes a running job's record. GPU work takes the host `locks/gpu_worker.lock`
    (shared with the CV runner). Evidence checkpoints are reused only after checksum, fingerprint and crop-hash
    verification. API tests that need the legacy synchronous body pass `"sync": true`.
13. Reconciliation also runs as a background job (`src/identity/reconciliation_jobs.py`, `irj_` prefix, same store,
    worker and recovery; CPU lane, no GPU slot). A job is an execution; the `recon_…` run ID is the deterministic
    result and must not change. Progress callbacks are report-only. Both reconciliation POST routes go through
    `reconciliation_jobs.submit`; never add a route that runs reconciliation in-request without `sync`.
14. Never use OpenCV frame-index seeking (`CAP_PROP_POS_FRAMES`) for frame-exact work: on variable-frame-rate video it
    returns another frame while reporting the requested index (D19). Decode sequentially
    (`tracklet_crops.iter_requested_frames`); evidence manifests record `extraction_algorithm`.
15. Media time comes only from `media_clock.resolve_media_clock` (frame id -> seconds; verified decoder-PTS index or an
    explicitly flagged `NOMINAL_FPS_UNVERIFIED` clock). Never compute `frame / fps` or mix it with decoder timestamps
    in identity code. The short-term window applies to the genuine gap (query first genuine − target last genuine). The production Swin6
    checkpoint has no usable part visibility (audit §19): keep `ALL_ZERO_UNAVAILABLE` + flagged unmasked fallback.
16. Canonical identities come only from `canonical_store` (a projection of the audit log via `CanonicalIdentityLedger`;
    `matches/<m>/identity_canonical/`). Conflicts (cannot-link, two roster players, rejection, genuine-frame co-presence)
    make an identity AMBIGUOUS and are never auto-resolved or cleared by acknowledgement; AMBIGUOUS members never enter the
    trusted gallery. `decisions.json` is derived (`rebuild_decisions_from_audit`). Reads use `current()`/`canonical_lookup`
    and never publish; candidate canonical references are display-only and never confirm.
17. Identity decisions are written event-first through `src/identity/identity_transactions.py` only (`POST /identity/events`,
    legacy `POST /reviews` → `submit_identity_decision`): the fsynced append of one complete record to the match audit is the
    commit point; projections (decisions/mirror/record view → canonical → memory) follow and a failure there is reported as
    `projection_status=RECOVERY_REQUIRED`, never as an uncommitted write. Never append to the audit any other way, never append
    after a torn final record (blocked until the explicit `quarantine_torn_audit_tail`), and never truncate or rewrite it
    otherwise. New mutations require an explicit `job_id` and an idempotency key (event ID = hash of match + key).
18. Group-level review (`src/identity/group_review.py`) commits only through `submit_identity_event`, one event per
    operation with deterministic keys. Batches are durable and resumable, not atomic, and must never be described as
    atomic or revoked silently. A plan validates the whole resulting component and never invents bridging links.
    Dispositions (exclude, reject, defer) are non-authoritative and never become cannot-links; DIFFERENT_PERSON is an
    explicit `cannot_link_tracklets` event. Roster GETs use `read_roster()` (D18). The frontend contract is
    `SPORTSALGO_FRONTEND_API_REFERENCE.md`. The frontend never invents a reviewer or annotator name, never commits
    without a current backend plan and explicit confirmation, and retries a submission only with its identical request.
19. Analytics, the tracklet inspector, exports and run diagnostics (`src/identity/match_analytics.py`) are read-only
    aggregations in one read snapshot. Multi-page exports carry `provenance.source_fingerprint`; clients abort when it
    or `total` changes and never truncate silently. Exports withhold filesystem paths and never read embeddings.
    Potential machine consolidation (Σ group size − 1) is hypothetical; neither it nor any group or identity count is
    a player count or accuracy. The comparison player claims SYNCHRONISED only from render provenance
    (`media_timing`, source SHA, job, frame count); unmeasured resources stay NOT_MEASURED.

## Working rules

- Preserve uncommitted user changes (currently `README.md`, `DEPLOYMENT.md`). Stage files explicitly by path;
  never `git add .` or `git add -A`.
- Do not change model checkpoints, the detection/tracking pipeline behaviour, or existing API response
  shapes without an explicit task. Add fields; do not rename or remove them.
- Do not add infrastructure (databases, queues, services) without a documented requirement the filesystem
  store cannot meet.
- Report test results only from commands actually run. Mark unmeasured accuracy as `NOT_MEASURED`.
- Before identity work, read `SPORTSALGO_CANONICAL_ID_STATUS.md` (current state) and
  `SPORTSALGO_CANONICAL_ID_IMPLEMENTATION_PLAN.md` (next task). Update STATUS when a phase task lands.

# SportsAlgo Canonical Player Identity Backend: Phase 0 Audit

| Field | Value |
|---|---|
| Audit date | 2026-12-14 |
| Branch | `semiautomated-workflow` |
| HEAD | `07cb9ed6a199d8a11fa969ed2aca847391d1f516` ("fix: integrate persistent canonical player identity end to end") |
| Relation to `main` | 13 commits ahead of `main` (`8a1ff8f`) |
| Uncommitted user changes at start | `M README.md`, `?? DEPLOYMENT.md` (preserved, untouched) |
| Source code modified by this audit | None |
| Companion documents | `SPORTSALGO_CANONICAL_ID_IMPLEMENTATION_PLAN.md`, `SPORTSALGO_CANONICAL_ID_TEST_MATRIX.md`, `SPORTSALGO_CANONICAL_ID_STATUS.md`, `CLAUDE.md` |

Method: Git history inspection, source reading, full Python and frontend test runs, a read-only inventory of
`data/sportsalgo_local/`, and service probes. Every probe that could write ran against a copy of
`match_5e40ba80` in a scratch storage root (`SPORTSALGO_DATA_ROOT` override). Nothing under
`data/sportsalgo_local/` was written; a post-test check found no files modified there.

Status vocabulary used throughout all four documents:

| Label | Meaning |
|---|---|
| **VERIFIED** | Implemented, integrated in the production path, covered by passing tests, behaviour confirmed |
| **DISCONNECTED** | Implemented and tested, but not called by the production path |
| **PARTIAL** | In the production path, but missing required behaviour |
| **MISSING** | No implementation |
| **BROKEN** | Implemented, but produces wrong results in a reachable case |
| **NOT MEASURABLE** | Cannot be assessed on real data because prerequisites do not exist |

---

## 1. Repository and Git state

- Branch `semiautomated-workflow`, HEAD `07cb9ed`. Working tree: `README.md` modified (62+/8−) and
  `DEPLOYMENT.md` untracked, both user-owned.
- `CLAUDE.md` did not exist; this audit creates it.
- Python 3.11.9 in `.venv_sportsalgo/`. Frontend: React 19, TypeScript, Vite, Node test runner.

### 1.1 Test results (executed during this audit)

| Suite | Command | Result |
|---|---|---|
| Python | `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` | **315 passed, 0 failed, 0 skipped**, 20 deprecation warnings, 149 s |
| Frontend unit | `cd frontend && npm test` | **15 passed, 0 failed** (3 files) |
| Frontend types | `cd frontend && npx tsc -b --noEmit` | **exit 0**, no errors |

The Python suite includes one live-GPU test (`TestLiveGpuIdentityE2E`), which ran and passed on this machine.
`tests/validation/` was excluded; it contains only a stale `__pycache__/` directory.

---

## 2. Historical work verification

All commits named in the brief exist and are ancestors of HEAD. History contains more identity work than
the brief listed.

| Prompt | Commit | Date | Reported | Verified in source |
|---|---|---|---|---|
| 01 Baseline audit | `a5fa78f` (+ `SPORTSALGO_IDENTITY_BASELINE_AUDIT.md` in `929f212`) | 2026-12-08 | Audit | Present. `a5fa78f` itself is a workflow/security commit; the audit doc landed in `929f212`. |
| 02 Lineage and review workflow | `929f212` | 2026-12-09 | Lineage, contracts | `postprocess/lineage.py`, `identity/contracts.py`, Stage 5/6 sidecars, `UNIQUE(track_id, frame_id)` gates. VERIFIED. |
| 03 Snapshots and evidence | `1b717b1` | 2026-12-09 | Evidence APIs | `context_snapshots.py`, `tracklet_crops.py`, `evidence_*.py`, evidence routes. VERIFIED. |
| 04 Hierarchical memory | `abca460` | 2026-12-09 | Design | **Implemented, not only designed**: `player_memory.py`, `rolling_memory.py`, `memory_sources.py`, diagnostics routes. |
| 05 Long-gap reconciliation | `38c03cf` | 2026-12-09 | Unknown | **Implemented** as shadow mode: `reconciliation.py` (1,958 lines), 4 routes. |
| 06 Review workspace | `a0b72ec` | 2026-12-09 | Unknown | **Implemented**: frontend reconciliation workspace (4 components) + `tracklet_id` filter on evidence route. |
| 07 Ground truth and evaluation | `36601b5` | 2026-12-09 | Framework | `ground_truth.py`, `evaluation.py`, 16 routes, 2 UI tabs. VERIFIED by tests; never run on real data. |
| (unlisted) Overlay export | `1c3986d` | 2026-12-09 | — | `render_overlay.py` + worker overlay step. |
| (unlisted) Canonical mapping | `b587698`, `3382a2c`, `07cb9ed` | 2026-12-09 | — | `canonical_mapping.py` (941 lines), canonical/summary/association routes, `CanonicalPlayerMappingSection.tsx`, identity-aware overlay. |

`SPORTSALGO_IDENTITY_ARCHITECTURE.md` documents Prompts 02–07. Its header says Prompt 07 "remains planned",
which is out of date, and it does not cover the canonical mapping commits.

### 2.1 Historical findings re-checked

| Brief finding | Current evidence | Still true? |
|---|---|---|
| API max association gap ~240 frames | `job_config.py:60,73,77`: `max_age`, `aflink_gap`, `backfill_max_gap_frames` capped at `le=240`. `config.py:831` "240 P2 wall". | Yes. 240 f = 8 s at 30 FPS. |
| Online `max_age` ~20 frames | `config.py:214` `TRACKER_MAX_AGE=20` | Yes |
| AFLink gap ~60 frames | `config.py:457` `AFLINK_MAX_GAP_FRAMES=60` | Yes |
| Target 15–20 s reappearance | Tracking cannot bridge it; only the identity layer can. The rolling window defaults to 30 s and the persistent gallery has no time limit. | Yes (design target) |
| Research `IdentityMemoryBank` not in production | `postprocess/identity_memory.py` is still research. Production uses its own `PlayerIdentityMemory` and imports only `exemplar_peer_scores` and constants from it. | Superseded: a production memory now exists |
| Visibility masks all zero | `match_5e40ba80/job_e9f2f4b9`: **1,450 of 1,450** evidence samples `ALL_ZERO_UNAVAILABLE`; tracklet `mean_part_visibility` = `[0,0,0,0,0,0]`. The unmasked fallback is flagged. | Yes |
| Night match 513 Stage 9 tracklets | `match_5a8abb57/job_6fb903d0`, `match_5e40ba80/job_e9f2f4b9`, `match_88443e23/job_66c2fc24`: 513 each | Yes |
| Evidence unavailable, reconciliation uninitialized, 0 evaluation runs | `match_5a8abb57/job_6fb903d0`: no tracklet index, evidence or lineage (legacy job). `5e40ba80` and `88443e23`: evidence READY. **No match has ever had a reconciliation run, GT dataset or evaluation run.** | Partly. Evidence now exists for 2 matches. Reconciliation and evaluation are still uninitialized everywhere. |
| Re-ID accuracy not measured | No frozen GT dataset or evaluation run exists | Yes: `NOT_MEASURED` |

---

## 3. Real-data inventory (`data/sportsalgo_local/`, read-only)

| Match | Name | CV job | Stage 9 | Lineage | Tracklet index | Evidence | Identity memory | Roster players | Reviews | Recon runs | GT / eval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `match_5a8abb57` | Night Jersey Video Analysis Trial | `job_6fb903d0` | yes | **no** (pre-Prompt-02) | no | no | none | **0** | 0 | 0 | 0 / 0 |
| `match_5e40ba80` | Night Jersey Trial 2 | `job_e9f2f4b9` | yes | yes | 513 | READY (489 tracklets; 24 `NO_ELIGIBLE_OBSERVATIONS`; 1,450 crops) | READY: 0 confirmed, 0 static, 1,474 quarantined | **0** | 0 | 0 | 0 / 0 |
| `match_88443e23` | Night Jersey Video Analysis Trial 3 | `job_66c2fc24` | yes | yes | 513 | READY (same profile) | READY: same profile | **0** | 0 | 0 | 0 / 0 |
| `match_9eacf882` | New_Test_Video | `job_b582a02f` | yes | yes | no | no | none | no roster | 0 | 0 | 0 / 0 |
| `match_a09ff1b0` | Night Jersey Video Analysis Trial 4 | `job_d64aec91` | yes | yes | no | no | none | **0** | 0 | 0 | 0 / 0 |

All matches are tagged `Standard Jerseys`. Quarantine reasons on `5e40ba80`: `UNVERIFIED_ASSOCIATION` ×1,450
(no reviews exist) and `NO_ELIGIBLE_OBSERVATIONS` ×24. Evidence sampling on that job took 804 s plus 701 s of
extraction (~25 min).

**Consequence:** the canonical identity pipeline has never produced a single canonical association on real
data. Every real match is blocked at `ROSTER_EMPTY` (`canonical_state`), and no human review has ever been
recorded.

### 3.1 Live probe on a scratch copy of `match_5e40ba80`

The whole match directory (1.4 GB) was copied to a scratch storage root. Probe scripts and output are in the
session scratchpad, not in the repository. This is the **first reconciliation run ever executed on real data**.

| Step | Result |
|---|---|
| Memory summary | `READY`; 0 confirmed prototypes, 0 static refs, 1,474 quarantined, 67 rolling-cache entries |
| Reconciliation status before | `initialized: false`, `run_health: UNINITIALIZED` |
| Canonical summary before | `canonical_state: ROSTER_EMPTY`, 513 tracklets, 0 canonical players |
| RETROSPECTIVE run (defaults: window 30 s, top-K 5) | **838 s** wall-clock; 513 inspected, 489 eligible; 32,763 recent-tracklet examinations |
| Candidates | 282, all `TRACKLET_REAPPEARANCE_CANDIDATE`; 0 player candidates (no roster); 86 of 282 flagged ambiguous; similarity 0.398–0.983 |
| Outcomes per tracklet | 58 with candidates, 431 `UNRESOLVED_IDENTITY`, 24 `INELIGIBLE_EVIDENCE` |
| Exclusions | `NEGATIVE_TEMPORAL_GAP` 29,882; `TEMPORAL_OVERLAP_CONFLICT` 1,099; `NO_COMPATIBLE_VALID_EMBEDDINGS` 24 |
| Gap distribution of candidates | 0–2 s: 90; 2–5 s: 71; 5–10 s: 60; 10–15 s: 35; **15–20 s: 19**; 20–30 s: 7 |
| **D1 evidence** | All 58 source tracklets with candidates start between **275.6 s and 300.8 s** of a 301.6 s video. No tracklet starting before 275 s received any tracklet candidate. |
| Status after | `run_health: HEALTHY`, 282 candidates; canonical summary shows 58 awaiting review |
| Idempotent re-run | `idempotent_reuse: true`, 5.7 s |
| Side effects of "read" calls | Status/summary calls rewrote `roster.json`, `operator_knowledge.json` and preprocessing state in the copy (D6) |

Interpretation: the engine works end to end mechanically, but in RETROSPECTIVE mode it covers only the last
~26 s of this match. The 838 s runtime (R4) makes it unsuitable as a synchronous HTTP call (D7). Accuracy of the
282 candidates is unknown: there is no ground truth.

---

## 4. Current identity architecture (as built)

```
Stage 1–9 (subprocess worker)        →  stage_9_final.parquet, stage_2b_embeddings.parquet, stage_5/6_lineage.json
  └─ worker end: render annotated_overlay.mp4 with resolve_overlay_identity_map (no tracklet index yet → all UNKNOWN)

POST /identity/generate (synchronous, in-process lock)
  └─ workflow.run_identity_generation
       ├─ tracklet_layer   → identity/tracklets_index.json (513 TrackletRefs, embedding provenance)
       ├─ tracklet_crops   → identity/evidence_samples/manifest.json (≤5 quality-gated crops/tracklet, Stage 2b keys)
       ├─ contact_sheets   → identity/tracklet_contact_sheets/
       ├─ candidate_ranker → identity/player_candidates/ (static roster-reference candidates)
       └─ refresh_player_memory → matches/<m>/identity_memory/<scope>/manifest.json + gallery .npz

POST /reviews → human_review.submit_identity_decision
  ├─ reviews/<rev>.json (legacy, 1 active per (match, track_id))
  ├─ reviews/audit_history.jsonl + job identity/review_results/audit_history.jsonl (append-only)
  ├─ identity/review_results/decisions.json (projection, overwritten)
  └─ refresh_player_memory (full rebuild from audit)

POST /identity/reconciliation (synchronous) → ShadowReconciliationService
  ├─ Path 2: tracklet → roster player (confirmed prototypes + static refs, no time limit)
  ├─ Path 1: tracklet → recent tracklet (rolling cache, ≤30 s window)
  └─ matches/<m>/identity_reconciliation/runs/<run_id>/ (+ latest_by_job pointer)

GET /canonical-players, /identity/summary, /tracklet-associations … → canonical_mapping (computed per request
from roster + decisions.json + latest run; nothing persisted)

GT: matches/<m>/evaluation/ground_truth/datasets/… ; Eval: evaluation over a HEALTHY reconciliation run
```

Identifier levels in practice:

| Level | Implementation | Status |
|---|---|---|
| Detection `(job_id, frame_id, det_idx)` | `contracts.DetectionRef`; evidence samples keep `(frame_id, src_det_idx)` Stage 2b keys | VERIFIED |
| Tracklet | `track_XXXX` + `source_track_id`, job-scoped; Stage 5/6 lineage sidecars | VERIFIED |
| Match-scoped canonical identity | **None.** `canonical_player_id` is the roster `player_id`. No entity exists for "same unknown person across tracklets". | MISSING |
| Verified roster identity across matches | Roster and galleries are per match (`matches/<m>/roster`, `matches/<m>/identity_memory`). No cross-match player registry. | MISSING |

---

## 5. Component assessment against the target architecture

| # | Component | Status | Evidence | Gaps |
|---|---|---|---|---|
| 1 | Evidence Management Service | **VERIFIED** (with reliability gaps) | `tracklet_crops.py`, `evidence_*.py`, routes; 12 tests; real evidence on 2 matches | Manual trigger only; ~25 min synchronous HTTP call; 3 of 4 lineage-capable jobs never processed |
| 2 | Hierarchical Identity Memory | **PARTIAL** | `player_memory.py`, `rolling_memory.py`; 10 + 36 tests; READY on 2 real matches | Gallery empty on real data; full rebuild per review; RETROSPECTIVE replay defect (D1); window anchored on sample, not tracklet, timestamps (R6) |
| 3 | Persistent Identity Gallery | **PARTIAL** | Match-scoped confirmed prototypes (≤5/player) and static refs in content-addressed NPZ | No cross-match roster gallery; 0 static references on any real match |
| 4 | Candidate Generation | **PARTIAL** | Two paths in `reconciliation.py` | Appearance and time only; no spatial, motion, team or jersey gating; research `CandidateGenerator` (velocity, co-presence) is DISCONNECTED |
| 5 | Candidate Ranking | **PARTIAL** | Median-of-max cosine, deterministic ties, ambiguity margin 0.04, reasons, warnings, exclusions | Single-cue score; uncalibrated; research `MultiCueFeatureExtractor` is DISCONNECTED |
| 6 | Reappearance Reconciliation Engine | **PARTIAL / BROKEN (D1)** | Shadow runs, idempotent run IDs, staleness detection; 5 + 13 tests | Never run on real data before this audit; retrospective tracklet path limited to the last 30 s (D1); no transitive or global consistency (research `TrackletReconciliationGraph` and `ComponentConflictValidator` DISCONNECTED) |
| 7 | Canonical Player Identity Store | **PARTIAL** | `canonical_mapping.py` computes views per request; overlay revision digest | No persisted canonical entity; canonical = roster ID only; status contract bug (D2); exceptions swallowed (D3) |
| 8 | Human Review and Governance | **PARTIAL** | Append-only audit, idempotency keys, overlap guard, reassign, cannot-link from rejects | No tracklet↔tracklet "same person" or "different person" actions; no revoke; multi-file non-atomic writes (D5); legacy store collides across jobs (D4); in-process locks only |
| 9 | GT and Re-ID Evaluation | **VERIFIED (unit) / NOT MEASURABLE (real)** | `ground_truth.py`, `evaluation.py`; 5 + 4 tests; blind-leak guard | 0 datasets and 0 runs on real data; evaluates reconciliation candidates only, not human-confirmed canonical assignments; frame-level metrics `NOT_MEASURED` |
| 10 | API and Workflow Orchestration | **PARTIAL** | 51 of the 90 routes in `api_router.py` are identity, roster, review, GT or evaluation routes | Long synchronous handlers; duplicate routes; GET mutates roster (D6); worker never chains identity steps |

### 5.1 Behavioural requirements

| Requirement | Status | Notes |
|---|---|---|
| 20–30 s media-time rolling memory | PARTIAL | Exists (default 30 s, 256 entries, 1 MiB); RETROSPECTIVE defect D1 |
| Persistent confirmed gallery beyond the window | VERIFIED (match scope) | Path 2 has no time limit; empty on real data |
| Reappearance after 15–20 s | PARTIAL / NOT MEASURABLE | CAUSAL path covers ≤30 s. Never measured: no GT. |
| Evidence-quality filtering | VERIFIED | Height ≥96 px, conf ≥0.35, Laplacian ≥50, Stage 2b key join, finite non-zero vectors |
| Compatible model and preprocessing provenance | VERIFIED | Feature-space scope hash (checkpoint, dims, preprocessing versions, video SHA) |
| Explicit unavailable visibility | VERIFIED | `ALL_ZERO_UNAVAILABLE` + `used_unmasked_fallback` + warnings |
| Explainable candidate rankings | VERIFIED | Inclusion reasons, per-prototype comparisons, exclusions file |
| Unknown and ambiguous states | PARTIAL | UNKNOWN/DEFERRED lifecycle and ambiguity flag exist; no AMBIGUOUS canonical state and no "unknown person #k" identity |
| Cannot-link constraints | PARTIAL | Tracklet↔player only, from rejects. No tracklet↔tracklet. Co-presence is enforced per job at review time, not transitively. |
| No destructive tracklet rewriting | VERIFIED | Identity never writes Stage 1–9 Parquet |
| Immutable review history | VERIFIED (append) / PARTIAL (atomicity) | Append + fsync; see D5 |
| Idempotent reconciliation | VERIFIED | Deterministic `run_id` over memory revision, evidence SHA and config |
| Human confirmation before authority | VERIFIED | Only `POST /reviews` calls `submit_identity_decision`; no `auto_confirm_enabled=True` anywhere |
| Rebuildable memory projections | VERIFIED (memory) / PARTIAL (decisions) | Memory rebuilds from audit; `decisions.json` has no rebuild path |
| Independent GT evaluation | VERIFIED (design) / NOT MEASURABLE | |
| Synthetic rows excluded from gallery | VERIFIED | `tracklet_crops.py:101`, `memory_sources.py:96–103` |
| Cache expiry never deletes confirmed records | VERIFIED | Rolling cache holds references; gallery lives in a separate NPZ |
| No auto-confirm from cosine | VERIFIED | |

---

## 6. Defects

| ID | Severity | Location | Defect | Failure scenario |
|---|---|---|---|---|
| D1 | High | `reconciliation.py:1218` → `rolling_memory.replay_evidence` | In RETROSPECTIVE mode with no `as_of_timestamp`, the recent-tracklet cache is replayed to the end of the match, so it holds only tracklets seen in the final 30 s. Every query is compared against those. Measured (§3.1): on the 301.6 s night match, every one of the 58 tracklets that got a candidate starts after 275 s; 29,882 comparisons were discarded as `NEGATIVE_TEMPORAL_GAP`. A real 18 s reappearance at minute 2 cannot be proposed in RETROSPECTIVE mode. **Fixed 2026-12-15 (Phase 2.1, §11).** |
| D2 | High | `canonical_mapping.py:264–271` | Reads `reconciliation_status`, `created_at`/`updated_at` and `exclusion_count`, which `get_reconciliation_status` never returns (it returns `run_health`, `staleness_status`, `last_updated`, `excluded_candidate_count`). | A STALE or `STALE_MEMORY_REVISION` run shows `reconciliation_status: "READY"`, `last_reconciliation_at: null`, `exclusion_count: 0` in `/identity/summary` and the canonical workspace. |
| D3 | Medium | `canonical_mapping.py:274` | `except Exception` returns `NOT_RUN`. | A CORRUPT run (which makes `get_reconciliation_candidates` raise) shows as "never run" instead of corrupt. |
| D4 | Medium | `local_store.save_review` | Keeps one active legacy record per `(match_id, track_id)` with no `job_id`. | Reviewing track 12 in job A, then track 12 in job B, archives A's legacy record. The audit log stays correct; legacy `/reviews` consumers see the wrong state. |
| D5 | Medium | `human_review.submit_identity_decision:398–467` | Four sequential writes (legacy JSON, match audit, job audit, decisions.json) with no transaction or recovery path. `decisions.json` cannot be rebuilt from the audit. | A crash between the match-audit append and the `decisions.json` write leaves memory (rebuilt from audit) and canonical views (read from decisions.json) disagreeing permanently. |
| D6 | High | `RosterManager.get_roster(auto_init_teams=True)` → `_sync_manifest_and_knowledge` → `local_store.save_operator_knowledge` → `_mark_preprocessing_stale_unlocked` | Read paths (canonical workspace, `/identity/summary`, reconciliation, overlay map) rewrite `roster.json` and `operator_knowledge.json`, and **mark the match's input analysis stale**. Observed on the scratch copy: `roster/roster.json`, `knowledge/operator_knowledge.json`, `preprocessing/latest.json` and `preprocessing/runs/ana_170f840f9f/input_analysis.json` were all rewritten by status calls. | Opening the identity page invalidates preprocessing readiness; concurrent GET plus roster edit can race. |
| D7 | Medium | `api_router.py:1988`, `:2152` | Identity generation (~25 min on 513 tracklets) and reconciliation run synchronously inside HTTP handlers, with `threading.Lock` only. | Client or proxy timeouts; a second API process bypasses the lock; no progress or resumability.  **Resolved: generation (Task 3.1, §16) and reconciliation (Phase 3C, §17) run as background jobs.** |
| D8 | Low | `POST /reviews` | When `job_id` is omitted, falls back to the latest CV job. | A stale UI submits a review against a newer job than the one the reviewer saw. |
| D9 | Low | `api_router.py:2648` | `/identity/reconciliation/run` duplicates `/identity/reconciliation`. | Contract drift risk. |
| D10 | Low | `canonical_mapping.py:214` | `Tuple` used in an annotation but not imported (harmless under `from __future__ import annotations`; fails linters). | — |
| D11 | Low | `src/identity.py` | Legacy module shadowed by the `src/identity/` package; unreachable. | Confuses contributors and tools. |
| D13 | Medium | `reconciliation._resolve_canonical_context` | (Found in Phase 1; masked at audit time by D3.) Catches `StorageError` without importing it. | Listing reconciliation candidates while identity memory is STALE or NEEDS_REBUILD raises `NameError` (HTTP 500). Fixed in Phase 1. |
| D12 | Info | `SPORTSALGO_IDENTITY_ARCHITECTURE.md` | Header says Prompt 07 is planned; canonical mapping is undocumented. | Documentation drift. |

### 6.1 Reliability risks (not yet defects)

| ID | Risk |
|---|---|
| R1 | Every review triggers a full memory rebuild (re-reads all evidence, hashes the video). Review latency grows with match size. **Addressed 2026-12-15 (Task 2.4, §14).** |
| R2 | All locks are `threading` locks; the CV worker is a separate process. Single-API-process deployment is an unstated assumption. **Addressed for identity writers by Task 3.3 (§15); one Uvicorn worker still required.** |
| R3 | Reconciliation loads up to 200 candidates per page in `canonical_mapping` for every GET; all canonical views recompute per request. |
| R4 | Path 1 calls `retrieve_recent_tracklets` (a full replay) once per query tracklet: O(tracklets × samples). Measured: 838 s for 513 tracklets with an empty roster. |
| R5 | The worker renders the overlay before any identity exists, so the default overlay never has canonical labels; re-render is manual. |
| R6 | Rolling expiry is keyed on the last *evidence sample* timestamp (≤5 crops per tracklet), not the tracklet's true last frame, so the effective window can be shorter than configured. Needs measurement. **Fixed 2026-12-15 (Task 2.2, §12).** |
| R7 | All matches are `Standard Jerseys` with all-zero visibility masks: appearance alone is weak for teammates. Ranking quality on real data is unknown. |

---

## 7. Frontend integration (inspection only)

- Consumed: `/tracklets`, `/lineage`, `/roster`, `/players*`, `/identity/generate`, `/identity/summary`,
  `/canonical-players`, `/identity-memory*`, `/identity/evidence-*`, `/identity/reconciliation`
  (+ `/status`, `/candidates`, `/runs`), `/identity/player/{id}`, `/reviews`, `/reviews/history`,
  `/player-analytics`, ground-truth and evaluation routes.
- Not consumed: `/identity/canonical-players` (job-scoped), `/identity/tracklet-associations`,
  `/identity/unassigned-tracklets`, `/identity/reconciliation/run`, `/identity/reconciliation/runs/{run_id}`,
  `/identity/player/{id}/reappearances`, `/players/associations`.
- Tracking IDs and canonical IDs are kept apart: `reconciliationState.ts` blocks "Confirm" on
  `TRACKLET_REAPPEARANCE_CANDIDATE` (`target_player_id=null`). Because no anonymous canonical identity
  exists, a tracklet-only candidate can never be confirmed in the UI.
- The frontend shows `reconciliation_status` from the backend, so it inherits D2.

---

## 8. Storage and reliability

| Concern | Finding |
|---|---|
| Format | JSON, JSONL, Parquet and NPZ under `data/sportsalgo_local/matches/<match_id>/` |
| Atomic writes | `atomic_write` (temp + replace) for manifests, pointers, NPZ, decisions.json; JSONL appends with fsync |
| Persistence after restart | Memory and reconciliation reload from disk; memory checksum-verified; `rebuild_needed.json` marker |
| Idempotency | Reconciliation by deterministic run ID; reviews by optional `idempotency_key` (linear audit scan) |
| Concurrency | In-process locks only (R2; identity writers now cross-process, §15); GET-path roster writes (D6, fixed) |
| Job and match isolation | Run directories are match-scoped and job-pointed; identifiers validated and paths confined |
| Model and video provenance | Feature-space scope + video SHA-256 + Stage 2b producer metadata; stale evidence blocks reconciliation |
| Stale artifacts | Evidence, memory and runs report STALE/CORRUPT, except D2/D3 masking in canonical views |
| Checkpoint compatibility | Scope keyed on checkpoint SHA; incompatible jobs quarantined with `INCOMPATIBLE_OR_STALE_SOURCE` |

No requirement found so far needs a database. The gaps (transactions, cross-process locking, persisted
canonical entities) can be met with an append-only event log + rebuildable projections + an OS-level file
lock. Revisit only if multi-process API deployment becomes a requirement.

---

## 9. Recommended target backend architecture

Reuse everything marked VERIFIED. Add one new authoritative concept and fix the defects.

1. **Identity event log** (extend the existing `reviews/audit_history.jsonl`, schema-versioned): add
   `link_tracklets`, `cannot_link_tracklets`, `assign_identity_to_roster`, `revoke`, `split_identity`. Keep the
   existing actions.
2. **Canonical Identity Store** (new `src/identity/canonical_store.py`): a projection rebuilt from the event
   log. It holds match-scoped `CanonicalIdentity` records (`cid_<hash>`, members = tracklet refs, optional
   `roster_player_id`, state `PROVISIONAL | VERIFIED | AMBIGUOUS | UNKNOWN`), derived through union-find with
   cannot-link checks. `decisions.json` and `canonical_mapping` read from it.
3. **Roster identity registry** (later phase): a cross-match `PlayerRecord` link so confirmed galleries can
   seed later matches under the same feature space.
4. **Candidate generation and ranking**: keep the `reconciliation.py` paths, fix D1, and add spatial/motion
   gating and features by importing the research `candidate_generator` and `multi_cue_fusion` functions,
   not copying them. Ranking stays uncalibrated and explainable until GT exists.
5. **Global consistency**: run the research `ComponentConflictValidator` over canonical components to flag
   transitive cannot-link violations as AMBIGUOUS.
6. **Orchestration**: run identity generation and reconciliation as tracked background jobs through the
   existing job store, with progress events; keep synchronous APIs for reads.
7. **Evaluation**: extend `ReIDEvaluationService` to score canonical assignments and components against
   frozen GT (false merge and false split), alongside candidate retrieval metrics.

---

## 10. First implementation task

**Phase 1, Tasks 1.1–1.5: canonical identity domain contracts and event schema, the D2/D3 status contract
fix, and the D6 side-effect-free read paths.**
Details are in `SPORTSALGO_CANONICAL_ID_IMPLEMENTATION_PLAN.md` §Phase 1.

---

## 11. Phase 2.1 result (2026-12-15): chronological rolling memory (D1, R4)

Sections 1–10 are the Phase 0 baseline and are left as recorded.

### 11.1 Root cause of D1

In `ShadowReconciliationService.generate_tracklet_candidates`, Path 1 called
`retrieve_recent_tracklets(as_of_timestamp=causal_cutoff, …)` for every query. In CAUSAL mode `causal_cutoff`
was `min(as_of, query.first_seen)`, which is correct. In RETROSPECTIVE mode it was the global `as_of_timestamp`,
which defaults to `None`, so `replay_evidence` replayed every sample to the end of the match. Every query was
therefore compared against the cache of the final 30 s. Each call also ran `PlayerIdentityMemory._ready()`,
which re-verifies the memory manifest and recomputes its input state (including a SHA-256 of the source
video), once per query (R4).

### 11.2 Correction

- `rolling_memory.ChronologicalRollingReplay` advances one `RollingAppearanceMemory` through media time.
  Path 1 calls `advance_to(min(as_of, query.first_seen))` per query in non-decreasing order in both modes.
  Each sample is applied at most once per run. The state equals a fresh `replay_evidence` at every cutoff
  (property-tested). Window (30 s), entry cap (256) and byte budget (1 MiB) are unchanged.
- **Necessary correction found by the benchmark.** Temporal validity used the extent of the ≤5 evidence crops,
  so the first 2.1 run produced 262 of 2,390 candidates between tracklets that were on screen together. Spans
  now use the union of crop and tracklet-index extents. Co-present candidates: 262 → 0.
- `RECONCILIATION_ALGORITHM_VERSION = "2.1.0"` is in the run signature and manifest. Older runs report
  `STALE_ALGORITHM_VERSION` (canonical views: `STALE`), are not reused, and are not deleted.
- Unchanged: shadow mode, `auto_confirm_enabled=False`, `NOT_CALIBRATED`, similarity computation, top-K,
  ambiguity margin, cannot-link and overlap rules, `ALL_ZERO_UNAVAILABLE` reporting, persistent gallery.

### 11.3 Real-match before/after (scratch copy of `match_5e40ba80/job_e9f2f4b9`, RETROSPECTIVE, 30 s window, top-K 5)

| Metric | Baseline (algorithm 1.0.0, Phase 0) | After (algorithm 2.1.0) |
|---|---|---|
| Inspected / eligible / ineligible tracklets | 513 / 489 / 24 | 513 / 489 / 24 |
| Candidates (all tracklet-to-tracklet; no roster) | 282 | 2,371 |
| Query tracklets with ≥1 candidate | 58 | 477 |
| Coverage of inspected / eligible | 11.3% / 11.9% | 93.0% / 97.5% |
| `UNRESOLVED_IDENTITY` tracklets | 431 | 12 |
| Ambiguous candidates (top-2 margin < 0.04) | 86 | 804 |
| `NEGATIVE_TEMPORAL_GAP` exclusions | 29,882 | 0 |
| `TEMPORAL_OVERLAP_CONFLICT` exclusions | 1,099 | 4,010 |
| Candidates co-present by tracklet-index extent | not measured | 0 |
| Recent-tracklet examinations | 32,763 | 24,248 |
| Earliest / latest query start with candidates | 275.6 s / 300.8 s | 0.7 s / 300.8 s |
| Wall clock, candidate generation | 838 s | 28.4 s (CAUSAL: 31.1 s) |
| Peak working set | not measured | 1,029 MB (process total, incl. Python and libraries) |
| Idempotent reuse | 5.7 s | 7.2 s (CAUSAL run: 4.1 s; dominated by memory verification, not Path 1) |

Query tracklets with candidates, by 30 s interval of first appearance. Baseline: 0 in every interval
before 270 s; all 58 started between 275.6 and 300.8 s.

| Interval (s) | 0–30 | 30–60 | 60–90 | 90–120 | 120–150 | 150–180 | 180–210 | 210–240 | 240–270 | 270–300 | 300–302 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| After | 41 | 48 | 40 | 46 | 51 | 61 | 51 | 46 | 35 | 57 | 1 |

Candidate gap buckets (half-open [lo, hi), 20.0 counted in 15–20 and 30.0 in 20–30):

| Bucket | 0–2 | 2–5 | 5–10 | 10–15 | **15–20** | 20–30 | >30 |
|---|---|---|---|---|---|---|---|
| Baseline | 90 | 71 | 60 | 35 | **19** | 7 | 0 |
| After | 413 | 291 | 381 | 324 | **381** | 581 | 0 |

CAUSAL on the same copy gave the same candidate counts. That is expected: both modes now take the cache at
the query's own start, and with no reviews there are no labels for RETROSPECTIVE to keep. Source artifacts:
2,546 files hashed before and after each run, unchanged. Nothing under `data/sportsalgo_local/` was written.

**Interpretation.** The final-30-second restriction is resolved: candidate-generating queries now span the
whole video. More candidates is **not** better accuracy. Every eligible pair inside the window becomes a
ranked candidate (top-5, no threshold), a third are flagged ambiguous, and all matches are `Standard Jerseys`
with all-zero visibility masks. Real-match Re-ID accuracy remains `NOT_MEASURED` until a frozen ground-truth
dataset exists (Phase 7).

### 11.4 Remaining limitations

- R6 / Task 2.2: cache *expiry* is still keyed on evidence-crop times, which can drop an earlier tracklet whose
  last crop is >30 s before the query although the tracklet ended <30 s before (a recall loss, not a validity issue).
- R1 / Task 2.4: every review still triggers a full memory rebuild. Idempotent reuse (4–7 s) is dominated by
  memory manifest verification, including hashing the video.
- D7: reconciliation still runs inside the HTTP request (28–31 s here).
- Tasks 2.3 and 2.4 and Phases 3–10 are open.

---

## 12. Task 2.2 result (2026-12-15): rolling-memory expiry anchored on the genuine tracklet end (R6)

### 12.1 Root cause

`RollingAppearanceMemory` keeps one entry per tracklet whose `last_seen_timestamp` is the capture time of its
latest evidence crop, and expires it when `now − last_seen_timestamp > window`. The sampler keeps at most five
crops per tracklet, chosen from early, middle and late thirds, so a tracklet stayed in the cache only until 30 s
after its last crop, not 30 s after it actually left the screen. Capacity eviction used the same crop time.
The rule was identical in CAUSAL and RETROSPECTIVE. No stored field held the last *genuine* observation:
`tracklets_index.json` extents include synthetic Stage 7/8 rows, and the authoritative source is Stage 9
`is_synthetic`.

### 12.2 Correction

| Timestamp | Source | Used for |
|---|---|---|
| Evidence crop capture time | Evidence sample `timestamp_seconds` (decoder PTS) | Provenance (`last_evidence_timestamp`), unchanged |
| Tracklet full extent | `tracklets_index.json` (genuine + synthetic rows) | Gap / overlap / co-presence checks (Task 2.1), unchanged |
| Last genuine observation | Stage 9 rows with `is_synthetic is False`, frame / FPS | Retention anchor (new) |
| Query time | Query `first_seen` (bounded by `as_of_timestamp`) | Sweep cutoff (Task 2.1) |

- `GenuineRetentionIndex` holds genuine frame runs per tracklet; runs separated by <= the window form one
  retention segment. `RetentionAnchoredRollingMemory` (subclass of `RollingAppearanceMemory`) expires an entry
  when `now − end of the genuine segment containing its latest sample > window` (inclusive). That decision uses
  only observations up to `now`, so it is causal (property-tested), and the sweep still equals a from-scratch
  reference replay (tested with capacity and byte limits).
- Synthetic rows never extend retention. If Stage 9 is not the evidence source, lacks `is_synthetic`, or FPS is
  unknown, retention is `UNAVAILABLE_*` and the cache keeps the pre-2.2 crop-time rule. A tracklet without
  genuine rows falls back per tracklet. Both cases are reported.
- Entry cap (256) and byte budget (1 MiB) unchanged. Capacity eviction now removes the entry with the oldest
  genuine observation known at the current time, and is counted separately from time expiry.
- Algorithm `2.2.0`; signature adds `rolling_retention_anchor` and `rolling_retention_status`; 2.1 runs report
  `STALE_ALGORITHM_VERSION` and are kept. Candidates gain `target_last_evidence_timestamp`,
  `target_last_genuine_observation_timestamp`, `genuine_temporal_gap_seconds` and
  `retained_by_genuine_observation_anchor` (additive).

### 12.3 Real-match comparison (scratch copy of `match_5e40ba80/job_e9f2f4b9`, RETROSPECTIVE, 30 s, top-K 5)

| Metric | Task 2.1 (§11) | Task 2.2 |
|---|---|---|
| Inspected / eligible / ineligible | 513 / 489 / 24 | 513 / 489 / 24 |
| Candidates | 2,371 | 2,371 |
| Query tracklets with candidates | 477 | 477 |
| Eligible coverage | 97.5% | 97.5% |
| Unresolved eligible tracklets | 12 | 12 |
| Ambiguous candidates | 804 | 804 |
| Negative-gap / overlap exclusions | 0 / 4,010 | 0 / 4,011 |
| Co-present candidates | 0 | 0 |
| Recent-tracklet examinations | 24,248 | 24,914 |
| Time-expired / capacity-evicted cache entries | NOT_MEASURED | 421 / 0 |
| Tracklets retained beyond their last crop | NOT_MEASURED | 141 |
| Tracklets without a genuine endpoint (fallback) | NOT_MEASURED | 0 |
| Candidates recovered by the genuine anchor | — | 74 (in 71 queries) |
| Peak cache entries / bytes | NOT_MEASURED | 83 / 302,212 |
| Query start range with candidates | 0.7–300.8 s | 0.7–300.8 s |
| RETROSPECTIVE / CAUSAL wall clock | 28.4 s / 31.1 s | 20.5 s / 22.7 s |
| Peak process working set | 1,029 MB | 1,037 MB (CAUSAL 1,048 MB) |
| Idempotent reuse | 7.2 s | 3.8 s (CAUSAL 4.3 s) |

Query tracklets with candidates by 30 s interval are unchanged: 41, 48, 40, 46, 51, 61, 51, 46, 35, 57, 1.
Gap buckets 0–2 / 2–5 / 5–10 / 10–15 / **15–20** / 20–30 / >30 s: 2.1 = 413 / 291 / 381 / 324 / **381** / 581 / 0;
2.2 = 403 / 284 / 366 / 316 / **370** / 632 / 0.

**Interpretation.** Totals did not change because top-5 per query was already saturated: the 74 recovered
candidates replaced lower-ranked ones. All 74 have genuine gaps of 20–30 s. On this video the "late" crop is
usually close to the tracklet end (lag 0.07–12 s among recovered pairs), so the correction only matters near
the window edge here; no 15–20 s candidate was recovered. The faster 2.2 timings (20.5 s vs 28.4 s) come from single runs
on a shared machine; run-to-run variance was not measured, so no speed-up is claimed. The new work (one Stage 9
read, per-entry expiry checks over <= 83 entries) did not cause a measurable regression. Accuracy remains `NOT_MEASURED`.

Recovered examples. Same-person status is unknown without labels; all used the `ALL_ZERO_UNAVAILABLE`
unmasked fallback, and all passed full-extent overlap checks.

| Query | Source | Query start | Source last crop | Source last genuine | Crop-rule gap (2.1: expired) | Genuine gap (2.2: eligible) | Similarity, rank |
|---|---|---|---|---|---|---|---|
| trk_1098 | trk_0937 | 217.80 s | 181.87 s | 193.83 s | 35.93 s | 23.97 s | 0.866, 5 |
| trk_1102 | trk_0937 | 218.53 s | 181.87 s | 193.83 s | 36.67 s | 24.70 s | 0.762, 2 (ambiguous) |
| trk_200041 | trk_1089 | 279.73 s | 242.83 s | 251.17 s | 36.90 s | 28.57 s | 0.918, 3 |

### 12.4 Remaining limitations

- CAUSAL is an offline causal replay: evidence crops were selected after the whole tracklet was known, and the
  full-extent overlap check uses each tracklet's final extent. It is not a live-streaming guarantee.
- Genuine-observation times use frame / FPS while crop times use decoder PTS; equal for this constant-frame-rate
  video, not verified for variable-frame-rate input.
- R1 / Task 2.4 (full memory rebuild per review), Task 2.3 (identity-event projection), D7 (synchronous HTTP).

---

## 13. Task 2.3 result (2026-12-15): identity-event projection into memory

### 13.1 Starting point

`PlayerIdentityMemory._decision_projection` consumed only schema-1 review rows (latest event per
`(job_id, tracklet_id)`; `reject` → tracklet→player cannot-link). The Phase 1 reader was unused, and a schema-2
row would have crashed the projection (`review_id` missing). Reconciliation Path 1 applied no human decisions.
CAUSAL withholds positive review labels but applies player cannot-links; review wall-clock time is never used.

### 13.2 Implemented projection

- Schema-1 rows: unchanged projection, legacy records byte-identical. Schema-2 rows: `project_tracklet_relations`.
- Pairs are job-scoped and unordered. Active = supporting events not revoked. `revoke` withdraws one earlier
  pairwise event of the same match/job whose pair contains the revoke's subject; repeats are no-ops. Link and
  cannot-link both active = `CONFLICT`, blocked, never resolved by order.
- Reported, never applied: other match, cross-job pair, tracklet not in that job's evidence, duplicate event
  ID, revoke target missing/out of order/out of scope/not pairwise, merge/split/assign (Phase 5), schema-2
  roster events (no writer until Phase 6).
- Memory: pair cannot-links in `cannot_link` (`constraint_type: TRACKLET_TRACKLET`, no `player_id`); new
  `tracklet_links`, `decision_conflicts`, `decision_projection_issues` (digested only when present, so pre-2.3
  manifests remain valid); `decision_state_revision`; `get_tracklet_relations()`,
  `get_cannot_link_history(constraint_type=...)`. Anonymous links never enter the roster-backed gallery.
- Reconciliation `2.3.0`: Path 1 excludes `TRACKLET_CANNOT_LINK` and `TRACKLET_DECISION_CONFLICT` in both modes;
  candidates gain `pair_decision_state` (`ACCEPTED_LINK`/`UNREVIEWED` in RETROSPECTIVE,
  `NOT_EVALUATED_IN_CAUSAL` in CAUSAL) and `pair_decision_event_ids`. Run signature and manifest record
  `decision_state_revision`.
- Staleness: an appended event makes memory `STALE` (review-log checksum); after rebuild the memory revision
  changes and earlier runs report `STALE_MEMORY_REVISION`. 2.2 runs report `STALE_ALGORITHM_VERSION`.

### 13.3 Controlled demonstration (temporary store, empty active roster, A 100–120 s, B 138–150 s)

| Step | Memory | Decision revision | Pair cannot-links | B→A |
|---|---|---|---|---|
| 1 initial run | READY | `8e3cbc3e…` | 0 | candidate, `UNREVIEWED` |
| 2 cannot-link event appended | STALE | unchanged | 0 | (run 1 no longer HEALTHY) |
| 3 rebuilt | READY | `bed8c714…` | 1 | run 1 `STALE_MEMORY_REVISION` |
| 4 re-run | READY | `bed8c714…` | 1 | excluded `TRACKLET_CANNOT_LINK` (event `evt_cl_1`) |
| 9 revoke + rebuild + run | READY | `8e3cbc3e…` (same effective state as step 1) | 0 | candidate again; memory revision new; both events still in the log |

Confirmed prototypes and roster-bound players: 0 at every step.

### 13.4 Real-match regression (scratch copy of `match_5e40ba80/job_e9f2f4b9`, no identity events)

Task 2.2 code (`aa1186d`, exported with `git archive`) and Task 2.3 code on the same copy:

| Mode | Ordered candidates identical | Exclusions identical | Outcomes identical | Only differences |
|---|---|---|---|---|
| RETROSPECTIVE | yes (2,371) | yes (4,035) | yes | new fields (`UNREVIEWED` ×2,371), run ID |
| CAUSAL | yes (2,371) | yes (4,035) | yes | new fields (`NOT_EVALUATED_IN_CAUSAL` ×2,371), run ID |

All §12 aggregates are unchanged (477 queries, 97.5% coverage, 804 ambiguous, 0 co-present, 15–20 s: 370,
20–30 s: 632). Wall clock (single runs, same machine): RETROSPECTIVE 2.2 31.8 s / 2.3 28.5 s; CAUSAL 2.2 29.9 s
/ 2.3 17.5 s. That is 17.5–31.8 s for identical work, so the variance is too large to attribute any difference.
The real memory manifest (pre-2.3) stayed READY without a rebuild. This benchmark cannot test the projection's
accuracy; the controlled fixtures are the functional evidence.

### 13.5 Remaining limitations

- No media-time availability exists for review events: CAUSAL applies negative pairwise decisions about
  tracklets observed by the cutoff and withholds positive labels (the same policy as for player decisions); it is
  not a live guarantee.
- No connected components or transitive propagation (Phase 5); `revoke` of roster decisions is not projected
  (reported) — roster changes still use `reassign` / `reject` / `mark_unknown`.
- Every event still triggers a full memory rebuild (Task 2.4). No event writer exists yet (Phase 6).

---

## 14. Task 2.4 result (2026-12-15): incremental memory refresh (R1)

### 14.1 Root cause

`refresh_player_memory` (called after every review, including idempotent replays, and after identity
generation) always ran the full rebuild. That meant hashing the video twice, re-reading every evidence manifest,
streaming Stage 2b embeddings for the gallery, re-selecting prototypes, rebuilding the NPZ and re-hashing every
dependency, even when the change was a tracklet decision that cannot affect the gallery.

### 14.2 Refresh classification (`refresh_from_review_history`)

Gallery content (static references, confirmed prototypes, quarantine, replay samples, NPZ) depends only on:
schema-1 review rows; roster, references and job artifact hashes; source dependency hashes; target job, scope and
policy. Schema-2 identity events affect only the decision collections.

| Path | Condition | Work |
|---|---|---|
| `UNCHANGED` | Previous projection verifies; pointer and marker consistent; target, scope and policy equal; all inputs equal; dependencies verified | None written |
| `DECISION_ONLY_REFRESH` | As above, but only `inputs.review` differs; the previous log is a byte prefix of the current one (sha256 of the prefix equals the checksummed previous `inputs.review`); no schema-1 row in the appended part | Gallery collections and NPZ reused; decisions re-projected from the whole log |
| `FULL_REBUILD` | Anything else, with a reason: `NO_PREVIOUS_PROJECTION`, `PREVIOUS_PROJECTION_INVALID`, `GALLERY_BLOB_INVALID`, `REBUILD_MARKER_SET`, `SCOPE_OR_TARGET_CHANGED`, `POLICY_CHANGED`, `SOURCE_INPUTS_CHANGED:<keys>`, `SOURCE_DEPENDENCIES_CHANGED`, `MISSING_REFRESH_PROVENANCE`, `EVENT_LOG_PREFIX_MISMATCH`, `EVENT_LOG_UNREADABLE`, `ROSTER_DECISION_APPENDED`, `TARGET_JOB_NOT_VERIFIED` | Reference rebuild |

Both writing paths publish through one `_publish`: compute the revision, re-verify sources (a concurrent append
raises `StorageConflictError`, so nothing stale is published as current), then write NPZ → manifest → pointer
→ marker atomically. A crash at any point leaves memory `STALE` or `NEEDS_REBUILD`, never `READY`.
Malformed log lines raise in both paths; they are never skipped. `event_log_bytes` and `refresh` are new
manifest fields outside the digest, and `event_log_bytes` is only trusted together with the checksummed
`inputs.review`. Diagnostics (`refresh` in the summary and manifest) report the path, reason, events inspected,
relationship changes, reuse flags, previous/new decision and memory revisions, and seconds.

**Revision semantics.** The memory revision = digest(scope, job, inputs incl. review-log hash, dependencies,
policy, gallery hash, semantic collections). Operational fields (`created_at`, `last_updated`, `statistics`,
`refresh`, the operational `memory_events.jsonl`) are excluded. Restored effective decisions restore the
`decision_state_revision` but not the memory revision (the event history differs).

**D14 (found and fixed).** `MemoryPolicy` did not validate defaults, so a fresh policy serialised the window as
`30` and a re-read one as `30.0`. The memory revision therefore depended on whether a previous manifest existed;
recovery after a corrupt manifest produced a different revision for identical inputs. Fix:
`validate_default=True`. Existing manifests still verify, because verification uses their stored policy as written.

### 14.3 Controlled benchmark (temporary fixture: 40 tracklets, 6 roster-assigned, 3 prototypes, 1 static ref; 3 reps)

| Scenario | Path | Median (range) s | Evidence loads | Prototype selections | Static-ref loads | `_state` / dependency verifications |
|---|---|---|---|---|---|---|
| A full rebuild | FULL_REBUILD | 0.337 (0.333–0.358) | 1 | 1 | 1 | 2 / 2 |
| B after cannot-link | DECISION_ONLY_REFRESH | 0.238 (0.234–0.241) | 0 | 0 | 0 | 2 / 2 |
| C after revoke | DECISION_ONLY_REFRESH | 0.243 (0.243–0.244) | 0 | 0 | 0 | 2 / 2 |
| D no change | UNCHANGED | 0.110 (0.108–0.112) | 0 | 0 | 0 | 1 / 1 |
| E after reassign | FULL_REBUILD (`ROSTER_DECISION_APPENDED`) | 0.520 (0.511–0.529) | 1 | 1 | 1 | 3 / 3 |

The gallery hash was identical in every run. Final check: a decision-only refresh and a full rebuild of the same
inputs gave the same memory revision, semantic projection and gallery hash. Source verification is kept on every
path and dominates this small fixture, so the decision-only saving here is modest (about 29%). E includes the
review write.

### 14.4 Real-match regression (scratch copy of `match_5e40ba80`, no review events)

- Existing (pre-2.3) memory loads `READY`. The classifier returns `UNCHANGED` (1.13–1.14 s × 3) and leaves every
  `identity_memory/` file byte- and mtime-identical; a full rebuild (what every refresh did before) takes
  7.04–7.37 s. Five consecutive full rebuilds gave one revision (D14).
- Reconciliation with Task 2.3 code (`0da00f6`) and Task 2.4 code: identical run IDs and identical candidates,
  exclusions and comparisons (wall-clock `created_at` ignored), 2,371 candidates in both modes. The decision-only
  path was not exercised on real data: no events exist and none were fabricated.

### 14.5 Remaining limitations

- Concurrency: locks are in-process (`REVIEW_MEMORY_LOCK`). The source re-check before publishing prevents
  publishing a stale projection after a concurrent append, but two API processes could still interleave writes;
  cross-process locking is Phase 3 (R2).
- Source verification (video hash, dependency hashes) runs on every path by design and bounds the speed-up.
- **CAUSAL limitation (follow-up for Phase 7).** CAUSAL applies negative human decisions (player and tracklet
  cannot-links) and hides positive labels. This is *review-constrained offline replay*, not strict
  review-independent causal evaluation: a decision recorded later in wall-clock time can constrain an earlier
  media-time query, and hiding labels does not remove every form of future information. Phase 7 must evaluate
  a strict mode (no review-derived information) separately from review-constrained replay.

## 15. Task 3.3 result (2026-12-15): cross-process identity storage locking (R2)

Implementation-order change: Task 3.3 was implemented **before** Task 3.1 (background jobs), so that new worker
processes are introduced only once identity writers are coordinated across processes.

### 15.1 Lock analysis before the change

| Lock | Kind | Scope | Guarded |
|---|---|---|---|
| `REVIEW_MEMORY_LOCK` (`human_review`) | `threading.RLock` | process-global | `submit_identity_decision`, memory refresh/rebuild |
| `_identity_generation_lock` (`api_router`) | `threading.Lock`, non-blocking → 409 | process-global | `POST /identity/generate` |
| `LocalStorageService._lock` | `threading.RLock` per store object | in-process | match/job/reference/review-record files |
| `_RUNNER_LOCK`, `_ACTIVE_JOB_LOCK`, `cv_runner._lock` | `threading` | in-process | CV job runner state |
| reconciliation publication | none | — | run bundle + `latest_by_job` pointer |

Races across processes (none coordinated): (1) two review submissions interleaving the audit append and the
`decisions.json` read-modify-write (lost update) and racing the idempotency check (duplicate event); (2) two
memory refreshes publishing competing manifests/pointers; (3) a reconciliation computed from an older memory
revision overwriting the latest pointer of a newer run; (4) two identity generations of a match writing the same
job artifacts. Nested acquisition existed only as `submit_identity_decision → refresh_player_memory →
refresh_from_review_history` (reentrant RLock). The CV worker subprocess (`worker_entry`) only *reads* identity
state (overlay map), so no API path waits on a subprocess that needs an identity lock.

### 15.2 Architecture

- `src/storage/process_lock.py`: `interprocess_lock(path, timeout=…)`. Ownership = OS lock on an open handle
  (`msvcrt.locking` byte 0 on Windows, `fcntl.flock` on POSIX), released by the kernel on close or process death.
  Lock files are never deleted or replaced. Reentrant for the owning thread (depth count), exclusive between
  threads (per-path `RLock` taken first). One bounded deadline covers both; failure raises
  `StorageLockTimeoutError` (subclass of `StorageConflictError` → HTTP 409). No new dependency.
- `src/identity/identity_lock.py`: match-scoped locks at `matches/<match_id>/locks/<name>.lock`; identifiers
  validated, match must exist, path confined by `safe_resolve`.
  Default writer timeout 60 s (`SPORTSALGO_IDENTITY_LOCK_TIMEOUT_SECONDS`); generation lock non-blocking.

**Acquisition order** (outer → inner; never acquire outward):
`identity_generation_lock` → `REVIEW_MEMORY_LOCK` → `identity_writer_lock`. `identity_write_section` takes the
last two. All identity locks are reentrant in the owning thread.

| Protected call site | Lock | Notes |
|---|---|---|
| `submit_identity_decision` (decorator) | write section | idempotency check, match + job audit append, legacy review record, `decisions.json` RMW, memory refresh: one critical section |
| `PlayerIdentityMemory.refresh_from_review_history` / `rebuild_from_review_history` | write section | classification, computation, `_publish` (blob → manifest → pointer → marker, `memory_events.jsonl`). Source re-checks kept |
| `ShadowReconciliationService.generate_tracklet_candidates` | write section at publication only | candidate generation (~20 s on the real match) runs unlocked; under the lock the memory revision (READY, same revision) and evidence-manifest hash are re-verified, else `StorageConflictError` and nothing is published. Idempotent-reuse pointer write is protected the same way |
| `run_identity_generation` | generation lock (non-blocking) | single-flight per match across processes; final refresh takes the writer lock itself, so long crop/evidence work never blocks reviews |

Intentionally outside the lock: all reads (memory summary, reconciliation status, canonical views, audit
listing, roster reads, staleness). They validate manifest checksums, pointer/manifest agreement, the rebuild
marker and source hashes, so an in-flight publication reads as `NEEDS_REBUILD`/`STALE`, never `READY`, and they
do not wait behind writers (test L: reads complete while another process holds the writer lock).

### 15.3 Verification

Tests: `tests/test_identity_process_locking.py`, 25 tests, all pass (T-3.4 and T-3.3a–r, test matrix). Real
independent processes (spawn). A negative control (lock replaced by a no-op) made A, B, C, D, E-cooperating, F/G
and J fail. **Windows: runtime-verified** (Windows 11, `msvcrt`). **POSIX: implemented, NOT runtime-verified**
(no Linux runtime available on this machine).

Controlled benchmark (temporary store, 3-tracklet fixture with a non-empty gallery; values measured):

| Measurement | Result |
|---|---|
| Uncontended acquire+release (writer lock, in-process, n=3000) | median 1.94 ms, p95 3.48 ms; of which path validation/confinement 1.30 ms |
| Reentrant write section (n=3000) | median 1.04 ms |
| Fresh child process acquire+release (n=500) | median 2.15 ms, p95 3.37 ms |
| Refresh without contention (5 each) | UNCHANGED 0.04–0.09 s; decision-only 0.12–0.17 s; full 0.11–0.14 s |
| 2 concurrent refreshes (3 reps) | paths always {DECISION_ONLY_REFRESH, UNCHANGED}; call times 0.17–0.24 s and 0.32–0.44 s (second includes the wait); same revision = single-process full rebuild in 3/3 |
| 2 processes × 6 review submissions (3 reps) | 12/12 persisted, memory READY, revision = full rebuild in 3/3; wall 3.5–4.6 s |
| `os._exit` while writing `active.json` (3 reps) | exit 17, `NEEDS_REBUILD`, recovery FULL_REBUILD (`PREVIOUS_PROJECTION_INVALID`) 0.16–0.18 s, revision = full rebuild 3/3 |

Real-match regression (scratch copy of `match_5e40ba80/job_e9f2f4b9`, nothing written to the real store): memory
READY (`1367d9c6…`), refresh `UNCHANGED` with the revision unchanged; reconciliation run IDs identical to Task 2.4
(`recon_307649e73a844ca4` RETROSPECTIVE, `recon_1b828ff92dca649d` CAUSAL), algorithm 2.3.0, 513 inspected,
489 eligible, 2,371 candidates, 477 queries, 804 ambiguous, 4,035 exclusions, 0 co-present; candidates,
comparisons and exclusions byte-identical to `f7d55ab` output (wall-clock `created_at` ignored). Timing on this
machine was too noisy to compare precisely (the same `f7d55ab` code measured 1.2–2.8 s per UNCHANGED refresh
and 19.7–41.4 s per run); the structural added cost is ~2 ms per lock plus one memory validation (video and
dependency hashing, about one UNCHANGED-refresh worth) before reconciliation publication.

### 15.4 Remaining risks (not solved by Task 3.3)

- **Transactions (D5).** Locking stops competing cooperating writers; it does not make multi-file writes
  atomic. A crash between the match-audit append, the job audit, `decisions.json` and memory publication is not
  rolled back. The OS releases the lock, the append-only match audit stays authoritative, memory detects the
  change and rebuilds, but `decisions.json`/the job audit can lag (Phases 5–6).
- **Writers outside the identity lock:** roster/team/player writes (`RosterManager`, incl. `get_roster` during
  generation) and reference uploads/deletes use only in-process locks. Their changes are detected by memory input
  checksums (`STALE`) and the pre-publication re-check; a change landing between that re-check and the atomic
  writes produces a manifest that reads `STALE`, never falsely `READY`. Cross-process lost updates between two
  roster editors remain possible (not identity-memory state).
- Job-scoped generation artifacts (`tracklets_index.json`, candidates, analytics, `identity_manifest.json`) are
  partly written non-atomically (`write_text`); a concurrent review in another process could read a partial file
  and fail (no authoritative state is corrupted). Generation is single-flight per match.
- `refresh_player_memory`'s failure marker is written outside the lock; it can only force `NEEDS_REBUILD`.
- Store-level job/match records, CV runner state, ground-truth and evaluation writers keep in-process locks.
- Advisory locks do not stop non-cooperating writers (manual edits, other tools); checksums detect those.
- **Deployment assumptions:** one host, local filesystem (NTFS/ext4); network filesystems (NFS/SMB) are not
  supported or verified for these locks. Keep **one Uvicorn worker**: in-process state (active-job registry, CV
  runner, store cache, generation 409 lock) is still per process. Task 3.3 does not make unrestricted
  multi-worker or multi-host deployment safe.

### 15.5 Readiness for Task 3.1

Background identity workers can call `run_identity_generation` (single-flight, 409 on contention) and
reconciliation (publication revalidated) from another process. They must follow the lock order, never hold the
writer lock across long computation or while waiting for another process, and treat `StorageLockTimeoutError`
as retryable.

## 16. Task 3.1 result (2026-12-15): background, resumable identity evidence generation (D7, evidence part)

### 16.1 Previous path

`POST /identity/generate` ran `run_identity_generation` inside the HTTP request (tracklet index → crop
extraction from the video → reference index → candidates → analytics → `get_roster` → identity manifest →
memory refresh), guarded only by an in-process non-blocking lock. No job record, progress, recovery or resume;
the evidence manifest also embedded wall-clock timings, so identical inputs never gave an identical manifest SHA
(new defect **D15**).

### 16.2 Architecture

- **Records** reuse `JobManifest` / `JobEvent` / `events.jsonl` but live in `matches/<m>/identity_jobs/igj_<20 hex>/`
  (+ `execution.json`, `result.json`, `logs/worker.log`). Not in `jobs/`: ~10 CV-job consumers (job lists,
  latest-CV resolution, `is_match_busy`, dashboards, CV restart recovery) and the identity-memory source inputs
  treat every non-`input_analysis` entry there as a CV job, so a completed identity job would have changed memory
  revisions. The ID is a digest of a cheap submission fingerprint (CV job id/completion, `pipeline_manifest.json`
  and `effective_config.json` hashes, Stage 9 size, recorded video SHA + size, roster content, reference set,
  request config) — no video hashing in the request.
- **Submission** (`generation_jobs.submit`): explicit validation (match, job exists, not `input_analysis`,
  completed, Stage 9 present, video present for crops) → under the match `identity_job_submit` lock: create +
  persist + `job_created` event, or reuse an active job (202 `DEDUPLICATED`), or return a completed identical job
  (200 `REUSED_COMPLETED`, nothing re-run), or resume a failed one (202 `RESUMED`). Then enqueue.
- **Dispatcher**: `IdentityGenerationRunner` in the API process, one thread, launches one worker subprocess at a
  time and waits; it never writes the record while a worker runs. Shutdown stops dispatch but does not kill
  workers.
- **Worker** (`python -m src.identity.generation_worker`): takes the job ownership OS lock
  (`locks/identity_job_<id>.lock`, 10 s; else exit 3), increments the attempt, re-verifies the submission
  fingerprint (mismatch → `SOURCE_CHANGED`, non-recoverable), then waits bounded for the match
  `identity_generation` lock and the host `locks/gpu_worker.lock` (also taken by the CV runner around its
  subprocess), runs the unchanged `run_identity_generation` with a progress callback, writes `result.json`, and
  sets COMPLETED only if memory refresh returned READY (otherwise FAILED with the partial result).
- **Lock order**: job ownership → identity_generation (match) → GPU slot (host) → REVIEW_MEMORY_LOCK → identity
  writer. The CV runner takes only the GPU slot; the submission lock is taken alone (probes ownership
  non-blocking). Waits use `interprocess_lock_waiting` (non-blocking first, reports `waiting_for_resource`, then
  windows) bounded by `SPORTSALGO_GPU_WAIT_SECONDS` (default 6 h) → explicit recoverable failure.
- **Progress**: work-based bands per stage (source verification 0–5, evidence initialisation 5–10, tracklet
  evidence 10–75 by completed tracklets, validation 75–80, manifest publication 80–85, identity index 85–92,
  memory refresh 92–99, 100 only on completion); monotonic within an attempt; ≤ ~20 tracklet events per run.
- **Checkpoints** (`tracklet_crops.extract_tracklet_crops`): after a tracklet's crops are written, an atomic
  checkpoint `identity/evidence_checkpoints/<fingerprint>/trk_*.json` (checksum, schema, fingerprint, tracklet
  evidence, candidates examined). Fingerprint = verified sources (video, Stage 9, Stage 2b, checkpoint SHA,
  provenance status) + evidence policy + schemas, so changed inputs never reuse. Reuse requires checksum,
  fingerprint, model validation and every crop SHA-256 to verify (a crop file's presence is not proof). Stage 2b
  features are streamed only for pending tracklets (per-(track, region) heaps are independent, so results are
  identical). A published manifest for identical sources + policy covering exactly the Stage 9 tracklets, with
  all crops verified, is reused unchanged. Crop paths are content-addressed (no duplicates). Recovery re-reads
  the video frames of unfinished tracklets by frame index; there is no decoder-state resumption.
- **D15 fix**: manifest `sampling_seconds`/`extraction_seconds` are written as 0.0 and real timings go to
  `identity/evidence_run_metrics.json`; rejection-count keys are sorted, so fresh and checkpoint-restored
  tracklets serialise identically. Existing manifests still validate.
- **Recovery** (`generation_jobs.recover_jobs`, called on API startup): QUEUED → enqueue; RUNNING whose owner lock
  is held → `OWNER_ALIVE`, untouched; RUNNING whose owner is gone → `job_interrupted`, requeued to resume from
  checkpoints (≤ 2 automatic recoveries, then FAILED-recoverable); terminal → untouched. The dispatcher applies
  the same rule when a worker exits without a terminal state.
- **API**: `POST /identity/generate` → 202/200 with `identity_generation_job_id`, `status_url`; `sync: true`
  keeps the legacy synchronous body (existing synchronous tests now pass it explicitly). `GET
  /matches/{m}/identity/jobs` and `/identity/jobs/{id}` are read-only (no locks, no writes).
- **Client**: `generateMatchIdentity` polls the job and resolves with the stored result (same `manifest` /
  `tracklets_index` keys) only on `completed`; rejects on failure/timeout. No page changes.

### 16.3 Verification

`tests/test_identity_generation_jobs.py` (15 tests) and `frontend/tests/identityGenerationJobs.test.ts` (4) pass;
see the test matrix. Workers are real processes; the A/B tests run the production worker subprocess launched by
the in-API runner through `TestClient`. Windows only; the POSIX lock branch is not runtime-verified.

Controlled benchmark (temporary store, real 51-frame MP4, 23 tracklets incl. one synthetic-only and one with no
eligible observation; one run each):

| Measurement | Value |
|---|---|
| `POST` → 202 | 0.101 s; 5 duplicate POSTs 0.016–0.023 s, all 202 `DEDUPLICATED` |
| Status poll latency | median 0.009 s, max 0.056 s (40 polls during the run) |
| Queue → worker start (subprocess launch + imports: job-management overhead) | 4.78 s |
| Worker processing (worker start → completed) | 3.70 s: sources 0.51, init 0.02, tracklets 1.46, validation 0.16, publication 0.02, identity index 1.15, memory 0.34 |
| Submit → completed wall | 8.61 s; 23 tracklets, 105 crops, memory READY, 36 events |
| Killed after 10 checkpoints → recovery scan → resume | recovery 0.03 s (`REQUEUED`); resume process 8.65 s; 10 tracklets reused, 13 processed, 0 rejected; tracklet stage 0.81 s vs 1.46 s |
| Manifest SHA: API uninterrupted / killed+resumed / direct uninterrupted | `d51c6a86…` / `d51c6a86…` / `d51c6a86…` |

Asynchronous execution does not make extraction faster; it moves it out of the request and adds ~5 s worker
start-up on this machine.

Real-match regression (scratch copy of `match_5e40ba80/job_e9f2f4b9`; nothing written to the real store): the
existing manifest qualified for reuse (probe 0.36 s), so the background job (202 in 0.055 s) reused all 513
tracklets, regenerated 0 crops, left the 1,450 crop files and the manifest bytes unchanged, and completed with
memory READY (worker 23.7 s, 13 events; the time is the identity index, candidates, analytics and memory
rebuild). An identical resubmission returned 200 `REUSED_COMPLETED`. The unchanged generation step rewrites the
reference-index manifest, so memory did a full rebuild (`SOURCE_INPUTS_CHANGED:jobs`) and reconciliation got a
new run ID (`recon_938579258b6de45d`) with identical results: 513 inspected, 489 eligible, 2,371 candidates,
477 queries, 804 ambiguous, 4,035 exclusions, 0 co-present.

### 16.4 Remaining limitations

- **D7 is not fully resolved**: reconciliation still runs synchronously inside the HTTP request (Phase 3C).
- Only crop extraction is checkpointed; tracklet index, reference index, candidates, analytics and memory refresh
  re-run on resume (deterministic, cheap relative to video decoding on large jobs).
- The dispatcher runs one identity worker at a time per API process; the GPU slot serialises identity workers and
  CV jobs host-wide. One Uvicorn worker is still required (dispatcher and CV runner state are per process).
- A worker that dies before taking ownership leaves the job QUEUED until the next startup recovery or
  resubmission.
- The reference-index manifest is rewritten on every generation (pre-existing), which invalidates memory and
  reconciliation runs even when evidence is reused.

## 17. Phase 3C result (2026-12-15): reconciliation as persistent background jobs (D7 resolved, D9 consolidated)

### 17.1 Previous path

`POST /matches/{m}/jobs/{j}/identity/reconciliation` (and the `/reconciliation/run` alias, which already called
the same handler) ran `ShadowReconciliationService.generate_tracklet_candidates` inside the request (~15–20 s on
the night match): validation + memory READY check, genuine-retention index, deterministic `run_id` from inputs,
idempotent reuse when the run bundle existed, candidate generation, and (Task 3.3) publication under the writer
lock after revalidating memory revision and evidence hash.

### 17.2 Architecture

- **Same infrastructure as Task 3.1.** `irj_` jobs live in `matches/<m>/identity_jobs/` with the same `job.json`
  (JobManifest, `job_type: reconciliation`), `events.jsonl`, `execution.json`, `result.json`; the same dispatcher,
  worker module (dispatches on `job_type`), ownership lock, `recover_jobs` and status/list endpoints. The
  dispatcher now has two single-worker lanes: `gpu` (evidence generation) and `cpu` (reconciliation), so a
  generation waiting for the GPU slot cannot block reconciliation and neither lane fans out. Reconciliation is
  CPU-only (NumPy; no torch), so it does **not** take the host GPU slot.
- **Execution job ≠ reconciliation run.** The job (`irj_<20 hex>`, `_<suffix>` for `force_rebuild` re-runs) is a
  digest of the request (mode, as-of, window, top-K, tracklet, `ensure_prerequisites`), algorithm version, memory
  pointer revision, evidence-manifest SHA, review-log SHA and dependency job. The run ID (`recon_…`) is computed
  exactly as before. `result.json` stores `reconciliation_run_id`, the manifest, metrics, memory/decision
  revisions, evidence SHA and artifact names.
- **Submission** (`reconciliation_jobs.submit`, used by both POST routes): source job exists, is a completed CV
  job; structural prerequisites without hashing — evidence manifest present and schema-valid for this match/job,
  memory pointer/manifest/marker consistent and compatible with the job. Outcomes: 202 `CREATED`, 202
  `DEDUPLICATED` (identical active job), 200 `REUSED_COMPLETED` (identical completed job whose run bundle still
  exists; nothing recomputed), 202 `RESUMED` (identical failed job re-run from verified inputs). Changed memory,
  evidence, review log, mode or configuration → a new job. `force_rebuild` never reuses a completed job.
- **Prerequisite codes** (409 at submission, or job FAILED in the worker): `EVIDENCE_NOT_INITIALIZED`,
  `EVIDENCE_GENERATION_PENDING`, `EVIDENCE_GENERATION_FAILED`, `EVIDENCE_STALE`, `EVIDENCE_CORRUPT`,
  `MEMORY_UNINITIALIZED`, `MEMORY_NEEDS_REBUILD`, `MEMORY_STALE`, `MEMORY_CORRUPT`, `MEMORY_INCOMPATIBLE_JOB`,
  `UNSUPPORTED_SOURCE_CONFIGURATION`. The worker checks evidence before memory (stale evidence always also stales
  memory; evidence is the root cause). Another CV job is never substituted.
- **Combined workflow (opt-in, `ensure_prerequisites: true`).** Missing/unusable evidence → submit or reuse the
  generation job and record it as `dependency_job_id`; the reconciliation worker waits (bounded,
  `SPORTSALGO_DEPENDENCY_WAIT_SECONDS`, stage "Waiting for dependency…"); a failed dependency fails the job with
  `DEPENDENCY_FAILED` and reconciliation never starts. A non-READY memory is refreshed through the existing
  `refresh_player_memory`. Nothing is triggered by reads; automatic Stage 9 chaining is **deferred** (it would need
  an opt-in hook after `worker_entry` completes; the CV completion semantics are unchanged).
- **Progress** (report-only callback added to `generate_tracklet_candidates`; candidate data, ordering and the run
  signature are untouched — verified byte-identical): prerequisites 0–2, source verification 2–5, memory
  verification 5–8, candidate retrieval (features, spans) 8–15, candidate generation 15–85 by completed source
  tracklets (retrieval, comparison, ranking and temporal / cannot-link / decision constraints are interleaved in
  the algorithm and reported together), result validation 85–90, artifact publication 90–99, 100 only after the
  published bundle is re-read with checksum verification. Timings stay out of run content (events only).
- **Stale-publication safeguards.** Computation runs outside the writer lock; publication re-verifies memory READY
  at the same revision (which covers decision state, roster and references) and the evidence hash under the lock.
  A review event or source change mid-computation → `STALE_EXECUTION` (recoverable), the previous latest pointer
  is kept; resubmission creates a new job against the new inputs. A publication I/O failure → FAILED, no pointer,
  no result; resubmission resumes.
- **Recovery.** Interrupted reconciliation restarts the computation from verified inputs (no per-candidate
  checkpoints; ~20 s on the night match). Live owners are never duplicated (`OWNER_ALIVE`).
- **API / D9.** Both POST routes delegate to one submission service and dedupe to the same job; `sync: true`
  keeps the legacy synchronous body for tests/internal callers (existing synchronous tests pass it explicitly).
  No production route bypasses the job path by default.
- **Client.** `runJobReconciliation` polls the job and resolves with the stored result (`manifest`, `run_metrics`,
  `idempotent_reuse`) only on `completed`; rejects on failure/stale/timeout; a requeued job keeps polling.

### 17.3 D16 (found by the new process-level tests, fixed)

Under concurrent processes on Windows: (a) `Path.resolve()` intermittently returned `\\?\C:\…` for a file another
process was creating/locking, so `safe_resolve` raised a false "path escapes root" (1 in ~4 runs of the 3-process
submission test); (b) `os.replace` over, or a read of, a file another process had open (API status poll vs worker
publishing `job.json`) raised a transient `PermissionError`, crashing a worker mid-run (recovery then completed it
on attempt 2). Fixes: `safe_resolve` normalises only the drive-letter `\\?\` form (UNC and others unchanged);
`src/storage/fs_retry.py` adds bounded retries (40 × 25 ms) for Windows sharing violations to the store's atomic
JSON writes, `image_artifacts.atomic_write` and job-record reads. After the fix: 12/12 stress runs of both tests,
full suite green.

### 17.4 Verification

`tests/test_reconciliation_jobs.py` (14 tests) and `frontend/tests/reconciliationJobs.test.ts` (3) pass. Windows
only; POSIX locking/recovery not runtime-verified.

Real-match regression (scratch copy of `match_5e40ba80/job_e9f2f4b9`; existing Stage 9/2b, 1,450 crops, evidence
and READY memory reused; no regeneration; nothing written to the real store). Synchronous reference first (outputs
moved aside), then background jobs through the production API + runner + worker subprocess:

| | RETROSPECTIVE | CAUSAL |
|---|---|---|
| Synchronous reference | 18.0 s, `recon_307649e73a844ca4` | 15.1 s, `recon_1b828ff92dca649d` |
| POST → 202 | 0.167 s | 0.090 s |
| Queue → worker start (process launch + imports) | 3.57 s | 3.82 s |
| Worker total | 20.75 s | 19.92 s |
| of which prerequisites / sources / memory | 4.89 / 2.06 / 0.22 s | 3.94 / 2.00 / 0.21 s |
| candidate retrieval / generation | 5.24 / 6.89 s | 5.23 / 7.03 s |
| validation / publication | 0.02 / 1.43 s | 0.01 / 1.49 s |
| Submit → completed | 24.99 s | 23.89 s |
| Status poll | median 7.9 ms, max 51 ms | median 7.4 ms, max 48 ms |
| Identical resubmission | 200 `REUSED_COMPLETED`, 0.070 s | 200 `REUSED_COMPLETED`, 0.073 s |
| Run ID equal to sync | yes | yes |
| candidates / comparisons / exclusions / tracklet outcomes / input signature | identical | identical |

Both modes: 513 inspected, 489 eligible, 24 ineligible, 2,371 candidates, 477 queries (97.5 %), 12 eligible
unresolved, 804 ambiguous, 4,035 exclusions, 0 co-present, 370 candidates at 15–20 s and 632 at 20–30 s
(`temporal_gap_seconds`; by `genuine_temporal_gap_seconds` 366 / 632). The background path adds the worker
start-up and the explicit prerequisite verification (one extra memory/evidence hashing pass, ~4–5 s here); it is
not faster. Single runs; no performance claim.

### 17.5 Status and limitations

- **D7 resolved**: evidence generation (3.1) and reconciliation (3C) both run as persistent, recoverable
  background jobs by default; synchronous execution only with an explicit `sync: true`.
- **D9 consolidated**: the alias and the primary route share one submission service and one job.
- Interrupted reconciliation restarts its computation (no partial resumption). Prerequisite verification hashes
  the video once more than the synchronous path. One Uvicorn worker, single host, local NTFS/ext4 only; Linux
  runtime not verified. Automatic Stage 9 chaining is not implemented. CAUSAL remains review-constrained offline
  replay. Real-match Re-ID accuracy `NOT_MEASURED`.

## 18. Phase 3D result (2026-12-15): real-match evidence backlog (Task 3.2), safety checks, gallery design (3.4)

### 18.1 Actual state before processing (read-only inspection)

| | Daytime `match_9eacf882/job_b582a02f` | Night Trial 4 `match_a09ff1b0/job_d64aec91` | Legacy `match_5a8abb57/job_6fb903d0` |
|---|---|---|---|
| Video | 1920×1200, 2,652 frames @ 28.518 fps (93.0 s) | 1920×1066, 3,103 @ 30 fps (103.4 s) | 1920×1080, 9,049 @ 30 fps (301.6 s) |
| Stage 9 | 444 tracklets, 59,074 rows (9,410 synthetic), 0 synthetic-only | 204 tracklets, 42,659 rows (4,455 synthetic), 0 synthetic-only | 513 tracklets, 91,302 rows (8,499 synthetic) |
| Genuine bbox height p10/p50/p90 | 52 / 93 / 179 px | 65 / 110 / 191 px | 109 / 158 / 277 px |
| Stage 2b valid embeddings / genuine Stage 9 rows | 23,615 / 49,664 (47.5 %) | 24,939 / 38,204 (65.3 %) | 79,492 / 82,803 (96.0 %) |
| Non-zero visibility masks | 8 of 55,826 rows | 2 of 40,886 rows | 0 of 85,857 rows |
| Stage 2b feature-space metadata | present (`bpbreid_swin6_candidate`, ckpt `ed8820fe…`, 384×128, `stage2b_rgb_imagenet_v1`, `bpbreid_parts_v1`) | present (same) | **absent** (no `sportsalgo.*` schema metadata) |
| Lineage (Stage 5/6) | available | available | **unavailable** |
| Models | YOLO26 `401cea9a…`, Swin6 `ed8820fe…`, min crop height 96 | same | same |
| Roster players / reviews / references | 0 / 0 / 4 | 0 / 0 / 2 | 0 / 0 / 2 |
| Evidence / memory / reconciliation | none / UNINITIALIZED / none | none / UNINITIALIZED / none | none / UNINITIALIZED / none |

The legacy job is the **same footage** as the reference night match `match_5e40ba80` (identical video SHA
`2a2ae97b…`, 9,049 frames), which already has a lineage-enabled job (`job_e9f2f4b9`) with feature-space metadata.
Without that metadata the legacy Stage 2b has no verified feature space (`memory_sources.feature_space` → None), so
identity memory could not form a compatible scope; with no lineage it stays `lineage_available=false`. It was left
untouched (no fabricated lineage, no forced workflow) and is superseded by `match_5e40ba80/job_e9f2f4b9`.

### 18.2 Safety checks before the run (§5) and fixes

- A (both POST routes → one submission service) and D/E (resources, ownership, read-only polling): confirmed by
  the existing Phase 3C tests.
- **B — defect:** `sync: true` let any production client bypass background execution. Now honoured only with
  `SPORTSALGO_ALLOW_SYNC_IDENTITY=1` (403 otherwise); `tests/conftest.py` enables it for the suite.
- **C — defects (each demonstrated by a failing test first):** (1) a reconciliation run bundle failing checksum
  verification was still reused as a healthy 200 `REUSED_COMPLETED`; reuse now requires the bundle to verify, and
  the engine recomputes a corrupt deterministic bundle instead of failing; (2) a roster/reference/video change
  without a memory refresh reused a completed reconciliation; the job fingerprint now includes the cheap match
  source digest (same one generation uses); (3) a completed generation job was reused after its evidence manifest
  changed; reuse now requires the on-disk manifest to equal the result's, else `RERUN_RESULT_INVALID`.
- **D17 — found during the backlog run:** identity generation called `RosterManager.get_roster()` (reference index,
  candidate ranker, workflow), which materialised team records, rewrote `roster.json` and
  `operator_knowledge.json`, and **marked input-analysis preprocessing stale** ("Operator knowledge updated") although
  no operator input changed. Fixed: those three read-only uses now call `read_roster()` (same deterministic IDs;
  regression test fails on the old code). Effect already applied to the two processed matches (not reverted by hand,
  no pre-run copies of those operator files exist): daytime — `roster/roster.json` and two default team records
  created (team names = the match's teams, 0 players), `operator_knowledge.json` rewritten (0 players, same teams),
  `preprocessing/latest.json` + `runs/ana_221695dca0/input_analysis.json` flagged stale; Night Trial 4 —
  `roster/roster.json` and `operator_knowledge.json` rewritten (0 players), `preprocessing/latest.json` +
  `runs/ana_51fb92e89d/input_analysis.json` flagged stale. No roster decision, player, review or reference changed.
  Re-running input analysis (or clearing the flag) is the user's decision.
- Remaining (not changed): `GET /matches/{id}/roster` still calls `get_roster()` (writes on a GET; roster-editing
  page) — record as **D18**, Phase 6/9.

### 18.3 Backlog execution (production API + runner + worker subprocesses; real store; `sync` disabled)

| | Daytime `match_9eacf882` | Night Trial 4 `match_a09ff1b0` |
|---|---|---|
| Generation job | `igj_3cc934ae998953697510` | `igj_14d188974bf5e3709cc0` |
| Submit → 202 / duplicate submit | 0.131 s / 0.019 s `DEDUPLICATED` | 0.053 s / 0.018 s `DEDUPLICATED` |
| Worker (queue→start, total) | 4.7 s, 162.6 s: sources 68.1, tracklets 87.3, validation 2.0, index 1.7, memory 3.4 | 5.2 s, 176.7 s: sources 52.5, tracklets 118.7, validation 1.0, index 1.6, memory 2.9 |
| Resubmission after completion | 200 `REUSED_COMPLETED` 0.022 s | 200 `REUSED_COMPLETED` 0.021 s |
| Tracklets / READY / NO_ELIGIBLE / NO_GENUINE | 444 / 151 / 293 / 0 | 204 / 120 / 84 / 0 |
| Crops selected (reused / new) | 465 (0 / 465; no prior evidence) | 354 (0 / 354) |
| Top rejection reasons (observations) | LOW_RESOLUTION 26,157; OUTSIDE_BOUNDED_SHORTLIST 21,508; SYNTHETIC 9,410; INVALID_EMBEDDING 626; TEMPORAL_DIVERSITY 601; APPEARANCE_DIVERSITY 147; CROP_LIMIT 82; BLURRY 78 | OUTSIDE_BOUNDED_SHORTLIST 23,266; LOW_RESOLUTION 13,294; SYNTHETIC 4,455; TEMPORAL_DIVERSITY 518; INVALID_EMBEDDING 516; APPEARANCE_DIVERSITY 206; CROP_LIMIT 41; BLURRY 9 |
| Selected-crop bbox height p10/p50/p90 | 99 / 118 / 203 px | 100 / 124 / 182 px |
| Evidence manifest SHA | `609cd706a6888f94…` | `3bea18f399733e7a…` |
| Visibility masks of selected samples | 465/465 `ALL_ZERO_UNAVAILABLE` | 354/354 `ALL_ZERO_UNAVAILABLE` |
| Memory | READY `17759c7e…`; prototypes 0, static refs 0, quarantine 758 (465 unverified + 293 no-eligible), replay 465 | READY `b0ee70c8…`; 0 / 0 / 438 (354 + 84), replay 354 |
| Reconciliation job / run | `irj_93f236140553e9f6ce64` / `recon_02ff792dbc41377d` | `irj_6508ffbb4682243d7fae` / `recon_68bfb30049c3a10c` |
| Submit / alias duplicate / resubmit | 0.079 s 202 / `DEDUPLICATED` / 200 `REUSED_COMPLETED` 0.133 s | 0.065 s / `DEDUPLICATED` / 200 0.122 s |
| Worker (start, total, computation) | 5.3 s, 10.2 s, candidate generation 7.6 s; job wall 16.2 s | 5.8 s, 8.9 s, 6.1 s; wall 16.3 s |
| RETROSPECTIVE, window 30 s, top-5, algorithm 2.3.0 | inspected 444, eligible 151, candidates 644, queries 133 (88.1 %), unresolved eligible 18, ambiguous 180 | 204, 120, 507, 104 (86.7 %), 16, 154 |
| Exclusions | 1,964: TEMPORAL_OVERLAP_CONFLICT 1,671, NO_COMPATIBLE_VALID_EMBEDDINGS 293 | 1,191: 1,107 / 84 |
| Invalid co-present candidates | 0 | 0 |
| Comparison mode | unmasked fallback for 644/644 | 507/507 |
| `sync: true` in production | 403 | 403 |

Negative-gap exclusions are not a separate reason code: co-present pairs are excluded as
`TEMPORAL_OVERLAP_CONFLICT`; no candidate has a negative gap.

**Gap buckets (candidates).** `temporal_gap_seconds` = full-extent gap (query first-seen minus target last-seen over the
whole tracklet extent; the window is enforced on this). `genuine_temporal_gap_seconds` = query cutoff minus the target's
last *genuine* (non-synthetic) observation timestamp (diagnostic; different timestamp source).

| Bucket (s) | Daytime full / genuine | Night Trial 4 full / genuine |
|---|---|---|
| 0–2 | 74 / 74 | 81 / 81 |
| 2–5 | 88 / 87 | 77 / 77 |
| 5–10 | 134 / 135 | 114 / 114 |
| 10–15 | 88 / 88 | 81 / 81 |
| 15–20 | 103 / 103 | 66 / 66 |
| 20–30 | 157 / 156 | 88 / 88 |
| ≥ 30 | 0 / 1 | 0 / 0 |

Observation O-1: one daytime candidate (`trk_1175` → `trk_0007`) has full gap 29.979 s (inside the window) but genuine
gap 30.471 s; on this non-integer-fps video the two timestamp sources differ by ~0.5 s. Candidate semantics are
unchanged (window enforced on the full-extent gap); the genuine field is a diagnostic and must be labelled as such.
Reference night match (`match_5e40ba80`, scratch copy): 15–20 s 370 full / 366 genuine; 20–30 s 632 / 632.

### 18.4 Day vs night evidence (read-only diagnostic; no model, gate or threshold changed)

- Resolution dominates eligibility: the daytime camera sees smaller players (genuine bbox median 93 px vs 110 px
  Night Trial 4 vs 158 px night match) against the unchanged 96 px gate, so 66 % of daytime tracklets (293/444)
  have no eligible observation vs 41 % (84/204) for Night Trial 4.
- Stage 2b produced valid embeddings for only 47.5 % (day) and 65.3 % (Night Trial 4) of genuine Stage 9 rows vs
  96 % on the night match.
- Swin6 visibility masks are effectively unavailable everywhere (≤ 8 non-zero rows per job); every candidate uses the
  flagged unmasked fallback. Feature space is identical and verified across the three modern jobs.
- Candidate counts across these videos are **not** accuracy comparisons (different footage, durations, resolution and
  eligibility); real-match Re-ID accuracy remains `NOT_MEASURED`.

### 18.5 Recommended matches for Phase 4/7 work

| Purpose | Match | Why |
|---|---|---|
| Blind pilot ground-truth annotation | `match_a09ff1b0/job_d64aec91` (Night Trial 4) | shortest (103 s), 204 tracklets / 120 eligible, full lineage + evidence + memory |
| Small-player appearance analysis | `match_9eacf882/job_b582a02f` (daytime) | smallest players, 66 % appearance-ineligible tracklets |
| Motion and spatial cue experiments | `match_9eacf882/job_b582a02f` | the 293 appearance-ineligible tracklets can only be linked by motion/space |
| Long-gap reappearance evaluation | `match_5e40ba80/job_e9f2f4b9` (night, 302 s) | longest, 2,371 candidates incl. 370/632 in the 15–30 s bands |

## 19. Phase 4A result (2026-12-15): Swin6 visibility diagnostic and appearance-feature integrity

All probes ran on scratch copies (video, Stage 2/2b/9 Parquets, evidence, memory, runs); no file under
`data/sportsalgo_local/` changed. Scripts: `scripts/probe_bpbreid/p4a_visibility_probe.py` (24-sample model probe),
`p4a_crop_alignment.py` (D19), `p4a_feature_stats.py` (stored statistics, redundancy, similarity, small players).

### 19.1 Production call chain (verified by execution, not by name)

Stage 2b `src/exp_det_track/stage_2b_embed.run` → weights by `REID_BACKEND` → `REID_WEIGHT_REGISTRY`
(`bpbreid_swin6_candidate` → `models/reid/swin6_from_test2_220294995.pth.tar`, size/SHA verified) →
`_load_prtreid_model` (`_infer_arch_from_checkpoint` reads the embedded yacs config; `register_swin_b`
(`reid_swin_backbone.TimmSwinBackbone`, timm `features_only`, NHWC→NCHW); prtreid `build_model("bpbreid")`;
`prtreid.utils.load_pretrained_weights` — **non-strict**, discards unmatched keys, never reports missing ones) →
sequential `cv2.VideoCapture.read()` decode → `clamp_crop_box` → `_preprocess_crop` (resize 384×128, BGR→RGB,
ImageNet mean/std) → `model(batch)` (prtreid `BPBreID.forward`: pixel classifier → softmax part probabilities →
**binary** visibility = part wins the per-pixel argmax somewhere; parts pooled with the soft probabilities) →
`_extract_parts_and_visibility` (`embeddings['parts']` [B,6,512], `visibility['parts']` bool [B,6] → float) →
float16 → Parquet `embedding` (3,072) / `part_visibility` (6) + schema metadata. Evidence:
`identity/tracklet_crops` (`_feature_rows` reads both columns by `(frame_id, det_idx)`; `visibility_mask_status`
AVAILABLE / ALL_ZERO_UNAVAILABLE / INVALID_UNAVAILABLE) and `memory_sources.load_tracklet_evidence` (per-part L2
norm, same status) → memory replay samples / prototypes → `reconciliation.compare_tracklet_evidence` →
`reid_appearance.masked_cosine_with_unmasked_fallback` (masked mean cosine over parts with visibility > 0.5 on
**both** sides; none jointly visible → `"unmasked"` mean cosine over all 6 parts; mode recorded per candidate as
`comparison_modes`, `used_unmasked_fallback`, and an `ALL_ZERO_UNAVAILABLE` warning — no silent fallback). The
research `exp_det_track` identity modules (`candidate_generator`, `multi_cue_fusion`, `identity_reconciliation`) are
not on this path.

### 19.2 Checkpoint provenance (all three jobs: Stage 2b metadata `bpbreid_swin6_candidate`, `ed8820fe…`)

`swin6_from_test2_220294995.pth.tar` — 1,064,198,809 bytes, SHA-256 `ed8820feda35323a45b06dc905d210e1a6e048075b0206217d987465633902b0`
(matches the producer metadata and job config). Embedded config: backbone `swin_b`, `learnable_attention_enabled`
true, `testing_binary_visibility_score` true, parts 6, `dim_reduce_output` 512, pooling `gwap`, normalization
`identity`, masks `disk`/`pifpaf_maskrcnn_filtering`/`cc6`, `test_embeddings ['bn_foreg','parts']`, `data.sources
['market1501']` (as recorded in the file), epoch 120, stored rank1 1.0 / mAP 0.899. Runtime: prtreid 1.3.1, timm
1.0.30, numpy 1.26.4, OpenCV 4.10.0, CUDA RTX 4060 Laptop; probe load + 24 samples 18.4 s, peak VRAM 396 MB.
Loading report: 420 checkpoint tensors, **410 matched** (backbone, pixel classifier, pooling/dim-reduce, BN heads);
10 discarded = identity classifiers (class-count mismatch, unused at inference); 124 model params not loaded =
identity/team/role heads only (unused). **The checkpoint is not one of the session-29 swin6 checkpoints**
(`swin6_from_test2_390549449`, `swin6_from_test1_542081001`, 1,064,155,593 bytes) on which FINDINGS §32 recorded
"the in-domain visibility head WORKS"; those files are not on this machine.

### 19.3 Stored visibility (Stage 2b; `list<float16>`, size 6, values ∈ {0, 1}, no non-finite)

| | Night `5e40ba80` | Daytime `9eacf882` | Night Trial 4 `a09ff1b0` |
|---|---|---|---|
| Rows / valid | 85,857 / 81,691 | 55,826 / 24,257 | 40,886 / 25,058 |
| Non-zero rows (all valid) | 0 | 8 (part 0 only) | 2 (part 0 only) |
| Mean | 0 | 2.4e-5 | 8e-6 |
| Within-detection cosine between the 6 part embeddings (p5/p50/p95) | 0.998 / 0.9994 / 0.9998 | 0.996 / 0.998 / 0.9995 | 0.9985 / 0.9995 / 0.9998 |
| Random-pair mean part cosine (p5/p50/p95) | 0.20 / 0.44 / 0.88 | 0.24 / 0.48 / 0.81 | 0.33 / 0.58 / 0.87 |

Evidence and memory statuses equal the source rows (`ALL_ZERO_UNAVAILABLE` for 1,450 / 465 / 354 selected
samples); every reconciliation candidate in both Phase 3D runs records `unmasked`. The earlier
`data/experiments/c3_swin6_test1` output of the same checkpoint is also 0 / 8,185 valid rows non-zero.

### 19.4 Controlled probe (24 genuine observations: 8 per video, stratified by box height 97–386 px, incl. the stored non-zero rows)

Stage trace per sample — A raw `visibility['parts']` (torch.bool [1,6]), B pixel-classifier softmax [1,7,12,4],
C wrapper float, D float16, E stored value. **First loss point: A/B (inside the model).** In 22/24 samples the
background class wins the argmax at 100 % of the 48 feature-map cells (2 Night-Trial-4 samples: 97.9 %, part 0 wins
one cell → `[1,0,0,0,0,0]`, exactly as stored). Max softmax probability: background 0.74–0.85; each part 0.05–0.19.
C = D = E exactly wherever the frame decodes identically; night embeddings reproduce the stored ones with cosine
1.0000. (Daytime samples did not reproduce: the probe seeks frames, which is inaccurate on that video — see D19.)
Checkpoint weights explain it: pixel-classifier class-weight L2 norms background **0.476** vs parts **0.067–0.105**,
bias background +0.140 vs parts −0.011…−0.034 — the head learned to predict background, independent of input.
Continuous visibility (`testing_binary_visibility_score=false`) would yield ≤ 0.19 < the 0.5 masked threshold, so no
configuration flag recovers usable masks.

### 19.5 Classification

| Component | Class | Evidence |
|---|---|---|
| Checkpoint selection / integrity | VERIFIED_WORKING | registry size + full SHA = Stage 2b metadata |
| Model configuration (embedded) | VERIFIED_WORKING | used verbatim; probe dims 6×512 |
| Weight loading | VERIFIED_WORKING | 410/420; only unused classifier heads not loaded |
| Visibility head output | **UNSUPPORTED_BY_CHECKPOINT** | background argmax ~100 %; class-weight norms; 24/24 samples |
| Part semantics of the 3,072-d vector | **UNSUPPORTED_BY_CHECKPOINT** | 6 parts near-identical (cos ≥ 0.996) — effectively one 512-d descriptor ×6 |
| `_extract_parts_and_visibility` / thresholding / float16 / Parquet | VERIFIED_WORKING | C = D = E; bool→float exact |
| Evidence / memory visibility status | VERIFIED_WORKING | statuses equal stored rows; `ALL_ZERO_UNAVAILABLE` reported |
| Masked / unmasked similarity | VERIFIED_WORKING | abstain → flagged unmasked fallback; no silent fallback |
| Stored embedding set (`parts` only) vs checkpoint `test_embeddings [bn_foreg, parts]` | CONFIGURATION_MISMATCH | impact on discrimination NOT_MEASURED |
| Session-29 checkpoints' visibility head | INSUFFICIENT_EVIDENCE | files absent; claim not reproducible here |
| Evidence frame access on VFR video | **VERIFIED_DEFECT (D19)** | §19.6 |
| Media-time bases on VFR video | **VERIFIED_DEFECT (D20)** | §19.7 |
| Real-match Re-ID accuracy | NOT_MEASURED | no frozen ground truth |

**Root cause (confirmed):** the production Swin6 candidate checkpoint's pixel-classification (visibility) head is
degenerate — it predicts background everywhere — so binary part visibility is all-false and part pooling is
near-uniform. Nothing in the pipeline loses valid visibility. **No production code repair is recommended** for
visibility; `ALL_ZERO_UNAVAILABLE` + flagged unmasked fallback is the correct behaviour for this checkpoint. Real
part-aware matching requires a checkpoint with a trained part head (owner decision: obtain the session-29
checkpoints and re-run `p4a_visibility_probe.py` on them, or retrain with valid part masks) — not in scope.

### 19.6 D19 — evidence crops read from the wrong frame on variable-frame-rate video (VERIFIED_DEFECT, High)

- Source: `src/identity/tracklet_crops.py::_read_frame` (`capture.set(CAP_PROP_POS_FRAMES, frame_id)`; guard
  `get(CAP_PROP_POS_FRAMES) == frame_id + 1`), used by `extract_tracklet_crops`.
- Reproduction: `p4a_crop_alignment.py` on a scratch copy; compare a seek-read with a sequential read of the same index.
- Expected: the pixels of Stage 9 frame `frame_id` (Stage 1/2b decode sequentially). Actual: on the daytime H.264
  video (28.518 fps nominal, frame intervals 25–50 ms) seeks land −24…+6 frames away while OpenCV still reports the
  requested position, so the guard passes. **439 / 465 (94.4 %) published daytime evidence crops differ** from the
  correct-frame crop (median abs pixel difference 42/255) and sample timestamps are off by median −0.81 s
  (−1.66…+0.26 s). Controls: Night Trial 4 354/354 and night 1,450/1,450 byte-identical, timestamps exact.
- Impact: daytime evidence images, sharpness/JPEG gating, slot selection, contact sheets and evidence timestamps
  are unreliable. Appearance features are **not** affected (read from Stage 2b by detection key). Other seeking code
  (`core/frame_reader.py`, `detection/detect.py`, `preprocessing/video_inspector.py`) is outside the identity path
  and was not verified.
- Smallest repair (Task 4.1): read frames by one sequential decode pass (collect the shortlisted `(frame_id, det)`
  candidates for pending tracklets first, then decode forward once), never by frame-index seek; bump
  `CROP_SCHEMA_VERSION` so the evidence fingerprint invalidates existing checkpoints; regenerate the daytime evidence
  through the background job. Regression tests: a capture double whose seek returns a different frame must not
  change crops; CFR fixture output unchanged byte-for-byte; manifest SHA deterministic.

### 19.7 D20 — mixed media-time bases (VERIFIED_DEFECT on VFR video; explains O-1)

Time bases: tracklet index / Stage 9 extents / genuine-retention index = `frame_id / container fps`; evidence
sample timestamps = decoder PTS after a seek (`decoder_pts`, else `frame/fps`); `TrackletSpanSummary` takes
min/max over **both** (evidence PTS and index extent); `genuine_temporal_gap_seconds` = query `first_seen`
(mixed) − last genuine `frame/fps`. On the daytime video true PTS − `frame/fps` ranges −0.25…+1.54 s (median
+0.69 s); on the 30 fps videos it is exactly 0. Together with D19's wrong-frame PTS this produces the 29.98 s
(full) vs 30.47 s (genuine) discrepancy. Separate task (4.2, after 4.1): one sequential pass per job writes a
frame→PTS table; tracklet index, retention, evidence and spans use it; bump the reconciliation algorithm version
(window decisions near 30 s can change on VFR video). No temporal semantics changed in 4A.

### 19.8 Appearance discrimination (unlabelled; no accuracy claim)

| Candidates (RETROSPECTIVE) | Night `recon_307649e7…` | Day `recon_02ff792d…` | Night Trial 4 `recon_68bfb300…` |
|---|---|---|---|
| Similarity p5 / p25 / p50 / p75 / p95 | 0.660 / 0.794 / 0.859 / 0.915 / 0.963 | 0.521 / 0.735 / 0.802 / 0.843 / 0.896 | 0.683 / 0.749 / 0.807 / 0.872 / 0.929 |
| Top-1 − top-2 margin p10 / p50 / p90 | 0.002 / 0.014 / 0.050 | 0.004 / 0.025 / 0.085 | 0.003 / 0.019 / 0.082 |
| Multi-candidate queries with margin < 0.02 | 297 / 475 (62.5 %) | 57 / 132 (43 %) | 55 / 103 (53 %) |
| Ambiguous candidates | 804 / 2,371 | 180 / 644 | 154 / 507 |

Scores are concentrated and margins small: appearance alone rarely separates the top candidates, consistent with a
single global descriptor without part masking. Differences between videos are not attributable to day/night alone
(resolution, eligibility, player count and duration differ).

### 19.9 Small-player evidence (daytime)

Genuine Stage 9 rows by box height (rows / valid Stage 2b embeddings): <48 px 3,364/0 · 48–64 5,803/0 · 64–80
8,446/18 · 80–96 8,544/716 · 96–128 10,397/9,785 · 128–192 8,953/8,940 · ≥192 4,157/4,156. Stage 2b's own
`REID_MIN_BBOX_H` gate (raw NMS box) already skipped 31,569 daytime rows (`below_min_height`). 293 / 444 tracklets
have no genuine row ≥ 96 px (max height 80–96: 74, 64–80: 131, < 64: 88); 30 of the no-eligible tracklets do have
a valid embedding (raw-vs-smoothed box height), but none has a row ≥ 96 px. **Lowering only the evidence gate to 80
or 64 px would not add appearance evidence**: those detections have no Stage 2b embedding. Evaluating 80/64 px would
need (1) a Stage 2b re-run for those detections with a lowered producer gate (GPU, owner-authorised), (2) independently
labelled identities on the daytime match, and (3) a pre-registered comparison of retrieval quality per height band.
The 96 px policy is unchanged.

### 19.10 Multi-cue readiness (research components, not on the production path)

- `candidate_generator.estimate_tracklet_velocity` / `build_tracklet_summary`: Theil–Sen terminal velocity in
  **px/frame** over genuine observations, entry/exit boxes — reusable as shadow features with reliability flags; assumes
  uniform frame time (breaks on VFR without D20); `fps` default 25 must be passed explicitly.
- `multi_cue_fusion.MultiCueFeatureExtractor`: spatial (IoU / displacement), motion (velocity consistency, direction
  cosine), temporal, quality features — pixel space, **no camera-motion compensation or calibration** (only Stage 7
  optical-flow backfill estimates motion), so displacement-based plausibility is not physically meaningful on panning
  footage; no impossible-motion thresholds should be derived from raw pixels.
- `identity_reconciliation.ComponentConflictValidator` (transitive hard cannot-link check) and
  `BipartiteAssignmentSolver`: small and directly reusable (Phase 5).
- Team affiliation: not available (no production team classifier; the checkpoint's team/role heads are not loaded;
  rosters have 0 players). Jersey numbers: research OCR probes only (`scripts/probe_bpbreid/jersey_*`), no production
  cue. Boundary entry/exit: derivable from Stage 9 boxes vs frame size; not implemented.

## 20. Phase 4.1 result (2026-12-15): D19 fixed — frame-accurate sequential evidence extraction

### 20.1 Root cause and fix

Root cause (audit §19.6): `tracklet_crops._read_frame` reached each candidate frame with
`VideoCapture.set(CAP_PROP_POS_FRAMES, frame_id)`; on variable-frame-rate H.264 the decoder returned another frame
while `get(CAP_PROP_POS_FRAMES)` still reported `frame_id + 1`, so the guard passed. Stage 1 (`_FrameDecodeThread`)
and Stage 2b number frames by sequential `read()` from 0.

Fix (`src/identity/tracklet_crops.py`): `_read_frame` removed. New `iter_requested_frames(capture, frame_ids)`
decodes forward with `read()` only, counting from 0, and yields each requested frame with the decoder timestamp of
*that* frame; once the decoder stops, every remaining request yields `None` (explicit `FRAME_DECODE_FAILED`, no
neighbouring-frame substitution, no further counting). `extract_tracklet_crops` now builds all pending shortlists
first (no pixels needed), runs **one** sequential pass for the job, evaluates quality gates / JPEG on the correct
frame (`_evaluate_crop(candidate, frame, pts, fps, policy)`), and finalises each tracklet (select, write, checkpoint)
as soon as the decoder passes its last shortlisted frame, so only crops of still-open tracklets are held in memory.
Selection policy, 96 px gate, confidence, sharpness, crop limit, synthetic exclusion, embeddings and visibility are
unchanged.

### 20.2 Provenance, schema and invalidation

- `EvidenceManifest.extraction_algorithm` (new, in the hashed content): `sequential_decode_v2` for corrected evidence;
  manifests written before 4.1 have no field and read as `frame_index_seek_v1` (still loadable).
- `CROP_SCHEMA_VERSION` 1.0.0 → 1.1.0 and the algorithm are in the checkpoint fingerprint: seek-era checkpoints live
  under another fingerprint and are never reused. `_reusable_manifest` refuses `frame_index_seek_v1` manifests.
- The generation job's submission fingerprint includes `{algorithm, crop_schema}`, so a completed seek-era job never
  satisfies a new submission (new execution instead of 200 `REUSED_COMPLETED`).
- The corrected manifest has new bytes → memory inputs change → memory refresh (FULL_REBUILD); old reconciliation
  runs report `STALE_EVIDENCE_MANIFEST` (root cause); historical runs, crops and checkpoints are kept.
- D15 preserved: timings stay out of the manifest; identical inputs → identical SHA (verified across a scratch copy,
  the background job and an in-process re-run: `46a26898…` three times).
- Night evidence (CFR, verified exact in §19.6) keeps `frame_index_seek_v1` provenance and stays usable by memory and
  reconciliation; it is **not** relabelled as corrected. Migration policy: the next generation submission for those
  jobs re-extracts with `sequential_decode_v2` (expected byte-identical crops, as shown for Night Trial 4 below).

### 20.3 Tests (`tests/test_evidence_frame_alignment.py`, 7) and replaced test

Real MP4 fixture with unique per-frame texture and a blank frame; every published crop checked against an
independent sequential decode. `SeekLyingCapture` reproduces the measured VFR defect (seek lands 3 frames early while
reporting the requested index; no ffmpeg/PyAV is available to author a true VFR file): the old seek logic returns
wrong pixels, the extractor performs 0 seeks, one capture and ≤ N+1 reads, and all crops match. Also covered: CFR
alignment, detection-key / bbox / Stage 2b correspondence, shared frames, sparse frames, input-order independence and
deterministic SHA, missing frame (no substitution, `FRAME_DECODE_FAILED`), BLURRY gate on the correct (blank) frame,
synthetic-only, seek-era manifest/checkpoint/job non-reuse, and memory → STALE / run → `STALE_EVIDENCE_MANIFEST` on
publication. `test_video_evidence_sampling.py::test_crop_seek_rejects_wrong_frame_position` (tested the removed
seek guard) was replaced by `test_crop_frames_are_read_sequentially_without_substitution`. Restart/resume:
`test_identity_generation_jobs.py::test_c_d_i…` (killed real worker, resume, no duplicates, SHA equality) passes on
the new path.

### 20.4 Scratch-copy validation (daytime, before touching the real store)

Production API + runner + worker on a scratch copy: 202 in 0.149 s; worker 103.6 s (sources 75.4 s, tracklet
evidence 21.0 s vs 87.3 s with seeks); 472 crops; memory READY; old run `STALE_EVIDENCE_MANIFEST`; new run HEALTHY.
Independent sequential verification (`p4a_crop_alignment.py`): **472 / 472 exact, 0 wrong frame, 0 unverifiable**,
timestamps = sequential decoder PTS exactly; 0 detection-key / bbox mismatches; 0 synthetic samples. In-process
measurement: exactly **2,652 decoder reads for 2,652 frames** (one pass, 0 seeks); Python allocation peak 70.3 MB
(tracemalloc; process peak working set not measured — the venv launcher stub hides the worker process).

Night Trial 4 (CFR) scratch regression: corrected extraction 54.2 s, 354 → 354 crops, tracklets and crop SHAs
identical, only `extraction_algorithm` differs; 354/354 aligned. Night `5e40ba80`: not regenerated (1,450/1,450 exact
in §19.6).

### 20.5 Operational daytime regeneration (`match_9eacf882/job_b582a02f`, authorised)

Pre-flight: 0 review events, 0 ground-truth files; backup of the previous derived state at
`matches/match_9eacf882/identity_backups/pre_phase41_seek_v1/` (outputs identity dir, identity memory, identity jobs,
latest-run pointer; 17 MB); 159 protected files hashed. Generation job `igj_78b808e0bc5fc4df9ac6` (202 in 0.14 s,
worker 122.4 s: sources 91.2, tracklet evidence 23.6, validation 2.3, index 1.6, memory 3.6) → manifest
`46a26898221e7d33…` (`sequential_decode_v2`), identical to the scratch run. Verification on the real store:
472 / 472 exact, timestamps exact. Reconciliation job → `recon_ba0e1c143aacf1cd` (job 17.5 s; worker 10.7 s), HEALTHY /
CURRENT; previous `recon_02ff792dbc41377d` = `STALE_EVIDENCE_MANIFEST` (kept). After: protected hashes unchanged
(videos, Stage 1–9, lineage, pipeline manifests, reviews, roster, knowledge, preprocessing, references, models),
0 files removed, changes only in the daytime match's identity jobs / memory / reconciliation / locks / job identity
outputs.

| Daytime | Phase 3D (seek) | Phase 4.1 (corrected) |
|---|---|---|
| Evidence manifest | `609cd706…` `frame_index_seek_v1` | `46a26898…` `sequential_decode_v2` |
| Crops / wrong-frame crops | 465 / 439 | 472 / 0 |
| READY / NO_ELIGIBLE tracklets | 151 / 293 | 151 / 293 (no tracklet changed status) |
| Selected observations | — | 252 kept, 213 removed, 220 added |
| BLURRY / temporal-diversity / appearance-diversity / crop-limit rejections | 78 / 601 / 147 / 82 | 7 / 626 / 169 / 99 |
| Memory | `17759c7e…`, quarantine 758, replay 465 | `8e6df412…`, quarantine 765, replay 472 |
| Candidates / queries / coverage | 644 / 133 / 88.1 % | 644 / 133 / 88.1 % |
| Candidate pairs common / replaced | — | 496 / 148 (score Δ median 0.0, max 0.19; rank changed on 259 common) |
| Ambiguous | 180 | 186 |
| Exclusions (overlap / no-embedding) | 1,964 (1,671 / 293) | 1,898 (1,605 / 293) |
| Co-present candidates | 0 | 0 |
| Full-extent gap buckets 0–2/2–5/5–10/10–15/15–20/20–30/≥30 | 74/88/134/88/103/157/0 | 69/95/132/97/96/155/0 |
| Genuine gap buckets (same order) | 74/87/135/88/103/156/1 | 63/90/139/96/96/153/7 |
| Generation worker / reconciliation job | 163 s / 16.2 s | 122 s / 17.5 s |

Changes come from correct pixels (quality gates, slot selection) and correct decoder timestamps entering tracklet
spans; they are not an accuracy measurement (`NOT_MEASURED`).

### 20.6 Remaining D20 dependency (not changed in 4.1)

Evidence timestamps are now the decoder PTS of the correct frame; tracklet-index extents, genuine-retention and the
window still use `frame_id / fps`. On this VFR video those differ by −0.25…+1.54 s (median +0.69 s), and
`TrackletSpanSummary` mixes both (min/max), which shifts overlap exclusions (−66) and produces 7 candidates whose
*diagnostic* genuine gap exceeds 30 s while the enforced full-extent gap stays ≤ 30 s. Phase 4.2 needs: a per-job
frame→PTS table from one sequential pass (the same `iter_requested_frames` order), used by `tracklet_layer`
(extents), `_build_genuine_retention`, `_extract_tracklet_span` and evidence timestamps; a reconciliation algorithm
version bump; re-runs on the three matches. CFR videos are unaffected (PTS = frame/fps exactly).

## 21. Phase 4.2 result (2026-12-15): D20 fixed — one authoritative media clock, genuine-gap short window

### 21.1 Root cause and consumer map (before)

| Consumer | Time base before 4.2 |
|---|---|
| `tracklet_layer` first/last timestamps (tracklet index) | `frame_id / container fps` |
| Evidence sample `timestamp_seconds` | decoder PTS (correct frame since D19) |
| Memory replay samples (rolling cache) | evidence capture PTS |
| `GenuineRetentionIndex` (anchors, segments, as-of lookup) | `frame_id / fps` |
| `_extract_tracklet_span` (spans, overlap, full-extent gap) | min/max over **both** evidence PTS and index `frame/fps` |
| Query cutoff | span `first_seen` (mixed; includes a synthetic head) |
| `genuine_temporal_gap_seconds` | cutoff (mixed) − last genuine (`frame/fps`) |
| Canonical timeline / GT gap buckets | tracklet-index timestamps (else `frame/fps`) |

On VFR video `frame/fps` and decoder PTS differ by up to 1.54 s (daytime), so overlap, retention, cutoffs and gaps
were computed on two clocks at once; on CFR video both are identical.

### 21.2 Architecture

- `src/identity/media_clock.py`: `build_media_timestamp_index` decodes the video once sequentially (Stage 1/2b
  numbering, `read()` from 0) and records `CAP_PROP_POS_MSEC` per frame into `outputs/<job>/identity/media_timestamps.json`
  (schema 1.0.0; match, job, recorded video SHA-256 + size, decoder/backend provenance, frame count, raw origin,
  origin-normalised ms rounded to 1e-6, CFR/VFR classification, validation, `content_sha256`). Validation: finite,
  strictly increasing (repeated / backward counted), frame count = recorded count, source binding. Only a verified
  index is published; failures return explicit reasons (`VIDEO_NOT_DECODABLE`, `NON_FINITE_TIMESTAMPS`,
  `BACKWARD_TIMESTAMPS`, `REPEATED_TIMESTAMPS`, `FRAME_COUNT_MISMATCH`).
- `resolve_media_clock` → `MediaClock` (`seconds(frame)`, `frame_at_or_before(t)`): `DECODER_PTS_VERIFIED` when a
  valid index is bound to this match/job/video (checksum, scope, source re-checked), otherwise
  `NOMINAL_FPS_UNVERIFIED` with a reason (`NO_TIMESTAMP_INDEX`, `INDEX_SOURCE_MISMATCH`, `INDEX_SCOPE_MISMATCH`,
  `INDEX_CHECKSUM_MISMATCH`, `INDEX_BUILD_…`). The nominal clock is used everywhere consistently and is recorded in
  memory/run provenance — never presented as verified. Frames beyond the decoded stream map to NaN (no extrapolation).
- Builders: the generation workflow (`media_timestamp_index` progress stage, before the tracklet index) and the
  background reconciliation worker (`ensure_media_timestamp_index` before prerequisites). The reconciliation engine
  and memory only read it.
- Consumers now on the clock: tracklet index first/last times (6-decimal when verified; frame-count durations stay
  nominal and are labelled so), `GenuineRetentionIndex` (accepts a clock; a float FPS still works as a nominal clock),
  memory replay samples (`timestamp_seconds` = clock time, `capture_timestamp_seconds` kept, `media_clock_status`),
  spans (`_clock_span`: sample, index-extent and genuine-extent frames → one clock; new `first/last_genuine_timestamp`),
  query ordering and cutoffs, gaps, `evidence_timestamp_mismatches` (capture PTS − origin vs clock, recorded per run).
  Canonical timeline / GT consumers read the tracklet index and inherit the clock once the index is regenerated.

### 21.3 Semantics and window policy (reconciliation 2.4.0)

Full extent (genuine + synthetic) keeps conservative overlap/order protection and `temporal_gap_seconds` (query full
start − target full end). Query reappearance = first **genuine** observation; rolling cutoff = that time (bounded by
`as_of` in CAUSAL); retention anchor = last genuine observation known at the cutoff; `genuine_temporal_gap_seconds`
= query first genuine − target last genuine. Short-term eligibility requires the full-extent check **and** the
genuine gap ≤ window (inclusive, 1e-9); an explicit `GENUINE_GAP_EXCEEDS_SHORT_WINDOW` exclusion backs the retention
expiry. Public field names keep their meanings; the genuine field is now measured from the genuine query start.
Versioning: algorithm 2.4.0 (old runs `STALE_ALGORITHM_VERSION`); run input signature + manifest carry
`media_clock` provenance and `short_window_gap_basis: GENUINE_OBSERVATION`; memory inputs include the index file
(publishing/changing it makes memory STALE → refresh); generation job fingerprint includes the media-clock schema.
Evidence images and manifests are unchanged (crops are not regenerated for timestamp metadata).

### 21.4 Tests

`tests/test_media_clock.py` (12): CFR index on a real MP4 (exact k/25, inverse lookup, no extrapolation,
deterministic bytes); VFR controlled decoder (decoder times, not k/fps); invalid timestamps ×5 (explicit, not
published, nominal with reason); source/scope/checksum binding; evidence capture times = clock; 18 s eligible; 30.0 s
inclusive, one frame above excluded; synthetic tail + synthetic query head (full 24.5 s, genuine 30.5 s) excluded;
full-extent overlap excluded; CAUSAL no future observations; shared VFR clock across memory replay, spans, retention
and gaps, memory STALE and old run not CURRENT after publishing. Negative control against the 4.1 engine: algorithm
2.3.0 admitted the synthetic-tail pair (reported genuine gap 29.5 s, true 30.5 s) and memory stayed READY after the
index changed. Fixture correction: `test_shadow_reconciliation::test_long_gap_15s_20s_30s_boundary…` placed frame 10
at 5.0 s on 30 fps (only valid under mixed clocks); three sample frames now equal `round(t × 30)`, assertions unchanged.
No ffprobe / PyAV / working Media-Foundation backend is available, so no independent second decoder could
cross-check the decoder timestamps (limitation; validation is internal consistency + frame count + CFR exactness).

### 21.5 Three-match results (scratch, then operational; identical where the inputs are identical)

| | Night `5e40ba80` | Daytime `9eacf882` | Night Trial 4 `a09ff1b0` |
|---|---|---|---|
| Index | VERIFIED, CFR, 9,049 frames, `154c748d…`, 109 KB, 35 s | VERIFIED, **VFR**, 2,652 frames, `fb0bb84c…`, 22 KB, 13.6 s | VERIFIED, CFR, 3,103 frames, `73a8ace2…`, 36 KB, 14.6 s |
| Frame interval min/median/max (ms) | 33.333 / 33.333 / 33.333 | 25 / 34 / 50 | 33.333 / 33.333 / 33.333 |
| Max deviation from `frame/fps` | 0.0 s | 1.544 s | 0.0 s |
| Evidence capture vs clock | 1,450 / 1,450 equal (seek-era provenance kept) | 472 / 472 equal | 354 / 354 equal (seek-era kept) |
| Tracklet index vs clock (before → after) | 0.0003 s rounding (index not regenerated) | 1.544 s → 0.0 s (regenerated) | 0.0003 s rounding (not regenerated) |
| Run (operational) | `recon_ccaa6d67f57ca589` | `recon_faf4149d73b73df5` | `recon_481f6a29feb85df6` |
| Candidates / queries / coverage | 2,371 / 477 / 97.5 % (baseline same) | 644 / 133 / 88.1 % (same) | 507 / 104 / 86.7 % (same) |
| Ambiguous | 804 (804) | 190 (186) | 154 (154) |
| Exclusions (overlap / no-embedding) | 4,062 (4,038 / 24); baseline 4,035 | 1,982 (1,689 / 293); baseline 1,898 | 1,200 (1,116 / 84); baseline 1,191 |
| Genuine gap > 30 s / co-present | 0 / 0 | 0 / 0 (baseline 7) | 0 / 0 |
| Membership vs baseline run | no stored baseline run (counts equal) | 620 common, 24 removed, 24 added | 507 / 507 identical |
| Gap buckets 0–2/2–5/5–10/10–15/15–20/20–30/≥30 (full = genuine) | 403/284/365/317/368/633/1 (the 1 is exactly 30.0 s, inclusive) | 74/93/132/102/85/158/0 | 81/77/114/81/66/88/0 |
| Memory revision | `fb6f1eb3…` | `0d3f1e72…` | `8d33e79e…` |
| Reconciliation job wall (operational) | 77.0 s (incl. index build + memory rebuild) | 12.3 s (+ generation 28.4 s, evidence reused) | 25.4 s (incl. index + memory) |

Extra overlap exclusions (+27 / +84 / +9) come from cutting queries at their first genuine observation: more
full-extent overlaps are checked. **The seven daytime candidates** (baseline genuine gap 30.2–30.9 s): 2
(`trk_1175→trk_0007`, `trk_1870→trk_0767`) are no longer retrieved — their genuine gap on the correct clock exceeds
30 s; 5 remain eligible because their true genuine gaps are 29.5–29.9 s (the old values mixed clocks).

### 21.6 Operational migration

Pre-flight: 0 reviews / 0 ground-truth files on all three matches; backups at
`matches/<m>/identity_backups/pre_phase42_mixed_clock/` (38 / 24 / 11 MB); 159 protected files hashed. Daytime:
generation job `igj_46b2f21fb2f25119a450` (evidence manifest reused unchanged — 444 tracklets reused, 0 processed,
SHA `46a26898…`; index + tracklet index + memory rebuilt) then reconciliation `irj_e49fd67eed0a96a3e5e7`. Nights:
reconciliation jobs with `ensure_prerequisites` (`irj_f278af6e…`, `irj_8ad25fd2…`), run IDs identical to the scratch
runs. After: protected hashes unchanged, 0 files removed, changes only under the three matches' identity jobs /
memory / reconciliation / locks / job identity outputs (night: only the new index file there); all old runs kept
(`STALE_ALGORITHM_VERSION`).

### 21.7 Remaining limitations

No independent decoder cross-check (above). Night tracklet indexes keep `frame/fps` values (exactly equal on CFR up to
3-decimal rounding) until their next generation run; night evidence keeps `frame_index_seek_v1` provenance.
Frame-count durations (`observed_duration_s`, `span_duration_s`, player analytics) remain nominal frame counts / fps.
CAUSAL is still review-constrained offline replay. Real-match Re-ID accuracy `NOT_MEASURED`.

## 22. Phase 5 result (2026-12-15): persistent canonical identity store, global conflict validation, D5 recovery

### 22.1 Starting point

Phase 1 provided the contracts (`CanonicalIdentity`, `TrackletIdentityResolution`, states, `allocate_canonical_identity_id`)
and the allocation `CanonicalIdentityLedger`, both tested (T-1.2a–f), but nothing projected membership: canonical views
were roster-only (`decisions.json` grouped by roster player), an anonymous group could not exist, link / cannot-link /
merge / split / assign events were read only as pairwise memory relations (Task 2.3) or reported as
`DEFERRED_TO_CANONICAL_STORE_PHASE_5`, and `decisions.json` could not be rebuilt (D5). No second model or event schema
was introduced; Phase 5 projects the Phase 1 contracts.

### 22.2 Architecture (`src/identity/canonical_store.py`)

- **Projection, not authority.** `project_canonical_identities(match, events, universe, active_players, observations)` is
  pure and deterministic. `CanonicalIdentityStore.compute()` feeds it the match audit (`parse_identity_event_log`), the
  active roster (`read_active_players`), the tracklet universe and a shared Stage 9 observation index. A rebuild never
  writes events.
- **Tracklet universe.** Stage 9 of every completed CV job of the match: complete `TrackletRef`s
  (`job_id`, `trk_XXXX`, integer `source_track_id`). `job_A/trk_0015` and `job_B/trk_0015` are different nodes.
- **Observation index.** One read of Stage 9 (`track_id`, `frame_id`, `is_synthetic`) per job, cached per Stage 9
  checksum. It holds the full extent, the sorted genuine frames (`is_synthetic is False`) and the job's media clock
  (Phase 4.2) for member times. Synthetic rows never count as genuine evidence.
- **Replay.** Events are applied in log order. Recognised events that cannot be applied become explicit `issues`:
  - Reference and scope problems: `DUPLICATE_EVENT_ID`, `MATCH_SCOPE_MISMATCH`, `UNRESOLVED_TRACKLET_REFERENCE`, `UNSUPPORTED_CROSS_JOB_PAIR`.
  - Identity and roster problems: `UNKNOWN_CANONICAL_IDENTITY`, `CANONICAL_IDENTITY_NOT_ACTIVE`, `ROSTER_PLAYER_NOT_ACTIVE`, `SUBJECT_NOT_IDENTITY_MEMBER`.
  - Split problems: `DEPARTING_MEMBER_NOT_IN_IDENTITY`, `SPLIT_WOULD_EMPTY_SOURCE`, `SPLIT_BLOCKED_STILL_CONNECTED`.
  - Revoke problems: `REVOKE_*`.

  Unreadable rows and an incomplete trailing line are listed in `unreadable_events`, and `history_status` becomes
  `INCOMPLETE_UNREADABLE_EVENTS`.
- **Active edges.** These are:
  - `link_tracklets` (same job);
  - `merge_identities`;
  - `assign_identity_to_roster`;
  - the latest legacy roster binding per tracklet (`confirm` / `manual_assign` / `reassign`, cleared by `reject` / `mark_unknown` / `defer`). This is the same latest-wins rule as `decisions.json` and `_decision_projection`.

  Tracklets bound to the same active roster player share a component (same-match, cross-job allowed). Cannot-links are constraints, not edges.
- **Allocation (unchanged Phase 1 semantics).** IDs and display numbers come only from the ledger.
  - **Component recomputation.** Components are recomputed after every event. A component qualifies when it has two or more tracklets, or one tracklet plus a roster player.
  - **Growth and binding.** Growth keeps the ID and number, and so does roster binding.
  - **Merge.** The earliest-allocated identity survives. The absorbed identity becomes `SUPERSEDED` and is listed as an alias with its number.
  - **Retirement.** An identity whose members all left is retired. Its number is never reused.
  - **Home part.** An identity whose members end up in several components keeps its *home* part. That is the part holding its bound roster player, else the part with its earliest-joined member (for `split_identity`, the earliest-joined *remaining* member).
  - **Other parts.** Other parts get identities allocated by the causing event (`<event_id>`, then `<event_id>#2`, …).

  Membership changes update only the projection revision.
- **Split and revoke.**
  - **Split.** `split_identity` suppresses the active link/merge edges between the departing and remaining members, so an obsolete link cannot rejoin them. If they stay connected (for example both bound to the same roster player), the split is refused with `SPLIT_BLOCKED_STILL_CONNECTED`. Roster bindings follow the human events that support them.
  - **Revoke.** `revoke` withdraws one earlier link / cannot-link / assign / merge / split (same match and job; the subject must be part of the target). Revoking a split restores its suppressed edges, and the parts re-merge into the source.
  - **Legacy rows.** Legacy review rows are corrected by later review rows, not by `revoke`.
- **Validation.** It runs on the final components and is never auto-resolved. Any conflict makes the identity
  `AMBIGUOUS` with `trusted = false` and no `roster_player_id`. Conflicts are:
  - `CANNOT_LINK_VIOLATION`: transitive, through the existing `ComponentConflictValidator`; every violation is listed with its cannot-link event ID and the link path event IDs.
  - `ROSTER_BINDING_CONFLICT`: two roster players in one component.
  - `ROSTER_REJECTION_VIOLATION`: a tracklet bound to a player it was rejected for.
  - `GENUINE_CO_PRESENCE`: exact intersection of genuine frames, any pair in the component, with the path event IDs and the `acknowledged` flag recorded. Acknowledgement never clears it.
  - `FULL_EXTENT_OVERLAP_GENUINE_UNVERIFIED`: an overlap when the job has no synthetic flag (conservative).

  Warnings that do not change the state are:
  - `FULL_EXTENT_OVERLAP_SYNTHETIC_ONLY`;
  - `CROSS_JOB_ALIGNMENT_UNVERIFIED`: jobs from different source videos, so frames are not compared and `temporal_validation_status = PARTIAL`;
  - `TEMPORAL_EVIDENCE_UNAVAILABLE`.

  The 30 s rolling window is not an identity constraint. A 60 s authorised link is PROVISIONAL.
- **States.** `VERIFIED` means exactly one active roster player and no conflicts. `PROVISIONAL` means no roster binding
  and no conflicts. `AMBIGUOUS` means any conflict. A tracklet in no identity resolves to `UNKNOWN`. No event is
  fabricated to create UNKNOWN rows.

### 22.3 Persistence, publication and recovery

- **Layout.** Projections are stored as `matches/<m>/identity_canonical/<revision>/identities.json` plus `manifest.json`, and `identity_canonical/active.json`.
- **Revision.** The revision is the SHA-256 of these dependencies:
  - the schema and algorithm versions (1.0.0 / 1.0.0) and the match;
  - the event-log SHA;
  - the active-roster digest;
  - per job: the Stage 9 SHA, the media-timestamp-index SHA and the source video SHA.
- **Content hash.** The content is canonical JSON with sorted keys and no timestamps; `content_sha256` covers all of it. Volatile data (created_at, build seconds) is only in the manifest.
- **Rebuild.** `rebuild()` computes outside the lock, then revalidates every dependency under `identity_write_section` (existing lock order). It publishes identities → manifest → active pointer, and retries when an input changed; after `max_attempts` it raises a conflict and publishes nothing.
  - Identical inputs return `UNCHANGED` without writing.
  - Existing revision directories are kept, and a byte-identical `identities.json` is never rewritten.
- **Load.** `load()` verifies the pointer → manifest SHA → content SHA → scope/revision.
  - It reports `NOT_BUILT`, `CORRUPT` (with the error), `STALE` (inputs changed) or `READY`.
  - Corrupt, missing or partial projections never read as READY.
- **Read paths.** `current()` and `canonical_lookup()` use the persisted projection when READY, otherwise an in-memory (`EPHEMERAL`) projection of the current inputs. They write nothing and take no lock.
- **Startup.** `recover_identity_projections` (FastAPI startup; disable with `SPORTSALGO_IDENTITY_STARTUP_REPAIR=0`) does two things:
  - It repairs `decisions.json` where it diverges from the audit.
  - It rebuilds a canonical projection only where one was already published and is now not READY.

  Matches that never had a canonical projection are not migrated, so operational matches stayed untouched (verified: 14,596 files, identical size and mtime).

### 22.4 D5: what is resolved and what is not

- **Resolved by Phase 5.**
  - **Derived projection.** `decisions.json` is treated as a derived projection.
  - **Rebuild function.** `rebuild_decisions_from_audit(match, job_id=None, repair=False)` replays schema-1 rows exactly as `submit_identity_decision` writes them. The rebuilt file is byte-identical to the writer's output (tested after a real submission).
  - **Detected states.** It detects:
    - `MISSING`, `DIVERGENT` and `UNREADABLE_PROJECTION` projections;
    - `ORPHAN_PROJECTION_WITHOUT_HISTORY` (reported, never deleted);
    - a `LAGGING` or `DIVERGENT` job-level audit mirror.
  - **Repair.** Under the writer lock, after re-reading the audit, it rewrites the projection and appends the missing mirror suffix. A malformed non-trailing audit line gives `CORRUPT_AUTHORITATIVE_HISTORY` and nothing is written. The match audit is never modified.
  - **Startup repair.** It covers a crash after the authoritative append.
- **Still open (Phase 6 write ordering).**
  - `submit_identity_decision` still calls `save_review` before appending the audit. A crash between the two leaves a legacy review record without an audit row (the audit remains authoritative; projections ignore it).
  - It does not newline-terminate the log before appending after a torn write. A torn trailing line followed by a new append would merge two rows.
  - Projections do not yet record `last_event_id` for lag detection on every read.

  D5 is therefore **partially resolved**.

### 22.5 Integrations

- **Legacy compatibility.**
  - **Unchanged views.** `decisions.json`-based views are unchanged. `canonical_player_id` still means the roster player.
  - **Additive fields.**
    - Workspace: `canonical_identities`, and per card `canonical_identity_ids` / `canonical_identity_states`.
    - Associations: `canonical_identity_id`, `display_player_number`, `canonical_identity_state`.
    - Summary: `canonical_identity_count`, `provisional/verified/ambiguous_canonical_identities`, `canonical_projection_status/revision`.
  - **Equality and divergence.** For legacy-only logs, the VERIFIED membership equals the decisions-based roster grouping (T-5.9). The one deliberate divergence is a legacy confirmation with genuine co-presence (acknowledged overlap). The decisions view still lists it; the canonical store reports AMBIGUOUS.
- **Reconciliation.**
  - **Read-side enrichment only.** Stored runs, run IDs and ranking are unchanged. Candidates gain:
    - `source_` / `target_canonical_identity_id`, `_state` and `_display_player_number`;
    - `target_canonical_roster_player_id` (VERIFIED only), `target_canonical_trusted` and `same_canonical_identity`;
    - `canonical_reference` (projection status, source and revision).
  - **Ambiguous targets.** An AMBIGUOUS target adds the `AMBIGUOUS_TARGET_IDENTITY` blocked reason.
  - **Never confirms.** Nothing is confirmed or enrolled.
  - **Real runs.** Order, IDs, scores, eligibility and gaps are identical on all three real runs.
- **Overlay.** `resolve_overlay_identity_map` reads the canonical store.
  - **VERIFIED.** The roster player (direct review or identity membership) plus `P<n>`.
  - **PROVISIONAL.** `P<n> (unverified)`; never a name, and one colour per identity.
  - **AMBIGUOUS.** `P<n>? CONFLICT`, in a fixed conflict colour.
  - **UNKNOWN.** The raw label, or an unverified candidate as before.
  - **Kept and added.** Stage 9 track IDs are kept. New counters are additive. The renderer label/colour logic is extracted into `identity_label_lines` / `identity_box_color`, and the Stage 9 files are never written.
- **Gallery trust boundary.**
  - **Admission source.** Memory still admits only legacy roster confirmations (schema-2 links never promote evidence).
  - **Conflict gate.** Confirmed tracklets whose canonical identity is AMBIGUOUS are quarantined (`CANONICAL_IDENTITY_CONFLICT`) and listed in `canonical_gallery_exclusions`. That key is digested only when non-empty, so memory revisions of matches without conflicts are unchanged.
  - **Refresh.** A change in that set forces a full rebuild (`CANONICAL_CONFLICT_SET_CHANGED`) instead of a decision-only refresh. The `conflict` case of `test_memory_refresh.py::test_a_t26…` now expects this for its second step; its incremental = full assertions are unchanged.

### 22.6 Fixture acceptance (A–B–C, empty roster, temporary storage, fixture events)

A genuine 100–120 s, B 138–145 s (synthetic rows 120.5–137.9 s ignored), C 165–180 s. Run of
`tests/test_canonical_integration.py::test_mandatory_abc_acceptance_scenario`:

| Step | Event | Identity (ID, number, state, members, supporting events) | Revision (prefix) |
|---|---|---|---|
| 1 | none | none; A, B, C UNKNOWN | 700fe645 |
| 2 | link A–B (`fx_evt_0001`) | `cid_9995ed236dbf9b81ca3a6c0f`, 1, PROVISIONAL, {A,B}, [0001] | 3146bca7 |
| 3 | link B–C (`fx_evt_0002`) | same ID, 1, PROVISIONAL, {A,B,C}, [0001, 0002] | f98528fc |
| 4 | restart (fresh storage service) | same revision f98528fc, READY, same ID and number | f98528fc |
| 5 | overlay | A, B, C all `P1 (unverified)` | — |
| 6 | cannot-link A–C | same ID, 1, AMBIGUOUS (CANNOT_LINK_VIOLATION, path [0001, 0002]); overlay AMBIGUOUS | 02f1903c |
| 7 | revoke cannot-link | same ID, 1, PROVISIONAL, {A,B,C} | b66ffa68 |
| 8 | revoke B–C | same ID, 1, PROVISIONAL, {A,B}; C UNKNOWN | 33b3e291 |
| 9 | roster fixture: assign → revoke | `cid_c6c81c784b1ac7bf7c5c6fa1`, 1: VERIFIED (player) → PROVISIONAL | — |

### 22.7 Real-match read-side regression (scratch copies; no events exist on these matches)

| | Night `5e40ba80/e9f2f4b9` | Daytime `9eacf882/b582a02f` | Night Trial 4 `a09ff1b0/d64aec91` |
|---|---|---|---|
| Source tracklets represented / UNKNOWN | 513 / 513 | 444 / 444 | 204 / 204 |
| Identities / events / issues | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| Observation source | Stage 9 AVAILABLE, synthetic flag, clock VERIFIED CFR | AVAILABLE, flag, VERIFIED VFR | AVAILABLE, flag, VERIFIED CFR |
| Run (unchanged): inspected / eligible / candidates / exclusions | 513 / 489 / 2,371 / 4,062 | 444 / 151 / 644 / 1,982 | 204 / 120 / 507 / 1,200 |
| Served candidates identical in order, IDs, scores, eligibility, gaps | yes | yes | yes |
| Overlay | 477 CANDIDATE, 36 UNKNOWN, 0 identity | 133 / 311 / 0 | 104 / 100 / 0 |
| Cold projection compute / publish / unchanged reuse | 0.128 / 0.057 / 0.039 s | 0.05 / 0.022 / 0.033 s | 0.084 / 0.039 / 0.037 s |
| Restart load / corrupt-pointer recovery / decisions check | 0.018 / 0.127 / 0.008 s | 0.008 / 0.057 / 0.003 s | 0.016 / 0.105 / 0.007 s |
| `identity_canonical/` on disk (one revision) | 107 KB | 93 KB | 45 KB |
| Stage 1–9 outputs on the scratch copy | unchanged | unchanged | unchanged |

No real-match grouping is claimed: there are no authoritative link or review events. Empty rosters do not
fail, and every tracklet remains honestly UNKNOWN. Real-match Re-ID accuracy remains `NOT_MEASURED`.

**Pre-existing latency (not introduced by Phase 5).** The overlay map reads the candidate list in pages of 200. Each page
call re-verifies about 2,900 memory dependency files twice (profile: 6.0 of 7.5 s). On the night match this takes 90 s
for 12 pages; the canonical lookup is 0.012 s of each page. This is left for Phase 10.

**Synthetic scale fixture.** 500 tracklets and 250 anonymous link events give 250 PROVISIONAL identities numbered 1–250
(`test_projection_of_500_tracklets…`).

**Mixed-log scale benchmark (scratch, same scale).**
- **Input.** 500 tracklets with synthetic rows and 458 events: 22 legacy roster confirmations, 418 links, 10 cannot-links and 8 anonymous pairs.
- **Result.** 30 identities (12 VERIFIED, 10 AMBIGUOUS with one transitive cannot-link each, 8 PROVISIONAL) and 0 issues.
- **Timings and size.**

| Measure | Value |
|---|---|
| Cold build + publish | 1.11 s (compute 1.00 s, one Stage 9 read) |
| On disk | 594 KB |
| Unchanged reuse | 0.02 s |
| Restart load | 0.026 s |
| Pointer-loss recovery | 1.17 s |
| Decisions check | 0.026 s |

A first attempt whose consecutive tracklets shared a boundary frame came out entirely AMBIGUOUS through genuine co-presence. That is the validator working as specified.

## 23. Phase 6 result (2026-12-15): event-first identity transactions, production identity event APIs, D4/D5/D8

### 23.1 Starting point (legacy write path at `9619045`)

`submit_identity_decision` ran the following under `identity_write_section`, in this order:
1. Idempotency scan of the audit.
2. Validation against `decisions.json` (a derived file).
3. `save_review` (match-level record view; it superseded **any** record with the same `track_id`, across jobs — D4).
4. Match audit append + fsync.
5. Job mirror append.
6. `decisions.json` write.
7. Memory refresh.

Problems with that order:
- **Not event-first.** The derived record was written before the authoritative event.
- **No torn-tail guard.** An append after a torn final line would merge two records into one invalid line.
- **No writer for schema-2 events.** Canonical identities could only come from fixture events.
- **`POST /reviews` without `job_id`** silently used the latest CV job (D8).

### 23.2 Architecture (`src/identity/identity_transactions.py`)

- **Commit point.** One complete, newline-terminated JSON record appended to `matches/<m>/reviews/audit_history.jsonl` and fsynced (`durable_append`; on POSIX the directory is also fsynced when the file is created). Nothing else is authoritative.
- **Order.**
  1. Writer lock (`identity_write_section`: REVIEW_MEMORY_LOCK → match writer lock; the generation lock is never taken).
  2. Validate the request and its references.
  3. Idempotency check against the log.
  4. Validate against the effective state.
  5. Log integrity check.
  6. Append.
  7. fsync.
  8. Release the lock.
  9. Publish projections in a fixed order: `decisions.json` + job mirror + legacy record view → canonical projection → identity memory (decision-only refresh or full rebuild by the Task 2.4 rules). Stale reconciliation runs need no write: a new memory revision makes them `STALE_MEMORY_REVISION`.
  10. Return the committed event and its state.
- **Not one atomic transaction.** These are independent file writes. After the commit point the event stays committed whatever happens to the projections. A projection failure is returned as `commit_status=COMMITTED` + `projection_status=RECOVERY_REQUIRED` (with `projection_errors`), never as a failed write.
- **New events (`submit_identity_event`).** Validation is computed **outside** the lock: the candidate event is simulated on the exact log bytes (`CanonicalIdentityStore.compute(raw=…, extra_events=[…])`). Under the lock the log checksum and every projection input (roster, Stage 9, media index, source video) are re-verified before the append; any change means recompute (up to 4 attempts, then 503 `WRITE_CONTENTION`).
- **Legacy reviews.** `submit_identity_decision` validates under the lock against the state projected from the log (not `decisions.json`), runs the global canonical check, appends, then publishes the same projections. There is a single authoritative write path.

### 23.3 Torn-log policy

| Log state (`inspect_audit_bytes`) | Writes | Recovery |
|---|---|---|
| `EMPTY` / `INTACT` | allowed | — |
| `UNTERMINATED_COMPLETE_FINAL_RECORD` (complete JSON, lost newline; every reader already counts it) | allowed | the writer adds `\n` first (`log_repair` in the response); no byte removed, two records never merged |
| `TORN_FINAL_RECORD` (incomplete tail: never committed, since the commit needs the whole record) | 409 `AUTHORITATIVE_LOG_RECOVERY_REQUIRED` | explicit only: `POST /identity/recovery {action: quarantine_torn_audit_tail, expected_audit_sha256}`. The exact tail bytes go to `reviews/quarantine/torn_tail_<ts>_<sha>.bin`, with a JSON record (original checksum, offset, base64 tail, reviewer). Both are fsynced, then the log is cut at the last newline. Startup only reports. |
| `CORRUPT_INTERIOR_RECORD` | 409 | none automatic (`MANUAL_RECOVERY_REQUIRED`); the damaged log is never rewritten |

### 23.4 Projection provenance and recovery

| Projection | Provenance of the history it includes | Lag detection | Repair |
|---|---|---|---|
| `decisions.json` (per job) | new `last_review_id`, `applied_review_rows` (projected from the log; the writer *is* the projector) | full comparison with the log replay | `rebuild_decisions_from_audit(repair=True)` |
| Job audit mirror | prefix of the job's schema-1 rows | LAGGING / DIVERGENT | missing suffix appended |
| Legacy record view `reviews/<review_id>.json` | `review_id` = audit row; new `job_id`, `tracklet_id` | `missing_review_records` | rewritten from the row (`legacy_review_record_fields`) |
| Canonical projection | `dependencies.event_log_sha256`, `last_event_id`, `event_count` | `load()` STALE / CORRUPT / NOT_BUILT | `CanonicalIdentityStore.rebuild()` |
| Identity memory | `inputs.review` (audit sha256), `last_review_id` | `_load()` STALE; startup compares `inputs.review` with the log checksum only (cheap) | `refresh_player_memory` |

- **Read-only report.** `GET /identity/projection-status` reports all of the above, plus the log state, with `status` = CONSISTENT / RECOVERY_REQUIRED / AUTHORITATIVE_LOG_RECOVERY_REQUIRED and `lagging_projections`.
- **Startup recovery (`recover_identity_projections`).**
  - It reports the log state, repairs decisions, mirrors and records, and rebuilds an existing canonical projection that is not READY.
  - It refreshes a published memory whose recorded audit checksum differs.
  - It never initialises a canonical projection or memory for a match that has none, and never touches a torn or corrupt log.
- **Explicit initialisation.** `POST /identity/recovery {action: rebuild_projections}` initialises or rebuilds all projections of one match (no hand-editing of `identity_canonical/`).
- **Historical revisions.** Canonical revisions remain immutable and kept.

### 23.5 API contract

- **`POST /api/matches/{m}/identity/events`.** Body (`IdentityEventSubmission`):
  - `event_type`, `job_id` (required, D8), `idempotency_key` (8–128 chars, required) and `reviewer` (required);
  - `subject` / `object` / `departing_members` as `{tracklet_id | source_track_id [, job_id]}`;
  - `canonical_identity_id`, `other_canonical_identity_id`, `roster_player_id`, `revokes_event_id`;
  - `acknowledge_conflict`, `expected_canonical_revision`, provenance `candidate_id` / `reconciliation_run_id`, and `notes`.
  - Omitted subjects are derived (assign/merge: the identity's member in the job; split: the first departing member; revoke: the target's subject).
- **Responses.**
  - 201 committed now; 200 idempotent replay.
  - Response body: `commit_status`, `event_id`, `event`, `commit` (`audit_sequence`, checksums, `append_seconds`, `log_repair`, `attempts`), `affected_canonical_identity_ids`, `resulting_state` (identities and tracklets), `canonical_revision`, `memory_revision`, `memory_health`, `new_conflicts`, `new_warnings`, `projection_status`, `projections`, `projection_errors`.
  - Refusals return `detail = {code, message, committed: false, …}`: 404 / 422 / 409 / 503.
- **Event IDs.** `ide_` + sha256(match, idempotency key)[:24]: a retry or a concurrent duplicate can never produce a second equivalent event. The request fingerprint (`evidence_snapshot.request_sha256`) excludes the key and `expected_canonical_revision`.
- **`GET /canonical-identities`.**
  - Paginated (`limit`, `offset`); `state` filter PROVISIONAL, VERIFIED, AMBIGUOUS, RETIRED, SUPERSEDED (comma-separated).
  - Returns `projection` (`source`, `persisted_status`, `initialized`, `revision`, `last_event_id`) and `unresolved_tracklets`.
- **`GET /canonical-identities/{cid}`.**
  - Returns the identity record, members (with job), `member_details`, `segment_gaps`, `conflicts`, `warnings`, relationships, supporting events (full rows), `roster_binding` and `history`.
  - An alias resolves to its survivor (`resolved_from_alias`, `alias_chain`); a retired identity returns `identity: null` + `allocation_status: RETIRED`.
- **`GET /jobs/{j}/tracklets/{tid}/canonical`.** `tid` is `trk_0015` or `15`; returns the state, ID, number, `display_label`, the identity summary or the explicit UNKNOWN state.
- **`GET /identity/projection-status` and `POST /identity/recovery`.** As in §23.3–23.4.
- **Reads are side-effect free.** All GETs serve `CanonicalIdentityStore.current()`: the persisted projection when READY, otherwise an in-memory EPHEMERAL one. They never build, initialise, append or call `get_roster()` (`read_roster()` only).

### 23.6 Validation and global conflict rules

- **Scope.** Tracklets must exist in the job's Stage 9 universe with the given `source_track_id`. Links are same-job (cross-job → 422; use merge). Self links → 422.
- **Positive operations** (link, merge, assign): refused (409 `IDENTITY_CONFLICT`, with `new_conflicts` and the resulting identity) if an affected identity would be AMBIGUOUS. That covers new conflicts and extending an already AMBIGUOUS identity: transitive cannot-link, genuine co-presence, two roster players, assignment contradicting a rejection.
- **`acknowledge_conflict`** never overrides a hard conflict. It only acknowledges new warnings (synthetic-only overlap, unverified cross-job alignment, missing temporal evidence: 409 `ACKNOWLEDGEMENT_REQUIRED` without it) and is recorded in the event.
- **Split and revoke** are refused only if they would add a conflict. A split blocked by an active roster relationship → 409 `SPLIT_BLOCKED_BY_ACTIVE_RELATIONSHIP`.
- **Cannot-link** is always recorded; a contradicted group becomes AMBIGUOUS (untrusted, gallery-excluded) and is never auto-resolved.
- **Legacy roster reviews.** New cannot-link / roster / rejection conflicts → 409. A new temporal conflict follows the existing `acknowledge_overlap` contract: refused unless acknowledged, and an acknowledged one is kept AMBIGUOUS and untrusted.
- **Idempotency.**
  - Key reuse with a different payload → 409 `IDEMPOTENCY_KEY_REUSED`.
  - A stale `expected_canonical_revision` → 409 `STALE_CANONICAL_REVISION` before any append.
  - The idempotency check runs before the revision check, so an exact committed retry is still recognised after the projection moved on.
  - A replay republishes any lagging projection.

### 23.7 Production-API A–B–C acceptance (temporary storage; `test_production_api_abc_acceptance`)

Setup: empty roster; A genuine 100–120 s, B 138–145 s, C 165–180 s (30 fps); no genuine overlap.

| Step | Event ID | Result | Canonical revision (prefix) |
|---|---|---|---|
| 1 read | — | A, B, C UNKNOWN (`#1 unresolved`…), projection not initialised | — |
| 2–3 link A–B (201) | `ide_c1e7fdb185d62446e0f52309` | `cid_0bdf3af13c2ad7e0432cfa04`, P1, PROVISIONAL {trk_0001, trk_0002}; overlay A, B `P1 (unverified)` | `8efd511e` |
| 4–5 link B–C (201) | `ide_15377000f5125d9b28176085` | same ID, P1, {A, B, C} | `9dfe36d6` |
| 6 detail | — | 3 members; genuine gaps 18.0 s, 20.0 s; supporting events = both links | — |
| 7–8 tracklet endpoint + overlay | — | A, B, C → same ID, P1, `P1 (unverified)` | — |
| 9–10 retry link A–B | `ide_c1e7…` (200, replay) | 2 audit rows, no duplicate | — |
| 11 restart (caches dropped + startup hook) | — | READY from PERSISTED, same revision | `9dfe36d6` |
| 12–13 cannot-link A–C (201) | `ide_f148897d23a853fdf8982824` | same ID AMBIGUOUS, `trusted=false`, `CANNOT_LINK_VIOLATION`; overlay `P1? CONFLICT (unresolved)`; PROVISIONAL/VERIFIED filter total 0 | `b9521b37` |
| 14–15 revoke cannot-link (201) | `ide_a0e772f35f5ff974b468fece` | PROVISIONAL again | `d3d289e4` |
| 16–17 revoke B–C (201) | `ide_656fc4736da370a75125b933` | {A, B} keep `cid_0bdf…`/P1; C UNKNOWN | `a09b7ddb` |
| 18 (separate fixture) assign + revoke | — | VERIFIED `Alex Example #9 \| P1` → PROVISIONAL, same ID/number | — |

Event IDs and revisions are from one recorded run. They depend on the fixture's match ID (random) and timestamps; the relations between them are asserted by the test on every run.

### 23.8 Crash recovery (process-level; `tests/test_identity_crash_recovery.py`)

A child process runs the real submission and dies with `os._exit(23)` (no cleanup) at each boundary. Workspace: READY memory, a persisted canonical projection and one prior decision.

| Boundary | Committed? | Detected after the crash | Recovery | Retry |
|---|---|---|---|---|
| A before append | no | CONSISTENT (nothing happened) | — | 201, committed once |
| B during append (half a record written) | no | `TORN_FINAL_RECORD`; writes 409; startup reports, does not repair | explicit quarantine (bytes preserved) | 201, committed once |
| C after append, before decisions | yes | lagging {canonical, memory}; legacy variant: decisions DIVERGENT, mirror LAGGING, review record missing | startup hook | 200, original event |
| D after decisions, before canonical | yes | lagging {canonical, memory} | startup hook | 200 |
| E after canonical, before memory | yes | lagging {memory} | startup hook (memory REFRESHED) | 200 |
| F after projections, before response | yes | CONSISTENT | — | 200 |

In every case the final persisted canonical projection equals a fresh deterministic replay of the log. Decisions are CONSISTENT, memory is READY on the current log checksum, and the log holds exactly one copy of the event. The legacy route was verified at C and F.

### 23.9 D4, D5, D8, D9, D18

- **D4 — fixed.**
  - Review records carry `job_id` + `tracklet_id`; supersession is per `(match, job, track_id)`.
  - Unscoped pre-Phase 6 records keep their own scope and are never attributed to a job.
  - The legacy tracklet listing applies only same-job or unscoped records.
  - No migration was run: the real store has 0 review records.
- **D5 — resolved for the identity write path.** Event-first commit, torn-tail protection, provenance on every projection, startup and explicit recovery, and verified recovery at boundaries A–F. Still not one atomic transaction (§23.2), and a corrupt interior record needs manual inspection.
- **D8 — fixed.** `job_id` is required on `/identity/events`. Without `job_id`, `/reviews`:
  - with exactly one eligible job, uses it with `JOB_ID_INFERRED_SINGLE_ELIGIBLE_JOB`;
  - with several, returns 422 `JOB_ID_REQUIRED` + `eligible_job_ids`;
  - with none, keeps the pre-CV match-level record only (`identity_decision_recorded=false`, `JOB_ID_OMITTED_NO_CV_JOB`).
- **D9.** The alias route is marked `deprecated` in OpenAPI.
- **D18 — open.** `GET /matches/{id}/roster` still calls `get_roster()`. The new routes use `read_roster()` only, so their read-only guarantee does not depend on D18.

### 23.10 Real-match read-side validation (fresh scratch copies; no events appended)

| | Night `5e40ba80/e9f2f4b9` | Day `9eacf882/b582a02f` | Night Trial 4 `a09ff1b0/d64aec91` |
|---|---|---|---|
| Canonical list before initialisation | 0 identities, 513 unresolved, EPHEMERAL / NOT_BUILT | 0, 444 unresolved | 0, 204 unresolved |
| Tracklet endpoint | UNKNOWN `#n unresolved` | same | same |
| GETs side-effect free (size + mtime of every match file) | yes | yes | yes |
| Explicit initialisation | canonical PUBLISHED 0.053 s; memory UNCHANGED 2.39 s; total 4.45 s | 0.051 s; 0.74 s; 1.51 s | 0.037 s; 0.58 s; 1.16 s |
| After initialisation / startup hook | READY PERSISTED, 0 identities; memory CURRENT_WITH_AUDIT | same | same |
| Served candidates = stored run (order, IDs, scores, eligibility, gaps, rank) | 2,371 / 2,371 identical | 644 / 644 | 507 / 507 |
| Stage 1–9 outputs | unchanged | unchanged | unchanged |
| `identity_canonical/` | 107 KB | 93 KB | 45 KB |
| Audit file | absent before and after | absent | absent |

No identity groups exist or were fabricated. Real-match Re-ID accuracy remains `NOT_MEASURED`.

### 23.11 Performance (temporary fixtures; HTTP end-to-end through the TestClient)

| Measure | Small (4 tracklets) | ~500 tracklets (360 seeded events, 130 identities) |
|---|---|---|
| Event end-to-end, median / max | 0.18 / 0.36 s | 1.87 / 2.13 s |
| Validation + commit (incl. simulation) | 0.036 s | 0.86 s |
| Append + fsync | 0.003 s | 0.002 s |
| Canonical projection publish | 0.042 s | 0.87 s |
| Idempotent retry | 0.08 s | 0.12 s |
| List / detail / tracklet | 0.023 / 0.023 / 0.025 s | 0.030 / 0.040 / 0.032 s |
| Restart recovery | 0.020 s | 0.039 s |

Memory refresh, measured per event type (READY-memory workspace):

| Event | Refresh path | Time |
|---|---|---|
| link | DECISION_ONLY_REFRESH | 0.12 s |
| assign | DECISION_ONLY_REFRESH | 0.11 s |
| legacy confirmation | FULL_REBUILD `ROSTER_DECISION_APPENDED` | 0.22 s |
| cannot-link that makes a confirmed member AMBIGUOUS | FULL_REBUILD `CANONICAL_CONFLICT_SET_CHANGED` | 0.25 s |

On the real night match a decision-only refresh measured 1.1 s (Task 2.4).

**Findings.**
1. **Revision storage.** Every committed event publishes a new immutable canonical revision. At 500 tracklets that is about 0.7 MB each (14 MB after 20 events), and there is no retention policy yet.
2. **Projection status.** `GET /identity/projection-status` verifies memory dependencies. On the night match: 21.7 s cold, 6.9 s on the day match. Use `include_memory=false` for a fast check.
3. **Overlay latency (pre-existing).** `resolve_overlay_identity_map` pages candidates 200 at a time (`canonical_mapping.py` ~L296–302). Each page calls `get_reconciliation_status` → `PlayerIdentityMemory.get_memory_summary()` → `_load()` → `_dependencies_current` over about 2,900 files. The follow-up for the first real-video demonstration is to verify memory once per overlay request and page from that verified bundle (integrity check kept, run once). Not changed in Phase 6.

### 23.12 Remaining limitations

- **Accuracy and real data.** No real-match decisions exist, so real-match accuracy is `NOT_MEASURED`.
- **Cross-job links** need merge, and alignment is only checked when both jobs come from the same source video.
- **Identity-level roster assignment** deliberately does not promote unconfirmed member evidence into the trusted gallery. Gallery admission stays per-tracklet human confirmation (T-6.2 revised).
- **D5 caveats.** Projections are independent writes (not atomic), and a corrupt interior log record has no automatic recovery.
- **Platforms.** POSIX directory fsync is implemented but not runtime-verified (Windows only). One Uvicorn worker is still required.
- **Open issues.** D18 and the revision retention, projection-status and overlay latency findings above.

### 23.13 Regression results

- **Python.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **563 passed** (527 + 36 new), 0 failed, 954 s.
- **Frontend.** `npm test` → 26 passed (22 + 4). `npx tsc -b --noEmit` → exit 0. `git diff --check` → exit 0.
- **Negative controls** (safeguards monkeypatched off, temporary stores):
  - torn-log guard disabled → 2/2 torn-log tests fail;
  - deterministic event IDs + idempotency scan disabled → 5/5 idempotency / concurrency / acceptance tests fail.

## 24. Phase 7A (2026-12-16): first real persistent-ID demonstration — COMPLETED

Status: **COMPLETED.** §24.1–24.7 record the preparation (commit `9041adc`). §24.8–24.15 record the completion:
- the reviewer's decisions were submitted through the production event API in the isolated workspace;
- four PROVISIONAL canonical identities were established, including one three-appearance identity (P1);
- restart persistence and idempotent retry were verified;
- the full 103 s video was rendered through the production overlay route, encoded to H.264 and checked frame by frame.

This was a candidate-assisted human review, not ground truth: real-match Re-ID accuracy stays `NOT_MEASURED`.

### 24.1 Dataset and workspace

- **Dataset.** Night Trial 4, `match_a09ff1b0/job_d64aec91`, verified current state:
  - **Video:** 3,103 frames, 30 fps, 103.43 s, 1920×1066; media clock `DECODER_PTS_VERIFIED`, `CONSTANT_FRAME_RATE`.
  - **Tracklets:** 204 (120 evidence-READY, 84 `NO_ELIGIBLE_OBSERVATIONS`); 354 crops.
  - **Reconciliation:** run `recon_481f6a29feb85df6` (HEALTHY, RETROSPECTIVE, 507 TRACKLET candidates from 104 sources).
  - **Identity state:** memory READY; empty roster; no audit log; canonical projection NOT_BUILT (0 identities, 204 unresolved).
- **Workspace.** A persistent workspace outside Git and OneDrive (`SportsAlgo_demos/phase7a_night_trial4/`, path
  recorded in STATUS, not committed). It holds a copy of the match without `identity_backups/` (1,080 files, 564 MB), used
  through `SPORTSALGO_DATA_ROOT`, plus `review_pack/`, `video/`, `screenshots/`, `reports/` and `tools/build_review_pack.py`.
- **Originals.** Before any work: 2,077 files of the original match hashed, 159 protected files (incl. model checkpoints)
  hashed, and size/mtime of the 14,596 files of the three real matches recorded.

### 24.2 Evidence verification (no regeneration needed)

All 354 Night Trial 4 crops are byte-identical (SHA-256) to crops re-cut from the sequentially decoded frame with the
production crop/encode path. For all 354 samples:
- the Stage 9 row exists, the bbox is equal, `src_det_idx` is equal and the row is genuine;
- the Stage 2b `(frame_id, det_idx)` row has `embed_valid=True`;
- the stored timestamp equals the verified media clock.

The manifest still says `extraction_algorithm = frame_index_seek_v1` (seek-era provenance). On this constant-frame-rate
video the result is exact, consistent with §20. Synthetic rows were not used as evidence.

### 24.3 Overlay-map optimisation (`player_memory.verified_snapshot`, `canonical_mapping._inspect_job_reconciliation_status`)

- **Cause, confirmed by measurement.** `resolve_overlay_identity_map` read candidates in pages of 200. Each page call
  re-ran `get_reconciliation_status` → `PlayerIdentityMemory._load()` → `_dependencies_current` (about 1,450 gallery
  files), and re-parsed and re-checksummed the immutable run bundle. On the night match: 25 full memory verifications
  and 36,350 dependency-file checks for one map.
- **Change.**
  - **Memory snapshot.** One `PlayerIdentityMemory.verified_snapshot()` per mapping operation.
    - The first `_load` verifies fully; later reads reuse it only while a cheap fingerprint is unchanged (pointer,
      rebuild marker, manifest bytes, source inputs including the review log); otherwise they verify again.
    - On exit the gallery dependencies are verified once more.
    - `end_check` = `UNCHANGED` or `SOURCES_CHANGED_DURING_SNAPSHOT`. The scope is one operation, never a global cache.
  - **Candidate reads.** Candidates are read in one page sized from the run's own candidate count; the paging loop is
    kept as a fallback, and every page is pinned to one run ID.
  - **Provenance.** The overlay map adds `memory_snapshot` (status `CONSISTENT` / `SOURCES_CHANGED_DURING_MAPPING`,
    verifications, reuses, candidate canonical revisions, overlay canonical revision). If the sources or the canonical
    revision change during the mapping, the result is labelled a historical snapshot; it is never mixed silently.

| Same inputs, warm process, no `tracemalloc` | Before (`f12e1ce`) | After |
|---|---|---|
| Night `5e40ba80/e9f2f4b9` (scratch copy), 513 tracks, 2,371 candidates | 36.6 s; 25 memory loads; 36,350 dependency checks | 6.2 s; 3 loads (2 verifications); 2,908 checks |
| Night Trial 4 (workspace), 204 tracks, 507 candidates | 3.1 s; 7 loads; 2,506 checks | 1.5 s; 3 loads; 716 checks |
| Overlay content (all keys except the new `memory_snapshot`) | — | identical on both matches |

Peak traced Python memory on the night match: 183 MB before, 134 MB after (measured with `tracemalloc`, which itself
slows the run: 121 s before / 10.9 s after under tracing). The earlier "90 s" figure was a cold-cache measurement.

### 24.4 Review pack (human checkpoint)

- **Built by** `tools/build_review_pack.py` in the workspace, in 46 s: one sequential decode pass, no seeking, media
  time from the verified clock.
- **Shortlist.** 8 candidate relationships, chosen from rank-1 candidates of the current run with genuine gaps of
  13.5–29.4 s. They form three possible three-appearance chains (two links each) plus two single pairs; 6 of the 8
  gaps are 15–20 s. The appearance similarity only shortlisted them; it is not evidence.
- **Per relationship:** all evidence crops of both tracklets, a contact sheet, four full-frame context images (first and
  last genuine frame of each tracklet, with the Stage 9 boxes), a clip from 2 s before the disappearance to 2 s after
  the reappearance (all 8 decode to the exact expected frame counts), and `info.json` (frames, times, genuine gap,
  overlap check, shortlisting data).
- **Pack-level files:** `index.html`, `REVIEW_INSTRUCTIONS.md`, `decisions_template.csv` and `pack_manifest.json`
  (run, evidence, video, clock and canonical-revision provenance), 176 MB.
- **Reviewer notes.**
  - Some pack tracklets genuinely co-occur (listed in the pack), so at most one of them can belong to a given chain.
  - In one relationship each tracklet contains a crop of a different-looking player (possible occlusion or identity
    switch).
  - One relationship has a model margin of 0.000.
- **Not done (by design).** No decisions were taken on the reviewer's behalf and no events were submitted. Manual review
  effort is `NOT_MEASURED` (no review has happened).

### 24.5 Encoding limitation

The OpenCV build in the venv writes only `mp4v` (MPEG-4 Part 2). `avc1`/`H264` fail to open, and there is no `ffmpeg`,
`imageio-ffmpeg` or PyAV. Review clips (and the final render, unless an H.264 encoder is installed with approval) play
in VLC and the Windows players but usually not in browsers. Resolved at completion: `imageio-ffmpeg` 0.8.2 was installed
with the user's approval (§24.12).

### 24.6 Completion steps (planned at preparation; carried out in §24.8–24.13)

1. Submit `SAME_PERSON` → `link_tracklets` and `DIFFERENT_PERSON` → `cannot_link_tracklets` through
   `POST /identity/events` in the workspace. Each event has `job_id`, a fresh idempotency key, the supplied reviewer
   name and `expected_canonical_revision`. `UNCERTAIN` rows are left unresolved, and refused conflicts are reported.
2. Verify identity growth and stability, the genuine gaps, a restart, and `projection-status` CONSISTENT.
3. Refresh reconciliation through the background job if its run is `STALE_MEMORY_REVISION`.
4. Render the full 103 s video through the production overlay path and verify the frames at every appearance boundary.
5. Measure and document the results.

### 24.7 Regression results

`python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **566 passed** (563 + 3 new), 0 failed. Frontend
`npm test` 26 passed; `npx tsc -b --noEmit` exit 0; `git diff --check` exit 0. The original Night Trial 4 files (2,077
SHA-256), the 159 protected files including model checkpoints, and the size/mtime of all 14,596 files of the three real
matches are unchanged.

### 24.8 Human review decisions and event submission (completion, 2026-12-16)

- **Decisions received.** Reviewer **Ruturaj** answered the review pack:
  - R1, R2, R5, R7, R8 → `SAME_PERSON`;
  - R3, R4, R6 → `DIFFERENT_PERSON`;
  - none `UNCERTAIN`.

  They were submitted exactly as given. The pack's R3 warning (a different-looking crop in each tracklet) is kept in
  the event notes; the negative decision does not assert that either tracklet is pure.
- **Pre-check.** No event was written by the pre-check. The five links form four components, and every pair inside a
  component has 0 frames of full-extent overlap and 0 genuine co-present frames. No cannot-link pair falls inside a
  component. All 14 co-present pairs in the pack fall between different components.
- **Backend.** A real Uvicorn backend (one worker) ran with `SPORTSALGO_DATA_ROOT` set to the workspace store; it listed
  only `match_a09ff1b0`. The workspace script `tools/submit_reviews.py` sent every event through
  `POST /api/matches/{match_id}/identity/events`. Each request carried:
  - `job_id` and full `{tracklet_id, job_id}` references;
  - a deterministic idempotency key `phase7a-n4-<ref>-<type>-<later>-<earlier>`;
  - `expected_canonical_revision`, the candidate ID and the reconciliation run.

  The three cannot-links were sent first, then the links in the order R2, R1, R5, R7, R8.

| Ref | Event | Event ID | HTTP | Commit | Canonical rev after | Projection | Latency |
|---|---|---|---|---|---|---|---|
| R3 | cannot_link trk_0835 / trk_0593 | `ide_4940d701cd4ad983d0227511` | 201 | COMMITTED | `45504545e0fa…` | CONSISTENT | 0.98 s |
| R4 | cannot_link trk_0593 / trk_0253 | `ide_d5e93914612c74a5d5b02444` | 201 | COMMITTED | `718ba5389df7…` | CONSISTENT | 0.72 s |
| R6 | cannot_link trk_0286 / trk_0051 | `ide_c3e058c4bbe2b44697063a23` | 201 | COMMITTED | `cb53ebe32107…` | CONSISTENT | 0.70 s |
| R2 | link trk_0438 / trk_0178 | `ide_3feff26c2e3bb37ab22e8b65` | 201 | COMMITTED | `3b35445e4f7a…` | CONSISTENT | 0.74 s |
| R1 | link trk_0765 / trk_0438 | `ide_8397d7ef6033a4c3cff36c52` | 201 | COMMITTED | `a18c697bb576…` | CONSISTENT | 0.70 s |
| R5 | link trk_0430 / trk_0286 | `ide_5b22498c8d5b83280f80f006` | 201 | COMMITTED | `ba7ad670bad9…` | CONSISTENT | 0.70 s |
| R7 | link trk_0786 / trk_0448 | `ide_590cf0a108cf3ea7318f944d` | 201 | COMMITTED | `9f2437ed7355…` | CONSISTENT | 0.71 s |
| R8 | link trk_0466 / trk_0317 | `ide_0a76cd10301d809145ac0bcf` | 201 | COMMITTED | `7d42ede4fe05…` | CONSISTENT | 0.75 s |

- **Outcome.** 8/8 committed; 0 refused; 0 new conflicts or warnings.
- **Per-event timings.**
  - Validate and commit: 0.018–0.025 s (first event 0.29 s).
  - Projections: decisions about 0.02 s, canonical 0.02–0.03 s, memory refresh 0.58–0.62 s.
  - End-to-end HTTP latency: 0.70–0.98 s.
- **Final state.**
  - Audit: 8 records (15,666 bytes), sha `902d16e7…`, INTACT.
  - Canonical revision `7d42ede4fe05…`.
  - Three active cannot-links.

### 24.9 Canonical identities

| Identity | ID | State | Members (chronological) | Genuine gaps (decoder-PTS clock) | Events |
|---|---|---|---|---|---|
| P1 (unverified) | `cid_d34b55276d17a4d1bbc1d9d1` | PROVISIONAL | trk_0178 (11.600–27.367 s), trk_0438 (55.033–66.733 s), trk_0765 (85.467–102.667 s) | 27.667 s (f821→f1651), 18.733 s (f2002→f2564) | R2 (allocating), R1 |
| P2 (unverified) | `cid_d145492197d67d01bf00652a` | PROVISIONAL | trk_0286, trk_0430 | 15.933 s (f819→f1297) | R5 |
| P3 (unverified) | `cid_c7d6cf93d563ddd5763051a8` | PROVISIONAL | trk_0448, trk_0786 | 18.067 s | R7 |
| P4 (unverified) | `cid_107f19d2bfd60f87ae3a3880` | PROVISIONAL | trk_0317, trk_0466 | 16.366 s | R8 |

- **Counts.** 4 identities, 9 associated tracklets, 195 unresolved, 0 AMBIGUOUS, 0 conflicts, 0 projection issues.
  All four identities are PROVISIONAL with the roster empty.
- **Growth of P1, recorded through the read APIs after each step.**
  - After R2: trk_0178 and trk_0438 are both `P1 (unverified)` / `cid_d34b…`, and trk_0765 is still `#765 unresolved`.
  - After R1: all three share the same ID and number. Adding the third tracklet did not change either value (D17
    allocation by event).
- **Gaps.** The `segment_gaps` returned by the API equal the review-pack values.
- **Cannot-link tracklets.** trk_0593, trk_0835, trk_0253 and trk_0051 stay UNKNOWN. Their display-only candidate hints
  never point at a cannot-link partner.

### 24.10 Restart, idempotency and reconciliation

- **Restart.** After a real backend restart, the identities, IDs, numbers, members, supporting events, canonical
  revision, memory revision and audit SHA-256 were all identical, and projection status was CONSISTENT. They were
  identical again after a second restart, which was needed to load the renderer change.
- **Idempotent retry.** R2 was sent again with its original key and payload: HTTP 200 `ALREADY_COMMITTED`,
  `idempotent_replay: true`, the same event ID. The audit still had 8 records with an unchanged SHA.
- **Reconciliation.** After the events the run was `STALE_MEMORY_REVISION`, so it was refreshed through the
  background job `irj_1718cdfa52d0ab268c92` (RETROSPECTIVE, about 10 s wall from queued to completed). The new run
  `recon_4dbb2fe269bc3699` was HEALTHY / CURRENT, shadow mode on, `NOT_CALIBRATED`, 507 candidates. The earlier runs
  were preserved.

### 24.11 Renderer fix: canonical identity labels painted last (`render_overlay.identity_draw_order`)

- **Problem.** The first production render showed every identity box with the correct colour. Label legibility was
  measured over every genuine frame of every member, by sampling the label pill colour against the identity colour.
  - P2's first appearance (trk_0286, near the top of the frame) was covered on **368 of 368 frames**.
  - Other members were readable on 43–100% of frames.
- **Cause.** Labels were painted in Stage 9 row order, and pills clamp to the frame top, so a later unresolved or
  candidate label covered the persistent identity label.
- **Fix.** Within a frame, paint unresolved boxes first, then candidates, then VERIFIED / PROVISIONAL / AMBIGUOUS. The
  sort is stable within a rank. Only the painting order changes: boxes, label text, colours, frame count and timing are
  unchanged.
- **After the fix.**
  - P2 trk_0286 is readable on 368/368 frames.
  - 7 of the 9 members are readable on 100% of their genuine frames. trk_0438 is readable on 92.3% and trk_0765 on
    94.2%; those frames are covered only by another identity's label.
- **Tests.** `tests/test_overlay_identity_draw_order.py` adds 2 tests: ordering and stability, and a real render in
  which a PROVISIONAL label overlapped by a later UNKNOWN label keeps its colour. With the ordering disabled, the render
  test fails (colour distance 303 against a limit of 30).

### 24.12 Annotated video, H.264 and verification

- **Production render.** `POST /api/matches/{m}/jobs/{j}/annotated-video` with `force=true` took 263.5 s wall and
  produced `mp4v`, 305 MB, tagged `recon_4dbb2fe269bc3699` with mapping revision `0f11772fab6e0f30`. The overlay map
  takes 0.18–0.38 s, and its snapshot is CONSISTENT at canonical revision `7d42ede4…`.
- **H.264.** `imageio-ffmpeg` 0.8.2 (bundled ffmpeg 9.0.2, libx264) was installed into the venv with the user's approval;
  no other package was installed. The production MP4 was transcoded in 42.9 s with these settings:
  - libx264 High, crf 18, preset medium;
  - `yuv420p`, `+faststart` (`moov` at byte 36), `fps_mode passthrough`;
  - the source AAC stereo track stream-copied.

  The result is 227.9 MB, 1920×1066, 30 fps, 103.43 s. The first attempt used `-shortest` and lost one frame (3,102);
  it was re-encoded without that flag.
- **Verification** (`tools/verify_render.py`, a sequential decode of the H.264 file, the production mp4v and the source
  together):
  - **Frames:** 3,103 / 3,103 / 3,103. Against the production mp4v, PSNR is at least 41.65 dB on every frame (mean
    45.99 dB).
  - **Source alignment:** 311 frames were sampled. In none did source frame i−1 or i+1 match the rendered frame i better
    than source frame i by more than 0.5 dB (mean margin +0.70 dB). Many consecutive frames are nearly identical, so
    this check cannot separate neighbours much.
  - **No duplicate identities:** no frame has one identity on two genuine boxes.
  - **No drawing in gaps:** no member row falls inside a disappearance gap, so no identity is drawn while absent.
- **Rendered labels.** At each member's first, middle and last genuine frame (27 samples), the label colour matched the
  identity in 27/27. The labels were also read by eye on the contact sheets:
  - P1 shows "P1 | UNVERIFIED" over #178, then #438 with "REAPPEAR +27.7s", then #765 with "REAPPEAR +18.7s";
  - P2, P3 and P4 are labelled the same way.
- **Highlight.** `persistent_identity_highlight.mp4`: 20.63 s (619 frames, H.264, no audio). It contains P1's exits and
  re-entries (3 s of context each) and title cards stating the time skipped in each gap.

### 24.13 Defect found: rendering marks identity memory stale (not fixed in 7A)

- **The cycle.**
  1. `POST /annotated-video` rewrites `outputs/<job>/pipeline_manifest.json` to register the MP4.
  2. `PlayerIdentityMemory._state` hashes that file, so every render makes memory STALE (`SOURCE_INPUTS_CHANGED:jobs`).
  3. The memory refresh produces a new memory revision, which needs a new reconciliation run.
  4. The new run changes `identity_mapping_revision`, so the video is flagged outdated.
  5. Re-rendering starts the cycle again.

  `generation_jobs` also fingerprints `pipeline_manifest.json`, so evidence-checkpoint reuse is probably affected as
  well. This was not checked.
- **Handling in the workspace.**
  - Memory was rebuilt through the supported `POST /identity/recovery rebuild_projections` (4.97 s, FULL_REBUILD; the
    audit was not appended and canonical was UNCHANGED).
  - Reconciliation was refreshed again (`recon_5a0b0c5b454ee783`, HEALTHY).
  - The final projection status is CONSISTENT. The rendered video's overlay map is identical to the current map in all
    204 per-track entries, but the API reports it as outdated because the mapping-revision tag includes the run ID.
- **Recommended fix (separate task).** Keep render bookkeeping out of identity dependencies: either record the annotated
  video outside `pipeline_manifest.json`, or exclude it from the memory and generation fingerprints. Either change
  invalidates existing memories once, so plan the migration explicitly.

### 24.14 Observations (no decision changed)

- **trk_0786 (P3, R7).** At its first genuine frame (f2637) the small trk_0786 box lies on P1's player (trk_0765's box).
  From about f2700 it follows a different player. Over 38 frames between f2637 and f2816, more than 50% of the trk_0786
  box lies inside the trk_0765 box. Tracklet purity at the start of trk_0786 is not established; the reviewer's decision
  is preserved.
- **Colour.** P1 and P4 identity colours are both cyan, close to the CANDIDATE box colour, so colour alone is not a
  reliable cue; the label text distinguishes them.
- **Manual review effort:** `NOT_MEASURED`. **Real-match Re-ID accuracy:** `NOT_MEASURED`. Five SAME_PERSON decisions out
  of 8 shortlisted candidates is not an accuracy figure.

### 24.15 Completion regression results

`python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **568 passed** (566 + 2 new), 0 failed, 759 s.
`git diff --check` exit 0. The frontend was not re-run: no frontend file changed since `9041adc` (26 passed, `tsc -b`
exit 0). After all workspace activity these were re-checked and are unchanged:
- the original Night Trial 4 files (2,077 SHA-256, no new files);
- the 159 protected files, including the Swin6 checkpoint (SHA-256);
- the size/mtime of all 14,596 files of the three real matches (no new files).

The real store still has no audit log.

## 25. D21 (2026-12-16): render metadata isolated from identity dependency fingerprints — FIXED

### 25.1 Root cause (traced)

- **(A) What a render changes.** `POST /annotated-video` removes any `annotated_video` / `render_overlay` artifact
  entry from `outputs/<job>/pipeline_manifest.json`, appends a new one (the MP4's `sha256` and `size_bytes`) and
  rewrites the file. No other field changes. CV jobs that render during the pipeline register the same entry
  through `evaluator.extra_artifact_rel_paths`.
- **(B) Which of that is identity-relevant.** None of it. The registered MP4 is an output. Identity code consumes the
  manifest's source provenance: source video, detector and Re-ID checkpoint, the Stage 1–9 and 2b checksums
  (`evidence_provenance` cross-checks Stage 9 and 2b against their entries), lineage, configuration and the context
  manifest.
- **(C) Why the memory revision changed.** `PlayerIdentityMemory._state()` put the raw SHA-256 of the whole file into
  `inputs["jobs"][job]`. `inputs` is part of `memory_revision`, and `_load_verified` and `_refresh` compare it, so any
  render produced STALE and then a full rebuild with reason `SOURCE_INPUTS_CHANGED:jobs`.
- **(D) Why reconciliation and the video followed.**
  1. A stale memory makes the run `DEGRADED_MEMORY_NOT_READY`.
  2. Recovery creates a new memory revision, so the run becomes `STALE_MEMORY_REVISION`.
  3. A new run gets a new run ID, and `identity_mapping_revision` hashes that run ID.
  4. The video is therefore flagged outdated, and re-rendering rewrites the manifest again.
- **(E) Other operational writes with the same effect.**
  - `generation_jobs.submission_fingerprint` hashed the raw manifest, so after any render an identical evidence
    request became a new execution instead of reusing the completed job.
  - No other writer modifies the manifest after the CV job (`evaluator` writes it once; the API only reads it).
  - The route also rewrote the file non-atomically; that is fixed in this task.

### 25.2 Semantic dependency contract `pipeline_manifest_identity_v1` (`src/identity/dependency_fingerprints.py`)

- **Digest.** SHA-256 of the whole parsed manifest in canonical JSON (sorted keys, compact separators), with every
  top-level field and every artifact entry included.
- **The only exclusion.** Artifact entries whose `(artifact_type, stage)` is `("annotated_video", "render_overlay")`,
  i.e. exactly what the render writers add.
- **Conservative by default.** Unknown fields and unknown entries stay in the digest. A manifest whose shape is not
  understood (not an object with an `artifacts` list, or invalid JSON) is fingerprinted by its raw bytes (`raw:`
  prefix). A missing manifest is `None`.
- **Versioned key.** The contract name is part of the key: `inputs["jobs"][job]["pipeline_manifest.json#pipeline_manifest_identity_v1"]`.
  A pre-D21 raw hash (key `pipeline_manifest.json`) is therefore never read as a semantic fingerprint.
- **Generation fingerprint.** It uses `pipeline_manifest_identity_digest` under a new provenance key, so an identical
  request after a render reuses the completed job.
- **Unchanged.** Every other input: video, review log, roster, references, the evidence manifest, the reference index,
  `effective_config.json`, media timestamps and all gallery dependency files. Reconciliation algorithm 2.4.0 and every
  score and ranking are unchanged.

### 25.3 Migration and render provenance

- **Migration.** When `_refresh` finds the legacy key in a published projection, it rebuilds once with the explicit
  reason `DEPENDENCY_SCHEMA_MIGRATION:pipeline_manifest.json#pipeline_manifest_identity_v1`. Until then
  `_load_verified` reports the old projection as STALE, never READY. The rebuild is deterministic: an identical copy
  migrates to the identical revision.
  - Startup recovery does not migrate on its own (it repairs only memory that lags the audit). Use
    `POST /identity/recovery rebuild_projections` or any memory refresh.
  - The memory manifest records `dependency_schema` as provenance.
  - Existing reconciliation runs stay readable, and old runs read as stale until a refresh.
- **Render provenance.** `annotated_overlay_meta.json` adds `provenance_schema=annotated_overlay_provenance_v1`,
  `canonical_revision`, `reconciliation_memory_revision`, `reconciliation_run_health`, `overlay_map_sha256` (of the
  map actually rendered), `render_config`, `output_sha256`, `output_bytes` and `dependency_schema`. The metadata and the
  manifest are written atomically.
- **Freshness.** The check also flags a size mismatch with the recorded output and a changed source-video hash. The job
  manifest API returns this as the additive `render_provenance`. The overlay map adds `reconciliation_memory_revision`
  and `reconciliation_run_health`.
- **Historical videos.** A video rendered before D21 keeps its old mapping revision. Once the memory is migrated and
  reconciliation refreshed, it reads as outdated until a fresh render; it is never marked current by rewriting fields.

### 25.4 Tests (`tests/test_d21_render_dependency_isolation.py`, 8)

All 8 pass:
- two consecutive renders and a restart: identical READY memory revision, the same HEALTHY/CURRENT run, CONSISTENT
  projections, the video not outdated, provenance recorded, and the Phase 7A snapshot `UNCHANGED` (A–D, K, L);
- a negative control: with the raw-hash fingerprint, one render makes memory STALE and projections RECOVERY_REQUIRED,
  reproducing the defect;
- the digest contract: formatting-only and render-entry changes are equal; source, checkpoint, Stage 9 checksum,
  unknown fields and lookalike entries differ; unparseable input gives `raw:` (F);
- genuine inputs still invalidate memory and the generation fingerprint: source video bytes, `reid_sha256`, the
  source-video hash, the Stage 9 checksum in the manifest, Stage 9 bytes and the evidence manifest (E, F);
- an identity event outdates the rendered video, and re-rendering restores it (G);
- an interrupted render returns 500 and leaves no metadata, no MP4, an unchanged manifest, the same memory and run, and
  CONSISTENT projections (H);
- an identity event committed during a render leaves the video outdated, with provenance equal to what was rendered (I);
- a legacy projection is STALE, migrates once with the explicit reason, and then reports `UNCHANGED`. An identical copy
  migrates to the identical revision, the migration does not recur after a render, and candidates are semantically
  identical (J).

The renderer is replaced by a tiny real MP4 writer in these tests; the real render path was exercised in §25.5.

### 25.5 Operational validation (Phase 7A workspace, real production route)

- **Preserved first.** The Phase 7A production MP4, its metadata, `pipeline_manifest.json`, the memory directory,
  `identity_summary.json` and `demo_manifest.json` were copied to `reports/d21_pre_migration/`. The H.264 demo is
  untouched.

| Step | Projection | Memory | Run | Video |
|---|---|---|---|---|
| Before migration (D21 code) | RECOVERY_REQUIRED | STALE `4f499764…` (legacy key) | `recon_5a0b0c5b…` DEGRADED_MEMORY_NOT_READY | outdated (Phase 7A video) |
| Recovery `rebuild_projections` (4.8 s) | CONSISTENT | READY `9a67264e…`, `DEPENDENCY_SCHEMA_MIGRATION`, canonical UNCHANGED | — | — |
| Reconciliation refresh (15 s job) | CONSISTENT | READY `9a67264e…` | `recon_344bd96e…` HEALTHY/CURRENT, 507 candidates | outdated (run changed) |
| Real render 1 (330.9 s; manifest raw hash `c5aa…`→`19b9…`) | CONSISTENT | READY `9a67264e…` (unchanged) | `recon_344bd96e…` (unchanged) | **current** |
| Backend restart | CONSISTENT | READY `9a67264e…` | unchanged | current |
| Real render 2 (284.1 s) | CONSISTENT | READY `9a67264e…` | unchanged | current |

- **Semantic equivalence.**
  - The migrated memory manifest differs from the old one only in the renamed key and its value, the timestamps and
    the rebuild timing. The gallery blob, gallery dependencies, policy, collections and decision-state revision are
    identical.
  - The 507 candidates of the new run equal the previous run's in order, scores and ranks (only `candidate_id`,
    `reconciliation_run_id` and `created_at`, which derive from the run, differ).
  - Both real renders are byte-identical to the Phase 7A production render (`2bbf6fbc…`), so the H.264 demo
    (transcoded from it) is unchanged and current.
- **Unchanged throughout.** P1–P4 IDs, numbers and members, the 8 audit records (sha `902d16e7…`), the 3 cannot-links,
  canonical revision `7d42ede4…` and the Stage 9 track IDs. Render 2 rewrote the manifest to identical bytes (same
  entry), so render 1 is the step that demonstrates a changed manifest without invalidation.

- **Regression.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **576 passed** (568 + 8 new),
  0 failed, run twice (827 s and 860 s).
  - The first run printed 22 ffmpeg `moov atom not found` stderr lines after the final summary: a fake fixture video
    opened by code still running at interpreter exit. The rerun printed none; so did the D21 file alone and the 13
    app-level test files (89 passed). Treated as intermittent exit-time noise, not a failure.
  - The frontend was not re-run (no frontend change).
- **Original data.** The 2,077 Night Trial 4 files and 159 protected files (including the Swin6 checkpoint) are
  SHA-256 identical. The 14,596 files of the three real matches have unchanged size and mtime, with no new files. There
  is no audit log in the real store.

### 25.6 Open review issue RI1 (unchanged decision)

trk_0786 (P3, R7) may begin on P1's player (§24.14). A sequentially decoded context clip (frames 2577–2757), four stills
and `issue.json` are in the workspace under `review_issues/RI1_trk_0786_start/`. The status is OPEN and not confirmed
contamination. No decision was revoked and no segmentation was attempted.

### 25.7 Entry points for automatic grouping proposals (next task, shadow mode)

- **Input.** The persisted candidate graph of the current HEALTHY run (`ShadowReconciliationService`,
  `candidates.jsonl` with genuine gaps and similarity) plus `canonical_store` (current memberships, active cannot-links,
  genuine-frame co-presence).
- **Graph.** `src/exp_det_track/identity_reconciliation.py`:
  - `TrackletReconciliationGraph` (nodes, candidate edges, cannot-link constraints);
  - `ComponentConflictValidator.validate_merge` (already used by `canonical_store`);
  - `BipartiteAssignmentSolver.solve_assignment` (one-to-one assignment per time boundary).

  These are re-exported by `postprocess/identity_reconciliation.py`.
- **Cues** (research, not production yet): `candidate_generator.CandidateGenerator`, `build_tracklet_summary` and
  `estimate_tracklet_velocity` (motion); `multi_cue_fusion.MultiCueFeatureExtractor` and `compute_bbox_iou` (spatial).
- **Output contract.** A new background job (CPU lane, like `reconciliation_jobs`) writes versioned proposal artifacts
  under `matches/<m>/identity_proposals/` and never appends to the audit log. A proposal becomes authoritative only
  through a human `link_tracklets` event via `POST /identity/events`. The proposals are evaluated on a blind, frozen
  ground-truth set (Phase 7), not on the Phase 7A decisions.

## 26. Phase 7B (2026-12-16): shadow-mode automatic identity group proposals

### 26.1 Architecture

- **A separate layer.** Grouping proposals sit between candidates and canonical identities:
  source tracklet → reconciliation candidate → **group proposal** → canonical identity → roster player.
  - A proposal has its own ID (`pg_` + digest of mode and members), a run label (`G001`…) and a run ID
    (`gpr_` + digest of the run's semantic dependencies).
  - It never uses the canonical allocation ledger or display numbers.
  - It never writes the audit log, `decisions.json`, canonical projections, memory or galleries.
  - It becomes authoritative only through a human `link_tracklets` event (`POST /identity/events`); there is no
    acceptance endpoint.
- **Code.**
  - `src/identity/grouping.py`: the pure engine `propose_groups` and `GroupingProposalService` (persistence,
    freshness, read-only views).
  - `src/identity/grouping_jobs.py`: the `ipg_` background job type, using the same job store, worker, ownership lock
    and recovery as `igj_`/`irj_`, on the CPU lane.
  - `src/identity/grouping_evaluation.py`: the evaluation contract.
  - Changes in existing code: three lines each in `generation_jobs.py` and `generation_worker.py` to register the job
    type, plus 5 API routes.
- **Reused.**
  - `BipartiteAssignmentSolver`: Hungarian assignment with dummy nodes, so no node is forced to link.
  - `ComponentConflictValidator`: transitive cannot-links.
  - `canonical_store.load_job_observations`: Stage 9 genuine frames, full extents and the media clock.
  - `CanonicalIdentityStore.current()`: assisted seeds and active cannot-links.
  - `ShadowReconciliationService._load_run_bundle`: checksum-verified candidates.
  - The existing ground-truth service, for evaluation.
- **Not reused.** `TrackletReconciliationGraph` uses integer IDs and its own speed and cannot-link review policy; job-
  scoped `TrackletRef` nodes are handled directly. `candidate_generator` and `multi_cue_fusion` (motion and spatial
  cues) are left for the multi-cue phase.

### 26.2 Algorithm `constrained_chain_assignment` 1.0.0 (parameters `UNCALIBRATED_HEURISTIC`)

1. **Units.** Every Stage 9 tracklet is a node, including evidence-ineligible ones, which are counted for coverage.
   In ASSISTED mode each authoritative identity is one fixed unit.
2. **Edges.**
   - Candidates are normalised from (later query, earlier target) to chronological earlier → later, and duplicate
     representations collapse into one relationship.
   - Recorded per edge: similarity, rank, genuine and full-extent gaps, evidence availability, feature space,
     visibility status, unmasked fallback, reconciliation ambiguity flag, sample and prototype counts, and human
     constraint.
   - Explicit filters: ineligible evidence (similarity stays null and is never invented), cross-job, not
     chronologically separable (genuine co-presence), insertion into an authoritative identity's interior,
     AMBIGUOUS authoritative identity, human cannot-link, minimum valid samples.
   - Edges below `min_similarity` are recorded but not assignable.
3. **Assignment.** One predecessor and one successor per unit, maximising total similarity, with unmatched nodes
   allowed.
4. **Abstention.** `ABSTAINED_LOW_MARGIN` when any filter-passing competitor of either endpoint is within `min_margin`;
   this includes negative margins, where the global assignment chose against a stronger rival. The conservative
   profile also abstains on the reconciliation's own ambiguity flag.
5. **Global validation, before each merge, over the whole component.** Checked: transitive cannot-link, genuine
   co-presence of any two members, two authoritative identities, conflicting roster bindings. Edges are taken in a
   fixed order (similarity descending, then ID); a failure is `REJECTED_COMPONENT_CONFLICT`, and human decisions are
   never discarded to make room.
6. **Output.**
   - Groups of two or more members, with members in chronological order and a role for each (`MACHINE_PROPOSED` or
     `AUTHORITATIVE_MEMBER`), genuine gaps, supporting, competing and human-established relationships, review issues,
     reliability dependencies (unmasked appearance, visibility unavailable, no contextual cues), and status
     `PROPOSED` or `REVIEW_REQUIRED`. The latter applies on small margin, reconciliation ambiguity, limited
     observations or a review issue.
   - Every relationship's decision is recorded, and every unresolved tracklet with its reason.
   - A run whose dependencies changed reads `STALE`, and its groups read `effective_status=STALE`.
- **Profiles,** chosen a priori and not tuned on any reviewed decision:
  - CONSERVATIVE: `min_similarity` 0.80, `min_margin` 0.04 (the reconciliation's own ambiguity margin), abstains on
    the ambiguity flag.
  - EXPLORATORY: 0.70, 0.02, ambiguity flagged instead of abstaining.
  - Neither is calibrated, and neither forces a number of identities.

### 26.3 Modes, persistence, jobs and API

- **Modes.**
  - **UNASSISTED** reads only Stage 9, the evidence-derived candidates and the media clock. It needs a review-free
    run: decision-state revision `8e3cbc3e…` (the empty decision projection), and no candidate reviewed or blocked by
    a cannot-link. This is checked at submission and again in the worker. It never reads the audit log, canonical
    store or review issues (test K).
  - **ASSISTED** needs the job's current HEALTHY run. Canonical identities are fixed seeds and active cannot-links are
    hard constraints. It reads operator review issues from `matches/<m>/identity_review_issues.json` and records the
    respected identities in `authoritative_context`.
- **Persistence.** Runs live in `matches/<m>/identity_proposals/runs/gpr_…/` (`proposals.json` and `manifest.json`).
  - The content checksum excludes timings; the run ID is the digest of its semantic dependencies.
  - Dependencies: algorithm, configuration fingerprint, mode, job, reconciliation run and manifest hash, Stage 9, the
    evidence manifest, media timestamps and the source video. ASSISTED adds the canonical revision, event-log hash,
    roster hash, review-issues hash and the current run and its health.
  - Inputs are revalidated after computing and again under the publication lock, so there is no stale publication.
  - Runs are idempotent and earlier runs are kept.
- **Jobs.** `ipg_`, CPU lane. Duplicates are deduplicated; an identical completed job is reused while its run is
  CURRENT; a failed job resumes on resubmission; startup recovery is unchanged.
- **API.**
  - `POST /api/matches/{m}/jobs/{j}/identity/grouping-proposals` (`mode`, `profile`, `configuration`,
    `reconciliation_run_id`, `sync` for development only).
  - Job polling uses the existing `GET /identity/jobs/{id}`.
  - Read-only GETs: `/jobs/{j}/identity/grouping-proposals/runs`,
    `/identity/grouping-proposals/runs/{run}`, `/runs/{run}/groups` and `/runs/{run}/groups/{group}`.

### 26.4 Unassisted results on scratch copies (D21-migrated memory, fresh review-free RETROSPECTIVE runs)

The candidate counts match the baselines (2,371 / 644 / 507) and reconciliation is 2.4.0. Every run is deterministic
(the recomputation is identical) and CURRENT.

| Match | Profile | Tracklets / eligible | Selected edges | Groups (sizes) | Associated | Unresolved (abstained / ineligible / other) | Abstained rels | Conflicts rejected | Invalid co-present / cannot-link | Time | Storage |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Reference Night | CONSERVATIVE | 513 / 489 | 9 | 9 (9×2) | 18 | 495 (440 / 24 / 31) | 382 | 0 | 0 / 0 | 3.9 s | 2.34 MB |
| Reference Night | EXPLORATORY | 513 / 489 | 29 | 23 (19×2, 3×3, 1×5) | 52 | 461 (427 / 24 / 10) | 394 | 0 | 0 / 0 | 2.9 s | 2.46 MB |
| Daytime | CONSERVATIVE | 444 / 151 | 8 | 7 (6×2, 1×3) | 15 | 429 (115 / 293 / 21) | 83 | 0 | 0 / 0 | 1.4 s | 0.68 MB |
| Daytime | EXPLORATORY | 444 / 151 | 16 | 14 (12×2, 2×3) | 30 | 414 (118 / 293 / 3) | 90 | 0 | 0 / 0 | 1.1 s | 0.74 MB |
| Night Trial 4 | CONSERVATIVE | 204 / 120 | 7 | 5 (3×2, 2×3) | 12 | 192 (92 / 84 / 16) | 64 | 0 | 0 / 0 | 1.0 s | 0.52 MB |
| Night Trial 4 | EXPLORATORY | 204 / 120 | 12 | 9 (6×2, 3×3) | 21 | 183 (98 / 84 / 1) | 80 | 0 | 0 / 0 | 0.6 s | 0.57 MB |

- **Selected genuine gaps (medians).** Night 2.3 s (conservative) and 5.2 s (exploratory); Daytime 13.0 s and 15.2 s;
  Night Trial 4 1.1 s and 2.3 s. The maximum is ≤ 29.9 s, inside the 30 s retrieval window, so no long-gap discovery
  is claimed.
- **Conflict rejections.** None occurred: chain assignment over candidates that reconciliation had already filtered for
  overlap leaves no conflicting component. The validator is still exercised by the controlled tests and their negative
  controls.
- **Coverage.** Most tracklets stay unresolved by abstention; this is intended conservative behaviour, not a failure
  measure. Fewer groups is not an accuracy improvement.
- **Pre-step cost.** The D21 migration took 26 / 10 / 7 s and the reconciliation refresh 23 / 12 / 7 s.

### 26.5 Assisted demonstration (Phase 7A workspace, real API and background worker subprocesses)

| Run | Result |
|---|---|
| ASSISTED CONSERVATIVE `gpr_1348c678…` | 4 machine groups (10 tracklets); P1–P4 not extended; 0 violations; job wall 11.3 s |
| ASSISTED EXPLORATORY `gpr_a1c3eb3b…` | 9 groups; G003 = `EXTENDS_AUTHORITATIVE_IDENTITY` P1 + machine-proposed trk_0004 (REVIEW_REQUIRED, small margin); P1 unchanged |
| UNASSISTED on the current (reviewed) run | refused: `UNASSISTED_REQUIRES_REVIEW_FREE_RUN` (now at submission time) |
| UNASSISTED on the original review-free run `recon_481f6a29…` | the same groups as the scratch Night Trial 4 runs (5 / 9) |
| Duplicate submission | 200 `REUSED_COMPLETED` |

- **Identity state before and after, unchanged.** 8 audit records (`902d16e7…`), canonical `7d42ede4…`, memory
  `9a67264e…`, run `recon_344bd96e…` HEALTHY/CURRENT, P1–P4 members and supporting events, 3 cannot-links, and the
  video not outdated.
- **RI1.** Recorded as an OPEN, unconfirmed operator review issue. Assisted runs carry it in `authoritative_context`
  for P3/trk_0786.

### 26.6 Exploratory diagnostic vs the eight Phase 7A decisions (not accuracy; candidate-assisted, not a holdout)

- **Unassisted CONSERVATIVE.** Recovered 1 of 5 SAME_PERSON pairs (R1, similarity 0.913, margin 0.108) and missed 4:
  - R2 below 0.80 (0.799);
  - R5 and R8 abstained (a stronger rival existed);
  - R7 not selected by the assignment.

  0 of 3 DIFFERENT_PERSON pairs were contradicted.
- **Unassisted EXPLORATORY.** Recovered 1 of 5 (R2, as the chain trk_0004 → trk_0178 → trk_0438) and missed R1, R5,
  R7 and R8; 0 of 3 contradicted.
- These eight relationships were not used to choose any parameter.

### 26.7 Review pack and evaluation readiness

- **Review pack.** `%USERPROFILE%\SportsAlgo_demos\phase7a_night_trial4\proposal_review_pack\index.html` (1.5 MB,
  outside Git). It covers the unassisted conservative and exploratory runs and the assisted exploratory run, with
  contact sheets of 159 SHA-verified evidence crops, gaps, supporting and competing relationships, flags and the
  diagnostic table. It makes no decisions.
- **Evaluation contract.** `grouping_evaluation.pairwise_grouping_metrics` and `evaluate_proposal_run`:
  - Reported: pairwise precision, recall and F1 with numerators and denominators, false-merge and false-split pairs,
    group purity, association and unresolved coverage, and true pairs by gap bucket.
  - Abstention counts as a split; only `IDENTIFIED` ground-truth labels are evaluable, and the rest are reported as
    excluded.
  - There is no FROZEN dataset for any match, so the result is `NOT_MEASURED`.
  - A blind annotation pack was not built; the existing blind annotation service (queue and blind tracklet detail)
    is the route.
- **Limitations.**
  - Appearance only: Swin6 unmasked fallback with `ALL_ZERO_UNAVAILABLE` visibility, no motion, team or jersey cues.
  - Abstention dominates coverage.
  - Insertion into an authoritative identity's interior gap is not supported in assisted mode.
  - Single-job scope.
  - RI1 is open.

### 26.8 Regression results and data protection

- **Tests.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **594 passed** (576 + 18 new),
  0 failed, 773 s. `git diff --check` clean. The frontend was not re-run (no frontend change).
- **Original data.** After all experiments, the 14,596 files of the three real matches and the 159 protected files
  (including the Swin6 checkpoint) are SHA-256 identical, with no new files. The real store has no audit log and no
  `identity_proposals/`.

## 27. Phase 7C (2026-12-16): blind ground truth and frozen grouping baselines — ANNOTATION_REQUIRED

**Status: ANNOTATION_REQUIRED.** The blind annotation workflow, the frozen baselines and the evaluation tooling are
ready. No human ground-truth label exists yet, so retrieval, grouping and failure-attribution metrics are all
`NOT_MEASURED`. Nothing in this section is an accuracy result.

### 27.1 Reused services and narrow additions

- **Reused unchanged.**
  - `GroundTruthAnnotationService` and its API: DRAFT/FROZEN lifecycle, identities `GT_PLAYER_*`, six label states,
    condition tags, adjudication and revisions; the tracklet universe comes from Stage 9 including evidence-ineligible
    tracklets.
  - `ReIDEvaluationService`: Recall@1/5, Precision@1/5, MRR, coverage and gap buckets, evaluated on FROZEN datasets
    only.
  - `validate_no_split_leakage`.
- **The existing UI is not blind enough for this task.** The HumanReviewPage ground-truth tab is blind by itself, but
  its sibling tabs show candidates and similarities, and it has no crops for evidence-ineligible tracklets and no
  clips.
- **Additions** (tests in `tests/test_grouping_baseline_evaluation.py`, 8):
  - `src/identity/annotation_ingest.py`: a strict validator for blind-pack exports, plus ingestion into DRAFT datasets
    through the service. It is idempotent, records the reviewer and prediction exposure, and never freezes.
  - `grouping_evaluation.py`:
    - exclusion accounting (excluded tracklets and pairs, UNANNOTATED counted);
    - undefined denominators reported as `None`;
    - the predicted group-size distribution;
    - `unassisted_provenance` (baseline role verified);
    - a dataset/run source-video consistency check;
    - `attribute_failures`, which gives the first failure stage for each missed *consecutive* same-identity pair using
      stored decisions only, plus a false-link list.
- **Failure stages.** `GT_LABELS_GENUINELY_CO_PRESENT`, `NO_ELIGIBLE_APPEARANCE`, `OUTSIDE_SHORT_WINDOW`,
  `CORRECT_CANDIDATE_NOT_RETRIEVED` (with the reconciliation exclusion reason, or `NOT_IN_TOP_K`),
  `SIMILARITY_BELOW_THRESHOLD`, `AMBIGUOUS_COMPETITOR`, `CORRECT_CANDIDATE_RANKED_TOO_LOW`, `ASSIGNMENT_CONFLICT`,
  `COMPONENT_CONFLICT`, `UNATTRIBUTED`.

### 27.2 Dataset roles and leakage controls

| Match | Role | Source video | Notes |
|---|---|---|---|
| `match_a09ff1b0` Night Trial 4 | PILOT | `04fdf0f978a2…` | The Phase 7A reviewer is exposed to candidate predictions; a different reviewer is preferred; the 8 Phase 7A decisions are never imported |
| `match_5e40ba80` Reference Night | DEVELOPMENT | `2a2ae97bd010…` | Pack is built after the pilot proves usable (21 batches of 25) |
| `match_9eacf882` Daytime | DIAGNOSTIC | `ef1aed487f22…` | Readiness only (18 batches); annotation deferred |
| `match_5a8abb57` | EXCLUDED | `2a2ae97bd010…` | **Duplicate footage** of the DEVELOPMENT video; never a holdout |
| `match_88443e23` Night Trial 3 | ~~HOLDOUT_CANDIDATE~~ **EXCLUDED** (§27.8) | `53208b7f47d7…` | Corrected: a re-encoded copy of the DEVELOPMENT footage (Stage 9 byte-identical, frames identical); the earlier "distinct footage" claim relied on file hashes only |

No holdout exists yet; none is claimed.

### 27.3 Frozen unassisted baselines (before any label)

- **Workspace.** `%USERPROFILE%\SportsAlgo_demos\phase7c_ground_truth`, copied from the Phase 7B scratch runs.
  - Its 6,290 source files (input and outputs) are byte-identical to the operational originals.
  - It has no audit log, no canonical store and no review issues.
  - Every reconciliation run's decision state is empty (`8e3cbc3e…`); unassisted provenance is verified per run.
- **Fingerprints.** Configuration fingerprints: CONSERVATIVE `fdd8e567bf9f11cd…`, EXPLORATORY `573501be6ac30f21…`. Swin6
  checkpoint `ed8820feda35…`; reconciliation 2.4.0; grouping `constrained_chain_assignment` 1.0.0
  (UNCALIBRATED_HEURISTIC).
- **Frozen artifacts.** `frozen_predictions/`: 27 files (proposal runs, reconciliation bundles); `SHA256SUMS` sha
  `5ec2965fe8205dac…`, verified before every evaluation.

| Match | Profile | Proposal run | Content sha | Reconciliation run (candidates) | Video |
|---|---|---|---|---|---|
| Night Trial 4 | CONSERVATIVE | `gpr_b8abf7f1a7aa3d50e986` | `369f7dbf3fa6168f…` | `recon_35a1bfdf3200cbfe` (507) | `04fdf0f978a2…` |
| Night Trial 4 | EXPLORATORY | `gpr_9755779b8373b306540e` | `ee215c6bece05388…` | `recon_35a1bfdf3200cbfe` (507) | `04fdf0f978a2…` |
| Reference Night | CONSERVATIVE | `gpr_26fe562bb124f9fa2270` | `5b062f6fc3f0619f…` | `recon_a7f927b280c909eb` (2371) | `2a2ae97bd010…` |
| Reference Night | EXPLORATORY | `gpr_5b6225a56d182e7ceef8` | `468949e90ae499c5…` | `recon_a7f927b280c909eb` (2371) | `2a2ae97bd010…` |
| Daytime | CONSERVATIVE | `gpr_fcfb0f38732bf5e4a979` | `3ed74acbb5607ee6…` | `recon_c12b157a1813208c` (644) | `ef1aed487f22…` |
| Daytime | EXPLORATORY | `gpr_b23f8200972c0c7aacab` | `1348ce3490c6aa88…` | `recon_c12b157a1813208c` (644) | `ef1aed487f22…` |

### 27.4 Blind annotation workflow

- **Pack.** `annotation_packs/blind_match_a09ff1b0_job_d64aec91/`: 204 tasks (T001–T204, chronological, neutral) in
  9 batches of 25; 77 MB; built in 220 s with one sequential decode.
  - It reads only the source video, Stage 9 genuine boxes and the media clock. Excluded and verified absent: candidates,
    similarity scores, proposals, canonical identities, review history and memory.
  - Per task: the tracklet reference, the genuine interval (decoder-PTS seconds), 6 crops spread across the track
    (so switches are visible), first and last full-frame context with only that box drawn, and a 60-frame
    player-centred H.264 clip. All 204 clips decode.
  - Evidence-ineligible tracklets are included.
- **Annotation page.** A single offline page with:
  - a reviewer-built player reference panel showing the reviewer's own labels only, filterable across batches;
  - six states, confidence, condition tags and notes;
  - browser autosave, and JSON export and import to save and resume.

  A contaminated tracklet is labelled `CONTAMINATED_TRACKLET` without a player.
- **Tools** (workspace): `ingest_annotations.py` (DRAFT only), `freeze_dataset.py` (coverage, uncertain and
  contaminated counts, co-presence contradictions; explicit `--confirm`; PARTIAL noted), `evaluate_baseline.py`
  (checks frozen predictions, then retrieval, grouping and attribution).
- **Progress.** 0 of 204 Night Trial 4 tasks labelled.

### 27.5 Evaluation status

Candidate retrieval (R@1/5, P@1/5, MRR, coverage, gap buckets), grouping (pairwise TP/FP/FN, P/R/F1, false merges and
splits, purity, coverage, sizes) and failure attribution are all **NOT_MEASURED** (no FROZEN dataset). The 8 Phase 7A
relationships remain an exploratory diagnostic only (§26.6).

### 27.6 Tests and data protection

- **Tests.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **602 passed** (594 + 8 new),
  0 failed, 822 s. A first run was interrupted at about 99% without a result and was re-run in full. `git diff --check`
  clean. The frontend was not re-run (no frontend change).
- **Original data.** The 14,596 files of the three real matches and the 159 protected files are SHA-256 identical,
  with no new files. The real store has no audit log and no ground-truth dataset. The Phase 7A workspace audit is
  unchanged (8 records, `902d16e7…`).

### 27.7 Partial pilot evaluation (2026-12-16)

- **Annotation received.** Export `c65cd87d…` from reviewer **Ruturaj**, who declared prior exposure
  `PHASE_7A_CANDIDATE_REVIEW`. It labels **3 of 204** Night Trial 4 tracklets: T001–T003, the first tasks of batch 1,
  chosen by the reviewer and not a representative sample.
  - trk_0004 = GT_PLAYER_001, trk_0005 = GT_PLAYER_002, trk_0001 = CONTAMINATED_TRACKLET.
  - 2 players, 0 players with more than one identified appearance.
  - Validation passed: pack, match, job, video and Stage 9 hashes; no duplicates and no contradictions.
- **Dataset.** Imported as DRAFT `gt_c25dddf3e4f2`; the re-import was idempotent (0 applied, 3 unchanged). The
  pre-freeze checks passed, and it was frozen as **PILOT revision 1, PARTIAL**. The freeze event is recorded as an
  evaluation operator acting on user instruction; the annotations keep Ruturaj as author.
- **Baselines.** All 27 frozen files verified; the full configuration fingerprints (`fdd8e567bf9f11cd…095aed`,
  `573501be6ac30f21…eaac6dc`) equal the stored runs and the current code; nothing was regenerated or tuned.
- **Results.**
  - **Candidate retrieval: INSUFFICIENT_GROUND_TRUTH** (0 evaluable queries).
  - **Grouping, both profiles: INSUFFICIENT_GROUND_TRUTH.** 2 evaluable tracklets and 1 evaluable different-player
    pair; TP = FP = FN = 0; precision, recall and F1 undefined (0/0); association coverage 0/2 (conservative) and 1/2
    (exploratory).
  - **Failure attribution:** 0 pairs.
  - **Exclusions:** 202 tracklets (1 contaminated, 201 unannotated) and 20,705 pairs.
  - **Real-match Re-ID accuracy remains NOT_MEASURED.**
- **Contamination.** The contaminated trk_0001 was left unresolved by both runs (no link passes through it). trk_0786
  (RI1) was not annotated, so RI1 stays OPEN; the Phase 7A identities and R7 are unchanged.
- **Reference Night DEVELOPMENT pack.** Built after the pilot workflow was exercised: 513 tasks in 21 batches, 182 MB,
  blindness scan clean, all 513 clips decode.
- **No code change.** Production code is unchanged in this step. Focused tests were re-run (§27.9).

### 27.8 Holdout verification: Night Trial 3 rejected (duplicate footage)

`match_88443e23/job_66c2fc24` has a different file hash (`53208b7f…`, 307.5 s, original filename
`Video_Jersey_Day.mp4`), but:

- its **Stage 9 output is byte-identical** to the DEVELOPMENT job `match_5e40ba80/job_e9f2f4b9` (91,302 rows,
  513 tracks; the Phase 0 audit already listed 513 tracklets for both);
- **302 of 302** frames sampled at 1 s are perceptual-hash identical to the DEVELOPMENT video at **zero frame
  offset**;
- identity evidence and memory had been generated for it historically.

It is a re-encoded copy of the development footage and is **EXCLUDED**. The Night Trial 2 footage now has three
copies: `5e40ba80`, `5a8abb57` and `88443e23`. **The holdout is NOT_AVAILABLE.** New, unseen footage is needed,
verified by file hash, frame-level perceptual hashing and a Stage 9 comparison. File hashes alone were shown to be
insufficient.

### 27.9 Checks for this step

- Focused tests: `tests/test_grouping_baseline_evaluation.py` and `tests/test_identity_grouping.py` (see STATUS).
- Frozen-prediction checksums were verified by the evaluation tool; `git diff --check` clean.
- The full suite was not re-run: no production source changed since `2b0c2d5` (602 passed there).

### 27.10 Expanded pilot: revision 2 (2026-12-16)

- **Export.** `473274d8…` from Ruturaj (exposure `PHASE_7A_CANDIDATE_REVIEW`). It was imported into a **new revision**,
  `gt_500dee8d86a2` (revision 2, parent `gt_c25dddf3e4f2`, which stays frozen and unchanged). Checked, then frozen as
  PILOT, PARTIAL.
- **Coverage.** 26 / 204 tracklets (3 earlier + 23 new; T001–T036 in order with 10 skipped): IDENTIFIED 7,
  AMBIGUOUS 11, CONTAMINATED 4, INSUFFICIENT 3, UNKNOWN 1. 7 players, **0 with repeated appearances**: 0 same-player
  pairs and 21 different-player pairs (16 of them genuinely co-present). No contradictions; no change to revision 1
  labels.
- **Outcome A: INSUFFICIENT_GROUND_TRUTH.**
  - Retrieval: 0 evaluable queries.
  - Grouping, both profiles: TP = FP = FN = 0; precision and recall undefined.
  - Association coverage: 0/7 (conservative) and 2/7 (exploratory).
  - 0 false merges among the 21 different-player pairs (5 non-trivial).
  - 0 links through contaminated tracklets.
  - Attribution: 0 pairs.
  - Descriptively, 11 of the 26 labelled tracklets lack eligible appearance evidence.
  - **Real-match Re-ID accuracy remains NOT_MEASURED.**
- **Defect fixed.** `annotation_ingest` re-import was not idempotent for notes with surrounding whitespace (the
  service stores them stripped). It wrote two no-op `TRACKLET_UPDATED` events into revision 2 before the freeze (labels
  unchanged; recorded, not edited). The comparison now uses the stored, stripped form; the regression test fails
  without the fix (2 applied instead of 0).
- **Holdout.** Still NOT_AVAILABLE: Trial 3 is excluded as duplicate footage, and new footage is required.
- **Next.** More annotation: continue batches 2–9 so that the 7 players' later appearances are labelled. No algorithm
  experiment can be chosen from evidence yet.

## 28. Phase 8A (2026-12-17): reliability-aware multi-cue relationships and bounded historical retrieval

Implementation phase (product sequence changed by the user: functional backend first, accuracy later). Every parameter
is `UNCALIBRATED_HEURISTIC`, nothing is a probability, and **real-match Re-ID accuracy stays NOT_MEASURED**. The
frozen Phase 7B baselines and ground-truth revisions are untouched.

### 28.1 Architecture and reuse

- **`src/identity/multicue.py`: the relationship feature contract `relationship_features_v1`.** Per relationship
  (earlier → later TrackletRefs) there is one block per cue: appearance, temporal, spatial_continuity,
  motion_direction, boundary_reentry, scale_consistency, camera_motion, team, jersey. Each block carries `available`,
  `score` ∈ [−1, 1] (soft; `None` when unavailable, never invented), `reliability`, `flags` and `missing_reason`. The
  module also provides end-of-track summaries, tracklet quality diagnostics, `fuse` and `historical_candidates`.
- **Reused, not forked.**
  - `compare_tracklet_evidence` (the production similarity contract with the flagged unmasked fallback).
  - `load_evidence` + `load_tracklet_evidence` (verified Stage 2b sample features).
  - `load_job_observations` (genuine Stage 9 frames and the media clock).
  - `masked_cosine_with_unmasked_fallback`; the Phase 7B engine, assignment solver and `ComponentConflictValidator`.
  - The `ipg_` CPU job and `GroupingProposalService` persistence.
- **Not available, so explicitly missing.**
  - Camera motion, homography and pitch calibration: none exists in any pipeline output. Every image-position cue is
    `CAMERA_DEPENDENT`, low reliability, soft only, and never a hard rejection or pixel-speed threshold.
  - Per-tracklet team and jersey labels: those cues report `NO_TRUSTED_TRACKLET_TEAM_LABELS` /
    `NO_JERSEY_NUMBER_RECOGNITION`.
  - The research `multi_cue_fusion` and `candidate_generator` modules use their own integer-ID data structures; their
    ideas (end positions, velocity, IoU) were re-expressed on production observations instead.
- **Reconciliation 2.4.0 is unchanged.** Multi-cue ranking and historical retrieval are a layer applied by grouping on
  top of an explicitly selected reconciliation run, so old runs are never reinterpreted. The request contracts were
  extended on the grouping side (see 28.4).

### 28.2 Cues

- **Appearance (the base, never weighted away).** The candidate's median-of-best similarity, best exemplar, median
  pair, medoid, sample and prototype counts, reliability level (HIGH / MEDIUM / LOW from the counts), unmasked and
  visibility flags, and the reconciliation ambiguity flag. In the multi-cue profile an **appearance floor**
  (`min_similarity` − 0.05) keeps other cues from substituting for appearance.
- **Temporal.** Genuine gap, full-extent gap and both durations on the media clock. A soft prior that slightly
  favours short gaps; it is not a window.
- **Motion and spatial** (genuine observations within 1 s of the exit or entry):
  - feet position, a robust velocity (median of per-step velocities over media seconds), box height and frame
    boundary proximity;
  - spatial continuity: implied speed in box heights per second, against a 4 h/s scale;
  - direction: the cosine between exit velocity and displacement, only for gaps of 10 s or less;
  - boundary re-entry: same side +1, opposite −0.5;
  - scale consistency.

  Reliability decays with the gap (0.5 / 0.25 / 0.1).
- **Fusion.** `ranking_score = appearance + Σ w·r·s` over available non-appearance cues (weights: temporal 0.02,
  spatial 0.04, direction 0.02, boundary 0.02, scale 0.02; team and jersey 0). It is explainable per term, and with no
  active term it **is** the appearance similarity, exactly.

### 28.3 Tracklet quality and historical retrieval

- **Tracklet quality** (non-destructive).
  - Flags: `LOW_OBSERVATION_COUNT`, `POOR_VISUAL_EVIDENCE`, `ABRUPT_SCALE_CHANGE`, `MOTION_DISCONTINUITY` (more than
    1.5 box heights within two frames), `INCONSISTENT_APPEARANCE_SAMPLES` (minimum intra-tracklet cosine below 0.5),
    and `HUMAN_REVIEW_ISSUE` (ASSISTED review issues).
  - Status: `REVIEW_REQUIRED` when any of the switch-like flags fires; otherwise `LIMITED` or `OK`.
  - It never declares an identity switch and never segments a track.
  - It propagates as `TRACKLET_QUALITY_WARNING` (group REVIEW_REQUIRED) without changing membership.
  - **RI1 (trk_0786) is not flagged** (271 observations, minimum intra-tracklet cosine 0.899); it stays an open
    human-review issue.
- **Historical retrieval** (`HistoricalRetrievalConfig`, off by default).
  - **Independent of the rolling 30 s cache.** It covers genuine gaps above 30 s up to a horizon (default 300 s),
    within one job and one feature space; a mixed or unexpected Swin6 checkpoint disables it with
    `FEATURE_SPACE_INCOMPATIBLE`.
  - **No future evidence.** Targets always end before the query starts. CAUSAL mode additionally restricts queries and
    query samples to `as_of_timestamp` and requires it.
  - **Bounds.** At most 60 targets per query (nearest first), top 3 at or above 0.80 similarity, existing recent pairs
    skipped, and an ambiguity flag for close top-two results.
  - **Tagged and validated like any other edge.** Candidates are `retrieval_path=HISTORICAL` and go through the same
    filters, assignment, margins and whole-component validation; groups using them are flagged
    `HISTORICAL_LONG_GAP_LINK`.

### 28.4 Integration, APIs and persistence

- **`GroupingConfig` (additive).** New fields `cue_profile` (`LEGACY_APPEARANCE_ONLY` default |
  `MULTICUE_EXPERIMENTAL_V1`), `cue_weights`, `historical`, `spatial_scales` and `min_appearance_similarity`.
  - `semantic_dump()` omits them at their defaults, so the legacy fingerprints (`fdd8e567…`, `573501be…`) and run IDs
    are unchanged.
  - `with_multicue()` is the explicit opt-in.
- **Extended runs** add `stage_2b_sha256` and the multi-cue versions to their dependencies, so a changed embedding
  file stales them.
  - Their content adds `multicue` (cue availability, camera, team and jersey reasons, historical statistics, quality
    counts) and per-tracklet `tracklet_quality`.
  - Each relationship gains `features`, `ranking_score` and `retrieval_path`.
  - Timings are kept out of the content.
- **Request contract.** `POST …/identity/grouping-proposals` accepts `cue_profile`, `cue_weights` and
  `historical_retrieval`, through the same `ipg_` job.
- **New read-only GETs.**
  - `/identity/grouping-proposals/runs/{run}/relationships` (filter by tracklet, decision or path).
  - `/jobs/{j}/identity/tracklet-quality`.

### 28.5 Legacy equivalence

- **Unit level.** Zero extra weights reproduce the decisions, margins and groups exactly, and LEGACY runs carry no
  Phase 8A keys.
- **Real data.** Recomputing all 6 frozen Phase 7B baselines with the new code gives identical run IDs and identical
  groups, relationships, decisions and summaries.
  - The only content difference is two `null` keys (`authoritative_context`, `review_issues_considered`). They were
    added late in Phase 7B, after those runs were frozen, so the difference predates Phase 8A.
  - The frozen files themselves are unchanged and still match their checksums.

### 28.6 Operational comparison (unassisted, Phase 7B scratch copies, CONSERVATIVE / EXPLORATORY)

| Match | Variant | Relationships (historical) | Selected (historical) | Groups | Associated | Unresolved | Largest | Selected gap median / max (s) | Compute | Peak RSS | Run size |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Night Trial 4 | legacy | 507 | 7 / 12 | 5 / 9 | 12 / 21 | 192 / 183 | 3 / 3 | 1.1 / 18.7 · 2.3 / 27.7 | 0.1 s | 565 MB | 0.5 MB |
| Night Trial 4 | multi-cue | 507 | 5 / 10 | 4 / 7 | 9 / 17 | 195 / 187 | 3 / 3 | 1.8 / 18.7 · 1.7 / 27.7 | 2–3 s | 750 MB | 1.8 MB |
| Night Trial 4 | multi-cue + historical | 678 (171) | 1 / 6 (0 / 1) | 1 / 6 | 2 / 12 | 202 / 192 | 2 / 2 | 18.7 · 2.4 / 56.5 | 3 s | 754 MB | 2.4 MB |
| Daytime | legacy | 644 | 8 / 16 | 7 / 14 | 15 / 30 | 429 / 414 | 3 / 3 | 13.0 / 21.2 · 15.2 / 29.0 | 0.2–1.1 s | 583 MB | 0.7 MB |
| Daytime | multi-cue | 644 | 6 / 15 | 5 / 12 | 11 / 27 | 433 / 417 | 3 / 4 | 5.8 / 20.7 · 5.6 / 20.7 | 19 s | 747 MB | 2.4 MB |
| Daytime | multi-cue + historical | 785 (141) | 6 / 14 (1 / 1) | 6 / 12 | 12 / 26 | 432 / 418 | 2 / 4 | 10.5 / 50.0 · 6.8 / 46.5 | 17–29 s | 753 MB | 2.9 MB |
| Reference Night | legacy | 2,371 | 9 / 29 | 9 / 23 | 18 / 52 | 495 / 461 | 2 / 5 | 2.3 / 29.9 · 5.2 / 29.9 | 0.8 s | 678 MB | 2.4 MB |
| Reference Night | multi-cue | 2,371 | 11 / 36 | 11 / 30 | 22 / 66 | 491 / 447 | 2 / 4 | 2.3 / 29.9 · 4.8 / 29.9 | 8–10 s | 1,097 MB | 8.4 MB |
| Reference Night | multi-cue + historical | 3,399 (1,028) | 9 / 35 (2 / 5) | 9 / 33 | 18 / 68 | 495 / 445 | 2 / 3 | 5.2 / 68.1 · 5.2 / 68.1 | 19–22 s | 1,106 MB | 12.0 MB |

- **Constant across all 18 runs.** 0 active cannot-link violations, 0 invalid co-present memberships, deterministic
  recomputation, all CURRENT.
- **Historical retrieval cost.** 2,943 / 3,090 / 23,700 bounded comparisons (3 / 15 / 381 queries capped).
- **Historical links selected.** Gaps of 33–68 s, appearance 0.84–0.95, for example Reference Night
  trk_1068 → trk_1375 at 68.1 s.
- **Adding historical competitors can reduce coverage.** On Night Trial 4 conservative, groups went from 4 to 1,
  because the extra competing relationships reduced margins and the engine abstained. This is the intended
  conservative behaviour, not a quality signal.
- **Cue availability** (Reference Night multi-cue): appearance, temporal, spatial and scale 2,371/2,371; direction 967;
  boundary 611; camera, team and jersey 0.
- **Tracklet quality, REVIEW_REQUIRED:** 21 / 204 (Night Trial 4), 37 / 444 (Daytime), 136 / 513 (Reference Night).
- **No accuracy claim.** Coverage differences are not accuracy differences; real-match Re-ID accuracy stays
  NOT_MEASURED until the frozen ground truth has same-player pairs.

### 28.7 Limitations and readiness for 8B

- **Limitations.**
  - Image-plane cues without camera motion are weak, soft evidence.
  - No team or jersey sources exist.
  - Historical retrieval is appearance-only, single-job and capped by the horizon.
  - Assisted mode still cannot insert into an authoritative identity's interior gap.
  - Multi-cue compute is about 10–30× the legacy cost (still below 30 s per match).
  - Weights and scales are untuned guesses.
- **Readiness for 8B.**
  - The profiles are selectable through the existing job and API; explanations and quality diagnostics are exposed
    through read-only GETs.
  - The frontend has not changed yet.
  - The automated backend orchestration in 8B can chain: evidence job → reconciliation job → grouping job
    (legacy / multi-cue / historical) → review.

### 28.8 Tests and data protection

- **Tests.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **613 passed, 2 skipped**,
  0 failed (575 s). A second run with `-rs` (546 s) identified the skips: the live GPU end-to-end tests need
  `Video Testing (Yolo Versions)/Video_Testing_Day.mp4` and `…/Models/YOLO26m/yolo26m.pt`. That untracked folder is
  no longer in the worktree (it was present, and both tests passed, in earlier runs), and it was not touched by this
  work. Focused runs: `tests/test_multicue.py` 13 passed; with the grouping and evaluation tests, 39 passed.
- **Data.** The 14,596 original match files and 159 protected files are SHA-256 identical; the 27 frozen Phase 7B
  prediction files match `SHA256SUMS`; the ground-truth revisions `gt_c25dddf3e4f2` (rev 1) and `gt_500dee8d86a2`
  (rev 2) are FROZEN and VERIFIED; the Phase 7A audit is unchanged (8 records); the real store has no audit log.
  Experiments ran on the Phase 7B scratch copies only (results in `%USERPROFILE%\SportsAlgo_demos\phase8a_reports`).

## 29. Phase 8B (2026-12-17): automated match workflow and machine-proposed identity videos

Backend orchestration phase. One persistent, match-scoped workflow chains the existing jobs from an upload (or an
existing completed CV job) to a published proposal video. Processing completion is reported separately from identity
verification: a completed workflow is `READY_FOR_OPTIONAL_REVIEW`, never VERIFIED. No identity event is created, nothing
is auto-confirmed, `MatchCalibrator` stays `NOT_CALIBRATED`, and **real-match Re-ID accuracy stays NOT_MEASURED**.

### 29.1 YOLO assets investigation (§3)

- **Configured vs. present.**
  - `PLAYER_MODEL_PATH` points at `models/yolo26l.pt`, which does not exist.
  - The model registry recommends `Video Testing (Yolo Versions)/Models/YOLO26m/yolo26m.pt`. That untracked,
    gitignored folder had been removed from the worktree (it was not touched by earlier phases), so
    `resolve_verified_detector(None)` fell back to the repository-root `yolov8m.pt` with only a note.
- **Restore.** `yolo26m.pt` was found in a sibling SportsAlgo project folder. Its SHA-256 `401cea9a…0745d0b7` equals
  the `detector_sha256` recorded by every existing CV job, so it was copied back non-destructively. The file is
  gitignored (`*.pt`); nothing was downloaded or substituted.
- **Still missing.** `Video_Testing_Day.mp4` was not found anywhere under the SportsAlgo folders, so the two live GPU
  end-to-end tests still skip honestly.
- **Preflight.** Missing models are now an explicit preflight result rather than a silent fallback:
  - `MISSING_MODEL`;
  - `DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE` when only a non-recommended detector is available (the request
    must name it in `cv.detector_model_path`).
  A completed CV job never needs a detector: downstream processing is not blocked by fresh-video assets.

### 29.2 Architecture and reuse

- **`src/identity/workflows.py` (new).** Persistent workflow records at
  `matches/<m>/workflows/<wf>/workflow.json` plus an append-only `events.jsonl`. Each record holds:
  - identity: ID, match, source CV job and source video SHA;
  - configuration: the request, its semantic configuration and fingerprint, and the stage plan;
  - per stage: status, outcome, child job ID, child progress and duration;
  - execution: the children list, outputs, failure (stage, code, message, `retry_eligible`), attempts and
    `stale_recoveries`;
  - review readiness and `authoritative_events_created` (always 0).
- **Stages.** UPLOADED/PREFLIGHT → INPUT_ANALYSIS → CV_QUEUED → CV_RUNNING → TRACKLETS_READY → EVIDENCE_RUNNING →
  MEMORY_RUNNING → RECONCILIATION_RUNNING → GROUPING_RUNNING → PROPOSALS_READY → PREVIEW_RENDERING → COMPLETED.
  Terminal states: FAILED, RECOVERY_REQUIRED, CANCELLED. Starting from a CV job skips the input and CV stages;
  RAW_TRACKING skips every identity stage (TRACKLETS_READY → PREVIEW_RENDERING).
- **Reused, not reimplemented.** Every child goes through an existing submission service:
  - input analysis and CV: the `/process` body, factored into `_submit_cv_processing` and registered as a port;
  - evidence: `generation_jobs.submit`;
  - memory: reconciliation `ensure_prerequisites`;
  - reconciliation: `reconciliation_jobs.submit`;
  - grouping: `grouping_jobs.submit`;
  - rendering: new `irv_` jobs on the same store, dispatcher, worker, ownership locks and startup recovery (lane
    `render`; no GPU slot).
  No Redis, Celery or in-memory-only framework was added.
- **Non-blocking orchestration.** `advance()` takes a per-workflow lock with timeout 0 and never waits on a child: it
  submits or polls and returns. `WorkflowRunner` (a daemon thread in the API process, disabled in tests with
  `SPORTSALGO_WORKFLOW_RUNNER=0`) ticks every active workflow, so the orchestrator never holds a worker slot that its
  child needs. Manual endpoints remain unchanged.
- **Crash safety.**
  - Child IDs are deterministic: the submit services dedupe, and an existing CV job created after the workflow is
    adopted.
  - A crash between child creation and stage publication re-adopts the same child (`DEDUPLICATED`) instead of
    creating a second one.
  - Restart recovery uses the existing `recover_jobs` (interrupted children are requeued) plus `active_workflows`.

### 29.3 Profiles (§7)

- **Profiles.** `RAW_TRACKING`, `APPEARANCE_ONLY` (default), `EXPERIMENTAL_MULTICUE`,
  `EXPERIMENTAL_MULTICUE_HISTORICAL` and `ASSISTED_IDENTITY_PROCESSING`, plus `grouping_profile`
  (CONSERVATIVE/EXPLORATORY), cue weights, historical settings, CV settings and render settings.
- **Mapping.** `WorkflowRequest.grouping_job_request()` maps a profile onto the existing `GroupingJobRequest`:
  - the multicue profiles set `cue_profile=MULTICUE_EXPERIMENTAL_V1`;
  - `_HISTORICAL` additionally sets `historical_retrieval.enabled`;
  - ASSISTED sets `mode=ASSISTED`.
  Experimental cues are never enabled implicitly.
- **Fingerprints.** The workflow config fingerprint is recorded. The default request reproduces the frozen
  CONSERVATIVE fingerprint `fdd8e567…`, and the demo's grouping child recorded the frozen EXPLORATORY fingerprint
  `573501be…`.

### 29.4 Proposal overlay and video outputs (§10–§13)

- **Renderer.** One renderer (`render_overlay.py`) has three mapping modes:
  - **RAW:** no identity map.
  - **PROPOSED:** labels from one proposal run:
    - `G001 | PROPOSED` and `G001 | REVIEW REQUIRED`;
    - assisted runs add `PROPOSED EXTENSION` and `HUMAN-LINKED MEMBER`;
    - `MACHINE PROPOSAL` and `REAPPEAR +n.ns` on the second line;
    - colour keyed by proposal group;
    - HUD `Proposals: N groups | MACHINE, UNVERIFIED`;
    - unresolved tracklets are `UNKNOWN`.
    PROPOSED never shows VERIFIED or canonical P-numbers.
  - **CANONICAL:** the existing canonical overlay.
- **Run scoping.** G-labels belong to their proposal run: the overlay map records `proposal_run_id` and an
  `identity_mapping_revision`.
- **`src/identity/video_outputs.py` (new).** A registry at `matches/<m>/video_outputs/<job>/<rv_…>/{video.mp4,
  provenance.json}` plus `latest_<mode>.json`, outside `outputs/` and outside `pipeline_manifest.json`. The legacy
  `annotated_overlay.mp4` is therefore never overwritten, and D21 needs no exclusion list.
- **Render ID.** `rv_` + SHA-256 of the dependencies: renderer version, Stage 9 SHA, source video SHA, render
  config, plus either the proposal run ID, its content SHA and freshness, or the canonical mapping revision, plus the
  overlay-map SHA.
- **Publication.**
  1. Render in a `.tmp_<rv>_*` staging directory under a non-blocking per-render lock (`RENDER_IN_PROGRESS` if held).
  2. Transcode to H.264 (`libx264`, `yuv420p`, `+faststart`, `-fps_mode passthrough`) with imageio-ffmpeg 0.8.2,
     copying source audio.
  3. Verify the decoded frame count against video metadata.
  4. Re-validate dependencies (`STALE_DEPENDENCY`).
  5. `os.replace` the video into place.
  6. Write `provenance.json` last as the publication marker.
- **Media timing.** `media_timing` records `SOURCE_FRAME_RATE_PRESERVED` (verified CFR) or `NOMINAL_FPS_RETIMED`.
- **Access.** Read APIs validate the render ID format, check integrity and serve only registry paths.

### 29.5 APIs (§14)

| Route | Notes |
|---|---|
| `GET /matches/{m}/workflows/preflight` | read-only diagnostics |
| `POST /matches/{m}/workflows` | 202 CREATED/DEDUPLICATED/RESUMED, 200 REUSED_COMPLETED, 409 with preflight report |
| `GET /matches/{m}/workflows`, `GET …/{wf}` | status, children, per-stage progress, failure, `retry_eligible`, `review_readiness`, `outputs_freshness` |
| `POST …/{wf}/retry`, `POST …/{wf}/cancel` | retry from the failed/earliest invalid stage; cancel stops orchestration |
| `GET/POST /matches/{m}/jobs/{j}/videos` | list with freshness/integrity; render request (job-backed, deduplicated) |
| `GET …/videos/{rv}`, `GET …/videos/{rv}/download` | provenance; `video/mp4` from the registry only |

- **Scoping.** Every GET is side-effect free (a test checks the file tree before and after). Unknown or foreign
  jobs are rejected, with no fallback to another job.
- **Error codes.**
  - Preflight: `MISSING_SOURCE_VIDEO`, `MISSING_MODEL`, `DETECTOR_SUBSTITUTION_REQUIRES_EXPLICIT_CHOICE`,
    `INSUFFICIENT_STORAGE`, `INCOMPATIBLE_SOURCE_JOB`.
  - Input and CV: `INPUT_ANALYSIS_FAILED`, `CV_EXECUTION_FAILED`, `CV_SUBMISSION_UNAVAILABLE`,
    `INCOMPATIBLE_ARTIFACTS`.
  - Identity stages: `EVIDENCE_GENERATION_FAILED`, `MEMORY_RECOVERY_REQUIRED`, `RECONCILIATION_FAILED`,
    `GROUPING_FAILED` / `GROUPING_INPUT_INCOMPATIBLE`, `RENDERING_FAILED`.
  - Control: `CANCELLED`, `STALE_DEPENDENCIES`, `ORCHESTRATION_ERROR`.

### 29.6 Defects found and fixed during the operational run

1. **Degraded extended grouping could be published (Phase 8A defect).**
   - With the source video unavailable, the evidence samples load as `EVIDENCE_STALE`/empty. A multicue or
     historical run was still published with `historical.queries = 0` and no `disabled_reason`.
   - Its run ID (dependencies) equals the healthy run's, so after the video returned it read as CURRENT and would be
     reused indefinitely.
   - **Fix:** extended grouping now refuses to publish without verified evidence, and the workflow reports
     `GROUPING_FAILED` (retryable). Legacy appearance-only runs do not read samples and are unaffected.
   - The fault-injection artifacts were moved, not deleted, to `quarantine_fault_injection/` in the demo workspace.
     The healthy rerun produced the same run ID with 171 historical relationships.
2. **Abandoned render staging.**
   - A worker killed mid-render left a 392 MB `.tmp_rv_*` directory.
   - **Fix:** the per-render staging lock lets the next renderer of that render ID sweep its abandoned staging
     directories, including on the reuse path (published render or REUSED_COMPLETED job). A renderer that holds the
     lock is never swept, and other render IDs are never touched.
3. **Completed workflows could not report stale outputs.** `outputs_freshness` (CURRENT/STALE, read-only) was added.
   An identical resubmission of a completed workflow with stale outputs starts a new execution
   (`wf_…_<suffix>`) that reuses every still-valid stage.
4. **Historical enumeration was a full scan per query.** It is now a sorted index with a binary-searched window,
   walking back nearest-first and stopping at the cap (O(log N + cap)). Output is byte-identical: all 12 Phase 8A
   multicue runs recompute identically. 3,000 synthetic tracklets finish in under 20 s with comparisons ≤ 60 per
   query.

### 29.7 Operational demonstration (Night Trial 4, `match_a09ff1b0/job_d64aec91`)

Workspace: `%USERPROFILE%\SportsAlgo_demos\phase8b_workflow`, a clean copy of the original unassisted match (0 reviews).
A separate uvicorn backend ran on that store (`SPORTSALGO_DATA_ROOT`), the workflow runner was enabled, and children ran
in production worker subprocesses.

- **Production request.** `APPEARANCE_ONLY` + `EXPLORATORY`, from the completed CV job, with H.264 and audio:
  - submit 202 CREATED in 0.45 s;
  - evidence REUSED and memory handled by the reconciliation prerequisite (it was STALE in the original);
  - reconciliation 18.5 s, grouping 8.2 s, proposal check 0.06 s, render 292.6 s (frames 252 s + encode 30.5 s);
  - total 320 s.
  Output: 9 groups (4 PROPOSED, 5 REVIEW REQUIRED), 21 associated / 183 unresolved tracklets, render
  `rv_7626eb36ff6a5d9dbd37`, 220.7 MB.
- **Video verification.**
  - Format: H.264 High, yuv420p, 1920×1066, 30 fps, AAC stereo audio copied, faststart.
  - Frames: 3,103 decoded output frames = 3,103 source frames.
  - Alignment: 264 of 304 sampled frames best match offset 0. All 40 samples that favoured ±1 fall on duplicated
    source frames (source-neighbour difference 0.0 vs 2.28 for genuine neighbours; margin ≤ 0.027), so every
    distinguishable frame aligns at 0.
  - Labels: screenshots show `G001 | REVIEW REQUIRED` on #6 and #256 (same colour), `G004 | PROPOSED` on #2, #182
    and #555, `REAPPEAR +n.ns`, `UNKNOWN / UNASSIGNED` for unresolved tracklets, the proposal HUD and no P-numbers.
- **Profiles propagate.** Workflow group memberships equal the Phase 8A runs exactly:

  | Profile | Groups | Phase 8A match |
  |---|---|---|
  | APPEARANCE_ONLY | 9 | identical |
  | EXPERIMENTAL_MULTICUE | 7 | identical |
  | EXPERIMENTAL_MULTICUE_HISTORICAL | 6 | identical (171 HISTORICAL relationships, 1 selected) |

  The grouping job records `cue_profile` and the full `historical_retrieval` block.
- **§18 exercises.**

  | Exercise | Result |
  |---|---|
  | Duplicate while active | DEDUPLICATED (0.03 s) |
  | Duplicate after completion | REUSED_COMPLETED (0.22 s), no new child jobs |
  | Backend + worker killed mid-render | restart: `job_interrupted` → `job_requeued` → attempt 2 published; no earlier stage re-ran |
  | Downstream failure (source video hidden at grouping) | RENDERING_FAILED (`MISSING_SOURCE_VIDEO`), retry eligible; retry re-ran only the render (same `irv_` job, attempt 2) |
  | Dependency change (published proposal run removed) | `outputs_freshness=STALE`; resubmission → new execution, reconciliation REUSED_COMPLETED, only grouping + render re-ran |
  | Cancellation during render | CANCELLED in 0.02 s; the shared child finished; retry adopted it (REUSED_COMPLETED, 0.38 s) |

- **Store diff.** Before vs. after all exercises:
  - 1,042 protected files are identical: Stage 1–9 outputs, `pipeline_manifest.json`, the input video, reviews,
    roster, knowledge, references, preprocessing and CV job records.
  - Changed: only the derived memory projection (rebuilt from STALE) and the reconciliation `latest_by_job`
    pointer.
  - Created: no canonical records and no audit log.
- **Open it.** `start "" "%USERPROFILE%\SportsAlgo_demos\phase8b_workflow\store\matches\match_a09ff1b0\video_outputs\job_d64aec91\rv_7626eb36ff6a5d9dbd37\video.mp4"`
  (PowerShell: `Invoke-Item "$env:USERPROFILE\SportsAlgo_demos\phase8b_workflow\store\matches\match_a09ff1b0\video_outputs\job_d64aec91\rv_7626eb36ff6a5d9dbd37\video.mp4"`).

### 29.8 Fresh-video CV smoke test (§19)

- **Input.** A 15 s excerpt of Night Trial 4 (450 frames, re-encoded H.264) uploaded as a new match `match_8921e210`.
  The footage is not unseen; it is a fresh CV execution on a new upload.
- **Preflight.** READY, with the restored detector (SHA `401cea9a…`) and the Swin6 checkpoint.
- **Run.** One `POST /workflows` (no source job) ran end to end in 189 s:
  - input analysis (the upload's own analysis was adopted) 2.5 s;
  - GPU CV (`deep_eiou_swin6`, yolo26m, RTX 4060) 99.0 s;
  - GPU evidence 24.4 s;
  - reconciliation 6.1 s, grouping 4.1 s, render 52.6 s.
- **Output.** 47 tracklets, 3 groups (all REVIEW REQUIRED); MP4 450/450 frames, aligned, H.264 + AAC.
- **Resources.** Peak python working set 3.0 GiB; GPU peak 2,049 MiB.

### 29.9 Phase 7A compatibility (§20)

On a copy of the Phase 7A store, an `ASSISTED_IDENTITY_PROCESSING` workflow and a CANONICAL render ran in process
through the production worker entry point. The 7A state is unchanged:
- the audit: 8 records, SHA `902d16e7…`;
- P1–P4: the same `cid_…`, numbers and PROVISIONAL states;
- 3 active cannot-links;
- canonical projection revision `7d42ede4…` and memory revision `9a67264e…`;
- `identity_review_issues.json` (RI1) unchanged.

The only file rewritten was the reconciliation `latest_by_job` pointer: the timestamp changed and the run is
identical. On tracklet #178 the same frame shows `G003 | HUMAN-LINKED MEMBER` (PROPOSED) and `P1 | UNVERIFIED`
(CANONICAL), and the machine extension #4 shows `G003 | PROPOSED EXTENSION`. The original 7A store is byte-identical
(1,171 files).

**Wording nit (not changed):** the authoritative member's second line reads `MACHINE PROPOSAL`, which names the overlay
mode. Changing renderer text requires a renderer version bump, which marks all published renders STALE.

### 29.10 Performance (§23)

| Measure | Value |
|---|---|
| Submission latency | 0.15–0.55 s CREATED; 1.2–1.7 s when the request synchronously walks reuse checks |
| Duplicate / completed reuse | 0.03 s / 0.22 s |
| Child start latency (submit → worker start) | 3.6–6.6 s (worker subprocess start-up) |
| Overlay mapping (204 tracklets) | 0.06 s |
| Render, 103 s 1080p clip | 234–273 s frames + 30–44 s encode (≈ 2.7× real time on CPU) |
| Peak RAM / GPU | downstream-only 1.34 GiB / 0 MiB; fresh CV 3.0 GiB / 2,049 MiB |
| Output size | 219–221 MB per 103 s render (~17 Mb/s); workflow record ≈ 9–11 kB |

The main demo used existing Stage 1–9 artifacts; only the §19 smoke test ran fresh CV.

### 29.11 Limitations

- **Rendering cost.** Rendering is CPU-bound and about 2.7× real time at 1080p. Long matches need the `scale`
  setting or a GPU encoder.
- **Cancellation.** Cancel does not kill shared children; the identity job layer has no cancel operation, and
  children can serve several workflows.
- **RAW_TRACKING.** It renders tracking only (PREFLIGHT → TRACKLETS_READY → PREVIEW_RENDERING); no identity stage
  runs, so it produces no proposals.
- **Single process.** One API process runs the runner; multi-host scheduling is out of scope.
- **Not done.** Group-review APIs (8C), frontend changes and long-video testing were not started.

### 29.12 Tests and data protection

- **Tests.** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation -rs` → **628 passed, 2 skipped**,
  0 failed (811.8 s).
  - The 15 new tests are in `tests/test_workflows.py`; the focused run with `tests/test_multicue.py` and
    `tests/test_identity_grouping.py` gave 46 passed.
  - The skips are `test_identity_workflow.py:461` (real video or checkpoints unavailable) and
    `test_pipeline_integration.py:479` (local GPU checkpoints/video missing): `Video_Testing_Day.mp4` is still
    absent.
  - Frontend: unchanged and not re-run. `git diff --check` is clean.
- **Data.**
  - The 14,596 original match files and the 159 protected files (including the Swin6 checkpoint) are SHA-256
    identical.
  - The 27 frozen Phase 7B prediction files match `SHA256SUMS`, and both ground-truth revisions match their
    checksums.
  - The original Phase 7A store is byte-identical (1,171 files; audit `902d16e7…`, 8 records).
  - All demos ran on copies under `%USERPROFILE%\SportsAlgo_demos\phase8b_workflow`. No video, screenshot, crop or
    generated artifact is committed.

## 30. Phase 8C (2026-12-18): backend product APIs, group-level Human Review and player identity services

**Scope.** Phase 8C adds group-level Human Review of machine proposals, match, canonical and proposal timelines,
the dashboard, evidence and video access, the D18 fix and typed frontend contracts.
- **Phase 9A contract:** `SPORTSALGO_FRONTEND_API_REFERENCE.md`.
- **Not included:** no model, threshold or pipeline change, and no auto-confirmation.
- **Accuracy:** real-match accuracy is still NOT_MEASURED.

### 30.1 Starting state

- **Repository:** `semiautomated-workflow`, local = remote = `f4a7c13`. Python baseline 628 passed / 2 skipped;
  frontend 26 tests.
- **Workspaces:** `phase8b_workflow\store` and its `phase7a_compat_store` were copied to
  `%USERPROFILE%\SportsAlgo_demos\phase8c_review`.
- **Protection inventories,** written before any operational step:
  - the Phase 8B store (2,482 files) and its 7A compat store (1,172);
  - the original Phase 7A store (1,156) and the Phase 7C workspace (12,857);
  - `data/sportsalgo_local` (17,378);
  - the Swin6 / YOLO model files.

### 30.2 Architecture (reuse, no second writer)

| New module | Role | Reuses |
|---|---|---|
| `src/identity/group_review.py` | Review plan, durable batches, dispositions, DIFFERENT_PERSON, review queue | `identity_transactions` (`_Context`, `_build_event`, `submit_identity_event`, `publish_identity_projections`), `CanonicalIdentityStore.compute(extra_events=…)`, `GroupingProposalService` |
| `src/identity/identity_timelines.py` | Canonical / proposal timelines, metrics, observation pages, tracklet evidence view | `load_job_observations` (cached Stage 9 index + media clock), `load_evidence` (verified manifest) |
| `src/identity/match_overview.py` | Dashboard, video discovery (current vs historical) | `canonical_lookup`, `list_workflows` / `status_view`, `GroupingProposalService.list_runs`, `video_outputs.overlay_for_mode`, `identity_projection_status` |
| `src/identity/read_snapshot.py` | Request-scoped read memo (like `verified_snapshot`; never global; writers never use it) | — |

**Small changes to existing code**
- **`identity_transactions`:**
  - `submit_identity_event(publish_projections=False)` (batches refresh projections once at the end; the commit
    point is unchanged);
  - `validate_identity_event` (dry run);
  - `_Context` reuses an in-memory projection already computed for exactly the same dependency revision.
- **`grouping`:** `load_run`, `freshness` and `_current_run` are memoised inside a read snapshot.
- **`video_outputs.overlay_for_mode`:** memoised the same way.
- **`api_router`:** 19 new routes; D18; HEAD on media routes.
- **`tests/test_canonical_player_mapping._setup_prompt08_workspace(empty_roster=True)`:** builds a fixture match
  with no roster.

**Lock order.** `identity_review_batches`, held for one batch execution, is outermost. It is never taken while the
writer, generation or REVIEW_MEMORY lock is held. Dispositions use their own `identity_review_dispositions` lock.

### 30.3 Review planning and batch semantics (§6–§8)

- **Plan** (`POST /identity/review/plan`, never writes).
  - **Selection:** group members minus persisted exclusions, minus request exclusions. Explicit
    `selected_tracklet_ids` override.
  - **Relationships:** supporting edges with both endpoints selected, minus rejected or deferred ones. Explicit
    `selected_relationship_ids` override.
  - **Explicit human links:** `additional_links` are the only bridge.
  - **Connectivity** counts existing canonical membership as connected. More than one component →
    `DISCONNECTED_SELECTION`, with the components listed and no operations.
  - **Operations:** one `link_tracklets` per selected relationship that is not already satisfied.
    `MERGES_IDENTITIES` happens through reallocation, so the earliest identity survives (invariant 9).
  - **Validation:** every planned event is simulated together on one pinned snapshot
    (`compute(extra_events=…)`). The result must be one non-AMBIGUOUS identity covering the selection, with no new
    conflicts and no projection issues. Acknowledgeable warnings need `acknowledge_warnings`; hard conflicts can
    never be acknowledged.
- **Batch** (`POST /identity/review/batches`).
  - **Journal:** `matches/<m>/identity_review/batches/grb_<hash(match, key)>.json` is written before the first
    append. It records the request fingerprint, plan, baseline (audit records + dependencies) and operations with
    deterministic keys `grb:<hash>:opNNN`.
  - **Execution:** each operation is committed through `submit_identity_event` with
    `expected_canonical_revision`.
  - **Before each operation:**
    - a cheap check (audit rows + dependency checksums) detects unrelated changes;
    - if any are found, the remaining operations are re-simulated against the current state, and a failure →
      `STALE_REVIEW_PLAN` with nothing further committed.
  - **After the last operation:** projections are published once.
  - **Outcomes:** COMMITTED / ALREADY_COMMITTED / NOTHING_TO_COMMIT / RECOVERY_REQUIRED / REFUSED /
    STALE_REVIEW_PLAN / PARTIALLY_COMMITTED.
  - **Exact retry:** found by key before any revision check, so a retry is recognised even though its own events
    advanced the revision.
  - **Resume:** an operation whose key is already in the audit (crash after append) is marked COMMITTED
    (`recovered_from_audit`).
  - **No atomicity claimed;** committed events are never revoked to hide a partial failure.
- **Dispositions** (`identity_review/dispositions.jsonl`, fsynced, idempotent per key, `authoritative: false`):
  - `EXCLUDE_` / `RESTORE_MEMBER`, `REJECT_` / `DEFER_` / `RESTORE_RELATIONSHIP`, `REJECT_` / `DEFER_` /
    `REOPEN_PROPOSAL`;
  - `DIFFERENT_PERSON_RECORDED`, a pointer to the authoritative cannot-link event.
  - Rejection and deferral never create negative identity evidence.
  - The review queue derives UNREVIEWED / IN_REVIEW / DEFERRED / REJECTED / PARTIALLY_ACCEPTED / ACCEPTED from the
    journal and batches, reconciled against the audit, so it survives restarts.
- **Other human actions** go through the existing Phase 6 route: manual link, merge, split, revoke, and roster
  assignment or removal (`assign_identity_to_roster` / `revoke`). It now has a dry-run twin
  `POST /identity/events/validate`.

### 30.4 Timelines, metrics and evidence (§10, §11, §13, §14)

- **Canonical timeline:** appearances give the full extent (including synthetic rows) separately from genuine
  observations.
  - Genuine intervals are maximal runs of consecutive genuine frames. An interval's duration is
    `t(end+1) − t(start)` on the job media clock (D20).
  - Gaps are classified as `TRACKLET_BOUNDARY` (≤ 2 frame periods) or `NOT_OBSERVED`. NOT_OBSERVED is not a
    confirmed disappearance and is not playing time.
- **Metrics:** taken over the union of members' genuine frames (no double counting; overlaps reported).
  - `UNSUPPORTED_METRICS` lists distance, speed, pitch coordinates, playing time, possession and tactics as
    UNAVAILABLE.
  - Observations are paged image-space boxes (`include_synthetic`, `stride`).
- **Proposal timeline:** the same member semantics plus supporting and competing relationships with cue explanations
  (`score_semantics: UNCALIBRATED_SIMILARITY`), quality (multicue runs) or `NOT_COMPUTED_FOR_RUN`, review state,
  freshness, and acceptance blocked when STALE.
- **Evidence:** crops come only from the verified manifest. Stale evidence has no URLs and ineligible tracklets have
  no crops. No clip files are generated; a playback window seeks the range-capable source video.

### 30.5 Dashboard and video access (§12, §15, §16)

- **`GET /overview`:**
  - Workflow, tracklets (evidence-eligible / ineligible), machine proposal coverage (not authoritative) and
    canonical coverage are separate sections.
  - It also reports ambiguous identities, pending reviews, batches needing attention, projection consistency
    (memory check excluded for cost), video modes and `real_match_reid_accuracy: NOT_MEASURED`.
- **`GET /videos`:**
  - Covers the source video and every registered render with freshness (computed once per distinct mode / run /
    config), plus `is_current` per (mode, proposal run). Older renders are HISTORICAL and stay downloadable.
  - `GET|HEAD …/videos/{rv}/download` and `GET|HEAD /source-video` stream from disk (Starlette `FileResponse`):
    206 / 416 ranges, `Accept-Ranges: bytes`; only registered files are served.
- **After a review:** the batch response reports `affected.video_outputs` (CANONICAL → STALE; unassisted PROPOSED
  stays CURRENT), `affected.proposal_runs` (ASSISTED → STALE) and a render hint. Nothing is rendered automatically.
  D21 holds: renders change neither canonical nor memory revisions (tested).

### 30.6 D18: fixed

- **Read-only routes:** `GET /roster`, `GET /teams` and `GET /players` use `read_roster()`.
  - No team records, `roster.json`, knowledge or preprocessing staleness are created.
  - Defaults are in memory (same IDs), with `initialized` / `read_only` flags added.
- **Explicit initialisation:** `POST /roster/initialize`, idempotent.
- **Compatibility:** the response shape is preserved (fields added only), and writers still initialise teams
  themselves.
- **Tests:** file-hash comparison before and after the GETs on an empty-roster match. Negative control:
  `get_roster()` writes, and the comparison catches it.

### 30.7 Operational demonstration (§20; copy of the Phase 8B workspace; real HTTP, port 8811)

`match_a09ff1b0/job_d64aec91`, appearance-only exploratory run `gpr_52ac…`. All responses are under
`phase8c_review\logs\demo_8c\`.

| Step | Result |
|---|---|
| Overview | 204 tracklets (120 evidence-eligible); 9 machine groups, 21 associated / 183 unresolved; 0 canonical identities; 9 pending reviews; NOT_MEASURED; projection CONSISTENT (3.8 s cold-ish) |
| Workflow `wf_06c3…` | COMPLETED, APPEARANCE_ONLY, outputs CURRENT (0.17 s) |
| Groups / timeline | G002 = trk_0004 → trk_0178 → trk_0438. Genuine 0–0.53 s, 11.6–27.37 s (463 genuine, 11 synthetic rows excluded), 55.03–66.73 s. Gaps 11.07 s and 27.67 s, NOT_OBSERVED. 2 supporting (0.803 / 0.799, margins 0.025 / 0.037), 14 competing, flags RECONCILIATION_AMBIGUITY_FLAG + SMALL_SIMILARITY_MARGIN |
| Evidence | trk_0178 crop served (JPEG), media clock DECODER_PTS_VERIFIED |
| Plan (whole group) | READY, 2 link operations, NEW_IDENTITY, simulated PROVISIONAL |
| Exclude end member trk_0438 | READY for {trk_0004, trk_0178}; pe_48a0… stays unresolved |
| Exclude middle member trk_0178 | DISCONNECTED_SELECTION `[[trk_0004], [trk_0438]]`, 0 operations (no invented bridge) |
| Dry-run validation | `valid: true`, nothing appended |
| Videos | 4 PROPOSED outputs (one per run), all CURRENT; RAW / CANONICAL NOT_RENDERED |
| MP4 seek | 1 MiB range in the middle of the 220.7 MB proposal video → 206 in 0.03 s; beyond end → 416; source-video range 206 (`ftyp`) |
| Store diff | **0 files changed.** No review decision was committed on real footage |

### 30.8 Controlled group-review fixture (§21; temporary stores, `tests/test_group_review.py`)

**Fixture:**
- G001 = trk_0104 → trk_0218 → trk_0250 (trk_0218 has 11 synthetic rows), plus the competing tracklet trk_0219.
- G002 = trk_0300 → trk_0320.
- The roster is empty and no identity exists at the start.
- Decisions come from a labelled fixture reviewer.

| § | Exercise | Result |
|---|---|---|
| A–C | Group, plan, exclude | Plan READY (2 operations, PROVISIONAL); `EXCLUDE_MEMBER trk_0250` writes no audit record; the plan follows it (1 operation) |
| D–F | Commit, identity, retry | 201 COMMITTED; one identity {0104, 0218}; trk_0250 UNKNOWN; exact retry ALREADY_COMMITTED with the same events and no new audit rows; same key with a different body → IDEMPOTENCY_KEY_REUSED |
| G–H | Restart | Same cid and number; batch COMMITTED; queue: G001 ACCEPTED (exclusion kept), G002 UNREVIEWED |
| I | Incompatible group | Cannot-link 0300–0320 → plan BLOCKED, commit 409 REFUSED, audit unchanged. Transitive 0104–0250 cannot-link: each pairwise link validates, the whole group is BLOCKED |
| Negative control | Pairwise-only plan validation | The batch starts and stops PARTIALLY_COMMITTED at IDENTITY_CONFLICT. Whole-component validation is what prevents partial writes; the per-event gate still blocks AMBIGUOUS |
| J/K | DIFFERENT_PERSON vs rejection | DIFFERENT_PERSON → one `cannot_link_tracklets` event + pointer disposition. REJECT_PROPOSAL / DEFER_RELATIONSHIP → no event, revision unchanged; the deferral persists across restart and leaves the relationship unselected |
| L/M | Interrupted batch | Process killed after the first append → GET batch PARTIALLY_COMMITTED (1 committed, 1 pending), queue PARTIALLY_ACCEPTED. Exact retry → COMMITTED with op 0 `recovered_from_audit`; exactly 2 events |
| Concurrency | Change mid-batch; overlapping batches | A conflicting change between operations → revalidation fails → STALE_REVIEW_PLAN after 1 commit, nothing revoked. Two overlapping batches in threads → exactly one COMMITTED, one STALE_REVIEW_PLAN, no AMBIGUOUS identity |
| N | Stale inputs | Old revision → STALE_CANONICAL_REVISION; wrong proposal checksum → STALE_PROPOSAL; ASSISTED run made stale by a new constraint → plan STALE_PROPOSAL, commit refused |
| O | Disconnected subset | `[[0104], [0250]]` refused (PLAN_DISCONNECTED_SELECTION); an explicit human link then commits |
| P | Video freshness | CANONICAL NOT_RENDERED until rendered. After the review: CANONICAL STALE (HISTORICAL, still downloadable), unassisted PROPOSED CURRENT, no render job created; a new CANONICAL render is CURRENT; D21 revisions unchanged |

### 30.9 Phase 7A compatibility (§22; copy, real HTTP, port 8812)

- **Unchanged:**
  - audit `902d16e7…`, 8 records (unchanged after all reads);
  - P1 `cid_d34b55276d17a4d1bbc1d9d1` = trk_0178 / 0438 / 0765, P2 = 0286 / 0430, P3 = 0448 / 0786,
    P4 = 0317 / 0466, all PROVISIONAL;
  - 3 cannot-links;
  - RI1 OPEN, unconfirmed (not resolved).
- **P1 timeline:** gaps 27.667 s and 18.733 s NOT_OBSERVED (as in §24); genuine visible 44.40 s over 1,332 genuine
  observations; clock DECODER_PTS_VERIFIED.
- **Visible seconds** for P2–P4: 15.17, 18.57, 24.00.
- **Assisted queue:** G003 = EXTENDS_AUTHORITATIVE_IDENTITY, with human-linked trk_0178 / 0438 / 0765 and proposed
  extension trk_0004.
- **Videos:** the CANONICAL video is CURRENT.
- **Store diff:** **0 files changed.**

### 30.10 Performance (§23)

| Operation | Measured |
|---|---|
| Overview (204 tracklets, 4 runs, 5 workflows, 4 videos) | 17.1 s before the read snapshot. With it: 11–12 s on the first call in a new process, 1.0–1.1 s warm (3rd call), 3.8 s on the demo server's first request |
| Video discovery | 4.1 s cold, 0.8–1.2 s warm |
| Group listing / group timeline / review queue | 0.09 s / 0.26 s / 0.07 s |
| Review plan (real group) | 0.12 s (0.4 s on the 500-tracklet synthetic) |
| Evidence view / crop / dry-run validation | 0.04 / 0.11 / 0.05 s |
| Workflow status | 0.17 s |
| 7A copy: canonical identities / timeline P1 (first) / P2–P4 / observations page / player metrics | 0.05 / 0.44 / 0.04–0.06 / 0.04–0.09 / 0.04 s |
| 7A copy: overview (first request) / run list / assisted queue / assisted timeline / videos | 4.0 / 1.7 / 0.66 / 0.90 / 1.7 s |
| Synthetic 500 tracklets, 150 identities | Batch commit of 4 events 4.0 s (6.3 s before context reuse); exact retry 0.04 s; timeline 0.02 s; metrics page 0.03 s; overview 0.05 s |
| MP4 range seek (220.7 MB) | 0.03 s for 1 MiB |

**Remaining limits**
- **Cold dashboard:** dominated by the existing memory verification (hashes about 1,000 gallery files; Phase 10
  item).
- **Batch commit:** roughly 1 s per event at 300 events, because of the projection replay (O(events × components)),
  run about twice per event.
- **Rendering:** about 2.7× duration on CPU (§29.10; unchanged).

### 30.11 Security review (§18)

- **Verified:**
  - match / job isolation (a job of another match → 404);
  - explicit source references (`job_id` required; proposal run ↔ job checked);
  - ID validation and `safe_resolve` on every new path;
  - registered-only media (render IDs `rv_`, source video from metadata);
  - traversal refused;
  - upload extension / MIME / size checks;
  - required idempotency keys with reuse detection;
  - stale-revision checks;
  - coded errors.
- **Open (deployment prerequisites; not changed here):**
  - **No authentication or authorisation:** `reviewer` is self-asserted.
  - **CORS** is `*` with credentials, so any page open in the operator's browser can call a local backend.
  - **`/media/{path}`** serves any media file under the store root (not per-match authorisation).
  - **Single Uvicorn worker.**
- The backend must stay bound to `127.0.0.1` and must not be exposed publicly. It is not production-ready for
  hosting.

### 30.12 Backend readiness matrix

| Area | Implemented (production) | Experimental | Unsupported / limitation |
|---|---|---|---|
| Processing | Workflows (upload or CV job → proposals → proposal video), preflight, retry / cancel / restart recovery | EXPERIMENTAL_MULTICUE(_HISTORICAL) profiles | Long-video runs untested; render 2.7× real time |
| Proposals | Shadow-mode groups, relationships, quality, freshness, proposal timelines, review queue | Multicue cues (camera / team / jersey unavailable) | Weights UNCALIBRATED; no auto-acceptance |
| Human review | Plan, durable batches, dispositions, DIFFERENT_PERSON, link / merge / split / revoke / roster assign, dry-run validation | — | Batches are not atomic (resumable); reviewer not authenticated |
| Identities | Canonical store, timelines, metrics, observations, projection recovery | — | Physical metrics (distance, speed, pitch, playing time) unavailable |
| Evidence and video | Verified crops, evidence view, RAW / PROPOSED / CANONICAL registry, range streaming, freshness | — | No clip generation (seek instead) |
| Roster | Optional; read-only GETs (D18), explicit initialise | — | — |
| Evaluation | GT annotation, freeze, evaluation runs | — | Real-match accuracy NOT_MEASURED (no HOLDOUT, partial GT) |
| Operations | Local single-user backend, cross-process identity locks | — | No auth, CORS `*`, single worker, no hosting / TLS |

- **Recognition-quality limits:**
  - Swin6 has no usable part visibility (unmasked fallback flagged).
  - Similarity is uncalibrated.
  - Most tracklets abstain (183 of 204 unresolved).
  - RI1 shows a tracklet can contain two players; segmentation is not implemented.
- **Deployment prerequisites:** authentication with per-user reviewer identity, restricted CORS, TLS, a process
  model beyond one worker, storage backup, and a GPU encoder for long videos.
- **Blockers for Phase 9A:** none. Every product operation listed in the reference is available through the API
  without manual JSON or audit editing.

### 30.13 Tests and data protection

- **Python:** 17 new tests in `tests/test_group_review.py`; the focused identity suites passed 153/153.
  - Full suite: `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **645 passed, 2 skipped**, 0 failed (793 s), i.e. 628 + 17 new.
  - The 2 skips are unchanged: `test_identity_workflow.py:461` and `test_pipeline_integration.py:479`.
    `Video_Testing_Day.mp4` is still missing.
  - `git diff --check` is clean.
- **Frontend:**
  - `npm test` 30 passed (26 + 4 new in `tests/groupReview.test.ts`);
  - `npx tsc -b --noEmit` clean;
  - `npm run build` OK (chunk-size warning only, pre-existing).
- **Data.** SHA-256 inventories written before the operational steps are identical afterwards:
  - the Phase 8B store (2,482 files) and its 7A compat store (1,172);
  - the original Phase 7A store (1,156; audit `902d16e7…`, 8 records);
  - the Phase 7C workspace (12,857, including both frozen GT revisions);
  - `data/sportsalgo_local` (17,378);
  - the three Swin6 checkpoint directories (1,465 files each) and `yolo26m.pt`.
- **Frozen predictions:** the 27 frozen Phase 7B predictions match `SHA256SUMS`.
- **Demo copies:** both demo copies changed 0 files during the API runs.
- **Not committed:** no video, crop, screenshot, review decision or generated artifact.

## 31. Phase 9A (2026-12-18): frontend workflow and interactive Human Review

**Scope.** Phase 9A connects the frontend to the Phase 8B and 8C backend.
- **No changes to:** models, thresholds, Stage 1–9 behaviour or identity semantics.
- **Real-footage decisions:** none committed.
- **Accuracy:** real-match Re-ID accuracy remains NOT_MEASURED.
- **Operator guide:** `SPORTSALGO_FRONTEND_OPERATOR_GUIDE.md`.
- **Workflow document:** `semiautomated-workflow.md` §22.

### 31.1 Starting state
Branch `semiautomated-workflow`, local = remote = `adb1c16`. Baseline: Python 645 passed / 2 skipped; frontend 30.

### 31.2 Architecture

**Navigation.** The sidebar follows the analyst workflow (1 setup → 7 evaluation).
- New routes: `/matches/:id/identities`, `/videos` and `/evaluation`.
- Deep links keep `job`, `run`, `group`, `identity` and `tab` in the URL, so a refresh keeps the selection.

**Logic modules** (`frontend/src/lib/`, pure TypeScript, unit-tested):

| Module | Responsibility |
|---|---|
| `identityLabels` | One visual and text language per identifier level. |
| `workflowState` | Stage display from backend fields only; profiles (APPEARANCE_ONLY + CONSERVATIVE default); refresh recovery. |
| `poller` | One request in flight, abort on stop, backoff, bounded, request guard against stale responses. |
| `reviewSession` | Selection, confirmation gate, plan description, one idempotency key per confirmed plan, pending submissions persisted in `localStorage`, batch-outcome interpretation, action semantics. |
| `overviewModel` | Metric groups with denominators; setup and list states; cue-support table. |
| `videoModes` | Output status; media-clock seek targets. |
| `identityOps` | Phase 6 event payloads with a stable key and revision. |
| `reviewerName` | Explicit name; `requireReviewerName`. |

**Components:**
- `WorkflowPanel` (processing page), `MatchOverviewPanel` (analysis page);
- `GroupReviewWorkspace` + `ReviewQueueList` (Human Review default tab);
- `MatchVideoPlayer` / `EvidenceStrip` / `CropViewer`;
- shared `common/ui` (ID chips, dialog with Escape and focus handling, states, reviewer field);
- pages `IdentitiesPage`, `VideoOutputsPage`, `EvaluationPage`;
- a pre-knowledge panel on `RosterPage`.

**Not added:** no UI framework or component library. The only new dev dependency is `playwright-core` (browser tests,
no bundled browser).

### 31.3 Backend changes (additive)
- **Proposal timeline:** gains a `media_clock` block. Seeking must know whether times come from a verified clock; the
  first draft assumed verification and was corrected before testing.
- **Roster writes:** `RosterManager.update_team` and `update_player(team_id=…)` persist the in-memory default teams
  first. This is a D18 follow-up: editing a default team before initialisation used to return 404. Regression test
  added.

### 31.4 Defects found and fixed
| # | Defect | Fix |
|---|---|---|
| F1 | Legacy review components and the API client invented reviewer / annotator names (`'Analyst'`, `'Annotator_1'`) when the field was empty, recording decisions under a fabricated name. | Names are explicit and required (`requireReviewerName`); there is no default; the display shows `—`. |
| F2 | After a successful commit the result message disappeared: the page-level reload unmounted the workspace, and the timeline refresh reset the outcome. Found by the browser test. | The workspace refreshes itself; the outcome resets only when the group changes. |
| F3 | Default-team edit before roster initialisation returned 404 (D18 follow-up). | Authorised writes initialise defaults first. |
| F4 | The processing page overflowed by 3 px at 1024 px (a pre-existing parameter-key chip). | The chip now wraps. |
| F5 | Seek buttons below the fold moved a video that was out of view. | The player scrolls into view on seek. |
| F6 | Two reviewer fields on the Group review tab. | The header field is hidden on that tab. |

### 31.5 Real-browser verification (`frontend/e2e/phase9a.e2e.mjs`)

**Setup.** playwright-core 1.66.1 with the system Chrome, headless.
- Five real backends on isolated copies or controlled fixtures, behind `vite preview` with `SPORTSALGO_API_PROXY`.
- Final run: **16/16 scenarios passed, 0 console errors.**
- Evidence: `%USERPROFILE%\SportsAlgo_demos\phase9a_frontend\e2e_run3\` (`e2e_results.json`, 30 screenshots).
- Earlier runs: run 1 had 10/16 (selector errors and F2), run 2 had 14/16 (F2 remainder); both kept.

| § 24 | Scenario | Result |
|---|---|---|
| A | Start or follow a workflow, refresh, resume | Pass. The run created a workflow on the Night Trial 4 copy; the next run got `REUSED_COMPLETED` ("nothing was re-run"); REUSED stages shown. |
| B | Inspect a completed match | Pass: 204 / 120 / 21 / 183 / NOT_MEASURED |
| C, D | Proposal group, evidence, seeking | Pass: G002 with 9/9 crops loaded lazily; seek to 11.600 s (first genuine trk_0178) and 55.033 s (after the 27.7 s gap) |
| E | Valid review plan | Pass: READY; endpoint exclusion → 1 link decision; confirm disabled without reviewer |
| F | Disconnected selection | Pass: excluding trk_0178 → DISCONNECTED_SELECTION `[[trk_0004], [trk_0438]]`, no bridge |
| G | Conflicting plan | Pass: fixture G002 BLOCKED (CANNOT_LINK_VIOLATION), confirm disabled |
| H | Valid review on the controlled fixture | Pass: confirmation dialog → COMMITTED |
| I | Partial batch recovery | Pass: real interrupted batch (crash injected after the first append in the fixture builder) → retry of the exact persisted request → COMMITTED, 2 events, op 0 `recovered_from_audit` |
| J, K | Canonical identity, refresh | Pass: P1 = trk_0104 / 0218 / 0250, "Not roster-verified", 11 synthetic rows excluded; same P1 after reload |
| L | Video outputs | Pass: 7A copy plays CANONICAL; Night Trial 4 shows RAW / CANONICAL not rendered and PROPOSED current |
| M | Unavailable artifacts | Pass: fixture video error shown; no outputs listed |
| T30 | Layout and keyboard | Pass: 1440 / 1024 / 768 / 390 px across 4 pages, 0 px horizontal overflow; keyboard queue, checkbox and dialog, Escape |

**Not verified in the browser:**
- A STALE video label: it would need new decisions on real footage. The label is unit-tested.
- Retry after an injected workflow failure (unit-tested).

### 31.6 Real-data demonstration (§25)
- **Night Trial 4 copy:** everything in steps 1–7 (§31.5 B–F).
  - No decision or disposition was written (no `reviews` records, no `identity_review` directory).
- **Phase 7A copy** (browser and API):
  - P1 `cid_d34b55276d17a4d1bbc1d9d1` = trk_0178 / 0438 / 0765, gaps 27.7 s and 18.7 s, DECODER_PTS_VERIFIED.
  - P2–P4 are unchanged.
  - Audit `902d16e7…`, 8 records; 3 cannot-links; RI1 OPEN.

### 31.7 Performance (measured in the browser runs)

| Operation | Time |
|---|---|
| Overview, Night Trial 4 (first load per server) | 2.9–4.9 s |
| Overview, Reference Night 513 (cold) | 8.8–17.0 s |
| Review queue ready (9 groups) | 0.9–1.7 s |
| Review queue ready (513-tracklet run) | 1.7–1.8 s |
| 800-tracklet / 400-group fixture, first page | 5.6–6.5 s, then paging |
| Plan / commit / retry (fixture) | each under 1 s in the browser |
| Seek within the 114 MB source video | effectively immediate (byte ranges) |
| JS bundle | 1,046 KB (917 KB before); no code splitting yet |

No improvement claims are made; no comparative optimisation was performed.

### 31.8 Limitations (Phase 9A)
- **Security (unchanged):** no authentication, self-asserted reviewer names, CORS `*`, `/media` not scoped per
  match, single worker. The UI says so; it adds no fake login.
- **Pending submissions** are per browser (`localStorage`). Another browser sees the batch journal (queue state) but
  not the exact request.
- **Large queues:** paged, but the first page waits for the run list (freshness per run) and the full review queue.
- **Pair review, legacy roster mapping and ground truth** are kept as they were; only the name fallbacks changed.
- **Phase 9B:** comparison player, advanced timelines and exports are not started.

### 31.9 Tests and data protection
- **Python:** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **646 passed, 2 skipped**,
  0 failed (624 s; 645 + 1 new). The 2 skips are unchanged (`Video_Testing_Day.mp4` still missing).
- **`git diff --check`:** clean.
- **Frontend:** `npm test` 59 passed (30 + 29); `tsc -b --noEmit` clean; `npm run build` OK; `oxlint` 0 errors (warnings
  only, same patterns as existing pages).
- **Browser:** 16/16.
- **Data.** SHA-256 inventories written before testing are identical afterwards:
  - the Phase 8B store (2,482 files) and its 7A compat store (1,172);
  - the original Phase 7A store (1,156);
  - the Phase 7C workspace (12,857, including both frozen GT revisions);
  - `data/sportsalgo_local` (17,378);
  - the three Swin6 checkpoint directories (1,465 files each), `yolo26m.pt`, and `yolov8m/n.pt`.
- **Frozen predictions:** the 27 frozen Phase 7B predictions match `SHA256SUMS`.
- **Tests used copies only:** all browser tests used copies or fixtures under `%USERPROFILE%\SportsAlgo_demos\phase9a_frontend`.
- **Not committed:** no video, crop, screenshot, review decision or match state.

## 32. Phase 9B (2026-12-18): comparison player, timelines, analytics, inspector, exports and optimisation

### 32.1 Starting state
Branch `semiautomated-workflow`; local and `origin` were both `59fa589`. `README.md` (modified) and `DEPLOYMENT.md`
(untracked) are preserved and not committed.

### 32.2 Backend (read-only additions; no change to transactions, models, thresholds or grouping)
- **New module `src/identity/match_analytics.py`.** All read paths run in one `read_snapshot`. The overview's
  proposal-run rule is factored into `match_overview.select_proposal_run` and shared, so both choose the same run.
  - `match_analytics`: counts with definitions and denominators; the resolution cross-tab (cells sum to Stage 9);
    the distributions; potential (Σ size−1, hypothetical) vs reviewed consolidation; reappearance series bucketed with
    `evaluation.GAP_BUCKET_SPECS` (candidate / machine-selected / human-reviewed; independently evaluated =
    NOT_MEASURED); long-gap rows; recorded stage timings only.
  - `inspect_tracklet`: findings are backend reason codes with their source artifact, and nothing is inferred.
  - `export_dataset`: ten datasets.
    - **Pinning:** every page carries `source_fingerprint`, a SHA-256 over Stage 9, the source video, the canonical
      revision, the audit log, the disposition journal, the proposal content and freshness, and the evidence status.
    - **Hygiene:** strings that look like filesystem paths are withheld, and embeddings are never read.
  - `run_diagnostics`: Phase 10 benchmark schema 1.0.0. Peak GPU memory is recorded; CPU RAM and frontend timings are
    NOT_MEASURED unless supplied externally (`scripts/benchmark_snapshot.py`).
- **Routes:** `GET /matches/{m}/analytics`, `GET /matches/{m}/jobs/{job}/tracklets/{trk}/inspect`,
  `GET /matches/{m}/exports`, `GET /matches/{m}/exports/{dataset}` and `GET /matches/{m}/jobs/{job}/diagnostics`.
- **Additive video provenance** (`job_video_outputs`):
  - per row: `match_id`, `job_id`, `source_video_sha256`, `stage_9_sha256`, `renderer_version`, `media_timing` (from
    the render provenance), `output.fps` and `render_metrics`;
  - per job: `media_clock` (status, classification, nominal fps, verified) plus the source and Stage 9 hashes.

  Existing fields are unchanged.
- **Tests:** `tests/test_phase9b_analytics.py` (8). They cover:
  - analytics denominators and consolidation before and after a review;
  - bucket boundaries and undefined denominators;
  - read-only GETs (file-hash snapshot);
  - inspector reason codes (unresolved, cannot-link, member) and a 404;
  - export completeness across pages, and the fingerprint changing after a review;
  - the identity register and the interval filter;
  - export hygiene: no paths, embeddings or other matches, and bad parameters rejected;
  - video provenance fields;
  - diagnostics NOT_MEASURED fields.

### 32.3 Frontend
- **Logic modules** (`src/lib/`, unit-tested in `tests/phase9bLogic.test.ts`, 36 tests):
  - `videoSync.ts`: compatibility rules and the leader/follower controller. `SYNC_TOLERANCE_SECONDS` = 0.1. Explicit
    operator `play()` / `pause()`.
  - `timelineModel.ts`: lanes, gap labels, viewport zoom/pan, bounded aggregation, appearance navigation and keyboard.
  - `analyticsModel.ts`, `inspectorModel.ts` and `exportModel.ts`: RFC 4180 CSV with formula-injection protection, a
    parser, pinned collection, scrubbing, filenames, metadata and the Markdown report.
  - `loading.ts`: bounded concurrency and chunk retry.
  - `videoModes.ts` (extended): lifecycle (CURRENT / STALE / UNAVAILABLE / RENDERING / FAILED / CORRUPT),
    re-render actions and comparison candidates.
- **Components:** `ComparisonPlayer`, `AppearanceTimeline` (SVG, per-instance hatch, pointer and keyboard), `BarList`
  (single hue, table view) and `MatchAnalyticsPanel` (lazy).
- **Pages:**
  - new: `TrackletInspectorPage` and `ExportsPage`;
  - `VideoOutputsPage` rewritten (comparison, navigation by identity or group, lifecycle, provenance);
  - `IdentitiesPage`: register, timeline linked to the video, links;
  - `AnalysisWorkspacePage`: analytics.
- **Navigation and code splitting:** `App.tsx` routes are lazy (retried once, Suspense fallback, error boundary),
  with one icon chunk. The sidebar adds *Tracklet inspector* and *Exports & report*.

### 32.4 Defects found and fixed
1. **Player pause/play inversion.** An operator pause during an internal buffering pause was read as *play*,
   because the toggle used `video.paused`. Fixed with explicit intent in the controller; regression unit test T7b.
   Found by an intermittent browser failure (run 3).
2. **390 px overflow on the Analysis workspace.**
   - Unbreakable revision hashes in the consolidation notes;
   - a closed `<details>` table still counted in layout;
   - pre-existing legacy runtime-checkpoint and overlay-path strings.

   All now wrap or render only when opened.
3. **Tooltip-only definitions.** The eligible-coverage ratio and the metric definitions were only in tooltips, out of
   reach of keyboard and touch users. Both are now visible text.
4. **Group selector truncation.** The proposal-group selector loaded 200 of 400 groups without saying so. It now
   states "first 200 of 400" and links to Human Review.
5. **Comparison player remount.** The `panes` deep link did not remount the player, and lane clicks did full page
   loads. Both fixed.
6. **Test fixture (not product).** The synthetic test video was MPEG-4 Part 2, which Chrome cannot decode. It is now
   H.264, as real uploads are.

### 32.5 Real-browser verification (`frontend/e2e/phase9b.e2e.mjs`; run 4)
18/18 scenarios pass. The only console entry is Chrome's network log of the designed `409 IDENTITY_CONFLICT`
refusal in scenario C; there are 0 JavaScript errors.

**Night Trial 4 copy (read-only).**
- **Analytics:** 204 / 120 / 9 / 21 / 183; 10.29 % (21/204) and 17.5 % (21/120); potential consolidation 12
  (hypothetical); reviewed 0; NOT_MEASURED.
- **Comparison:** source vs PROPOSED SYNCHRONISED; drift 0 ms after pause; shared seek to 12.5 s on both panes;
  speed 1.5× propagated; G002 timeline jumps to 11.6 s and 55.033 s.
- **Inspector:** `trk_0007` shows INELIGIBLE_EVIDENCE; `trk_0178` has a Human Review link.
- **Exports:** a complete export (204 records) with a provenance sidecar.

**Phase 7A copy (read-only).**
- **Preserved:** P1–P4, 8 audit events (`902d16e7…`, byte-identical to its source) and 3 cannot-links.
- **Timeline:** P1 seeks to 11.6, 55.033 and 85.467 s; gaps 27.7 and 18.7 s.
- **Register export:** P1 = `trk_0178;trk_0438;trk_0765`, longest gap 27.667 s.
- **Comparison:** source, PROPOSED and CANONICAL in three panes, SYNCHRONISED.

**Scale.**
- **Reference Night (513 tracklets):** analytics 4.0 s; export 513 records over 3 pages of 200, no duplicates.
- **800-tracklet fixture:** 800 records over 3 pages; 400 groups.

**Controlled fixture (synthetic H.264, verified constant-frame-rate clock).**

| Scenario | Result |
|---|---|
| Explicit CANONICAL render | Works; nothing renders automatically |
| Comparison | Three panes SYNCHRONISED; 3 / 2 / 2 / 1 columns at 1440 / 1024 / 768 / 390 px, 0 px overflow; keyboard `l` steps +5 s |
| A. Bind | P1 becomes VERIFIED, same ID |
| H. Stale after review | CANONICAL STALE, re-render offered, no render started; I. explicit re-render makes it CURRENT and keeps the old one as historical |
| B. Merge | P1 + P2 merged; P1 survives |
| C. Refused merge | P1 + P3 refused with `IDENTITY_CONFLICT`; state unchanged |
| D. Split | P1 keeps its number; the departing tracklets become P4 |
| E. Revoke | P3 RETIRED |
| J. Restart | IDs and numbers identical after refresh and a real backend restart |
| F. Recovery | Interrupted batch reaches COMMITTED (`recovered_from_audit`) |
| G. Workflow retry | Genuine `RENDERING_FAILED` (undecodable source file); after restoring the file, browser retry reaches COMPLETED |

The RAW_TRACKING workflow in G was started through the public API, because the UI lists identity profiles only.

**Layout and loading.**
- **Overflow:** analysis, identities, inspector, exports and videos show 0 px overflow at 1440 / 1024 / 768 / 390 px.
- **Keyboard:** the timeline zooms and pans; `n` seeks to 11.6 s.
- **Code splitting:** the video, evaluation and export chunks load lazily and never appear in the initial load; deep
  links never render a blank page.

**Earlier runs.**

| Run | Result | Cause |
|---|---|---|
| 1 | 11/18 | Defects 2, 3 and 6, plus harness issues: range input set with `fill`; a fetch issued before navigation |
| 2 | 15/18 | Defect 2 (remaining part); harness waits |
| 3 | 17/18 | Defect 1 |

**Phase 9A regression** (`e2e/phase9a.e2e.mjs`, rebuilt 9A fixture): **16/16, 0 console errors**. Scenario L's
assertion was updated for the 9B lifecycle wording (an empty RAW slot shows `UNAVAILABLE` and "No RAW output
rendered"). The requirement is unchanged.

### 32.6 Bundle (Vite 8, same settings; `logs/bundle_sizes.json`)

| | 9A baseline | 9B |
|---|---|---|
| JS files | 1 | 33 |
| Initial JS (entry + modulepreload) | 1,046,171 B (271,092 gz) | 365,753 B (113,391 gz) — −65 % raw, −58 % gz |
| Total emitted JS | 1,046,171 B (271,092 gz) | 1,159,547 B (327,054 gz) — +11 % raw, +21 % gz |

The application as a whole did not get smaller. The new features add code, which is now loaded per route.

### 32.7 Latency investigation (§20)

**Browser, run 4 (cold contexts).**

| Measure | Night Trial 4 | Reference Night |
|---|---|---|
| App shell | 0.16 s | 0.11 s |
| First content | 3.5 s | 3.4 s |
| Overview | 4.6 s | 3.5 s |
| Analytics | 4.7 s | 3.5 s |
| Review queue | 1.3 s | n/a (no proposal run) |
| First crop | 0.2 s | n/a |
| Playable video | 1.3 s | 0.4 s |

**API (curl, first call after server start, then warm).**

| Route | Night Trial 4 | Reference Night |
|---|---|---|
| Overview | 6.3 s cold, 1.1 s warm | 1.1 s cold, 0.1 s warm |
| Other new routes | about 1.1–1.4 s each | 0.02–0.1 s |

**Attribution.**
- The shell is fast, so first content (about 3.5 s) is the backend plus the legacy Analysis page's own requests,
  which share one Uvicorn worker.
- On Night Trial 4, cProfile of `GET /videos` shows about 1.1 of 1.3 s in `GroupingProposalService.freshness`. That
  path loads the player memory (`_dependencies_current`), which runs `safe_resolve` and stat/hash checks over 359
  dependency files on **every** request.
- That check is an integrity safeguard: symlink-escape protection plus source-change detection. A cross-request cache
  would need invalidation by file state that also survives restarts. It was **not** added in 9B; this is a documented
  bottleneck for Phase 10.
- The 9A figure of 8.8–17 s for Reference Night came from the browser under concurrent legacy requests, not from the
  overview route (0.1 s warm).

### 32.8 Limitations (9B)
- **UNSYNCHRONISED comparison:** unit-tested only. No available real or fixture output pair is incompatible.
- **Frame-step buttons:** use a nominal 30 fps step.
- **Console noise:** a refused dry run returns 409, which Chrome logs as a network error by design.
- **Path leak (pre-existing):** a workflow `failure.message` can contain a local filesystem path (the render "Cannot
  open video" message). It is not exported, but it is visible in the UI. Fix with Phase 12 hardening.
- **Selectors:** the group and identity selectors on the video page list the first 200 entries, and say so.
- **Security unchanged:** no authentication, self-asserted reviewers, CORS `*`, `/media` not scoped per match, a
  single worker, and local-only use.

### 32.9 Tests and data protection
- **Python:** `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` → **654 passed, 2 skipped, 0 failed (614 s; 646 + 8 new; the 2 skips are unchanged — `Video_Testing_Day.mp4` still missing)**.
- **Frontend:** `npm test` **95 passed** (59 + 36); `tsc -b --noEmit` clean; `vite build` OK; `oxlint` 0 errors and 64
  warnings (52 before; same patterns).
- **Browser:** 9B 18/18; 9A 16/16.
- **Data.** SHA-256 inventories (`phase9b_outputs/tools/inventory.py`) taken before testing equal the Phase 9A
  inventories, and are identical again after testing:
  - `data/sportsalgo_local` (17,378 files);
  - the Phase 7A original (1,156);
  - Phase 7C (12,857);
  - the Phase 8B store (2,482) and its 7A compat store (1,172);
  - Swin6 ×3 (1,465 each), `yolo26m.pt` and `yolov8m/n.pt`.
- **Frozen predictions:** 27/27 match `SHA256SUMS`.
- **Isolation:** all browser and API work used copies or synthetic fixtures under
  `%USERPROFILE%\SportsAlgo_demos\phase9b_outputs`.

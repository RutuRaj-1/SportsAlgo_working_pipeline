# SportsAlgo Canonical Player Identity Backend: Test Matrix

Baseline `07cb9ed`. Phase numbers match `SPORTSALGO_CANONICAL_ID_IMPLEMENTATION_PLAN.md`; defect IDs match
`SPORTSALGO_CANONICAL_ID_BACKEND_AUDIT.md`.

Rules: tests use temporary storage roots (`tmp_path` / `SPORTSALGO_DATA_ROOT`), never `data/sportsalgo_local/`.
Real-match checks run against a scratch copy. A result counts only if the command was executed.

## 1. Baseline results (executed 2026-12-14)

| Suite | Command | Result |
|---|---|---|
| Python | `python -m pytest tests -q -p no:cacheprovider --ignore=tests/validation` | 315 passed, 0 failed, 0 skipped (149 s) |
| Frontend unit | `cd frontend && npm test` | 15 passed, 0 failed |
| Frontend types | `cd frontend && npx tsc -b --noEmit` | exit 0 |

### 1.1 Existing identity coverage (collected test counts)

| File | Tests | Covers |
|---|---|---|
| `test_lineage_and_integrity.py` | 8 | Stage 5/6 lineage, `UNIQUE(track_id, frame_id)` |
| `test_video_evidence_sampling.py` | 12 | Evidence sampling, provenance, staleness |
| `test_identity_workflow.py` | 5 | Identity generation (includes 1 live-GPU E2E) |
| `test_player_memory.py` | 10 | Review projection, gallery, quarantine, rebuild |
| `test_identity_memory.py` | 36 | Research memory helpers reused by production |
| `test_shadow_reconciliation.py` | 5 (796 lines, scenario-style) | Both paths, causal leakage, idempotency, staleness |
| `test_identity_reconciliation.py` | 13 | Research reconciliation graph (disconnected from production) |
| `test_candidate_generator.py` / `test_multi_cue_fusion.py` | 12 / 9 | Research cues (disconnected) |
| `test_canonical_player_mapping.py` | 2 (585 lines) | Canonical workspace, gaps |
| `test_diagnostic_fixes.py` | 4 | Canonical initialization states |
| `test_end_to_end_canonical_overlay.py` | 2 | Overlay identity map |
| `test_ground_truth_and_evaluation.py` / `test_ground_truth_dataset.py` | 5 / 4 | GT service, evaluation, leakage |
| `test_security_and_reliability.py` | 2 | Upload validation, restart persistence |
| Frontend `reconciliationWorkflow`, `trackletsWorkflow`, `evaluationWorkflow` | 15 total | View states, action gating, API clients |

### 1.2 Coverage gaps found by the audit (no existing test)

| Gap | Defect/Risk | Planned test |
|---|---|---|
| Canonical view shows the real reconciliation run health | D2 | T-1.4 (done) |
| Corrupt run is not reported as NOT_RUN | D3 | T-1.5 (done) |
| RETROSPECTIVE tracklet candidates mid-match | D1 | T-2.1 |
| Legacy review records across two jobs with the same track_id | D4 | T-6.7 (done) |
| Crash between audit append and decisions.json write | D5 | T-5.6, T-6.3, §18 A–F (done, process-level) |
| GET requests do not write roster/knowledge/preprocessing files | D6 | T-1.7 (done) |
| Cross-process concurrent writers | R2 | T-3.4 (done, Task 3.3) |
| Reconciliation on 513 tracklets within a time budget (baseline measured: 838 s) | R4 | T-8.4 |

### 1.3 Real-data probe baseline (scratch copy of `match_5e40ba80`, RETROSPECTIVE, defaults)

Re-run this probe after Phase 2 to show D1 fixed: 282 candidates; source tracklet start times 275.6–300.8 s
only; gap buckets 0–2: 90, 2–5: 71, 5–10: 60, 10–15: 35, 15–20: 19, 20–30: 7; idempotent re-run 5.7 s.

## 2. Planned tests by phase

Legend for type: U = unit, I = integration (temp store, FastAPI TestClient), E = end-to-end on a scratch copy of
real data, F = frontend.

### Phase 1: Contracts — implemented

Files: `tests/test_canonical_identity_contracts.py` (T-1.1–T-1.3), `tests/test_canonical_state_handling.py`
(T-1.4–T-1.7). "Fails at 07cb9ed" was demonstrated by running the file against unmodified HEAD.

| ID | Type | Test | Pass condition | Result |
|---|---|---|---|---|
| T-1.1 | U/I | Legacy 1.0.0 rows (hand-written + real rows from `submit_identity_decision`) parse into `IdentityEvent`; reader is read-only; future/unknown/truncated rows reported; schema-2 validation | No field loss; append order kept; log digest unchanged | Pass |
| T-1.2a | U | ID allocated from founding event, not members | Same ID and number after adding members and binding roster; forged ID rejected | Pass |
| T-1.2b | U | Display numbers | Log-order 1,2,3…; never reused after merge or retire | Pass |
| T-1.2c | U | Replay after restart | Two replays of the same events give identical allocations | Pass |
| T-1.2d | U | Merge survivor | Earliest-allocated survives regardless of argument order; `superseded_by_*` + history kept; idempotent | Pass |
| T-1.2e | U | Split | Source keeps ID/number; departing part gets ID from the split event; idempotent | Pass |
| T-1.2f | U | Retired identity | Cannot be merged, split or reused | Pass |
| T-1.3 | U | `CanonicalIdentity` / `TrackletIdentityResolution` invariants | VERIFIED ⇔ roster binding; AMBIGUOUS lists conflicts; persistent ≠ UNKNOWN; UNKNOWN ⇔ no cid | Pass |
| T-1.4 | I | Workspace/summary with fresh, STALE_MEMORY_REVISION, changed-evidence and no run | Real status, timestamp and exclusion count; stale never READY (fails at 07cb9ed) | Pass |
| T-1.5 | I | Checksum failure, unparseable manifest, dangling pointer; overlay with corrupt run | CORRUPT + error + run ID, never NOT_RUN (fails at 07cb9ed) | Pass |
| T-1.6 | I | Public keys of `/identity/summary`, `/canonical-players` | Superset of keys captured at 07cb9ed | Pass |
| T-1.7 | I | 9 service reads + 12 GET routes | `roster/`, `knowledge/`, `preprocessing/` hashes and mtimes unchanged (fails at 07cb9ed) | Pass |
| D13 | I | Candidates route while memory not READY (inside T-1.4 changed-evidence test) | HTTP 200, no `NameError` (fails without the import) | Pass |

### Phase 2: Memory — Task 2.1 implemented

File: `tests/test_rolling_memory_sweep.py` (14 tests). "Fails at ac645b3" was demonstrated by running the file
with the original `reconciliation.py` (A, B, D fail with missing candidates; G, H, I fail because the sweep
metrics and algorithm version do not exist). F2 was shown to fail with only the span correction disabled.

| ID | Test (file name) | Pass condition | Result |
|---|---|---|---|
| T-2.1 | A `test_a_mid_match_18s_reappearance_in_both_modes` (10-min fixture, A ends 120 s, B starts 138 s) | A→B candidate, gap 18.0 s, in CAUSAL and RETROSPECTIVE (fails at ac645b3: RETROSPECTIVE empty) | Pass |
| T-2.1b | B `test_b_reappearances_throughout_the_video` (pairs at 0–30 s, 280–310 s, 560–598 s) | All three found retrospectively (fails at ac645b3: only the end pair) | Pass |
| T-2.2 | C `test_c_35s_gap_not_retrieved_by_short_term_memory` | No Path 1 candidate (the earlier tracklet has expired from the cache, so no exclusion row is written) | Pass |
| T-2.3 | D `test_d_window_boundary_inclusive_at_30s` | 30.0 s gap retrieved, 30.5 s not (fails at ac645b3) | Pass |
| T-2.1e | E `test_e_causal_has_no_future_information` | No later tracklet as target; no post-cutoff samples or review labels in CAUSAL cache | Pass |
| T-2.1f | F `test_f_temporal_overlap_remains_excluded` | `TEMPORAL_OVERLAP_CONFLICT`, no candidate | Pass |
| T-2.1f2 | F2 `test_f2_true_tracklet_extent_blocks_copresent_pairs` | Crop-only gap 15 s but Stage 9 extents overlap → excluded (fails without the span correction) | Pass |
| T-2.5 | G `test_g_rolling_expiry_preserves_long_term_gallery` (confirmed prototype + static reference) | Memory files byte-identical after both modes; 180 s player reappearance still proposed via Path 2 | Pass |
| T-2.1h | H `test_h_determinism_idempotency_and_algorithm_invalidation` | Identical ordering; idempotent reuse; pre-2.1 run not reused, reported `STALE_ALGORITHM_VERSION`, kept on disk | Pass |
| T-2.1i | I `test_i_single_sweep_no_per_query_replay` | `replay_evidence`/`retrieve_recent_tracklets` never called; advance calls = eligible queries; each sample applied ≤1×; memory verification ≤6 calls | Pass |
| T-2.1j | I `test_i_sweep_state_equals_fresh_replay` (4 parametrisations × 5 seeds × 40 cutoffs, incl. eviction) | Sweep state equals a fresh replay at every cutoff; a decreasing cutoff rebuilds | Pass |
| T-2.4 | Expiry anchored on the genuine tracklet end | See Task 2.2 table below | Pass (Task 2.2) |
| T-2.6 | Incremental refresh equals full rebuild | Same `memory_revision` | Pass (Task 2.4, `test_a_t26_*`) |
| T-2.7 | Tracklet↔tracklet cannot-link projected | Appears in `get_cannot_link_history` | Pass (Task 2.3, `test_c_cannot_link_history_t27`) |

### 2.1 Real-match benchmark (scratch copy of `match_5e40ba80/job_e9f2f4b9`, RETROSPECTIVE, window 30 s, top-K 5)

Baseline = TEST_MATRIX §1.3 (algorithm 1.0.0). After = algorithm 2.1.0, 2026-12-15. Full table in the audit
§11. Re-run after Task 2.2 for comparison: 2,371 candidates from 477 query tracklets (0.7–300.8 s), 0
co-present candidates, 28.4 s wall clock, idempotent reuse 7.2 s.

### Phase 2: Memory — Task 2.2 implemented

File: `tests/test_genuine_retention.py` (19 tests). Against the Task 2.1 code (`e815d45`), A, B and C fail with the
premature-expiry symptom ("expired at its last crop instead of its genuine end"); the others fail on missing
2.2 fields/classes; D passes on both, as expected. `tests/test_canonical_player_mapping.py` fixture gained an
optional `synthetic_frames` spec (Stage 9 rows with `is_synthetic=True`, included in the index extent).

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-2.2a | A sparse evidence, long trajectory (crops 80–100 s, genuine end 120 s, query 138 s) | Candidate in both modes; gap 18 s; last crop 100 s kept as provenance; genuine end 120 s; flagged as retained by the genuine anchor; not confirmed | Pass |
| T-2.2b | B long active trajectory (0–100 s, crops 0–10 s) | Query at 115 s retrieved; query at 50 s (while active) excluded `TEMPORAL_OVERLAP_CONFLICT` | Pass |
| T-2.2c | C boundary | Genuine gap 30.0 s retrieved, 30.5 s not | Pass |
| T-2.2d | D 35 s after genuine end | No recent-tracklet candidate | Pass |
| T-2.2e | E synthetic tail (genuine end 120 s, synthetic to 140 s, query 160 s) | No candidate; genuine end 120 s; full extent still 140 s | Pass |
| T-2.2f | F sparse evidence vs overlapping trajectories | `TEMPORAL_OVERLAP_CONFLICT`, no candidate | Pass |
| T-2.2g | G CAUSAL: integration + property test (6 random worlds × 60 cutoffs, gaps up to 40 s) | No future targets; membership equals a rule computed from observations <= t only; exposed genuine time <= t | Pass |
| T-2.2h | H sweep vs reference `replay_evidence(..., retention)` (3 policies incl. cap 3 and 6 KB budget × 2 modes × 5 seeds) | Identical state at every cutoff; no rewinds | Pass |
| T-2.2i | I entry cap and byte budget | Never exceeded; capacity eviction counted separately from time expiry; evicted entries not resurrected | Pass |
| T-2.2j | J persistent gallery | Memory files and review log byte-identical; confirmed player still proposed via Path 2 | Pass |
| T-2.2k | K invalid FPS / overlapping / inverted intervals rejected; missing and inconsistent endpoints fall back to crop time (counted); Stage 9 not the evidence source / no `is_synthetic` / no FPS → explicit `UNAVAILABLE_*` | As stated | Pass |
| T-2.2l | L determinism, signature (`2.2.0`, retention anchor/status), 2.1 runs `STALE_ALGORITHM_VERSION`, not reused, kept | As stated | Pass |

### 2.2 Real-match benchmark (scratch copy, RETROSPECTIVE, window 30 s, top-K 5)

2,371 candidates from 477 queries (unchanged totals; top-5 was already saturated); 74 candidates in 71 queries
recovered by the genuine anchor, all with genuine gaps of 20–30 s; 0 co-present; 20.5 s wall clock; full table
in audit §12.

### Phase 2: Memory — Task 2.3 implemented

File: `tests/test_identity_event_projection.py` (17 tests). Fixture events are appended to the audit log of a
temporary store only. `tests/test_genuine_retention.py` test L now asserts the current algorithm version
(>= 2.2.0) instead of the literal "2.2.0"; its retention assertions are unchanged.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-2.3a | A `test_a_l_legacy_reviews_project_exactly_as_before`, `test_a_manifest_written_before_task_2_3_still_verifies` | Legacy cannot-links equal the unchanged `_decision_projection`; gallery from roster bindings only; a pre-2.3 manifest stays READY | Pass |
| T-2.3b | B/K `test_b_k_accepted_link_is_annotated_but_never_a_roster_identity` | Link projected; no prototype admitted for the linked tracklet; RETRO `ACCEPTED_LINK`, CAUSAL `NOT_EVALUATED_IN_CAUSAL` | Pass |
| T-2.7 | C `test_c_cannot_link_history_t27` | Pair record in `get_cannot_link_history`, filterable by `constraint_type` | Pass |
| T-2.3d | D `test_d_cannot_link_blocks_in_both_modes` + demo | `TRACKLET_CANNOT_LINK` exclusion, no candidate | Pass |
| T-2.3e | E `test_e_pair_symmetry` | A→B and B→A one relation | Pass |
| T-2.3f | F revocation (+ edge cases: missing / out-of-order / subject / scope / roster target / duplicate) | Only the referenced event withdrawn; issues explicit | Pass |
| T-2.3g | G `test_g_independent_supporting_events` | Second supporting event keeps the constraint | Pass |
| T-2.3h | H unit + `test_h_conflict_blocks_without_assignment` | `CONFLICT` regardless of order; blocked as `TRACKLET_DECISION_CONFLICT`; no assignment | Pass |
| T-2.3i | I unit + `test_i_other_job_and_unresolved_references_do_not_apply` | Same local ids in other jobs never share constraints | Pass |
| T-2.3j | J `test_j_deterministic_replay_and_duplicate_ids` | Identical projection on replay; duplicate IDs reported | Pass |
| T-2.3m | M `test_m_causal_cutoff_and_label_withholding` | Nothing after `as_of` affects CAUSAL; positive labels withheld | Pass |
| T-2.3n | N (in demo) | Appended event → memory STALE → rebuilt → old run `STALE_MEMORY_REVISION` | Pass |
| T-2.3p | P `test_p_projection_does_not_modify_sources` | `reviews/`, `roster/`, `knowledge/`, `preprocessing/` byte- and mtime-identical | Pass |
| Demo | `test_demo_cannot_link_and_revoke_lifecycle` (§14) | Candidate → blocked → revoked → candidate; no prototype or roster identity | Pass |

Real-match regression (scratch copy): 2.2 and 2.3 code produce identical ordered candidates (2,371) and
exclusions (4,035) in both modes; audit §13.

### Phase 2: Memory — Task 2.4 implemented

File: `tests/test_memory_refresh.py` (26 tests). The fixture holds a non-empty trusted gallery (roster-confirmed
prototypes and a static reference). Gallery work is counted by wrapping `load_tracklet_evidence`,
`_select_prototypes` and `load_static_references`. "Semantic projection" = manifest minus `created_at`,
`last_updated`, `statistics`, `refresh` (operational).

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-2.6 | A `test_a_t26_incremental_equals_full_rebuild` × 5 sequences (cannot-link, link, revoke, conflict, duplicate+unresolved) | Incremental path takes no gallery work; full rebuild of the same inputs gives the same memory revision, decision revision, canonical semantic bytes and NPZ bytes | Pass |
| T-2.4b | B/F `test_b_f_decision_only_cannot_link_reuses_nonempty_gallery` | Decision-only; 0 gallery calls; prototypes, static refs, quarantine, replay samples, gallery hash, NPZ bytes and mtime unchanged | Pass |
| T-2.4c | C anonymous link | No prototype admitted for the linked tracklet (incremental and full agree) | Pass |
| T-2.4d | D revocation | Eligibility restored; decision revision equals the initial one; memory revision new; history kept | Pass |
| T-2.4e | E multiple supporters | Remaining event keeps the block | Pass |
| T-2.4g | G reassignment via `submit_identity_decision` | `FULL_REBUILD` / `ROSTER_DECISION_APPENDED`; prototypes move to the new player | Pass |
| T-2.4h | H reference added / job provenance changed / crop tampered | `SOURCE_INPUTS_CHANGED:references`, `…:jobs`, `SOURCE_DEPENDENCIES_CHANGED`; tampered crop quarantined | Pass |
| T-2.4i | I duplicate ID, unresolved ref, revoke of nothing | Decision-only, 0 gallery calls, 0 relationship changes, decision revision unchanged, issues reported | Pass |
| T-2.4j | J modified / truncated / reordered log | `EVENT_LOG_PREFIX_MISMATCH` → full; equals a fresh full rebuild | Pass |
| T-2.4k | K pointer missing / manifest corrupt / NPZ corrupt | Not READY before; full rebuild recovers the reference revision | Pass |
| T-2.4l | L crash before publish / writing manifest / writing pointer | `NEEDS_REBUILD`, never READY; next refresh recovers | Pass |
| T-2.4m | M event appended mid-refresh | `StorageConflictError`, nothing published as current; retry includes both events | Pass |
| T-2.4n/q | N/Q restart with fresh service objects; no-change refresh | Same revision; `UNCHANGED`; every memory file byte- and mtime-identical | Pass |
| T-2.4o | O reconciliation | Gallery hash unchanged, old run `STALE_MEMORY_REVISION`, new run blocks the pair, old run kept | Pass |
| T-2.4p | P manifest without refresh provenance | READY; no-change → `UNCHANGED`; change → `MISSING_REFRESH_PROVENANCE` full; next change decision-only | Pass |
| D14 | `test_d14_revision_independent_of_previous_projection` | Rebuild from nothing reproduces the revision; policy window serialised as 30.0 (failed before the fix: test K[manifest]) | Pass |

### Phase 3: Evidence orchestration

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-3.1 | I | `POST /identity/generate` async | 202 in <1 s; job record and progress events — **Pass (Task 3.1)** |
| T-3.2 | I | Kill and resume | No duplicate crops; manifest SHA equals an uninterrupted run — **Pass (Task 3.1)** |
| T-3.3 | U | Identical inputs | Identical evidence manifest SHA — **Pass (Task 3.1, after the D15 fix)** |
| T-3.4 | I | Two processes write reviews concurrently | No lost or interleaved audit lines; both events present — **Pass (Task 3.3)** |
| T-3.5 | I | Synthetic-only tracklet | `NO_GENUINE_OBSERVATIONS`; never in the gallery — **Pass (Task 3.1)** |

### Phase 4.2: D20 media clock and genuine-gap window

File: `tests/test_media_clock.py` (12). Fixture correction in `test_shadow_reconciliation.py` (frame ids consistent
with timestamps; assertions unchanged); `test_evidence_frame_alignment.py` fingerprint expectation extended with the
media-clock schema.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-4.2A/L | CFR index, real MP4 | VERIFIED CFR; seconds(k) = k/25; inverse; NaN beyond stream; identical bytes on rebuild | Pass |
| T-4.2B | VFR controlled decoder | VFR; decoder times (not k/fps); intervals 25/50 ms | Pass |
| T-4.2I | invalid timestamps ×5 | INSUFFICIENT with reason; not published; nominal clock with `INDEX_BUILD_…` reason | Pass |
| T-4.2J | binding | checksum / scope / source mismatch → nominal with the specific reason | Pass |
| T-4.2K | evidence vs clock | all capture times equal the clock | Pass |
| T-4.2D/E/F/G | workspace semantics | 18 s eligible; 30.0 s inclusive; +1 frame excluded; synthetic tail/head pair excluded; overlap excluded; algorithm 2.4.0; nominal clock flagged | Pass |
| T-4.2H | CAUSAL | recent candidates never use observations after the query's first genuine time | Pass |
| T-4.2C/M | shared VFR clock | memory STALE after index publish; old run not CURRENT; replay, spans, retention, gaps = clock; gap ≠ nominal | Pass |
| T-4.2N | background jobs | generation / reconciliation job suites pass with the workers building the index | Pass |

Negative control (4.1 engine + memory restored temporarily): algorithm 2.3.0, synthetic-tail pair admitted (reported
genuine 29.5 s vs true 30.5 s), memory READY after the index changed.

### Phase 4.1: D19 frame-accurate evidence extraction

File: `tests/test_evidence_frame_alignment.py` (7 tests). Reference = independent sequential decode with production
crop geometry/JPEG; `SeekLyingCapture` reproduces the VFR seek defect.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-4.1A/M | `test_a_m_vfr_seek_defect…` | old seek logic returns wrong pixels under the lying capture; extractor: 1 capture, 0 seeks, ≤ N+1 reads, all crops = reference, decoder PTS exact | Pass |
| T-4.1B–E | `test_b_c_d_e_cfr_alignment…` | CFR crops = reference; sample key/bbox = Stage 9 row, key valid in Stage 2b; shared-frame crops exact; sparse frames 3/95 | Pass |
| T-4.1F/L | `test_f_l_input_order…` | shuffled Stage 9 → identical tracklets; re-run → identical manifest SHA | Pass |
| T-4.1G–I | `test_g_h_i…` | frame 120 (beyond video) → `FRAME_DECODE_FAILED`, no substitute; blank frame → BLURRY, not selected; synthetic-only → `NO_GENUINE_OBSERVATIONS` | Pass |
| T-4.1J | `test_j_seek_era_manifests…` | seek-era manifest readable but not reused; rebuilt from v2 checkpoints to the corrected bytes; old crop schema → different fingerprint | Pass |
| T-4.1J2 | `test_j_corrected_evidence_invalidates…` | memory on seek-era evidence → STALE after correction; old run `STALE_EVIDENCE_MANIFEST`; new run ID; history kept | Pass |
| T-4.1J3 | `test_j_completed_generation_job…` | job fingerprint includes `{algorithm, crop_schema}`; seek-era key ≠ current | Pass |
| T-4.1K | `test_identity_generation_jobs.py::test_c_d_i…` | killed worker → resume on the new path; no duplicate crops; SHA = uninterrupted | Pass |

Replaced: `test_video_evidence_sampling.py::test_crop_seek_rejects_wrong_frame_position` →
`test_crop_frames_are_read_sequentially_without_substitution` (the seek guard no longer exists).
Real-video acceptance (scratch then operational daytime; Night Trial 4 scratch CFR regression): audit §20.

### Phase 4A: diagnostics executed (no production code change; no new pytest)

Read-only probes on scratch copies (audit §19). Scripts in `scripts/probe_bpbreid/`: `p4a_visibility_probe.py`,
`p4a_crop_alignment.py`, `p4a_feature_stats.py` (each executed against a temporary scratch store).

| ID | Diagnostic | Result |
|---|---|---|
| D-4A.1 | Model probe, 24 stratified observations, stage trace A→E | visibility lost at A/B (background argmax ~100 %); C = D = E; night embeddings reproduce (cos 1.0) |
| D-4A.2 | Checkpoint loading report | 410/420 matched; only unused identity/team/role heads not loaded |
| D-4A.3 | Stored visibility, 3 jobs | non-zero rows 0 / 8 / 2; binary; no non-finite |
| D-4A.4 | Part redundancy | within-detection part cosine median ≥ 0.998 on all jobs |
| D-4A.5 | Evidence crop alignment (D19) | day 439/465 crops wrong frame; night 1,450/1,450 and Night Trial 4 354/354 exact |
| D-4A.6 | PTS vs frame/fps (D20) | day −0.25…+1.54 s; 30 fps videos 0 |
| D-4A.7 | Similarity / margins | margin < 0.02 for 43–63 % of multi-candidate queries |

Required regression tests for the recommended fixes: **4.1 (D19)** — capture double whose seek returns a different
frame must not change crops; CFR fixture output byte-identical before/after; manifest SHA deterministic across runs;
**4.2 (D20)** — VFR fixture with non-uniform PTS: index, retention, evidence and spans share one time base; window
boundary decided on that base; CFR results unchanged except for the algorithm version.

### Phase 3: Phase 3D safety checks and backlog validation

File: `tests/test_phase3d_safety.py` (5 tests). Each failed on the pre-fix code (B/C: 4 failed before the fixes; D17
failed with the three `read_roster` calls reverted).

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-3D.B | `sync: true` without `SPORTSALGO_ALLOW_SYNC_IDENTITY` | 403 on both reconciliation routes and generation; nothing executed; with the setting → legacy 200 | Pass |
| T-3D.C1 | tampered `candidates.jsonl` of a completed run | resubmission → new job (not 200), recomputes and republishes a verifying bundle | Pass |
| T-3D.C2 | roster player added after a completed reconciliation | new job (not reused); worker reports `MEMORY_STALE` | Pass |
| T-3D.C3 | evidence manifest changed after a completed generation | `RERUN_RESULT_INVALID` on the same job; regenerated result matches the manifest; then `REUSED_COMPLETED` | Pass |
| T-3D.D17 | identity generation on a match without team records and with preprocessing | roster, knowledge and preprocessing bytes unchanged; `is_stale` stays false | Pass |

Operational validation (real store, production API + runner, `sync` disabled; audit §18.3): two generation and two
reconciliation jobs completed; duplicate submissions deduplicated (including via the `/run` alias); completed
resubmissions returned 200 `REUSED_COMPLETED`; production `sync` returned 403; polling median 13–32 ms.

### Phase 3: Phase 3C implemented (reconciliation as background jobs)

Files: `tests/test_reconciliation_jobs.py` (14; child entry points in `tests/reconciliation_job_workers.py`) and
`frontend/tests/reconciliationJobs.test.ts` (3). Fixtures: `ws` (READY memory, non-empty gallery) and `gen` (real
MP4, no evidence) for the combined workflow. Windows only.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-3C.A/C/M | async submission vs sync reference | 202 < 1 s, durable `irj_` job, no manifest in the 202 body; background (production runner + worker subprocess) run ID equals the synchronous run on an identical copy; candidates, comparisons, exclusions, outcomes, signature, revisions identical; monotonic progress, publication before completion, < 60 events | Pass |
| T-3C.B/O | writer lock held elsewhere + GPU slot held | job blocks at publication; second submission 202 and status/memory GETs < 1 s; both complete after release; reconciliation completes while the GPU slot is held (CPU-only) | Pass |
| T-3C.D | 3 concurrent identical submissions | one job: `CREATED` + 2 `DEDUPLICATED` | Pass |
| T-3C.Q | `/reconciliation/run` alias then primary route | same job id, `DEDUPLICATED`; invalid mode 400 on the alias | Pass |
| T-3C.E | completed reuse | identical resubmission 200 `REUSED_COMPLETED` < 1 s, no new events; `force_rebuild` → new job that recomputes the same run ID; other mode → new job; vanished run bundle → new job | Pass |
| T-3C.F | evidence prerequisites | corrupt → `EVIDENCE_CORRUPT`; missing → `EVIDENCE_NOT_INITIALIZED`; pending/failed generation → `EVIDENCE_GENERATION_PENDING`/`_FAILED`; no job accepted; video changed → worker `EVIDENCE_STALE`, no result | Pass |
| T-3C.G | memory prerequisites | no pointer → 409 `MEMORY_UNINITIALIZED`/`NEEDS_REBUILD`; review log ahead of memory → worker `MEMORY_STALE`, no result, < 100 %; `ensure_prerequisites` refreshes memory and completes | Pass |
| T-3C.H | combined workflow (API) / failed dependency | plain → 409 `EVIDENCE_NOT_INITIALIZED`; `ensure_prerequisites` → generation dependency, reconciliation work only after it completed, same evidence SHA; failed generation → `DEPENDENCY_FAILED`, no stages, no run | Pass |
| T-3C.I | review event during computation | `STALE_EXECUTION` (recoverable), latest pointer unchanged; resubmission → new job, completes | Pass |
| T-3C.J | worker killed mid-computation → `recover_jobs` | `REQUEUED`; attempt 2 completes with the sync run ID; exactly one run dir; identical content; writer lock free during computation | Pass |
| T-3C.K | live paused worker + restart | `OWNER_ALIVE`, record byte-identical; second worker exits 3; one `worker_started` | Pass |
| T-3C.L | run-manifest write fails | FAILED, no result, no pointer, status `initialized: false`; resubmission `RESUMED` completes | Pass |
| T-3C.P | polling | job, list, reconciliation status and memory GETs leave all match files byte/mtime-identical | Pass |
| T-3C.N | frontend | 202 polled to completion; failed / stale reject; requeued keeps polling; 200 reuse and legacy bodies resolve | Pass |

### Phase 3: Task 3.1 implemented (background, resumable identity evidence generation)

Files: `tests/test_identity_generation_jobs.py` (15 tests; helpers in `tests/identity_job_workers.py`) and
`frontend/tests/identityGenerationJobs.test.ts` (4). Fixture: small real MP4 + real Stage 9/2b (7 tracklets, track 2
synthetic-only). Workers are real `spawn` processes; A and B run the production worker subprocess via the in-API
runner. Windows only.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-3.1 | A/O `test_a_o_api_returns_202_fast…` | 202 < 1 s, `igj_` id ≠ CV job id, `status_url`, persisted `job.json` + `job_created`; no `manifest` in the 202 body; background completion with result, memory READY, manifest hash; identical resubmission → 200 `REUSED_COMPLETED`; `sync: true` → legacy body | Pass |
| T-3.1b | O invalid sources | unknown job 404, running job 409, missing Stage 9 400; no job record created | Pass |
| T-3.1c | B/K worker waiting for the GPU slot | 202 < 1 s; status "Waiting for GPU worker slot"; 10 status + memory GETs < 1 s each; no tracklet work until release; then completed | Pass |
| T-3.1d | K CV runner vs identity worker | CV subprocess not launched while the GPU slot is held; launched with the slot held after release | Pass |
| T-3.2 / T-3.3 | C/D/I kill after 3 checkpoints → `recover_jobs` → resume | `REQUEUED`; attempt 2; 3 reused, 4 processed, 0 rejected; crop files == manifest crops (no duplicates); manifest SHA and content equal to an uninterrupted run on an identical copy; progress monotonic per attempt, 100 only at completion, publication before memory refresh | Pass |
| T-3.1e | E 3 concurrent submissions | one job, outcomes `CREATED` + 2 `DEDUPLICATED`; dispatcher refuses a second enqueue | Pass |
| T-3.1f | J live paused worker + restart recovery | `OWNER_ALIVE`, record byte-identical; second worker exits 3; one `worker_started`; resubmission `DEDUPLICATED` | Pass |
| T-3.1g | F config change / video changed after submission | distinct job id; worker `SOURCE_CHANGED` (non-recoverable); resubmission → new job | Pass |
| T-3.1h | F checkpoint keying | same inputs reuse all; policy change or re-produced Stage 2b → new fingerprint, 0 reused | Pass |
| T-3.1i | G truncated / tampered checkpoint, tampered / missing crop | 4 rejected and re-processed, manifest reuse refused, final SHA equals the original | Pass |
| T-3.1j | H worker exception (child process) | FAILED with the message, recoverable, < 100 %, no completion event or result; not re-run implicitly; resubmission resumes to completion | Pass |
| T-3.1k | H memory refresh not READY | FAILED "memory refresh", partial result recorded, evidence published, < 100 % | Pass |
| T-3.1l | L generation lock held elsewhere, short wait bound | `waiting_for_resource`, bounded recoverable failure < 15 s; sync API 409; resubmission resumes after release | Pass |
| T-3.5 | M synthetic-only track 2 | `NO_GENUINE_OBSERVATIONS`, no samples; after `manual_assign` no prototype or replay sample from trk_0002 | Pass |
| T-3.1n | N polling | job, job list and memory GETs leave every match file byte- and mtime-identical; unknown/invalid id 404/400 | Pass |
| T-3.1o | frontend adapter | 202 → polls to completion (progress 40/80/100); failure rejects with the persisted error; 200 completed reuse and legacy bodies resolve; bounded timeout | Pass |

### Phase 3: Task 3.3 implemented (cross-process identity locking, R2)

File: `tests/test_identity_process_locking.py` (25 tests; child entry points in `tests/process_lock_workers.py`).
Concurrency uses real independent processes (`multiprocessing` spawn, Windows), each with its own
`LocalStorageService` on the temporary root; every wait is bounded. Runtime-verified on Windows 11 only
(`msvcrt.locking`); the POSIX `fcntl.flock` branch is implemented but NOT runtime-verified.

| ID | Test | Pass condition | Result |
|---|---|---|---|
| T-3.3a | A 3 processes × 15 critical sections | enter/exit markers never interleave | Pass |
| T-3.4 | B 2 processes × 6 `submit_identity_decision` | 12/12 rows, all valid JSON, unique IDs, per-process order kept, job log equal, `decisions.json` keeps all 3 tracklets (no lost RMW), memory READY = full rebuild | Pass |
| T-3.3c | C same idempotency key from 2 processes | exactly 1 authoritative row; both callers get its review_id | Pass |
| T-3.3d | D 2 processes refresh after an event | paths `{DECISION_ONLY_REFRESH, UNCHANGED}`; same revision = full rebuild | Pass |
| T-3.3e | E cooperating review while a refresh holds the lock | append waits (log unchanged for 1.5 s); both included afterwards; final = full rebuild | Pass |
| T-3.3e2 | E uncooperative direct append mid-compute | source re-check refuses publication → NEEDS_REBUILD; refresh recovers | Pass |
| T-3.3f/g | F/G owner killed (`Process.kill`) / contention | 0 s and 0.5 s timeouts fail explicitly within bound (also from another process); lock file survives and is re-acquired without deletion | Pass |
| T-3.3h | H exception in critical section (parent and child) | lock released; other process acquires | Pass |
| T-3.3i | I nested generation → write section → write section → submit → refresh → rebuild | no deadlock (3 s timeout); other threads excluded; generation single-flight | Pass |
| T-3.3j | J two matches | different lock paths; match B acquirable while A held | Pass |
| T-3.3k | K `os._exit` while writing manifest / pointer / marker | never READY; lock released; refresh recovers to the full-rebuild revision | Pass (×3) |
| T-3.3l | L reads while another process holds the writer lock 60 s | memory/reconciliation status, audit, roster, staleness, `GET /identity-memory` complete, no file changes | Pass |
| T-3.3m | M `../evil`, `..`, `a/b`, `a\b`, empty, 1-char, absolute, `C:evil`, unknown match | validation/not-found error; no lock file anywhere | Pass (×9) |
| T-3.3r | R memory changes during reconciliation / writer lock held | publication refused, latest pointer untouched / `StorageLockTimeoutError`; rerun publishes | Pass (×2) |

Negative control (lock body replaced by a no-op, then restored): A, B, C, D, E-cooperating, F/G and J all failed.

### Phase 4: Candidates and ranking

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-4.1 | U | Exit/entry position and velocity from genuine rows only | Synthetic rows ignored |
| T-4.2 | I | Every candidate has `cue_breakdown` + `cue_reliabilities` | Schema check |
| T-4.3 | I | Physically impossible pair | Excluded `IMPOSSIBLE_MOTION` with numbers in the explanation |
| T-4.4 | I | Spatial cues disabled | Ranking identical to the Phase 2 baseline |
| T-4.5 | U | Ambiguity margin | Top-2 within 0.04 → both flagged |
| T-4.6 | U | No probability wording | `similarity_is_probability=False`; score labelled `UNCALIBRATED_HEURISTIC` |

### Phase 5: Canonical store (implemented 2026-12-15)

Files:
- `tests/test_canonical_store.py` (30 tests).
- `tests/test_canonical_integration.py` (5 tests).
- `tests/canonical_fixtures.py`: temporary-store fixture builder. Its fixture identity events are never written to operational matches.

Changed expectation: in `tests/test_memory_refresh.py::test_a_t26…[conflict]`, step 2 now requires
`FULL_REBUILD / CANONICAL_CONFLICT_SET_CHANGED`. Reason: the gallery trust gate quarantines the confirmed member of the AMBIGUOUS identity. The incremental = full equality assertions are unchanged.

| ID | Type | Test | Pass condition | Result |
|---|---|---|---|---|
| T-5.1 (A, E) | U | `test_t51_link_chain…` | A~B → one PROVISIONAL identity; adding B~C keeps the same ID and number 1; synthetic rows are not genuine; genuine gaps 18 s / 20 s | Pass |
| T-5.2 (B) | U | `test_t52_transitive_cannot_link…`, `test_direct_link_and_cannot_link…` | A~B, B~C, A≠C → AMBIGUOUS, untrusted, with the cannot-link event ID and the path [A~B, B~C]; revoking it recovers PROVISIONAL; same-pair link + cannot-link → AMBIGUOUS (no last-write-wins) | Pass |
| T-5.3 (C) | U | `test_t53_transitive_genuine_copresence…`, `test_synthetic_only_overlap…` | A~B~D with A and D genuinely co-present → AMBIGUOUS even when acknowledged; synthetic-only overlap is a warning; no synthetic flag → conservative conflict | Pass |
| T-5.4 (D) | U | `test_t54_revoke_link…`, `test_split_keeps_source…`, `test_split_of_a_qualifying_part…`, `test_split_blocked…` | revoke B~C → {A,B} keeps the ID, C UNKNOWN; full revoke retires the identity and number 1 is not reused; split suppresses obsolete edges and revoking the split rejoins the source; a departing part gets an ID from the split event; split through a shared roster player is refused | Pass |
| F | U | `test_roster_binding_and_revocation…`, `test_two_roster_players…` | assign → VERIFIED with the same ID and number; revoke → PROVISIONAL with the same ID; two players or a rejection violation → AMBIGUOUS | Pass |
| G, H | U | `test_merge_survivor…`, `test_merge_identities_event…` | earliest-allocated identity survives; absorbed ID kept as an alias and marked SUPERSEDED; numbers never reused; `merge_identities` projected and revocable | Pass |
| T | U | `test_authorised_link_beyond_rolling_window…` | 60 s genuine gap → PROVISIONAL (the 30 s window is not an identity rule) | Pass |
| P | U | `test_job_scope_isolation…`, `test_cross_job_same_source_video…` | `job_A/trk_0015` ≠ `job_B/trk_0015`; cross-job anonymous link → issue; roster-backed cross-job identity; different videos → `CROSS_JOB_ALIGNMENT_UNVERIFIED`; same video → co-presence checked | Pass |
| Q | U | `test_malformed…`, `test_revoke_rules` | duplicate ID, unresolved tracklet, wrong match, unknown identity, inactive player, missing revoke target, legacy-revoke, subject mismatch, duplicate revoke, unreadable and torn lines → all reported explicitly | Pass |
| T-5.5 (I) | I | `test_t55_delete_projections…`, `test_rebuild_is_deterministic…` | delete `identity_canonical/` → the same revision and byte-identical `identities.json`; fresh storage service reads READY | Pass |
| T-5.6 (J) | I | `test_d5_decisions_rebuild…`, `test_d5_corrupt_history…`, `test_startup_recovery_does_not_migrate…` | rebuilt `decisions.json` byte-identical to the production writer; crash after audit append → DIVERGENT + LAGGING mirror → startup repair → CONSISTENT, audit untouched; corrupt history / orphan projection reported, nothing written; no migration of matches without projections | Pass |
| K | I | `test_corrupt_pointer…`, `test_stale_projection…` | corrupt pointer / manifest / content → CORRUPT, never READY; reads fall back to EPHEMERAL; recovery republishes; STALE reported; history kept | Pass |
| L | I | `test_source_event_appended_during_build…` | append during build → retry publishes the new log; persistent racing → conflict, the old revision stays active | Pass |
| T-5.7 (M) | I | `test_t57_stage_outputs_unchanged…` | Stage outputs byte-identical after repeated rebuild/delete cycles | Pass |
| T-5.8 (N) | I | `test_t58_overlay_map_four_states…`, `test_focused_render…` | four states; same display label per identity; PROVISIONAL/AMBIGUOUS never carry a roster name; renderer colour and label contract; real render succeeds and Stage 9 unchanged | Pass |
| T-5.9 (O) | I | `test_t59_legacy_only_log…` | VERIFIED membership = `_decision_projection` view; ID allocated by the first review | Pass |
| R | I | `test_candidate_canonical_references_never_confirm` | refs added; candidate order, IDs, scores, eligibility, gaps and review status unchanged; VERIFIED target shows the roster player while the candidate stays unconfirmed; AMBIGUOUS target → blocked; no audit rows from reads; run artifacts byte-identical | Pass |
| S | I | `test_identity_reads_are_side_effect_free` | summary / canonical-players / associations / overlay / lookup leave every file byte-identical; no `identity_canonical/` created | Pass |
| U | I | `test_memory_refresh.py::test_a_t26…[conflict]` | conflicted confirmed member quarantined `CANONICAL_IDENTITY_CONFLICT`; schema-2 links never promote evidence | Pass |
| §18 | I | `test_mandatory_abc_acceptance_scenario` | steps 1–9 (audit §22.6) | Pass |
| scale | I | `test_projection_of_500_tracklets…` | 500 tracklets, 250 identities numbered 1–250 | Pass |

### Phase 6: Review events and APIs (done — `tests/test_identity_event_api.py` 28, `tests/test_identity_crash_recovery.py` 8, `frontend/tests/identityEvents.test.ts` 4)

All Phase 6 tests use temporary stores and write events only through the production HTTP API / services. The Phase 5
fixture helper is used only for setup rows that a scenario does not exercise (legacy reject/confirm rows, bulk links).

| ID | Type | Test | Pass condition (as built) | Result |
|---|---|---|---|---|
| §17 | I | `test_production_api_abc_acceptance` | A–B–C through `POST /identity/events`: one PROVISIONAL identity → same ID/number over 3 tracklets; detail gaps 18 s / 20 s; tracklet endpoint + overlay `P1 (unverified)`; retry → 200, same event, no duplicate row; restart → READY same revision; cannot-link → AMBIGUOUS, no trusted group; revoke → PROVISIONAL; revoke B–C → A–B keep ID/number, C UNKNOWN (audit §23.6) | Pass |
| §17.18 | I | `test_production_api_roster_binding_and_revocation` | assign → VERIFIED `Name #9 \| P1`, revoke → PROVISIONAL, same ID/number; unknown player → 404, nothing appended | Pass |
| T-6.1 | I | `test_t61_link_creates_provisional…` | PROVISIONAL with 2 members; 404/422 codes for unknown tracklet, self link, unknown job, ref mismatch, missing `job_id` (D8), legacy type; nothing appended on refusal | Pass |
| T-6.2 | I | `test_t62_assignment_verifies_identity_without_promoting…` | **Changed from the plan:** identity-level assignment → VERIFIED, memory DECISION_ONLY_REFRESH, **no** gallery promotion of unconfirmed member evidence; a per-tracklet confirmation admits only that tracklet; a later conflict → FULL_REBUILD `CANONICAL_CONFLICT_SET_CHANGED`, evidence removed | Pass |
| T-6.3 | I | `test_t63_idempotency_and_key_reuse`, `test_concurrent_identical_submissions_in_threads…`, `test_concurrent_processes_commit_once…` | same event ID, no duplicate row; key reuse with another payload → 409 `IDEMPOTENCY_KEY_REUSED`; 6 threads → one 201 + five 200; 5 processes (3 identical + 2 different) → 3 events, none lost | Pass |
| T-6.4 | I | `test_t64_genuine_overlap…`, `test_t64_synthetic_only_overlap…` | **Changed from the plan:** genuine co-presence → 409 `IDENTITY_CONFLICT` even with `acknowledge_conflict`; synthetic-only overlap → 409 `ACKNOWLEDGEMENT_REQUIRED`, accepted with acknowledgement (recorded) | Pass |
| T-6.5 | I | `test_t65_transitive_cannot_link…` | A–B linked, A ⊥ C, link B–C → 409 with `CANNOT_LINK_VIOLATION` and the conflicting event | Pass |
| §10 | I | `test_merge_validates_union…`, `test_merge_with_incompatible_roster…`, `test_assignment_that_contradicts_a_rejection…`, `test_split_contradicted_by_active_roster…`, `test_cannot_link_contradicting_group…` | union co-presence, two roster players, rejection, roster-blocked split → 409 with details; cannot-link always recorded → AMBIGUOUS, and AMBIGUOUS cannot be extended | Pass |
| merge/split/revoke | I | `test_merge_validates_union…`, `test_split_keeps_source…`, `test_revoke_validation_and_retirement` | survivor = earliest; alias resolves (`resolved_from_alias`); SUPERSEDED/RETIRED listed; numbers never reused; split keeps source ID, new ID from the split event, no obsolete rejoin, revoking the split restores; revoke codes (404, `ALREADY_REVOKED`, legacy target) | Pass |
| stale revision | I | `test_stale_expected_revision_is_rejected_before_append` | stale `expected_canonical_revision` → 409 before append; committed retry with the outdated revision → 200 original event | Pass |
| T-6.6 | I | `test_committed_event_marks_reconciliation_stale…` (+ Phase 5 `test_candidate_canonical_references_never_confirm`) | reconciliation appends 0 events; after an event the run is `STALE_MEMORY_REVISION`, candidates/scores/review status unchanged, canonical refs current | Pass |
| T-6.7 | I | `test_t67_d4_same_track_id_in_two_jobs…` | `job_A/101` and `job_B/101` keep independent records and decisions; supersession only within one job; unscoped legacy records untouched | Pass |
| T-6.8 | I | `test_t68_canonical_reads_are_side_effect_free` | list / filter / detail / tracklet / projection-status leave every file byte-identical (uninitialised and initialised match) | Pass |
| T-6.9 | I | `test_t69_d8_omitted_job_id_policy` | several eligible jobs → 422 `JOB_ID_REQUIRED` (nothing written); one → inferred + warning; none → pre-CV record only, `identity_decision_recorded=false` | Pass |
| T-6.10 | I | `test_t610_pagination…513_identities` | total 513, offsets/limits exact, state filters, invalid filter → 422 | Pass |
| torn log | I | `test_torn_final_record…`, `test_unterminated_complete_record…`, `test_corrupt_interior_record…` | torn tail → 409, bytes unchanged, explicit quarantine preserves exact bytes then cuts; lost newline → terminated, never merged; interior corruption → blocked, no automatic recovery | Pass |
| legacy | I | `test_legacy_review_is_event_first_and_globally_validated` | legacy manual_assign contradicting a linked rejection → 409; idempotent legacy retry; decisions.json provenance (`last_review_id`, `applied_review_rows`) | Pass |
| §18 A–F | I (process) | `test_identity_event_crash_recovery[A…F]`, `test_legacy_review_crash_recovery[C, F]` | child killed with `os._exit` at each boundary: A not committed, B torn → blocked → quarantine; C–F committed, lag detected exactly, startup recovery repairs, retry reuses the event, final state = deterministic replay | Pass |
| client | F | `identityEvents.test.ts` | committed / replay / recovery-required outcomes; structured error code and body; read URLs | Pass |

### Phase 7A: Overlay memory snapshot, identity draw order and real-footage demonstration (`tests/test_overlay_memory_snapshot.py`, 3; `tests/test_overlay_identity_draw_order.py`, 2)

| Test | Pass condition | Result |
|---|---|---|
| `test_overlay_map_is_identical_with_one_verified_snapshot` | overlay content identical to the pre-7A behaviour (every read verified, 1-candidate pages); 1 full verification + 1 exit check; pages pinned to one canonical revision; paging fallback still loads every page | Pass |
| `test_snapshot_reverifies_when_sources_change_and_flags_dependency_drift` | a changed source input forces re-verification and is reported; a changed gallery dependency is caught by the exit check; outside a snapshot every read verifies as before | Pass |
| `test_event_committed_during_mapping_is_reported_not_mixed` | an identity event committed mid-mapping → `SOURCES_CHANGED_DURING_MAPPING`; recomputation → CONSISTENT and PROVISIONAL | Pass |
| `test_identity_draw_order_ranks_and_is_stable` (`tests/test_overlay_identity_draw_order.py`) | unresolved → candidate → VERIFIED/PROVISIONAL/AMBIGUOUS paint order, stable within a rank, no row added or dropped | Pass |
| `test_provisional_label_is_not_covered_by_a_later_unresolved_label` | a real render in which a PROVISIONAL pill overlapped by a later UNKNOWN pill keeps the identity colour (fails with the ordering disabled: distance 303 vs limit 30) | Pass |
| Real-footage demonstration (operational check, not pytest) | evidence 354/354 exact; 8/8 reviewed events committed; 4 identities; P1 three appearances with a stable ID and number; restart ×2 identical; idempotent retry; H.264 MP4 3,103/3,103 frames, PSNR ≥ 41.65 dB vs the production render; 27/27 label samples; 0 duplicate-identity frames; 0 drawings in gaps | Pass (audit §24.8–24.14) |

### D21: Render metadata isolated from identity dependency fingerprints (`tests/test_d21_render_dependency_isolation.py`, 8)

| Test | Pass condition | Result |
|---|---|---|
| `test_rendering_does_not_invalidate_memory_reconciliation_or_video` | 2 renders + restart: same READY memory revision, same HEALTHY/CURRENT run, CONSISTENT, video not outdated, provenance recorded, snapshot UNCHANGED (A–D, K, L) | Pass |
| `test_negative_control_raw_manifest_hash_reproduces_render_staleness` | old raw-hash fingerprint: one render → memory STALE, RECOVERY_REQUIRED, rebuild reason `SOURCE_INPUTS_CHANGED:jobs` | Pass |
| `test_semantic_digest_contract` | formatting / render entries excluded; source, checkpoint, Stage 9 checksum, unknown fields, lookalike entries included; unparseable → `raw:` | Pass |
| `test_genuine_inputs_still_invalidate_memory_and_generation_reuse` | source video, Re-ID checkpoint, source hash, Stage 9 checksum and bytes, evidence manifest → STALE / new generation fingerprint (E, F) | Pass |
| `test_identity_event_outdates_rendered_video` | a link event → video outdated; a fresh render → current (G) | Pass |
| `test_interrupted_render_leaves_identity_state_untouched` | render error → 500; manifest, memory, run, projections unchanged; no metadata or MP4 (H) | Pass |
| `test_identity_change_during_render_cannot_produce_a_current_video` | event during render → video outdated, provenance = the rendered map (I) | Pass |
| `test_legacy_dependency_schema_migrates_once_and_deterministically` | legacy projection STALE → one `DEPENDENCY_SCHEMA_MIGRATION` rebuild → UNCHANGED; identical copy → identical revision; candidates identical (J) | Pass |
| Phase 7A workspace (operational, real production route) | migration, reconciliation refresh, 2 real renders + restart: memory, run and canonical unchanged, video current, renders byte-identical | Pass (audit §25.5) |

### Phase 7B: Automatic group proposals (`tests/test_identity_grouping.py`, 18)

| Test | Pass condition | Result |
|---|---|---|
| `test_a_three_separated_appearances_form_one_group` | A→B→C forms one group with gaps 10.0 / 13.333 s (A) | Pass |
| `test_b_transitive_cannot_link_prevents_invalid_group` + `..._negative_control_without_component_validation` | A–C cannot-link rejects B–C (`TRANSITIVE_CANNOT_LINK`); with the validator disabled the A–B–C group violates it (B) | Pass |
| `test_c_simultaneous_genuine_observations_prevent_grouping` | genuinely co-present → not grouped; synthetic-only overlap allowed (C) | Pass |
| `test_d_competing_successors_resolved_deterministically` + `..._negative_control_without_one_to_one_assignment` | the stronger successor wins, ties are deterministic under shuffling; without one-to-one assignment a node gets two successors (D) | Pass |
| `test_e_unmatched_tracklet_remains_unresolved` | `NO_CANDIDATE_RELATIONSHIP` (E) | Pass |
| `test_f_low_margin_or_flagged_relationship_abstains` | margin < 0.04 → `ABSTAINED_LOW_MARGIN`; flagged → conservative abstains, exploratory REVIEW_REQUIRED (F) | Pass |
| `test_g_ineligible_tracklets_get_no_fabricated_scores` | similarity null, `INELIGIBLE_EVIDENCE`, counted in coverage (G) | Pass |
| `test_h_i_identical_and_reordered_inputs_give_identical_content` | identical and shuffled inputs → identical content (H, I) | Pass |
| `test_assisted_respects_authoritative_identities_and_marks_new_members` | fixed seeds, `MACHINE_PROPOSED` role, `HUMAN_ESTABLISHED`, `WOULD_MERGE_AUTHORITATIVE_IDENTITIES`, review issue → REVIEW_REQUIRED | Pass |
| `test_store_generation_is_deterministic_non_authoritative_and_read_only` | same run ID and reuse; recomputation identical; audit, canonical, memory and gallery files unchanged; Stage parquet hashes unchanged; reads write nothing (H, N, P, Q, R) | Pass |
| `test_j_authoritative_change_stales_assisted_run_k_unassisted_never_reads_humans` | an event stales the assisted run (canonical revision); unassisted never reads human inputs, stays CURRENT, and refuses a reviewed run in the service and at submission (J, K) | Pass |
| `test_o_source_change_during_computation_prevents_publication` | Stage 9 changed mid-compute → refused, nothing published (O) | Pass |
| `test_l_duplicate_submissions_m_interrupted_job_recovers` | duplicate → DEDUPLICATED, one `ipg_` job; worker failure → FAILED, no run; resubmit → RESUMED → COMPLETED; then REUSED_COMPLETED (L, M) | Pass |
| `test_api_contract_and_read_only_gets` | POST (sync) and 4 GETs; 404 on a missing run; 422 on an invalid mode; GETs write nothing | Pass |
| `test_pairwise_metrics_include_abstention_and_report_denominators` | hand-computed P = 1/2, R = 1/4, purity 3/4; abstention counts as split | Pass |
| `test_evaluation_is_not_measured_without_frozen_ground_truth` | `NOT_MEASURED` | Pass |
| Real data (operational) | 3 matches × 2 profiles deterministic, CURRENT, 0 violations; assisted workspace run leaves identity state unchanged | Pass (audit §26.4–26.5) |

### Phase 7C: Baseline evaluation correctness (`tests/test_grouping_baseline_evaluation.py`, 8)

| Test | Pass condition | Result |
|---|---|---|
| `test_perfect_grouping` | P = R = F1 = 1, no merges or splits, purity 1, singleton counted as unresolved | Pass |
| `test_fragmented_and_all_abstaining_predictions_have_undefined_precision` | precision and F1 undefined (`None`, 0/0); recall 0/4; 4 false splits | Pass |
| `test_incorrect_merge_split_and_transitive_implied_pairs` | A-B-D chain implies A-D and B-D (2 false merges); split pairs counted | Pass |
| `test_unknown_contaminated_and_unannotated_tracklets_are_excluded_not_wrong` | excluded tracklets and pairs counted, never scored as wrong | Pass |
| `test_scoring_is_deterministic` | input order does not change the output | Pass |
| `test_failure_attribution_uses_stored_reason_codes` | 9 missed pairs mapped to stored decisions and reconciliation exclusions; false link listed | Pass |
| `test_unassisted_provenance_detects_assisted_runs` | assisted and reviewed-run provenance rejected as baseline | Pass |
| `test_ingest_freeze_and_evaluate_without_touching_predictions` | invalid exports rejected; idempotent DRAFT ingestion, including notes with trailing spaces (§27.10 regression); DRAFT never evaluated; FROZEN measured as UNASSISTED_BASELINE; deterministic; proposals, reviews and canonical untouched; frozen dataset not editable | Pass |

### Phase 8A: Multi-cue relationships and historical retrieval (`tests/test_multicue.py`, 13)

| Test | Pass condition | Result |
|---|---|---|
| `test_legacy_profiles_keep_frozen_fingerprints_and_semantics` | frozen full fingerprints; no new keys in the legacy dump; multi-cue opt-in is distinct and round-trips | Pass |
| `test_multicue_with_zero_extra_weights_reproduces_the_appearance_baseline` | same decisions, margins and groups; legacy content has no Phase 8A keys | Pass |
| `test_missing_cues_stay_unavailable_and_are_never_invented` | unavailable cues have score `None` and a reason; fusion lists them as missing; no appearance → no score | Pass |
| `test_velocity_uses_media_time_and_extraction_is_deterministic` | velocity follows media seconds (variable frame rate), deterministic; too few observations → unavailable; unknown frame size → no boundary | Pass |
| `test_motion_and_spatial_cues_are_camera_dependent_soft_evidence` | CAMERA_DEPENDENT flag, reliability ≤ 0.5, camera cue unavailable, fused score stays near appearance | Pass |
| `test_temporal_ordering_copresence_and_appearance_floor_hold_for_any_score` | co-present → filtered even at score 1.5; appearance below the floor filtered | Pass |
| `test_transitive_cannot_link_blocks_historical_chains_with_negative_control` | historical A-B-C blocked by the A–C cannot-link; with the validator disabled → 1 violation | Pass |
| `test_quality_and_contamination_warnings_propagate_without_changing_membership` | TRACKLET_QUALITY_WARNING → REVIEW_REQUIRED, membership unchanged; diagnostics flag discontinuity, scale, inconsistency, human issue | Pass |
| `test_extended_ranking_is_deterministic_under_input_reordering` | identical output under shuffling | Pass |
| `test_historical_retrieval_finds_long_gaps_within_bounds_without_future_leakage` | 55 s and 38 s gaps found; beyond horizon excluded; targets always earlier; caps and top-k; CAUSAL as_of | Pass |
| `test_historical_retrieval_refuses_incompatible_feature_spaces_and_is_off_by_default` | mixed or unexpected checkpoint → disabled; default off | Pass |
| `test_store_multicue_run_is_deterministic_non_authoritative_and_stales_on_embeddings` | reuse and recompute identical; no audit, canonical, memory or gallery change; reads write nothing; Stage 2b change stales only the extended run | Pass |
| `test_api_selects_profiles_and_exposes_read_only_explanations` | POST with cue_profile and historical; relationships, tracklet-quality and run GETs write nothing; legacy POST gives a different run | Pass |

### Phase 8B: Automated workflow and proposal videos (`tests/test_workflows.py`, 15)

Children run in process through the real worker entry point (`generation_worker.run_job`). The fixture video is a
placeholder, so only frame drawing is replaced (a small real MP4 with the expected frame count). Encoding,
verification, publication, provenance and freshness are production code.

| Test | Pass condition | Result |
|---|---|---|
| `test_profile_contract_propagates_explicitly_and_keeps_legacy_fingerprints` | default = frozen CONSERVATIVE fingerprint; multicue/historical/assisted map onto the grouping request; RAW skips identity stages; 5 distinct fingerprints | Pass |
| `test_preflight_reports_missing_models_and_incompatible_jobs` | MISSING_MODEL; substitution needs an explicit choice; 409 on submit; a completed CV job needs no detector; foreign job rejected | Pass |
| `test_workflow_chains_reuses_and_publishes_a_proposal_video_without_identity_events` | evidence and memory reused; 3 children; PROPOSED render CURRENT/VERIFIED, 3,600 frames; audit, memory, manifest and generation fingerprint unchanged; REUSED_COMPLETED without new jobs | Pass |
| `test_duplicate_submissions_and_crash_between_child_creation_and_stage_publication` | DEDUPLICATED; a lost child ID is re-adopted; **negative control:** non-deterministic child IDs create a second child | Pass |
| `test_downstream_failure_is_recoverable_without_rerunning_earlier_stages` | RENDERING_FAILED retryable; retry keeps reconciliation and grouping children; dependency change (run removed) → STALE → new execution reuses reconciliation, same run ID | Pass |
| `test_restart_recovery_and_runner_resume_without_blocking_worker_slots` | submit returns with its child QUEUED; a fresh store and runner after restart finish with one reconciliation child | Pass |
| `test_stale_dependencies_are_never_published_as_current` | a STALE proposal is re-derived (1 recovery); STALE render refused; persistent staleness → RECOVERY_REQUIRED | Pass |
| `test_extended_grouping_never_publishes_a_degraded_run_when_evidence_is_unavailable` | video hidden during grouping → GROUPING_FAILED, no run published; retry → evidence features and historical enabled | Pass |
| `test_cancellation_stops_orchestration_and_can_be_retried` | CANCELLED; advance is a no-op; retry completes | Pass |
| `test_proposal_overlay_labels_are_run_scoped_and_never_canonical` | one G-label and one colour per group; `MACHINE PROPOSAL`; no VERIFIED/PROVISIONAL; unresolved → UNKNOWN; another run → different mapping revision | Pass |
| `test_raw_proposed_and_canonical_outputs_are_isolated_and_keep_d21` | 3 distinct render IDs, all CURRENT; proposal freshness unchanged; legacy overlay not overwritten; an identity event stales CANONICAL only | Pass |
| `test_render_publication_is_atomic_and_media_access_is_scoped` | a mid-render crash leaves no render or staging dir; traversal and malformed IDs rejected | Pass |
| `test_killed_render_staging_is_swept_and_concurrent_renders_are_refused` | RENDER_IN_PROGRESS while another thread holds the render lock; abandoned staging swept (render and REUSED_COMPLETED paths); other render IDs untouched | Pass |
| `test_workflow_api_routes_are_read_only_and_scoped` | 404 unknown job, 422 unknown profile; GETs write nothing; download is `video/mp4`; unknown or traversal render IDs rejected | Pass |
| `test_historical_enumeration_and_comparisons_stay_bounded_at_scale` | 3,000 tracklets: comparisons ≤ 60 per query, enumeration ≤ 62 per query, capped queries > 0, < 20 s | Pass |

### Phase 8C: Group-level review and product APIs (`tests/test_group_review.py`, 17; `frontend/tests/groupReview.test.ts`, 4)

Temporary stores built with the shared fixture builder (`empty_roster=True`). G001 = trk_0104 → trk_0218 → trk_0250;
G002 = trk_0300 → trk_0320; competing trk_0219. Decisions come from a labelled fixture reviewer through the HTTP API.

| Test | Pass condition | Result |
|---|---|---|
| `test_group_review_acceptance_flow_with_exclusion_retry_and_restart` | §21 A–H: plan READY, no writes; exclusion is non-authoritative and followed by the plan; commit → one PROVISIONAL identity; exact retry ALREADY_COMMITTED (no new rows); key reuse refused; restart keeps cid, number, batch and queue | Pass |
| `test_incompatible_group_is_refused_and_transitive_conflict_blocks_whole_group` | §21 I: cannot-link → BLOCKED / REFUSED; transitive A–C blocks the group although each pair validates; **negative control:** pairwise-only plan validation → PARTIALLY_COMMITTED at IDENTITY_CONFLICT | Pass |
| `test_different_person_rejection_and_deferral_stay_distinct` | §21 J/K: reject and defer write no event and change no revision; deferral persists across restart; DIFFERENT_PERSON → one cannot_link event + pointer disposition; invalid targets 422 | Pass |
| `test_interrupted_batch_reports_partial_completion_and_resumes_without_duplicates` | §21 L/M: crash after the first append → PARTIALLY_COMMITTED / PARTIALLY_ACCEPTED; retry → COMMITTED with `recovered_from_audit`; exactly 2 events | Pass |
| `test_unrelated_change_mid_batch_triggers_revalidation` | a conflicting change between operations → STALE_REVIEW_PLAN after 1 commit; no AMBIGUOUS identity; nothing revoked | Pass |
| `test_concurrent_overlapping_batches_never_create_an_invalid_identity` | two threads → exactly one COMMITTED and one STALE_REVIEW_PLAN; no AMBIGUOUS identity | Pass |
| `test_stale_revision_and_stale_proposal_are_rejected` | §21 N: STALE_CANONICAL_REVISION; wrong proposal checksum → STALE_PROPOSAL; a stale ASSISTED run is not committable | Pass |
| `test_disconnected_subset_is_reported_and_never_bridged` | §21 O: components `[[0104], [0250]]`, 0 operations, commit refused; an explicit human link commits | Pass |
| `test_selected_relationship_acceptance_accepts_only_the_chosen_edges` | only chosen relationships become events (candidate ID and run recorded); unselected edges stay unresolved; endpoint check 422 | Pass |
| `test_manual_extension_of_an_existing_identity_keeps_id_and_number` | EXTENDS_EXISTING; ID and number unchanged; NOTHING_TO_COMMIT when satisfied | Pass |
| `test_canonical_and_proposal_timelines_and_genuine_metrics` | proposal timeline non-authoritative; canonical extents vs genuine (11 synthetic rows excluded); 18.0 s NOT_OBSERVED gap; metrics union; unsupported metrics listed; observation paging; evidence view; 404 for an unknown tracklet | Pass |
| `test_timeline_helpers_coalesce_genuine_frames_without_double_counting` | interval coalescing and durations on the media clock | Pass |
| `test_dashboard_separates_machine_and_canonical_coverage_and_gets_are_read_only` | 12 GETs write nothing; machine (2 groups / 5 / 1) vs canonical (0 → 1 identity, 3 associated) counts; pending reviews; isolation 404s | Pass |
| `test_d18_roster_reads_are_side_effect_free_and_initialisation_is_explicit` | roster / teams / players GETs write nothing on an empty-roster match; identity work proceeds; **negative control:** `get_roster()` writes; explicit initialise persists the same team IDs | Pass |
| `test_video_range_requests_scoping_and_path_protection` | 200 full / HEAD; 206 with Content-Range; suffix range; 416; 404 missing / other job / other match; invalid and traversal IDs refused; source-video range | Pass |
| `test_review_updates_video_freshness_without_auto_render_and_keeps_d21` | §21 P: CANONICAL NOT_RENDERED → CURRENT → STALE / HISTORICAL after review (still downloadable); unassisted PROPOSED CURRENT; no render job; new render CURRENT; D21 revisions unchanged | Pass |
| `test_validate_endpoint_is_a_dry_run_and_legacy_routes_still_work` | dry run writes nothing; IDENTITY_CONFLICT refusal; legacy single-event route and canonical reads unchanged; 422 on incomplete batch | Pass |
| Frontend `groupReview.test.ts` (4) | batch outcomes keep `http_status` (201 / 200 / 409); coded ApiError; plan / overview URLs; registered video URLs | Pass |

### Phase 9A: Frontend workflow and interactive review

**Unit tests:** `frontend/tests/phase9aLogic.test.ts` (29, `npm test`). They cover pure logic modules in
`frontend/src/lib/` and API clients over a mocked fetch.

**Browser tests:** `frontend/e2e/phase9a.e2e.mjs` (16 scenarios, playwright-core with the system Chrome). Each runs
against a real local backend:
- isolated copies: Night Trial 4, Phase 7A and Reference Night (513 tracklets);
- controlled fixtures: a review fixture and an 800-tracklet fixture.

**Backend:** 1 new test, `tests/test_group_review.py::test_d18_default_team_edit_works_before_explicit_initialisation`,
plus a `media_clock` assertion in the timeline test.

| ID | Requirement | Unit test(s) | Browser scenario | Result |
|---|---|---|---|---|
| T1 | Dashboard counts and denominators | `T1 dashboard counts …` | B overview (204 / 120 / 21 / 183 / NOT_MEASURED) | Pass |
| T2 | Tracklet vs proposal vs canonical IDs | `T2 …` | C/D (Track N chips, G-labels "machine") | Pass |
| T3 | Uninitialised vs empty vs filtered-empty | `T3 …` | — | Pass |
| T4 | Workflow submission and polling | `T4 …` (3 tests) | A start workflow | Pass |
| T5 | Recovery after refresh | `T5 …` | A (reload while following) | Pass |
| T6 | Failed stage and retry | `T6 …` | — (no failure injected in the browser) | Pass (unit) |
| T7 | Polling stops on unmount | `T4/T7 polling …` | — | Pass (unit) |
| T8 | Stale responses after a match switch | `T8 …` | — | Pass (unit) |
| T9 | Queue pagination | `T9 …` | Scale: 800-tracklet fixture, 1–25 / 76–100 of 400 | Pass |
| T10 | Group selection and exclusion | `T10 …` | E (exclude endpoint → 1 operation) | Pass |
| T11 | Disconnected selection | `T11 …` | F (`[[trk_0004], [trk_0438]]`, no bridge) | Pass |
| T12 | Whole-group conflict refusal | `T12 …` | G (CANNOT_LINK_VIOLATION, confirm disabled) | Pass |
| T13 | Explicit reviewer name | `T13 …` | C/D (confirm disabled without name) | Pass |
| T14 | Plan confirmation before submission | `T14 …` | H (confirmation dialog) | Pass |
| T15 | Stable idempotency on exact retries | `T15 …` | I (retry of the persisted exact request) | Pass |
| T16 | Duplicate submit prevention | `T16 …` | I (confirm disabled while a pending batch is unresolved) | Pass |
| T17 | PARTIALLY_COMMITTED recovery | `T17 …` | I (2 events, op 0 `recovered_from_audit`) | Pass |
| T18 | STALE_REVIEW_PLAN handling | `T18 …` | — | Pass (unit) |
| T19 | RECOVERY_REQUIRED handling | `T19 …` | — | Pass (unit) |
| T20 | DIFFERENT_PERSON vs exclusion | `T20 …` | — | Pass (unit) |
| T21 | Canonical IDs preserved | `T21 …` | H/J/K (P1 after refresh) | Pass |
| T22 | PROVISIONAL vs roster-verified | `T22 …` | H/J/K ("Not roster-verified") | Pass |
| T23 | Genuine vs synthetic observations | `T23/T24 …` | J (11 synthetic rows shown as excluded) | Pass |
| T24 | Verified media-clock seeking | `T23/T24 …` | D (seek 11.6 s and 55.033 s on Night Trial 4) | Pass |
| T25 | RAW / PROPOSED / CANONICAL distinction | `T25/T26 …` | L | Pass |
| T26 | Stale video handling | `T25/T26 …` | — (no stale render available without new decisions on real footage) | Pass (unit) |
| T27 | Missing evidence and API errors | `T27 …` | M (unplayable fixture video shown as an error) | Pass |
| T28 | NOT_MEASURED evaluation | `T28 …` | B | Pass |
| T29 | Empty roster | `T29 …` | H (fixture match has no roster) | Pass |
| T30 | Responsive layout and keyboard | — | 4 viewports × 4 pages, no horizontal overflow; keyboard queue, checkbox, dialog and Escape | Pass |

Also tested:
- **Operations:** canonical operations keep one key and revision from preview to commit (unit).
- **Phase 7A:** P1–P4 and P1 gaps in the browser (read-only).
- **Reference Night (513 tracklets):** overview and queue.

### Phase 7: Evaluation

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-7.1 | U | Pairwise link precision/recall, false merge/split | Hand-computed fixture values |
| T-7.2 | U | Empty bucket | `INSUFFICIENT_GROUND_TRUTH`, not 0 |
| T-7.3 | I | Blindness | GT service never opens `identity_reconciliation/`, `identity_canonical/`, `player_candidates/` |
| T-7.4 | I | DRAFT dataset rejected | 409 |
| T-7.5 | I | Split leakage | HOLDOUT sharing a video with DEVELOPMENT rejected |

### Phase 8: End to end

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-8.1 | E | Full chain on a scratch copy of `match_5e40ba80` | Script exit 0 |
| T-8.2 | E | Stage 1–9 hashes before and after | Equal |
| T-8.3 | E | Restart then rebuild | Same revisions |
| T-8.4 | E | Reconciliation wall-clock, 513 tracklets | Recorded; budget ≤60 s set in Phase 10 |
| T-8.5 | E | Re-run reconciliation | `idempotent_reuse=true` |
| T-8.6 | E | Real data untouched | No writes under `data/sportsalgo_local/` |

### Phase 9B: Comparison player, timelines, analytics, inspector and exports

**Unit tests:** `frontend/tests/phase9bLogic.test.ts` (36 tests, `npm test`; 95 in total with the earlier suites).

**Backend:** `tests/test_phase9b_analytics.py` (8 tests).

**Browser:** `frontend/e2e/phase9b.e2e.mjs` (18 scenarios). They run on real local backends against isolated copies
(Night Trial 4, Phase 7A, Reference Night 513) and synthetic fixtures (a synthetic H.264 video and the 800-tracklet
fixture).

| ID | Requirement | Unit test(s) | Browser scenario | Result |
|---|---|---|---|---|
| T1 | RAW / PROPOSED / CANONICAL distinction | `T1 …` | N2, R1, C2 (pane labels, provenance) | Pass |
| T2 | Leader/follower sync | `T2 …` | N2, R1, C2 (2–3 panes) | Pass |
| T3 | Play/pause sync | `T3 …`, `T7b …` | N2, R1, C2 (all panes paused, drift 0 ms) | Pass |
| T4 | Shared seeking | `T4 …` | N2, R1, C2 (12.5 s on every pane) | Pass |
| T5 | Playback-rate sync | `T5 …` | N2, R1, C2 (1.5×) | Pass |
| T6 | Drift correction without feedback loops | `T6 …` | — | Pass (unit) |
| T7 | Buffering and playback errors | `T7 …`, `T7b …` | Run-3 intermittent failure led to fix T7b | Pass |
| T8 | Incompatible media clocks | `T8 …` | — (no incompatible pair exists) | Pass (unit) |
| T9 | Different source-job protection | `T9 …` | Candidates limited to the job (all scenarios) | Pass (unit) |
| T10 | Stale historical outputs | `T10 …` | H (old CANONICAL labelled STALE) | Pass |
| T11 | Explicit re-render actions | `T11 …` | I1, H (re-render offered, never automatic) | Pass |
| T12 | Genuine vs synthetic timeline | `T12 …` | R1, N2 (legend, Not observed) | Pass |
| T13 | Zoom and range selection | `T13 …` | L1 keyboard zoom/pan | Pass |
| T14 | Verified-timestamp seeking | `T14 …` | N2 (11.6 / 55.033), R1 (11.6 / 55.033 / 85.467), N3, L1 | Pass |
| T15 | Display-number stability | `T15 …` | J (refresh and backend restart) | Pass |
| T16 | Lifecycle and verification status | `T16 …` | A (VERIFIED after bind), R1 (PROVISIONAL) | Pass |
| T17 | Unresolved reasons | `T17 …` | N3 (INELIGIBLE_EVIDENCE, source PROPOSAL_RUN) | Pass |
| T18 | Analytics denominators | `T18 …`; backend `test_analytics_denominators…` | N1 (21/204, 21/120) | Pass |
| T19 | Potential vs reviewed consolidation | `T19 …`; backend | N1 (12 hypothetical, 0 reviewed) | Pass |
| T20 | Genuine-gap bucket boundaries | `T20 …`; backend `test_gap_buckets…` | N1 gap table | Pass |
| T21 | Undefined metrics (empty denominator) | `T21 …`; backend | — | Pass |
| T22 | NOT_MEASURED evaluation | `T22 …` | N1, N4 (summary and metadata) | Pass |
| T23 | Export schema and metadata | `T23 …`; backend provenance test | N4 (metadata sidecar) | Pass |
| T24 | Export pagination completeness | `T24 …`; backend | S1 (513 over 3 pages, 800 over 3 pages) | Pass |
| T25 | Revision change during export | `T25 …`; backend (fingerprint changes after a review) | — | Pass (unit + API) |
| T26 | CSV escaping and formula injection | `T26 …` | N4 CSV parse | Pass |
| T27 | No raw embeddings | `T27 …`; backend hygiene test | N4 (path and embedding check) | Pass |
| T28 | No unrelated match data | `T28 …`; backend | — | Pass |
| T29 | Export round-trip parsing | `T29 …` | N4, R1, S1 (CSV parsed in the browser test) | Pass |
| T30 | Code-split route loading | `T30 …` | T30 (lazy chunks, no blank pages) | Pass |
| T31 | Unmount and request cancellation | `T31 …` | — | Pass (unit) |
| T32 | Large timelines and review queues | `T32 …` | S1 (800 / 400; selector truncation disclosed) | Pass |
| T33 | Responsive comparison layouts | `T33 …` | C2 (3 / 2 / 2 / 1 columns), L1 (0 px overflow on 5 pages × 4 widths) | Pass |
| T34 | Keyboard video and timeline controls | `T34 …` | C2 (`l` +5 s), L1 (`+`, arrows, `n`) | Pass |
| T35 | Missing or corrupt artifacts | `T35 …` | G (genuinely corrupted source; failure shown and retried) | Pass |

**Controlled operations** (fixture, browser):

| Scenario | Operation | Result |
|---|---|---|
| A | Bind a roster player | Pass |
| B | Compatible merge | Pass |
| C | Refused merge | Pass |
| D | Split | Pass |
| E | Revoke | Pass |
| F | Batch recovery | Pass |
| G | Workflow stage retry | Pass |
| H | CANONICAL output stale after review | Pass |
| I | Explicit re-render | Pass |
| J | Stability across refresh and restart | Pass |

**Phase 9A browser regression:** 16/16.

### Phase 9: Frontend

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-9.1 | F | Link action available on TRACKLET candidates | Enabled only when no conflict |
| T-9.2 | F | Distinct ID badges | `track_`, `cid_` and roster labels never mixed |
| T-9.3 | F | AMBIGUOUS view | Conflict list rendered; confirm disabled |
| T-9.4 | F | API client routes | Exact URLs and payloads |
| T-9.5 | F | `tsc -b` | exit 0 |

### Phase 10: Real-match improvement

| ID | Type | Test | Pass condition |
|---|---|---|---|
| T-10.1 | E | HOLDOUT evaluation before and after | Report with both numbers |
| T-10.2 | U | Calibrator fit only on DEVELOPMENT | Leakage guard enforced |
| T-10.3 | E | Review-to-projection latency | ≤2 s on 513 tracklets |
| T-10.4 | U | Auto-confirm stays disabled | No code path sets it true |

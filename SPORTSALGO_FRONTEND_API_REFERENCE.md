# SportsAlgo Frontend API Reference (Phase 9B contract)

Status: Phase 8C, 2026-12-18; Phase 9A additions marked (9A); Phase 9B additions in §8 (video provenance) and §12. The Phase 9A frontend consumes this contract. The backend implements every route below, and tests cover each one (see TEST_MATRIX).
TypeScript types and client functions are in `frontend/src/types/index.ts` and `frontend/src/services/api.ts`
under the "Phase 8C" headings.

**Rules every screen must follow**
- **Machine proposals are not decisions.**
  - Proposal groups (`G001 …`) are machine suggestions (`authoritative: false`).
  - Labels are scoped to one proposal run. A group count is not a player count.
  - Only an explicit human review (a batch or an identity event) changes canonical identities.
- **Scores are uncalibrated.** Similarities are UNCALIBRATED_SIMILARITY, not probabilities. Never show them as %.
- **Accuracy is not measured.** Real-match Re-ID accuracy is `NOT_MEASURED`.
- **Keep the states distinct in the UI:**
  - machine `PROPOSED` and `REVIEW_REQUIRED`;
  - human-authorised `PROVISIONAL` and `VERIFIED`;
  - `AMBIGUOUS` (conflict) and `UNKNOWN` / unresolved.
- **Times.**
  - Times come from the job media clock (`media_clock.status`).
  - Durations count only genuine observations.
  - Coordinates are image pixels; no distance, speed or pitch metrics exist.
- **No authentication.** The backend is unauthenticated, local, single-user and single-worker. Never expose it
  publicly (see §11).

## 1. Conventions

| Topic | Contract |
|---|---|
| Base URL | `/api` (frontend `BASE_URL`). |
| IDs | `match_…`, `job_…` (CV job), `trk_0015` / `15` (tracklet; job-scoped), `cid_…` (canonical identity), `gpr_…` (proposal run), `pg_…` / `G001` (group in a run), `pe_…` (relationship), `rv_…` (render), `wf_…` (workflow), `grb_…` (review batch), `rdp_…` (disposition), `ide_…` (identity event). |
| Pagination | `limit` and `offset` query parameters. Responses carry `total`, `limit` and `offset` and the page under a named key. Defaults are listed per route. |
| Structured errors | `{"detail": {"code": "IDENTITY_CONFLICT", "message": "...", ...}}`. `ApiError.code` holds `detail.code`. Older routes may return `{"detail": "text"}`. |
| Validation errors | 422, with `detail.code` = `INVALID_REQUEST` / `INVALID_REVIEW_REQUEST` / `INVALID_DISPOSITION` and an `errors` list. |
| Idempotency | Every mutation that records a human decision needs an `idempotency_key` (8–128 chars). The same key with the same body replays (200). The same key with a different body is refused (409 `IDEMPOTENCY_KEY_REUSED`). Reuse the key when retrying after a timeout. |
| Concurrency | Mutations take `expected_canonical_revision` (from `projection.revision` / `canonical_revision`). If it changed, the request is refused (409) and the client reloads. |
| Read-only GETs | GETs never write, build projections or generate evidence or videos (tested by file-hash comparison). |
| Dev proxy (9A) | `vite.config.ts` proxies `/api` to `SPORTSALGO_API_PROXY` (default `http://localhost:8000`). |

## 2. Match overview and processing

### `GET /matches/{match_id}/overview?job_id=&proposal_run_id=&include_video_freshness=true`
This is the dashboard. It runs in one request-scoped read snapshot: about 1 s warm on a 204-tracklet match; the first
cold call can take several seconds (§10).

The job defaults to the latest completed CV job. The proposal run defaults to the latest workflow's run if it is
CURRENT, otherwise the latest CURRENT unassisted run. Example (Night Trial 4, demo copy):
```json
{
  "selected_job_id": "job_d64aec91", "job_selection": "LATEST_COMPLETED_CV_JOB",
  "workflow": {"workflow_id": "wf_06c3…", "status": "COMPLETED", "stage": "COMPLETED",
               "processing_profile": "APPEARANCE_ONLY", "outputs_freshness": "CURRENT", "proposal_run_id": "gpr_52ac…"},
  "tracklets": {"total": 204, "evidence_eligible": 120, "evidence_ineligible": 84,
                "canonically_associated": 0, "canonically_unresolved": 204, "synthetic_flag_available": true},
  "machine_proposals": {"authoritative": false, "selected_proposal_run_id": "gpr_52ac…", "proposal_group_count": 9,
                        "review_required_group_count": 5, "machine_associated_tracklets": 21,
                        "machine_unresolved_tracklets": 183, "suspicious_tracklet_counts": "NOT_COMPUTED_FOR_RUN"},
  "canonical": {"canonical_revision": "ea75c6…", "human_authorised_identity_count": 0, "identities_by_state": {},
                "verified_roster_identity_count": 0, "ambiguous_identities": [], "active_cannot_links": 0},
  "review": {"pending_group_reviews": 9, "review_state_counts": {"UNREVIEWED": 9},
             "batches": {"total": 0, "by_status": {}, "needing_attention": []}},
  "projection_consistency": {"status": "CONSISTENT", "lagging_projections": []},
  "videos": {"modes": {"RAW": {"status": "NOT_RENDERED"}, "PROPOSED": {"status": "CURRENT"},
                       "CANONICAL": {"status": "NOT_RENDERED"}}, "outputs": ["…"]},
  "evaluation": {"ground_truth_datasets": 0, "evaluation_runs": 0, "real_match_reid_accuracy": "NOT_MEASURED"}
}
```
- **Errors:** 404 for an unknown match, a job of another match, or a job without Stage 9.
- **Projection status:** `projection_consistency.status = RECOVERY_REQUIRED` means a derived projection lags the
  audit log. Offer `POST /identity/recovery {"action": "rebuild_projections"}`.

### Workflows (Phase 8B; unchanged)
| Route | Purpose |
|---|---|
| `GET /matches/{m}/workflows/preflight?source_job_id=&processing_profile=` | Readiness: source video, models, storage, encoder. |
| `POST /matches/{m}/workflows` `{"source_job_id": "job_…", "processing_profile": "APPEARANCE_ONLY", "grouping_profile": "EXPLORATORY", "render": {"enabled": true}}` | 202 CREATED / RESUMED / DEDUPLICATED; 200 REUSED_COMPLETED. 409 `WORKFLOW_PREFLIGHT_BLOCKED` (`detail.preflight`). |
| `GET /matches/{m}/workflows`, `GET /matches/{m}/workflows/{wf}` | Status: `status`, `stage`, `stages[]` (child progress), `failure`, `retry_eligible`, `outputs`, `outputs_freshness` (CURRENT / STALE / NOT_APPLICABLE). Poll every 2–5 s while RUNNING. |
| `POST …/workflows/{wf}/retry`, `POST …/workflows/{wf}/cancel` | Retry from the failed stage; cancel stops orchestration (shared child jobs keep running). |

- **Profiles:** RAW_TRACKING, APPEARANCE_ONLY (default), EXPERIMENTAL_MULTICUE, EXPERIMENTAL_MULTICUE_HISTORICAL,
  ASSISTED_IDENTITY_PROCESSING.
- **Completion:** the workflow ends at `review_readiness.status = READY_FOR_OPTIONAL_REVIEW`. It never verifies
  identities.

### Other source and job routes (existing)
- **Matches and uploads:** `GET /matches`, `GET /matches/{m}`, `POST /matches/{m}/upload-video` (multipart).
  - Allowed extensions: mp4 / mov / avi / mkv / webm.
  - MIME type checked; size limit `SPORTSALGO_MAX_VIDEO_MB`.
- **Jobs:** `GET /matches/{m}/jobs`, `GET /jobs/{job}`, `GET /matches/{m}/jobs/{job}/events`.
- **Tracklets:** `GET /matches/{m}/tracklets?job_id=&limit=&offset=` (tracklet listing).

## 3. Machine proposals (read-only)

| Route | Purpose |
|---|---|
| `GET /matches/{m}/jobs/{job}/identity/grouping-proposals/runs` | All runs of the job, with `freshness` and `integrity_status`. Historical runs stay listed. |
| `GET /matches/{m}/identity/grouping-proposals/runs/{run}` | Run provenance, config, summary and freshness. |
| `GET …/runs/{run}/groups?status=&limit=200&offset=0` | Groups: `proposal_label`, `status` (PROPOSED / REVIEW_REQUIRED), `effective_status` (STALE when the run is stale), `tracklet_ids`. |
| `GET …/runs/{run}/groups/{group}` | Group detail: members, gaps, supporting and competing relationships, flags. |
| `GET …/runs/{run}/relationships?tracklet_id=&decision=&retrieval_path=&limit=&offset=` | Relationship decisions with reasons and competitors; multicue runs add cues, fusion terms and RECENT / HISTORICAL path. |
| `GET /matches/{m}/jobs/{job}/identity/tracklet-quality?status=` | Quality diagnostics (UNCALIBRATED_HEURISTIC; computed on request, nothing written). |
| **`GET …/runs/{run}/groups/{group}/timeline`** (8C) | Proposal timeline, below. |
| **`GET …/runs/{run}/review-queue`** (8C) | Review state of every group in the run (survives restarts). |

**Proposal timeline** (`ProposalGroupTimeline`)
- **Kind:** `timeline_kind: "MACHINE_PROPOSAL"`, `authoritative: false`.
- **Status:** `effective_status` (`STALE` blocks acceptance), `freshness`, `review_flags` and
  `reliability_dependencies` (e.g. `UNMASKED_APPEARANCE_SIMILARITY`, `VISIBILITY_UNAVAILABLE`).
- **`members[]`** (chronological). Each member has:
  - `full_extent` (including synthetic rows), `genuine_intervals[]`, `genuine_observation_count` and
    `genuine_visible_seconds`;
  - `role` (MACHINE_PROPOSED / AUTHORITATIVE_MEMBER) and its current canonical identity;
  - `representative_evidence` (crop URLs) and `playback`;
  - `quality` (multicue runs; otherwise `quality_source: NOT_COMPUTED_FOR_RUN`).
- **`gaps[]`:** `gap_kind` is `TRACKLET_BOUNDARY` (tracker hand-over, ≤ 2 frames) or `NOT_OBSERVED`. `NOT_OBSERVED`
  means not visible to the tracker; it is not proof the player left.
- **`supporting_relationships[]` / `competing_relationships[]`:**
  - Each carries `appearance_similarity`, `margin`, `genuine_gap_seconds`, `decision`, `reasons`, `cues` and
    `score_semantics: "UNCALIBRATED_SIMILARITY (not a probability)"`.
  - Appearance-only runs mark other cues `NOT_USED_BY_PROFILE`.
- **Assisted runs:** `human_linked_members` and `proposed_extensions` are listed separately.
- **Review:** `review_state` (§4.4) and `acceptance.allowed`.
- **Media clock (9A, additive):** `media_clock: {status, verified, note}` for the run's job. Seek times are
  verified only when `verified` is true; otherwise label them nominal.

## 4. Group-level Human Review

### 4.1 `POST /matches/{m}/identity/review/plan`: preview (never writes)
```json
{"job_id": "job_d64aec91", "proposal_run_id": "gpr_52ac…", "proposal_group_id": "pg_…",
 "excluded_tracklet_ids": ["trk_0178"],
 "selected_tracklet_ids": null, "selected_relationship_ids": null,
 "additional_links": [], "canonical_identity_id": null, "acknowledge_warnings": false}
```
**Request fields**
- **Defaults:**
  - Selection = group members minus persisted `EXCLUDE_MEMBER` dispositions minus `excluded_tracklet_ids`.
  - Relationships = the group's supporting relationships, minus rejected or deferred ones, whose two endpoints are
    both selected.
- **Explicit fields override the defaults:**
  - `selected_tracklet_ids` sets the selection.
  - `selected_relationship_ids` may name supporting or competing relationships of the group.
  - `additional_links` (`[["trk_a","trk_b"]]`) adds explicit human links. They are the only way to connect tracklets
    that the proposal does not connect, including tracklets outside the group.
- **Without a proposal:** omit `proposal_run_id` for a MANUAL link set.
- **Extending an identity:** `canonical_identity_id` names the identity to extend and must stay in the result.

**Response** (`GroupReviewPlan`):
- `plan_status`:
  - `READY` (commit is allowed);
  - `NOTHING_TO_COMMIT`;
  - `BLOCKED` (`validation.blocking_conflicts`: CANNOT_LINK_VIOLATION, GENUINE_CO_PRESENCE, ROSTER_BINDING_CONFLICT, …);
  - `DISCONNECTED_SELECTION` (`components`: e.g. `[["trk_0004"], ["trk_0438"]]`; no bridging link is ever invented);
  - `STALE_PROPOSAL`;
  - `ACKNOWLEDGEMENT_REQUIRED` (synthetic-only overlap; resend with `acknowledge_warnings: true`);
  - `INVALID_SELECTION`.
- **Selection and relationships:**
  - `selection.selected_tracklets[]` includes each tracklet's existing canonical membership.
  - `selection.excluded_tracklets[]` gives a reason for each.
  - `relationships.selected / competing / not_selected` (with `reason`).
- **`operations[]`** (one `link_tracklets` per selected relationship that is not already satisfied):
  - `effect` is `LINKS_UNASSIGNED`, `EXTENDS_IDENTITY` or `MERGES_IDENTITIES`.
- **`resulting_identity`:**
  - `allocation` is NEW_IDENTITY, EXTENDS_EXISTING or MERGES_EXISTING; the earliest-allocated identity keeps its ID
    and number.
  - Also `simulated_state` and `simulated_member_tracklet_ids`.
- **Other fields:**
  - `canonical_revision` (send it back as `expected_canonical_revision`);
  - `source.proposal_content_sha256` (send it back as `expected_proposal_content_sha256`);
  - `unresolved_after_commit`.

Validation simulates all planned events together on one pinned canonical snapshot. A group that is compatible pair
by pair but conflicts as a whole is `BLOCKED`.

### 4.2 `POST /matches/{m}/identity/review/batches`: commit a decision
```json
{"job_id": "job_…", "proposal_run_id": "gpr_…", "proposal_group_id": "pg_…", "excluded_tracklet_ids": ["trk_0250"],
 "reviewer": "<signed-in reviewer name>", "idempotency_key": "grb-<uuid>",
 "expected_canonical_revision": "<plan.canonical_revision>",
 "expected_proposal_content_sha256": "<plan.source.proposal_content_sha256>", "notes": "optional"}
```
**Semantics**
- **Not atomic, but durable and resumable.**
  - The batch journal `grb_…` is written before the first event.
  - Each operation is one event-first identity event with a deterministic key.
  - Projections are refreshed once at the end.
- **Responses** always carry `batch_status` (use `http_status` from `submitGroupReviewBatch`):

| HTTP | `batch_status` | Meaning / client action |
|---|---|---|
| 201 | `COMMITTED` | All operations committed. Show `resulting_state` and `affected.video_outputs` freshness. |
| 200 | `ALREADY_COMMITTED` | Exact retry. The same events are recognised by key, even though this batch advanced the revision. |
| 200 | `NOTHING_TO_COMMIT` | Every relationship is already satisfied. |
| 201/200 | `RECOVERY_REQUIRED` | Events are committed and a projection refresh failed. Retry the same key or call `POST /identity/recovery`. |
| 409 | `REFUSED` | Plan not committable (`code` = `PLAN_BLOCKED`, `PLAN_DISCONNECTED_SELECTION`, …; `plan` included). Nothing committed. |
| 409 | `STALE_REVIEW_PLAN` | `code` = `STALE_CANONICAL_REVISION` (reload the plan) or `STALE_PROPOSAL` (regenerate proposals). If raised mid-batch, `committed_event_ids` lists what was committed and `revalidations[]` explains it. |
| 409 | `PARTIALLY_COMMITTED` | An operation was refused or interrupted after earlier ones committed. Show `committed_event_ids`, `refused_operation` and `stop_reason`. Retry the same key to resume; committed events are never silently revoked. |

- **Other errors:**
  - 409 `IDEMPOTENCY_KEY_REUSED`;
  - 422 `EXPECTED_PROPOSAL_CHECKSUM_REQUIRED` / `INVALID_REVIEW_REQUEST`;
  - 409 `AUTHORITATIVE_LOG_RECOVERY_REQUIRED`;
  - 503 `WRITE_CONTENTION` (retry the same key).
- **Unrelated changes mid-batch:** when an unrelated identity change lands between operations, the remaining
  operations are revalidated against the complete intended identity before anything else is committed.
- **Rendering:** a review never starts a render. `affected.render_hint` gives the explicit CANONICAL render request.

`GET /matches/{m}/identity/review/batches?job_id=&proposal_run_id=` lists batches.
`GET /matches/{m}/identity/review/batches/{grb}` returns the journal reconciled against the audit. An interrupted
batch shows `PARTIALLY_COMMITTED`, with operations marked `recovered_from_audit`.

### 4.3 Rejection, exclusion, deferral and DIFFERENT_PERSON (kept distinct)
| Human intent | Route | Authoritative? |
|---|---|---|
| Exclude / restore a member (review selection) | `POST /identity/review/dispositions` `EXCLUDE_MEMBER` / `RESTORE_MEMBER` + `tracklet_id` | No |
| Reject / defer / restore a relationship | `… REJECT_RELATIONSHIP` / `DEFER_RELATIONSHIP` / `RESTORE_RELATIONSHIP` + `relationship_id` | No (never a cannot-link) |
| Reject / defer / reopen a whole proposal | `… REJECT_PROPOSAL` / `DEFER_PROPOSAL` / `REOPEN_PROPOSAL` | No |
| The two tracklets are different players | `POST /identity/review/different-person` `{"job_id","tracklet_a","tracklet_b","reviewer","idempotency_key","expected_canonical_revision?","proposal_run_id?","proposal_group_id?","relationship_id?"}` | **Yes**: a `cannot_link_tracklets` event (201; same response as §5) |

- **Disposition requests:** `{"job_id","proposal_run_id","proposal_group_id","action","tracklet_id?","relationship_id?","reviewer","idempotency_key","notes?"}`.
  - 201 RECORDED / 200 ALREADY_RECORDED.
  - 422 `TRACKLET_NOT_GROUP_MEMBER` / `RELATIONSHIP_NOT_IN_GROUP`.
- **Listing:** `GET /identity/review/dispositions?proposal_run_id=&proposal_group_id=&limit=&offset=`.

### 4.4 Review state (`review_state` in the queue, plan and timeline)
- **`review_state`:**
  - `UNREVIEWED`;
  - `IN_REVIEW` (has dispositions);
  - `DEFERRED` / `REJECTED` (group-level dispositions);
  - `PARTIALLY_ACCEPTED` (a batch committed some events);
  - `ACCEPTED` (a batch completed).
- **`pending`** is true unless the state is ACCEPTED or REJECTED.
- **Other fields:** `excluded_tracklet_ids`, `rejected_relationship_ids`, `deferred_relationship_ids`, `batches[]` and
  `canonical_membership` (ALL_MEMBERS_IN_ONE_IDENTITY / NONE / PARTIAL_OR_SPLIT).

## 5. Identity events (Phase 6; unchanged) and dry-run validation

`POST /matches/{m}/identity/events` is the single-event writer for:
- `link_tracklets` (manual link or extension);
- `cannot_link_tracklets`;
- `merge_identities`;
- `split_identity` (`departing_members`);
- `revoke` (`revokes_event_id`), which also removes a roster assignment;
- `assign_identity_to_roster`.

```json
{"event_type": "merge_identities", "job_id": "job_…", "idempotency_key": "ide-<uuid>", "reviewer": "…",
 "canonical_identity_id": "cid_a", "other_canonical_identity_id": "cid_b", "expected_canonical_revision": "…"}
```
- **Responses:**
  - 201 `COMMITTED`; 200 `ALREADY_COMMITTED`.
  - 409 `IDENTITY_CONFLICT` (hard conflicts are never overridable), `ACKNOWLEDGEMENT_REQUIRED`,
    `STALE_CANONICAL_REVISION`, `SPLIT_BLOCKED_BY_ACTIVE_RELATIONSHIP`, `ALREADY_REVOKED` or `IDEMPOTENCY_KEY_REUSED`.
  - 404 `TRACKLET_NOT_FOUND` / `CANONICAL_IDENTITY_NOT_FOUND`; 422 `INVALID_REQUEST`.
- **Projection failure:** `projection_status = RECOVERY_REQUIRED` in a 2xx response means the event IS committed.
- **Dry run:** **`POST /matches/{m}/identity/events/validate`** (8C) takes the same body and runs the same
  validation and coded refusals. It appends nothing and returns `{valid, would_commit, outcome, simulated_identities,
  new_conflicts, new_warnings}`. Use it to preview merge, split, revoke and roster operations.
- **Legacy review route:** `POST /matches/{m}/reviews` stays for legacy tracklet ↔ roster decisions.

## 6. Canonical identities and player timelines

| Route | Purpose |
|---|---|
| `GET /matches/{m}/canonical-identities?state=&limit=50&offset=0` | List (PROVISIONAL / VERIFIED / AMBIGUOUS; RETIRED / SUPERSEDED for inactive allocations) and `summary`. |
| `GET /matches/{m}/canonical-identities/{cid}` | Detail. An alias resolves to its survivor (`resolved_from_alias`). |
| `GET /matches/{m}/jobs/{job}/tracklets/{trk}/canonical` | The identity of one tracklet, or its unresolved state. |
| **`GET /matches/{m}/canonical-identities/{cid}/timeline?max_intervals=200`** (8C) | Player timeline (below). |
| **`GET /matches/{m}/canonical-identities/{cid}/observations?limit=500&offset=0&include_synthetic=false&stride=1`** (8C) | Paged image-space observations (bbox trajectory). |
| **`GET /matches/{m}/identity/player-metrics?limit=100&offset=0`** (8C) | Observation metrics for every identity. |
| `GET /matches/{m}/identity/projection-status`, `POST /matches/{m}/identity/recovery` | Projection consistency and explicit recovery. |
| `GET /matches/{m}/reviews/history` | Append-only review history. |

**Canonical timeline** (`CanonicalIdentityTimeline`; Phase 7A P1 example)
```json
{"timeline_kind": "CANONICAL_IDENTITY", "authoritative": true, "canonical_revision": "…",
 "identity": {"canonical_identity_id": "cid_d34b…", "display_player_number": 1, "state": "PROVISIONAL",
              "roster_binding": null, "aliases": [], "conflicts": [], "member_count": 3},
 "appearances": [{"tracklet_id": "trk_0178", "first_genuine_seconds": 11.6, "last_genuine_seconds": 27.366667,
                  "full_extent": {"synthetic_row_count": 11}, "genuine_intervals": ["…"],
                  "playback": {"source_video_url": "/api/matches/…/source-video", "seek_seconds": 11.6}}, "…"],
 "gaps": [{"from_tracklet_id": "trk_0178", "to_tracklet_id": "trk_0438", "genuine_gap_seconds": 27.666666,
           "gap_kind": "NOT_OBSERVED"}, "…"],
 "metrics": {"genuine_observation_count": 1332, "genuine_visible_seconds": 44.4, "tracklet_appearance_count": 3,
             "reappearance_count": 2, "longest_unobserved_gap_seconds": 27.666666, "coordinate_space": "IMAGE_PIXELS",
             "unsupported_metrics": {"distance_travelled_m": "UNAVAILABLE: …", "speed_kmh": "UNAVAILABLE: …",
                                     "playing_time": "UNAVAILABLE: camera-visible duration is not playing time"}},
 "supporting_events": [{"event_id": "ide_…", "event_type": "link_tracklets", "reviewer": "…"}],
 "media_clock": {"status": "DECODER_PTS_VERIFIED", "verified": true}}
```
**Metric semantics**
- **Visible duration:** the union of the members' genuine-frame intervals, with each interval's duration taken from
  the media clock (`t(end+1) − t(start)`). It is not a sum of tracklet extents.
- **Synthetic rows:** these extend `full_extent` only.
- **Reappearances:** reappearances are `NOT_OBSERVED` gaps, and a `TRACKLET_BOUNDARY` is not a disappearance.
- **Multiple jobs:** an identity spanning several jobs reports per-job values (`multi_job_note`).

## 7. Evidence

| Route | Purpose |
|---|---|
| **`GET /matches/{m}/jobs/{job}/tracklets/{trk}/evidence`** (8C) | Extents vs genuine intervals, verified crops (`evidence.samples[].url`), canonical state, media clock, `playback` window, and pointers to quality and candidate comparison. Ineligible tracklets return `evidence_status` with no crops. Stale evidence returns `url: null`. Nothing is generated. |
| **`GET /matches/{m}/jobs/{job}/tracklets/{trk}/observations`** (8C) | Paged per-frame boxes for one tracklet. |
| `GET /matches/{m}/jobs/{job}/identity/evidence-samples?tracklet_id=&limit=&offset=` | Verified evidence manifest page. |
| `GET /matches/{m}/jobs/{job}/identity/evidence-contact-sheets`, `…/context-snapshots` | Contact sheets and full-frame context. |
| `GET /matches/{m}/jobs/{job}/identity/crop/{path}` | Crop image (only paths named by the manifest; traversal refused). |
| `GET /matches/{m}/jobs/{job}/identity/reconciliation/candidates?…` and `…/candidates/{id}` | Candidate comparison evidence (ranked, similarity, gap). |

**Clips:** no clip files are generated. Seek the source video to `playback.start_seconds…end_seconds`.

## 8. Videos

| Route | Purpose |
|---|---|
| **`GET /matches/{m}/videos?job_id=&include_freshness=true`** (8C) | Source video + every registered output per job: `mode`, `proposal_run_id`, `freshness`, `is_current`, `output_role` (CURRENT / HISTORICAL), `download_url`; `modes.{RAW,PROPOSED,CANONICAL}.status` = CURRENT / STALE_ONLY / NOT_RENDERED. PROPOSED is current per proposal run. |
| `GET /matches/{m}/jobs/{job}/videos` / `…/videos/{rv}` | Registry list / provenance (inputs, checksums, freshness). |
| `POST /matches/{m}/jobs/{job}/videos` `{"mode": "CANONICAL"}` (or `PROPOSED` + `proposal_run_id`, `RAW`) | Explicit background render (`irv_` job); poll `GET /identity/jobs/{id}`. |
| `GET|HEAD /matches/{m}/jobs/{job}/videos/{rv}/download` | H.264 MP4; streams from disk. |
| **`GET|HEAD /matches/{m}/source-video`** (8C) | The registered source video only. |

- **Render provenance (9B, additive):** each row of `GET /matches/{m}/videos` also carries:
  - `match_id`, `job_id`, `source_video_sha256`, `stage_9_sha256` and `renderer_version`;
  - `output.fps`;
  - `media_timing {clock_status, classification, timing}`, where `timing` is `SOURCE_FRAME_RATE_PRESERVED` or
    `NOMINAL_FPS_RETIMED`;
  - `render_metrics {render_seconds, encode_seconds, total_seconds}`.

  Each job entry adds `media_clock {status, classification, nominal_fps, verified}`, `source_video_sha256` and
  `stage_9_sha256`. The comparison player decides synchronisation from these fields only (Output and Analytics Guide
  §2).
- **Range requests:** both routes return `Accept-Ranges: bytes`, 206 with `Content-Range` for a valid range, and 416
  for an unsatisfiable one. Use `<video src>` directly.
- **Errors:** 404 for a missing output, another match's job or an unknown render. 400 for an invalid render ID
  (`rv_` + 20 hex). Traversal is refused.
- **Freshness after review:**
  - Committing a review makes CANONICAL outputs STALE and makes assisted proposal runs and videos STALE.
  - Unassisted PROPOSED outputs stay CURRENT.
  - Historical outputs stay downloadable.
  - Renders never overwrite each other.

## 9. Roster (optional; D18)

- **Reads:**
  - `GET /matches/{m}/roster` never writes. Default Team A / B appear in memory until initialised, with
    `initialized: false` and `read_only: true`.
  - `GET /teams` and `GET /players?team_id=&include_archived=` are read-only.
- **Default teams (9A):** `PUT /teams/{id}` (and `PUT /players/{id}` with a `team_id`) first persists the in-memory
  default teams, so editing a default team before initialisation works instead of returning 404.
- **Writes:** `POST /matches/{m}/roster/initialize` (explicit, idempotent), `POST /teams`, `PUT /teams/{id}`,
  `POST /players`, `PUT /players/{id}`, `DELETE /players/{id}` (archive), `POST /players/{id}/references`.
- **Binding an identity:** `assign_identity_to_roster` (§5) makes an identity VERIFIED; `revoke` of that event
  removes the binding. Everything works with an empty roster.

## 10. Ground truth and evaluation (existing)

- **Ground truth:** `POST /matches/{m}/jobs/{job}/ground-truth/datasets`, `GET …/datasets`, `GET …/datasets/{id}`,
  `…/tracklets`, `…/tracklets/{trk}/annotate`, `…/completeness`, `…/freeze`, `…/new-revision`.
  - Annotation screens must stay blind to predictions.
- **Evaluation:** `POST /matches/{m}/evaluation/runs` (FROZEN datasets only), `GET …/runs`, `…/runs/{id}`,
  `…/queries`, `…/export`.
  - Results on pilot or partial ground truth are `INSUFFICIENT_GROUND_TRUTH`.

## 11. Limits and security notes for the frontend

- **No authentication or authorisation:**
  - `reviewer` is a self-asserted name; prefill it from an explicit operator entry and never invent one.
  - CORS is `*`.
  - Bind to `127.0.0.1`.
- **Single process:** keep one Uvicorn worker. Identity writes use cross-process locks; group-review batches are
  serialised per match.
- **Performance (measured, §30.10 of the audit):**
  - Warm reads are about 0.05–1.2 s on 204 tracklets.
  - The first cold overview after a restart can take 4–17 s (memory verification hashes about 1,000 gallery files).
  - Batch commit is about 1 s per event at 300 events.
  - Rendering runs at about 2.7× video duration on CPU.

## 12. Phase 9B: analytics, inspector, exports and diagnostics (read-only)

Every route here is a GET that writes nothing (tested by a file-hash comparison). Each one runs inside one
request-scoped read snapshot. The job and proposal run default exactly as `/overview` does (shared
`select_proposal_run`).

| Route | Purpose |
|---|---|
| `GET /matches/{m}/analytics?job_id=&proposal_run_id=` | Counts with definitions and denominators, distributions (resolution cross-tab, evidence, group size, canonical membership, review state, dispositions, batches, stage durations, unresolved reasons), consolidation and reappearance-gap series by evaluation stratum, long-gap relationships, unsupported metrics and limitations. |
| `GET /matches/{m}/jobs/{job}/tracklets/{trk}/inspect?proposal_run_id=` | One tracklet traced: local tracker ID, lineage, timeline, evidence, proposal group or unresolved reason, relationships (at most 50, with a total), canonical identity and roster binding, cannot-links, review events, dispositions, batches, and `findings[]` of backend reason codes. 404 for an unknown tracklet. |
| `GET /matches/{m}/exports` | Export catalogue (datasets, formats, `max_page_size` 5000). |
| `GET /matches/{m}/exports/{dataset}?job_id=&proposal_run_id=&limit=1000&offset=0&canonical_identity_id=…&start_seconds=&end_seconds=` | One page of a structured export, with provenance. |
| `GET /matches/{m}/jobs/{job}/diagnostics?proposal_run_id=` | Phase 10 benchmark snapshot (`benchmark_schema_version` 1.0.0). Values not recorded are `NOT_MEASURED`. |

**Analytics semantics**
- **Ratios:** `machine_coverage`, `machine_coverage_of_eligible` and `canonical_coverage` carry `value`,
  `numerator`, `denominator` and `status`. An empty denominator gives `status: UNDEFINED_EMPTY_DENOMINATOR` and
  `value: null`.
- **Potential machine consolidation:** `consolidation.potential_machine_consolidation.value` = Σ(group_size − 1).
  - Its status is `HYPOTHETICAL`, `HYPOTHETICAL_STALE_RUN`, `NOT_COMPUTED_OVERLAPPING_GROUPS` or `NO_PROPOSAL_RUN`.
- **Reviewed consolidation:** `reviewed_consolidation.value` = Σ over PROVISIONAL and VERIFIED identities of (members
  in the job − 1).
- **Player count:** `independently_established_player_count` is `NOT_KNOWN`.
- **Reappearance series:** `reappearance_gaps.series` has four entries:
  - `candidate_relationships`, `machine_selected_links` and `human_reviewed_identity_gaps`, each bucketed with
    `evaluation.GAP_BUCKET_SPECS` (half-open buckets; the first is (0, 2));
  - `independently_evaluated: {status: NOT_MEASURED}`.

**Exports**
- **Datasets:**
  - `match_summary`, `canonical_identities`, `tracklet_mapping`;
  - `appearance_intervals` (accepts the `canonical_identity_id` repeat and the `start_seconds` / `end_seconds`
    filters);
  - `proposal_groups`, `proposal_relationships`, `unresolved_tracklets`;
  - `review_history`, `stage_timings`, `video_outputs`.
- **Page body:**
  - `export_schema_version`, `dataset`, `generated_at`, `columns`, `total`, `limit`, `offset`, `records` and
    `complete`;
  - `scope`: `match_id`, `job_id`, `proposal_run_id`, `canonical_revision`, `record_selection` (`ALL_RECORDS`,
    `SELECTED_PLAYERS` or `SELECTED_TIME_INTERVAL`), `filters` and `revision_kind` (`CURRENT` or
    `STALE_PROPOSAL_RUN`);
  - `provenance`: `source_fingerprint` plus the hashes it covers, the proposal algorithm and configuration
    fingerprint, `experimental_profile`, `media_clock`, `recognition_evaluation: NOT_MEASURED` and `calibration`;
  - `limitations`.
- **Pinning:** a client collecting several pages **must abort if `provenance.source_fingerprint` or `total`
  changes**, and must check that it received `total` records. The frontend's `collectExport` does both.
- **Hygiene:**
  - Strings that look like filesystem paths are withheld.
  - Embeddings are never read.
  - Only the requested match is read.
- **Errors:** an unknown dataset or a bad filter returns 400; `limit` outside 1–5000 returns 422; an unknown
  match, job or run returns 404.

**Diagnostics fields**
- **Source video:** duration, frame count, resolution, fps and SHA-256; plus the media clock.
- **Pipeline:** detection, tracking, evidence and stage timings; the CV total; reconciliation and proposal counts.
- **Historical retrieval:** `NOT_APPLICABLE_PROFILE` unless the run is multi-cue.
- **Renders:** total seconds, bytes and duration.
- **Resources:** `peak_gpu_memory_mb`, recorded by the CV worker; `peak_cpu_ram_mb: NOT_MEASURED`.
- **Not measured here:** `frontend_responsiveness` and `recognition_accuracy` are both `NOT_MEASURED`.
- **CLI:** `scripts/benchmark_snapshot.py` writes the same schema and can attach externally sampled values, each
  labelled with its source.

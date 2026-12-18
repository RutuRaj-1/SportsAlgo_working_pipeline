# SportsAlgo — Output and Analytics Guide (Phase 9B)

This guide is for operators and engineers. It covers:

- **Viewing outputs:** the annotated videos and how to compare them, player timelines, and the tracklet inspector.
- **Analytics:** what the dashboard numbers mean and how they are calculated.
- **Exports:** what each export contains and how its provenance is recorded.
- **Limits:** what the system does not measure.

The HTTP contracts are in `SPORTSALGO_FRONTEND_API_REFERENCE.md` §12. The daily workflow is in
`SPORTSALGO_FRONTEND_OPERATOR_GUIDE.md`.

> **Recognition quality:** real-match re-identification accuracy is **NOT_MEASURED**. Nothing in this guide
> measures how often the system recognises a player correctly. Similarity scores are uncalibrated and are not
> probabilities.

---

## 1. The four video views

| View | What it shows | Authority |
|---|---|---|
| **Original source** | The registered source video (`/source-video`, served in byte ranges). | The footage itself. |
| **RAW** | Local tracker IDs (`Track N`). These are local to one CV job and never renumbered. | No identity information. |
| **PROPOSED** | Machine proposal labels (`G001` …) from one proposal run. Tracklets the run did not group stay unresolved. | Machine suggestion. **Not authoritative.** |
| **CANONICAL** | Persistent player IDs (`P1` …) created only by human review decisions, each with its lifecycle state. | Authoritative. A `PROVISIONAL` identity is **not** roster-verified. |

- **Registered outputs only:** every view plays a file that is already registered.
- **Downloads:** a download streams the existing file; it never starts a new render.
- **Re-renders:** a render starts only when you ask for one. Re-rendering after a review keeps the earlier output as
  *historical*.

### 1.1 Output status

| Status | Meaning | What you can do |
|---|---|---|
| CURRENT | Built from the current identity or proposal state. | Play, compare, download. |
| STALE | Built from an earlier state, for example before a review. The changed inputs are listed. | Inspect it as historical, or re-render. A stale output is never shown as current. |
| HISTORICAL | An older output whose inputs still match. A newer output fills the current slot. | Play and download. |
| CORRUPT | Failed its checksum check. | Not playable or downloadable. |
| UNAVAILABLE | No output of this mode has been rendered. | Render explicitly. |
| RENDERING | A background render job is running. | Wait. A second request is blocked. |
| FAILED | The last render job failed; its error message is shown. | Retry explicitly. |

- **After a review:** CANONICAL outputs become STALE and the page offers **Re-render CANONICAL (required)**. Nothing
  starts automatically.
- **Unassisted runs:** PROPOSED outputs of unassisted runs stay CURRENT, because they do not depend on human decisions.
- **D21 semantic fingerprints:** these are unchanged. A render's ID is the hash of its semantic dependencies, so an
  identical request reuses the existing output.

### 1.2 Provenance shown for every output

Open **Provenance** under a pane to see:

- **Identity of the output:** match ID, source CV job, mode, render ID, and the source-video SHA-256.
- **Inputs it was built from:** the proposal run (PROPOSED), the canonical revision (CANONICAL), and the media
  timing.
- **Size and status:** frame count and fps, freshness (with the changed dependencies), and the integrity status.

## 2. Video comparison and synchronisation

The comparison player shows one, two or three outputs side by side.

| Setting | Behaviour |
|---|---|
| **Layout** | Three panes are offered only at viewport widths of at least 1,280 px. Between 768 and 1,279 px, panes sit side by side in two columns. Below 768 px they stack. |
| **Leader** | One pane is the playback leader. Play, pause, seek, speed and the previous/next appearance buttons act on it, and compatible panes follow it. |
| **Keyboard** | `space`/`k` play or pause; `j`/`l` move ±5 s; `,`/`.` move ±1 frame at a nominal 30 fps; `n`/`p` jump to the next or previous appearance; `<`/`>` change speed. |
| **Fullscreen** | Shows the whole comparison, where the browser allows it. |

### 2.1 When two outputs are synchronised

Outputs are compared only when equal media times show equal source frames. That is decided from registered
provenance only:

1. **Same source:** same match, same source video (by SHA-256) and, for renders, the same CV job.
2. **Same frame count:** the frame counts are equal. Every render is verified to contain the source's frame count.
3. **Compatible timing:** each render records `media_timing.timing`:
   - `SOURCE_FRAME_RATE_PRESERVED`: the source has a constant frame rate, so time *t* in the render is the same frame
     as time *t* in the source. Source and render are **SYNCHRONISED**.
   - `NOMINAL_FPS_RETIMED`: the source has a variable frame rate and the render was re-timed at the nominal rate.
     - Against the source video it is **UNSYNCHRONISED**.
     - Two renders of the same job with equal frame counts and fps are **FRAME_ALIGNED**: they show the same frame
       index at the same time, but the times are nominal.

**What happens when they are not compatible.** If any rule fails, for example a different job, a different source
video, an unequal frame count, an unrecorded media timing or a failed integrity check:

- the pane plays **independently**, with its own controls;
- it is labelled **UNSYNCHRONISED** and given the reason;
- no claim of synchronisation is made for it.

The player offers only outputs of the selected job and its own source video. Outputs from other jobs are never
offered as a synchronised comparison.

### 2.2 The synchronisation controller (`frontend/src/lib/videoSync.ts`)

**What the leader drives.** Followers mirror the leader's play, pause, seeking, playback rate, buffering and end of
playback.

**Feedback loops.** Follower events report only the follower's own state (buffering, error, end). They are never sent
on to the leader, which rules out feedback loops.

**Drift tolerance: `SYNC_TOLERANCE_SECONDS` = 0.1 s.** That is 3 frames at 30 fps, or 2.5 at 25 fps.

- A follower is corrected only when it drifts further than this from the leader.
- The check runs on every `timeupdate` of the leader.
- A follower that is already seeking is not interrupted.
- The header shows the current maximum drift and the number of corrections made.

**Buffering.** If a follower buffers while the leader plays, the controller pauses the leader. It resumes when every
follower is ready. This internal pause does not change your play/pause intent.

**Errors, ends and visibility.**

| Situation | Behaviour |
|---|---|
| A follower fails to play | It is detached and labelled; the other panes keep playing. |
| An output is shorter than the leader | It is clamped to its last frame and marked ended. |
| The browser tab is hidden | Playback pauses and you resume it explicitly. |
| The player is closed, or the leader is switched | Every listener is removed. |

**Memory.** Video files are never read into memory. The player uses `preload="metadata"` and HTTP byte ranges.

## 3. Player timelines

The timeline appears on the player detail page, the comparison player and the tracklet inspector.

| Mark | Meaning |
|---|---|
| Solid blue bar | Genuine observations: real detections, grouped into maximal runs of consecutive frames. |
| Hatched bar | The tracklet's full extent, including synthetic or interpolated rows, which never count as visibility. |
| Amber dashed connector | A **Not observed** gap: the tracker did not see the player. This is **not** evidence that the player left the pitch. |
| Grey dashed connector | A tracker hand-over (`TRACKLET_BOUNDARY`, two frame periods or fewer). |
| Red vertical line | Current playback position. |

| Action | Mouse | Keyboard (timeline focused) |
|---|---|---|
| Seek the video | Click | Enter (seeks to the cursor) |
| Select a time range | Drag | — |
| Zoom | Zoom buttons | `+` / `-` |
| Pan | Pan buttons | Arrow keys (`shift` for larger steps) |
| Reset the view | Reset button | `0` |
| Next / previous appearance | Appearance buttons | `n` / `p` |
| Open the tracklet inspector | Click a lane label | — |

**Time labels.** Times come from the backend media clock, labelled either **verified media clock** (decoder-PTS index)
or **NOMINAL (unverified clock)**. The frontend never computes `frame / fps`.

**Rendering limits.** Genuine intervals closer together than one pixel are merged when drawn, so a lane never draws
more elements than its width in pixels. The backend sends at most 200 intervals per lane; when a lane is cut off, the
timeline says so.

## 4. Player detail and identity register (Canonical identities page)

The **identity register** lists every active canonical identity. Its data comes from the pinned
`canonical_identities` export.

| Column | Definition |
|---|---|
| Player | The `P<n>` display number. It is allocated by the event that created the identity and never reused. Sorting the table never changes it. |
| Lifecycle | `PROVISIONAL` (linked by a human, anonymous), `VERIFIED` (bound to a roster player) or `AMBIGUOUS` (an open conflict that is never resolved automatically). |
| Roster | The bound roster player, or "anonymous". |
| Tracklets | The member tracklets, across all jobs. |
| Genuine obs. | The number of genuine frames in the union of the members' observations. |
| First / Last | The first and last genuine observation, on the media clock. |
| Intervals | The number of maximal runs of consecutive genuine frames in the selected job. |
| Observed visible | The sum of the durations of those runs, measured as `t(end+1) − t(start)`. This is camera-visible time, **not playing time**. |
| Longest not-observed gap | The largest `NOT_OBSERVED` gap between consecutive member tracklets. |
| Decisions | The number of supporting human events. |
| Warnings | Conflict types or the number of warnings. |

**Detail workspace.** Selecting an identity opens a workspace with:

- the timeline, linked to the source video;
- each appearance's verified crops and seek points;
- the supporting human decisions;
- open conflicts;
- links to **Compare videos** and to the tracklet inspector.

**Operations.** Bind, merge, split and revoke always follow the same steps: a dry run first, then an explicit commit
under your name.

## 5. Tracklet identity inspector (`/matches/{m}/inspect?job=&tracklet=&run=`)

The inspector traces one tracklet through each stage:

- the local tracker ID and lineage, as recorded;
- its evidence status and crops;
- its machine proposal group, or the reason it stayed unresolved, with its relationships and their decisions and
  reasons;
- its canonical identity and roster binding;
- any cannot-links, review events (including revoked ones), dispositions and review batches.

**Findings.** Each finding is a reason code recorded by a named backend artifact, such as the proposal run, the audit
log, the evidence manifest or the canonical projection. Unknown codes are shown exactly as recorded. If no code
explains a state, the inspector says so and does not guess.

**Links.** The inspector offers seek points into the source video and, for grouped tracklets, an **Open in Human
Review** link.

## 6. Analytics definitions (Analysis workspace)

All values come from `GET /matches/{m}/analytics`. That route reads everything in one read-only snapshot.

### 6.1 Counts and coverage

| Metric | Definition | Denominator |
|---|---|---|
| Stage 9 tracklets | Tracklets in the job's Stage 9 output. | — |
| Evidence-eligible / ineligible | Tracklets with or without READY verified appearance evidence. | Stage 9 tracklets |
| Proposal groups | Machine proposal groups in the selected run (not authoritative). | — |
| Tracklets in proposals | Distinct tracklets in at least one group. | Stage 9 tracklets |
| Unresolved by grouping | The run's `unresolved_tracklets`, each with a reason code. | Stage 9 tracklets |
| Machine coverage | Tracklets in proposals ÷ Stage 9 tracklets. Automatic and unreviewed. A second ratio is also reported over evidence-eligible tracklets. | Stated with the value |
| Active canonical identities | Human-authorised identities with a member in the job. | — |
| Canonical coverage | Canonically associated tracklets ÷ Stage 9 tracklets. Human-confirmed. | Stated with the value |
| Unresolved canonical tracklets | Tracklets without a canonical identity. This is **not** a count of different people. | Stage 9 tracklets |

Every ratio is shown as `value% (numerator / denominator)`. A ratio with a zero denominator is shown as **Undefined
(empty denominator)**, never as 0 % or 100 %.

### 6.2 Distributions

Every distribution has a **Show table** view.

| Distribution | What it shows |
|---|---|
| A. Resolution | Each tracklet once, by machine grouping × canonical association. The cells sum to the number of Stage 9 tracklets. |
| B. Evidence eligibility | Evidence status counts; READY means eligible. |
| C. Proposal group size | Groups by member count. Overlapping groups are listed by name. |
| D. Canonical membership | Identities by member count, with counts by state. |
| E. Reappearance gaps | See §7. |
| F. Review state | Review-session state of proposal groups, plus dispositions and batches. These are not authoritative. |
| G. Stage durations | Recorded timings only: the CV pipeline's own per-stage timer and the start-to-finish time of each identity job. Peak GPU memory comes from the CV worker; **peak CPU RAM is NOT_MEASURED**. |
| H. Unresolved reasons | The selected run's reason codes (for example `INELIGIBLE_EVIDENCE`, `ABSTAINED_AMBIGUOUS`, `NO_ACCEPTED_RELATIONSHIP`). |

## 7. Consolidation and reappearance

### 7.1 Consolidation

These quantities are kept separate:

1. **Original Stage 9 tracking IDs.** Never renumbered or deleted.
2. **Tracklets inside machine proposal groups.**
3. **Machine proposal groups.** Not a player count.
4. **Potential machine consolidation (hypothetical)** = **Σ over groups (group_size − 1)**.
   - Computed only when the groups do not overlap; otherwise it is `NOT_COMPUTED_OVERLAPPING_GROUPS`.
   - If the run is STALE, it is labelled `HYPOTHETICAL_STALE_RUN`.
   - It shows what accepting every machine group *would* merge. It is not a confirmed reduction and not accuracy.
5. **Reviewed consolidation** = **Σ over PROVISIONAL and VERIFIED identities (members in the selected job − 1)**.
   - AMBIGUOUS identities are excluded, and the number excluded is stated.
   - The scope (job and canonical revision) is stated.
6. **Identity units remaining after review** = Stage 9 tracklets − reviewed consolidation. This is **not** the number
   of footballers.
7. **Independently established player count.** `NOT_KNOWN`, because no frozen ground truth is used here.

### 7.2 Reappearance gaps

**Definition.** The genuine gap is the first genuine observation of the later tracklet minus the last genuine
observation of the earlier one, on the job media clock. Full-extent gaps, which include synthetic rows, are never
mixed in.

**Buckets.** Gaps are grouped into the evaluation strata (`evaluation.GAP_BUCKET_SPECS`). Each bucket includes its
lower bound and excludes its upper bound, except the first, which excludes both ends:

| Stratum | Bounds (s) |
|---|---|
| 0–2 s | (0, 2) |
| 2–5 s | [2, 5) |
| 5–10 s | [5, 10) |
| 10–15 s | [10, 15) |
| 15–20 s | [15, 20) |
| 20–30 s | [20, 30) |
| > 30 s | [30, +∞) |

Gaps that are zero, negative or missing are counted separately as excluded.

**Series.** These are never added together:

- **Candidate relationships:** every relationship the run considered. A candidate is not a re-identification.
- **Machine-selected links:** decision `SELECTED`; not authoritative.
- **Human-reviewed identity gaps:** `NOT_OBSERVED` gaps inside canonical identities.
- **Independently evaluated:** `NOT_MEASURED` here; this needs a FROZEN evaluation run.

**Long gaps.** The *Long-gap relationships* table lists every relationship or reviewed gap of 15 s or more, up to 200
rows with any truncation stated. For each it gives the earlier tracklet's last genuine time and the later tracklet's
first genuine time, with links to the inspector, where the crops and seek points are.

## 8. Exports (Exports & report page)

### 8.1 Datasets

| Dataset | Formats | Content |
|---|---|---|
| `match_summary` | JSON, CSV | Counts, coverage with denominators, consolidation, and evaluation status. |
| `canonical_identities` | CSV, JSON | The identity register (§4). |
| `tracklet_mapping` | CSV, JSON | Every Stage 9 tracklet with: its extent and genuine times, evidence status, machine group (or unresolved reason), canonical identity and roster player. |
| `appearance_intervals` | CSV, JSON | Genuine intervals of canonical identities. Can be limited to **selected players** or a **time interval**. |
| `proposal_groups` | CSV, JSON | Machine groups of the selected run, with their review state (not authoritative). |
| `proposal_relationships` | CSV, JSON | Relationship decisions with their genuine-gap bucket and uncalibrated similarity. |
| `unresolved_tracklets` | CSV | Tracklets without a canonical identity, with their machine reason codes. |
| `review_history` | JSON | Identity events (authoritative), dispositions and review batches (not authoritative). |
| `stage_timings` | CSV, JSON | Recorded stage timings; peak GPU memory, or NOT_MEASURED. |
| `video_outputs` | CSV, JSON | The registered renders, with freshness and API download routes. |

**Annotated videos.** The registered MP4 files are downloaded through the existing download route. No render is ever
created for a download.

**Report.** The operator report is Markdown built in the browser from system data. A print view is also available.
It covers 13 sections, separating:

- implemented functionality;
- experimental recognition features;
- independently measured results;
- unmeasured metrics.

### 8.2 Provenance and completeness

**Collection.** Exports are collected page by page (1,000 records per page by default, at most 5,000). Every page
carries `provenance.source_fingerprint`, a SHA-256 over these inputs:

- the Stage 9 checksum;
- the source video;
- the canonical revision;
- the audit log and the disposition journal;
- the proposal run's content and its freshness;
- the evidence status.

**Integrity rules.**

| Situation | Result |
|---|---|
| The fingerprint or the total changes between pages | The export aborts with `SOURCE_CHANGED_DURING_EXPORT`. Revisions are never mixed. |
| Fewer records arrive than the reported total | The export aborts with `INCOMPLETE_EXPORT`. Nothing is silently cut off at the first page. |

**Metadata.** Each export comes with a metadata document. It is embedded in JSON exports and is a separate
`.metadata.json` download for CSV. It records:

- schema versions and the generation time;
- the scope: match, job, proposal run, canonical revision, record selection (all, selected players or a time
  interval) and the revision kind (`CURRENT` or `STALE_PROPOSAL_RUN`, meaning historical);
- the provenance and media-clock status;
- the algorithm version and configuration fingerprint;
- whether the profile is experimental;
- `recognition_evaluation: NOT_MEASURED`;
- column definitions and known limitations.

**Filenames** follow the pattern
`sportsalgo_<match>_<job>_<dataset>_rev-<8>_run-<8>[_<selection>]_<yyyymmddThhmmss>.<ext>`.

**Safety.**

| Protection | How it works |
|---|---|
| Filesystem paths | The backend replaces any string that looks like a filesystem path with `[withheld: filesystem path]`. The client also refuses records that contain paths. |
| Appearance embeddings | Never read. Embedding-like fields are also dropped by the client. |
| Other matches | Data from another match is never included; the client checks every match ID in an export. |
| Spreadsheet formulas | Text cells starting with `=`, `+`, `-`, `@`, a tab or a carriage return are prefixed with an apostrophe. Numbers are written as numbers. Quoting follows RFC 4180. |

## 9. Unavailable analytics

These are not implemented and never estimated:

- distance travelled and speed;
- pitch-coordinate heatmaps;
- playing time;
- ball possession and passing;
- expected goals;
- tactical formation.

The pipeline has no camera calibration, homography, pitch model, ball tracking or event detection. As a result:

- coordinates are image pixels;
- observed duration is camera-visible time;
- similarities are uncalibrated.

## 10. Current limitations

- **Recognition accuracy:** NOT_MEASURED. Regression tests check behaviour and contracts, not recognition quality.
- **Browser-only verification gaps:**
  - The UNSYNCHRONISED comparison path (different timing or job) is unit-tested only. None of the available real or
    fixture outputs is incompatible.
  - The frame-step buttons use a nominal 30 fps step.
- **Dashboard latency on Night Trial 4:** about 1.1 s per warm request, because proposal-run freshness re-verifies
  359 identity-memory dependency files on every request. This was kept deliberately, as an integrity check; see the
  audit, §32.
- **Pending submissions** are stored per browser (Phase 9A).
- **Security:**
  - There is no authentication, and reviewer names are self-asserted.
  - CORS is `*`, and `/media` is not scoped per match.
  - Workflow failure messages can include local filesystem paths.
  - Run on `127.0.0.1` only (Phase 12).

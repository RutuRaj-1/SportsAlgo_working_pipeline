# SportsAlgo Operator Guide (Phase 9A/9B frontend)

This guide is for analysts who process a football video and review player identities in the SportsAlgo web
application. It describes what the application does today.

> **The machine never decides who a player is.**
> - It proposes groups of tracklets (`G001`, `G002`, …).
> - Only your explicit, confirmed decisions create persistent player identities (`P1`, `P2`, …).
> - Similarity scores are uncalibrated and are not probabilities.
> - Real-match recognition accuracy is **NOT_MEASURED**.

## 1. Start the application (local only)

The backend has **no login**, and the reviewer name you type is not verified. Run it only on your own computer
(`127.0.0.1`) and never expose it to a network.

```powershell
# Terminal 1 — backend (one worker only)
cd "$env:USERPROFILE\OneDrive\Desktop\SportsAlgo\football_vision_worktree"
python -m uvicorn src.server:app --host 127.0.0.1 --port 8000 --workers 1

# Terminal 2 — frontend
cd "$env:USERPROFILE\OneDrive\Desktop\SportsAlgo\football_vision_worktree\frontend"
npm run dev            # open http://localhost:5173
```
The frontend sends `/api` requests to `http://localhost:8000`. To use another backend, set
`SPORTSALGO_API_PROXY=http://127.0.0.1:<port>` before `npm run dev` or `npx vite preview`.

## 2. The words used on screen

| You see | It means |
|---|---|
| **Track 178** (dashed chip, `trk_0178`) | A tracklet: one unbroken piece of the tracker's output. A player usually has several. It is never a player number. |
| **G002 · machine** (indigo chip) | A machine proposal group in one proposal run. It is a suggestion, not a player, and its label means nothing in another run. |
| **P1 provisional** | A canonical identity you created by linking tracklets. It is anonymous and not checked against the roster. |
| **P1 verified** | A canonical identity bound to a roster player by your explicit decision. |
| **conflict** (AMBIGUOUS) | Human decisions contradict each other (for example a cannot-link inside one identity). It is never fixed automatically. |
| **Unresolved** | No identity yet. This is a normal, honest state. |
| **genuine** / **synthetic** | Genuine observations are real detections. Synthetic rows are interpolated and never count as the player being visible. |
| **not observed** gap | The tracker did not see the player. This does not mean the player left the pitch. |

## 3. Prepare the match (sidebar step 1)

1. **Create or select a match** under *Matches*.
2. **Roster & teams** (optional).
   - An empty roster is fine: you can still create anonymous identities.
   - If the page says *roster not initialised*, press **Initialise roster** before editing teams.
     Opening the page never changes anything.
3. **Reference photos** (optional): used only by the older candidate ranking. They never confirm anyone.
4. **Recognition cues.** The roster page lists which cues the system uses:
   - **Used:** appearance.
   - **Experimental:** multi-cue.
   - **Not implemented:** jersey OCR, team recognition, camera calibration and cross-match identity.

## 4. Process the video (sidebar step 2)

1. **Upload the video** in the *Video processing* page, or keep an existing completed CV job.
2. **Choose a source** in **Automated identity workflow**:
   - *Reuse a completed CV job*: fast, and existing results are reused; or
   - *Process the uploaded video*: a new tracking run on the GPU.
3. **Choose a processing profile:**
   - **Appearance only**: the default and the recommended choice.
   - **Multi-cue** and **Multi-cue + historical retrieval**: experimental.
     - Historical retrieval also looks at gaps of 30–300 s. More proposals also means more wrong proposals to
       reject.
   - **Assisted**: keeps your existing identities fixed and proposes extensions.
   - **Tracking only**: no identity stages.
4. **Choose grouping thresholds:** *Conservative* (default) proposes fewer, safer groups; *Exploratory* proposes
   more.
5. Press **Check readiness** (optional), then **Start workflow**.

**Monitoring**
- Each stage shows its real backend status: *waiting, queued, running, completed, reused, failed, interrupted,
  stale* or *cancelled*.
- A percentage appears only when the backend reports one; otherwise the bar is marked indeterminate.
- You can refresh or close the browser: the page finds the workflow again.
- **Retry from failed stage** reuses everything that already finished.
- **Cancel** stops orchestration. A job already running on the GPU finishes on its own.

## 5. Check the overview (sidebar step 3)

The *Analysis workspace* opens with **Match identity overview**. Its groups are kept apart on purpose:
- **Tracking:** tracklets and how many have usable evidence.
- **Machine proposals:** groups and coverage. Not authoritative, and not a player count.
- **Human-reviewed identities:** what you have confirmed.
- **Recognition accuracy:** NOT_MEASURED.

If something is missing (no CV job, no current proposals, projections need recovery), a yellow notice names the step
that fixes it. The first load after a backend restart can take 5–15 s.

**Match analytics (9B)** loads below the overview on its own, so the overview stays usable while it loads:
- **Coverage:** machine (automatic) and human-confirmed coverage, each shown with its numerator and denominator.
- **Consolidation:** the *hypothetical* machine consolidation (Σ group size − 1) is shown next to the
  *human-reviewed* consolidation.
- **Distributions:** eight distributions, each with a *Show table* view.
- **Reappearance gaps:** shown by evaluation stratum, with candidates, machine links and reviewed gaps as separate
  columns.
- **Long gaps:** a list of gaps of 15 s or more, each linking to the tracklet inspector.

Definitions are in `SPORTSALGO_OUTPUT_AND_ANALYTICS_GUIDE.md`. None of these numbers is recognition accuracy.

## 6. Review proposed groups (sidebar step 4)

The **Group review** tab has three panels.

### Left panel: review queue
- Pick the proposal run. Its freshness is shown, and a *stale* run cannot be accepted.
- Filter by machine status or review state. The list is paged from the server and shows the true total.
- Press **Enter** on a group to open it.

### Centre panel: the selected group
- The **source video**. Use the ▶ buttons to jump to:
  - just before a tracklet appears, its first and last genuine observation;
  - the moment before and after each gap.

  Times come from the verified media clock. If the clock is not verified, a yellow tag says so.
- **Evidence crops** come from the verified evidence manifest only.
  - Click a crop to enlarge it; click more crops to compare up to four side by side.
  - A tracklet without usable crops says so and is never given someone else's crop.
- The **include** checkbox on each tracklet. Unticking only changes this selection. It never records that two players
  are different.

### Right panel: relationships and decisions
- Supporting relationships (they join the group) and competing ones (alternatives that stay unresolved).
- Scores are labelled *uncalibrated*.
- The **Reviewer name** field: it is required for every decision and has no default.

### Making a decision
1. **Generate review plan.** This is read-only. The backend checks the whole resulting identity: cannot-links, players
   seen at the same time, roster conflicts and existing identities.
   - **READY:** shows how many link decisions will be recorded and whether they create a new anonymous P-identity or
     extend an existing one.
   - **DISCONNECTED_SELECTION:** happens if you exclude a middle tracklet; the separate pieces are listed. The system
     never invents a link to join them. If the crops show the same player, use **Add an explicit human link with
     evidence…**, then regenerate the plan.
   - **BLOCKED:** a hard conflict. It cannot be overridden.
   - **STALE_PROPOSAL:** regenerate proposals first.
2. **Confirm and commit…** opens a confirmation listing:
   - the associated and excluded tracklets;
   - the identity effect and the exact link operations.

   The button stays disabled until you have a name, a current READY plan for exactly your selection, and no
   unresolved earlier submission.
3. **Other decisions** (review state only, no identity change):
   - *Reject proposal*;
   - *Defer (uncertain)*;
   - *Reopen*;
   - *Save exclusion*;
   - per-relationship *Reject* and *Defer*.
4. **Different players…** records an authoritative cannot-link between two tracklets. Use it only when the evidence
   shows two different people; use Reject or Defer when you are just unsure.

### If something goes wrong
| Message | What to do |
|---|---|
| **Partially committed** | Some decisions were recorded before an interruption. Press **Retry exact submission** under *Pending submissions*. It resends the identical request and never duplicates decisions. A review batch is resumable, not all-or-nothing. |
| **Network error · outcome unknown** | Same as above: retry the exact submission. |
| **Review plan is stale** | Someone or something changed the identities. Generate a fresh plan and confirm again; nothing is re-sent automatically. |
| **Committed · projections need recovery** | Your decisions are saved. Press **Run projection recovery…** (it only rebuilds derived views). |
| **Refused · nothing committed** | Adjust the selection; the plan explains why. |

The *Pair review (candidates)* tab still lists individual reappearance candidates, including tracklets no group
contains.

## 7. Canonical identities (sidebar step 5)

**Identity register (9B)**
- One row per identity: lifecycle, roster binding, tracklets, genuine observations, first and last seen, intervals,
  observed visible time, longest not-observed gap, number of decisions and warnings.
- Sorting never changes a P-number.

**Identity list**
- Each identity has a P-number assigned by the backend. It never changes when tracklets are added, the list is
  re-sorted or the page is refreshed.
- Filter by state, including merged and retired identities.

**Identity detail**
- First and last genuine observation, appearances, reappearances and camera-visible time.
- Visible time is *not* playing time; distance and speed are unavailable.
- Each appearance has crops and video jumps.
- The list of supporting human decisions.
- **Appearance timeline (9B).** Click it to seek the video and drag to select a range.
  - Blue bars are genuine observations. Hatched bars are the full extent, including interpolated rows.
  - An amber dashed line means *not observed*; it does not mean the player left the pitch.
  - Keyboard: arrows pan, `+`/`-` zoom, `n`/`p` jump to the next or previous appearance.
- Links to **Compare videos** and to the tracklet inspector for each appearance.

**Controlled operations.** Each one is previewed as a dry run, then committed as an identical request:
- **Bind roster player:** the identity becomes *verified*.
- **Merge:** the earlier P-number survives.
- **Split:** the identity keeps its number; the departing tracklets get a new one.
- **Revoke:** withdraws a decision's effect; the history is kept.
- **Link more tracklets:** done through Human Review.

### Tracklet inspector (9B; sidebar under step 5)
Enter a CV job and a tracklet (or open one from analytics, a timeline or an identity). The inspector shows:
- **The tracklet's path through the system:** local tracker ID, lineage, evidence crops, machine group or the reason
  it stayed unresolved, relationships with their decisions and reasons, canonical identity, roster binding,
  cannot-links, review events and dispositions.
- **Findings:** backend reason codes only. When nothing explains a state, it says so.
- **Actions:** jump to the tracklet in the source video, or open its group in Human Review.

## 8. Video outputs (sidebar step 6)

Three separate modes:
- **RAW:** tracker numbers only.
- **PROPOSED:** machine G-labels; unresolved tracklets stay unresolved.
- **CANONICAL:** your P-identities and their verification state.

Each output is marked *current*, *stale* (it no longer matches the identities), *historical* or *corrupt*. Each
mode slot is also shown as *unavailable*, *rendering* or *failed*.
- Old renders are kept and stay downloadable.
- Nothing renders automatically after a review. When you have finished, press **Re-render CANONICAL
  (required)…**.
- Rendering runs in the background at about 2.7× the video length on CPU.

**Comparison player (9B).** Choose up to two panes, or three on a wide screen, from the source video and the
registered outputs of this job.
- **Leader:** one pane leads. Play, pause, seek, speed and next/previous appearance apply to every pane.
- **Sync status:** the header says **SYNCHRONISED** only when provenance proves that equal times show equal frames.
  Otherwise a pane plays on its own and is labelled **UNSYNCHRONISED**, with the reason.
- **Appearance navigation:** pick a canonical identity or a machine proposal group to get its timeline under the
  player.
- **Provenance:** each pane's *Provenance* lists its job, render, source video, proposal run, canonical revision,
  media timing and freshness.

## 8b. Exports and report (9B; sidebar under step 6)

**Choosing what to export.** Choose the job, the proposal run and the records: all, selected players or a time
interval. Then press **Prepare** on a dataset.

**How an export is collected.**
- It is collected page by page, all pinned to one source fingerprint.
- If a review or proposal changes the data during collection, the export stops with *source changed* and nothing is
  downloaded.
- When it completes you can download CSV, its metadata (JSON) and JSON.

**Other downloads.**
- Registered annotated videos download as they are; nothing is rendered for a download.
- **Build report** creates a Markdown match report from system data. You can download or print it.

## 9. Evaluation (sidebar step 7)

- **Ground truth:** blind annotation and frozen ground-truth datasets.
- **Evaluation:** Re-ID evaluation on frozen ground truth only.
- **Separation:** machine proposals and review decisions are never used as ground truth.
- **Until a frozen, independent dataset is evaluated,** accuracy stays **NOT_MEASURED**.

## 10. Current limitations

- **Coverage:** most tracklets stay unresolved, and the machine abstains when unsure (on Night Trial 4, 183 of 204).
- **Appearance features:** part visibility is unavailable (unmasked appearance features).
- **Unused cues:** camera, team and jersey cues are not used.
- **Tracklet purity:** a tracklet can start on one player and continue on another (open review issue RI1).
  Segmentation is not implemented; review such tracklets carefully.
- **Speed:** the first page load after a restart can be slow, and batch commits take about 1 s per decision on
  long histories.
- **No authentication:** reviewer names are self-asserted.
- **Comparison (9B):** the UNSYNCHRONISED path (outputs from incompatible clocks or jobs) is unit-tested only, because
  every available output pair is compatible. The frame-step buttons use a nominal 30 fps step.
